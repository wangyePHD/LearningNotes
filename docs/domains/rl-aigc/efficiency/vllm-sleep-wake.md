---
type: runbook
tags: ['RL', 'LLM', 'Reward Model', 'Infra', 'Efficiency']
status: done
summary: '让画图的模型和打分的模型轮流用同一组显卡，不用时把评分权重暂存到主机内存，不是重新从硬盘启动。'
---

# vLLM Sleep/Wake：一台机器怎么轮流画图和打分？

让画图的模型和打分的模型轮流用同一组显卡，不用时把评分权重暂存到主机内存，不是重新从硬盘启动。

## 只用一台，会不会慢？ {#case}

我们一次 **16×16** 训练，目标是凑齐 16 组、每组 16 张。单机八卡的 **Step 11 实际画了 296 张并打分**：有些图没进入最终训练批，所以实际采得比 256 张多。

| 这一训练步 | 实测耗时 |
|---|---:|
| 采集：画图、打分、收齐结果 | **449.31 秒**（其中生成 410.72 秒，评分同步 37.35 秒） |
| 用选好的样本更新模型 | 约 **214 秒** |
| 本步合计（不含存档） | **663.74 秒**（约 11 分钟） |
| 存档（另计） | 约 **79 秒** |

**37.35 秒不是搬权重的时间**，它是评分同步的计时，包含在采集里，不能再加一次。单独看切换，预检时每张卡上的评分器平均约 **1.1 秒醒来、0.9 秒休眠**；这也不是八卡整轮评分的时间。旧双机跑的批量不同，不能拿两次用时直接算提速。

## 原来两台机器，现在怎么交接？ {#rl-loop}

原来，一台机器负责**画图和更新生成模型**，另一台专门**给图打分**。现在只有一台八卡机器。如果两个模型的权重一直都放在显卡上，画图、打分和更新需要的额外空间一上来，就可能把显存挤爆。即使两边不同时计算，闲着的评分模型也会占地方。

![一轮采集时间线：先画一批，唤醒评分器打分，休眠释放显存，再决定补采还是更新](./assets/vllm-sleep-wake/phase-memory.svg)

先画一批。等画图用完这一批的临时空间，再把评分模型从主机内存搬回显卡。打完分，等结果收齐，就让评分器休眠，把显存还给训练。没凑齐就再画一批，凑齐了就更新。

**轮换的是评分器，不是两个模型一起搬家。** 训练模型和它保留在卡上的状态，不会跟着评分器自动搬走。评分器醒来时，卡上仍然要能放下它。

## 为什么搬得快？什么时候不适合？ {#how-it-works}

这次每卡要搬约 **31 GiB**。快是因为模型已经启动，醒来只需从主机内存搬回原有权重，不用从硬盘重新读模型，也不用把上一批打分的临时结果搬回来。**如果必须边画边打分、评分很零碎，或者主机内存放不下八份权重，就不一定适合这套做法。**

::: details 进阶附录：接口、显存预算与计时口径（点开查看）

### Level 1、Level 2 与源码 {#levels}

本例使用 **vLLM v0.21.0、8×H800，每卡一个 FP32 评分器和一个训练 rank**。按[官方 Sleep Mode 文档](https://docs.vllm.ai/en/v0.21.0/features/sleep_mode/)，Level 1 备份权重到 CPU RAM，丢弃 KV cache（旧请求的注意力中间状态）；醒来恢复权重，只重新分配 KV 空间。Level 2 连参数也不备份（部分模型 buffer 另存 CPU，参见 [GPU worker](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/worker/gpu_worker.py)）；先唤醒 `weights`、原地加载或同步新权重，再唤醒 `kv_cache`。原来的引擎结构、形状与分片仍在，不能随便换不兼容的模型。`reload_weights` 默认从原模型加载，不会去找训练进程的新权重；同步策略可参考[官方 RLHF 指南](https://github.com/vllm-project/vllm/blob/v0.21.0/docs/training/rlhf.md)。

[CuMem allocator](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/device_allocator/cumem.py) 给受管内存池打 `weights` / `kv_cache` 标签。Sleep 时，[CUDA 实现](https://github.com/vllm-project/vllm/blob/v0.21.0/csrc/cumem_allocator.cpp) 解绑并释放物理显存，保留虚拟地址；Wake 时映射回原地址，仅拷回有备份的内容。相比冷启动，进程与已有运行状态可复用（见[官方技术文章](https://blog.vllm.ai/2025/10/26/sleep-mode.html)）。[`torch.cuda.empty_cache()`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.empty_cache.html) 只归还未被活动张量使用的缓存，不会搬走仍然活着的权重；评分器休眠更不会释放训练进程持有的权重、梯度或优化器状态。

### 最小离线 API（v0.21.0） {#offline-api}

以下是单进程、单引擎用法，对照 [`LLM` 源码](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/entrypoints/llm.py#L1492-L1530) 静态核对，未运行 GPU。

```python
from vllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen3-0.6B", enable_sleep_mode=True, max_model_len=1024)
prompt = ["The capital of France is"]
params = SamplingParams(temperature=0, max_tokens=8)
before = llm.generate(prompt, params)
llm.sleep(level=1)  # 没有在途请求
llm.wake_up()
after = llm.generate(prompt, params)

# 如果改用 Level 2：下面重载原模型文件，不是训练权重同步。
llm.sleep(level=2)
llm.wake_up(tags=["weights"])
llm.collective_rpc("reload_weights")
llm.wake_up(tags=["kv_cache"])
restored = llm.generate(prompt, params)
```

官方 HTTP 需 `vllm serve --enable-sleep-mode` 和 `VLLM_SERVER_DEV_MODE=1`，提供 `/sleep`、`/wake_up`、`/is_sleeping`，另有用于重载的 `/collective_rpc`；不应把开发端点对外暴露。本例是自定义评分服务，不是官方接口的跑分。不能把一个 HTTP 200 或仅一个标签醒来当成全体就绪。应用要先停收、排空，再切换；八卡全体确认唤醒才开始评分、全体确认休眠再继续训练。只醒一部分时即使 [V1 core](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/engine/core.py#L677-L733) 恢复了调度，应用也要关住评分入口。

[v0.10.2 文档](https://docs.vllm.ai/en/v0.10.2/features/sleep_mode.html)已介绍两级 Sleep 与分标签 Wake，当时文档仅列 CUDA；v0.21.0 文档列 CUDA 和 ROCm，并展示 Level 2 原地重载。后者源码还支持 `level=0` / `tags=["scheduling"]`，只暂停或恢复调度，不释放显存。`sleep` 默认 `mode="abort"`，不要假定在途请求会自然完成。

### 显存、主存和带宽预算 {#budget}

- **显存**：`所需显存 = max(训练峰值, 评分峰值, 交接峰值) + 安全余量`，逐卡检查。算上训练常驻状态、评分器睡后残留、评分工作区和两边没及时放掉的临时空间。首次初始化另测峰值。若唤醒时不足，先缩评分并发或 KV 预算，不能只调用 `empty_cache()`。
- **主存**：每卡备份约 31.33 GiB，八份约 **250.64 GiB**，还没算训练与系统开销。按 GPU 所在 NUMA 节点核对本地可用内存、容器限制与页锁定内存余量，不只看整机总量。
- **带宽**：`有效带宽 = 搬运字节数 ÷ 所用时间`。八卡若要在 1.28 秒内搬回约 250.64 GiB，聚合带宽就要约 **196 GiB/s**，这是反推的预算，不是实测 PCIe 带宽。分别查单卡链路、共享 PCIe 上游与跨 NUMA 流量。

### 实测怎么读、怎样验收 {#acceptance}

预检八个引擎：Wake 0.936–1.276 秒（均值 1.106 秒），Sleep 0.725–1.163 秒（均值 0.925 秒）。第一次 Sleep 更慢（43.965–53.891 秒），日志不足以归因；训练首波也不是预检的复刻（Wake 均值 1.126 秒，Sleep 1.315 秒）。[引擎计时源码](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/executor/abstract.py#L322-L360)只包住引擎和 worker 的调用。八卡交接应由同一个控制器计时，从发令到最晚确认；不能把单卡均值当八卡用时，也不能把八个并发耗时相加。

以一张卡为例，受管内存池释放 **33.38 GiB**：备份 **31.33 GiB**，直接丢弃 **2.04 GiB**（分项独立取整）。预检全卡空闲增加 **35.95–38.05 GiB**，睡后仍用约 **1.45 GiB**；这两项是设备快照，不是评分进程的精确账本。和训练共卡时，睡后全卡已用还包括训练端。

验收时固定输入核对唤醒前后的评分，逐卡记录峰值并测试交接失败路径；超时、显存不足或状态不明时，停在当前阶段，不让部分训练 rank 单独继续。对比单机和双机时，统一批量、模型、评分规则、有效样本量和计时边界，分别比较稳态步耗时、吞吐和 GPU·小时，存档另记。

:::
