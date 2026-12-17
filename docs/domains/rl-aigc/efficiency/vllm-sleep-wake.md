---
type: runbook
tags: ['RL', 'LLM', 'Reward Model', 'Infra', 'Efficiency']
status: done
summary: 'vLLM Sleep/Wake 单机八卡 RL 显存分时复用。'
---

# vLLM Sleep/Wake：让评分器和训练分时复用同一组 GPU

在单机 8×H800 的例子里，八个训练 rank 各与一个 FP32 vLLM 评分器共用一张卡。训练产生待评分样本；需要奖励时唤醒评分器，一批打完再休眠。这里不是把两个任务的显存峰值硬塞进一张卡，也不是让训练模型随评分器一起卸载。**和冷启动相比，Level 1 只在 GPU 与 CPU RAM 之间搬运已有权重，重新给 KV cache 分配空间；不必重启引擎，也不用从磁盘重新加载权重。** 本例每个评分器备份约 31.33 GiB，预检中已初始化引擎的 wake 平均 1.106 s；这不是完整评分耗时，也不是端到端 RL 提速。

![Level 1 时序示意：评分、休眠让出 GPU、训练、回搬 CPU 权重后评分](./assets/vllm-sleep-wake/phase-memory.svg)

## Sleep 到底释放什么？ {#how-it-works}

KV cache 保存已经处理过的 token 在各注意力层的 K/V，避免解码每个新 token 都重算历史。权重是模型本身；KV 是**这次请求的中间状态**。当评分批次已经排空，下次评分用的是新请求，此时把旧 KV 搬到 CPU 没有收益。

| vLLM v0.21.0 | 睡眠时 | 唤醒时 | 适用场景 |
|---|---|---|---|
| **Level 1** | `weights` 池的字节拷到 CPU RAM；`kv_cache` 池等不备份，直接释放 GPU 物理页 | 重新映射 GPU 页，CPU → GPU 回拷权重；重新分配 KV 容量，旧 KV 不回来 | 固定奖励模型/评分器，反复用同一版权重 |
| **Level 2** | 不备份权重池或 KV 池的内容；模型的 `named_buffers()` 另行拷到 CPU，例如某些 RoPE buffer | 先唤醒 `weights` 并恢复这些 buffer；**参数必须由调用方重新加载或同步**，最后再唤醒 `kv_cache` | 新策略权重本来就要同步，或不想为旧权重占用大量主存，而且能接受重新加载的成本 |

Level 2 不是「清空后随便接一个新模型」：原来的引擎结构、张量形状、分片方式等仍然在。只在所用模型、加载器与后端明确支持兼容的原地更新时采用，不兼容就重建引擎。无参数的 `reload_weights` 重载配置指向的原模型权重（需加载器支持），**不会自动读取训练进程的新权重**。更新策略时要走经过验证的权重传输/同步路径，例如 v0.21.0 的[官方 RLHF 指南与示例](https://github.com/vllm-project/vllm/blob/v0.21.0/docs/training/rlhf.md)。

### CuMem allocator：虚拟地址不搬，物理页可以让出去

[v0.21.0 的 Python allocator](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/device_allocator/cumem.py) 通过 PyTorch 可插拔 allocator 和独立 `MemPool` 跟踪分配，记录虚拟指针、分配大小及标签；[GPU worker](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/worker/gpu_worker.py) 为模型加载标记 `weights`，为 KV 分配标记 `kv_cache`。标签是 vLLM 内存池的分类，不是任意 PyTorch 张量名或 GPU 选择器。

1. **睡眠**：Level 1 为权重池分配 CPU `uint8` 备份（可用时用 pinned memory），逐分配调用 `cudaMemcpy` 做 D2H。未选中的分配不拷贝。[CUDA 实现](https://github.com/vllm-project/vllm/blob/v0.21.0/csrc/cumem_allocator.cpp) 对受管范围 `cuMemUnmap` / `cuMemRelease`，保留虚拟地址范围和引擎对象，释放 GPU 物理存储。
2. **醒来**：`cuMemCreate` / `cuMemMap` 把新物理页映射回原虚拟地址。有 CPU 备份才做 H2D；拷回后 allocator 放掉备份张量引用，不保证进程 RSS 会立即等额下降。KV 无备份，重建的是空间而非旧 token 的内容；下一批重新 prefill。对量化 KV，[V1 runner](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/worker/gpu_model_runner.py) 还有唤醒后的初始化逻辑，也不是从 CPU 取回旧 KV。
3. **少做的是冷启动，不是权重拷贝**：进程、CUDA 上下文和模型结构还在；适用的已捕获 CUDA graph、已编译 kernel 可继续复用（见 [vLLM 官方技术文章](https://blog.vllm.ai/2025/10/26/sleep-mode.html)）。首请求的 prefill、可能的额外预热与应用开销，仍需单独计时。

[`torch.cuda.empty_cache()`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.empty_cache.html) 只归还 PyTorch 缓存 allocator 中当前**没被活动张量使用**的块。它不会把还活着的权重卸载、清掉引擎的逻辑 KV 状态或做同地址重映射。vLLM 的 `sleep` 实现里确实也调用了 `empty_cache()`，但它发生在上述受管页备份/释放之后。**训练进程的权重、梯度、优化器状态、激活与 NCCL 资源不受评分器的 `sleep` 控制**；训练端怎样清理临时张量、是否另行做 CPU offload，要由训练框架明确管理。

## 八卡现场：31 GiB 为什么约 1 秒？ {#case}

**案例实测**：启动日志记录 vLLM v0.21.0。下列小样本按同一轮八个引擎的执行器日志重新计算，保留三个小数。首次 sleep 单独列出，避免把冷阶段和稳态混为一谈。

| 既有日志的阶段 | 每卡引擎内范围（秒） | 八卡算术均值（秒） |
|---|---:|---:|
| 初次启动后的首次 sleep | 43.965–53.891 | 51.758 |
| 预检 wake（首次 sleep 之后） | 0.936–1.276 | 1.106 |
| 预检 sleep（预检评分之后） | 0.725–1.163 | 0.925 |
| 训练运行中首个评分波 wake | 1.009–1.207 | 1.126 |
| 训练运行中首个评分波 sleep | 0.889–1.520 | 1.315 |

首次 sleep 明显更慢；现有日志没有给 CPU 分配、拷贝、驱动工作等子阶段的剖析，不能断言慢在哪一步。**约 1 秒说的是已经初始化后的切换**。以 31.33 GiB 除以预检 wake 的八卡平均 1.106 s，得到约 28.3 GiB/s 的**等效单卡吞吐**（H2D 拷贝加重映射、worker RPC 等一起计时，不是 PCIe 微基准）。拷的是 RAM 里现成的权重而非磁盘文件，也没有运行一次推理；另外约 2.04 GiB 的池分配只重建空间，不需要搬回旧内容。训练框架记录的一张卡在正式首波 wake 前后空闲显存从 **52.87 → 19.49 GiB**，差值恰好约等于 allocator 日志中的受管总量。

| 日志口径 | 读数 | 该怎样解读 |
|---|---:|---|
| CuMem 池 | **33.38 GiB** 释放：**31.33 GiB** 备份、**2.04 GiB** 直接丢弃 | 总量与分项各自四舍五入；不要把池账本当 GPU 全卡账本。 |
| 预检评分后的全卡差值 | 每卡 **35.95–38.05 GiB**，均值 **36.73 GiB**；睡后已用 **1.45 GiB** | 约 37–38 GiB 是这类**设备空闲增量**的近似，不是进程级归因。`gpu_worker` 对比 `mem_get_info()` 前后快照；比 CuMem 池多的部分不能仅凭日志拆给缓存、临时块或其他进程。 |
| 训练中首个评分波的全卡快照（示例一张卡） | 评分后 sleep：空闲 **15.56 → 52.87 GiB**；睡后全卡已用 **26.31 GiB** | 两个进程共卡后，睡后全卡已用不等于评分器残留；不要拿这个数与预检的 1.45 GiB 直接相减当精确的训练张量分解。 |

**计时有三层**：

- **引擎内**：[执行器源码](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/executor/abstract.py#L322-L360) 用 `perf_counter` 包住 worker 的 `collective_rpc`。它包含该引擎内的 RPC 路径，不包含应用侧排空/排队、跨八个评分器的等待、真正的生成或打分，也不等于纯 memcpy。
- **八卡并行关键路径**：同阶段的 dispatch 到最晚一个成功返回，不能用平均值，也不能在并发时用八卡时间相加。若八卡严格同起且只算引擎部分，预检样本的 max 给出约 1.276 s / 1.163 s 的 wake / sleep 参考；预检逐卡日志本身不能证明同时开始，实际需测控制器发令和收齐确认的 wall time。
- **阶段与端到端**：训练指标中前两个评分波分别约 **13.95 s、13.91 s**（同波「样本已生成、等待评分」到「该波评分完成」的事件差，不是 GPU 纯推理耗时）。该轮四个波完成后的采集阶段记录约 **449.31 s**（最慢 rank 的采集耗时，包含样本生成与奖励收集）；这也不是一个优化器 step 的时长。只读核对时没有可配对的双机/单机稳态完整 step 样本；**10.7 min、10.9–11.5 min 和节省 45% 都只是先前的假设，不是本次结果**。

## 最小离线 API（v0.21.0） {#offline-api}

下面是可对照[官方 Sleep Mode 文档](https://docs.vllm.ai/en/v0.21.0/features/sleep_mode/)与 [`LLM.sleep/wake_up` 源码](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/entrypoints/llm.py#L1492-L1530) 的单进程、单引擎示例。需在有受支持 GPU、依赖与模型文件的环境运行；本文只做接口静态核对，没有运行 GPU。

```python
from vllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen3-0.6B", enable_sleep_mode=True, max_model_len=1024)
params = SamplingParams(temperature=0, max_tokens=8)
prompt = ["The capital of France is"]

before = llm.generate(prompt, params)[0].outputs[0].text
llm.sleep(level=1)       # generate() 已返回；没有待评分请求
llm.wake_up()           # 同样的权重；KV 内容为空
resumed = llm.generate(prompt, params)[0].outputs[0].text

llm.sleep(level=2)
llm.wake_up(tags=["weights"])
llm.collective_rpc("reload_weights")  # 复用原模型文件，非训练权重同步
llm.wake_up(tags=["kv_cache"])
reloaded = llm.generate(prompt, params)[0].outputs[0].text
print(before, resumed, reloaded)
```

分标签唤醒用于隔开「更新权重的暂态」和「KV 容量」。Level 2 先叫醒 `weights`，完成一致的权重加载，最后叫醒 `kv_cache`；不能把刚重映射的参数当有效权重。`/is_sleeping` 在只醒一个标签后仍可返回 `true`；反过来，它为 `false` 也不验证参数已经正确加载。v0.21.0 的 [V1 core](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/engine/core.py#L677-L733) 在 `wake_up` 后还会恢复调度，**不要拿半唤醒状态当入口闸门**；控制器应自己拒绝新请求，直到两个标签就绪且权重/探针均校验通过。已经部分唤醒时，明确唤醒剩下的标签，不用无参唤醒代替状态检查与故障恢复。

**官方 HTTP 与自定义 HTTP**：官方 `vllm serve --enable-sleep-mode` 加环境变量 `VLLM_SERVER_DEV_MODE=1` 才注册开发用的 `POST /sleep?level=1`、`POST /wake_up`（可用 `?tags=weights`）、`GET /is_sleeping`，文档亦列出用于重新加载的 `POST /collective_rpc`。不要把开发端点暴露给用户。八卡案例讨论的是应用自己的评分服务封装，不是上述官方 HTTP 的跑分。自己包装的评分服务即便内部调用相同 Python 方法，路由、并发、超时、鉴权、完成确认都是自己定义的协议，不应套用官方 URL，也不能把其中一个 HTTP 200 当作八卡都就绪。[官方路由源码](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/entrypoints/serve/sleep/api_router.py)和[同版本 HTTP 测试](https://github.com/vllm-project/vllm/blob/v0.21.0/tests/entrypoints/serve/instrumentator/test_sleep.py)可用于对照。

**版本差异**：[v0.10.2 文档](https://docs.vllm.ai/en/v0.10.2/features/sleep_mode.html)已介绍两级 sleep 与部分 wake，当时文档只支持 CUDA，在线示例使用模块入口；[v0.21.0 文档](https://docs.vllm.ai/en/v0.21.0/features/sleep_mode/)明确写了 CUDA 和 ROCm，并给出 Level 2 原地 `reload_weights` 的完整示例。后者的源码还支持 `level=0` / `tags=["scheduling"]`，只暂停/恢复调度，**不释放显存**；`sleep` 默认 `mode="abort"`，不可假定在途请求自然完成，尤其不能把不同 executor/版本的 `wait` 行为视为一致。生产设计先停收、排空，再切换，不依赖默认模式碰运气。

## 放到 RL 循环里：两边都要交接 {#rl-loop}

以下是控制器伪代码，不是某个训练框架的现成 API。八个评分器是八个独立引擎；如果换成跨卡 TP/PP 的单引擎，发给该引擎一次命令，由它协调 worker，不能自行让一半 worker 先切换。训练 rank 在同一步阶段达成一致；训练 barrier 与评分器状态确认缺一不可，而且 barrier 本身不会清显存。

```text
初始化：评分器完成 warm-up，排空并确认 asleep；训练进程独立初始化
每个 RL step（按需要合并成较大的评分波）：
    所有训练 rank 生成这一波样本      # 评分器必须 asleep
    完成训练侧 GPU 流上的相关工作，交接/暂存样本
    训练端释放不需要的临时张量，保留明确预算过的常驻状态
    所有训练 rank 汇合；控制器逐卡检查 wake 所需的真实空闲显存
    控制器并发请求八个评分器 wake，等八个都成功且 ready
    放行评分；汇总分数，然后停止接收新评分请求并排空在途请求
    控制器并发请求八个评分器 sleep，等八个都确认且显存已交还
    确认成功后通知所有 rank，训练再做 advantage / backward / optimizer step
    任一交接超时、OOM 或状态不明：暂停本步，保持入口关闭，统一失败处理
```

不要在评分尾部提前开 backward，也不要在训练 rank 还持有 unshard/bucket/激活等暂态时提前 wake。对训练侧保留的张量、通信缓冲以及样本/奖励的 GPU 暂存逐项记账。失败时设置有界超时并记录是哪一张卡、哪个阶段失败，避免某些 rank 进入下一次 collective、另一些永远等待；不能用盲目重试把半唤醒状态当成一致状态。

## 预算：先算 HBM，再算 CPU RAM 与总线 {#budget}

**逐卡看峰值，不看平均显存。** 对每张卡分别评估三个时刻：训练峰值（训练常驻 + backward/optimizer/通信暂态 + 睡眠残留）、评分峰值（训练仍常驻 + 评分器权重与 KV + prefill/视觉编码/图执行工作区）、切换峰值（两边来不及释放的暂态，以及 Level 2 更新时的权重 staging）。取三者的最大值，加上各卡实测波动与未归因开销的安全余量，必须仍低于该卡可用显存。首次初始化/编译/捕获也单列峰值；启动能过不等于切换能过，反过来同样成立。可以缩小 KV 容量、上下文上限或评分并发，但每改一项都要重新跑最长输入与最大批次的验收，不能把一次快照的 15 GiB 空闲当成保证。支持 `kv_cache_memory_bytes` 时可直接预算 KV；`gpu_memory_utilization` 不是跨进程的显存配额或互斥锁。

**Level 1 把压力转移到主存。** 每卡约 31.33 GiB，八个独立副本都睡时需要约 **250.64 GiB** 的权重备份，不是 31.33 GiB。要在这个数之外再给训练 CPU offload、DataLoader、模型初始化/加载、运行时和 OS 留余量，并逐 NUMA 节点检查可用内存、容器/cgroup 上限和 pinned-memory 资源。以四卡归属同一 NUMA 节点为例，该节点的备份账面就约 **125.32 GiB**；这是布局示例，不是本机拓扑结论。确认进程/内存亲和性与 GPU PCIe 根端口，监控 `MemAvailable`、驻留内存、跨 socket 流量和 OOM；主机总内存够不代表每个 socket 有足够本地页。

**八卡搬运是节点级账。** 每次全体 sleep/wake 各搬约 250.64 GiB，往返约 501.28 GiB，暂不计其他拷贝。若八卡同步启动并要求 **1.28 s** 内全体恢复，H2D 这一侧就要交付约 **196 GiB/s** 聚合有效带宽；任何协议、映射或等待开销都只会抬高实际链路需求。这是由目标时间反推的预算，不是本例实测的 PCIe 计数。下限同时受单卡链路、共享上游/根端口、NUMA 内存带宽约束，不应拿某张卡的峰值线速乘八，更不能拿 GPU↔GPU 的 NVLink 数字估计 CPU↔GPU。测量时比较单卡与八卡同时搬运的 H2D/D2H，核对协商代际/宽度、CPU 和 GPU 亲和性。如果错峰能削掉突发竞争，要重新测整波 wall time：降低单卡延迟不一定缩短八卡关键路径。

## 验收、排障和不用它的时候 {#acceptance}

- **先验证正确性**：固定输入及生成/评分设置，验收同一版权重下 warm 和 Level 1 wake 后的分数误差在事先约定阈值内；Level 2 则验证训练步号或权重版本/校验，确认全体 worker 同版本，检查最长输入、部分唤醒、单卡失败和请求排空行为。
- **把三套计时都记录下来**：每轮每卡记 sleep/wake 的引擎内耗时、空闲/占用显存及内存峰值；由同一个控制器的单调钟记发令、逐卡确认、首个评分完成、整波完成、恢复训练；训练计时从一次完成的 optimizer update 边界到下一个边界。冷启动单列，稳态多轮报中位数、p95、最大值、失败/重试次数与有效样本吞吐，不以逐卡平均替代同步等待，也不把首轮两次 rollout 事件外推成每步时长。
- **单机、双机要对等比较**：固定模型、精度、样本量/长度分布、评分波策略、训练更新次数、计时边界；区分 wall time、节点·小时、GPU·小时和实际利用率，含冷启动/空闲计费时给出独立口径。若全节点独占，资源消耗按各节点的实际占用时长累计；节省率用 `1 - 单机实测消耗 / 双机实测消耗`，不能用节点数直接推导 45%。

| 看到的现象 | 先查什么 |
|---|---|
| wake 才 OOM / 某一张卡 OOM | 逐卡查 wake 前空闲、训练仍持有的张量，以及两边重叠的瞬时峰值；减 KV 或临时缓冲，不是只加 `empty_cache()`。 |
| sleep 慢、八卡一起更慢、或被系统 OOM kill | 分离第一次与稳态；看 CPU 主存余量、pinned 分配、NUMA 远端流量和 PCIe 共享链路。核对「慢」来自单引擎还是调度/栅栏。 |
| HTTP 返回了却评分异常、卡住或分数漂移 | 确认全部标签及所有 worker 都就绪、Level 2 权重已重载/同步、没有旧前缀或编码缓存被误用；检查应用侧的阶段门控而非只看 200。 |
| sleep 后显存仍高 | 先区分 CuMem 池计数与设备级读数，再和进程级用量交叉核对；训练常驻或池外上下文不由 vLLM 释放。 |

**选择边界**：固定评分器、评分波足够大、训练与评分可串行、主存/PCIe/每卡峰值都有余量，先试 Level 1；每轮本就要替换推理权重且有可靠的原地同步，才考虑 Level 2。评分需要与训练重叠、严格低尾延迟、主存不够、两边常驻加起来已逼近单卡上限，或切换次数过多，优先考虑独立卡/独立节点、分片或缩小评分并发。Sleep/Wake 能减少常驻 GPU 数量的需求，但不能凭空消除搬运、同步和等待；是否更划算，用上面的端到端对照决定。
