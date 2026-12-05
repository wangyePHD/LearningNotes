---
type: survey
tags: ['LLM', 'Fine-tuning']
summary: 'SFT 的损失函数与预训练完全一致（自回归下一词交叉熵），真正决定效果与后续成败的，是用 Chat Template 建立不可伪造的多角色状态机契约、回复侧的数据质量，以及掩码、Batch Size 与学习率联动三类工程细节。'
pageClass: book
---

# 04 · 指令微调（Instruction Fine-Tuning）学习笔记

[← 返回 RLHF Book 目录](./index.md)

> **章节出处**：Nathan Lambert, *RLHF and Post-Training* 第 4 章（[英文原章](https://rlhfbook.com/c/04-instruction-tuning)）
>
> **一句话定位**：SFT 的损失函数与预训练完全一致（自回归下一词交叉熵），真正决定效果与后续成败的，是用 **Chat Template 建立不可伪造的多角色状态机契约**、**回复侧的数据质量**，以及 **掩码、Batch Size 与学习率联动** 三类工程细节。

---

## 一、定位与历史脉络

* **解决的问题**：将只懂“无限续写”的预训练基座，转化为能稳定遵循“指令—回答”协议的交互底座。
* **两条演进源头**：
  1. NLP 从单任务微调转向统一“文本到文本 / 指令化”框架（T5、[FLAN](https://openreview.net/forum?id=gEZrGCozdqR)、[T0](https://openreview.net/forum?id=9Vrb9D0WI4)、[Natural Instructions](https://doi.org/10.18653/v1/2022.acl-long.244)）。
  2. 大模型上下文学习（ICL）展现跨任务泛化潜力后，通过大规模指令样本显式微调将其固化为可靠能力。
* **在整条后训练管线里的作用**：它是 DPO、RLHF、RLVR 的必经地基；**这一步定下的格式、特殊 Token 与边界协议会被后续所有阶段直接沿用**。

---

## 二、聊天模板与指令结构（Chat Template）

### 1. 底层本质：多角色状态机

* 模型只认一维 Token 序列。Chat Template 借助 Tokenizer 词表里注册的**原子 Special Token**（如 ``<|im_start|>``、``<|im_end|>``），把纯文本改造成不可被用户输入伪造的状态机：
  * 见到助手起始标签（如 ``<|im_start|>assistant\n``）→ 切换为回答状态；
  * 生成结束符（如 ``<|im_end|>`` 或 ``<|endoftext|>``）→ 推理引擎截停采样。
* **三种基础角色**：`system`（仅首轮，承载后台约束；现代演进为多层权限的 *Instruction Hierarchy*）、`user`、`assistant`。

### 2. Jinja 模板里的 4 个工程关键点

1. **<span v-pre>`{{ bos_token }}`</span> 对齐与防“双 BOS”**：沿用预训练序列起始习惯；调用 tokenizer 编码已渲染文本时务必设置 `add_special_tokens=False`，避免自动补出第二个 BOS。
2. **`| trim` 与换行 `\n`**：BPE 对空格与换行极敏感，训练与推理哪怕差一个空白字符也会造成分词边界漂移（Tokenization Drift）。
3. **`offset` 与奇偶校验**：强制 `system` 居首且后续严格 `user / assistant` 交替，在预处理阶段直接拦截脏数据。
4. **`add_generation_prompt` 开关**：
   * 训练态设为 `False`：序列化包含完整回复的整条样本；
   * 推理态设为 `True`：在最后一条 `user` 后补出助手起始标签，触发模型续写；同时也是许多框架计算 Prompt Masking 切分位置的锚点。

### 3. 主流模板对比与全链路约束

<!-- 原稿的模板对比表三行均有截断；缺失内容待补。 -->

| 模板家族 | 核心分隔与终止符 | 结构特点 |
| --- | --- | --- |
| **ChatML** | `<\|im_start\|>`、`<\|im_end\|>` | — |
| **[Zephyr](https://openreview.net/forum?id=aKkAwZB6JV)** | `<\|user`… | — |
| **Tülu** | `<\|user`… | — |

* **全链路铁律**：基座模型没有模板，SFT 选定哪套模板就会将其焊死进权重；后续 RL 阶段若推理引擎（如 vLLM）与训练侧模板存在哪怕 1 个 Token 的差异，都会引发 `logprob` 系统性错位。现代思考标签与 Tool Use 本质上都是在这一状态机中继续追加新角色/状态符。

---

## 三、数据与最佳实践（Best Practices）

* **回复（Completion）质量远比 Prompt 重要**：Prompt 会被遮罩，模型吸收的梯度 100% 来自回复侧。
* **约 100 万条 Prompt 是通用底座的甜点区**：足以撑起高质量 RLHF / RLVR 起跑点，继续单纯堆数量边际收益迅速衰减；当前大规模 SFT 主流已由人工小数据集（如 [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots)）转向大规模高质量合成数据（如 Tülu 3）。
* **分布贴合优先**：Prompt 分布与目标下游任务一致，比盲目扩总量更划算。
* **全局管线视角**：若 SFT 后还接偏好优化或 RLVR，模型能够从 SFT 的轻微噪声中恢复，工程精力应优先投向多阶段衔接而非单阶段数据洁癖。

---

## 四、核心实现细节（Implementation Details）

### 1. 损失函数与掩码机制

* **损失函数**：与预训练相同的自回归交叉熵，但只在**完整对话序列**上训练（不像预训练那样把单篇文档硬切跨批次）。
* **Prompt Masking**：遮罩所有 `system` 与 `user` Token（label 置为 `-100`），**仅对 `assistant` 回复及结尾 EOS 计算 Loss**（漏算 EOS 会导致模型学不会停止）。
* **Multi-turn Masking（两种主流策略）**：
  * **只计算最后一轮（Final-turn only）**：遮掉前面全部历史（含早期助手回复）；可通过“展开（unroll）”把 $N$ 轮对话拆成 $N$ 条独立训练样本。适合历史回复质量参差不齐的数据。
  * **只遮用户轮次（Mask user turns only）**：每一轮助手回复全部计入 Loss，数据利用率更高，前提是中间各轮回复质量可靠。

### 2. Batch Size、Sequence Packing 与学习率联动

| 训练阶段与案例 | Batch / 序列组织 | 峰值学习率 |
| --- | --- | --- |
| **OLMo 2 预训练**（7B / 13B） | `1024 / 2048` 行，4096 满行打包 | $3 \times 10^{-4}$ |
| **OLMo 2 SFT**（7B / 13B） | `256` prompts，不打包且遮罩提问 | $1 \times 10^{-5}$ |
| **[Olmo 3](https://arxiv.org/abs/2512.13961) SFT** | 开启 Sequence Packing，有效 Token 增多 | $(5\text{--}8) \times 10^{-5}$ |

* **小 Batch 带来的并发限制**：SFT 数据分布窄、需用小全局 Batch 保住预训练泛化，受单卡最小 micro-batch 约束，单次 SFT 用卡规模远小于预训练；富余算力正好用于并行扫多组学习率与随机种子。
* **学习率规律**：通常比预训练**低 1–2 个数量级**，采用短 Warmup 后线性衰减；开启序列打包提升单步有效 Token 数后，梯度方差减小，可按线性缩放规则适度抬高学习率。实战中通过留出评测集（held-out eval）挑选最优 Checkpoint。

---

## 五、最小验证实验（Sanity Check）

* **代码位置**：随书仓库 `code/instruction_tuning/`
* **模型与数据**：`allenai/OLMo-2-0425-1B` + [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots)（单张 40/80GB 卡全参单次约 5–15 分钟）

```bash
cd code/
uv run python -m instruction_tuning.train --config instruction_tuning/configs/sft_olmo2_1b.yaml
```

* **两个核心验证动作**：
  1. **看相变**：对比第 0 步（胡乱续写、复读提示、吐错角色标签）与几百步后（简洁作答并在 ``<|endoftext|>`` 干净停嘴）。
  2. **扫学习率**：保持其余配置不变，横向对比 `1e-6`、`5e-6`、`5e-5`，直观辨认学习率过小导致的欠拟合与学习率过大导致的“套壳废话（template-shaped slop）”过拟合。
