---
type: paper
tags: ['LLM', 'Diffusion', 'GRPO']
status: reading
group: 'Coding dLLM · 逐篇阅读'
summary: 'DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation'
prev: false
next: false
---

# 02. DiffuCoder（必读）

*DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation*

[阅读 PDF](https://arxiv.org/pdf/2506.20639) · [arXiv](https://arxiv.org/abs/2506.20639) · [返回清单](./coding-reading.md) · [下一篇必读：Dream-Coder →](./dream-coder.md)

## Motivation：允许任意顺序生成，模型真的会这样写代码吗？ {#motivation}

### 一、为什么用扩散模型写代码？

作者在[引言第 2 页](https://arxiv.org/pdf/2506.20639#page=2)从人写代码的习惯出发：

> Intuitively, code generation aligns well with the dLLM paradigm, as writing code often involves non-sequential back and forth refinement.

比如写一个训练函数，我们可能先搭好循环，确定最后要更新参数、返回模型，再回头补中间的计算。下面只是示意，`[MASK]` 代表暂时留空的部分。

```text:no-line-numbers
def train(model, dataloader):
    for batch in dataloader:
        [MASK]
        loss = [MASK]
        [MASK]
        optimizer.step()
    return model
```

标准 AR 解码只能从左到右追加。掩码扩散则允许先确定相隔很远的几处，再根据前后文逐轮补全。这就是作者看好它的两个原因：**全局规划（Global Planning）**和**迭代完善（Iterative Refinement）**。

当时 Mercury、Gemini Diffusion 等商业模型已经展现了代码生成潜力，但开源 dLLM 在代码任务上表现如何、实际怎样生成，仍缺少系统研究。作者于是训练了一个 7B 的代码模型 DiffuCoder，用它来观察生成过程。

### 二、模型能跳着写，实际上会跳着写吗？

> To leverage the benefits of non-autoregressiveness in dLLMs, it is important to understand how non-autoregressive the behavior of current dLLMs actually is.

假设最终答案都是 `A B C D E`，`M` 表示还没填好的位置。只看最终答案，分不清模型走的是哪条路：

```text:no-line-numbers
           先定首尾，再补中间       始终从左到右
初始       M M M M M              M M M M M
第 1 轮    A M M M E              A B M M M
第 2 轮    A M C M E              A B C M M
第 3 轮    A B C D E              A B C D E
```

两边都用了三轮，也都能一轮填多个词。区别在于，左边填 `C` 时已经知道结尾是 `E`，右边还不知道。**能并行填词，不代表模型就摆脱了从左到右的生成习惯。**

![DiffuCoder-Instruct 的一次真实解码：颜色从红到紫表示生成时间由早到晚](./assets/diffucoder-fig1a.png)

*原图：[Figure 1(a)，PDF 第 1 页](https://arxiv.org/pdf/2506.20639#page=1)。采样温度为 1.2，红色最早，紫色最晚。*

看函数末尾的 `return result`：它是浅蓝色，而上面几行循环内部的代码是紫色。也就是说，这次模型先确定了要返回什么，之后才补齐循环里的部分实现。

一个样例只能说明模型**可以**这样做。要知道它**多大程度上**仍按从左到右的顺序生成，就需要量化生成顺序。这引出了后文的 **AR-ness** 指标，以及对生成偏好和采样温度的分析。

### 三、怎样用 RL 提升代码正确率，又不限制生成顺序？

作者回顾了 LLaDA 1.5 的 DPO、d1 和 MMaDA 的 GRPO，指出已有方法有的提升有限，有的依赖小块的半自回归解码（Semi-AR Decoding）：

```text:no-line-numbers
[第 1 块：内部并行] → [第 2 块：内部并行] → [第 3 块：内部并行]
```

如果函数开头和 `return result` 分别在第一块和最后一块，模型就得先写完前面的块，没法像图中那样提前确定结尾。

作者观察到，提高采样温度后，DiffuCoder 不仅会尝试不同的词，还会尝试不同的填空顺序。在实验中，给模型十次机会，至少一次通过测试的比例（pass@10）也提高了。**既然多次尝试能找到更多正确解，能否用 RL 让模型更经常写出这些通过测试的代码，而不必强制它按块从左到右生成？**

这就是标题里的 *Understanding* 和 *Improving* 之间的联系：先研究模型实际怎样写代码，再据此设计适合扩散生成的后训练方法 **Coupled-GRPO**。

## Method：DiffuCoder 是怎么训练出来的？ {#method}

先看一条最能说明问题的曲线。把同一个模型在不同训练阶段的 HumanEval 分数连起来：

```text:no-line-numbers
Qwen2.5-Coder-7B     61.6
         ↓  ① 扩散适配预训练，65B Token
                     39.0
         ↓  ② 高质量代码 Mid-training，再训 65B Token
DiffuCoder-Base      67.1
         ↓  ③ 指令微调，436K 条样本
DiffuCoder-Instruct  72.0
         ↓  ④ Coupled-GRPO，21K 道题
DiffuCoder + RL      73.2
```

**为什么第一次训练 65B Token 后掉了 22.6 分，第二次训练 65B 却涨了 28.1 分？** 这两个阶段加起来就是摘要中的 130B Token，但用的数据很不一样。

![DiffuCoder 论文 Figure 2：左侧是适配预训练、中间训练与指令微调，右侧是 Coupled-GRPO](./assets/diffucoder-fig2.png)

*原图：[§3，Figure 2](https://arxiv.org/pdf/2506.20639#page=4)。先看左侧三列，沿着最下面的 Training Strategy 一行读：前两阶段主要将语料拼接后整段去噪，第三阶段改为保留指令、对回答去噪。右侧的互补掩码留到 §5。*

### Stage 1：从 AR 切换到扩散训练 {#adaptation}

作者加载 Qwen2.5-Coder-7B 的权重，沿用[上一篇 DiffuLLaMA 的适配思路](./diffullama.md#method)做 **Diffusion CPT（继续预训练）**：把输入的一部分词换成 `[MASK]`，训练模型恢复原词，同时逐步允许模型看右边。

#### 注意力退火到底怎么实现？ {#attention-annealing}

先把两种容易混淆的 Mask 分开。假设原文是 `A B C D E`，这一轮送进去的是 `A [M] C [M] E`。

- **Token Mask** 决定哪些词被挖空。这次被遮住的是 `B` 和 `D`。
- **Attention Mask** 决定一个位置能读哪些位置。即使第 1 列能读第 4 列，它读到的也是 `[M]`，不会看到答案 `D`。

[DiffuCoder 附录 B.1](https://arxiv.org/pdf/2506.20639#page=22) 确认，Stage 1 的前 **10,000 个训练步**沿用 DiffuLLaMA 做注意力退火。具体怎样开放右侧连接？看它引用的 DiffuLLaMA 的[进度计算](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/LLaMA-Factory/src/llamafactory/train/ddm/trainer.py#L154-L158)和[掩码构造函数](https://github.com/HKUNLP/DiffuLLaMA/blob/c17e897f6476c174b4623da594e4c65554f1613d/LLaMA-Factory/src/llamafactory/train/ddm/trainer.py#L642-L655)：**保留下三角，对右上角每条连接随机决定是否放开，放开的概率随训练进度上升。**

```text:no-line-numbers
每行 = 发起查询的位置，每列 = 被读取的位置。■ 可读，· 不可读。

起点：因果注意力      第 5,000 步的一次采样     第 10,000 步起：全注意力
   1 2 3 4 5             1 2 3 4 5                1 2 3 4 5
1  ■ · · · ·          1  ■ · ■ · ■             1  ■ ■ ■ ■ ■
2  ■ ■ · · ·          2  ■ ■ · ■ ·             2  ■ ■ ■ ■ ■
3  ■ ■ ■ · ·          3  ■ ■ ■ · ■             3  ■ ■ ■ ■ ■
4  ■ ■ ■ ■ ·          4  ■ ■ ■ ■ ■             4  ■ ■ ■ ■ ■
5  ■ ■ ■ ■ ■          5  ■ ■ ■ ■ ■             5  ■ ■ ■ ■ ■
```

只看中间矩阵第 1 行：它能读到右边的 `C` 和 `E`，却看不到更近的第 2 列。**50% 指每条右侧连接有一半概率开放，不是只能向右看半个窗口。** 每步会重新采样，某条连接这一步可见，下一步也可能关上。

```python
# 按 DiffuLLaMA 参考代码简化，step 从 1 开始；省略 batch 和 padding
p = min(step / 10_000, 1.0)
causal = torch.ones(L, L, dtype=torch.bool).tril()
visible = causal | (torch.rand(L, L) < p)

# 在 softmax 前屏蔽不可见的注意力分数
scores = scores.masked_fill(~visible, float('-inf'))
weights = scores.softmax(dim=-1)
```

这里 `p` 跟着**训练步数**变化；第 2 章的 `t` 是每条样本的**加噪概率**。训练到第 10,000 步后，`p = 1`，仍然会随机采样 `t` 挖空原文。全注意力并不意味着停止加噪。

::: info 论文与代码的边界
[Apple 公开仓库](https://github.com/apple/ml-diffucoder)提供了推理和 RL 代码，未给出 Stage 1 的完整实现。上图和伪代码用 DiffuLLaMA 的公开实现解释退火原理，不能据此确认 Apple 的底层实现逐行相同。上一篇的 DiffuLLaMA 7B 实验直接切到全注意力，DiffuCoder 则明确用了退火。
:::

#### 准备了约 400B Token，为什么只训了 65B？

[附录 Table 3](https://arxiv.org/pdf/2506.20639#page=22) 区分了语料池大小与实际采样比例。代码部分通过 RefineCode 的索引从 Stack v2 取回原文。

| 类型 | 数据来源 | 语料量 | 采样占比 |
| --- | --- | ---: | ---: |
| 代码 | RefineCode / Stack v2 | 330B | 78% |
| 文本 | FineWeb 代码网页、DCLM 子集 | 55B + 33B | 20% |
| 数学 | FineWeb 数学网页（采样权重 3） | 3B | 2% |

Figure 2 的 **Packed Unconditional** 指把文本拼成训练序列，通常整段都可以加噪，不预先指定哪一段是问题、哪一段是回答。Stage 1 的上下文长度是 4096。另有两项小调整：1% 的数据随机截短，练习处理不同长度；另外 1% 随机选一段前缀保留原文，只给后面加噪。

作者也尝试过把第一阶段训得更久，结果四项代码指标都更低，所以选择了 65B 的检查点。正文将长训实验写作 700B，下表按[附录 Table 4](https://arxiv.org/pdf/2506.20639#page=23) 的 720B 标注。

### Stage 2：换一批代码，继续做同一道去噪题 {#mid-training}

**Mid-training 仍是预训练。** 此时没有改成指令问答，也没有引入奖励。主要变化是换用 OpenCoder 约 16B Token 的精选语料，包括算法语料、高质量代码片段和代码教材等合成数据。重复约 4 轮，累计训练约 65B Token，得到 DiffuCoder-Base。

这里的 *annealing data* 是预训练后期使用的精选数据，和前面逐步打开注意力连接的 *attention mask annealing* 是两件事。

| 检查点 | HumanEval | HumanEval+ | MBPP | MBPP+ |
| --- | ---: | ---: | ---: | ---: |
| 原始 Qwen2.5-Coder | 61.6 | 51.8 | 75.9 | 61.4 |
| Stage 1 训 65B，选用 | 39.0 | 31.7 | 48.4 | 38.3 |
| Stage 1 训 720B，未选用 | 31.1 | 23.3 | 38.8 | 31.3 |
| 从 Stage 1 的 65B 出发，再训 16B | 66.5 | 61.0 | 71.9 | 57.1 |
| 同一起点，累计再训 65B | 67.1 | 60.4 | 74.2 | 60.9 |

**最大的变化发生在换数据后的第一轮。** HumanEval 从 39.0 升到 66.5，已经超过原始 AR 的 61.6；再多训约三轮只升到 67.1，HumanEval+ 还略有回落。MBPP 则继续从 71.9 提升到 74.2。这几项任务并不同步。

作者怀疑 Stage 1 的语料质量限制了收益。但两阶段的学习率等配置也变了，不能把这 27.5 个百分点全归因于数据质量。

### Stage 3：SFT 时，哪些词不再加噪？ {#instruction-tuning}

作者用 OpenCoder 的 436K 条指令数据，沿用 Qwen2.5-Coder 的对话模板。沿着 Figure 2 看，训练方式从 **Packed Unconditional** 变成 **Padded Conditional**：一条样本包含指令和回答，保留指令，给回答加噪，并补齐长度。

```text:no-line-numbers
指令（始终可读）   写一个函数，返回两个数的和。
原始回答           def add(a, b): return a + b
带噪回答           def [M](a, b): [M] a + [M]
需要恢复的词           add         return    b
```

这里的 **Conditional Mask** 控制哪些词可以被加噪，不是把注意力重新改回单向。简化为位置选择就是：

```python
# 示意：只展示指令和回答，省略模板、补齐位置与预测对齐
mask = (torch.rand(B, L) < t) & is_response
xt = torch.where(mask, MASK_ID, x0)
```

作者没有一开始就把所有样本都切到这种模式。第 1 个 epoch 逐步引入条件掩码，后 4 个 epoch 使用固定长度 2048，并训练新的 Padding Token 来控制生成长度。论文没有给出第 1 轮过渡的具体概率曲线。

#### 同一批 SFT 数据，为什么作者还要继续做 RL？

看[Table 1](https://arxiv.org/pdf/2506.20639#page=5) 的 `Qwen2.5-Coder+SFT`，而不是官方 `Qwen2.5-Coder-Instruct`。前者才是作者用**相同指令数据**训练的 AR 对照组。

| 指标 | AR：Base → SFT | DiffuCoder：Base → SFT |
| --- | --- | --- |
| HumanEval | 61.6 → 82.9（+21.3） | 67.1 → 72.0（+4.9） |
| HumanEval+ | 51.8 → 75.6（+23.8） | 60.4 → 65.2（+4.8） |
| MBPP | 75.9 → 80.1（+4.2） | 74.2 → 75.1（+0.9） |
| MBPP+ | 61.4 → 66.1（+4.7） | 60.9 → 61.9（+1.0） |
| EvalPlus | 56.6 → 70.9（+14.3） | 60.6 → 63.6（+3.0） |
| 论文报告的平均分 | 52.2 → 61.3（+9.1） | 52.6 → 53.7（+1.1） |

**Base 阶段平均分只差 0.4 分，SFT 后却是 AR 领先 7.6 分。** 这说明在本文的训练方案下，DiffuCoder 从同一批指令数据中得到的收益更小。第三章没有确定原因，这也是作者继续探索 RL 的直接动机。

### Stage 4：用可执行的测试用例提供奖励 {#rl-training}

作者从 AceCoder-87K 中根据参考解法的测试通过率筛题，关注平均通过率低、通过率方差大的题目，最终选出 21K 道有可验证测试用例的难题。训练时从 DiffuCoder-Instruct 出发，每题采样 10 个回答，在 E2B 沙箱运行代码并验证奖励。主表采用训练 1 轮的结果。

| 指标 | SFT | SFT + Coupled-GRPO |
| --- | ---: | ---: |
| HumanEval / HumanEval+ | 72.0 / 65.2 | 73.2 / 68.3 |
| MBPP / MBPP+ | 75.1 / 61.9 | 78.6 / 67.5 |
| EvalPlus | 63.6 | 67.9 |
| BigCodeBench-C Full / Hard | 35.7 / 12.2 | 40.4 / 10.8 |
| 平均分 | 53.7 | 56.5 |

RL 带来了进一步提升，但 BigCodeBench Hard 反而下降。最终平均分 56.5 超过了原始 AR Base 的 52.2，仍低于相同指令数据训练的 AR + SFT 的 61.3。

### 四阶段训练配置速查 {#training-config}

按[附录 B.1，第 22–24 页](https://arxiv.org/pdf/2506.20639#page=22) 记录。正文概述与附录的 GPU 描述有出入，这里采用逐阶段列出的硬件与耗时。

| 配置 | 适配预训练 | Mid-training | SFT | RL |
| --- | --- | --- | --- | --- |
| 训练量 | 65B，100K 步 | 约 65B，约 4 轮 | 436K 条，5 轮 | 21K 题，1 轮 |
| 学习率 | 2e-5 | 1e-5 | 1e-5 | 1e-6 |
| 线性预热 | 20K 步 | 2K 步 | 前 10% | — |
| 实现 | BF16、Full-shard FSDP | 同左 | BF16、ZeRO-2、LLaMA-Factory | Open-R1、E2B |
| GPU | 80 × H100 | 64 × A100 | 64 × H100 | 8 × H100 |
| 实际耗时 | 约 40 小时 | 约 90 小时 | 约 24 小时 | 约 40 小时 |

Stage 1 每张卡每步处理 2 条序列。按满长估算，`80 × 2 × 4096 × 100,000 ≈ 65.5B`。其中前 10K 步在放开注意力连接，前 20K 步还在提高学习率，这两个过程同时进行。

**第三章留下的问题：** 如果不靠小块解码强制模型从左到右写代码，RL 采样时模型到底会先写哪里？这就是第四章要观察的生成行为。
