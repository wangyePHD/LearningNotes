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

## Method · Section 3：DiffuCoder {#method}

这一章没有复杂的数学公式，主要介绍 DiffuCoder 是如何训练出来的，以及训练过程中发现了哪些问题。

我会结合正文和附录 B.1 一起讲，因为附录里有一些非常有价值的训练细节和实验结果。

### 一、整体训练 Pipeline {#pipeline}

📄 [原论文 Section 3，第 4 页](https://arxiv.org/pdf/2506.20639#page=4)

![DiffuCoder 论文 Figure 2：左侧是适配预训练、中间训练与指令微调，右侧是 Coupled-GRPO](./assets/diffucoder-fig2.png)

*Figure 2：DiffuCoder 的四阶段训练流程。我们暂时只关注左边的训练流程，右边的 Coupled-GRPO 在第五章详细学习。*

整个训练流程如下：

```text:no-line-numbers
           Qwen2.5-Coder-7B
                   │
                   ▼
    Stage 1：Adaptation Pre-training
            扩散适配预训练
               65B Tokens
                   │
                   ▼
         Stage 2：Mid-training
             中间训练阶段
               65B Tokens
                   │
                   ▼
           DiffuCoder-Base
                   │
                   ▼
      Stage 3：Instruction Tuning
              指令微调
             436K Samples
                   │
                   ▼
         DiffuCoder-Instruct
                   │
                   ▼
        Stage 4：Coupled-GRPO
              强化学习
              21K Samples
                   │
                   ▼
         DiffuCoder + RL
```

| 阶段 | 训练方式 | 数据量 | 核心目的 |
|---|---|---:|---|
| Stage 1 | Adaptation Pre-training | 65B Tokens | AR → Diffusion |
| Stage 2 | Mid-training | 65B Tokens | 提升代码能力 |
| Stage 3 | SFT | 436K Samples | 提升指令遵循能力 |
| Stage 4 | RL | 21K Samples | 提升代码正确率 |

我们逐个来看。

---

### 二、Stage 1：Adaptation Pre-training {#adaptation}

这一阶段你应该非常熟悉了。

因为它用的就是我们上一篇学习的 **[DiffuLLaMA 的技术路线](./diffullama.md#method)**。

#### 2.1 模型初始化与转换

```text:no-line-numbers
Qwen2.5-Coder-7B-Base
          ↓
继承已有模型参数
          ↓
Causal Attention → Full Attention
          ↓
Next Token Prediction → Masked Diffusion
          ↓
Continued Pre-training
```

这里有一个细节：

DiffuLLaMA 7B 为了使用 FlashAttention 2，放弃了 Attention Mask Annealing。

但是 **DiffuCoder 重新使用了 Attention Mask Annealing，前 10,000 步逐渐开放双向注意力。**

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

#### 2.2 训练数据

📄 [Appendix B.1，Table 3，第 22 页](https://arxiv.org/pdf/2506.20639#page=22)

作者构建了一个约 400B Tokens 的预训练数据池。

| 数据来源 | 数据类型 | 原始 Token 数量 | 采样比例 |
|---|---|---:|---:|
| RefineCode / Stack v2 | Code | 330B | 78% |
| FineWeb Code Page | Text | 55B | 20%（合计） |
| DCLM Subset | Text | 33B | ↑ |
| FineWeb Math Page | Math | 3B | 2% |

最终数据配比：

```text:no-line-numbers
Code    ███████████████████████████████████████  78%
Text    ██████████                               20%
Math    █                                         2%
```

虽然是一个代码模型，但是依然保留了一部分自然语言和数学数据。

数据比例参考了 Qwen2.5-Coder 和 OpenCoder。

*数据处理细节：代码部分通过 RefineCode 的索引从 Stack v2 取回原文。数学网页的采样权重为 3，所以原始 Token 数量占比和训练采样占比不同。*

#### 2.3 训练配置

| 参数 | 配置 |
|---|---|
| 初始化模型 | Qwen2.5-Coder-7B |
| GPU | 80 × H100 |
| 训练时间 | 40 Hours |
| 实际训练 Tokens | 65B |
| Training Steps | 100,000 |
| Context Length | 4096 |
| Batch Size / GPU | 2 |
| Precision | BF16 |
| 分布式训练 | Full-shard FSDP |
| Optimizer | Adam |
| Learning Rate | 2e-5 |
| LR Warmup | 20,000 Steps |
| Attention Mask Annealing | 10,000 Steps |
| LR Schedule | Cosine Decay |

按满长估算，`80 × 2 × 4096 × 100,000 ≈ 65.5B`。前 10K 步在放开注意力连接，前 20K 步还在提高学习率，这两个过程同时进行。

此外，作者还进行了两个比较小的训练策略调整：

- 随机截断 1% 的数据，增强模型处理不同长度输入的能力。
- 对另外 1% 的数据随机选择一个前缀作为条件，保持该前缀不被加噪。

第二个操作可以理解为：

```text:no-line-numbers
普通预训练：

原文      A B C D E F G H
加噪      M B M D M F G M


条件预训练：

原文      A B C | D E F G H
加噪      A B C | M E M G M
          └───┘
        保留前缀
```

---

#### 2.4 一个非常反直觉的实验 ⭐

作者在正文中提到：

> We observed that training with 700B tokens in Stage 1 led to worse performance than using only 65B tokens on the downstream validation sets.

**Stage 1 训练更多的数据，模型性能反而下降了。**

来看具体结果。

📄 [Appendix B.1，Table 4，第 23 页](https://arxiv.org/pdf/2506.20639#page=23)

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---:|---:|---:|---:|
| 原始 Qwen2.5-Coder | **61.6** | **51.8** | **75.9** | **61.4** |
| Stage 1（65B） | 39.0 | 31.7 | 48.4 | 38.3 |
| Stage 1（720B） | 31.1 | 23.3 | 38.8 | 31.3 |

*正文将长训实验写作 700B，表格按附录 Table 4 的 720B 标注。*

注意两个现象：

**第一个：从 AR 转换成 Diffusion 后，代码能力大幅下降。**

HumanEval 从 61.6 掉到了 39.0。

**第二个：继续增加训练数据量并没有解决这个问题。**

训练量增加了约 11 倍，HumanEval 反而从 39.0 掉到了 31.1。

因此作者最终选择了 Early Stopping，只训练 65B Tokens。

##### 为什么会这样？

原文给出的解释比较谨慎：

> With a higher-quality pre-training corpus, we might have reached different conclusions.

作者怀疑与预训练语料的质量有关。

但论文并没有通过严格实验确定具体原因。

**这也就引出了下一个非常重要的阶段——Mid-training。**

---

### 三、Stage 2：Mid-training ⭐ {#mid-training}

我认为这是第三章最值得关注的部分之一。

#### 3.1 什么是 Mid-training？

它是介于 Pre-training 和 Post-training 之间的一个训练阶段。

```text:no-line-numbers
Pre-training
    │
    │ 大规模、通用、相对嘈杂的数据
    ▼
Mid-training
    │
    │ 高质量、精选、针对性更强的数据
    ▼
Post-training
    │
    │ SFT / RL
    ▼
Final Model
```

本质上，它在这里依然属于继续预训练。

没有改变扩散训练目标，主要改变了训练数据和训练配置。

作者将这个阶段称为 **Annealing Phase（退火阶段）**，参考了 OpenCoder 的训练方案。

注意，这里的 Annealing 和之前的 Attention Mask Annealing 不是一回事。

#### 3.2 使用了什么数据？

作者使用了 OpenCoder 提供的约 16B Tokens 高质量代码数据。

主要包括：

- Algorithmic Corpus：算法类语料。
- High-quality Code Snippets：高质量代码片段。
- Code Textbooks：代码教科书。
- Synthetic Data：合成数据。

然后将这些数据重复训练约 4 个 Epoch。

$$
16B\times4\approx65B
$$

#### 3.3 训练配置

| 参数 | Stage 1 | Stage 2 |
|---|---|---|
| 数据 | 大规模混合语料 | 高质量精选代码 |
| 数据池规模 | 约 400B | 约 16B |
| 实际训练量 | 65B | 65B |
| Epoch | 不足一轮 | 约 4 轮 |
| 最大 LR | 2e-5 | 1e-5 |
| Warmup | 20K | 2K |
| GPU | 80 × H100 | 64 × A100 |
| 时间 | 40 Hours | 90 Hours |
| 训练目标 | Masked Diffusion | Masked Diffusion |

*GPU 配置采用附录 B.1 的详细记录，正文笼统描述为 H100。*

#### 3.4 Mid-training 到底有多重要？

直接看实验结果。

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---:|---:|---:|---:|
| 原始 Qwen2.5-Coder | 61.6 | 51.8 | **75.9** | **61.4** |
| Stage 1（65B） | 39.0 | 31.7 | 48.4 | 38.3 |
| Stage 1（720B） | 31.1 | 23.3 | 38.8 | 31.3 |
| Stage 2（16B） | 66.5 | **61.0** | 71.9 | 57.1 |
| Stage 2（65B） | **67.1** | 60.4 | 74.2 | 60.9 |

这个结果非常有意思。

##### HumanEval 性能变化

```text:no-line-numbers
Qwen2.5-Coder     ███████████████████████████████    61.6
                                ↓
Stage 1 (65B)     ████████████████████               39.0
                                ↓
Stage 2 (16B)     █████████████████████████████████  66.5
                                ↓
Stage 2 (65B)     ██████████████████████████████████ 67.1
```

仅仅增加了第一轮 16B Tokens 的高质量 Mid-training：

- HumanEval：39.0 → 66.5，**+27.5**
- HumanEval+：31.7 → 61.0，**+29.3**
- MBPP：48.4 → 71.9，**+23.5**
- MBPP+：38.3 → 57.1，**+18.8**

而且 HumanEval 已经超过了原始 AR 模型。

##### 我的理解

这组实验至少说明，在 DiffuCoder 当前的训练方案下，盲目扩大 Stage 1 的训练量，远不如切换到高质量的 Mid-training 阶段有效。

但还不能把提升完全归因于数据质量，因为两个阶段的学习率、训练进度等因素也发生了变化。

至此，作者得到了：

**DiffuCoder-7B-Base。**

我们之前在 Abstract 看到的 130B Tokens，就是：

$$
\underbrace{65B}_{Stage\ 1}+
\underbrace{65B}_{Stage\ 2}
=130B
$$

---

### 四、Stage 3：Instruction Tuning {#instruction-tuning}

得到 Base Model 之后，作者使用 OpenCoder 的指令数据进行 SFT。

#### 4.1 和预训练有什么区别？

之前的预训练主要是：

```text:no-line-numbers
完整文本：

A B C D E F G H

随机加噪：

A M C M E M G H

计算 Loss：

  ↑   ↑   ↑
```

SFT 则是：

```text:no-line-numbers
          Prompt                  Response
    ┌──────────────┐       ┌──────────────────┐

    A  B  C  D             E  F  G  H  I  J
    A  B  C  D             M  F  M  H  I  M
                           ↑     ↑        ↑

      不进行加噪              加噪并计算 Loss
```

例如：

```python:no-line-numbers
# User Prompt（始终保持干净）
Write a Python function to add two numbers.

# Assistant Response（随机 Mask）
def [MASK](a, b):
    [MASK] a + [MASK]
```

模型需要根据完整的用户指令与部分可见的回答，恢复被遮盖的内容。

作者称其为 Classifier-Free Guidance SFT。

#### 4.2 训练数据

| 配置 | 内容 |
|---|---|
| Dataset | OpenCoder SFT |
| Samples | 436K |
| Epochs | 5 |
| Chat Template | Qwen2.5-Coder |
| Training Strategy | Padded Conditional |

这里对照 Figure 2 可以发现：

- Stage 1、2：Packed Unconditional。
- Stage 3：Padded Conditional。

也就是从主要进行无条件的文本去噪，转向根据用户指令进行条件去噪。

**Packed** 指把文本拼成训练序列，**Padded** 则是将样本补齐到指定长度。

这里的 **Conditional Mask** 控制哪些词可以被加噪，不是把注意力重新改回单向。简化为位置选择就是：

```python
# 示意：只展示指令和回答，省略模板、补齐位置与预测对齐
mask = (torch.rand(B, L) < t) & is_response
xt = torch.where(mask, MASK_ID, x0)
```

作者没有一开始就把所有样本都切到这种模式。第 1 个 epoch 逐步引入条件掩码，后 4 个 epoch 使用固定长度 2048，并训练新的 Padding Token 来控制生成长度。论文没有给出第 1 轮过渡的具体概率曲线。

---

#### 4.3 SFT 阶段发现了一个新问题 ⭐

作者使用了相同的 SFT 数据，分别训练：

- 原始 Qwen2.5-Coder（AR）
- DiffuCoder（Diffusion）

结果如下。

📄 [Table 1，第 5 页](https://arxiv.org/pdf/2506.20639#page=5)

*这里的 AR + SFT 对应 `Qwen2.5-Coder+SFT`，而不是官方 `Qwen2.5-Coder-Instruct`。前者才是作者用相同指令数据训练的 AR 对照组。*

| Benchmark | AR Base | AR + SFT | DLM Base | DLM + SFT |
|---|---:|---:|---:|---:|
| HumanEval | 61.6 | **82.9** | 67.1 | 72.0 |
| HumanEval+ | 51.8 | **75.6** | 60.4 | 65.2 |
| MBPP | 75.9 | **80.1** | 74.2 | 75.1 |
| MBPP+ | 61.4 | **66.1** | 60.9 | 61.9 |
| EvalPlus | 56.6 | **70.9** | 60.6 | 63.6 |
| Average | 52.2 | **61.3** | 52.6 | 53.7 |

单独看 SFT 带来的提升：

| Benchmark | AR 提升 | Diffusion 提升 |
|---|---:|---:|
| HumanEval | +21.3 | +4.9 |
| HumanEval+ | +23.8 | +4.8 |
| MBPP | +4.2 | +0.9 |
| MBPP+ | +4.7 | +1.0 |
| EvalPlus | +14.3 | +3.0 |
| Average | **+9.1** | **+1.1** |

发现问题了吗？

```text:no-line-numbers
                 Base          SFT
                  │             │
AR               52.2 ───────→ 61.3  (+9.1)

Diffusion        52.6 ───────→ 53.7  (+1.1)
```

明明 Base Model 阶段两者能力基本相当。

甚至在 HumanEval 上，DiffuCoder 的起点还更高。

**但是经过相同数据的 SFT 之后，AR 模型获得了远大于 Diffusion 模型的性能提升。**

作者在正文中明确指出：

> This improvement gap between AR and dLLMs at the instruction-tuning stage motivates us to explore RL-based post-training methods.

正是这种指令微调阶段的性能提升差距，促使作者进一步探索基于强化学习的后训练方法。

---

### 五、Stage 4：Coupled-GRPO {#rl-training}

这个阶段第三章只是简单介绍，详细技术留到第五章。

| 配置 | 内容 |
|---|---|
| 初始化 | DiffuCoder-Instruct |
| Dataset | AceCoder-87K |
| 筛选后数据 | 21K 困难样本 |
| Reward 依据 | 可验证的代码测试用例 |
| RL Algorithm | Coupled-GRPO |
| Codebase | Open-R1 |

作者从 AceCoder-87K 中根据参考解法的测试通过率筛题，关注平均通过率低、通过率方差大的题目，最终选出 21K 道有可验证测试用例的难题。训练时从 DiffuCoder-Instruct 出发，每题采样 10 个回答，在 E2B 沙箱运行代码并验证奖励。主表采用训练 1 轮的结果。

最终结果：

| Benchmark | SFT | SFT + RL |
|---|---:|---:|
| HumanEval | 72.0 | **73.2** |
| HumanEval+ | 65.2 | **68.3** |
| MBPP | 75.1 | **78.6** |
| MBPP+ | 61.9 | **67.5** |
| EvalPlus | 63.6 | **67.9** |
| Average | 53.7 | **56.5** |

RL 确实带来了进一步提升。

不过在综合平均分上，依然没有追上使用相同 SFT 数据训练的 AR 模型。

*分项看，BigCodeBench-C Full 从 35.7 提升到 40.4，Hard 则从 12.2 降到 10.8。*

#### 四阶段训练配置速查 {#training-config}

按[附录 B.1，第 22–24 页](https://arxiv.org/pdf/2506.20639#page=22) 记录。正文概述与附录的 GPU 描述有出入，这里采用逐阶段列出的硬件与耗时。

| 配置 | 适配预训练 | Mid-training | SFT | RL |
| --- | --- | --- | --- | --- |
| 训练量 | 65B，100K 步 | 约 65B，约 4 轮 | 436K 条，5 轮 | 21K 题，1 轮 |
| 学习率 | 2e-5 | 1e-5 | 1e-5 | 1e-6 |
| 线性预热 | 20K 步 | 2K 步 | 前 10% | — |
| 实现 | BF16、Full-shard FSDP | 同左 | BF16、ZeRO-2、LLaMA-Factory | Open-R1、E2B |
| GPU | 80 × H100 | 64 × A100 | 64 × H100 | 8 × H100 |
| 实际耗时 | 约 40 小时 | 约 90 小时 | 约 24 小时 | 约 40 小时 |

---

### 六、第三章总结：完整的性能演化 {#performance-summary}

我觉得可以用这一张表概括整个第三章的训练过程。

| 训练阶段 | HumanEval | 相对上一阶段 |
|---|---:|---:|
| Qwen2.5-Coder-7B | 61.6 | — |
| Stage 1：Diffusion CPT | 39.0 | 🔴 −22.6 |
| Stage 2：Mid-training | 67.1 | 🟢 +28.1 |
| Stage 3：SFT | 72.0 | 🟢 +4.9 |
| Stage 4：RL | 73.2 | 🟢 +1.2 |
| 对照组：Qwen2.5-Coder + SFT | 82.9 | — |

第三章最值得记住的三个发现：

1. **AR-to-Diffusion 的转换过程中，可能出现明显的能力损失。** 增加普通预训练数据量不一定能解决这个问题。
2. **高质量 Mid-training 非常重要。** 它帮助 DiffuCoder 恢复了代码能力，甚至在部分任务上超过原始 AR 模型。
3. **Diffusion 模型从 SFT 中获得的收益明显弱于 AR 模型。** 这成为作者进一步研究强化学习的直接动机。

不过作者并没有立刻开始设计 RL 算法，而是先退一步思考：

**既然我们要对 Diffusion 模型进行强化学习，那么它究竟是按照什么顺序生成代码的？它的探索空间与 AR 模型有什么区别？**

这就自然过渡到了第四章——**Understanding Mask Diffusion Models Based on DiffuCoder**。
