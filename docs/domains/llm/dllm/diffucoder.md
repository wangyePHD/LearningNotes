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

## 第四章：Understanding Mask Diffusion Models Based on DiffuCoder（基于 DiffuCoder 理解掩码扩散模型） {#decoding}

这一章非常有意思。前三章主要是在构建模型，而这一章作者真正开始研究扩散语言模型的生成机制。

我会结合论文原图、具体的 Token 生成示例、实验结果以及附录进行讲解。

### 一、这一章究竟想研究什么？ {#decoding-questions}

📄 [原论文 Section 4，第 5–8 页](https://arxiv.org/pdf/2506.20639#page=5)

在正式开始之前，我们先思考一个问题。

我们之前一直说，Diffusion Language Model 相比 AR 模型最大的区别之一，就是它可以任意顺序生成 Token。

但是，**允许模型任意顺序生成，是否意味着模型真的会任意顺序生成？**

假设我们希望生成以下序列：

```text:no-line-numbers
A B C D E F G H
```

理论上，我们期待的是：

```text:no-line-numbers
Step 0    M M M M M M M M
Step 1    A M M M M M M H
Step 2    A M M D M M G H
Step 3    A B M D M F G H
Step 4    A B C D E F G H
```

但实际上，模型可能是这样生成的：

```text:no-line-numbers
Step 0    M M M M M M M M
Step 1    A B M M M M M M
Step 2    A B C D M M M M
Step 3    A B C D E F M M
Step 4    A B C D E F G H
```

甚至可能是：

```text:no-line-numbers
Step 0    M M M M M M M M
Step 1    A M M M M M M M
Step 2    A B M M M M M M
Step 3    A B C M M M M M
Step 4    A B C D M M M M
...
Step 8    A B C D E F G H
```

第三种情况虽然使用的是 Diffusion 模型，但生成顺序实际上已经和 AR 一样了。

目前许多 dLLM 为了保证生成质量，都会采用：

- Low-confidence Remasking（低置信度重新掩码）。
- Semi-AR Decoding（半自回归解码）。
- Diffusion Steps 等于 Generation Length。

最后一种设置在本文的解码方案中意味着每一步只确定一个 Token。

那么就产生了一个非常值得研究的问题：

**我们费了这么大的力气，把 AR 模型改造成扩散模型，它到底有没有真正摆脱自回归生成的习惯？**

因此，作者希望回答以下三个问题：

| 研究问题 | 具体内容 |
|---|---|
| Q1 | dLLM 的实际生成顺序与 AR 有什么区别？ |
| Q2 | 数学、代码等不同类型的数据，会影响生成顺序吗？ |
| Q3 | 随着预训练、Mid-training、SFT、RL 的进行，生成顺序会发生怎样的变化？ |

为了回答这些问题，首先需要设计一个能够衡量生成顺序的指标。

---

### 二、Section 4.1：Autoregressive-ness in Generation {#ar-ness}

**如何定量衡量一个扩散模型有多像 AR 模型？**

作者提出了两个指标：

- **Local AR-ness：局部自回归程度。**
- **Global AR-ness：全局自回归程度。**

这两个指标非常简单，但是设计得很巧妙。

#### 2.1 先理解一下模型究竟是怎么选择生成位置的

假设我们需要生成五个 Token。

```text:no-line-numbers
位置       1     2     3     4     5
输入       M     M     M     M     M
```

经过一次 Transformer Forward，模型会同时预测所有位置的 Token。

假设预测结果如下：

| 位置 | 预测 Token | Confidence |
|---|---|---:|
| 1 | A | 0.85 |
| 2 | B | 0.32 |
| 3 | C | 0.45 |
| 4 | D | 0.21 |
| 5 | E | **0.96** |

如果我们采用 Low-confidence Remasking，并且每一步只确定一个 Token，那么就会保留置信度最高的位置。

```text:no-line-numbers
模型预测      A    B    C    D    E
置信度       .85  .32  .45  .21  .96
                                  ↑
重新 Mask     M    M    M    M    E
```

下一轮重新进行预测。

```text:no-line-numbers
输入          M    M    M    M    E
模型预测      A    B    C    D    -
置信度       .92  .41  .57  .68   -
              ↑
重新 Mask     A    M    M    M    E
```

假设最终的生成过程是：

```text:no-line-numbers
Step 0    M M M M M
Step 1    M M M M E
Step 2    A M M M E
Step 3    A B M M E
Step 4    A B M D E
Step 5    A B C D E
```

那么我们就可以记录下每一步实际确定的 Token 位置：

$$
P=[5,1,2,4,3]
$$

而标准 AR 模型的生成位置始终是：

$$
P_{AR}=[1,2,3,4,5]
$$

**作者的 AR-ness 指标，本质上就是研究这个位置序列 $P$ 的规律。**

它不关心生成的具体 Token 是什么，而是关心 Token 是按照什么顺序生成的。

---

#### 2.2 Local AR-ness：是否连续预测下一个 Token？ {#local-ar-ness}

先看论文原图。

![Figure 3 右侧：首次去噪的置信度分布，以及 Local 和 Global AR-ness 的填空示例](./assets/diffucoder-fig3-right.png)

*[Figure 3 右侧原图](https://arxiv.org/pdf/2506.20639#page=6)。我们先只看下面的 (b)，上面的 (a) 是后面要讲的 Entropy Sink。*

假设当前已经生成的内容是：

```text:no-line-numbers
[M] love dogs and [M]
```

并且上一步刚刚生成的 Token 是 `and`。

那么下一步有两个选择：

```text:no-line-numbers
选择一：

[M] love dogs and cats
                  ↑
            紧接着上一个位置


选择二：

 I  love dogs and [M]
 ↑
回到最左边填空
```

对于 Local AR-ness 来说：

- 选择一：符合 AR 的局部生成规律。
- 选择二：不符合 AR 的局部生成规律。

因为它只关心：

**你这一次生成的位置，是不是上一次生成位置的下一个位置？**

##### 举个具体例子

假设生成顺序为：

```text:no-line-numbers
P = [3, 4, 5, 1, 2, 6]
```

对应的生成过程：

```text:no-line-numbers
Step 0    M M M M M M
Step 1    M M C M M M
Step 2    M M C D M M
Step 3    M M C D E M
Step 4    A M C D E M
Step 5    A B C D E M
Step 6    A B C D E F
```

我们逐步判断：

| 上一个生成位置 | 当前生成位置 | 是否连续向右？ |
|---:|---:|---|
| 3 | 4 | ✅ |
| 4 | 5 | ✅ |
| 5 | 1 | ❌ |
| 1 | 2 | ✅ |
| 2 | 6 | ❌ |

如果只统计具有前一步的五次转移，那么：

$$
\text{Local AR-ness@1}=\frac{3}{5}=60\%
$$

##### 那么 @k 是什么意思？

@k 用于衡量模型维持连续生成的能力。

| 指标 | 判断条件 | 示例 |
|---|---|---|
| Local AR-ness@1 | 连续向右生成一步 | 3 → 4 |
| Local AR-ness@2 | 连续向右生成两步 | 3 → 4 → 5 |
| Local AR-ness@3 | 连续向右生成三步 | 3 → 4 → 5 → 6 |
| Local AR-ness@4 | 连续向右生成四步 | 3 → 4 → 5 → 6 → 7 |

显然，随着 k 增大，要求会越来越严格。

因此：

**Local AR-ness 通常随着 k 的增加而下降。**

简化的计算代码：

```python
def local_arness(order, k=1):
    count = 0

    for t in range(k, len(order)):
        window = order[t-k:t+1]

        if all(window[i+1] == window[i] + 1
               for i in range(k)):
            count += 1

    return count / (len(order) - k)
```

这里为了直观理解，采用有效窗口数量作为分母。[论文附录 A.2](https://arxiv.org/pdf/2506.20639#page=19) 的公式写的是按总步数 $T$ 归一化，首 k 步的边界处理需要相应约定。

---

#### 2.3 Global AR-ness：是否优先填充最左边的空位？ {#global-ar-ness}

Global AR-ness 关注的是另外一件事情。

还是刚才的例子：

```text:no-line-numbers
[M] love dogs and [M]
```

假设上一步生成的是 `and`。

```text:no-line-numbers
Local AR-ness 偏好的选择：

[M] love dogs and cats
                  ↑


Global AR-ness 偏好的选择：

 I  love dogs and [M]
 ↑
```

Global AR-ness 根本不关心上一步生成了什么位置。

它只关心：

**在当前所有尚未填充的 MASK 中，你是不是优先填充最左边的那个？**

##### 举个具体例子

假设生成顺序还是：

```text:no-line-numbers
P = [3, 4, 5, 1, 2, 6]
```

| Step | 剩余 Mask 位置 | 当前选择 | 是否选择最左边？ |
|---|---|---:|---|
| 1 | 1, 2, 3, 4, 5, 6 | 3 | ❌ |
| 2 | 1, 2, 4, 5, 6 | 4 | ❌ |
| 3 | 1, 2, 5, 6 | 5 | ❌ |
| 4 | 1, 2, 6 | 1 | ✅ |
| 5 | 2, 6 | 2 | ✅ |
| 6 | 6 | 6 | ✅ |

因此：

$$
\text{Global AR-ness@1}=\frac{3}{6}=50\%
$$

##### Global AR-ness@k 又是什么？

假设当前剩余的 Mask 位置是：

```text:no-line-numbers
[2, 5, 7, 8, 10]
```

| 指标 | 符合条件的位置 |
|---|---|
| Global AR-ness@1 | 2 |
| Global AR-ness@2 | 2、5 |
| Global AR-ness@3 | 2、5、7 |
| Global AR-ness@4 | 2、5、7、8 |

k 越大，判断条件越宽松。

因此：

**Global AR-ness 随着 k 的增加而上升或保持不变。**

简化代码：

```python
def global_arness(order, k=1):

    remaining = sorted(order)
    count = 0

    for pos in order:

        if pos in remaining[:k]:
            count += 1

        remaining.remove(pos)

    return count / len(order)
```

---

#### 2.4 为什么需要两个指标？⭐

这是理解这一节最关键的地方。

考虑以下三种生成顺序。

##### 情况 A：标准 AR

```text:no-line-numbers
1 → 2 → 3 → 4 → 5 → 6 → 7 → 8
```

- Local AR-ness 高。
- Global AR-ness 高。

##### 情况 B：先写后半段，再写前半段

```text:no-line-numbers
5 → 6 → 7 → 8 → 1 → 2 → 3 → 4
```

```text:no-line-numbers
M M M M E M M M
M M M M E F M M
M M M M E F G M
M M M M E F G H
A M M M E F G H
A B M M E F G H
A B C M E F G H
A B C D E F G H
```

- Local AR-ness 很高，因为每个局部片段内部基本连续。
- Global AR-ness 相对较低，因为不优先生成最左边的内容。

##### 情况 C：高度非顺序生成

```text:no-line-numbers
5 → 2 → 8 → 4 → 7 → 3 → 1 → 6
```

- Local AR-ness 低。
- Global AR-ness 低。

所以，两个指标衡量的维度是不同的。

| 指标 | 核心问题 |
|---|---|
| Local AR-ness | 是否具有局部连续生成的习惯？ |
| Global AR-ness | 是否具有整体从左到右生成的习惯？ |

一个模型完全可以在局部遵循 AR 的生成规律，同时在全局进行非顺序生成。

这对代码生成尤其有意义，因为代码可能先确定某个局部模块，再跳转到另一个模块，而每个模块内部仍然具有很强的顺序依赖。

---

### 三、Section 4.2：Decoding Analysis {#decoding-analysis}

设计好指标之后，作者开始真正做实验。

📄 [原论文 Figure 3、Figure 4，第 6 页](https://arxiv.org/pdf/2506.20639#page=6)

#### 3.1 实验设置

| 参数 | 设置 |
|---|---|
| 模型 | LLaDA、Dream、DiffuCoder |
| 解码策略 | Low-confidence Remasking |
| Sequence Length | 512 |
| Diffusion Steps | 512 |
| 数学任务 | GSM8K，8-shot |
| 代码任务 | HumanEval，Zero-shot |

注意：

这里特意设置了：

$$
\text{Diffusion Steps}=\text{Sequence Length}=512
$$

也就是说，每一步只确定一个 Token。

**作者此时不是为了研究并行生成速度，而是为了排除并行生成的干扰，单独研究模型选择生成位置的规律。**

---

#### 3.2 实验一：从零训练和从 AR 转换的模型，有什么区别？

作者比较了两条技术路线：

| 模型 | 模型来源 |
|---|---|
| LLaDA | 从零训练的 dLLM |
| Dream | 从 AR 模型转换 |
| DiffuCoder | 从 AR 模型转换 |

看 [Figure 3 左侧四张曲线图](https://arxiv.org/pdf/2506.20639#page=6)。

![Figure 3 左侧：上排是 Local，下排是 Global；左列是 LLaDA，右列是从 AR 适配的模型。橙色实线代表代码，粉色虚线代表数学](./assets/diffucoder-fig3-left.png)

其中 Adapted DLM 在数学任务上使用 Dream，代码任务上使用 DiffuCoder Stage 1（65B）。

按照原图读数，下面以代码生成任务为例：

| 指标 | LLaDA | DiffuCoder Stage 1 |
|---|---:|---:|
| Local AR-ness@1 | 约 0.24 | 约 0.67 |
| Global AR-ness@1 | 约 0.15 | 约 0.26 |

以上是根据曲线读取的近似值。

作者得到了两个结论。

##### 结论一：dLLM 的确具有非自回归生成能力

因为标准 AR 的两个指标理论上都是 100%。

而扩散模型并不总是选择：

- 上一个 Token 的下一个位置。
- 当前最左边的 Mask 位置。

这说明它确实具备更灵活的生成顺序。

##### 结论二：从 AR 转换的模型，具有更强的 AR 偏好

原文：

> Empirically, adapted dLLMs tend to exhibit stronger AR-ness than those trained from scratch.

直观理解就是：

```text:no-line-numbers
从零训练的 dLLM：

Random Initialization
          ↓
Diffusion Training
          ↓
较弱的 AR 偏好


从 AR 转换的 dLLM：

AR Pre-training
          ↓
已经学习大量从左到右的依赖关系
          ↓
Diffusion Training
          ↓
仍然保留较强的 AR 偏好
```

作者认为，这可能是因为模型继承了原始 AR 预训练中学习到的从左到右的 Token 依赖关系。

不过这不是严格控制所有变量的实验，因此不能把全部差异都归因于初始化方式。

---

#### 3.3 实验二：数学和代码的生成顺序一样吗？

作者发现：

> Code generation has a lower mean and higher variance in global AR-ness.

即代码生成具有：

- 更低的 Global AR-ness 平均值。
- 更高的 Global AR-ness 方差。

这意味着模型在写代码时，更容易先生成靠后的 Token，把某些靠前的位置留到最后再填。

##### 为什么数学和代码会有这种差异？

作者给出的解释是，数学推理通常具有较强的顺序性。

例如：

```text:no-line-numbers
已知条件
    ↓
推导中间变量
    ↓
代入公式
    ↓
计算结果
    ↓
最终答案
```

而代码具有更明显的结构性。

例如：

```python
def calculate_sum(numbers):
    [MASK]

    for num in numbers:
        [MASK]

    return total
```

即使中间的逻辑还没有完成，也可以先确定：

```python
return total
```

再回过头来补：

```python
total = 0
```

以及：

```python
total += num
```

因此，代码更容易出现全局非顺序、局部连续的生成模式。

注意，这是作者对实验现象的解释，并非已经证明模型具备了真正的全局规划能力。

---

#### 3.4 实验三：不同训练阶段如何改变 AR-ness？⭐⭐⭐ {#ar-ness-stages}

我认为这是第四章最值得关注的实验之一。

📄 [Figure 4，第 6 页](https://arxiv.org/pdf/2506.20639#page=6)

![Figure 4：随着扩散适配预训练、Mid-training、SFT 和强化学习进行，Local 与 Global AR-ness 的变化](./assets/diffucoder-fig4.png)

作者把我们第三章刚刚学习的四个训练阶段全部拿出来，观察 AR-ness 是怎么变化的。

原图由两行四列组成：

```text:no-line-numbers
              Stage 1     Stage 2     Stage 3       Stage 4
               CPT         Mid          SFT           RL

Local          曲线图       曲线图       曲线图        曲线图

Global         曲线图       曲线图       曲线图        曲线图
```

##### Stage 1：Adaptation Pre-training

比较两个不同的检查点：

- 65B Tokens
- 约 700B Tokens

作者发现：

**随着 Stage 1 训练量增加，模型的 AR-ness 反而上升了。**

同时，结合[第三章的实验](./diffucoder.md#adaptation)：

| 模型 | AR-ness | HumanEval |
|---|---|---:|
| Stage 1（65B） | 相对较低 | 39.0 |
| Stage 1（720B） | 相对较高 | 31.1 |

也就是说：

```text:no-line-numbers
更多的普通扩散预训练
          ↓
更强的自回归生成偏好
          ↓
与此同时，代码性能反而下降
```

这里非常反直觉。

我们原本可能认为，扩散预训练时间越长，模型就会逐渐摆脱原始 AR 模型的生成习惯。

但实际结果并非如此。

作者怀疑这与数据质量有关，尚未给出确定解释。

##### Stage 2：Mid-training

换成高质量代码数据之后，作者观察到：

- 第一轮训练后，模型具有非常强的 AR 偏好。
- 随着进一步训练，AR-ness 开始下降。
- 部分代码任务的性能继续提升。

| 模型 | HumanEval | MBPP |
|---|---:|---:|
| Stage 2（16B，约 1 Epoch） | 66.5 | 71.9 |
| Stage 2（65B，约 4 Epoch） | 67.1 | 74.2 |

作者认为，随着模型反复学习高质量数据，它开始捕获超越纯 AR 顺序的 Token 依赖关系。

##### Stage 3：Instruction Tuning

类似的现象也出现在 SFT 阶段。

| 模型 | HumanEval |
|---|---:|
| SFT 1 Epoch | 67.1 |
| SFT 5 Epoch | 72.0 |

随着指令训练的进行，模型性能提升，部分 AR-ness 指标出现下降，不过整体仍然维持较强的自回归偏好。

##### Stage 4：Coupled-GRPO

这里出现了一个很有意思的现象。

经过强化学习后：

- Global AR-ness 明显下降，尤其是 Global AR-ness@1。
- Local AR-ness 仍然很高，部分指标甚至有所上升。
- 代码生成性能得到提升。
- 减少推理步数时，部分基准的性能损失更小。

特别注意前两点。

这说明模型并不是简单地让所有 Token 的生成顺序都变得更加随机。

它可能表现出这样一种模式：

```text:no-line-numbers
RL 之前：

1 → 2 → 3 → 4 → 5 → 6 → 7 → 8


RL 之后（示意）：

5 → 6 → 7 → 8 → 1 → 2 → 3 → 4
```

仍然保留局部连续性，但是全局生成顺序更加自由。

这是我根据两个指标变化给出的直观解释。

##### 这一组实验的核心 Insight

**AR-ness 并不是由模型架构完全决定的，它还会随着训练数据、训练阶段和优化方法发生变化。**

同时，AR-ness 并不是越低越好。

过强的顺序依赖会限制并行解码空间，但适当的顺序依赖又可能帮助模型保证局部代码的连贯性。

---

### 四、Entropy Sink：为什么扩散模型依然偏好从左到右？⭐⭐⭐ {#entropy-sink}

这是这篇论文发现的一个重要现象。

我们之前已经知道：

- 模型使用 Full Attention。
- 每个位置都可以看到其他位置。
- 理论上允许任意顺序生成。
- 但是实际上仍然存在明显的 AR 偏好。

**为什么？**

作者决定直接观察模型第一次 Forward 时，每个位置的 Confidence。

#### 4.1 实验是怎么做的？

假设用户输入一个 Prompt：

```text:no-line-numbers
Write a Python function to add two numbers.
```

模型初始化为：

```text:no-line-numbers
         Prompt                Completion
    ┌──────────────┐    ┌─────────────────────┐

    Write a ...         M M M M M M M M M M
```

注意，此时回答部分全部是 MASK。

模型还没有生成任何回答 Token。

然后执行一次 Forward：

```python
logits = model(input_ids).logits
```

得到所有位置的预测概率分布。

假设我们用最大预测概率作为 Confidence 的示意：

```python
probs = logits.softmax(dim=-1)

confidence = probs.max(dim=-1).values
```

此时，我们就可以观察：

**模型在完全没有生成回答的情况下，对哪些位置最有把握？**

---

#### 4.2 作者发现了什么？

重新看一下 Figure 3(a)。

![Figure 3(a)：首步去噪时，LLaDA 的最大概率和 Dream 的负熵在靠近前缀的位置更高](./assets/diffucoder-fig3-right.png)

这次我们看上面的两张图。

- 第一张：LLaDA。
- 第二张：Dream。
- 横轴：待生成序列中的 Token 位置。
- 纵轴：模型对当前位置预测的置信程度。

LLaDA 使用概率相关的置信度，Dream 使用负熵。

作者发现，置信度呈现出一个非常明显的 **L 型分布**。

可以简化成：

```text:no-line-numbers
Confidence
    ↑
1.0 │ █
    │ █
0.8 │ █ █
    │ █ █
0.6 │ █ █ █
    │ █ █ █
0.4 │ █ █ █ █
    │ █ █ █ █
0.2 │ █ █ █ █ █ █ █ █ █ █ █ █ █ █ █
    └──────────────────────────────────→
      1 2 3 4 5 6 7 8 9 ...       512
                 Token Position
```

越靠近 Prompt 的位置，模型通常越有信心。

而远处的 Token，置信度整体更低。

作者将这个现象称为：

**Entropy Sink（熵汇）。**

---

#### 4.3 为什么会产生 Entropy Sink？

先直观理解一下什么是 Entropy。

假设模型需要预测：

```python
def add(a, b):
    [MASK]
```

模型预测结果：

| Token | 概率 |
|---|---:|
| return | 0.95 |
| if | 0.02 |
| for | 0.02 |
| 其他 | 0.01 |

模型非常确定应该生成 `return`。

这就是低熵。

而如果模型需要预测回答中很远的一个位置：

```text:no-line-numbers
def add(a, b):
    [M] [M] [M] [M] ... [M]
                         ↑
```

预测结果可能是：

| Token | 概率 |
|---|---:|
| a | 0.20 |
| b | 0.18 |
| + | 0.15 |
| return | 0.12 |
| 其他 | 0.35 |

模型没有把握。

这就是高熵。

对于概率分布而言，熵的计算方式为：

$$
H(p)=-\sum_i p_i\log p_i
$$

你只需要记住：

| 状态 | Entropy | Confidence |
|---|---|---|
| 模型非常确定 | 低 | 高 |
| 模型非常不确定 | 高 | 低 |

Dream 使用负熵作为置信度：

$$
\text{Confidence}=-H(p)
$$

因此负熵越接近 0，代表模型越确定。

---

#### 4.4 Entropy Sink 如何导致 AR 偏好？

这是整个现象最重要的逻辑。

假设初始状态为：

```text:no-line-numbers
Prompt | M    M    M    M    M    M
```

第一次 Forward：

```text:no-line-numbers
位置       1     2     3     4     5     6
置信度    .95   .52   .31   .24   .20   .18
           ↑
         选择位置1
```

得到：

```text:no-line-numbers
Prompt | A    M    M    M    M    M
```

第二次 Forward，已经生成的 A 又为后面的位置提供了新的上下文。

```text:no-line-numbers
位置       1     2     3     4     5     6
置信度     -    .93   .48   .29   .21   .18
                 ↑
               选择位置2
```

第三次：

```text:no-line-numbers
Prompt | A    B    M    M    M    M

置信度     -     -    .91   .46   .28   .21
                       ↑
                     选择位置3
```

最终：

```text:no-line-numbers
A → AB → ABC → ABCD → ABCDE
```

发现没有？

**即使我们没有人为施加 Causal Attention，模型也可能自然地表现出从左到右的生成行为。**

整个逻辑是：

```text:no-line-numbers
接近已有上下文的位置
          ↓
预测不确定性更低
          ↓
Confidence 更高
          ↓
Low-confidence Remasking 优先保留这些位置
          ↓
形成新的连续上下文
          ↓
继续优先预测相邻 Token
          ↓
表现出 AR Bias
```

这就是作者对 Entropy Sink 和 AR Bias 之间关系的解释。

##### 这里需要区分实验事实与作者假设

**实验事实：**

第一次 Forward 时，靠近 Prompt 的位置具有明显更高的置信度，呈现 L 型分布。

**作者假设：**

这些位置具有更强的位置相关信号和更近的上下文，因此更容易预测，进一步导致自回归偏好。

作者还怀疑这个现象可能与 Attention Sink 有关，但是明确指出其根本原因仍需要进一步验证。

所以不能直接把 Entropy Sink 和 Attention Sink 当成同一个东西。

---

### 五、Section 4.3：Generation Diversity {#generation-diversity}

现在作者已经发现：

- dLLM 的确可以任意顺序生成。
- 但是受到置信度分布的影响，它仍然具有 AR Bias。
- 不同训练阶段可以改变这种 Bias。

那么有没有一种更简单的方式，不重新训练模型，就能改变它的生成顺序？

答案是：

**调整 Sampling Temperature。**

---

#### 5.1 Temperature 在 AR 和 Diffusion 中有什么区别？

标准采样公式：

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}
$$

其中 $\tau$ 是采样温度。

- 低温度：概率分布更加尖锐，倾向选择高概率 Token。
- 高温度：概率分布更加平坦，允许更多探索。

这些你应该已经熟悉了。

但是在 Diffusion Language Model 中，Temperature 还可能影响另外一个维度。

##### AR 模型

无论 Temperature 多高，它都必须预测当前位置的下一个 Token。

```text:no-line-numbers
Temperature = 0.2

A → B → C → D → E


Temperature = 1.2

A → F → C → G → E
```

改变的是生成内容。

而生成位置永远都是：

```text:no-line-numbers
1 → 2 → 3 → 4 → 5
```

##### Diffusion 模型

当 Temperature 改变时，采样得到的候选 Token、置信度以及后续上下文都有可能发生变化。

```text:no-line-numbers
Temperature = 0.2

生成顺序：1 → 2 → 3 → 4 → 5


Temperature = 1.2

生成顺序：1 → 5 → 3 → 4 → 2
```

因此：

| 影响因素 | AR | Diffusion |
|---|---|---|
| Token Selection | ✅ | ✅ |
| Token Generation Order | ❌ | ✅ |

**AR 的 Temperature 主要影响生成什么，而 dLLM 的 Temperature 还可能影响先生成哪里。**

这是论文非常重要的一个发现。

---

#### 5.2 直接观察真实的代码生成过程 ⭐ {#temperature-examples}

作者在附录中展示了非常直观的可视化结果。

📄 [Appendix C.2，Figure 10，第 26 页](https://arxiv.org/pdf/2506.20639#page=26)

下面两张图对应相同的代码生成任务。

颜色代表 Token 被确定的先后顺序：

🔴 红色 → 🟡 黄色 → 🟢 绿色 → 🔵 蓝色 → 🟣 紫色

红色最早，紫色最晚。

##### Temperature = 0.2

![Figure 10 左侧：温度 0.2，代码颜色从上到下基本由红色过渡到紫色](./assets/diffucoder-fig10-low.png)

仔细观察颜色变化。

从上到下基本是：

```text:no-line-numbers
红色：Import、函数定义
黄色：Docstring
绿色：示例
蓝色：函数实现
紫色：结束符、Padding
```

整体上呈现非常明显的从左到右、从上到下的生成规律。

##### Temperature = 1.2

![Figure 10 右侧：温度 1.2，末尾的蓝色 Padding 早于部分紫色函数实现确定](./assets/diffucoder-fig10-high.png)

这一次非常有意思。

观察代码末尾的 Padding，与中间的函数实现部分。

- 底部的 Padding 已经变成蓝色。
- 中间的关键代码实现反而是紫色。
- 某些靠后的位置比前面的位置更早确定。

也就是说，模型可能先确定了生成长度等外围信息，之后再补充关键实现。

**提高 Temperature 后，模型明显不再严格遵循从左到右的生成规律。**

不过这两张图只是具体样例，更有说服力的是下面的统计实验。

---

#### 5.3 Temperature 对 AR-ness 的影响

📄 [Figure 5，第 7 页](https://arxiv.org/pdf/2506.20639#page=7)

![Figure 5：左侧比较温度 0.2 和 1.0 下的 AR-ness，右侧比较不同温度下的 pass@k 曲线](./assets/diffucoder-fig5.png)

看左侧四张曲线图。

作者比较了：

- Temperature = 0.2
- Temperature = 1.0

对于 DiffuCoder-Instruct，根据原图近似读数：

| 指标 | Temp = 0.2 | Temp = 1.0 |
|---|---:|---:|
| Local AR-ness@1 | 约 95% | 约 70% |
| Global AR-ness@1 | 约 95% | 约 10% |

尤其是 Global AR-ness，下降非常明显。

这意味着高温度下，模型虽然仍然具有较强的局部连续生成习惯，但已经很少坚持优先填充最左边的空位。

而这个效果不需要额外训练。

---

### 六、提高 Temperature 有什么实际价值？ {#pass-at-k}

如果提高 Temperature 只是让模型生成得更加随机，却导致正确率下降，那似乎并没有什么意义。

所以作者接下来研究了两个指标：

- **Pass@1**：生成一次，代码通过测试的概率。
- **Pass@10**：生成十次，至少有一次通过测试的概率。

#### 6.1 为什么要同时研究 Pass@1 和 Pass@10？

假设有两个模型。

##### 模型 A：生成非常稳定，但是缺少多样性

```text:no-line-numbers
同一题采样 10 次：

❌ ❌ ❌ ❌ ❌ ❌ ❌ ❌ ❌ ❌
```

它反复生成同一个错误答案。

##### 模型 B：生成更加多样化

```text:no-line-numbers
同一题采样 10 次：

❌ ❌ ✅ ❌ ❌ ❌ ✅ ❌ ❌ ❌
```

虽然它大部分时候仍然无法回答正确，但是至少能生成正确的解决方案。

对 RL 来说，模型 B 提供了可以强化的成功样本。

这也是为什么作者要研究模型的探索能力。

---

#### 6.2 实验结果

📄 [Figure 6，第 8 页](https://arxiv.org/pdf/2506.20639#page=8)

![Figure 6：DiffuCoder Base 和 Instruct 在 HumanEval、HumanEval+ 上不同采样温度下的 Pass@1 与 Pass@10](./assets/diffucoder-fig6.png)

直接看 DiffuCoder-Instruct 的实验结果。

##### HumanEval

| Temperature | Pass@1 | Pass@10 |
|---|---:|---:|
| 0.2 | **72.0** | — |
| 1.0 | 50.4 | 82.9 |
| 1.2 | 47.7 | **86.0** |

##### HumanEval+

| Temperature | Pass@1 | Pass@10 |
|---|---:|---:|
| 0.2 | **65.2** | — |
| 1.0 | 45.7 | 77.4 |
| 1.2 | 43.7 | **81.1** |

*Figure 6 没有单独列出温度 0.2 的 Pass@10。*

这个结果非常有意思。

以 HumanEval 为例：

```text:no-line-numbers
低温度 0.2：

Pass@1     ████████████████████████████████████       72.0


高温度 1.2：

Pass@1     ████████████████████████                   47.7

Pass@10    ███████████████████████████████████████████ 86.0
```

虽然提高温度之后，模型单次生成的正确率明显降低。

但是，通过多次采样，它能够解决更多的问题。

Figure 5 右侧的曲线也说明，较低温度下 Pass@k 随 k 增大而带来的收益有限；适当提高温度之后，这种收益明显增大。温度也并非越高越好。

---

### 七、为什么这个发现自然引出了强化学习？ {#exploration-and-rl}

现在我们站在作者的角度思考。

DiffuCoder-Instruct 在 HumanEval 上：

```text:no-line-numbers
低温度单次生成正确率：72%

高温度十次采样覆盖率：86%
```

这意味着在部分低温单次生成难以解决的问题上，模型通过进一步探索，能够找到正确的代码。

那么有没有办法让模型以后更倾向于生成这些成功答案？

```text:no-line-numbers
             DiffuCoder-Instruct
                      │
             高温度采样 1.2
                      │
          ┌───────────┴───────────┐
          │                       │
     不同的 Token 选择       不同的生成顺序
          │                       │
          └───────────┬───────────┘
                      ▼
              多样化的 Rollouts
                      │
                运行代码测试
                      │
              ┌───────┴───────┐
              │               │
           正确代码         错误代码
           Positive         Negative
              │               │
              └───────┬───────┘
                      ▼
                GRPO Training
                      │
                      ▼
              提升 Pass@1 能力
```

这就是作者设计 Coupled-GRPO 的直接动机。

当然，Pass@10 达到 86% 并不意味着通过 RL 就一定能够将 Pass@1 提升到 86%，它只是说明当前采样策略能够探索到更多成功解法。

---

### 八、第四章总结 {#decoding-summary}

我认为第四章最值得记住的是以下五件事。

| 核心发现 | 实际含义 |
|---|---|
| **Local AR-ness** | 衡量是否连续预测下一个 Token |
| **Global AR-ness** | 衡量是否优先填充最左边的空位 |
| **Entropy Sink** | 靠近已有上下文的位置具有更高的置信度，可能导致 AR 偏好 |
| **Temperature** | 不仅改变生成什么，还可以改变先生成哪里 |
| **Generation Diversity** | 适当提高温度能够扩大探索空间，为 RL 提供更多成功样本 |

把整章的研究逻辑串起来：

```text:no-line-numbers
Diffusion 理论上允许任意顺序生成
                 ↓
实际生成行为究竟有多像 AR？
                 ↓
设计 Local / Global AR-ness 指标
                 ↓
发现 dLLM 仍然存在明显的 AR Bias
                 ↓
通过 Entropy Sink 分析其形成原因
                 ↓
发现 Temperature 可以改变这种偏好
                 ↓
生成内容和生成顺序的多样性增加
                 ↓
Pass@10 明显提高
                 ↓
如何利用这些成功的 Rollout 提升 Pass@1？
                 ↓
第五章：Coupled-GRPO
```

**我个人认为，这一章最有价值的地方，是作者把扩散语言模型的探索空间拆成了两个维度：Token 内容的探索，以及 Token 生成顺序的探索。**

而传统 AR 模型的标准解码过程，只有前一个维度。
