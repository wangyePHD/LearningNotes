---
type: paper
tags: ['LLM', 'Diffusion', 'GRPO']
status: done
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

## 第五章：Coupled-GRPO {#coupled-grpo}

这是 DiffuCoder 在算法层面最核心的创新，也是这篇论文真正提出的后训练方法。

这一章的阅读重点不是 GRPO 本身，而是：

**为什么传统 AR 模型上的 GRPO 不能直接照搬到扩散语言模型上？作者又是如何解决这个问题的？**

我会结合论文正文、附录 Algorithm 1 和 Apple 官方开源代码进行讲解。

---

### 一、Research Motivation：为什么需要 Coupled-GRPO？ {#coupled-motivation}

📄 [原论文 Section 5，第 8–9 页](https://arxiv.org/pdf/2506.20639#page=8)

首先，回顾一下[第四章最后的实验结果](#pass-at-k)。

| Temperature | HumanEval Pass@1 | HumanEval Pass@10 |
|---|---:|---:|
| 0.2 | 72.0 | — |
| 1.0 | 50.4 | 82.9 |
| 1.2 | 47.7 | **86.0** |

作者发现：

通过提高采样温度，模型能够探索到更加丰富的代码解决方案。

那么自然就可以想到使用 RL，将这些探索过程中产生的正确答案强化下来。

```text:no-line-numbers
              DiffuCoder-Instruct
                       ↓
              Temperature = 1.2
                       ↓
                采样多个回答

         ┌─────┬─────┬─────┬─────┐
         o₁    o₂    o₃    o₄    o₅
         ❌    ✅    ❌    ✅    ❌
         └─────┴─────┴─────┴─────┘

                       ↓
                 计算 Reward
                       ↓
                计算 Advantage
                       ↓
                   GRPO
                       ↓
               提升 Pass@1
```

这个思路完全没有问题。

但是，当作者真正准备实现 GRPO 的时候，遇到了一个非常关键的技术问题。

**如何计算扩散语言模型生成的每一个 Token 的 Log Probability？**

---

### 二、传统 GRPO 为什么不能直接套用？⭐⭐⭐ {#token-log-prob}

#### 2.1 AR 模型如何计算 Log Probability？

我们假设给定一个 Prompt：

```text:no-line-numbers
Write a Python function to add two numbers.
```

AR 模型生成了一个回答：

```python
def add(a, b):
    return a + b
```

为了方便理解，将回答简化成五个 Token：

```text:no-line-numbers
A B C D E
```

AR 的生成过程如下：

```text:no-line-numbers
Prompt             → A
Prompt + A         → B
Prompt + A B       → C
Prompt + A B C     → D
Prompt + A B C D   → E
```

每个 Token 的条件概率非常明确。

| Token | 条件概率 | 假设概率 |
|---|---|---:|
| A | P(A \| Prompt) | 0.90 |
| B | P(B \| Prompt, A) | 0.85 |
| C | P(C \| Prompt, AB) | 0.70 |
| D | P(D \| Prompt, ABC) | 0.95 |
| E | P(E \| Prompt, ABCD) | 0.80 |

由于 Causal Attention 的存在，我们可以直接把完整回答送进模型，通过一次 Forward 并行计算所有 Token 的 Log Probability。

```python
logits = model(input_ids).logits

log_probs = F.log_softmax(logits, dim=-1)

token_logps = log_probs[:, :-1].gather(
    dim=-1,
    index=input_ids[:, 1:].unsqueeze(-1)
).squeeze(-1)
```

::: tip Log Prob 为什么这么算？
`log_softmax` 得到词表中每个候选词的对数概率，`gather` 取出回答里实际生成的那个词。比如上表的 `C`，模型给它的概率是 0.70，取出来的 Log Prob 就是 $\log(0.70)\approx-0.357$。

**Log Prob 是一个模型给某个 Token 的分数。Ratio 才是拿新旧两个策略的分数做比较。**
:::

然后 GRPO 需要计算新旧策略之间的重要性采样比率：

$$
\rho_k(\theta)=
\frac{\pi_\theta(o_k\mid c,o_{<k})}
{\pi_{\theta_{old}}(o_k\mid c,o_{<k})}
$$

对应代码：

```python
ratio = torch.exp(
    new_token_logps - old_token_logps
)
```

这里是**当前策略除以旧策略**。因为 $\exp(\log p_{new}-\log p_{old})=p_{new}/p_{old}$，所以代码里先相减再取指数。

后面的 Advantage、Clip、KL Penalty 等操作你已经很熟悉了，这里不再展开。

---

#### 2.2 Diffusion 模型的问题在哪里？

还是假设模型最终生成了：

```text:no-line-numbers
A B C D E
```

但是这次生成过程是：

```text:no-line-numbers
Step 0    M M M M M
Step 1    A M M M M
Step 2    A M M M E
Step 3    A M C M E
Step 4    A B C M E
Step 5    A B C D E
```

那么 Token C 是在什么条件下生成的？

```text:no-line-numbers
A M M M E
    ↑
    C
```

它不仅参考了 A，还参考了 E。

因此，省略固定的 Prompt，实际可以表示为：

$$
P(C\mid A,M,M,M,E)
$$

但同一个最终回答也可能通过另一条轨迹产生：

```text:no-line-numbers
Step 0    M M M M M
Step 1    M M C M M
Step 2    A M C M M
Step 3    A M C M E
Step 4    A B C M E
Step 5    A B C D E
```

这时候 C 的预测条件又变成了：

$$
P(C\mid M,M,M,M,M)
$$

甚至还有：

```text:no-line-numbers
A B M D E
    ↑
    C
```

对应：

$$
P(C\mid A,B,M,D,E)
$$

发现问题了吗？

**对于同一个最终回答，Diffusion 模型可以通过大量不同的去噪轨迹生成它，每个 Token 的生成条件并不唯一。**

| | AR | Diffusion |
|---|---|---|
| 生成顺序 | 固定 | 可变 |
| Token 的生成上下文 | 唯一前缀 | 多种带噪上下文 |
| 生成轨迹 | 固定顺序 | 多种可能 |
| 一次 Forward 获得标准序列 Log Probability | 可以 | 无法像 AR 一样直接获得 |

当然，如果完整记录某次 Rollout 的去噪轨迹，可以研究该轨迹上的动作概率。

但是 DiffuCoder 采用的是另外一条技术路线：**基于扩散训练目标，构造每个 Token 的 Log Probability 代理估计。**

这就是第五章真正要解决的问题。

---

### 三、如何估计 Diffusion 模型的 Log Probability？ {#diffusion-log-prob}

#### 3.1 方法一：Monte Carlo Sampling {#monte-carlo}

::: tip Monte Carlo Sampling 到底是什么？
就是**随机抽样，用样本平均值近似真实期望**。这里抽的是同一条回答的不同 Mask 方式，不是让模型重新生成很多条回答。
:::

还记得第二章学习的 Diffusion Loss 吗？

$$
\mathcal L_t=
\frac{1}{t}
\sum_{n\in\text{Masked Positions}}
\mathrm{CE}(\hat{x}_n,x_n)
$$

扩散训练时，我们随机采样一个时间步 t，然后随机 Mask 一部分 Token，让模型恢复原始内容。

作者可以利用类似的方式，估计每个 Token 在不同加噪条件下的预测能力。

假设最终生成的回答是：

```text:no-line-numbers
A B C D E
```

我们对它进行多次随机加噪。

```text:no-line-numbers
原始回答    A B C D E

Sample 1    M B C M E
Sample 2    A M M D E
Sample 3    M M C D M
Sample 4    A B M M E
Sample 5    A M C M M
...
```

每一次 Forward 都只取被 Mask 位置的 Log Probability。

| Sample | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| 1 | ✓ | — | — | ✓ | — |
| 2 | — | ✓ | ✓ | — | — |
| 3 | ✓ | ✓ | — | — | ✓ |
| 4 | — | — | ✓ | ✓ | — |
| 5 | — | ✓ | — | ✓ | ✓ |

然后对多个样本的加权结果进行平均。

这样就能够让模型在多种不同的上下文下，对同一个 Token 进行评估。

**Log Prob 本身就是 `log_softmax` 后取目标 Token 对应的值，复杂的是如何选择预测条件。**

```python
# 普通 Monte Carlo 估计示意，32 不是 DiffuCoder 的实际采样次数
scores = []

for i in range(32):
    t = sample_timestep()
    xt, mask = random_mask(x0, t)
    logits = model(xt).logits
    logps = get_log_probs(logits, x0)
    scores.append(mask * logps / t)

estimated_logps = torch.stack(scores).mean(dim=0)
```

为什么要除以 `t`？假设 Mask 概率为 0.2，采样 100 次，Token C 预计只有 20 次参与计算。假设每次被遮住时它的 Log Prob 都是 −0.5：

```text:no-line-numbers
不加权    20 × (−0.5)       / 100 = −0.1
加权后    20 × (−0.5) / 0.2 / 100 = −0.5
```

这样就抵消了 Token 只有 20% 概率被选中所造成的影响。Monte Carlo 是求期望的方法，`mask * logps / t` 则由扩散训练目标决定。

##### 这个方法有什么问题？

**计算成本太高。**

假设：

- 每个 Prompt 采样 10 个回答。
- 每个回答使用 32 个 Monte Carlo 样本估计 Log Probability。

那么仅仅对这些回答进行一次策略评分，就需要处理：

$$
10\times32=320
$$

份带噪序列。

而 GRPO 还可能涉及：

- Current Policy
- Old Policy
- Reference Policy

对于 7B 模型而言，这会带来非常大的训练开销。

因此，我们希望尽可能降低采样次数。

---

#### 3.2 方法二：Full Mask Completion（d1 Baseline） {#full-mask}

之前的工作 [d1](https://arxiv.org/abs/2504.12216) 提出了一种非常直接的解决方案。

既然多次采样太贵，那就只采样一次。

并且直接将 Completion 全部 Mask。

```text:no-line-numbers
Prompt       A B C D E
                ↓
Prompt       M M M M M
                ↓
          Transformer
                ↓
Prediction   A B C D E
```

对应的是：

$$
t=1
$$

这样一次 Forward 就可以得到所有回答 Token 的预测概率。

简化代码：

```python
# 保留 Prompt（DiffuCoder 的 Full Mask 对照组）
noisy_ids = input_ids.clone()

# 将整个回答 Mask
noisy_ids[completion_positions] = MASK_ID

# 一次 Forward
logits = model(noisy_ids).logits

# 取原始回答的 Token Log Probability
logps = get_token_logps(logits, input_ids)
```

这个方案的优点非常明显：

- 只需要一份带噪输入。
- 所有 Token 都参与计算。
- 训练效率高。

但缺点也非常明显。

##### 问题一：完全丢失回答内部的上下文

假设原始回答为：

```python
def add(a, b):
    return a + b
```

我们想估计 `+` 这个 Token 的生成概率。

Full Mask 方式：

```text:no-line-numbers
[M] [M] [M] [M] [M] [M] [M] [M] [M] ...
```

Partial Mask 方式：

```python
def add(a, b):
    return a [MASK] b
```

显然，两种条件下模型预测 `+` 的难度完全不同。

Full Mask 只能反映模型在完全没有回答上下文时的预测能力，无法代表整个去噪过程。

##### 问题二：受到 Entropy Sink 的影响

还记得[第四章](#entropy-sink)的这张图吗？

![Figure 3(a)：回答全被 Mask 时，靠近 Prompt 的位置通常置信度更高](./assets/diffucoder-fig3-right.png)

当整个回答全部被 Mask 时：

- 最靠近 Prompt 的位置通常具有较高的 Confidence。
- 靠后的 Token 通常具有更高的不确定性。

因此，如果始终使用 Full Mask 估计概率，模型一直面对的都是这种具有明显位置偏差的上下文。

作者认为这会导致 RL 更新不够均衡。

##### 问题三：是否应该同时 Mask Prompt？

d1 还会随机 Mask 15% 的 Prompt Token，以增加训练多样性。

例如：

```text:no-line-numbers
原始 Prompt：

Write a function to add two numbers.

加噪 Prompt：

Write a [MASK] to add two [MASK].
```

但是 DiffuCoder 作者发现，这种操作在代码生成任务上导致了不稳定的 Reward 表现。

作者推测，代码生成对具体指令和 Token 精确性的要求较高，破坏 Prompt 可能会进一步降低概率估计的可靠性。

因此，DiffuCoder 选择：

**始终保留完整 Prompt，只对 Completion 进行 Mask。**

---

### 四、Coupled Sampling：核心创新 ⭐⭐⭐ {#coupled-sampling}

终于来到这篇论文最核心的技术设计。

我们重新看一下 Figure 2。

![DiffuCoder Figure 2：Stage IV 的部分掩码、互补掩码和全掩码](./assets/diffucoder-fig2.png)

这次重点看右半部分的 **Stage IV Coupled-GRPO**。

作者的思路其实非常简单。

既然：

- Full Mask 可以覆盖所有 Token，但是缺少真实的部分可见上下文。
- Random Partial Mask 可以提供更加丰富的上下文，但是有限采样下无法保证覆盖所有 Token。

那么能不能同时获得两者的优势？

答案就是：

**使用互补的 Mask（Complementary Mask）。**

---

#### 4.1 普通随机 Mask 的问题

假设原始回答为：

```text:no-line-numbers
A B C D E F G H
```

我们进行两次独立的随机 Mask。

```text:no-line-numbers
Original    A B C D E F G H

Sample 1    M B M D M F G M
Sample 2    M B C M M F G M
```

我们统计一下每个 Token 参与概率估计的次数：

| Token | Sample 1 | Sample 2 | 计算次数 |
|---|---|---|---:|
| A | ✅ | ✅ | 2 |
| B | ❌ | ❌ | 0 |
| C | ✅ | ❌ | 1 |
| D | ❌ | ✅ | 1 |
| E | ✅ | ✅ | 2 |
| F | ❌ | ❌ | 0 |
| G | ❌ | ❌ | 0 |
| H | ✅ | ✅ | 2 |

发现两个问题：

- A、E、H 被重复计算了。
- B、F、G 完全没有参与计算。

在有限采样预算下，Token 的覆盖非常不均匀。

这就是普通 Monte Carlo Sampling 在这里面临的问题之一。

---

#### 4.2 Coupled Sampling 怎么做？

作者只随机生成第一份 Mask。

第二份 Mask 直接取第一份的反。

```text:no-line-numbers
Original    A B C D E F G H

Mask 1      1 0 1 0 1 0 0 1

Mask 2      0 1 0 1 0 1 1 0
```

于是得到：

```text:no-line-numbers
Original    A B C D E F G H

Sample 1    M B M D M F G M
Sample 2    A M C M E M M H
```

重新统计：

| Token | Sample 1 | Sample 2 | 计算次数 |
|---|---|---|---:|
| A | ✅ | ❌ | 1 |
| B | ❌ | ✅ | 1 |
| C | ✅ | ❌ | 1 |
| D | ❌ | ✅ | 1 |
| E | ✅ | ❌ | 1 |
| F | ❌ | ✅ | 1 |
| G | ❌ | ✅ | 1 |
| H | ✅ | ❌ | 1 |

**在这对互补 Mask 中，所有 Token 都恰好参与一次概率估计。**

没有遗漏，也没有重复。

而且每次预测时，都能获得部分回答上下文。

这就是 Coupled Sampling。

用代码实现，最核心的部分只有几行：

```python
t = random.uniform(0.2, 0.8)

noise = torch.rand(B, L)

mask_1 = noise < t

mask_2 = ~mask_1
```

就这么简单。

---

#### 4.3 为什么两个时间步也要互补？

原论文中写道：

$$
t+\hat{t}=T
$$

如果采用归一化的连续时间表示，那么就是：

$$
\hat{t}=1-t
$$

假设：

$$
t=0.6
$$

那么：

$$
\hat{t}=0.4
$$

例如：

```text:no-line-numbers
Original    A B C D E F G H I J

t = 0.6     M B M M E M G M I M

t = 0.4     A M C D M F M H M J
```

两者的 Mask 恰好互补。

这里必须注意：

**并不是独立地生成一个 60% 的 Mask，再生成一个 40% 的 Mask。**

而是：

```python
mask_1 = torch.rand(B, L) < 0.6

mask_2 = ~mask_1
```

第二份 Mask 完全由第一份决定。

这样才可以保证：

$$
M_t+M_{\hat t}=\mathbf{1}
$$

也就是每个位置恰好有一次被遮盖。

另外，0.6 和 0.4 指的是每个位置被遮盖的概率，不要求一次随机采样恰好遮住 60% 和 40% 的 Token。

---

### 五、完整的 Coupled-GRPO 实际上用了三份输入 ⭐ {#coupled-inputs}

这里有一个非常容易忽略的细节。

很多人读到互补 Mask 就以为，作者只使用了两份 Partial Mask。

**实际上，DiffuCoder 还保留了原始的 Full Mask。**

再看 Figure 2：

![Figure 2 右半部分：一份 Full Mask 加上一对互补的 Partial Mask，合并评分](./assets/diffucoder-fig2.png)

在实际实验中，作者设置：

$$
\lambda=1
$$

即一对互补 Mask，加上一份 Full Mask。

::: tip 那这篇论文到底随机采了几次？
每次评分，每条回答只随机采 **1 份 Mask**，取反得到互补 Mask，再加上固定的 Full Mask，一共 **3 份输入**。每个 Token 在互补对中算一次，Full Mask 中再算一次。

不要和 Rollout 混淆：每道题生成 **10 条不同回答**，这里是对**同一条已生成的回答**重新加噪评分。
:::

假设原始回答为：

```text:no-line-numbers
A B C D E
```

那么：

```text:no-line-numbers
                   Original
                  A B C D E
                      │
        ┌─────────────┼─────────────┐
        │             │             │
        ▼             ▼             ▼

    Full Mask    Partial Mask   Complement Mask

      t=1.0         t=0.6          t=0.4

    M M M M M     M M C D M      A B M M E

        ↓             ↓             ↓

    A B C D E     A B - - E      - - C D -

        └─────────────┼─────────────┘
                      ▼
             合并 Token Log Prob
```

现在每个 Token 都能获得两种不同上下文下的评分。

例如 Token C：

```text:no-line-numbers
Full Mask：

M M M M M
    ↑


Complement Mask：

A B M M E
    ↑
```

例如 Token A：

```text:no-line-numbers
Full Mask：

M M M M M
↑


Partial Mask：

M M C D M
↑
```

总结：

| 输入 | 作用 |
|---|---|
| Full Mask | 评估仅根据 Prompt 预测回答的能力 |
| Partial Mask | 评估部分回答上下文下的预测能力 |
| Complement Mask | 覆盖另一部分没有被 Mask 的 Token |

---

#### 5.1 三份 Log Probability 如何合并？ {#coupled-score}

原论文中，这部分对应[公式（4）](https://arxiv.org/pdf/2506.20639#page=9)和[附录公式（13）](https://arxiv.org/pdf/2506.20639#page=19)。

我们不看复杂的完整表达式，直接看实际计算过程。

假设：

```text:no-line-numbers
原始回答      A     B     C     D     E

Full          M     M     M     M     M
Partial       M     M     C     D     M
Complement    A     B     M     M     E
```

经过模型 Forward 后，假设得到下面这些 Token Log Probability：

| Token | Full | Partial | Complement |
|---|---:|---:|---:|
| A | −0.50 | −0.20 | — |
| B | −0.80 | −0.30 | — |
| C | −1.20 | — | −0.25 |
| D | −1.50 | — | −0.40 |
| E | −0.90 | −0.15 | — |

还记得第二章 Diffusion Loss 中的 $1/t$ 权重吗？

这里同样需要使用。

对于 Token A：

$$
\hat{\ell}_A=
\frac{1}{2}
\left(
-0.50+\frac{-0.20}{0.6}
\right)
$$

对于 Token C：

$$
\hat{\ell}_C=
\frac{1}{2}
\left(
-1.20+\frac{-0.25}{0.4}
\right)
$$

统一表达为：

$$
\boxed{
\hat{\ell}_k=
\frac{1}{2}
\left[
\ell_k^{full}
+
\frac{M_k}{t}\ell_k^{partial}
+
\frac{1-M_k}{1-t}\ell_k^{comp}
\right]
}
$$

其中：

- $M_k=1$：使用第一份部分掩码的预测。
- $M_k=0$：使用第二份互补掩码的预测。
- Full Mask 始终参与计算。

这里按照 [Apple 官方代码](https://github.com/apple/ml-diffucoder/blob/main/src/open_r1/coupled_grpo.py#L103-L122)的 Log Probability 符号进行表达。

为什么除以 2 而不是 3？对每个 Token 来说，互补的两份里只取被遮住的那一份，按对应的 Mask 概率加权，再与 Full Mask 的评分相加除以 2。它不是对三次独立采样求平均。

**注意，这个结果是用于 GRPO 更新的 Token Log Probability 代理分数，而不是精确计算出的完整扩散生成轨迹概率。**

这个区别非常重要。

---

#### 5.2 官方代码是怎么实现的？ {#coupled-code}

📄 [Apple 官方代码：coupled_grpo.py](https://github.com/apple/ml-diffucoder/blob/main/src/open_r1/coupled_grpo.py#L253-L362)

我核对了实际训练代码，将其简化如下。

##### 第一步：构造三份带噪输入

```python
def forward_process(input_ids, prompt_mask):

    # 随机采样时间步
    t = random.uniform(0.2, 0.8)

    noise = torch.rand_like(
        input_ids,
        dtype=torch.float
    )

    # 只允许对回答加噪
    completion = ~prompt_mask

    # 1. Full Mask
    mask_full = completion

    # 2. Partial Mask
    mask_1 = completion & (noise < t)

    # 3. Complement Mask
    mask_2 = completion & (noise >= t)

    x_full = input_ids.masked_fill(mask_full, MASK_ID)
    x_1 = input_ids.masked_fill(mask_1, MASK_ID)
    x_2 = input_ids.masked_fill(mask_2, MASK_ID)

    return x_full, x_1, x_2, mask_1, t
```

##### 第二步：合并成一个 Batch 进行 Forward

```python
inputs = torch.cat([
    x_full,
    x_1,
    x_2
], dim=0)

logits = model(inputs).logits
```

原始输入的 Shape 为：

```text:no-line-numbers
[B, L]
```

现在变成：

```text:no-line-numbers
[3B, L]
```

因此，虽然逻辑上需要计算三份输入，但工程实现中可以合并为一次 Batched Forward。

当然，实际处理的 Token 数量仍然是原来的三倍，并不意味着没有额外计算成本。

##### 第三步：合并每个 Token 的 Log Probability

```python
logp_full, logp_1, logp_2 = get_token_logps(
    logits, original_ids
)

partial_logps = torch.where(
    mask_1,
    logp_1 / t,
    logp_2 / (1 - t)
)

final_logps = (
    logp_full + partial_logps
) / 2
```

这里省略了 Shift、Prompt 截取、Padding 以及具体的 Batch 维度处理。

##### 第四步：代入标准 GRPO

```python
ratio = torch.exp(
    new_logps - old_logps
)

loss_1 = ratio * advantages

loss_2 = torch.clamp(
    ratio,
    1 - epsilon,
    1 + epsilon
) * advantages

loss = -torch.minimum(loss_1, loss_2)

loss = loss + beta * kl
```

后面的过程和正常的 GRPO 基本一致。

另外，官方代码会保存 Mask 随机种子，使新旧策略使用对应的同一组 Mask 进行评分，减少因加噪条件不同引入的额外干扰。

#### 第一次更新时，Old Policy 和 Current Policy 不是同一个模型吗？ {#first-grpo-update}

**对。** 第一次更新前模型参数相同，输入和 Mask 也相同时，Ratio 就是 1。把这一步简化成一行代码：

```python
ratio = torch.exp(logp - logp.detach())
```

- `logp`：当前策略的评分，参与梯度计算。
- `logp.detach()`：数值相同，但作为旧策略的固定评分，不参与梯度计算。

因此，虽然 Ratio 的数值为 1，但它对 `logp` 的梯度也是 1，而不是 0。暂时忽略 KL，此时 `loss = -ratio * advantage` 对 `logp` 的梯度就是 `-advantage`。只要 Advantage 不为零，这一项就能提供更新信号。

DiffuCoder 每批 Rollout 优化两轮。第二轮仍然用采样时保存的旧评分作分母，不是再对更新后的 `logp` 做一次 `detach()`。

| | Old | Current | Ratio |
|---|---|---|---|
| 第一次更新前 | θ₀ | θ₀ | 1 |
| 第二次更新前 | θ₀ | θ₁ | 可能不等于 1 |

**数值相同，不代表梯度为零。**

---

### 六、为什么 Coupled Sampling 能降低方差？ {#antithetic-variates}

这部分作者在附录 A.4 中进行了理论证明。

采用的技术叫做：

**Antithetic Variates（对偶变量法）**

📄 [Appendix A.4，第 19–21 页](https://arxiv.org/pdf/2506.20639#page=19)

我们不展开数学证明，直接直观理解。

假设我们希望估计 Token A 的预测能力，并且 Mask 概率为 0.5。

#### 6.1 两次独立随机采样

有以下四种可能：

| Sample 1 | Sample 2 | A 被计算次数 | 概率 |
|---|---|---:|---:|
| 未 Mask | 未 Mask | 0 | 25% |
| Mask | 未 Mask | 1 | 25% |
| 未 Mask | Mask | 1 | 25% |
| Mask | Mask | 2 | 25% |

因此：

- 有时完全没有监督。
- 有时监督一次。
- 有时监督两次。

虽然期望计算次数为 1，但是实际计算次数存在波动。

#### 6.2 两次互补采样

| Sample 1 | Sample 2 | A 被计算次数 | 概率 |
|---|---|---:|---:|
| Mask | 未 Mask | 1 | 50% |
| 未 Mask | Mask | 1 | 50% |

现在：

- 期望计算次数依然是 1。
- 实际计算次数永远是 1。
- 覆盖次数的方差为 0。

```text:no-line-numbers
独立随机采样：

0次    ██████████          25%
1次    ████████████████████ 50%
2次    ██████████          25%


互补采样：

0次                        0%
1次    ████████████████████████████████████████ 100%
2次                        0%
```

这就是 Coupled Sampling 降低方差的直观原因。

它通过人为构造两个负相关的采样结果，减少重复和遗漏。

但注意：

**Token 覆盖次数的方差为零，不代表整个 Log Probability 估计的方差也为零。**

因为不同上下文本身仍然会导致模型预测概率发生变化。

论文的理论分析针对的是特定假设下的 Token 代理分数估计，并不等价于证明整个 GRPO 策略梯度都是无偏的。

---

### 七、完整的 Coupled-GRPO 训练流程 {#coupled-training}

📄 [Appendix Algorithm 1，第 20 页](https://arxiv.org/pdf/2506.20639#page=20)

现在我们把前面的内容全部串联起来。

#### 7.1 Step 1：Rollout

从 AceCoder 数据集中采样一道编程题。

```text:no-line-numbers
Prompt:

Write a function that returns
the maximum element of a list.
```

使用：

```text:no-line-numbers
Temperature = 1.2
Group Size = 10
```

生成 10 个回答。

```text:no-line-numbers
Prompt
   │
   ├── Completion 1
   ├── Completion 2
   ├── Completion 3
   ├── ...
   └── Completion 10
```

高温度的原因就是第四章发现的：

同时增加 Token 选择和生成顺序的多样性。

#### 7.2 Step 2：Reward

作者使用可验证的代码测试用例。

主要包括：

- **Format Reward**：代码输出格式是否符合要求。
- **Correctness Reward**：代码执行后的测试用例通过率。

例如，先用两项直接相加的方式示意：

| Completion | Format Reward | Test Pass Rate | Total Reward（示意） |
|---|---:|---:|---:|
| 1 | 1 | 100% | 2.0 |
| 2 | 1 | 50% | 1.5 |
| 3 | 1 | 0% | 1.0 |
| 4 | 0 | 0% | 0.0 |

代码在 E2B 沙箱中执行。

*上表只演示如何合并两项奖励。论文实际采用加权求和：[附录 B.1，第 24 页](https://arxiv.org/pdf/2506.20639#page=24) 给出 $r=2.0\,r_{code}+0.5\,r_{format}$。*

#### 7.3 Step 3：Advantage

论文使用组内平均奖励作为 Baseline：

$$
A_i=r_i-\frac{1}{G}\sum_{j=1}^{G}r_j
$$

还额外尝试了 Leave-One-Out（LOO）策略，即计算 Baseline 时排除当前样本自身：

$$
A_i=r_i-\frac{1}{G-1}\sum_{j\ne i}r_j
$$

这个部分并不是论文的核心创新。

#### 7.4 Step 4：Coupled Sampling

对每一个已经生成完成的回答，重新构造三份带噪输入：

```text:no-line-numbers
Completion 1
      │
      ├── Full Mask
      ├── Partial Mask
      └── Complement Mask
```

注意：

**Coupled Sampling 发生在 Rollout 完成之后，用于策略评分和训练更新，并不是用于生成回答的采样策略。**

这是一个非常容易混淆的地方。

##### 一个 Prompt 生成 10 个回答，为什么评分时有 30 个输入？ {#rollout-to-scoring}

**10 × 3 = 30**。但要区分两个阶段：

**1. Rollout：生成回答**

Group Size = 10，一个 Prompt 生成 10 个完整回答。

**2. Log Prob Estimation：给回答评分**

对每个已经生成的回答，构造三份输入：

```text:no-line-numbers
原始回答       A B C D E

Full Mask     M M M M M
Partial Mask  A M M D E
Complement    M B C M M
```

所以，每次给这组回答评分时：

```text:no-line-numbers
1 个 Prompt
    ↓
10 个 Rollout
    ↓
10 × 3 = 30 个带噪输入
    ↓
模型 Forward
    ↓
合并为 10 份 Token-level Log Prob 估计
    ↓
GRPO Loss
```

这 30 个输入可以合并成一个 Batch 并行计算。

两个细节：

- 三份输入中，只有一份 Mask 是随机采样的，另外两份是确定性构造的。
- **不会重新生成回答**，而是计算模型预测原始回答中各个 Token 的概率。

所以更准确地说，**这篇论文后训练的核心创新不是如何 Rollout，而是 Rollout 完成后，如何高效、稳定地估计 Log Prob。**

#### 7.5 Step 5：计算 GRPO Loss 并更新模型

##### Old Policy 和 Current Policy 的 Log Prob 是怎么对齐的？ {#policy-mask-alignment}

```text:no-line-numbers
Rollout → ABCDE → Reward
             ↓
       构造三份相同的 Mask
             │
      ┌──────┴──────┐
      ▼             ▼
  Old Policy    Current Policy
  不计算梯度       计算梯度
      ↓             ↓
  old_logps      new_logps
      └──────┬──────┘
             ↓
           Ratio
             ↓
         GRPO Loss
```

**Old 和 Current 使用完全相同的回答、相同的 Mask、相同的预测条件。** 图中的「相同」指两边共用同一组 Mask：Full、Partial、Complement 各一份。

DiffuCoder 在 Rollout 完成后，用这组 Mask 重新计算并缓存 `old_logps`；更新时，Current Policy 用对应的同一组 Mask 计算 `new_logps`。**两边的评分条件是对齐的，只是不再严格对应原始 Rollout 的生成轨迹。**

利用三份掩码估计：

```text:no-line-numbers
Current Policy Log Probability
Old Policy Log Probability
Reference Policy Log Probability
```

然后计算 Ratio、Clip、KL Penalty，更新模型参数。

---

#### 7.6 整体训练流程图

```text:no-line-numbers
                  DiffuCoder-Instruct
                           │
                           ▼
                   Sample Prompts
                           │
                           ▼
              Rollout：Temperature 1.2
                           │
                 每个问题生成10个回答
                           │
                           ▼
                   Code Execution
                           │
                           ▼
                    Compute Reward
                           │
                           ▼
                   Compute Advantage
                           │
                           ▼
                  Coupled Sampling
                           │
             ┌─────────────┼─────────────┐
             │             │             │
             ▼             ▼             ▼
         Full Mask    Partial Mask   Complement
           t=1            t             1-t
             │             │             │
             └─────────────┼─────────────┘
                           ▼
                Estimate Token Log Prob
                           │
                           ▼
                  Compute GRPO Loss
                           │
                           ▼
                  Update Model Weights
```

---

### 八、实际训练配置 {#coupled-config}

根据 [Appendix B.1，第 23–24 页](https://arxiv.org/pdf/2506.20639#page=23)，训练配置如下。

| 参数 | 配置 |
|---|---|
| Base Model | DiffuCoder-Instruct 7B |
| Dataset | AceCoder-87K |
| 实际训练数据 | 21K Hard Samples |
| Training Epoch | 1 |
| GPU | 8 × H100 |
| Training Time | 40 Hours |
| Learning Rate | 1e-6 |
| Rollout Temperature | 1.2 |
| Group Size | 10 |
| Max Completion Length | 256 |
| Diffusion Steps | 256 |
| GRPO Iterations μ | 2 |
| KL Coefficient β | 0.01 |
| Clip ε | 0.5 |
| Reference Model Sync | 64 Steps |
| Coupled Pairs λ | 1 |
| Mask Ratio t | [0.2, 0.8] |
| Training Framework | Open-R1 |
| Code Execution | E2B |

这里有两个值得注意的细节。

##### ① 为什么 Mask Ratio 只在 [0.2, 0.8] 中采样？

因为概率估计中存在：

$$
\frac{1}{t},\qquad\frac{1}{1-t}
$$

如果：

```text:no-line-numbers
t = 0.01

1/t = 100
```

如果：

```text:no-line-numbers
t = 0.99

1/(1-t) = 100
```

极端时间步可能导致非常大的加权 Loss。

因此，作者实际训练时选择限制采样范围：

```python
t = random.uniform(0.2, 0.8)
```

这样两个权重都不会超过 5。

这也是附录 Figure 8 讨论的训练稳定性问题。

![Figure 8：不同时间步下的未加权损失和加权损失，图中标出了 0.2 至 0.8 的范围](./assets/diffucoder-fig8.png)

*原图：[Figure 8，第 24 页](https://arxiv.org/pdf/2506.20639#page=24)。图中绘制的是 DiffuLLaMA 的验证损失，作者报告 DiffuCoder 上也观察到一致的适用区间。*

##### ② RL 的计算资源并没有预训练那么夸张

| 阶段 | GPU | 时间 |
|---|---|---:|
| Stage 1：CPT | 80 × H100 | 40h |
| Stage 2：Mid-training | 64 × A100 | 90h |
| Stage 3：SFT | 64 × H100 | 24h |
| **Stage 4：RL** | **8 × H100** | **40h** |

RL 训练这一阶段共消耗约 **320 H100 GPU Hours**。

---

### 九、实验结果：Coupled-GRPO 到底有没有用？⭐⭐⭐ {#coupled-results}

📄 [原论文 Figure 7、Table 2，第 9 页](https://arxiv.org/pdf/2506.20639#page=9)

#### 9.1 消融实验一：不同概率估计方式

作者比较了以下方法：

| 方法 | Full Mask | Partial Mask | 是否互补 |
|---|---|---|---|
| d1 | ✅ | — | — |
| Full Mask Completion | ✅ | — | — |
| Decoupled Sampling | ✅ | 2 份 | ❌ |
| Coupled Sampling | ✅ | 2 份 | ✅ |

其中 d1 与 Full Mask Completion 的主要区别在于是否对 Prompt 额外加噪。

实验结果如下。Table 2 报告评测温度 0.2、0.3、0.4 中的最佳结果，和训练时 Rollout 的温度 1.2 不同。

| 方法 | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---:|---:|---:|---:|
| DiffuCoder-Instruct | 72.0 | 65.2 | 75.1 | 61.9 |
| Full Mask | 66.5 | 59.1 | 77.0 | 65.1 |
| Decoupled Sampling | 68.9 | 62.8 | 78.3 | 66.4 |
| **Coupled-GRPO** | **73.2** | **68.3** | **78.6** | **67.5** |

最值得关注的是 Decoupled 与 Coupled 的对比。

因为两者使用相同数量的带噪样本。

| Benchmark | Decoupled | Coupled | 提升 |
|---|---:|---:|---:|
| HumanEval | 68.9 | 73.2 | +4.3 |
| HumanEval+ | 62.8 | 68.3 | +5.5 |
| MBPP | 78.3 | 78.6 | +0.3 |
| MBPP+ | 66.4 | 67.5 | +1.1 |

这说明在该实验中，性能提升不仅仅来自使用了更多 Forward，也来自互补采样本身的设计。

---

#### 9.2 消融实验二：Reward 曲线

[Figure 7 原图，第 9 页](https://arxiv.org/pdf/2506.20639#page=9) 包含三组对照实验。

![Figure 7：左图比较 d1、Full Mask 和 Coupled-GRPO，中图对比互补和独立掩码，右图对比不同 Rollout 温度](./assets/diffucoder-fig7.png)

##### 左图：d1 vs Full Mask vs Coupled-GRPO

- d1：训练过程中出现明显的 Reward 崩溃。
- Full Mask：初期提升，后期出现退化。
- Coupled-GRPO：整体表现更稳定，Reward 持续处于较高水平。

##### 中图：Coupled vs Decoupled

- Decoupled：训练中后期出现明显下降。
- Coupled：整体保持更稳定的提升。

说明在相同掩码采样数量下，引入互补约束有助于改善训练稳定性。

##### 右图：Temperature 1.0 vs 1.2

- Temperature 1.0：Reward 提升有限。
- Temperature 1.2：获得更高的 Reward。

这也和第四章的结论相呼应：

**更丰富的 Rollout 多样性，有助于 RL 发现并强化正确的解决方案。**

---

#### 9.3 最终模型性能

| Benchmark | Instruct | + Coupled-GRPO | 提升 |
|---|---:|---:|---:|
| HumanEval | 72.0 | **73.2** | +1.2 |
| HumanEval+ | 65.2 | **68.3** | +3.1 |
| MBPP | 75.1 | **78.6** | +3.5 |
| MBPP+ | 61.9 | **67.5** | +5.6 |
| BigCodeBench-C Full | 35.7 | **40.4** | +4.7 |
| BigCodeBench-C Hard | **12.2** | 10.8 | −1.4 |
| BigCodeBench-I Full | 34.0 | **37.5** | +3.5 |
| BigCodeBench-I Hard | 8.8 | **10.8** | +2.0 |

八项指标中，七项取得提升。

论文摘要中报告的 EvalPlus 提升 4.4 个百分点，就是 HumanEval+ 和 MBPP+ 两项增益的平均值四舍五入到小数点后一位。

---

### 十、第五章最值得记住的核心思想 {#coupled-summary}

我觉得整篇 Coupled-GRPO 可以浓缩成下面三个问题。

| 问题 | 解决方案 |
|---|---|
| Diffusion 无法像 AR 一样直接计算每个 Token 的标准条件概率 | 使用扩散去噪目标构造代理 Log Probability |
| Monte Carlo Sampling 需要大量 Forward | 使用 Full Mask 加一对互补 Partial Mask |
| 独立随机 Mask 存在 Token 遗漏、重复以及估计方差 | 使用 Complementary Mask 保证完整覆盖 |

如果仅从算法创新的角度看，Coupled-GRPO 并没有重新发明 GRPO。

它主要改变的是：

```text:no-line-numbers
传统 AR-GRPO：

AR Forward
     ↓
Token Log Probability
     ↓
GRPO Loss


Coupled-GRPO：

Full Mask + Partial Mask + Complement Mask
                    ↓
       Estimated Token Log Probability
                    ↓
               GRPO Loss
```

**它真正创新的地方，是为 Masked Diffusion Language Model 设计了一种低采样成本、完整 Token 覆盖、较低方差的策略概率估计方法。**

而这个概率估计问题，实际上也是整个 dLLM 强化学习领域非常基础、非常重要的一个技术问题。

## 一、Appendix C.3：Decoding Timesteps（推理加速实验） {#decoding-timesteps}

📄 [原论文 Figure 11，第 26 页](https://arxiv.org/pdf/2506.20639#page=26)

### 1. 实验动机

还记得第四章学习的 [AR-ness](#ar-ness) 吗？

作者发现，经过 Coupled-GRPO 训练后，模型的 Global AR-ness 明显下降。

那么自然产生一个问题：

**既然模型不再那么依赖从左到右的生成顺序，能否让它一次生成更多 Token，从而实现推理加速？**

### 2. 实验设置

假设需要生成 512 个 Token。

| 配置 | Diffusion Steps | 平均每步生成 Token |
|---|---:|---:|
| 1×（默认） | 512 | 1 |
| 2×（加速） | 256 | 2 |

```text:no-line-numbers
1× Decoding：

M M M M M M M M
A M M M M M M M
A B M M M M M M
A B C M M M M M
...
A B C D E F G H

需要 8 次 Forward


2× Decoding：

M M M M M M M M
A M M M M M M H
A M M D M M G H
A B M D M F G H
A B C D E F G H

需要 4 次 Forward
```

观察当推理步数减少一半时，模型的性能下降多少。

### 3. 实验结果 ⭐

![DiffuCoder Figure 11：对比不同 SFT 轮数和 GRPO 采样温度下，解码步数减半前后的代码生成分数](./assets/diffucoder-fig11.png)

下表为 Figure 11 中标注的**相对性能下降比例，降幅越小越好**。

| Benchmark | SFT 1 Epoch | SFT 5 Epoch | GRPO（T=0.2） | GRPO（T=0.4） |
|---|---:|---:|---:|---:|
| HumanEval | −26.4% | −30.6% | −20.9% | **−16.7%** |
| HumanEval+ | −28.3% | −29.9% | −18.5% | **−17.0%** |
| MBPP | −19.3% | −14.0% | −16.9% | **−9.4%** |
| MBPP+ | −19.2% | −14.1% | −17.1% | **−9.5%** |

以 HumanEval 为例（柱高按原图取近似值）：

```text:no-line-numbers
SFT：

512 Steps    ████████████████████████████████████  72
256 Steps    █████████████████████████             50
                                                    ↓30.6%

GRPO（T=0.4）：

512 Steps    █████████████████████████████████████ 73
256 Steps    ███████████████████████████████       61
                                                    ↓16.7%
```

### 4. 实验结论

作者认为：

1. Coupled-GRPO 可以进一步提升模型的并行生成能力。
2. 适当提高采样温度，可以缓解减少解码步数导致的性能下降。
3. AR-ness 可以作为观察模型并行生成潜力的指标。

但要注意两个问题：

- RL 在相同温度 0.2 下并非所有指标都改善了，最佳结果还受 Temperature 调整影响。
- 这里的 2× 指解码步数减半，并没有直接证明端到端推理速度严格翻倍。

**我的理解：Coupled-GRPO 的价值不仅在于提升代码正确率，还可能让模型更加适应并行解码。不过性能损失依然存在。**

---

## 二、Appendix D：Discussion & Limitations {#limitations}

📄 [原论文第 27 页](https://arxiv.org/pdf/2506.20639#page=27)

作者主要提出了五个尚未解决的问题。

| 局限性 | 具体问题 |
|---|---|
| **Data Quality** | 完全依赖开源数据，高质量预训练和 RL 数据有限 |
| **Template Sensitivity** | RL 训练的 Prompt 模板比较固定，可能影响泛化能力 |
| **Python Code** | 主要针对 Python，尚未充分验证其他编程语言 |
| **Long Reasoning** | 没有进行长思维链训练，受限于序列长度和推理速度 |
| **Entropy Analysis** | 尚未深入研究 RL 训练过程中 Token 熵的变化规律 |

另外，[Appendix C.4，第 26 页](https://arxiv.org/pdf/2506.20639#page=26) 有两个细节值得额外注意。

### 1. RL 训练过程中，没有出现明显的回答长度增长

作者在 Appendix C.4 中提到：

> We monitored the completion length during GRPO training but did not observe a consistent increase in length as seen in AR GRPO training.

也就是说，并没有观察到类似部分 AR 推理模型经过 RL 后逐渐产生更长回答的现象。

作者推测，这可能是因为训练任务没有鼓励长链式推理。

### 2. Diffusion 的 RL 训练反而更慢

原文：

> In our experimental environment, the end-to-end GRPO training time for DiffuCoder is twice that of the AR model Qwen-2.5-Coder.

| 模型 | 端到端 GRPO 训练耗时 |
|---|---:|
| Qwen2.5-Coder | 1× |
| DiffuCoder | **2×** |

虽然 Diffusion 具有并行推理的潜力，但是在作者当前的实验环境下，**DiffuCoder 的端到端 GRPO 训练耗时达到了 AR 模型的两倍。**

这也是当前扩散语言模型后训练面临的实际效率问题。

---

## 三、DiffuCoder 全文总结 {#summary}

至此，这篇论文的核心内容已经全部学习完毕。

我认为最值得记住的是以下六个发现。

| 研究内容 | 核心结论 |
|---|---|
| AR-to-Diffusion | 可以继承已有 Code LLM 权重进行扩散适配 |
| Mid-training | 高质量中间训练对恢复代码能力非常重要 |
| AR-ness | 架构上的非自回归不代表生成行为上的非自回归 |
| Entropy Sink | 置信度的位置偏差可以解释部分 AR 生成倾向 |
| Sampling Temperature | 同时影响 Token 内容和生成顺序的多样性 |
| Coupled-GRPO | 通过互补 Mask 改善策略概率估计与 RL 训练稳定性 |

整篇论文的研究逻辑：

```text:no-line-numbers
训练 DiffuCoder
       ↓
发现 SFT 的收益明显弱于 AR
       ↓
希望通过 RL 进一步提升性能
       ↓
首先研究模型实际如何生成代码
       ↓
发现 AR Bias 和 Entropy Sink
       ↓
提高 Temperature，扩大探索空间
       ↓
解决 Diffusion Log Prob 估计问题
       ↓
提出 Coupled-GRPO
       ↓
提升代码正确率与并行生成潜力
```

**DiffuCoder 这篇论文最大的价值，是同时做了生成机制分析和针对生成机制的后训练算法设计，而不只是训练了一个新的代码模型。**

[下一篇：03. Dream-Coder（必读）→](./dream-coder.md)
