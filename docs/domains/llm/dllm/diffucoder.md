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
