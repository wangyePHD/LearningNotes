---
type: paper
tags: ['LLM', 'Diffusion']
status: reading
group: 'Coding dLLM · 逐篇阅读'
summary: 'Scaling Diffusion Language Models via Adaptation from Autoregressive Models'
prev: false
next: false
---

# 01. DiffuLLaMA（选读）

*Scaling Diffusion Language Models via Adaptation from Autoregressive Models*

[阅读 PDF](https://arxiv.org/pdf/2410.17891) · [arXiv](https://arxiv.org/abs/2410.17891) · [返回清单](./coding-reading.md) · [回到主线：DiffuCoder →](./diffucoder.md)

## Motivation：为什么要改变从左到右的生成方式？ {#motivation}

写一个复杂程序时，我们往往先列出几个函数，约定好接口，再分别填入实现。写到后面，发现前面的接口不合适，还可以回头改。

标准自回归（AR）解码每次只能在末尾追加一个 Token。假如写到 `E` 才发现 `C` 错了，这次解码不能直接把前面那个 `C` 换掉。

```text:no-line-numbers
AR 续写      A → AB → ABC → ABCD → ABCDE
                         ↑           ↑
                       写下 C       发现 C 有问题
```

这就是作者在[引言开头](https://arxiv.org/pdf/2410.17891#page=1)点出的两个困难：

> Notable challenges include difficulties in future planning … and self-correction.

- **Future planning（提前规划）**：前面的决定要先做，后面的具体内容还没生成。模型可以先写计划，但不能直接拿尚未写出的实现来调整前面的接口。
- **Self-correction（自我纠错）**：已经输出的词不会在普通续写中被原地改写。要修正它，通常得另做编辑或重新生成。

那能不能先留出空位，把前后两端确定下来，再补中间？下面是示意，`M` 表示尚未填好的位置。

```text:no-line-numbers
初始草稿    M M M M M M
第一轮      A M M M M F    先确定开头和结尾
第二轮      A B M D M F    同时填入 B 和 D
第三轮      A B C D E F    补齐剩余位置
```

这个例子里，填 `B` 时已经能参考结尾的 `F`。这就是**非顺序生成**对全局规划的吸引力。保留指定位置、只填空位，也给了用户控制生成内容的方式。若采样器允许重新打开已填位置，还可以回头修正 `C`。

原文用的是 *potential* 和 *promising capabilities*。作者把这些能力当作探索扩散语言模型（DLM）的动机，并没有证明 AR 不能规划，或所有扩散解码器都会自动纠错。

## Introduction：为什么从已有 AR 模型出发？ {#introduction}

### 一、先解决一个比较不公平的问题

如果一个扩散模型的推理能力不如大型 AR 模型，原因是生成方式不行，还是模型太小、训练得不够？

作者在[引言第 2 页](https://arxiv.org/pdf/2410.17891#page=2)指出，当时作为对照的 Plaid、SEDD 等模型规模约为 127M–1B，训练数据不足 400B Token。直接把它们和大得多的 AR 模型比较，很难分清性能差异来自哪里。可要从零训练一个足够大的扩散模型，计算成本又很高。

作者于是把问题倒过来问：**既然已有的 AR 模型已经花了大量算力学习语言和世界知识，能否继承这些权重，只让它重新学习怎样生成？**

```text:no-line-numbers
GPT-2     → 继续预训练 → DiffuGPT
LLaMA 2   → 继续预训练 → DiffuLLaMA 7B
```

困难在于，已有研究尝试过类似转换，却在适配过程中丢失了原模型的能力。**能把权重加载进来，和能把原来的能力保留下来，是两件事。**

### 二、为什么不能只把因果注意力关掉？

这是引言中最关键的两句话：

> First, AR models employ causal masking to prevent future information leakage, whereas diffusion models utilize bi-directional attention masks. Second, an AR LM processes clean inputs to predict subsequent tokens at each step, while a diffusion model operates on noisy inputs to predict their denoised versions.

只看一个目标：恢复 `A B C D E` 中的 `B`。先问两个问题：**预测 `B` 时能看到什么？从哪个位置读出预测？**

```text:no-line-numbers
位置                  1     2     3     4     5
AR 训练输入           A     B     C     D     E
                     ↓
预测目标              B

普通掩码扩散输入       A    [M]    C    [M]    E
                           ↓
预测目标                    B
```

**第一道困难：能看到的信息变了。** AR 用第 1 个位置预测 `B`，此时只能读到 `A`。如果直接放开因果限制，却仍把干净的 `A B C D E` 送进去，第 1 个位置就能读到第 2 个位置上的答案 `B`。所以切换到双向注意力时，必须同时考虑输入和目标怎样构造。

**第二道困难：模型要做的题变了。** AR 读干净前缀，预测下一个词；普通掩码扩散读带空位的草稿，恢复原词。上例中，连负责预测 `B` 的位置也从第 1 个换到了第 2 个。原模型一直练习的是用 `A` 所在位置的隐藏状态预测 `B`，现在为什么一定要连这个习惯也改掉？

### 三、作者如何缩小这两道差距？

**先找共同点：能不能把 AR 也看成一种填空？** 想象一种特殊的前向加噪规则：严格从右往左，每次只遮一个词。把过程倒过来，就得到了熟悉的从左到右生成。

```text:no-line-numbers
加噪    ABCD → ABCM → ABMM → AMMM → MMMM
去噪    MMMM → AMMM → ABMM → ABCM → ABCD
```

这就是引言中 *unify their modeling objectives* 的意思。[§3.2](https://arxiv.org/pdf/2410.17891#page=4) 说明，在这种特定遮盖顺序下，反向生成对应标准 AR，训练目标也回到逐词交叉熵。作者借此建立两种建模方式的联系，并没有把 AR Loss 和 Diffusion Loss 直接相加。

![DiffuLLaMA 论文图 1：左侧 AR 错位预测，中间逐渐开放右侧注意力，右侧用带噪输入和错位预测恢复原词](./assets/diffullama-fig1.png)

*原图：[Gong 等，Figure 1，PDF 第 3 页](https://arxiv.org/pdf/2410.17891#page=3)。从左到右看，注意中间橙色格子的变化，以及左右两边预测目标与输入位置的对应关系。*

**看中间：Attention Mask Annealing。** 左边的橙色下三角表示每个位置只能读自己和左侧。训练过程中逐渐增加右侧可见的上下文，直到整张图都变成橙色。这样做的意图是让模型逐渐适应双向信息，而不是一下子改变所有位置的计算条件。

**看左右两边：Shift Operation。** 作者保留了 AR 原有的错位预测关系。还是刚才的例子：

| 预测同一个 `B` | 从哪里读出预测？ | 能参考右边的 `C`、`E` 吗？ |
| --- | --- | --- |
| 标准 AR | 第 1 个位置 `A` | 不能 |
| 普通掩码扩散 | 第 2 个位置 `[M]` | 能 |
| DiffuLLaMA（双向注意力） | 第 1 个位置 `A` | 能 |

DiffuLLaMA 的输入是 `A [M] C [M] E`。第 1 个位置仍负责预测 `B`，现在还能参考 `C` 和 `E`，而真正的答案 `B` 已经被遮住了。**保留的是从哪里读出预测，不是必须按什么顺序生成。** 带噪输入本身仍然需要通过继续预训练来适应。

::: tip 区分方法设计与实际训练配置
[§3.3](https://arxiv.org/pdf/2410.17891#page=5) 还说明，作者没有给原模型新增时间嵌入层，模型可从空位数量大致感知噪声水平。[§4.1](https://arxiv.org/pdf/2410.17891#page=6) 则区分了两个实际配置：DiffuGPT 用了 10,000 步注意力退火；DiffuLLaMA 7B 为使用 FlashAttention 2，直接切换到双向注意力，没有使用退火。图中间画的是一种适配策略，不是每个版本都必须经历的阶段。
:::

### 四、引言最后，作者打算怎样验证能力是否保留下来？

作者把 GPT-2 和 LLaMA 2 适配为 127M、355M 和 7B 的扩散模型。除了看语言建模的困惑度，还考察推理、代码生成和中间填充等任务。**这次读引言，先留下一个判断标准：改成扩散之后，原来会做的题还会不会做？又有哪些任务能真正受益于右侧上下文？**

*我的理解：作者想尽量少改已有模型的计算习惯。需要改变的是输入如何加噪、上下文如何读取；可以保留的是已有权重和预测位置关系。至于哪些设计真正有效，要看后面的对照实验。*
