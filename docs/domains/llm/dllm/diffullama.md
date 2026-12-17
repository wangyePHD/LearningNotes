---
type: paper
tags: ['LLM', 'Diffusion']
status: done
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

### 四、引言最后，作者打算怎样验证能力是否保留下来？

作者把 GPT-2 和 LLaMA 2 适配为 127M、355M 和 7B 的扩散模型。除了看语言建模的困惑度，还考察推理、代码生成和中间填充等任务。**改成扩散之后，原来会做的题还会不会做？又有哪些任务能真正受益于右侧上下文？**

## Method：把 AR 模型改成扩散模型的三个设计 {#method}

先加载 GPT-2 或 LLaMA 2 的预训练权重，再把训练任务从「读干净的前文，接着写」改成「读一段带空位的文本，把原词填回来」。[论文 §3.3](https://arxiv.org/pdf/2410.17891#page=5) 的三个设计分别回答：**能看哪里、从哪里读出答案、要不要告诉模型现在有多少噪声。**

![DiffuLLaMA 论文图 1：左侧 AR 错位预测，中间逐渐开放右侧注意力，右侧用带噪输入和错位预测恢复原词](./assets/diffullama-fig1.png)

*原图：[Gong 等，Figure 1，PDF 第 3 页](https://arxiv.org/pdf/2410.17891#page=3)。从左到右看，注意中间橙色格子的变化，以及左右两边预测目标与输入位置的对应关系。*

### ① Attention Mask Annealing：逐渐放开右侧视野

看 Figure 1 中间的橙色格子。先只盯着第 2 行：原来的因果注意力（Causal Attention）只允许第 2 个位置看自己和左边。去噪时，我们希望它也能从右侧得到线索。作者提出在继续训练中逐渐增加右侧可见的上下文，最后变成全注意力（Full Attention，也就是这里的双向注意力）。

```text:no-line-numbers
同一份带噪输入        A    [M]    C    [M]    E

第 2 个位置能看到什么？（· 表示注意力不允许读）
因果注意力           A    [M]    ·     ·     ·
过渡中的一种情况      A    [M]    C     ·     ·
全注意力             A    [M]    C    [M]    E
```

注意最后一行：**放开右侧视野，不等于把答案也放出来。** 第 4 个位置虽然能读了，但读到的仍然是 `[M]`，不是原词 `D`。退火改变的是注意力连接，不是输入里遮住了多少词。

[§4.1 的实际配置](https://arxiv.org/pdf/2410.17891#page=6)也值得看：DiffuGPT 用了 10,000 步注意力退火；DiffuLLaMA 7B 为了使用 FlashAttention 2，直接切到双向注意力。**两者最终都用 Full Attention，区别在于是否逐渐过渡。**

### ② Shift Operation：遮住 B，仍然让 A 所在的位置预测 B

看 Figure 1 左右两边。原来的 AR 模型习惯用第 1 个位置的输出预测第 2 个词。现在把 `B` 遮住了，能不能继续让第 1 个位置负责猜它？

![普通掩码扩散从第 2、4 列读出 B、D；DiffuLLaMA 从第 1、3 列读出预测，再填回相应空位](./assets/diffullama-shift.svg)

*示意图：橙色是被遮住的位置，绿色是读出的预测。箭头指向预测要填回的空位，不表示 Attention 的方向。*

| 预测同一个 `B` | 从哪里读出预测？ | 能参考右边的 `C`、`E` 吗？ |
| --- | --- | --- |
| 标准 AR | 第 1 个位置 `A` | 不能 |
| 普通掩码扩散 | 第 2 个位置 `[M]` | 能 |
| DiffuLLaMA（双向注意力） | 第 1 个位置 `A` | 能 |

DiffuLLaMA 的输入是 `A [M] C [M] E`。第 1 个位置仍负责预测 `B`，现在还能参考 `C` 和 `E`，而真正的答案 `B` 已经被遮住了。**保留的是从哪里读出预测，不是必须按什么顺序生成。** 带噪输入本身仍然需要通过继续预训练来适应。

对应到 [Algorithm 1 第 9 行](https://arxiv.org/pdf/2410.17891#page=5)，作者把 logits 右移一位，让它们对齐原词。下面用切片实现相同的位置配对，只展示 `B` 和 `D` 这两个目标，省略首位边界和时间权重。

```python
# 原文 x0 = [A, B, C, D, E]，输入 xt = [A, M, C, M, E]
pred = logits[:, :-1]             # 第 1、2、3、4 个位置的输出
labels = x0[:, 1:]                # 对应 B、C、D、E
mask = xt[:, 1:] == MASK_ID       # True, False, True, False
loss = cross_entropy(pred[mask], labels[mask])
```

**遮住谁，就拿谁的原词算损失。** 变的是读出预测的位置：`B` 和 `D` 分别用第 1、3 列的输出，同一次前向就能一起算出来。

### ③ Time-Embedding-Free：不额外告诉 Transformer 现在是第几步

假设只给你看下面三行，不告诉你各自的扩散时间。哪一行噪声最大？

```text:no-line-numbers
A    B    C    D   [M]     1 个空位
A   [M]  [M]   D   [M]     3 个空位
[M] [M]  [M]  [M]  [M]     5 个空位
```

数一数空位，就能粗略判断遮盖程度。作者据此沿用了 AR 主干，不再额外增加一个把时间步 `t` 编码成向量的模块。空位数量是线索，但随机遮盖意味着不能从一条短句精确反推出 `t`。

```python
# 常见的图像扩散模型：显式输入时间步
pred = model(xt, timestep=t)

# DiffuLLaMA：模型直接读取带空位的文本
logits = model(xt)
```

**没有时间嵌入，不等于训练时不用 `t`。** 构造输入时，`t` 决定每个词被遮住的概率；计算损失时，`1/t` 是权重。省掉的只是把 `t` 单独传给 Transformer 这一步。

::: tip 三点速记
- **Attention**：让模型能看右边。可以逐渐放开，也可以直接切换。
- **Shift**：遮住第 2 个词，仍用第 1 个位置预测它。
- **Time Embedding**：从空位感知噪声程度，不新增时间嵌入层。
:::

*我的理解：作者想尽量少改已有模型的计算习惯。需要改变的是输入如何加噪、上下文如何读取；可以保留的是已有权重和预测位置关系。至于哪些设计真正有效，要看后面的对照实验。*

## 实验：哪些设计有效？转换后超过原始 AR 了吗？ {#experiments}

### ① 消融：最关键的是保留 Shift

完整重跑大规模预训练成本太高，作者先在 GSM8K-Symbolic 数学任务上做小规模实验。下表是[§4.5，Table 3](https://arxiv.org/pdf/2410.17891#page=9) 的准确率（%）。**这是 GPT-2 上的消融，不是 LLaMA 2 7B 上的实测收益。**

| 训练方式 | 随机初始化 | GPT2-S 初始化 | GPT2-M 初始化 |
| --- | ---: | ---: | ---: |
| AR | 30.5 | 44.8 | 45.6 |
| 连续扩散 | 27.9 | 19.2 | 20.2 |
| 离散扩散，去掉 Shift | — | 33.5 | 34.5 |
| 离散扩散，去掉注意力退火 | — | 43.3 | 47.2 |
| 离散扩散，完整方法 | 28.0 | **45.4** | **49.7** |

看最后一列，同样从 GPT2-M 出发：

- **Shift**：改成从空位本身预测，准确率从 49.7 降到 34.5，掉了 **15.2 个百分点**。保留 AR 原来的预测位置关系很重要。
- **Attention Mask Annealing**：直接切到双向注意力，从 49.7 降到 47.2，只掉了 **2.5 个百分点**。这也解释了为什么作者训练 7B 时愿意省掉退火，方便使用 FlashAttention 2。
- **Time-Embedding-Free**：没有单独做消融。只能说不加时间嵌入也能完成转换，不能说去掉它会提升性能。

再横着看：随机初始化时，连续和离散扩散几乎打平（27.9 vs 28.0）；换成 GPT2-S 权重后，离散扩散升到 45.4，连续扩散反而降到 19.2。作者认为离散扩散的训练目标与 AR 更接近，因而更容易迁移。这个结果只针对论文测试的连续扩散方案。

### ② 直接做任务微调，还是先做 Diffusion CPT？ {#diffusion-cpt}

**CPT（Continued Pre-Training）就是接着做一阶段预训练。** Diffusion CPT 从已有 AR 权重出发，调整注意力，把训练目标从预测下一个词改成恢复被遮住的词，再继续预训练。比如 LLaMA 2 7B 就这样又训练了约 60B Token。

这里要区分两次训练：**先用通用语料适应扩散生成，再用数学题学习解题**。如果跳过第一步，直接在数学题上换成扩散目标，效果差多少？

| 训练路径（[Table 3 下方正文](https://arxiv.org/pdf/2410.17891#page=9)） | GPT2-S | GPT2-M |
| --- | ---: | ---: |
| GPT-2 → AR 数学微调 | 44.8 | 45.6 |
| GPT-2 → 直接用扩散目标做数学微调 | 45.4 | 49.7 |
| GPT-2 → Diffusion CPT 得到 DiffuGPT → 扩散数学微调 | **50.2** | **61.8** |

对 GPT2-M，直接换目标比 AR 微调高 **4.1 个百分点**；先做 Diffusion CPT 再微调，又比直接换目标高 **12.1 个百分点**。这说明提前适应扩散生成对这项任务有帮助。不过第三条路径多了一轮预训练，不能据此断言相同算力下扩散训练优于 AR。

### ③ 7B 转换后，超过原始 LLaMA 2 了吗？ {#ar-comparison}

**整体没有。** [Table 1](https://arxiv.org/pdf/2410.17891#page=7) 中，DiffuLLaMA 在知识问答、词预测和四项常识推理上都落后，数学微调后和填空任务上分数更高。

| 任务 | LLaMA 2 7B | DiffuLLaMA 7B | 分差 |
| --- | ---: | ---: | ---: |
| TriviaQA | 45.4 | 18.5 | −26.9 |
| LAMBADA | 68.8 | 53.9 | −14.9 |
| HellaSwag | 74.9 | 58.7 | −16.2 |
| WinoGrande | 67.1 | 56.4 | −10.7 |
| SIQA | 44.8 | 43.2 | −1.6 |
| PIQA | 78.3 | 63.3 | −15.0 |
| GSM8K（任务微调后） | 58.6 | **63.1** | +4.5 |
| ROCStories 故事填空（ROUGE-1） | 11.6 | **23.3** | +11.7 |
| HumanEval 单行代码填空（Pass@1） | 1.7 | **15.5** | +13.8 |

作者推测，继续预训练只用了 SlimPajama 和 StarCoder 的一部分数据，可能不足以保留原模型的通用知识。论文没有单独验证这是不是掉分的主因。

**代码填空从 1.7 到 15.5，能说明扩散更擅长写代码吗？** 主表里的 LLaMA 2 只能看空位前面的代码，DiffuLLaMA 还能看后面。两者拿到的线索不同。

作者在[附录 C.3，Table 8](https://arxiv.org/pdf/2410.17891#page=25) 换用 CodeLLaMA，双方都用 100M StarCoder Token 微调，让 AR 也学习根据前后文填空（FIM）。这时两种 AR 输入顺序 SPM、PSM 的 Pass@1 分别为 **80% 和 74%**，Diffu-CodeLLaMA 为 **76%**，落在两者之间。

**读完这篇要记住的是：** 已有 AR 权重能用来训练扩散模型，保留错位预测尤其有效。但成功转换不等于完整保留原来的能力，更不等于全面超越原始 AR。

[下一篇：02. DiffuCoder（必读）→](./diffucoder.md)
