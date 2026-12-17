---
type: survey
tags: ['LLM', 'Diffusion']
status: reading
summary: 'Discrete Diffusion / Continuous Diffusion'
---

# dLLM 综述

## 01. Generative Paradigm {#generative-paradigm}

### 从图像扩散出发：什么是语言的噪声？

先看一句话。假设每个词都是一个 Token，只给第二个位置加噪：

```text
原句      The   cat     is sitting on the mat
遮住      The   [MASK]  is sitting on the mat
重抽      The   dog     is sitting on the mat
```

第一种像完形填空，空在哪儿一眼就能看出来。第二种更像改错：`dog` 本身是合法的词，整句话甚至读得通。只看加噪后的句子，模型并不知道哪个位置被动过。

这两种做法都能让原来的 `cat` 消失。那为什么不像图像扩散里的 DDPM 一样，直接给 `cat` 加一点高斯噪声？

假设 `Cat` 的 Token ID 是 `2`。加噪得到 `2.37`，词表里没有这个编号。就算四舍五入也不解决问题：编号相邻的两个词，含义未必相近。

于是有两条路线：

- **Discrete Diffusion**：保留离散的 Token，换一种加噪方式。比如把词遮住，或者随机换一个词。
- **Continuous Diffusion**：先把 Token 映射成连续向量，再像处理图像一样加高斯噪声。

### Discrete Diffusion：怎么读转移矩阵？

先不看矩阵。把词表缩小到 `A`、`B`、`C`，盯住句子里的同一个位置。假设现在写着 `A`，我们规定：下一步有 80% 的概率还是 `A`，变成 `B` 和 `C` 的概率各是 10%。

```text
             当前是 A
                │
       ┌────────┼────────┐
      80%      10%      10%
       ↓        ↓        ↓
       A        B        C
```

把这三根箭头从左到右写下来，就是一行 `[0.8, 0.1, 0.1]`。它表示三种可能性，实际抽一次只会得到其中一个 Token。

如果现在是 `B` 呢？沿用同样的规则：80% 保持原样，另外两个词各占 10%。这次 80% 就应该写在 `B` 那一列。再补上 `C`，得到完整的表：

| 现在 ↓ / 下一步 → | A | B | C |
| --- | ---: | ---: | ---: |
| **A** | **0.8** | 0.1 | 0.1 |
| **B** | 0.1 | **0.8** | 0.1 |
| **C** | 0.1 | 0.1 | **0.8** |

试着查一次表：**现在是 `B`，下一步是 `C` 的概率是多少？** 先找左边的 `B`，沿着这一行走到 `C` 列，读到 `0.1`，也就是 10%。

这里的行和列都是**同一个位置在两个时刻的取值**，不是句子里第几个词。每行加起来都是 1，因为这一行列出了从当前状态出发的所有可能。

**把表写成公式。** 去掉行名和列名，按 `A、B、C` 的顺序保留数字，就得到第 $t$ 步的状态转移矩阵：

$$
Q_t=\begin{bmatrix}
0.8 & 0.1 & 0.1 \\
0.1 & 0.8 & 0.1 \\
0.1 & 0.1 & 0.8
\end{bmatrix}.
$$

把刚才查表的动作翻译成数学符号：行名 `B` 记作 $u$，列名 `C` 记作 $v$。竖线右边是已知的当前状态，左边是要问的下一状态：

$$
[Q_t]_{uv}=q(x_t=v\mid x_{t-1}=u).
$$

这张表描述的是**一步**：已知上一步，问下一步。下面换两套规则来回答同一个问题：**从 `A` 出发，如果第一步都有 80% 的概率看到 `A`，第二步看到 `A` 的概率也一样吗？**

#### Masked Diffusion：只能遮住，不能换成别的词

现在增加一个特殊状态 `M = [MASK]`。还是从 `A` 出发，80% 保留，剩下的 20% 全部用来遮住 `A`。因为不允许 `A` 变成 `B` 或 `C`，第一行就变成了 `[0.8, 0, 0, 0.2]`。

| 现在 ↓ / 下一步 → | A | B | C | M |
| --- | ---: | ---: | ---: | ---: |
| **A** | **0.8** | 0 | 0 | 0.2 |
| **B** | 0 | **0.8** | 0 | 0.2 |
| **C** | 0 | 0 | **0.8** | 0.2 |
| **M** | 0 | 0 | 0 | **1** |

最后一行 `[0, 0, 0, 1]` 表示：**如果现在已经是 `M`，下一步就一定还是 `M`**。这种一旦进入就不会离开的状态，叫作前向过程的**吸收态**。

**连续加噪两步，原来的 `A` 还有多大概率看得见？**

![累计保留概率：100%、80%、64%、51.2%；虚线标记上一步仍然可见的比例](./assets/mask-survival.svg)

为什么第二步累计遮盖了 36%，而不是 40%？因为第一步之后只剩 80% 可见，第二步新增的遮盖只有 $0.8\times0.2=0.16$。反过来看，`A` 要留到第二步，就得连续两次没被遮住：$0.8\times0.8=0.64$。

**从两步推广到任意步。** 如果每一步都一样，连续三次没被遮住的概率就是 $0.8^3=0.512$。如果每步的遮盖概率不同，就把每一步的保留概率依次乘起来。

记第 $s$ 步的遮盖概率为 $\beta_s$，这一步的保留概率就是 $1-\beta_s$。用 $\bar\alpha_t$ 表示从起点到第 $t$ 步一直没被遮住的概率。下面的 $\prod$ 就是连乘：

$$
\bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s).
$$

**现在换一个问法。** 不再问「上一步是 `A`，下一步是什么」，而是问「最初是 `A`，到了第 $t$ 步会看到什么」。这就是条件从 $x_{t-1}$ 变成 $x_0$ 的原因。

例如，原词是 `A`，第 2 步只有三种概率需要填：看到 `A` 是 64%，看到 `M` 是 36%，看到 `B` 或 `C` 是 0。下面的分段公式就是把这三行写到一起。$i$ 是句子中的位置，$v$ 是我们想查的结果：

$$
q(x_t^i=v\mid x_0^i)=
\begin{cases}
\bar\alpha_t & v=x_0^i,\\
1-\bar\alpha_t & v=\text{[MASK]},\\
0 & \text{其他情况}.
\end{cases}
$$

**用代码直接采样。** 既然知道第 2 步的保留概率是 64%，就可以直接抽一次，不必真的遮两轮。下面三段伪代码都从原始序列直接采样到指定时刻。`a_bar` 对应 $\bar\alpha_t$。

```python
def masked_noise(x0, a_bar):
    keep = rand(x0.shape) < a_bar  # 每个位置独立抽一个 [0, 1) 的数
    return where(keep, x0, MASK)   # 小于阈值就保留，否则遮住
```

若 `a_bar = 0.64`，每个位置有 64% 的概率保留原词，不要求一条短句恰好保留 64% 的词。

#### Uniform Diffusion：重抽不一定换词

回到最开始那张只有 `A、B、C` 的表。为什么它的第一行恰好是 `[0.8, 0.1, 0.1]`？我们可以用下面的规则得到它：

```text
                  当前是 A
                     │
          ┌──────────┴──────────┐
       70% 直接保留          30% 均匀重抽
          │                     │
          │             ┌───────┼───────┐
          ↓             ↓       ↓       ↓
          A             A       B       C
         70%           10%     10%     10%
```

最后看到 `A` 有两条路径：直接保留，或者重抽又抽回 `A`。

$$
P(x_1=A\mid x_0=A)=\underbrace{0.7}_{\text{直接保留}}+\underbrace{0.3\times\frac{1}{3}}_{\text{重抽又命中}}=0.8.
$$

现在再把两张表并排看。蓝框都从 `A` 出发，往右读：左图剩下的 20% 只能去 `M`，右图则分给了 `B` 和 `C`。

![两种单步转移矩阵：从 A 出发，Masked 只能保留或遮住，Uniform 可以抽到 A、B、C](./assets/discrete-transition.svg)

**第二步还会看到 `A` 吗？** 除了连续两步都是 `A`，还有两种可能：第一步变成了 `B` 或 `C`，第二步又抽回了 `A`。下面只画出终点为 `A` 的路径。

![从 A 出发，两步后看到 A：经 A 的概率是 64%，经 B 和经 C 各是 1%，合计 66%](./assets/two-step-paths.svg)

沿着一条路径，把两步的概率**相乘**。比如先从 `A` 变成 `B`，再从 `B` 回到 `A`，概率是 $0.1\times0.1=0.01$。三条路互不重叠，把它们的概率**相加**，就是 $64\%+1\%+1\%=66\%$。

Masked 只有 64%，因为第一步一旦变成 `M`，第二步就回不来了。**差的两个百分点，正是 Uniform 多出来的两条路。**

**矩阵乘法在算什么？** 假设两步都用同一个矩阵 $Q$。用行向量 $p_t$ 按 `A、B、C` 的顺序记录第 $t$ 步的概率。起点确定是 `A`，所以 $p_0=[1,0,0]$。第一步就是取出 $Q$ 的第一行：$p_1=p_0Q=[0.8,0.1,0.1]$。

现在只问第二步看到 `A` 的概率。读 $p_1$ 得到「第一步分别在哪」，读 $Q$ 的**第一列**得到「从那里到 `A` 的概率」。对应相乘再相加，就是刚才的三条路：

$$
\underbrace{\begin{bmatrix}0.8&0.1&0.1\end{bmatrix}}_{p_1}
\underbrace{\begin{bmatrix}0.8\\0.1\\0.1\end{bmatrix}}_{Q\text{ 的第一列}}
=0.64+0.01+0.01=0.66.
$$

再对 `B`、`C` 两列做同样的事，就得到完整分布：

$$
p_2=p_1Q=\begin{bmatrix}0.66&0.17&0.17\end{bmatrix}.
$$

**不用逐步乘矩阵，能直接算出 66% 吗？** 可以。把所有结果按「有没有重抽过」分成两组：

- 两步都没重抽：概率是 $0.7^2=0.49$，这时一定是 `A`。
- 至少重抽过一次：概率是 $1-0.49=0.51$。只看最后一次重抽，抽中 `A` 的概率是 $1/3$。

所以第二步看到 `A` 的概率是 $0.49+0.51/3=0.66$。结果和刚才逐条数路径一样。

推广到 $K$ 个词：令 $\beta_s$ 为第 $s$ 步的重抽概率，$\bar\alpha_t$ 仍按前面的连乘计算，但在这里指**从未触发重抽**的概率。下面第一项只在查询原词时才算，第二项则是所有词都能分到的重抽概率：

$$
q(x_t^i=v\mid x_0^i)=\bar\alpha_t\,\mathbf{1}[v=x_0^i]+\frac{1-\bar\alpha_t}{K}.
$$

```python
def uniform_noise(x0, a_bar, K):
    keep = rand(x0.shape) < a_bar
    redraw = randint(0, K, size=x0.shape)  # 允许抽回原词
    return where(keep, x0, redraw)
```

当 `a_bar = 0`，原词是 `A` 还是 `B` 都不会影响结果，三个词各占 $1/3$。**噪声抹掉的是关于原词的信息，不是让原词绝对不能出现。**

这也解释了反向生成的差别：Masked 的空位一目了然；Uniform 看到的全是合法 Token，模型还要判断哪些位置值得修改。DiffusionGemma 在当前生成块内允许反复修正，已经提交的旧块则被冻结。

### Continuous Diffusion：给向量加噪

前两种方法问的是「`A` 下一步会变成哪个词」。连续扩散换了一个问题：**如果用平面上的一个点表示 `A`，给它加噪之后，这个点会落在哪里？**

假设 `A` 对应的点是 $(1,0.2)$。每次都从这个点出发，独立加噪很多次。噪声越强，落点越分散，中心也越靠近原点。图中深色点是分布中心，蓝色越深表示越容易采到；三幅图不是同一条样本轨迹。

![同一个 A 的连续加噪分布：左侧为确定的嵌入，中间的分布逐渐扩散，右侧为以原点为中心的标准高斯](./assets/continuous-noise.svg)

**把图写成公式。** 用 $E$ 表示查嵌入表的操作，得到原始向量 $z_0=E(A)$。沿用 DDPM 的写法，先缩小原始向量，再加上随机的高斯噪声 $\epsilon$：

$$
z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

中图取 $\bar\alpha_t=0.64$，所以 $z_t=0.8z_0+0.6\epsilon$。分布中心是 $0.8\times(1,0.2)=(0.8,0.16)$。这里的 0.8 是**向量缩放系数**，不是保留 `A` 的概率。

```python
def continuous_noise(x0, a_bar):
    z0 = embed(x0)
    eps = randn_like(z0)
    return sqrt(a_bar) * z0 + sqrt(1 - a_bar) * eps
```

反向生成时，模型先在连续空间中去噪，再将结果读回离散 Token。

### 回看三种加噪方式

看伪代码的最后一行就能分清：Masked 和 Uniform 用 `where` **二选一**，每次得到的都是一个完整的 Token。Continuous 则把原始向量和高斯噪声**加权相加**，得到的是向量。

| 路线 | 加噪时做什么？ | 信息完全消失时 | 反向生成的直觉 |
| --- | --- | --- | --- |
| 离散 · Masked | 把 `A` 遮住 | 只剩 `[MASK]` | 填空 |
| 离散 · Uniform | 从词表中重新抽一个词 | `A`、`B`、`C` 等可能 | 辨认并修正错误 |
| 连续 · Continuous | 给 `A` 对应的向量加高斯噪声 | 标准高斯噪声 | 恢复向量，再读出词 |

## 02. Architecture {#architecture}

第一章问「怎么给语言加噪」，这一章问「模型在去噪时，能看到哪些信息，又有哪些计算可以复用」。下面五个设计可以出现在同一个模型里。

| 架构设计 | 要回答的问题 |
| --- | --- |
| [2.1 Bidirectional Transformer](#bidirectional-transformer) | 每个位置能看到哪些 Token？ |
| [2.2 Block Diffusion](#block-diffusion) | 哪些位置一起去噪，哪些按顺序生成？ |
| [2.3 Encoder-Decoder](#encoder-decoder) | 如何分开处理已知上下文与待生成内容？ |
| [2.4 Hybrid AR-Diffusion](#hybrid-ar-diffusion) | 如何结合自回归与扩散解码？ |
| [2.5 MoE](#moe) | 如何扩大模型容量，同时控制每个 Token 的计算成本？ |

### 2.1 Bidirectional Transformer：填空时，能不能看右边？ {#bidirectional-transformer}

试着补出下面两行的第二个词：

```text
只看左边：The [MASK]
看完两边：The [MASK] is sitting on the mat.
```

只看 `The`，能填的词太多了。看到右边的 `is sitting on the mat`，就有理由猜 `cat`。虽然 `dog` 也可能对，但右边的词已经帮我们缩小了范围。

**双向注意力的作用，就是让模型填第二个位置时，也能利用第三个位置及其右边的信息。** 这里的「右边」指当前输入里已经给出的内容，不是模型提前看见了正确答案。

#### 先看架构图：哪条连线不一样？

![BERT 原论文图 3：左侧 BERT 各层双向连接，中间 OpenAI GPT 只允许来自左侧和当前位置的信息，右侧为 ELMo](./assets/bert-fig3.png)

*架构对照图 · Devlin 等，[BERT](https://arxiv.org/pdf/1810.04805#page=13)，Fig. 3，PDF 第 13 页。*

从下往上读，黄色的 `E` 是输入表示，蓝色的 `Trm` 是 Transformer 层。只比较左边的 BERT 和中间的 OpenAI GPT，找一条线：**最右侧输入的信息，能不能传给最左侧位置？**

- **BERT：能。** 左图有从右下连向左上的箭头，同一层里可以同时利用左右文。
- **GPT：不能。** 中图的信息可以从左侧流向右侧，反过来不行。

借用 BERT 的图是为了看清信息流。双向注意力本身并不等于扩散生成；还要看怎样构造加噪输入，以及推理时怎样反复去噪。

#### 为什么 GPT 必须挡住右边，而 LLaDA 可以放开？

沿用第一章的字母例子。先不看公式，找一找：**模型要预测的 `B`，在输入里还看得见吗？**

```text
自回归训练：预测下一个位置
输入          A     B     C     D
              ↓     ↓     ↓     ↓
目标          B     C     D     E

掩码去噪：在原位置填空（以 LLaDA 为例）
输入          A    [M]    C    [M]
                    ↓           ↓
目标                B           D
```

**自回归训练**时，第 1 个位置要预测 `B`，而输入的第 2 个位置恰好就写着 `B`。如果允许第 1 个位置看右边，模型就可以直接抄答案。因此采用因果注意力（Causal Attention）。

**掩码去噪**时，`B` 和 `D` 已经被换成 `[M]`。第 2 个位置可以借助右边的 `C` 猜 `B`，却不能从输入中直接读出原来的 `B`。一次前向计算可以同时给两个空位打分，但采样时不一定一次把两个答案都定下来。

![LLaDA 原论文图 2：预训练时随机遮盖，监督微调时只遮盖回答，采样时反复预测并重新遮盖](./assets/llada-fig2.png)

*训练与采样流程图 · Nie 等，[Large Language Diffusion Models](https://arxiv.org/pdf/2502.09992#page=3)，Fig. 2，PDF 第 3 页。§2.2 说明灰色的 Mask predictor 是不使用因果掩码的 Transformer。*

图中打叉的方块表示 `[MASK]`。从左到右看同一个预测器在三个阶段分别看到了什么：

| 原图 | 模型看见什么？ | 需要预测什么？ |
| --- | --- | --- |
| (a) 预训练 | 随机遮盖后的整段文本 | 被遮住的原词 |
| (b) SFT | 完整问题和部分被遮盖的回答 | 回答里被遮住的词 |
| (c) 采样 | 完整问题和起初全被遮住的回答区域 | 每轮并行预测空位，按策略重新遮盖部分位置，继续去噪 |

#### 从连线到矩阵：只看第 2 行

第一章的状态转移矩阵问「一个词会变成哪个词」。这里的 Attention Mask 问「**句子中的一个位置，能读到哪些位置**」。两张矩阵的行和列含义不同。

把输入位置编号为 1 到 4。行是发起查询的位置（Query），列是被读取的位置（Key）。先只看第 2 行：

| 第 2 个位置能读到谁？ | 位置 1 | 位置 2 | 位置 3 | 位置 4 |
| --- | :---: | :---: | :---: | :---: |
| 因果注意力 | 能 | 能 | 不能 | 不能 |
| 双向注意力 | 能 | 能 | 能 | 能 |

在掩码去噪的例子里，第 2 个位置能看到第 4 个位置，但那里只有 `[M]`。这里有两个容易混淆的 **Mask**：

- `[MASK]` Token **遮住内容**：这个位置还在，但原来的词被替换了。
- Attention Mask **切断连接**：不允许某个 Query 读取某个 Key。

现在把「能」写成 $0$，「不能」写成 $-\infty$。把其余三行也填上，就得到两种加性掩码（暂不考虑 padding）：

$$
M_{\mathrm{causal}}=\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix},\qquad
M_{\mathrm{bi}}=\begin{bmatrix}
0&0&0&0\\
0&0&0&0\\
0&0&0&0\\
0&0&0&0
\end{bmatrix}.
$$

为什么用这两个数？因为掩码加在 **Softmax 之前**：

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

$QK^\top/\sqrt{d_k}$ 是查询与各个键的匹配分数，$d_k$ 是键向量的维度。加 $0$ 保留原分数，加 $-\infty$ 则让该位置的 Softmax 权重变为零，因为 $e^{-\infty}=0$。所以**全零掩码表示谁都可以看，不表示谁都同样重要**。

```python
# 只比较同一段输入的自注意力可见范围，不含 padding
from torch.nn.functional import scaled_dot_product_attention as attention

causal = attention(q, k, v, is_causal=True)   # 第 2 行只能看位置 1、2
full   = attention(q, k, v, is_causal=False)  # 第 2 行能看位置 1 到 4
```

这两行只改变信息流。要把 AR 模型改造成 dLLM，还要改变训练输入、预测目标和采样过程。

#### Dream：能看右边，是否就一定在原位置填空？

![Dream 原论文图 2：左侧为因果注意力，右侧为全注意力，右图依然保留错位预测](./assets/dream-fig2.png)

*架构与预测位置对照图 · Ye 等，[Dream 7B](https://arxiv.org/pdf/2508.15487#page=4)，Fig. 2 与 §4.1，PDF 第 4 页。*

看右图的前两列。底部是 `Dream`、`<mask>`，缺的词是 `is`。注意顶部的 `is` 画在 **`Dream` 正上方**，而不是画在空位正上方。

这是因为 Dream 从 AR 模型初始化，保留了原来「用位置 $i$ 的隐藏状态 $h_i$ 预测位置 $i+1$」的习惯，同时把因果注意力换成了全注意力。对照前面的例子：

| 要恢复第 2 个位置的 `B` | 用哪个位置的隐藏状态预测？ | 能参考右侧的 `C` 吗？ |
| --- | --- | --- |
| 标准 AR | 第 1 个 | 不能 |
| LLaDA | 第 2 个 | 能 |
| Dream | 第 1 个 | 能 |

所以读架构图时要分开问：**这个位置能看哪里？它的输出又用来预测哪里？** 前者由注意力连接决定，后者由训练目标怎么对齐决定。

#### 为什么双向注意力让 KV Cache 更难复用？

KV Cache 保存的是每层已经算过的 Key 和 Value。能否原样复用，取决于重新计算时这些值会不会变。

```text
AR 追加一个词                  全序列双向去噪填入一个词
第 1 轮   A  B  C              第 1 轮   A  [M]  C  [M]
第 2 轮   A  B  C  D           第 2 轮   A   B   C  [M]
```

只盯住两轮都没变的 `A`：

- **AR**：`A` 看不见后来追加的 `D`。旧位置的计算不依赖新词，所以各层旧的 K、V 都可以保留。
- **全序列双向去噪**：`A` 原本看到 `[M]`，现在看到了 `B`。虽然 `A` 自身的输入嵌入没变，第一层注意力输出却可能改变。下一层再用这个输出计算 K、V，就不能保证仍然相同。**简单说，`A` 没变，但它读到的内容变了，所以缓存的 K、V 也可能过时。**

因此，双向注意力允许一轮预测多个位置，却不保证整段生成更快。还要看每轮有多少位置需要重新计算。有没有办法让已完成的历史保持不变，只在正在生成的区域使用双向注意力？

### 2.2 Block Diffusion：历史能缓存，当前块能并行吗？ {#block-diffusion}

**逐词写，前面写过的可以缓存；整句填空，一次可以填好几个词。能不能把两种好处结合起来？**

假设要生成「我今天下午去学校读书」。为了方便，把它看成 6 个 Token：`我 今天 下午 去 学校 读书`。下面用 `[M]` 表示还没填好的位置。

#### 逐词 AR：从左到右，一次写一个词

```text:no-line-numbers
我
我 今天
我 今天 下午
我 今天 下午 去
我 今天 下午 去 学校
我 今天 下午 去 学校 读书
```

每次只在末尾追加一个词。写到「读书」时，前面五个词的 K、V 都可以直接复用。

#### 全序列扩散：整句话一起填空

```text:no-line-numbers
[M]  [M]   [M]   [M]  [M]   [M]
 我   [M]   [M]   [M]  学校  [M]
 我   今天  [M]    去   学校  [M]
 我   今天  下午   去   学校  读书
```

第一轮就可以同时填出「我」和「学校」。但整句里的词都能互相看，填入「学校」后，连「我」读到的内容也变了。所以每轮通常要重新计算整句。

#### Block Diffusion：分成两段，每段一起填空

把句子切成 `我 今天 下午 | 去 学校 读书`。先只开前三个空位。第一段填好以后，把它的 K、V 存起来，再开后三个空位。

```text:no-line-numbers
已写好，可复用      正在填空
──────────────────────────────
（空）             [M]  [M]   [M]
（空）              我  [M]   下午
（空）              我  今天  下午

         ↓ 存好第一段，开始第二段

我 今天 下午       [M]  [M]   [M]
我 今天 下午        去  [M]   读书
我 今天 下午        去  学校  读书
```

看倒数第二行：模型填「学校」时，既能读到前面的「我今天下午」，也能看到右边的「读书」。但第一段写完时，第二段还不存在，所以填入「学校」不会改变第一段的计算结果。

**第二段能读第一段，第一段不用回头看第二段。** 这就是「块间自回归、块内双向去噪」。

![Block Diffusion 原论文图 1：逐词自回归、全序列扩散和分块扩散的生成顺序对比](./assets/block-diffusion-fig1.png)

*生成顺序对照图 · Arriola 等，[Block Diffusion](https://arxiv.org/pdf/2503.09573#page=2)，Fig. 1，PDF 第 2 页。*

对照原图，只看文字出现的顺序：上面逐词追加，中间整句填空，下面一段一段填空。示例中的填空顺序只是其中一种可能。

#### 把刚才的过程写成伪代码

```python
history_kv = []                          # 开始时还没有写好的段落
for _ in range(2):                       # 先写第一段，再写第二段
    block = [MASK, MASK, MASK]           # 每段先留三个空位
    while MASK in block:                 # 这一段还有空，就继续填
        block = fill_once(block, history_kv)
    new_kv = encode_kv(block, history_kv)  # 填完后，计算这一段的 K、V
    history_kv.extend(new_kv)              # 存到历史里，供下一段读取
    emit(block)                          # 输出刚写好的三个词
```

`fill_once` 就是上图中**往下走一行**：一次可以填多个空，比如 `[M] [M] [M]` 变成「去 `[M]` 读书」。`encode_kv` 对应图中间的**向下箭头**：把写好的「我今天下午」算成可复用的 K、V。接下来只改第二段，第一段只读、不重算。

### 2.3 Encoder-Decoder：谁保存历史，谁修改当前块？ {#encoder-decoder}

这一节以 Google DeepMind 的 [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) 为例，重点看 §3.1、§3.2 和 Figure 4。先搞清楚三个问题：

1. 为什么 DiffusionGemma 要把上下文编码和扩散生成分开？
2. Encoder 和 Decoder 分别做什么？
3. 它与上一节的 Block Diffusion 是什么关系？

#### 一、先从一个简单的问题开始

假设用户问：

> Where is the cat?

希望模型回答：

> The cat is on the table.

把问答放在一起，先分清哪些内容已经确定、哪些还需要生成：

```text:no-line-numbers
       已知的内容                 待生成的内容
┌────────────────────┐   ┌─────────────────────────┐
  Where is the cat?         The cat is on the table.
└────────────────────┘   └─────────────────────────┘
        Prompt                    Response
```

**既然用户的问题固定不变，模型每次修改回答时，还有必要把问题重新计算一遍吗？**

我们希望问题只处理一次，回答可以反复修改，而且每次修改时都能参考问题。于是就有了下面的分工：

```text:no-line-numbers
       已知内容                  待生成内容
          │                        │
          ▼                        ▼
     ┌─────────┐             ┌─────────┐
     │ Encoder │── KV Cache ─▶│ Decoder │
     └─────────┘             └─────────┘
       处理一次                 反复去噪
```

#### 二、用一个完整的生成过程来理解

**Step 1：Encoder 处理用户输入**

```text:no-line-numbers
       Where is the cat?
               │
               ▼
         ┌───────────┐
         │  Encoder  │
         └─────┬─────┘
               │
               ▼
           KV Cache
```

Encoder 把问题处理一遍，将各层的 K、V 保存下来。可以先把 KV Cache 理解为模型整理好的参考资料：Decoder 每轮都能查阅，不用每次从头整理。

**Step 2：Decoder 开始生成回答**

DiffusionGemma 使用第一章介绍的 **Uniform Diffusion**，所以起点不是一排 `[MASK]`，而是从词表里随机抽出的 Token。Google 把这一块正在去噪的内容称为 **Canvas（画布）**。

```text:no-line-numbers
每轮都参考同一份 KV Cache：Where is the cat?

初始噪声    hot   tree   John   red   is    plant
                          ↓
第 1 轮     The   dog    is     on    a     chair
                          ↓
第 2 轮     The   cat    is     on    the   chair
                          ↓
第 3 轮     The   cat    is     on    the   table
```

盯住第二个词：`tree → dog → cat`。即使已经填入了一个合法的词 `dog`，下一轮仍然能修改它。最后一个词也从 `chair` 改成了 `table`。

这几轮中，**问题的 KV Cache 没变，变化的是 Decoder 正在修改的回答**。当前 Canvas 内的各个位置可以相互参考，也都能读取用户的问题。

这里用几个单词示意去噪过程，不是模型的实际采样记录。DiffusionGemma 实际使用的 Canvas 长度为 256 个 Token。

#### 三、如果回答很长怎么办？

这时就用到了上一节的 Block Diffusion。为了看清每一轮哪些内容会变成历史，下面用一句话代表一块，实际分块不要求和句号对齐。

```text:no-line-numbers
Prompt       Where is the cat?
Block 1      The cat is on the table.
Block 2      It is sleeping quietly.
Block 3      The table is near the window.
```

**第一轮：生成 Block 1。** 此时缓存里只有用户的问题。

```text:no-line-numbers
Encoder Cache:
[Where is the cat?]

Decoder:
[随机 Token] → [The cat is on the table.]
```

**第二轮：生成 Block 2。** 第一句已经写完，不再修改。Encoder 只需编码新写好的第一句，把它的 K、V 追加到原来的缓存中。

```text:no-line-numbers
Encoder Cache:
[Where is the cat?]
[The cat is on the table.]

Decoder:
[随机 Token] → [It is sleeping quietly.]
```

**第三轮：生成 Block 3。** 现在问题和前两句回答都可以作为参考。

```text:no-line-numbers
Encoder Cache:
[Where is the cat?]
[The cat is on the table.]
[It is sleeping quietly.]

Decoder:
[随机 Token] → [The table is near the window.]
```

**Decoder 刚刚写完的内容，会变成下一轮 Encoder 保存的历史。** 因此，缓存只是在同一块的去噪过程中保持不变；每写完一块，缓存就会增长。

```text:no-line-numbers
                  Prompt
                     │
                     ▼
              ┌─────────────┐
          ┌──▶│   Encoder   │
          │   └──────┬──────┘
          │          │
          │       KV Cache
          │          │
          │          ▼
          │   ┌─────────────┐
          │   │   Decoder   │◀──── Random Tokens
          │   │  迭代去噪    │
          │   └──────┬──────┘
          │          │
          │     Clean Block
          │          │
          └──────────┘
```

#### 四、对照 DiffusionGemma 的论文原图

![DiffusionGemma 图 4：左侧编码问题，中间和右侧循环去噪，顶部红线将定稿后的 Canvas 送回 Encoder](./assets/diffusiongemma-fig4.png)

*来源：Google DeepMind，[DiffusionGemma Technical Report，Figure 4](https://arxiv.org/html/2608.00146v1#S3.F4)，[PDF 第 7 页](https://arxiv.org/pdf/2608.00146#page=7)。*

**① Context Encoding：上下文编码**

从左下角的 `Where is the cat?` 开始，沿箭头向上读：

```text:no-line-numbers
     Where is the cat?
             ↓
          Encoder
      Causal Attention
             ↓
         Encoder KV
```

Encoder 使用**因果注意力**。新增一句回答时，旧问题看不到后来的回答，所以旧问题的计算结果不会改变。这样只需追加新内容的 KV，不必重算全部历史。

**② Denoising Loop：循环去噪**

看中间的蓝色 Decoder 和右边的黄色循环。Decoder 有两种读取信息的方式：

```text:no-line-numbers
             ┌───────────────────────────┐
Encoder KV ─▶│      Cross Attention      │
             │  Bidirectional Attention  │
             └─────────────▲─────────────┘
                           │
                      Noisy Canvas
```

假如当前回答还是 `The cat is on the chair`，模型要判断最后一个词是否需要修改：

| Attention | 读取哪里？ | 在这个例子中能参考什么？ |
| --- | --- | --- |
| Cross Attention（交叉注意力） | Encoder 保存的历史 KV | 用户问的 `Where is the cat?` |
| Bidirectional Attention（双向注意力） | 当前 Canvas 内的各个位置 | 草稿中的 `The cat is on the` 等内容 |

图中的 Self-conditioning 表示上一轮的预测信息也会提供给下一轮去噪。

**③ Encode & Append：重新编码并追加**

最后顺着顶部的**红色箭头**从右往左看。它把 Decoder 已经定稿的内容送回 Encoder：

```text:no-line-numbers
Decoder 写完一块 → Encoder 编码定稿 → 追加 KV → 开始下一块
```

黄色循环在**同一块里反复修改**，红色箭头则在**一块写完后更新历史**。这正是前面两个例子分别演示的过程。

#### 五、为什么它和传统 Encoder-Decoder 恰好反过来？

以 T5 为例，传统 Encoder 让输入中的词相互参考，Decoder 从左到右逐词生成。DiffusionGemma 把这两种注意力的分工反了过来。技术报告 §3.1 称之为 **Architectural Inversion（架构反转）**。

| | 传统 Encoder-Decoder（如 T5） | DiffusionGemma |
| --- | --- | --- |
| Encoder 自注意力 | 双向，理解完整输入 | 因果，维护持续增长的历史 |
| Decoder 自注意力 | 因果，预测下一个词 | 当前 Canvas 内双向，恢复带噪内容 |
| 生成顺序 | 逐 Token | 逐 Block，块内并行去噪 |

为什么反过来？Encoder 需要**追加新内容而不改动旧历史**，所以用因果注意力。Decoder 需要**让同一块里的词相互参考、一起修改**，所以用双向注意力。

#### 六、Encoder 和 Decoder 是两个独立的模型吗？

**不是。DiffusionGemma 中的 Encoder 和 Decoder 共享 Transformer 主干权重。** 图中画了两个框，是为了区分两种计算角色，并不是把两个 26B 模型拼成 52B。

```text:no-line-numbers
             Shared Transformer
                共享主干权重
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
     Encoder Mode          Decoder Mode
    Causal Attention     Bidirectional Attention
        更新缓存             当前块去噪
```

DiffusionGemma 从已有的 Gemma 4 自回归模型出发进行适配训练，而不是完全从头训练。

#### 七、和上一节 Block Diffusion 到底是什么关系？

**2.1、2.2、2.3 不是三种互斥架构。** 它们从三个角度描述同一个生成过程：

| 章节 | 关注的问题 | DiffusionGemma 的选择 |
| --- | --- | --- |
| [2.1 Attention](#bidirectional-transformer) | 谁能看到谁？ | 历史采用因果注意力，当前块内部双向可见，并能读取历史 KV。 |
| [2.2 Block Diffusion](#block-diffusion) | 按什么顺序生成？ | 先写完 Block 1，再写 Block 2；块内并行去噪。 |
| 2.3 Encoder-Decoder | 谁负责哪部分计算？ | Encoder 维护历史，Decoder 修改当前块，两者共享主干权重。 |

```text:no-line-numbers
                   Encoder
         ┌──────────────────────┐
         │ Prompt │ Block 1     │
         └──────────────────────┘
                      │
                   KV Cache
                      │
                      ▼
                   Decoder
              ┌─────────────┐
              │   Block 2   │
              │  并行去噪    │
              └─────────────┘
```

Block Diffusion 并不要求显式划分 Encoder 和 Decoder。[BD3-LM](https://arxiv.org/pdf/2503.09573#page=4) 可以用单个 Transformer 配合特殊的 Attention Mask 来实现。DiffusionGemma 则把历史编码和当前块去噪分成两个计算角色。

### 2.4 Hybrid AR-Diffusion：扩散起草，AR 验证 {#hybrid-ar-diffusion}

这一节以 NVIDIA 的 **Nemotron-Labs-Diffusion** 为例。它让同一个模型既能用 Diffusion 并行起草，又能切换到 AR 模式检查草稿。这叫 **Self-Speculative Decoding（自推测解码）**。

[技术报告：A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://d1qx31qr3h6wln.cloudfront.net/publications/Nemotron_Diffusion_Tech_Report.pdf?VersionId=1tm4XZATEzGV7cs51XAf.xmWupU20vYW) · [官方代码](https://github.com/NVlabs/Nemotron-Labs-Diffusion) · [8B 权重](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B)

#### 一、为什么已经有 Diffusion，还需要 AR？

沿用 2.2 的例子。我们想生成「我今天下午去学校读书」，把它看成 6 个 Token。

```text:no-line-numbers
逐词 AR                         扩散去噪（示意）
我                              [M] [M]  [M]  [M] [M]  [M]
我 今天                          我  [M]  下午 [M] 学校 [M]
我 今天 下午                     我  今天 下午 去  学校 读书
我 今天 下午 去
我 今天 下午 去 学校
我 今天 下午 去 学校 读书
```

AR 预测「读书」时，已经知道前面选定的是「去学校」。Diffusion 可以在同一轮给多个位置打分，但如果「学校」和「读书」是同时采样出来的，后一个位置就不能直接拿前一个位置**刚选出的结果**当条件。它可以在下一轮继续修正。

假设 Diffusion 起草的是「我今天下午去学校**吃饭**」，而 AR 在相同前文下会选「**读书**」。两句话都通顺。这里要检查的不是「吃饭」合不合语法，而是：**如果让 AR 自己往下写，它会不会也选这个词？**

这就引出了一个问题：如果 AR 还得逐个词重写一遍，起草到底省了什么？

#### 二、AR 为什么生成要串行，验证却可以并行？ {#ar-generation-vs-verification}

先只给模型一个「我」。要知道「我今天」后面接什么，必须先有「今天」。而「今天」恰好是模型上一次计算的结果。

```text:no-line-numbers
Forward 1   我                     → 今天
Forward 2   我 今天                → 下午
Forward 3   我 今天 下午           → 去
Forward 4   我 今天 下午 去        → 学校
Forward 5   我 今天 下午 去 学校   → 读书
```

**AR 的串行限制来自下一轮输入还没有确定，而不是 Transformer 不能并行计算。** KV Cache 可以省掉重算前文的成本，但不能提前告诉我们这次会选哪个词。

现在换个条件：有人已经给了我们一份草稿「今天 下午 去 学校 读书」。这样五行的输入就都凑齐了。把它们重叠的前缀合在一起，一次送进模型：

```text:no-line-numbers
输入位置       0      1      2      3      4
输入           我     今天   下午    去     学校
               ↓      ↓      ↓      ↓      ↓
             同一次 Transformer 前向（因果注意力）
               ↓      ↓      ↓      ↓      ↓
预测下一个词   今天   下午    去     学校   读书
对照草稿       今天   下午    去     学校   读书
```

**为什么不是偷看答案？** 看第 1 列的「今天」。它要预测「下午」，虽然「下午」就在输入的下一列，但因果注意力只允许这一列看到「我 今天」。这和上面单独执行 Forward 2 时看到的内容完全一样。其他位置同理。

#### 三、从 PyTorch 代码看，区别在哪里？

下面两段伪代码用同一个 AR 模型、同一套因果注意力，都用 `argmax` 做贪心选择。`ids(...)` 表示把示例中的词转换为形状 `[1, 词数]` 的 Token ID 张量。为了看清输入依赖，先省略 KV Cache。

**生成：每次只拿最后一列，拼回去再算。**

```python
input_ids = ids('我')                         # [1, 1]

for _ in range(5):
    logits = model(input_ids).logits          # [1, 当前长度, 词表大小]
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    input_ids = torch.cat([input_ids, next_id], dim=1)
```

关键是最后一行。第一次 `next_id` 是「今天」，拼接后才有第二次需要的「我 今天」。为什么只取 `-1`？因为前面位置预测的词已经写进了输入，只有最后一个位置预测的是还没写出来的新词。

**验证：用草稿补齐输入，一次拿到所有待验证位置的预测。**

```python
prefix = ids('我')                           # [1, 1]
draft = ids('今天', '下午', '去', '学校', '读书')  # [1, 5]

# 输入：我 今天 下午 去 学校。最后一个词「读书」只用来对答案。
input_ids = torch.cat([prefix, draft[:, :-1]], dim=1)
logits = model(input_ids).logits              # [1, 5, vocab_size]
pred_ids = logits.argmax(dim=-1)              # [1, 5]
matches = pred_ids == draft                   # [True, True, True, True, True]
```

为什么去掉草稿最后一个词？因为输入「学校」对应的输出已经在预测「读书」。再把「读书」喂进去，最后一列就会预测它**后面**的词了。

| | 普通生成 | 验证已有草稿 |
| --- | --- | --- |
| 下一步输入从哪来？ | 等上一步预测完 | 从草稿直接取得 |
| 取哪些 logits？ | 每次只取最后一列 | 一次取出所有待验证列 |
| 本例 AR 前向次数 | 5 次 | 1 次，不计起草成本 |
| 因果注意力 | 保持不变 | 保持不变 |

这里前缀「我」刚好只有一个 Token。如果前缀更长，例如「我 今天」，就从前缀的最后一列开始取：`logits[:, prefix.shape[1] - 1:, :]`。这样第一个预测才会对齐草稿里的「下午」。

这和 AR 训练可以并行的道理相同：训练时有真实序列，验证时有候选序列，普通生成时两者都没有。

#### 四、走完一轮 Draft → Verify：遇到不一致怎么办？

现在已经写到「我 今天」。Diffusion 并行起草接下来的四个词，AR 用一次前向验证。下面仍以**贪心、单条草稿**为例。

```text:no-line-numbers
已知前文       我 今天
扩散草稿               下午    去    学校    吃饭
AR 预测                下午    去    学校    读书
比较                    ✓      ✓      ✓      ✗
```

前三个词一致，直接接受。第四个词不同，用 AR 选的「读书」替换「吃饭」。这一轮就得到「我 今天 下午 去 学校 读书」。是否真的更快，还得把生成草稿的时间算进去。

**如果中间就错了，后面碰巧匹配的词还能接受吗？**

```text:no-line-numbers
扩散草稿       下午    回    学校    读书
AR 预测        下午    去    学校    读书
比较            ✓      ✗      ✓      ✓
本轮提交       下午    去    ──      ──
```

只看「学校」这一列，就能看出问题：

```text:no-line-numbers
刚才验证时实际看到的前文：我 今天 下午 回  → 学校
改正后真正需要验证的前文：我 今天 下午 去  → ？
```

「回」改成「去」之后，后面的预测条件变了。刚才的验证并没有回答第二行的问题。所以**打分可以并行，接受却要从左到右，只能保留第一个分歧之前连续匹配的草稿**。在分歧处补上 AR 的选择，再从新前文继续。

#### 五、对照 NVIDIA 的三模式架构图

![NVIDIA Nemotron-Labs-Diffusion 官方三模式示意图：蓝色逐词生成，橙色并行起草，绿色由同一模型起草并验证](./assets/nemotron-tri-mode.png)

*来源：[NVIDIA Nemotron-Labs-Diffusion 官方项目](https://github.com/NVlabs/Nemotron-Labs-Diffusion)。*

先看上面两个框，再看下面的绿色框。绿色框的两步，正是上面两个模式各做一次自己擅长的事。

| 图中区域 | 模式 | 对应刚才的例子 |
| --- | --- | --- |
| 蓝色 | AR Mode | 使用因果注意力，逐词生成「下午 → 去 → 学校 → 读书」。 |
| 橙色 | Diffusion Mode | 在当前块内并行预测，通过去噪得到一段候选，也可以直接用这个模式生成。 |
| 绿色 | Self-Speculation Mode | 先用橙色模式起草，再用蓝色模式并行验证，接受匹配的前缀。 |

原图还标出了不同的部署场景：高并发时，AR 可以同时处理多个请求；低并发时，自推测可以利用空余算力，加速单个请求。具体收益取决于草稿成本和每轮能接受多少词。

#### 六、为什么叫 Self-Speculation？一个模型怎么做两件事？

经典的[推测解码（Speculative Decoding）](https://arxiv.org/abs/2211.17192)通常让小模型快速写草稿，再交给大模型验证。NVIDIA 这里的 **Self** 指的是同一个模型能切换角色，自己起草，自己验证。

```text:no-line-numbers
                共享 Transformer 主干
                         │
             ┌───────────┴───────────┐
             ▼                       ▼
       Diffusion Mode             AR Mode
       块内双向注意力              因果注意力
             │                       │
             └──── 候选草稿 ────────▶ 验证
```

回到 [2.1 的 Attention Mask](#bidirectional-transformer)。起草时，当前块里的位置可以相互参考；验证时，必须挡住每个位置右边的候选词，否则模型就能抄答案。Nemotron-Labs-Diffusion 经过专门训练，同一套主干能在推理时切换这两种注意力模式，还能共享已确认历史的 KV Cache。普通 GPT 并不会因为换了一张 Attention Mask 就自动获得扩散生成能力。

#### 七、这和 DiffusionGemma 的分工有什么不同？

两者都共享 Transformer 主干。区分它们时，最有用的问题是：**因果注意力在这里负责什么？**

| | [DiffusionGemma](#encoder-decoder) | Nemotron 自推测模式 |
| --- | --- | --- |
| 因果计算 | 编码已确定的历史，维护 KV Cache | 对草稿逐位置给出下一词预测，检查候选 |
| 扩散计算 | 反复修改当前 Canvas，得到定稿 | 并行提出一段候选草稿 |
| 关键动作 | Encode & Append：定稿后写入历史 | Draft & Verify：起草后检查能接受多少 |

前者讨论历史和当前块怎么分工，后者讨论候选怎么提出、由谁把关。它们不是互斥的设计。

#### 八、对 SVG 生成的启发

```xml
<path d="..." fill="..." stroke="..."/>
<path d="..." fill="..." stroke="..."/>
```

SVG 中的标签和属性名反复出现。一个值得验证的问题是：**这些规律能不能让扩散草稿连续匹配更多 Token？** 还要看第一个分歧出现在什么位置。如果较早就在路径坐标处分歧，后面的 `fill` 和 `stroke` 即使猜对了，这一轮也不能直接接受。

AR 验证检查的是候选是否符合 AR 模型的预测。SVG 能否解析、渲染结果是否正确，仍要分别用程序和视觉反馈检查。

### 2.5 MoE：每个 Token 需要用到多少参数？ {#moe}

前几节讨论的是哪些 Token 可以一起生成。现在换一个角度：**当模型同时处理很多 Token 时，它们会用到同一批参数吗？**

以 DiffusionGemma 为例，单个 Token 在一层里只选 8 个路由专家，但同一层处理整个 Canvas 时，平均会用到约 84 个不同的路由专家。先从一个只有 4 个专家的小例子看起，最后再回来解释这两个数字。

#### 一、为什么需要 MoE？

假设一个 100B 参数的模型学过数学、编程、英语、物理和化学。现在只问它一道简单的数学题，每处理一个词，都要动用几乎全部主干参数吗？

稠密模型（Dense Model）中，每个 Token 都经过同一套计算。混合专家模型（Mixture of Experts，MoE）则在部分网络层准备多组参数，让每个 Token 只选其中几组来用。

**模型一共能容纳多少参数，和处理一个 Token 需要动用多少参数，可以分开考虑。**

| 模型 | 总参数量 | 每个 Token 的激活参数量 |
| --- | ---: | ---: |
| DeepSeek-V3 | 671B | 37B |
| Qwen3-30B-A3B | 约 30B | 约 3B |
| LLaDA 2.1 Flash | 约 100B | 约 6B |
| DiffusionGemma | 25.2B | 3.8B |

模型名称里的 `A3B`、`A4B`，其中 `A` 指 Active Parameters，即激活参数量。以 `30B-A3B` 为例，模型总共有约 300 亿参数，但每个 Token 只动用约 30 亿。

#### 二、一个 Expert 到底是什么？

回忆一下标准 Transformer Block 里的两个主要计算模块：

- **Attention** 让不同 Token 交换信息。
- **FFN**（前馈网络）对每个 Token 的表示做非线性变换。

经典 MoE 的改动主要发生在 FFN。看下面两列，先忽略两边相同的归一化和残差连接：

```text:no-line-numbers
  Dense Transformer              MoE Transformer

      Attention                     Attention
          │                             │
          ▼                             ▼
         FFN                          Router
          │                   ┌─────┬───┴───┬─────┐
          │                   ▼     ▼       ▼     ▼
          │                 FFN1  FFN2    FFN3  FFN4
          │                         │       │
          │                         └───┬───┘
          │                             ▼
          │                          加权求和
          ▼                             ▼
        Output                        Output
```

左边只有一个 FFN。右边有四个可选的 FFN，这次 Router 选中了 FFN2 和 FFN3，所以只需要计算这两个专家的输出。

**这里的一个 Expert 就是一个拥有独立参数的 FFN**，不是一个完整的 Transformer，更不是一整个大语言模型。

#### 三、对照 Mixtral 的论文原图

![Mixtral 原论文图 1：输入经过 Router 选择专家，路由权重沿上方虚线传到右侧，与专家输出一起做加权求和](./assets/mixtral-fig1.png)

*来源：Mistral AI，[Mixtral of Experts，§2.1，Figure 1](https://arxiv.org/html/2401.04088v1#S2.F1)。*

从左向右读。`inputs` 是当前 Token 经过前面网络层得到的隐藏状态。到达 `router` 后，沿着两条线分别看：

- **中间的实线**：把这个 Token 交给选中的专家，各自算出一个结果。
- **上方的虚线**：传递路由权重（gating weights），决定每个结果在最终输出中占多大比例。

两条线在右边汇合。Router 实际上要回答两个问题：**请谁来算？算完以后各占多少？**

#### 四、Router 怎么选择专家？走一遍 Top-2 Routing

假设有四个专家，每个 Token 只选两个。对一个 Token 的隐藏状态 $x$，Router 可以用一个线性层给四个专家分别打分。假设经过 Softmax 后得到：

| 专家 | 路由概率 | 是否选中 |
| --- | ---: | :---: |
| Expert 1 | 0.10 | — |
| Expert 2 | **0.60** | 是 |
| Expert 3 | **0.25** | 是 |
| Expert 4 | 0.05 | — |

先选最大的两个：Expert 2 和 Expert 3。它们的概率加起来只有 $0.60+0.25=0.85$。现在只让这两位参与，保持它们原来的相对比例，把权重重新归一化到总和为 1：

$$
w_2=\frac{0.60}{0.60+0.25}\approx0.706,\qquad
w_3=\frac{0.25}{0.60+0.25}\approx0.294.
$$

```text:no-line-numbers
                  输入 x
                    │
                  Router
                    │
           ┌────────┴────────┐
           ▼                 ▼
        Expert 2          Expert 3
           │                 │
        × 0.706           × 0.294
           │                 │
           └────────┬────────┘
                    ▼
                  相加
```

这两个专家都接收同一个 $x$，只是各自的 FFN 参数不同。把图里的两条路径写成公式：

$$
y\approx0.706\,\mathrm{FFN}_2(x)+0.294\,\mathrm{FFN}_3(x).
$$

用单个 Token 的 PyTorch 伪代码来看，就是**打分、选择、加权求和**：

```python
router = nn.Linear(hidden_dim, 4)  # 四个专家，各得一个分数
scores = router(x)
values, indices = torch.topk(scores, k=2)
weights = torch.softmax(values, dim=-1)

output = 0
for weight, idx in zip(weights, indices):
    output += weight * experts[idx](x)
```

为什么表格先算四个概率，代码却先做 `topk`？Softmax 不改变大小顺序。先选出两个最高分再做 Softmax，等价于在表中选出 0.60 和 0.25 后重新归一化。

#### 五、每个 Expert 都有明确的专业方向吗？

开头用数学、编程打比方，但模型通常并没有预先规定「专家 1 管数学、专家 2 管编程」。分工是在训练中学出来的，未必对应人类划分的学科。

更重要的是，**Router 通常为每个 Token 做选择，而不是给整句话选一组专家**。例如，假设 `Write a Python function` 在某一层的路由结果如下：

| Token | 选中的专家 |
| --- | --- |
| `Write` | E1、E3 |
| `a` | E2、E4 |
| `Python` | E3、E4 |
| `function` | E1、E4 |

即使是同一个 `Python`，到了下一层，也可能由另一组专家处理。

#### 六、DiffusionGemma 如何使用 MoE？

根据 [DiffusionGemma 技术报告第 3 页，Tables 1–2](https://arxiv.org/pdf/2608.00146#page=3)，模型总参数为 25.2B，每个 Token 激活约 3.85B 参数。每层还有一个共享专家，下面数的是由 Router 选择的专家，不包含这个共享专家。

| 数字 | 数的是什么？ |
| ---: | --- |
| 128 | 每个 MoE 层有多少个路由专家可选 |
| 8 | 在这一层中，一个 Token 选几个路由专家 |
| 256 | Decoder 一轮去噪同时处理多少个 Token 位置 |

在 [2.3 的 Canvas](#encoder-decoder) 里，256 个位置可以相互参考。经过 Attention 后，每个位置都有自己的隐藏状态，Router 再分别为它们选择专家。**一个 Token 选 8 个，不代表整块共用这 8 个。**

#### 七、为什么并行处理更多 Token，反而要访问更多专家？

先把数字缩小。假设一层有 8 个专家，每个 Token 选 2 个。

只处理 `A` 时，如果它选择 E1 和 E3，这次前向只需要访问两个路由专家。现在把 `A、B、C、D` 放在同一次前向里，看看每个位置选了谁：

```text:no-line-numbers
             E1  E2  E3  E4  E5  E6  E7  E8
Token A       ●       ●
Token B           ●           ●
Token C                   ●           ●
Token D               ●                   ●
             ───────────────────────────────
整块用到       ●   ●   ●   ●   ●       ●   ●
```

**横着数**，每一行始终只有两个点。**竖着看**，除了 E6，每一列都至少有一个点。E3 被 `A` 和 `D` 同时选中，数不同专家时只算一次。

因此，四个 Token 一共做了 8 次专家选择，实际涉及 **7 个不同专家**。要是四个 Token 恰好都选 E1 和 E3，整块就只涉及 2 个不同专家。区别在于各个位置的选择有多少重叠。

#### 八、Google 实测：每个 Token 选 8 个，整块平均用到 84 个

[DiffusionGemma 技术报告第 17 页](https://arxiv.org/pdf/2608.00146#page=17) 在单请求场景下比较了 Gemma 4 AR 和 DiffusionGemma。下面的专家数量来自 PG-19 上的测量，按**单个 MoE 层、单次前向**统计。

| 指标 | Gemma 4 AR 解码 | DiffusionGemma 去噪 |
| --- | ---: | ---: |
| 同时处理的位置数 | 1 | 256 |
| 每个 Token 选中的路由专家数 | 8 | 8 |
| 这一层实际用到的不同路由专家数 | 8 | 平均约 84 |
| MoE 计算内核耗时（相对 AR） | 1× | 4.3× |

这里的 **8** 对应上图横着数，**84** 对应竖着数。要访问的专家越多，GPU 需要读取的专家权重就越多，数据搬运也会花时间。

注意，4.3 倍指的是**单次前向中 MoE 计算内核的耗时**，不是整个模型生成一段回答慢了 4.3 倍。扩散模型仍有机会通过减少串行前向次数来加速。反过来，一次处理 256 个位置，也不等于获得 256 倍加速。

这留下一个值得研究的问题：**能否让同一块内的 Token 多复用一部分专家，减少权重读取，同时保持生成质量？** 蚂蚁 [LLaDA 2.2](https://github.com/inclusionAI/LLaDA2.X) 的 Block Routing 是一条相关路线。

#### 九、把第二章串起来：用五个问题看 DiffusionGemma

| 章节 | 研究问题 | DiffusionGemma 的选择 |
| --- | --- | --- |
| [2.1 Attention](#bidirectional-transformer) | 谁能看到谁？ | 历史因果可见，当前块内双向可见。 |
| [2.2 Block Diffusion](#block-diffusion) | 按什么顺序生成？ | 每块 256 个 Token，按块向右推进。 |
| [2.3 Encoder-Decoder](#encoder-decoder) | 谁负责哪部分计算？ | 共享主干，Encoder 维护历史，Decoder 给当前块去噪。 |
| [2.4 Hybrid AR-Diffusion](#hybrid-ar-diffusion) | AR 和扩散如何配合？ | 块间自回归、块内扩散，区别于 NVIDIA 的「起草与验证」。 |
| [2.5 MoE](#moe) | 每个 Token 使用哪些参数？ | 每层从 128 个路由专家中选 8 个，整块涉及的专家数取决于选择的重叠程度。 |

## 03. Training {#training}

| 小节 | 核心问题 |
| --- | --- |
| [3.1 Training from Scratch](#training-from-scratch) | 如何从普通文本开始训练一个扩散语言模型？ |
| [3.2 AR-to-Diffusion](#ar-to-diffusion) | 如何将已有的 AR 模型转换为 dLLM？ |
| 3.3 Noise Schedule | 训练时应该给文本加多少噪声？ |
| 3.4 Training Objective | 为什么只在 Mask 位置计算损失，还要乘上时间权重？ |
| [3.5 Block Diffusion Training](#block-diffusion-training) | 如何并行训练多个块，又不泄漏答案？ |
| 3.6 Training Efficiency | 如何提高监督信号的利用效率与训练稳定性？ |

### 3.1 Training from Scratch：LLaDA 如何从普通文本中学习？ {#training-from-scratch}

这一节以第一代 **LLaDA** 为例。Training from Scratch 指从随机初始化的模型主干开始训练，而不是从一个已经训练好的 AR 模型转换过来。

[Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) · [官方代码](https://github.com/ML-GSAI/LLaDA) · 重点看 §2.2 Pre-training、Figure 2 和 Algorithm 1。

#### 一、同一句话，AR 和 LLaDA 分别怎么学？

假设我们手里只有普通文本，没有人给它标注问题和答案。拿其中一句「我今天下午去学校读书」来说，先把它看成 6 个 Token。

**AR 的任务是接着往下写。** 看到「我」，预测「今天」；看到「我 今天」，预测「下午」。把目标相对输入向左错开一位，就能在训练时一次算出这些预测。

```text:no-line-numbers
输入      我     今天    下午    去     学校
          ↓       ↓      ↓      ↓       ↓
目标     今天    下午     去    学校    读书
```

**LLaDA 的任务是完形填空。** 先把原句保留下来当答案，再给模型看一份被随机遮住的副本。`[M]` 表示空位，`—` 表示这个位置不直接计算预测损失。

```text:no-line-numbers
原句      我    今天    下午    去    学校    读书

输入      我    [M]    下午    [M]   学校    [M]
                 ↓             ↓             ↓
目标      —     今天     —      去     —     读书
```

同一句话换一种遮法，就变成另一道题：

```text:no-line-numbers
输入     [M]   今天    [M]    去    [M]    读书
          ↓             ↓            ↓
目标      我     —     下午     —    学校     —
```

甚至可以只留下「学校」，让模型猜其余五个词。**训练样本和答案来自同一段原文**，不必提前准备带噪数据，也不需要人工为每句话设计填空题。这就是自监督学习。

#### 二、对照论文原图：训练时要反复填空吗？

![LLaDA 图 2：左侧预训练时随机遮盖原文，中间微调时只遮盖回答，右侧采样时迭代去噪](./assets/llada-fig2.png)

*来源：Nie 等，[Large Language Diffusion Models，Figure 2](https://arxiv.org/pdf/2502.09992#page=3)，PDF 第 3 页。*

[2.1 节](#bidirectional-transformer) 看的是灰色 Mask predictor 能看到哪些位置。这次只看左边的 **(a) Pre-training**，从上到下读：

```text:no-line-numbers
原始文本 ──────────────────────┐
    ↓                         │
抽取噪声水平 t，随机遮住一些词    │ 保留原词作为答案
    ↓                         │
带噪文本 → 双向 Transformer     │
                ↓             ↓
              预测分布 ──→ 计算损失 → 更新参数
```

左图没有右图 (c) 那条反复去噪的循环。**训练时有原句，可以直接抽一道填空题，预测一次就对答案；推理时没有答案，才需要多轮修改。**

#### 三、Step 1：准备训练数据

假设 Tokenizer 把这句话编码为下面的 ID。这里的切词和编号只用于演示。

```text:no-line-numbers
Token       我    今天    下午    去    学校    读书
Token ID    12     35      86     27     98      56
```

```python
x0 = torch.tensor([[12, 35, 86, 27, 98, 56]])
B, L = x0.shape  # B = 1 条样本，L = 6 个 Token
```

这一步和普通 AR 预训练一样。实际训练中，`x0` 的形状是 `[B, L]`，每行是一条序列。

**LLaDA 8B 实际用了多大规模的数据？** 根据[论文 §2.2](https://arxiv.org/pdf/2502.09992#page=4)：

| 配置 | LLaDA 8B |
| --- | ---: |
| 模型参数量 | 8B |
| 预训练 Token 数 | 2.3T |
| 主要序列长度 | 4096 |
| 全局批大小 | 1280 |
| 每张 GPU 的局部批大小 | 4 |
| 预训练计算成本 | 约 13 万 H800 GPU 小时 |

此外，作者以 1% 的概率从 1 到 4096 均匀采样序列长度，让模型也接触不同长度的文本。

#### 四、Step 2：这道填空题要遮多少词？

先为每条序列抽一个噪声水平 $t$。在 LLaDA 的线性加噪方案中，**$t$ 就是每个 Token 被遮住的概率**。

| 抽到的 $t$ | 每个词被遮住的概率 | 每个词保留的概率 |
| ---: | ---: | ---: |
| 0.1 | 10% | 90% |
| 0.5 | 50% | 50% |
| 0.8 | 80% | 20% |
| 1.0 | 100% | 0% |

对应[第一章](#generative-paradigm)的累计保留概率 $\bar\alpha_t=1-t$。在这套预训练流程中，$t\sim\mathcal U(0,1]$。

```python
t = 1 - torch.rand(B, 1, device=x0.device)  # 每条序列抽一个 t
```

为什么形状是 `[B, 1]`，不是 `[B, L]`？因为**同一句话里的词共享一个遮盖概率，但每个词要单独抽签**。例如这一句抽到了 `t = 0.5`，并不意味着一定要恰好遮住三个词。

#### 五、Step 3：具体遮住哪几个词？

现在给六个位置各抽一个随机数。小于 0.5 的位置换成 `[M]`，其余位置保持原样。

| 位置 | 我 | 今天 | 下午 | 去 | 学校 | 读书 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机数 | 0.8 | 0.2 | 0.7 | 0.1 | 0.9 | 0.3 |
| 小于 0.5？ | 否 | 是 | 否 | 是 | 否 | 是 |
| 模型看到的输入 | 我 | `[M]` | 下午 | `[M]` | 学校 | `[M]` |

假设 `[MASK]` 的编号为 `999`，这次抽签就把原文 `x0` 变成了带噪输入 `xt`：

```python
noise = torch.rand(B, L, device=x0.device)  # 每个位置抽一个数
mask = noise < t                           # [B, L] 与 [B, 1] 广播比较
xt = torch.where(mask, 999, x0)

# x0: [[12,  35, 86,  27, 98,  56]]
# xt: [[12, 999, 86, 999, 98, 999]]
```

和图像扩散一样，训练时可以从 $x_0$ 直接采样 $x_t$，不需要逐步加噪。

#### 六、Step 4：Transformer 到底预测什么？

把「我 `[M]` 下午 `[M]` 学校 `[M]`」送入双向 Transformer。只看第二个位置：模型既能读到左边的「我」，也能读到右边的「下午」和「学校」。它会给词表里的每个候选词打一个分数。

```python
logits = model(xt).logits  # [B, L, vocab_size]
```

假设词表有 100,000 个 Token，这次输出的形状就是 `[1, 6, 100000]`。**模型对 6 个位置都做了计算**，而不只是被遮住的 3 个位置。取出第二个位置的分数，经过 Softmax，可能得到：

| 候选词 | 概率 |
| --- | ---: |
| 今天 | 0.70 |
| 明天 | 0.15 |
| 昨天 | 0.10 |
| 其他词合计 | 0.05 |

原句告诉我们正确答案是「今天」。模型要学的是提高这个原词的概率，而不是回归一段连续的高斯噪声。

| | DDPM 的典型噪声预测 | LLaDA |
| --- | --- | --- |
| 输入 | 带噪图像 | 随机遮盖的文本 |
| 预测目标 | 高斯噪声 | 原位置的干净 Token |
| 输出 | 连续张量 | 词表 Logits |
| 损失 | MSE | 加权交叉熵 |

还可以留意上面的 `model(xt)`：LLaDA 的标准 Mask predictor 不需要像常见的 DiT 那样单独输入 Timestep Embedding。模型能从空位多少看出遮盖程度，但实际遮盖比例不一定恰好等于 $t$。训练代码仍会用到 $t$，下一步就能看到。

#### 七、Step 5：六个位置都算了，为什么只给三个位置打分？

```text:no-line-numbers
原文       我    今天   下午    去    学校   读书
输入       我    [M]    下午   [M]   学校   [M]
预测示意   我    今天   下午    回    学校   看书
计算损失   —      ✓      —      ✓      —      ✓
```

「学校」已经写在输入里，模型可以直接照抄。我们真正想知道的是：看不到「今天」「去」「读书」时，模型能给这三个原词多高的概率？所以只对空位计算直接的 Token 预测损失。

**先算每个空位的交叉熵。** 即使模型把第四个位置猜成了「回」，计算损失时查的仍然是它给正确答案「去」分配了多少概率。

| 位置 | 原词 | 分给原词的概率 | 交叉熵 $-\log p$ |
| --- | --- | ---: | ---: |
| 2 | 今天 | 0.7 | 0.357 |
| 4 | 去 | 0.2 | 1.609 |
| 6 | 读书 | 0.1 | 2.303 |

模型对正确答案越没信心，损失越大。三个空位的损失合计约为 4.269。按照 LLaDA 的做法，再除以 $tL=0.5\times6=3$：

$$
\mathcal L\approx\frac{0.357+1.609+2.303}{0.5\times6}=1.423.
$$

**再对照论文 Algorithm 1。** 把「只加上空位的损失，再除以 $tL$」写成公式，就是单条序列的训练损失：

$$
\mathcal L=-\frac{1}{tL}\sum_{i=1}^{L}
\mathbf 1[x_t^i=M]\log p_\theta(x_0^i\mid x_t).
$$

- $i$ 是位置，$L$ 是序列长度。$x_t$ 是整句带噪输入，$x_0^i$ 是第 $i$ 个位置的原词。
- $\mathbf 1[x_t^i=M]$ 就是上表的勾选开关：空位取 1，其余取 0。
- $-\log p_\theta(x_0^i\mid x_t)$ 是当前位置正确答案的交叉熵。
- $1/t$ 是时间相关权重，$1/L$ 表示按原始序列长度取平均。

本例碰巧遮住了 3 个词，正好等于 $tL$。但 $tL$ 是**预期遮盖数**，不是这次实际抽中的数量。为什么按前者归一化？留到 3.4 Training Objective 再推导。

#### 八、把一次训练更新连起来

下面是简化的 PyTorch 训练循环。假设序列等长、没有 Padding，`MASK_ID` 只是示例编号，实际使用时要换成对应词表里的遮盖标记。

```python
import torch
import torch.nn.functional as F

MASK_ID = 999

for x0 in dataloader:
    B, L = x0.shape

    # 1. 每条序列抽一个遮盖概率，再让各位置独立抽签
    t = 1 - torch.rand(B, 1, device=x0.device)
    mask = torch.rand(B, L, device=x0.device) < t
    xt = torch.where(mask, MASK_ID, x0)

    # 2. 一次前向，同时预测所有位置
    logits = model(xt).logits                  # [B, L, V]

    # 3. 保留逐位置的交叉熵，先不取平均
    token_loss = F.cross_entropy(
        logits.transpose(1, 2), x0, reduction='none'
    )                                          # [B, L]

    # 4. 只给空位打分，按各自的 t 加权，再取平均
    loss = (token_loss * mask / t).mean()

    # 5. 更新模型参数
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

把六词例子代回最关键的一行：`* mask` 把第 1、3、5 个位置的损失清零；`/ t` 除以 0.5；`.mean()` 在本例中除以 6。这样就得到刚才手算的 1.423。

#### 九、和 AR 训练对照：答案放在哪个位置？

```python
# AR：第 i 个位置预测下一个词
inputs = x0[:, :-1]
targets = x0[:, 1:]
logits = model(inputs).logits
loss = F.cross_entropy(logits.transpose(1, 2), targets)

# LLaDA：第 i 个位置恢复原来被遮住的词
logits = model(xt).logits
token_loss = F.cross_entropy(logits.transpose(1, 2), x0, reduction='none')
loss = (token_loss * mask / t).mean()
```

| | AR LLM | LLaDA |
| --- | --- | --- |
| 数据来源 | 原始文本 | 原始文本 |
| 训练输入 | 干净前文 | 随机遮盖的文本 |
| Attention | 因果 | 双向 |
| 预测目标 | 下一个词，标签错开一位 | 原位置的干净词，不错位 |
| 直接监督位置 | 所有有效的下一词预测位置 | 被遮住的位置 |
| 这个训练例子需要几次模型前向？ | 一次 | 一次 |

#### 十、训练效率：没有直接计算损失的位置有用吗？

假设一条序列长 4096 个 Token。AR 几乎每个位置都可以提供下一词监督。LLaDA 的直接监督位置有多少，取决于抽到的 $t$。

| 遮盖概率 | 预期直接监督位置数 |
| ---: | ---: |
| 10% | 约 410 |
| 30% | 约 1229 |
| 50% | 2048 |
| 80% | 约 3277 |
| 100% | 4096 |

因为 $t$ 均匀采样，$\mathbb E[t]=0.5$。所以平均约有一半位置直接参与预测损失，但模型每次都要处理整段输入。

```text:no-line-numbers
                       每个方块代表一个位置
AR 前向计算             ■ ■ ■ ■ ■ ■ ■ ■
AR 直接监督             ■ ■ ■ ■ ■ ■ ■ ■

LLaDA 前向计算          ■ ■ ■ ■ ■ ■ ■ ■
LLaDA 直接监督（示例）  ■ □ ■ □ □ ■ □ ■
```

**没有直接打分，不等于没有参与学习。** 回到「我 `[M]` 下午 `[M]` 学校 `[M]`」，模型正是借助可见的「下午」「学校」去猜空位。空位的损失也能通过注意力传回这些上下文位置。

这就留下了 3.6 要研究的问题：在相同计算预算下，能不能让更多位置提供有效监督？

### 3.2 AR-to-Diffusion：如何让已有的 AR 模型学会扩散生成？ {#ar-to-diffusion}

这一节以 **Dream 7B** 为例，重点看它如何保留 AR 模型熟悉的预测位置，同时让每个位置都能参考右侧上下文。

[公共基础笔记：用同一个例子串起双向注意力、Shift 和掩码去噪](./ar-to-diffusion.md) · [三个 Tensor 切片逐行看](./ar-to-diffusion.md#shift-slices)

| 代表工作 | 重点看什么？ |
| --- | --- |
| [DiffuLLaMA](https://arxiv.org/abs/2410.17891) | 如何把预训练好的 GPT、LLaMA 转换为扩散模型？ |
| [Dream 7B](https://arxiv.org/abs/2508.15487) | 如何保留 AR 模型原来的预测位置关系？ |
| [Stable-DiffCoder](https://arxiv.org/abs/2601.15892) | 如何稳定地将 AR 代码模型适配到分块扩散？ |
| [DiffusionGemma](https://arxiv.org/abs/2608.00146) | 如何从已有的多模态 AR 模型出发，学习整块去噪？ |

#### 一、为什么要从 AR 模型出发？

[上一节](#training-from-scratch)的 LLaDA 8B 从随机初始化开始，在 2.3T 个 Token 上进行扩散预训练，花费约 13 万 H800 GPU 小时。但 Qwen、LLaMA、Gemma 等 AR 模型已经学过语言、世界知识、数学和编程。

**如果想改变的只是模型写出答案的方式，有必要让它从头再学一遍这些知识吗？**

```text:no-line-numbers
从零训练                         AR-to-Diffusion
随机初始化                       加载预训练 AR 模型
    ↓                                ↓
学习语言知识和去噪任务             调整注意力和预测目标
    ↓                                ↓
扩散语言模型                     继续训练，适应去噪任务
                                     ↓
                                 扩散语言模型
```

右边这条路线希望保留已有能力，让模型从「接着往下写」学会「参考整段带噪文本，恢复缺失的词」。难点在于，改变生成方式也会改变原来学到的参数所接收的信息。

#### 二、哪些权重可以直接复用？

把两个采用相同 Transformer 主干的模型并排放在一起。为了突出差异，图里省略残差连接。

```text:no-line-numbers
       AR Transformer             Masked Diffusion Transformer
         干净文本                         带噪文本
            ↓                               ↓
      Token Embedding                 Token Embedding
            ↓                               ↓
     ┌──────────────────┐            ┌──────────────────┐
     │     RMSNorm      │            │     RMSNorm      │
     │ Causal Attention │            │  Full Attention  │
     │     RMSNorm      │            │     RMSNorm      │
     │       FFN        │            │       FFN        │
     └──────────────────┘            └──────────────────┘
            ↓                               ↓
         LM Head                         LM Head
            ↓                               ↓
          Logits                          Logits
```

如果词表和参数形状兼容，Token Embedding、Q/K/V 投影、输出投影、FFN、RMSNorm 和 LM Head 都可以用原有权重初始化。**能加载这些权重，不代表模型已经会去噪。** 还要处理两个问题：每个位置能看到什么，以及它负责预测哪个词。

#### 三、第一个变化：同一个位置突然能看到右边了

假设输入是 `A B C D`。沿用 [2.1](#bidirectional-transformer) 的读法，行表示谁在读，列表示读谁，`■` 表示允许，`·` 表示禁止。

```text:no-line-numbers
    Causal Attention          Full Attention
       A B C D                  A B C D
   A   ■ · · ·              A   ■ ■ ■ ■
   B   ■ ■ · ·              B   ■ ■ ■ ■
   C   ■ ■ ■ ·              C   ■ ■ ■ ■
   D   ■ ■ ■ ■              D   ■ ■ ■ ■
```

只看 `B` 这一行。过去它只在 `A、B` 之间分配注意力，现在要在 `A、B、C、D` 之间分配。即使 Q、K、V 的投影权重完全没变，参与计算的内容和 Softmax 的归一化范围都变了，`B` 的隐藏状态自然也可能改变。

```python
# 只演示可见范围的变化，不是完整的模型转换过程
ar_out = attention(q, k, v, is_causal=True)
full_out = attention(q, k, v, is_causal=False)
```

适配时可以直接切换到双向注意力，再通过训练适应；也可以逐渐放开右侧的可见范围，让变化更平缓。下面只是后一种思路的示意，不是 Dream 的具体训练日程。

```text:no-line-numbers
初始阶段        中间阶段        最终阶段
■ · · ·         ■ ■ · ·         ■ ■ ■ ■
■ ■ · ·    →    ■ ■ ■ ·    →    ■ ■ ■ ■
■ ■ ■ ·         ■ ■ ■ ■         ■ ■ ■ ■
■ ■ ■ ■         ■ ■ ■ ■         ■ ■ ■ ■
```

#### 四、第二个变化：原来由谁负责预测 B？

假设原文是 `A B C D E`，用 $h_i$ 表示第 $i$ 个位置的隐藏状态。先只盯住两个答案：`B` 和 `D`。

**原来的 AR 模型**用当前位置预测下一个词。读完 `A` 的 $h_1$ 预测 `B`，读完 `C` 的 $h_3$ 预测 `D`。

```text:no-line-numbers
位置       1      2      3      4      5
输入       A      B      C      D      E
隐藏状态   h₁     h₂     h₃     h₄     h₅
           ↓      ↓      ↓      ↓
预测目标   B      C      D      E
```

**如果直接换成 LLaDA 式填空**，把 `B` 和 `D` 遮住，在空位本身读取预测：

```text:no-line-numbers
位置       1      2      3      4      5
输入       A     [M]     C     [M]     E
隐藏状态   h₁     h₂     h₃     h₄     h₅
                  ↓             ↓
预测目标          B             D
```

原来由 $h_1$ 预测的 `B`，现在交给了 $h_2$；原来由 $h_3$ 预测的 `D`，现在交给了 $h_4$。模型不光要适应新的注意力范围，还要适应从另一个位置读出答案。

**能不能让模型看到右边，同时仍然用 $h_1$ 预测 `B`？**

#### 五、Dream 的解决方案：Shift Operation

![Dream 论文图 2：左侧是因果注意力，右侧是双向注意力；两侧都用前一位置的隐藏状态预测下一位置的词](./assets/dream-fig2.png)

*来源：Ye 等，[Dream 7B，Figure 2 与 §4.1](https://arxiv.org/pdf/2508.15487#page=4)。*

在 [2.1](#bidirectional-transformer) 我们关注的是图中间那一层 Attention。这次看右图上下两排：底部第一个词是 `Dream`，第二个位置是 `<mask>`。缺失的 `is` 却写在顶部第一列，也就是 `Dream` 的正上方。

Dream 沿用 DiffuLLaMA 的 **Shift Operation**：用带噪输入和双向注意力做去噪，但保留 AR 的位置关系 $h_i\rightarrow x_{i+1}$。把它放回刚才的例子：

```text:no-line-numbers
位置       1      2      3      4      5
输入       A     [M]     C     [M]     E
隐藏状态   h₁     h₂     h₃     h₄     h₅
           ↓             ↓
预测目标   B             D
```

`B` 仍然由 $h_1$ 预测，但现在 $h_1$ 能借助右边的 `C` 和 `E`。它看不到正确答案 `B`，因为第二个位置已经被替换为 `[M]`。

| 恢复同一个 `B` | 标准 AR | LLaDA | Dream |
| --- | --- | --- | --- |
| 输入 | `A B C D E` | `A [M] C [M] E` | `A [M] C [M] E` |
| 在哪里读出 `B` 的预测？ | $h_1$ | $h_2$ | $h_1$ |
| 预测 `B` 时能参考 `C` 和 `E` 吗？ | 不能 | 能 | 能 |
| 哪些输出参与损失？ | 所有有效的下一词预测 | 空位本身 | 空位前一个位置的预测 |

**保留错位预测，不等于保留逐词生成。** Dream 可以在一次前向里同时用 $h_1$ 和 $h_3$ 预测两个空位，不需要等 `B` 填完才预测 `D`。

#### 六、从代码看 Shift Operation：究竟移动了什么？

下面只比较预测和标签如何对齐。`x0`、`xt` 和布尔张量 `mask` 的形状都是 `[B, L]`，`logits` 的形状为 `[B, L, V]`。省略时间权重、Padding 和首个 Token 的边界处理。三个例子分别使用对应的模型。

```text:no-line-numbers
x0       A      B      C      D      E
xt       A     [M]     C     [M]     E
mask   False  True   False  True   False
```

**标准 AR：** 去掉最后一列预测和第一个标签，前后错开一位。

```python
logits = ar_model(x0).logits
pred = logits[:, :-1]                  # h₁, h₂, h₃, h₄ 对应的预测
target = x0[:, 1:]                     # B, C, D, E
loss = F.cross_entropy(pred.transpose(1, 2), target)
```

**LLaDA：** 不错位。用同一个 `mask` 选出空位的预测和原词。

```python
logits = llada(xt).logits
pred = logits[mask]                    # h₂, h₄ 对应的预测
target = x0[mask]                      # B, D
loss = F.cross_entropy(pred, target)
```

**Dream：** 先像 AR 那样错开一位，再筛选目标为被遮住的词的位置。

```python
logits = dream(xt).logits              # 这里取尚未做位置对齐的原始输出
pred = logits[:, :-1]                  # h₁, h₂, h₃, h₄ 对应的预测
target = x0[:, 1:]                     # B, C, D, E
target_mask = mask[:, 1:]              # True, False, True, False
loss = F.cross_entropy(pred[target_mask], target[target_mask])
```

为什么 `target_mask` 也要切掉第一列？把三个张量竖着对齐就清楚了：

```text:no-line-numbers
pred          h₁      h₂      h₃      h₄
target         B       C       D       E
target_mask   True    False   True    False
保留           ✓               ✓
```

我们问的是「**要预测的词**有没有被遮住」，不是「读出预测的位置有没有被遮住」。因此 `target_mask` 必须跟着 `target` 一起移动。

#### 七、AR 初始化到底有没有用？

![Dream 论文图 4：横轴是训练步数，纵轴是验证损失，蓝色为 AR 初始化，橙色为随机初始化](./assets/dream-fig4.png)

*来源：[Dream 7B，Figure 4](https://arxiv.org/html/2508.15487v1#S5.F4)。这里是 **1B 模型、200B 个训练 Token** 的初始化对照实验，不是 Dream 7B 与 LLaDA 8B 的对比。*

横轴是训练步数，纵轴是验证损失，越低越好。橙线从随机权重开始，蓝线从 LLaMA 3.2 1B 的 AR 权重开始。

先看左边：蓝线起点的损失也不低，作者将其归因于从因果注意力切换到全注意力。再沿横轴往右看：蓝色曲线整体低于橙色曲线。这个对照说明，**即使需要适应新的信息流，已有 AR 权重仍能给扩散训练提供有用的起点。**

再看另一组数字：[Dream 论文 Table 1](https://arxiv.org/abs/2508.15487) 中两个实际模型的训练规模。

| | LLaDA 8B | Dream 7B |
| --- | --- | --- |
| 初始化 | 随机 | Qwen2.5-7B 权重 |
| 扩散训练 Token | 2.3T | 0.6T |
| Attention | Full | Full |
| 保留 AR 的 Shift Operation | 否 | 是 |

Dream 使用的扩散训练 Token 更少，但已经继承了 Qwen2.5 先前的预训练投入。不能把这两个数直接解释成总训练成本降低了约四倍，也不能用它们单独证明 Shift Operation 的贡献。

#### 八、其他工业界模型也是这样转换的吗？

| 扩散模型 | 初始化起点 | 扩散方式 |
| --- | --- | --- |
| [LLaDA 8B](https://arxiv.org/abs/2502.09992) | 随机初始化，对照路线 | Masked Diffusion |
| [Dream 7B](https://arxiv.org/abs/2508.15487) | Qwen2.5-7B | Masked Diffusion |
| [Stable-DiffCoder](https://arxiv.org/abs/2601.15892) | Seed-Coder 系列 AR 训练权重 | Block Masked Diffusion |
| [DiffusionGemma](https://arxiv.org/abs/2608.00146) | Gemma 4 26B-A4B | Uniform Diffusion |
| [NVIDIA Sigma](https://arxiv.org/abs/2610.02665) | 预训练 AR 主干 | Continuous Diffusion |

AR-to-Diffusion 描述的是**从哪里开始训练**。Masked、Uniform 和 Continuous 描述的是**怎样加噪和去噪**。两者可以组合，但不是所有转换方案都使用 Dream 的 Shift Operation。

#### 九、对 X-to-SVG 的启发

如果目标是让模型读入图片、并行生成 SVG 代码，可以比较两条路线：

```text:no-line-numbers
从零开始                         从已有 SVG 模型出发
随机初始化                       预训练 Unlimited-SVG
    ↓                                ↓
大量 Image-SVG 配对数据          继承视觉编码器与语言模型权重
    ↓                                ↓
扩散预训练                       调整注意力，继续做掩码去噪训练
    ↓                                ↓
Diffusion SVG Model             Diffusion SVG Model
                                     ↓
                                基于渲染反馈的 RL
```

右边是研究设想。我们希望保留 [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) 已经学到的图像理解、SVG 语法、路径几何、空间布局和颜色重建能力，重点改变代码的生成方式。**转换后还能保留多少复杂场景的重建能力？** 这是需要验证的问题，不能从语言任务上的结果直接推出。

#### 十、回顾：把 AR-to-Diffusion 拆成四件事

| 步骤 | 做什么？ |
| --- | --- |
| Weight Initialization | 加载已有 AR 权重，继承预训练能力。 |
| Attention Adaptation | 从因果注意力适配到双向或块内双向注意力。 |
| Objective Adaptation | 从预测下一个词改为恢复带噪文本，决定在哪里读出预测。 |
| Continued Training | 让模型适应新的信息流和学习任务。 |

这条路线的核心是：**学过什么知识，和用什么顺序写出答案，可以在一定程度上分开。** Dream 保留了「用前一个位置预测下一个词」的习惯，却不再要求模型只能看左边。

### 3.5 Block Diffusion Training：推理逐块写，训练能不能一起学？ {#block-diffusion-training}

[2.2 节](#block-diffusion)讲的是推理：上一块写完，下一块才能拿它当历史。训练时有个便利条件：**整句原文已经在手里，不必等模型自己写完前两块，才能教它写第三块。**

这一节先对照 [LLaDA 的采样策略](https://arxiv.org/pdf/2502.09992#page=24)，再看 Arriola 等人的 [Block Diffusion（ICLR 2025）](https://arxiv.org/abs/2503.09573) 如何用特殊的 Attention Mask 一次训练多个块。最后看 [Stable-DiffCoder](https://arxiv.org/abs/2601.15892) 在小块训练中遇到的问题。

#### 一、推理时，模型到底能看到什么？

还是「我今天下午去学校读书」。这次把 6 个 Token 分成 3 块，每块 2 个词，`[M]` 表示一个空位。

```text:no-line-numbers
原文          我 今天  |  下午 去  |  学校 读书
               第 1 块     第 2 块     第 3 块
```

假设我们在每一块快写完时各拍一张快照：

| 正在写哪一块？ | 已经写好的历史 | 正在填空的部分 | 这次要猜什么？ |
| --- | --- | --- | --- |
| 第 1 块 | 无 | `我 [M]` | 今天 |
| 第 2 块 | `我 今天` | `[M] 去` | 下午 |
| 第 3 块 | `我 今天 下午 去` | `学校 [M]` | 读书 |

看第二行。模型可以根据前面写好的「我 今天」和当前块里的「去」猜「下午」，但不能参考下一块的「学校」。训练时，我们希望给模型出的填空题也满足这个条件：**干净的历史、带噪的当前块、不可见的未来块。**

#### 二、LLaDA 预测「今天」时，看到后面的「学校」也算泄漏吗？

**先看推理时按什么顺序填空。** 句子里靠右的词，不一定是生成时更晚才确定的词。

[3.1 节](#training-from-scratch)的 LLaDA 在整段文本上随机遮盖。下面是一道可能的训练题：

```text:no-line-numbers
训练输入      我 [M] [M] 去 学校 [M]
                ↑
              猜「今天」时能看到「去」和「学校」
```

**情况 A：推理时也在整句里自由填空。** 模型完全可能先填出「学校」，再回头填「今天」。

```text:no-line-numbers
起点    [M] [M]  [M]  [M] [M]  [M]
第 1 轮  我 [M]  [M]   去  学校 [M]
第 2 轮  我 今天 [M]   去  学校 [M]
第 3 轮  我 今天 下午  去  学校 读书
```

第 1 轮结束后，模型看到的内容就和训练例子一样。此时读到「学校」符合全序列去噪的规则，并没有直接看到空位的答案「今天」。

**情况 B：同一个 LLaDA，推理时改成从左到右逐块填。** 如果规定第一块没完成就不能填写后两块，情况就不同了：

```text:no-line-numbers
训练时可能看到     我 [M]   | [M] 去  | 学校 [M]
分块推理时看到     我 [M]   | [M] [M] | [M]  [M]
```

模型现在只能根据「我」猜「今天」。右边的位置虽然还在，但没有可用的词。训练时可能有的线索，在这种采样顺序下不会出现。这才是这里说的**训练与推理的上下文分布不一致**。

![LLaDA 原论文图 4：逐词生成、动态增加新块、预留整段空位再分块填充三种采样策略](./assets/llada-fig4.png)

*来源：[LLaDA，附录 B.4，Figure 4](https://arxiv.org/pdf/2502.09992#page=24)。打叉的格子是空位。原图每块 4 个 Token，正文为便于演示用了 2 个。*

看图中间的 **(b)** 和右边的 **(c)**。前者写完一块再增加下一块；后者一开始就预留整段空位，再逐块填写。LLaDA 把后者称为 *semi-autoregressive remasking*，不需要为了切换采样策略再训练模型。**改变填空顺序，不等于模型已经按这个顺序训练过。**

#### 三、只把 Attention 改成块因果，够不够？

假设仍然只给模型一份随机遮盖的句子，再规定每块只能看自己和前面的块。这样确实挡住了未来，但请看第 3 块猜「读书」时读到的历史：

```text:no-line-numbers
只改 Attention    我 [M]  | [M] 去  | 学校 [M]
希望模拟的条件     我 今天 | 下午 去 | 学校 [M]
                  └── 前两块已经写完 ──┘
```

推理到第三块时，前两块已经定稿，不应该还留着空位。**Attention Mask 只能决定能不能读，不能把已经遮住的「今天」和「下午」变回来。**

最直接的办法是把开头的三道题分开做。每次从原文中取出完整前缀，只给当前块加噪：

```python
# 朴素伪代码：每块单独调用一次模型
for b in range(len(blocks)):
    history = blocks[:b]                 # 之前的干净原文
    noisy = add_noise(blocks[b])         # 只给当前块出填空题
    pred = model(history, noisy)
    loss_b = diffusion_loss(pred, blocks[b])
```

这样每道题的条件都对了。但如果文本长 4096 个 Token、每块 16 个，按上面的循环就需要分别调用模型 256 次，前缀还在重复计算。能不能把这 256 道题合在一起做？

#### 四、为什么同一句话要放两份？

只看「下午 去」这一块。**教模型写第二块时**，它是考题，得把「下午」藏起来。**教模型写第三块时**，它是参考资料，必须把「下午」给出来。

```text:no-line-numbers
训练第 2 块    我 今天 | [M] 去          ← 要恢复的目标
训练第 3 块    我 今天 | 下午 去 | 学校 [M]  ← 中间一块是完整历史
```

同一份输入没法在同一个位置既放 `[M]` 又放「下午」。BD3-LM 的向量化训练方案把同一句话放两份，一份出题，一份提供历史：

```text:no-line-numbers
        带噪副本 Noisy                  干净副本 Clean
    ────────────────────────       ─────────────────────────
     我 [M] | [M] 去 | 学校 [M]      我 今天 | 下午 去 | 学校 读书
       N1      N2       N3            C1       C2       C3
```

训练时每块可以独立抽取噪声水平。这里恰好每块都遮住一个词，只是为了看清信息流。`N2` 和 `C2` 指向原文的同一段，区别在于前者要做题，后者要给后面的块提供参考。

现在答案也在输入里了。接下来最关键的是：**怎样让模型读到该看的历史，却抄不到自己的答案？**

#### 五、从 N2 这一行开始，自己构造 Attention Mask

`N2` 的内容是 `[M] 去`。假设你负责恢复「下午」，六个块里可以读哪几个？

| 块 | 内容 | N2 能读吗？ | 原因 |
| --- | --- | :---: | --- |
| N1 | `我 [M]` | 否 | 不需要有空位的历史，已经有完整的 C1。 |
| N2 | `[M] 去` | 是 | 需要当前块里的「去」。 |
| N3 | `学校 [M]` | 否 | 下一块还没生成。 |
| C1 | `我 今天` | 是 | 已经完成的历史。 |
| C2 | `下午 去` | 否 | 里面直接写着答案「下午」。 |
| C3 | `学校 读书` | 否 | 这是未来的完整原文。 |

所以 `N2` 只能看 `N2` 和 `C1`。用同样的方法，`N1` 只能看自己，`N3` 能看自己以及 `C1、C2`。

```text:no-line-numbers
谁读 ↓ / 读谁 →   N1  N2  N3 │ C1  C2  C3
           N1     ■   ·   ·  │ ·   ·   ·
           N2     ·   ■   ·  │ ■   ·   ·
           N3     ·   ·   ■  │ ■   ■   ·
```

**干净副本能不能随便看？** 也不能。假设 `C1` 可以读取 `C2`，那么即使禁止 `N2` 直接读取 `C2`，答案仍然能绕路传进来：

```text:no-line-numbers
C2 里有答案「下午」
        ↓  第 1 层：C1 读取 C2
C1 的隐藏状态可能已经包含「下午」的信息
        ↓  第 2 层：N2 读取 C1
N2 间接读到了答案
```

为了堵住这条路，干净块只能读取自己和之前的干净块，也不读取带噪副本。把这三行补上，就得到了完整的训练掩码。

#### 六、对照 BD3-LM 论文原图：三种颜色分别控制什么？

| 谁读 ↓ / 读谁 → | N1 | N2 | N3 | C1 | C2 | C3 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **N1** | 🟧 | — | — | — | — | — |
| **N2** | — | 🟧 | — | 🟦 | — | — |
| **N3** | — | — | 🟧 | 🟦 | 🟦 | — |
| **C1** | — | — | — | 🟨 | — | — |
| **C2** | — | — | — | 🟨 | 🟨 | — |
| **C3** | — | — | — | 🟨 | 🟨 | 🟨 |

![BD3-LM 图 3：带噪块内双向可见，带噪块只能读取更早的干净块，干净块之间采用块因果注意力](./assets/block-diffusion-fig3.png)

*来源：[Block Diffusion，附录 B.6，Figure 3](https://arxiv.org/pdf/2503.09573#page=21)。上表一格表示一对块；原图一格表示一对 Token。每块两个词，因此上表的一格对应原图的 $2\times2$ 小方块。*

读原图时，先找到第 3、4 行，也就是 `N2` 的两个位置。沿着这两行往右看，深橙色落在 `N2`，深蓝色落在 `C1`，正好是刚才选出的两块。

| 区域 | 论文名称 | 可见规则 |
| --- | --- | --- |
| 左上 🟧 | Block Diagonal | 带噪块只读同一个带噪块，块内双向。 |
| 右上 🟦 | Offset Block Causal | 带噪块读取**严格早于自己**的干净块。 |
| 右下 🟨 | Block Causal | 干净块能读自己和更早的干净块。 |
| 左下空白 | 不可见 | 干净块不能读取带噪副本。 |

蓝色和黄色只差一个对角线：**`N2` 不能看 `C2`，否则就看到了答案；`C2` 可以看自己，因为它负责提供完整历史。**

#### 七、一次 Forward 如何同时训练三个块？

把两份序列拼起来，配上刚才的掩码。模型虽然同时处理 12 个位置，但各行能看到的内容不同，因此前三个带噪块实际上在做开头那三道不同的填空题。

```text:no-line-numbers
输入     我 [M]  [M] 去  学校 [M] │ 我 今天  下午 去  学校 读书
目标     —  今天 下午 —    —  读书 │ —   —    —   —   —   —
         └──── 带噪副本 ────────┘   └──── 提供干净历史 ──────┘
```

干净副本不直接计算去噪损失，但它的 K、V 为带噪块提供上下文。训练可以并行，是因为干净原文已经给定；推理仍要按块推进，因为那些历史要先由模型写出来。

**先把颜色翻译成三个判断。** 长度为 6，每块 2 个 Token，对应的块编号是 `[0, 0, 1, 1, 2, 2]`。用 `i` 表示发起查询的位置属于哪一块，`j` 表示被读取的位置属于哪一块。

```python
L, block_size = 6, 2
block_ids = torch.arange(L) // block_size
i = block_ids[:, None]   # 行：谁在读
j = block_ids[None, :]   # 列：读谁

same = (j == i)          # 橙色：同一块
past = (j < i)           # 蓝色：仅历史块
past_or_self = (j <= i)  # 黄色：历史块和自己

# True 表示允许读取；按原图四个区域拼接
noisy_rows = torch.cat([same, past], dim=1)
clean_rows = torch.cat([torch.zeros_like(same), past_or_self], dim=1)
attn_mask = torch.cat([noisy_rows, clean_rows], dim=0)  # [12, 12]
```

**再把两份序列送进模型。** 下面是 [§3.2 的向量化训练](https://arxiv.org/pdf/2503.09573#page=4)伪代码，假设序列长度能整除块长，省略设备、Padding 和具体接口的维度适配。`mask` 表示哪些词被遮住，`attn_mask` 表示位置之间能否互相读取。

```python
B, L = x0.shape
# 每块抽一个噪声水平，块内各位置独立决定是否遮盖
t = 1 - torch.rand(B, L // block_size)
t = t.repeat_interleave(block_size, dim=1)
mask = torch.rand(B, L) < t
xt = torch.where(mask, MASK_ID, x0)

# 前半段出题，后半段提供历史；同一个词在两份副本中的位置编号一致
inputs = torch.cat([xt, x0], dim=1)       # [B, 2L]
position_ids = torch.arange(L).repeat(2)
logits = model(inputs, attention_mask=attn_mask,
               position_ids=position_ids).logits

# 只取前半段的预测，按被遮住的位置计算损失
pred = logits[:, :L, :]
loss = diffusion_loss(pred, x0, mask, t)
```

一次 Forward 不等于只计算一份文本。原文有 4096 个 Token 时，拼接后要处理 8192 个位置。好在矩阵中有大量不可见区域，可以用 FlexAttention 等方式跳过部分计算。论文报告的训练加速约为 20%–25%，**比较基线是分两次前向处理干净和带噪序列，不是普通 AR 训练**。

#### 八、Stable-DiffCoder：如果一块里一个词都没遮住呢？

[Stable-DiffCoder，§3.3、§4.1](https://arxiv.org/pdf/2601.15892#page=8) 从 Seed-Coder 的检查点继续预训练，采用 8B 模型、8192 的上下文、块长 4 和 1.3T 个继续预训练 Token。与 [Dream 的 Shift Operation](#ar-to-diffusion) 不同，最终模型在被遮住的位置本身预测原词。

它讨论的是另一个实际问题：假如只给 `[A B C D]` 这一小块加噪，随机抽完却还是 `[A B C D]`，这一块就没有空位提供直接监督。作者做了两件事：

```python
# 先保证预期遮住的数量至少为 1
mask_ratio = max(mask_ratio, 1 / block_size)
mask = torch.rand(block_size) < mask_ratio

# 预期至少一个，不等于这次一定有一个
if not mask.any():
    mask[random.randrange(block_size)] = True
```

第一步提高遮盖概率的下限，第二步才保证每次至少有一个预测目标。这里讲的是 Stable-DiffCoder 的单块加噪规则，不代表它照搬了上面 BD3-LM 的双副本实现。

#### 九、分块训练解决了哪种不一致？

回到开头的「学校 `[M]`」。现在训练和推理都只能读已完成的前文，但前文是从哪里来的？

```text:no-line-numbers
训练：原文给出的历史    我 今天 | 下午 去 | 学校 [M]
推理：模型写出的历史    我 今天 | 晚上 去 | 学校 [M]
```

两行都没有空缺的历史词，但模型可能已经把「下午」写成了「晚上」。**干净只表示没有加噪，不保证内容正确。**

| 不一致的来源 | LLaDA 全序列训练后改用分块采样 | BD3-LM 分块训练 |
| --- | --- | --- |
| 预测时能参考哪些位置？ | 训练时可能读到未来块里的词，逐块采样时没有这些线索。 | 训练时就限制为干净历史和带噪当前块。 |
| 历史内容由谁提供？ | 训练来自原文，推理来自模型。 | 这一差异仍然存在。 |

第二行就是自回归视频生成中 Self Forcing 关注的 **Exposure Bias**。特殊的 Attention Mask 解决了「能看哪里」，但没有自动解决「看到的是谁写的」。

#### 十、对 SVG 并行生成的启发

固定长度的块按 Token 数划分，SVG 则可以按 `<g>` 里的建筑、树、汽车等对象划分。标准分块生成要求后一块等待前一块，但一棵树的绘制未必需要先看完建筑的每条路径。

**如果先确定全局布局，能否让依赖较少的对象并行生成，只在确实需要共享信息的地方建立注意力连接？** 这是从块因果注意力延伸出的研究假设，不是上述论文已经验证的结论。

## 04. Inference {#inference}

- Sampling
- Remasking
- Token Editing
- KV Cache
- Parallel Decoding
- Speculative Decoding

## 05. Post-training {#post-training}

- [5.1 Supervised Fine-Tuning（SFT）](#sft)
- [5.2 Reinforcement Learning](#reinforcement-learning)
  - [5.2.1 Problem Formulation](#rl-problem-formulation)
  - [5.2.2 Log Probability Estimation](#log-probability-estimation)
  - [5.2.3 Policy Optimization](#policy-optimization)
  - [5.2.4 Credit Assignment](#credit-assignment)
  - [5.2.5 Reward Modeling](#reward-modeling)
  - [5.2.6 RL Training Efficiency](#rl-training-efficiency)
  - [5.2.7 RL for Efficient Inference](#rl-efficient-inference)
- [5.3 Preference Optimization](#preference-optimization)
- [5.4 Distillation](#distillation)

### 5.1 Supervised Fine-Tuning：问题不遮，只给回答留空 {#sft}

#### 一、从预训练到 SFT，填空题变在哪里？

回忆 [3.1 的 LLaDA 预训练](#training-from-scratch)：拿到一句普通文本，整句里的任何位置都可能被遮住。

```text:no-line-numbers
原文       北京  是   中国  的   首都
输入       北京  [M]  中国  [M]  [M]
目标        —    是    —    的   首都
```

到了 SFT 阶段，训练数据变成了问答对。我们希望模型学会**根据完整的问题写出回答**，所以问题始终保留，只在回答里随机留空。

```text:no-line-numbers
             Prompt          │         Response
原文       中国的首都是哪里？  │  中国  的  首都  是  北京  。
输入       中国的首都是哪里？  │  中国  的  [M]   是  [M]   。
目标                        │   —   —   首都   —  北京   —
```

模型可以读到完整的问题，也能参考回答中没被遮住的词。这一轮只给「首都」和「北京」两个空位打分。**问题参与了计算，但不需要模型把问题本身再写一遍。**

#### 二、对照论文原图：看中间的 (b) SFT

![LLaDA 图 2：对比左侧预训练与中间的 SFT，后者只在回答部分出现打叉的遮盖位置](./assets/llada-fig2.png)

*来源：Nie 等，[Large Language Diffusion Models，Figure 2](https://arxiv.org/pdf/2502.09992#page=3) 与 [§2.3 Supervised Fine-Tuning](https://arxiv.org/pdf/2502.09992#page=4)。*

对照左图 (a) 和中图 (b)：打叉的格子代表 `[MASK]`。左图里整段文本都可能打叉；中图里，左侧的 Prompt 保持完整，只有右侧的 Response 会出现空位。两边灰色的 Mask predictor 仍然是同一种双向 Transformer。

| | Pre-training | SFT |
| --- | --- | --- |
| 数据 | 普通文本 | 问题与回答配对 |
| 随机遮盖范围 | 整个序列 | 仅回答部分 |
| 直接计算预测损失的位置 | 原文中被遮住的位置 | 回答中被遮住的位置 |
| 模型使用的上下文 | 带噪原文 | 完整问题和带噪回答 |

用论文 §2.3 的记号，$p_0$ 是问题，$r_0$ 是干净回答。预训练学习整段文本的分布 $p_\theta(x_0)$，SFT 则学习给定问题时的回答分布 $p_\theta(r_0\mid p_0)$。

#### 三、代码里怎么保证问题不被遮住？

在预训练的随机遮盖结果上，再加一道限制：**这个位置既要被随机选中，又要属于回答。** 下面用 `P` 表示问题里的词，`R` 表示回答里的词，`1` 表示选中。

```text:no-line-numbers
Token            P  P  P  P  │  R  R  R  R
随机抽中的位置     1  0  1  0  │  1  0  1  0
属于回答的位置     0  0  0  0  │  1  1  1  1
                ────────────┼────────────
最终遮盖的位置     0  0  0  0  │  1  0  1  0
```

虽然问题里的第 1、3 个位置也被随机抽中了，但 `response_mask` 在这两个位置是 `False`，做完按位与 `&` 后，问题就完整保留下来了。

```python
# x0：问题和回答拼成的原始序列，形状 [B, L]
# response_mask：回答区域为 True，问题区域为 False
B, L = x0.shape
t = 1 - torch.rand(B, 1, device=x0.device)
random_mask = torch.rand(B, L, device=x0.device) < t
mask = random_mask & response_mask

xt = torch.where(mask, MASK_ID, x0)
logits = model(xt).logits

token_loss = F.cross_entropy(
    logits.transpose(1, 2), x0, reduction='none'
)
loss = (token_loss * mask / t).sum() / response_mask.sum()
```

这里沿用 3.1 的加权交叉熵，示例假设每条样本的回答区域等长。分子只保留被遮住的回答位置，分母 `response_mask.sum()` 数的是**回答区域的全部位置**，不是本轮碰巧遮住的词数。

#### 四、空位留多了，模型怎么知道回答应该在哪结束？

AR 模型可以逐词生成，直到输出结束标记 `EOS`。LLaDA 通常提前留出一段空位。如果回答只有三个词，剩下的位置应该填什么？

LLaDA 在同一批次里用 `EOS` 补齐较短的样本，并把这些 `EOS` 当成普通 Token 一起训练。假设两条样本的问题等长，只看回答部分：

```text:no-line-numbers
短回答    北京  是    首都  EOS  EOS   EOS   EOS
长回答    我    今天  下午  去   学校  读书  EOS
```

短回答也可以这样出题：

```text:no-line-numbers
输入      北京  [M]  首都  [M]  EOS  [M]  EOS
目标       —    是    —    EOS   —   EOS   —
```

所以代码中的 `response_mask` 也要包含这些参与训练的 `EOS` 位置。模型既学会填「是」，也学会在内容结束后填 `EOS`。采样后移除这些结束标记，就能得到长短不同的回答。

#### 五、LLaDA 8B 的 SFT 配置

| 配置 | 论文报告值 |
| --- | --- |
| SFT 数据 | 450 万对 Prompt–Response |
| 数据类型 | 代码、数学、指令遵循等 |
| 训练轮数 | 3 个 Epoch |
| 全局批大小 | 256 |

#### 六、换成 Image-to-SVG，应该遮住哪里？

沿用同样的思路，把参考图像和指令 `Convert image to SVG` 当作完整条件，把配对的 SVG 代码当作回答。假设原始代码描述了一个红色矩形：

```xml
<rect x="120" y="80" fill="red"/>
```

这一轮只遮住横坐标和颜色，下面的 `[M]` 示意被遮住的内容，不代表实际分词长度：

```text:no-line-numbers
<rect x="[M]" y="80" fill="[M]"/>
```

模型参考原图和剩余代码，恢复 `120` 和 `red`。这是把 LLaDA 的条件去噪思路迁移到 SVG 的设想，不是原论文的实验。

**SFT 有配对的正确答案，能直接给每个空位打分。** 如果只知道最终渲染效果好不好，却没有一份标准 SVG 代码，该怎么用奖励更新 dLLM？这是下一节强化学习要解决的问题。

### 5.2 Reinforcement Learning {#reinforcement-learning}

#### 5.2.1 Problem Formulation：优化最终答案，还是生成它的过程？ {#rl-problem-formulation}

假设 dLLM 生成了 `ABC`，并拿到一个奖励。要用 GRPO 更新模型，首先要问：**我们要算的是生成 `ABC` 的概率，还是这一次按特定顺序填出 `ABC` 的概率？**

```text:no-line-numbers
路径 1    [M M M] → [A M M] → [A B M] → [A B C]
路径 2    [M M M] → [M B M] → [M B C] → [A B C]
路径 3    [M M M] → [A M C] ──────────→ [A B C]
```

三条路径的答案相同，但前两条先填了不同的位置，第三条第一轮就填了两个位置。若奖励只看最终答案，它们的得分相同；若还关心生成速度，就需要区分它们是怎么完成的。

**一轮去噪里，模型做了哪些决定？**

只看路径 3 的第一步：`[M M M] → [A M C]`。这里有三个问题：**填哪里**（第 1、3 位）、**填什么**（`A`、`C`）、**一次填几个**（2 个）。实际系统里，Transformer 通常给出各位置的词表分布，采样器再按置信度和预设规则选择位置与数量。哪些决策由策略学习，哪些由固定规则决定，要先分清楚。

| 建模粒度 | 把什么当作动作？ | 在例子里对应什么？ |
| --- | --- | --- |
| Sequence-level | 最终输出 | 给定提示词，一次得到 `ABC`，不区分路径。 |
| Step-level | 一轮去噪后的状态 | 从 `[M M M]` 更新到 `[A M C]`。 |
| Token-level | 被更新位置上的选词 | 第 1 位选 `A`，第 3 位选 `C`。 |

如果更新位置事先固定，且各位置在给定当前状态后独立采样，这轮选词的联合概率就是两个位置的概率之积。但如果位置是根据模型置信度动态筛选的，**只把 `A` 和 `C` 的概率相乘，不一定能得到整个动作的概率**。还要看采样器怎样选出这两个位置。

**一条路径沿途相乘，同一答案的所有路径相加。**

记提示词为 $x$，第 $k$ 轮的带噪序列为 $z_k$，这里的 $k$ 按实际生成顺序递增。若当前序列、提示词和轮次足以决定下一步的分布，一条轨迹 $\tau=(z_0,\ldots,z_K)$ 的概率是：

$$
p_\theta(\tau\mid x)=p_{\mathrm{init}}(z_0\mid x)
\prod_{k=0}^{K-1}p_\theta(z_{k+1}\mid z_k,x,k).
$$

这只回答了「沿这条路走完的概率是多少」。要问「最后得到 $y=\text{ABC}$ 的概率是多少」，就要把所有终点为 `ABC` 的路径都算进去：

$$
p_\theta(y\mid x)=\sum_{\tau:\,\mathrm{end}(\tau)=y}p_\theta(\tau\mid x).
$$

因此，**把一次 Rollout 中各步的 Log Probability 加起来，得到的是这条轨迹的对数概率（初始状态固定时），不是最终答案的对数概率。**

**这对 GRPO 意味着什么？** 如果把整个答案当作动作，就要估计答案在新旧策略下的概率比；如果把一步去噪当作动作，就要比较新旧策略在同一个带噪状态下做出这次更新的概率。两种比值不能直接互换。

对 SVG 而言，同一份代码既可以逐个对象生成，也可以并行生成。渲染图能评价结果，但无法单独告诉我们哪条路径更快。若要优化生成顺序、并行度或提前停止，就要记录相应的过程决策与成本。这也是下一节 **5.2.2 Log Probability Estimation** 的起点：先确定要给什么事件算概率，再讨论如何估计。

#### 5.2.2 Log Probability Estimation：同一份回答，三种打分方式 {#log-probability-estimation}

假设旧模型刚生成了 `ABCD`，现在要用 GRPO 更新模型。代码里计算 Ratio 只要一行：

```python
ratio = torch.exp(new_logp - old_logp)
```

难的是前一步：**把什么输入新旧模型，才能得到这两个 `logp`？**

标准 AR 生成 `ABCD` 时，`B` 一定是在 `A` 后面生成的。把回答错开一位送回模型，就能在一次前向里读到每个词生成时的条件概率。dLLM 却可能先写 `A` 和 `C`，再填 `B`。只看成品 `ABCD`，不知道当时 `B` 旁边有哪些词已经确定。

下面固定同一个提示词和同一份回答，只看三种方法分别让模型**在什么条件下给 `B` 打分**。`M` 表示被遮住的位置。

| 方法 | 给 `B` 打分时的回答区域 | 分数从哪里来？ |
| --- | --- | --- |
| [d1 · diffu-GRPO](https://arxiv.org/abs/2504.12216) | `[M M M M]` | 把整份回答遮住，一次预测所有位置。 |
| [DiffuCoder · Coupled-GRPO](https://arxiv.org/abs/2506.20639) | 例如 `[A M C M]` | 重新遮住部分回答，利用其余词作为线索。 |
| [AGRPO](https://arxiv.org/abs/2510.04019) | 例如 `[A M M D]` | 回到实际生成 `B` 前那一刻，给当时的动作打分。 |

**前两种方法重新出填空题，第三种方法回看生成记录。** 下面的伪代码只展示打分逻辑，省略 Batch、KL 和 Clipping。`score_tokens` 读取模型给原回答中指定 Token 的对数概率，不是让模型重新生成一个回答。

##### 一、d1：把回答全部遮住，一次打分

![d1 图 2：左侧多轮去噪生成回答，中间全遮盖回答并一步估计，右侧不同更新轮次随机遮盖部分问题](./assets/d1-fig2.png)

*来源：[d1，Figure 2、§3.1–3.2](https://arxiv.org/pdf/2504.12216#page=4)。*

先分清图中左边和中间的两件事。左边是 **Rollout**，旧模型经过多轮去噪，真正生成了 `ABCD`。中间是**更新前的打分**，答案已经知道了，只把 `ABCD` 当作核对目标，不给模型看。

```text:no-line-numbers
打分输入    Prompt | M    M    M    M
                    ↓    ↓    ↓    ↓
查哪个词的概率       A    B    C    D
```

每次梯度更新时，d1 还会随机遮住一部分 Prompt，图右边展示了不同轮次的遮盖方式。**同一次比较里，新旧模型必须拿到同一道题。**

```python
q = random_mask(prompt)          # 只抽一次，新旧模型共用
view = full_mask(answer)         # [M M M M]
old_logp = score_tokens(old_model, q, view, answer)
new_logp = score_tokens(new_model, q, view, answer)
ratio = torch.exp(new_logp - old_logp)  # 每个回答位置一个比值
```

好处是每种遮盖方式下，每个模型只需一次打分前向。代价是：如果生成 `B` 时模型其实已经看到 `A` 和 `D`，现在却把这两个线索都拿走了。因此这里比较的是**全遮盖条件下的逐 Token 代理分数**，不是生成整份 `ABCD` 的精确概率比。

##### 二、DiffuCoder：遮一部分，再把两次结果拼回来

代码里的词经常相互依赖。把函数名、参数和函数体同时遮住，再给某个变量名打分，能用的线索很少。DiffuCoder 改成保留部分上下文，但这样又有个问题：没被遮住的词怎么打分？

![DiffuCoder 图 2：Stage IV 为同一回答构造互补掩码，并合并两次预测的逐位置分数](./assets/diffucoder-fig2.png)

*来源：[DiffuCoder，Figure 2](https://arxiv.org/pdf/2506.20639#page=4) · [Coupled-GRPO 与式 (4)](https://arxiv.org/pdf/2506.20639#page=9)。重点看右侧 Stage IV。*

让两道填空题刚好互补。第一道题里作为线索的词，第二道题里就变成空位：

```text:no-line-numbers
原回答          A    B    C    D
第 1 份输入     A    M    C    M    → 只给 B、D 打分
第 2 份输入     M    B    M    D    → 只给 A、C 打分
合并时取第      2    1    2    1    份的分数
```

```python
def coupled_pair(model, prompt, answer, mask):
    first = score_tokens(model, prompt, hide(answer, mask), answer)
    other = score_tokens(model, prompt, hide(answer, ~mask), answer)
    return torch.where(mask, first, other)
```

一对互补掩码让每个位置恰好被遮住一次。新旧模型共用这对掩码，分别得到各位置的分数，再作比较。上面只演示一对掩码如何合并；论文完整估计还包含时间权重、可选的多对采样和全 Mask 项。

它解决了「既想保留上下文，又想覆盖所有位置」的问题。但 `[A M C M]` 是更新时重新构造的，**模型真正填 `B` 时未必见过这个状态**。这就是它和下一种方法的分界线。

##### 三、AGRPO：不重出题，直接回到生成 `B` 的那一步

![AGRPO 图 1：对比序列似然估计与从实际去噪轨迹抽取中间状态进行逐步优化](./assets/agrpo-fig1.png)

*来源：[Simple Policy Gradients for Reasoning with Diffusion Language Models，Figure 1 与 Algorithm 1](https://arxiv.org/pdf/2510.04019#page=4)。看最右侧的 Stepwise。*

假设这次 Rollout 真的经历了下面三步：

| 步骤 | 动作发生前 | 这一轮填了什么？ | 动作发生后 |
| --- | --- | --- | --- |
| 1 | `[M M M M]` | 第 1 位 `A`、第 4 位 `D` | `[A M M D]` |
| 2 | `[A M M D]` | 第 2 位 `B` | `[A B M D]` |
| 3 | `[A B M D]` | 第 3 位 `C` | `[A B C D]` |

抽到第 2 步，就把 `[A M M D]` 同时给新旧策略，问它们在同样的条件下有多大概率执行当时的动作。假设这一轮只填第 2 位，位置已给定，旧策略给 `B` 的概率是 0.5，新策略是 0.7，那么这一轮的 Ratio 就是 **0.7 ÷ 0.5 = 1.4**。

这个 1.4 表示**在这个状态下，新策略选 `B` 的概率是旧策略的 1.4 倍**。不能据此说整份 `ABCD` 的生成概率也变成了 1.4 倍。

如果一次回答经历 64 步去噪，更新时逐步重算就很贵。AGRPO 的办法是保留生成记录，更新时只抽取部分步骤，而不是每次遍历整条轨迹。

```python
trajectory = rollout(old_model, prompt)  # 记录状态、动作和旧策略打分
for step in sample_steps(trajectory):
    new_logp = action_logprob(model, step.state, step.action)
    ratio = torch.exp(new_logp - step.old_logp)
    loss = grpo_loss(ratio, advantage)
```

这里抽样节省的是**更新阶段**的打分计算，生成回答时仍要完成 Rollout。动作概率也要和实际采样规则一致：例如第 1 步同时填了 `A` 和 `D`，就要考虑整个动作，而不能只拿 `A` 的概率代表这一步。

##### 四、读论文时，先看 Ratio 的分子和分母在比较什么

| | d1 | DiffuCoder | AGRPO |
| --- | --- | --- | --- |
| 比较对象 | 全遮盖下的逐词代理分数 | 互补遮盖下的逐词代理分数 | 实际采样的去噪动作概率 |
| 打分需要什么？ | 最终回答和遮盖后的问题 | 最终回答和互补掩码 | 对应步骤的状态与动作 |
| 主要取舍 | 打分快，但看不到其他回答词 | 能利用上下文，但需要额外前向 | 与真实决策对应，但要保存和处理轨迹信息 |

对熟悉 DDPO、Flow-GRPO 的读者，AGRPO 最容易类比：都是回到去噪的中间状态，评价当时做出的决策。区别是这里更新的是离散 Token。

也有工作不沿用 GRPO 的新旧策略比值。例如 [PACT](https://arxiv.org/abs/2610.17266) 学习中间状态的潜力，用局部一致性目标连接相邻状态。它仍比较策略与参考模型对已揭示 Token 的打分，但不需要估计最终序列似然，也不使用传统 GRPO 的重要性比值裁剪。

#### 5.2.3 Policy Optimization：一轮填了两个词，要分别更新还是一起更新？ {#policy-optimization}

[上一节](#log-probability-estimation)问的是「用什么上下文给生成结果打分」。这一节假设已经有了新旧策略的分数，问的是：**哪些分数应该先合成一个 Ratio，再做 Clipping？**

```text:no-line-numbers
起点     [M] [M] [M] [M]
          ↓       ↓
第 1 步   A  [M]  C  [M]     同时填 A、C
              ↓
第 2 步   A   B   C  [M]     填 B
                      ↓
第 3 步   A   B   C   D      填 D
```

同一份 `ABCD`，按词数有 **4 个 Token**，按生成过程数只有 **3 步**。如果只看成品，就是 **1 条回答**。

##### 一、先看第一步：A 和 C 是分开算，还是合起来算？

为了单独看清优化粒度的影响，假设更新位置已经固定，`A` 和 `C` 在给定同一个带噪状态后独立采样。新旧策略对这两个词的打分如下：

| 第 1 步填入的词 | 旧策略概率 | 新策略概率 | 新 / 旧 |
| --- | ---: | ---: | ---: |
| A | 0.40 | 0.60 | 1.50 |
| C | 0.50 | 0.35 | 0.70 |

**Token-level：分别看两个词。** 新策略更倾向于选 `A`，却更少选 `C`。保留两个 Ratio：`1.50` 和 `0.70`。如果整条回答共用一个 Advantage，这两个词仍然可以分别进行裁剪。

**Step-level：只问这一步同时填出 `A` 和 `C` 的概率变了多少。** 旧策略下是 `0.40 × 0.50 = 0.20`，新策略下是 `0.60 × 0.35 = 0.21`。整步只有一个 Ratio：

$$
\frac{0.21}{0.20}=1.50\times0.70=1.05.
$$

`A` 的概率上升，`C` 的概率下降，两者部分抵消。单看整步，联合动作的概率只提高了 **5%**。如果位置本身也是策略选出来的，还需要考虑选中这些位置的概率。

##### 二、为什么裁剪以后，更新就不一样了？

假设这条回答的 Advantage 为正，裁剪区间为 `[0.8, 1.2]`。只看 GRPO 的裁剪目标，暂时忽略 KL 项。

| 做法 | 进入裁剪的 Ratio | 目标实际采用的倍数 | 发生了什么？ |
| --- | ---: | ---: | --- |
| 逐词看 A | 1.50 | 1.20 | 已超过上界，继续提高 `A` 的概率不再增加这一项的收益。 |
| 逐词看 C | 0.70 | 0.70 | 提高 `C` 的概率仍有收益。 |
| 整步看 A、C | 1.05 | 1.05 | 联合动作没有触发裁剪，两个词都参与这一项的梯度更新。 |

为什么 `0.70` 没有变成 `0.80`？因为 GRPO 会在原始目标和裁剪后的目标中取较小值。Advantage 为正时，`0.70 × Advantage` 更小，所以仍取原值。换成负 Advantage，裁剪起作用的方向也会改变。

```python
# 示例：只取这一步实际填入的 A、C，共用一个 advantage
log_diff = new_logp - old_logp

token_ratio = log_diff.exp()       # 两个比值：[1.50, 0.70]
step_ratio = log_diff.sum().exp()  # 先加 log 概率差，再取指数：1.05

def clipped_loss(ratio, advantage):
    raw = ratio * advantage
    clipped = ratio.clamp(0.8, 1.2) * advantage
    return -torch.minimum(raw, clipped).mean()
```

关键在于**是逐词算比值、分别裁剪，还是先合成整步比值、只裁剪一次**。上面的数字只演示粒度差异。实际论文中，[d1](https://arxiv.org/abs/2504.12216) 和 [DiffuCoder](https://arxiv.org/abs/2506.20639) 使用逐词代理分数，[AGRPO](https://arxiv.org/abs/2510.04019) 则对真实轨迹中抽到的去噪动作打分。不能把前两者的代理比值直接相乘，就当作 AGRPO 的真实转移比值。

##### 三、只算一个 Ratio 时，比较的是成品还是路径？

```text:no-line-numbers
路径 1   [M M M] → [A M M] → [A B M] → [A B C]
路径 2   [M M M] → [M B C] ──────────→ [A B C]
```

**Sequence-level 看成品。** 两条路径都生成了 `ABC`，给定相同的 Prompt，关注的是同一个输出事件。[ESPO](https://arxiv.org/abs/2512.03759) 把整份回答视为一个动作，用 ELBO 近似序列对数似然，再对新旧分数之差做长度归一化。比如 100 个比值都为 1.1，直接连乘会得到约 13,781。长度归一化是为了缓解长序列下的极端数值。

**Trajectory-level 看具体走法。** 第一条路径用了三步，第二条用了两步。如果关心模型选了什么顺序、花了多少轮，就不能只保留最终的 `ABC`。一种直接做法是把整条路径中各步的对数概率差加起来，再取指数。长轨迹的比值可能有很高的方差。

```python
# ESPO：每条回答一个长度归一化的代理比值
sequence_ratio = ((new_elbo - old_elbo) / response_length).exp()

# 完整路径比值示意：每一项对应实际发生的一步转移
trajectory_ratio = (new_step_logp - old_step_logp).sum().exp()
```

两者都只得到一个数，但含义不同。利用轨迹也不一定要把所有步骤连乘：[AGRPO](https://arxiv.org/abs/2510.04019) 按步优化，[PACT](https://arxiv.org/abs/2610.17266) 则约束相邻状态之间的局部一致性。

##### 四、四种粒度放在一起看

| 优化粒度 | 开头 `ABCD` 例子里的比较单位 | Ratio 数量 | 主要取舍 |
| --- | --- | ---: | --- |
| Token-level | `A`、`B`、`C`、`D` | 4 | 每个词分别裁剪，但要注意打分是否来自真实生成状态。 |
| Step-level | 同时填 `A、C`，再填 `B`，再填 `D` | 3 | 对应实际去噪决策，同一步里各词的变化可能抵消。 |
| Sequence-level | 最终回答 `ABCD` | 1 | 直接评价成品，但通常需要序列似然代理。 |
| Trajectory-level | 从全 Mask 到 `ABCD` 的完整路径 | 1（完整路径比值） | 保留生成顺序，长轨迹比值容易出现高方差。 |

##### 五、对 SVG 来说，按对象打分和按对象优化是一回事吗？

假设生成的 SVG 包含建筑、树、汽车，只有汽车轮胎画错了。这里其实有两个可以独立决定的问题：

- **Policy Optimization：在哪里算 Ratio、在哪里裁剪？** 每个 Token 分开算，还是把同一对象的决策合起来算？
- **Credit Assignment：哪些位置应该为轮胎错误负责？** 整份 SVG 共享一个 Advantage，还是给汽车对应的 Token 单独分配反馈？

即使每个 Token 都有独立的 Ratio，也完全可能共享整张图的 Advantage。反过来，给汽车单独打分，也不要求把汽车的所有 Token 合成一个 Ratio。

**按对象划分优化单元**是值得查新的研究设想。下面先看另一个问题：一份 SVG 有 10,000 个 Token，只有 100 个导致轮胎错误，怎样让这 100 个位置得到更有针对性的反馈？

#### 5.2.4 Credit Assignment：哪些决策应该为结果负责？ {#credit-assignment}

[上一节](#policy-optimization)讨论的是在哪里计算 Ratio 和裁剪。这一节问的是：**即使每个 Token 都有自己的 Ratio，它们也应该得到同样强的学习信号吗？**

##### 一、填入「的」和「首都」，对猜出「北京」的帮助一样吗？

假设模型最后生成了「中国的首都是北京」。回看生成过程，始终盯着最后一个空位，看看每轮模型给「北京」的概率。下面的数字仅作示意。

```text:no-line-numbers
当前句子                    最后一个空位填「北京」的概率
中国 [M] [M]  是 [M]        0.30
中国  的  [M]  是 [M]        0.35   ← 填入「的」后，增加 0.05
中国  的  首都  是 [M]        0.95   ← 填入「首都」后，增加 0.60
```

两个词都填对了，但「首都」给后面的预测提供了更强的线索。如果所有位置都共用最终回答的同一个 Advantage，就看不出这种差别。

如果「的」和「首都」在**同一轮**填入，我们只能直接看到概率从 0.30 变到 0.95，中间那一行不存在了。这就把问题分成了两层：**时间维度上，哪一轮推进最大？Token 维度上，同一轮里哪个词贡献更大？**

##### 二、三种方法：比较候选、衡量进展、拆分贡献

| 代表工作 | 它问什么？ | 怎么做？ | 主要代价或局限 |
| --- | --- | --- | --- |
| [DiSPO](https://arxiv.org/abs/2602.06462) | 同一道填空题，哪种填法更好？ | 固定已经填好的词，用缓存的 Logits 多次采样剩余空位，比较不同补全结果的奖励。 | 不必为每个分支重新跑完整去噪，但要多次评分。 |
| [DACA-GRPO](https://arxiv.org/abs/2605.16342) | 填完这一轮，剩下的词更好猜了吗？ | 用去噪进展分数（DPS）给这一轮确定的 Token 加权。 | DPS 复用已有预测，不增加模型前向；更有信心不代表答案更正确。 |
| [DTCA](https://arxiv.org/abs/2610.35201) | 同一轮填入多个词，怎么区分各自贡献？ | 离线从同一状态分别只填一个词，观察剩余位置的最高预测概率提升，再按词性汇总权重。 | 离线需要额外前向，词性平均贡献不一定适合每个样本。 |

![DACA-GRPO 图 2：上面两行是相邻去噪状态，底部绿色勾选出两轮都还没填的位置](./assets/daca-grpo-fig2.png)

*来源：[DACA-GRPO，Figure 2 与 §5.1](https://arxiv.org/pdf/2605.16342#page=5)。*

读图时先看最下面的绿色勾。上面两行蓝色格子变多了，但作者衡量的是**仍然灰着的那些位置**：填入新词前后，模型给这些位置最终实际生成的词打了多少分？这就像上例中，填的是「首都」，观察的却是「北京」。论文实际比较的是同一批剩余空位上的平均对数概率变化，目标词来自模型自己的 Rollout，不是外部标准答案。

同一方向还可以按问题查阅：[EGSPO-SA](https://arxiv.org/abs/2603.12554) 估计逐步 Advantage，[PAPO](https://arxiv.org/abs/2606.08501) 构造步骤级过程奖励，[PACT](https://arxiv.org/abs/2610.17266) 学习相邻去噪状态的价值变化。

##### 三、回到 SVG：轮胎画错了，该改哪部分代码？

```text:no-line-numbers
视觉区域：轮胎错位
    ↓ 找到对应元素
程序结构：car → wheel → 坐标相关 Token
    ↓ 回看生成记录
去噪时间：这些位置在哪一轮被确定或修改？
```

这是把**视觉区域、程序结构、去噪时间**联系起来的研究设想。找到 `wheel` 只是起点：如果轮胎坐标本身正确，错的是父级 `car` 的变换，把负反馈全分给轮胎就会罚错对象。

**定位哪里看起来错了，和判断哪次决策造成了错误，是两件事。**

#### 5.2.5 Reward Modeling：怎样判断生成结果好不好？ {#reward-modeling}

沿用汽车轮胎的例子。**奖励建模**问「怎么判断轮胎画错了」，[信用分配](#credit-assignment)问「哪些生成决策应该为这个错误负责」。

| 想评价什么？ | 可以用什么信号？ |
| --- | --- |
| 最终结果 | Outcome Reward：答案或任务是否完成。 |
| 中间过程 | Process Reward：某一步去噪是否推动了任务进展。 |
| 可执行性 | Verifiable Reward：程序能否运行，是否通过检查。 |
| 偏好 | Preference Reward：两份结果中，用户更喜欢哪一份。 |
| 视觉质量 | Visual Reward：将 SVG 渲染成图像，再评价画面。 |
| 效率 | Efficiency Reward：生成花了多少步、等了多久。 |

对照阅读：[d1](https://arxiv.org/abs/2504.12216) 从最终任务反馈学习，[PAPO](https://arxiv.org/abs/2606.08501) 关注步骤级奖励，[DACA-GRPO](https://arxiv.org/abs/2605.16342) 用去噪进展给已有学习信号加权。

#### 5.2.6 RL Training Efficiency：怎样让训练更便宜？ {#rl-training-efficiency}

训练一轮，先生成回答（Rollout），再评价结果、估计概率、更新策略。读论文时先看它省掉的是哪一步。

| 方法 | 节省或复用了什么？ |
| --- | --- |
| [d1](https://arxiv.org/abs/2504.12216) | 全遮盖回答，用一次前向估计各位置的分数。 |
| [Coupled-GRPO](https://arxiv.org/abs/2506.20639) | 两份互补掩码覆盖全部位置，提高打分时的上下文利用率，但比单次全遮盖多做前向。 |
| [AGRPO](https://arxiv.org/abs/2510.04019) | 更新时只抽部分去噪步骤打分，不必遍历整条轨迹。 |
| [DiSPO](https://arxiv.org/abs/2602.06462) | 复用缓存的 Logits，从同一状态采样多个候选，省去重复去噪。 |
| [EGSPO-SA](https://arxiv.org/abs/2603.12554) | 用预测熵选择值得投入计算的去噪步骤。 |

#### 5.2.7 RL for Efficient Inference：怎样让训练后的模型生成得更快？ {#rl-efficient-inference}

上一节的 AGRPO 少算了几个步骤的梯度，不代表用户收到回答时模型也少走了几步。要缩短用户的等待时间，可以把生成过程中的三个选择作为学习目标：

- **生成顺序**：哪些位置先确定，能给后面提供更多线索？
- **并行度**：这一轮能可靠地确定几个 Token？
- **停止时机**：再去噪一轮，质量提升还值得额外的等待吗？

[DiffusionGemma 的 SD·RL](https://arxiv.org/abs/2608.00146) 将采样器蒸馏与强化学习结合，同时关注采样效率和任务表现。比较速度时要看实际延迟和生成质量，不能只数每轮处理了多少位置。

### 5.3 Preference Optimization：两份结果哪份更好？ {#preference-optimization}

同一个 Prompt 生成了两份 SVG，都能正常渲染。用户更喜欢 A，就把 A 标为 `chosen`，B 标为 `rejected`，训练模型相对更偏好 A。

dLLM 的特殊困难仍是 [5.2.2 的概率估计](#log-probability-estimation)：同一份代码可能沿不同路径生成，不能直接照搬 AR 的逐词打分。看偏好优化方法时，可以按它比较的对象区分：用 ELBO 近似整份回答的得分，比较带噪状态下的恢复表现，或比较实际去噪轨迹。

### 5.4 Distillation：迁移能力，还是减少去噪步数？ {#distillation}

| 路线 | 想让学生模型学到什么？ |
| --- | --- |
| AR → dLLM | 迁移已有自回归模型的知识与任务能力。 |
| dLLM → dLLM | 让较小的学生模型学习较大教师模型的能力。 |
| 多步 → 少步 | 用更少的去噪前向得到接近教师质量的结果。 |

少步生成可以对照三项工作：[NVIDIA Sigma](https://arxiv.org/abs/2610.02665) 将分布匹配蒸馏用于连续语言扩散；[DiffusionGemma](https://arxiv.org/abs/2608.00146) 联合优化采样器和任务奖励；[Few-Step Continuous dLLM](https://arxiv.org/abs/2609.04531) 直接研究少步甚至单步写代码。

## 06. Application {#application}

| 方向 | 核心问题 | 代表工作与入口 |
| --- | --- | --- |
| 6.1 Reasoning | 数学、数独和规划任务中，能否先确定有把握的位置，再利用双向上下文补全其余部分？ | [LLaDA](https://arxiv.org/abs/2502.09992)、[Dream](https://arxiv.org/abs/2508.15487)、[d1](https://arxiv.org/abs/2504.12216) |
| 6.2 Coding | 除了从头写程序，如何补全中间缺口、局部编辑和修正代码？ | Apple [DiffuCoder](https://arxiv.org/abs/2506.20639)、字节 [Stable-DiffCoder](https://arxiv.org/abs/2601.15892)、NVIDIA [Sigma](https://arxiv.org/abs/2610.02665) |
| 6.3 Multimodal Understanding | 如何把图像或视频作为条件，让 dLLM 输出文本或代码？ | Google [DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it)、NVIDIA [Nemotron-Labs-Diffusion-VLM](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-VLM-8B) |
| 6.4 Unified Generation | 除了看图写文本，能否用扩散范式同时建模语言生成和视觉生成？ | [MMaDA](https://arxiv.org/abs/2505.15809)、[LLaDA 2.0 Uni](https://huggingface.co/inclusionAI/LLaDA2.0-Uni)、[NLD-Uni 站内笔记](/domains/rl-aigc/opd/nld-uni) |
| [6.5 Structured Generation / SVG](#structured-generation-svg) | 能否利用视觉程序本身的结构进行并行生成和局部修改？ | SVG、HTML 动画、3D 场景代码 → [Code2Video](/research-map/code2video) |

### 6.5 Structured Generation / SVG：回到最初的研究问题 {#structured-generation-svg}

SVG 文件从上到下写成一串代码，但建筑、树和汽车未必需要按这个顺序画。**如果先确定全局布局，哪些对象能并行生成，哪些必须相互参考？**

| 研究方向 | 需要验证的问题 |
| --- | --- |
| Scene-level Generation | 多个对象并行生成时，能否保持布局、遮挡和风格一致？ |
| Structured Masking | 随机遮住 Token，还是按 `path`、对象或 `<g>` 分组遮盖？ |
| Variable-length Generation | 不同对象需要的代码长度不同，怎样动态分配位置？ |
| Local Editing | 轮胎画错后，能否只重写相关代码，保留其他对象？ |
| Render-aware RL | 怎样把渲染结果转成代码生成模型能利用的奖励？ |
| Efficient Generation | 减少 Token 数和去噪步数后，端到端延迟是否真的下降？ |
| Credit Assignment | 怎样把视觉错误定位到对应的代码和生成步骤？ |

这些是候选研究问题，还需要通过文献与实验验证。下一步调研 SVG 时，先看现有模型、训练数据、代码表示与评测基准，再判断 dLLM 相比 AR 的优势究竟在哪里。

[Code2Video 专区](/research-map/code2video) · [实时可交互视频生成地图](/research-map/interactive-video)
