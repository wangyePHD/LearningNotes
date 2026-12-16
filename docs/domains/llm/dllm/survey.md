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

- Bidirectional Transformer
- Block Diffusion
- Encoder-Decoder
- Hybrid AR-Diffusion
- MoE

## 03. Training {#training}

- Training from Scratch
- AR-to-Diffusion
- Noise Schedule
- Training Objective

## 04. Inference {#inference}

- Sampling
- Remasking
- Token Editing
- KV Cache
- Parallel Decoding
- Speculative Decoding

## 05. Post-training {#post-training}

- SFT
- Reinforcement Learning
- Preference Optimization
- Distillation

## 06. Application {#application}

- Reasoning
- Coding
- Multimodal Understanding
- Unified Generation
- Structured Generation / SVG
