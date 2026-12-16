---
type: survey
tags: ['LLM', 'Diffusion']
status: reading
summary: 'Discrete Diffusion / Continuous Diffusion'
---

# dLLM 综述

## 01. Generative Paradigm {#generative-paradigm}

### 从图像扩散出发：什么是语言的噪声？

在 DDPM 里，前向过程给图像逐渐加入高斯噪声，反向过程学习怎样从噪声恢复图像。换成语言，第一步就遇到了问题：**怎么给一个 Token 加噪？**

假设 `Cat` 的 Token ID 是 `2`。加噪得到 `2.37`，词表里没有这个编号。就算四舍五入也不解决问题：编号相邻的两个词，含义未必相近。

于是有两条路线：

- **Discrete Diffusion**：保留离散的 Token，换一种加噪方式。比如把词遮住，或者随机换一个词。
- **Continuous Diffusion**：先把 Token 映射成连续向量，再像处理图像一样加高斯噪声。

### Discrete Diffusion：怎么读转移矩阵？

假设词表里只有 `A`、`B`、`C`。先只看序列中的一个位置。**如果现在是 `A`，加一步噪声后，这个位置会变成什么？**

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

去掉行名和列名，按 `A、B、C` 的顺序保留数字，这就是**状态转移矩阵**：

$$
Q_t=\begin{bmatrix}
0.8 & 0.1 & 0.1 \\
0.1 & 0.8 & 0.1 \\
0.1 & 0.1 & 0.8
\end{bmatrix}.
$$

读一个数就够了：第 2 行、第 3 列的 `0.1` 表示**现在是 `B`，下一步变成 `C` 的概率是 10%**。这里的行和列都是词表里的状态，不是句子里第几个词。

把「现在是 `B`，下一步是 `C`」换成「现在是 $u$，下一步是 $v$」，就得到一般写法：

$$
[Q_t]_{uv}=q(x_t=v\mid x_{t-1}=u).
$$

每行加起来都是 1，因为从一个给定的词出发，下一步总要落在某个状态上。**Masked 和 Uniform 的区别，就在于把每一行的概率分给谁。**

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

记 $\beta_s$ 为第 $s$ 步遮住一个仍可见 Token 的概率，$\bar\alpha_t$ 为从起点到第 $t$ 步一直没被遮住的概率：

$$
\bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s).
$$

于是对原始序列中第 $i$ 个位置（上标 $i$ 是位置，不是幂），只需在两个结果之间抽签：

$$
q(x_t^i=v\mid x_0^i)=
\begin{cases}
\bar\alpha_t & v=x_0^i,\\
1-\bar\alpha_t & v=\text{[MASK]},\\
0 & \text{其他情况}.
\end{cases}
$$

**前向采样伪代码**：下面三段都从原始序列直接采样到时刻 $t$，无需循环执行前 $t$ 步。`a_bar` 表示累计系数，`where` 对每个位置独立选择。

```python
def masked_noise(x0, a_bar):
    keep = rand(x0.shape) < a_bar
    return where(keep, x0, MASK)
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
P(x_t=A\mid x_0=A)=\underbrace{0.7}_{\text{直接保留}}+\underbrace{0.3\times\frac{1}{3}}_{\text{重抽又命中}}=0.8.
$$

现在再把两张表并排看。蓝框都从 `A` 出发，往右读：左图剩下的 20% 只能去 `M`，右图则分给了 `B` 和 `C`。

![两种单步转移矩阵：从 A 出发，Masked 只能保留或遮住，Uniform 可以抽到 A、B、C](./assets/discrete-transition.svg)

**为什么要写成矩阵？** 因为下一步可能是什么词，取决于上一步有哪些可能。矩阵乘法正好把这些路径的概率加在一起。

假设每一步都用右图的同一个矩阵 $Q$。开始时确定是 `A`，所以按 `A、B、C` 排列的概率是 $p_0=[1,0,0]$。第一步读出第一行，得到 $p_1=[0.8,0.1,0.1]$。

第二步要回到 `A`，有三条路：

| 两步路径 | 概率 |
| --- | ---: |
| `A → A → A` | $0.8\times0.8=0.64$ |
| `A → B → A` | $0.1\times0.1=0.01$ |
| `A → C → A` | $0.1\times0.1=0.01$ |

三条路加起来是 **66%**。这正是用 $p_1$ 乘以 $Q$ 的第一列。把三列一起算完，就得到第二步的完整分布：

$$
p_2=p_1Q=
\begin{bmatrix}0.8&0.1&0.1\end{bmatrix}
\begin{bmatrix}
0.8&0.1&0.1\\
0.1&0.8&0.1\\
0.1&0.1&0.8
\end{bmatrix}
=\begin{bmatrix}0.66&0.17&0.17\end{bmatrix}.
$$

这也解释了为什么同样是第一步有 80% 留在 `A`，第二步 Masked 只剩 **64%**，而 Uniform 还有 **66%**：后者允许绕道 `B` 或 `C` 再回来。

对于大小为 $K$ 的普通词表，令 $\beta_s$ 表示每一步的重抽概率。沿用上面的乘积定义，$\bar\alpha_t$ 此时表示**从未触发重抽**的概率，不等于最后看到原词的概率。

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

仍然从 `A` 出发。假设它的二维嵌入是 $z_0=E(A)=(1,0.2)$。固定原词，多次独立加噪，得到的结果会分布在平面上。图中深色点是分布中心，蓝色越深表示越容易采到；三幅图不是同一条样本轨迹。

![同一个 A 的连续加噪分布：左侧为确定的嵌入，中间的分布逐渐扩散，右侧为以原点为中心的标准高斯](./assets/continuous-noise.svg)

以熟悉的 DDPM 参数化为例：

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

反向生成时，模型先在连续空间中去噪，再将结果读回离散 Token。判断三种方法的一个简单办法是看伪代码：Masked 和 Uniform 都用 `where` **二选一**，区别在于备选项；Continuous 则对两个向量做**加权相加**。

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
