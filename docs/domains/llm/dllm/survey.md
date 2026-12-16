---
type: survey
tags: ['LLM', 'Diffusion']
status: reading
summary: 'Discrete Diffusion / Continuous Diffusion'
---

# dLLM 综述

## 01. Generative Paradigm {#generative-paradigm}

**给一个词加噪，究竟是在改变什么？** 假设词表里只有 `A`、`B`、`C`，我们始终观察原本写着 `A` 的位置。

| 路线 | 加噪时做什么？ | 信息完全消失时 | 反向生成的直觉 |
| --- | --- | --- | --- |
| 离散 · Masked | 把 `A` 遮住 | 只剩 `[MASK]` | 填空 |
| 离散 · Uniform | 从词表中重新抽一个词 | `A`、`B`、`C` 等可能 | 辨认并修正错误 |
| 连续 · Continuous | 给 `A` 对应的向量加高斯噪声 | 标准高斯噪声 | 恢复向量，再读出词 |

Token ID 只是编号。给编号 `2` 加噪得到 `2.37`，既不是合法的 Token，也没有自然的语义解释。因此有两种选择：**保留离散表示，改变加噪规则；或者先把 Token 映射到连续空间，再加高斯噪声。**

### Discrete Diffusion：怎么读转移矩阵？

把矩阵当作一张抽签表：**行是现在的词，列是下一步可能抽到的词**。先找到当前词所在的行，再按这一行的概率抽一次。图中的 `M` 代表 `[MASK]`。

![两种单步转移矩阵：蓝框标出从 A 出发的概率，左侧只能留在 A 或进入 M，右侧可抽到 A、B、C](./assets/discrete-transition.svg)

两张表第一行的左上角都是 **80%**。区别在于剩下的 20% 去了哪里：左图全给了 `M`，右图分给了 `B` 和 `C`。

用 $Q_t$ 表示第 $t$ 步的转移矩阵，$u,v$ 表示词表中的状态：

$$
[Q_t]_{uv}=q(x_t=v\mid x_{t-1}=u).
$$

每行概率之和为 1。注意这里给定的是**上一步** $x_{t-1}$，而训练时经常需要从**原始序列** $x_0$ 直接采样 $x_t$。两者的区别可以用下面的遮盖过程看清楚。

#### Masked Diffusion：每一步遮住谁？

假设每一步都遮住 **仍然可见的词中的 20%**。已经被遮住的位置不再变化，所以 `M` 是前向过程的吸收态。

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

回到右图。假设有 70% 的概率直接保留 `A`，另外 30% 的概率从整个词表均匀重抽。重抽时也能抽中 `A`，所以最后看到 `A` 有两条路径：

$$
P(x_t=A\mid x_0=A)=\underbrace{0.7}_{\text{直接保留}}+\underbrace{0.3\times\frac{1}{3}}_{\text{重抽又命中}}=0.8.
$$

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
