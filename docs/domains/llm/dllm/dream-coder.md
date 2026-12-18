---
type: paper
tags: ['LLM', 'Diffusion', 'RL']
status: reading
group: 'Coding dLLM · 逐篇阅读'
summary: 'Dream-Coder 7B: An Open Diffusion Language Model for Code'
prev: false
next: false
---

# 03. Dream-Coder（必读）

*Dream-Coder 7B: An Open Diffusion Language Model for Code*

[阅读 PDF](https://arxiv.org/pdf/2509.01142) · [arXiv](https://arxiv.org/abs/2509.01142) · [返回清单](./coding-reading.md) · [下一篇必读：Stable-DiffCoder →](./stable-diffcoder.md)

## Motivation：为什么不同的编程任务，要使用相同的生成顺序？ {#motivation}

我觉得这篇论文的动机可以用**人类是如何写代码的**来理解。

假设现在让你完成三个不同难度的编程任务。

### 场景一：写一个简单的函数

```python
def add(a, b):
    return a + b
```

你几乎不需要思考整体结构，直接从左到右写完就可以了。

这种情况下，AR 的生成方式非常合理。

### 场景二：实现一个复杂的算法

假设现在让你实现一个 Transformer。

你可能会先搭建整体框架：

```python
class Attention:
    [MASK]

class MLP:
    [MASK]

class TransformerBlock:
    [MASK]

class Transformer:
    [MASK]
```

然后逐个完成内部实现，再根据模块之间的依赖关系进行调整。

你并不一定会从第一行开始，严格按照顺序写到最后一行。

### 场景三：阅读代码并进行推理

假设让你判断一段复杂程序的输出结果。

你可能会：

```text:no-line-numbers
先看输入是什么
       ↓
跳到最后看返回值
       ↓
回到中间分析关键判断条件
       ↓
确定最终答案
       ↓
补充完整的推理过程
```

这又是一种完全不同的生成方式。

---

### 那么问题来了

**人类面对不同的编程任务，会自然地选择不同的解决顺序，而传统 AR 模型的标准解码顺序始终是固定的。**

| 编程任务 | 人类可能采用的方式 | AR 模型 | Diffusion 模型的潜力 |
|---|---|---|---|
| 简单函数补全 | 从左到右 | 从左到右 | 从左到右 |
| 复杂算法实现 | 先搭框架，再填细节 | 从左到右 | 先搭框架，再填细节 |
| 代码理解与推理 | 交错分析关键逻辑 | 从左到右 | 交错生成 |
| 代码重构 | 多个位置协同修改 | 从左到右输出修改结果 | 多位置联合填充 |

这就是 Dream-Coder 希望探索的能力：**Adaptive Any-order Generation（自适应任意顺序生成）。**

它并不是希望模型彻底抛弃 AR，而是希望模型能够根据任务特点，自然地表现出合适的生成顺序。

---

### 它和 DiffuCoder 的区别是什么？

我们可以用三个问题串起目前读过的三篇论文。

| 论文 | 核心研究问题 |
|---|---|
| **[DiffuLLaMA](./diffullama.md)** | 能不能把一个 AR 模型转换成扩散模型？ |
| **[DiffuCoder](./diffucoder.md)** | 转换之后，模型真的摆脱了从左到右的生成习惯吗？ |
| **Dream-Coder** | 模型能否根据不同编程任务，自适应地选择生成顺序，同时获得足够强的代码能力？ |

当然，生成方式再灵活，如果代码正确率不够高，实际价值也非常有限。

因此，Dream-Coder 还有一个同样重要的目标：

**通过更加完善的预训练、SFT 和 RL 方案，缩小扩散模型与先进 AR 代码模型之间的性能差距。**

这两个目标合起来，就是这篇论文的完整研究动机。

## Method {#method}

[回顾公共基础：AR-to-Diffusion 的三个操作](./ar-to-diffusion.md) · [从标准的 1/t 加权去噪看训练代码](./ar-to-diffusion.md#training-step)

### Overview：方法部分重点学习的四个问题 {#method-overview}

1. **[自适应噪声调度（Pre-training）](#cart)**：如何根据上下文调整不同 Token 的训练权重？
2. **Random Truncation & Padding Penalty（SFT & Inference）**：如何减少 Padding 浪费，避免模型过早结束生成？
3. **RL Data Curation（数据筛选）**：如何筛选高质量、难度合适的强化学习数据？
4. **Improved GRPO（强化学习）**：如何通过 Clip-Higher、互补采样、无效样本替换等策略提升 RL 效果？

### ① Context-Adaptive Token-Level Noise Rescheduling {#cart}

**上下文自适应 Token 级噪声重调度，简称 CART。**

📄 [Dream-Coder §3.1，第 3 页](https://arxiv.org/pdf/2509.01142#page=3)

这个方法并不是 Dream-Coder 首次提出的，而是继承自 [Dream 7B §4.2](https://arxiv.org/pdf/2508.15487#page=5)。我专门回看了原始论文，因为 Dream-Coder 没有详细介绍它的具体计算方式。

#### 一、为什么需要这个技术？

还记得我们刚刚学习的[标准 Masked Diffusion Loss](./ar-to-diffusion.md#denoising) 吗？

```python
loss = (ce * mask / t).mean()
```

假设：

```python
t = 0.5
```

随机加噪后得到：

```text:no-line-numbers
位置       1   2   3   4   5   6   7   8   9   10

原始       A   B   C   D   E   F   G   H   I   J

加噪       A   M   C   D   M   M   M   M   I   J
```

按照传统的训练方式，所有被 Mask 的 Token 都使用相同的 Loss 权重：

$$
w(t)=\frac{1}{t}=2
$$

但作者发现一个问题：

**虽然这些 Token 的全局噪声水平相同，但是它们实际拥有的上下文信息量完全不同。**

例如：

```text:no-line-numbers
预测 B：

A  [M]  C  D
    ↑
  左右都有已知信息


预测 F：

D  [M]  [M]  [M]  [M]  I
         ↑
   左右都是 MASK
```

显然，B 周围的可见信息更加丰富，而 F 周围缺少信息。

为什么要给它们相同的噪声权重呢？

---

#### 二、作者怎么解决？

作者希望根据每个 MASK 周围的可见 Token，重新估计它实际面对的噪声水平。

核心直觉：

- 距离越近的可见 Token，提供的信息越多。
- 距离越远的可见 Token，提供的信息越少。
- 周围可见信息越丰富，局部噪声水平越低。

```text:no-line-numbers
     远     近                近     远

     A      B      C    M     E      F      G
     │      │      │    ↑     │      │      │
    小     中      大   目标   大     中      小

              上下文信息贡献
```

作者使用**几何分布（Geometric Distribution）**来描述这种距离衰减。

假设参数 $p=0.5$，举例说明：

| 距离 | 信息贡献 |
|---|---:|
| 1 | 0.5000 |
| 2 | 0.2500 |
| 3 | 0.1250 |
| 4 | 0.0625 |
| 5 | 0.03125 |

距离越远，贡献越小。

---

#### 三、具体如何计算？⭐ {#cart-example}

[Dream 原论文公式（5）](https://arxiv.org/pdf/2508.15487#page=5)：

$$
w(t,x_t,n)=
\frac{1}{2}
\sum_{i=1}^{N}
\mathbf{1}_{x_t^i\neq \mathrm{MASK}}
\operatorname{Geo}(p,|n-i|-1)
$$

不用纠结数学表达式。

它实际上就是：**遍历所有可见 Token，根据它们与当前 MASK 的距离计算贡献，然后累加。** 最后按公式乘以 $1/2$。

继续使用刚才的例子：

```text:no-line-numbers
位置       1   2   3   4   5   6   7   8   9   10

输入       A   M   C   D   M   M   M   M   I   J
```

假设 $p=0.5$。

##### 预测位置 2 的 B

| 可见 Token | 距离 | 贡献 |
|---|---:|---:|
| A | 1 | 0.5 |
| C | 1 | 0.5 |
| D | 2 | 0.25 |
| I | 7 | 0.0078 |
| J | 8 | 0.0039 |

最终：

$$
w_B\approx0.631
$$

##### 预测位置 6 的 F

| 可见 Token | 距离 | 贡献 |
|---|---:|---:|
| A | 5 | 0.03125 |
| C | 3 | 0.125 |
| D | 2 | 0.25 |
| I | 3 | 0.125 |
| J | 4 | 0.0625 |

最终：

$$
w_F\approx0.297
$$

##### 两者对比

| | B | F |
|---|---:|---:|
| 标准 Diffusion 权重 | 2 | 2 |
| CART 权重（示例） | **0.631** | **0.297** |
| 局部上下文 | 丰富 | 稀少 |
| 局部噪声水平 | 低 | 高 |

这里需要特别注意：

**更难预测的 Token 对应更高的局部噪声水平，不代表获得更大的 Loss 权重。** 根据 Dream 原论文的公式，反而是周围可见信息丰富的位置获得更大的权重。

---

#### 四、代码上究竟修改了什么？ {#cart-code}

原来的训练代码：

```python
# 标准 Masked Diffusion
t = 1 - torch.rand(B, 1)

mask = torch.rand(B, L) < t

xt = torch.where(mask, MASK_ID, x0)

logits = model(xt).logits

ce = compute_ce(logits, x0)

loss = (ce * mask / t).mean()
```

现在变成：

```python
# Context-Adaptive Noise Rescheduling
t = 1 - torch.rand(B, 1)

mask = torch.rand(B, L) < t

xt = torch.where(mask, MASK_ID, x0)

logits = model(xt).logits

ce = compute_ce(logits, x0)

# 根据上下文重新计算每个 Token 的权重
weights = compute_cart_weights(mask)

loss = (ce * mask * weights).mean()
```

其中，最核心的函数可以根据 Dream 公式（5）简化实现为：

```python
def compute_cart_weights(mask, p=0.5):

    B, L = mask.shape

    pos = torch.arange(L, device=mask.device)

    # 任意两个位置之间的距离
    dist = (pos[:, None] - pos[None, :]).abs()

    # 几何衰减
    kernel = p * (1 - p) ** (dist.clamp_min(1) - 1)
    kernel.fill_diagonal_(0)

    # 只有未被 Mask 的 Token 提供上下文
    visible = (~mask).float()

    weights = 0.5 * (visible @ kernel.T)

    return weights  # [B, L]
```

这是根据论文公式编写的教学伪代码，省略 Shift、Padding 等细节，$p=0.5$ 是演示参数，并非确认的 Dream-Coder 实际配置。

注意，**这里并没有重新修改随机 Mask 的位置，主要改变的是训练 Loss 的权重。**

---

#### 五、这一节总结

| | 标准 Masked Diffusion | CART |
|---|---|---|
| 随机 Mask | ✅ | ✅ |
| 双向 Attention | ✅ | ✅ |
| Shift Operation（Dream 路线） | ✅ | ✅ |
| 权重粒度 | Sequence-level | Token-level |
| 权重计算 | $1/t$ | 根据周围可见 Token 的距离计算 |
| 权重 Shape | `[B, 1]` | `[B, L]` |

**一句话理解：传统方法认为同一句话中所有被遮盖的 Token 面对相同的噪声水平，而 CART 认为每个 Token 周围的信息丰富程度不同，因此应该分别计算训练权重。**

最后需要说明，Dream-Coder 原文没有单独提供 CART 的消融实验，因此暂时无法判断它具体贡献了多少性能提升。
