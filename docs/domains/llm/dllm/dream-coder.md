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
2. **[Random Truncation & Padding Penalty（SFT & Inference）](#padding)**：如何减少 Padding 浪费，避免模型过早结束生成？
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

### ② Random Truncation & Padding Penalty {#padding}

📄 [Dream-Coder §4.1，第 4 页](https://arxiv.org/pdf/2509.01142#page=4)

这一节正式进入 SFT 阶段。作者使用了 **500 万条 Ling-Coder-SFT 指令数据**。

训练过程中，作者发现了两个问题：

- 大量 Padding Token 导致训练效率低下。
- 模型倾向于过早生成 Padding Token，导致回答提前结束。

因此提出了两个解决方案。

#### 一、为什么扩散语言模型会有 Padding 问题？

首先理解 AR 和 Diffusion 在生成长度上的区别。

##### AR 模型

```text:no-line-numbers
Prompt → A → B → C → D → EOS
```

生成 EOS 就结束了，回答长度可以自然变化。

##### Masked Diffusion 模型

通常需要提前指定生成序列的长度。

假设预设生成长度为 10，但实际回答只需要 4 个 Token：

```text:no-line-numbers
初始状态    M M M M M M M M M M

最终结果    A B C D P P P P P P
```

其中 `P` 表示 `[PAD]`。

在 Dream-Coder 的方案中，模型需要学习哪些位置应该生成有效内容，哪些位置应该生成 PAD。

**换句话说，模型不仅要学习生成什么，还要学习回答应该在哪里结束。**

这就带来了下面两个问题。

---

#### 二、Random Truncation（随机截断） {#random-truncation}

##### 2.1 问题：Padding 太多

假设当前 Batch 有四个回答，长度分别为：

```text:no-line-numbers
Response 1：3 Tokens
Response 2：5 Tokens
Response 3：8 Tokens
Response 4：10 Tokens
```

如果全部补齐到最长回答：

```text:no-line-numbers
Sample 1    A B C P P P P P P P
Sample 2    A B C D E P P P P P
Sample 3    A B C D E F G H P P
Sample 4    A B C D E F G H I J
```

统计一下：

| | Token 数量 |
|---|---:|
| 总 Token | 40 |
| 有效 Token | 26 |
| Padding Token | 14 |
| Padding 占比 | 35% |

不仅浪费计算资源，而且在本文的训练方式中，过多的 Padding 还会贡献大量 Loss。

模型可能花费大量精力学习如何预测 `[PAD]`。

##### 2.2 作者怎么解决？

![Dream-Coder Figure 1(a)：左边是原始样本，右边是随机截断并补齐后的 Batch，虚线表示截断位置](./assets/dream-coder-fig1a.png)

*Figure 1(a)：蓝色 P 表示 Prompt，灰色 R 表示 Response，白色表示 Padding。下方的字母示例只展示回答部分，用 P 表示 Padding。*

作者的方法非常简单：

**从当前 Batch 中随机选择一个样本，以它的回答长度作为整个 Batch 的截断长度。**

假设随机选中了 Sample 2，长度为 5。

```text:no-line-numbers
截断前：

Sample 1    A B C P P │ P P P P P
Sample 2    A B C D E │ P P P P P
Sample 3    A B C D E │ F G H P P
Sample 4    A B C D E │ F G H I J
                      ↑
                   截断位置
```

截断后：

```text:no-line-numbers
Sample 1    A B C P P
Sample 2    A B C D E
Sample 3    A B C D E
Sample 4    A B C D E
```

| | 截断前 | 截断后 |
|---|---:|---:|
| 总 Token | 40 | 20 |
| 有效 Token | 26 | 18 |
| Padding Token | 14 | 2 |
| 有效 Token 占比 | 65% | **90%** |

虽然部分较长回答被截断了，但是有效 Token 占比明显提高。

##### 简化代码

```python
# 当前 Batch 的真实回答长度
lengths = [3, 5, 8, 10]

# 随机选择一个截断长度
cutoff = random.choice(lengths)

# 对回答部分进行截断
responses = responses[:, :cutoff]
```

**为什么是随机截断，而不是始终选择最短的？**

直观理解是，如果始终选择最短回答，长回答后面的内容就很难得到训练。随机选择则可以在不同 Batch 中保留不同长度的监督信息。

这是对该设计的直观解释。

---

#### 三、Padding Penalty（填充惩罚） {#padding-penalty}

Random Truncation 解决的是训练阶段的问题。

Padding Penalty 解决的是**推理阶段的问题**。

##### 3.1 问题：模型过早生成 PAD

假设模型需要生成：

```python
def add(a, b):
    return a + b
```

正常的去噪过程应该逐渐恢复代码。

但是作者发现，在较高的 Sampling Temperature 下，模型容易过早预测 `[PAD]`。

```text:no-line-numbers
Step 0    M M M M M M M M M M
Step 1    A M M M M M P P P P
Step 2    A B M M P P P P P P
Step 3    A B C P P P P P P P
```

本来需要生成 6 个有效 Token，结果只生成了 3 个。

这就可能导致代码不完整。

更重要的是，还记得 [DiffuCoder 第四章](./diffucoder.md#generation-diversity)的结论吗？

**提高 Temperature 有助于增加生成多样性，为 RL 提供更丰富的探索空间。**

但是如果提高 Temperature 又导致大量提前结束的回答，就会影响生成质量。

##### 3.2 作者怎么解决？

直接降低 `[PAD]` Token 的 Logits。

假设某个位置的预测结果为：

| Token | 原始 Logits | 惩罚后 Logits（示意） |
|---|---:|---:|
| `return` | 5.0 | 5.0 |
| `if` | 3.0 | 3.0 |
| `for` | 2.0 | 2.0 |
| `[PAD]` | **6.0** | **1.0** |

这样模型就不容易过早选择 PAD。

但作者并不是在整个生成过程中始终施加相同的惩罚。

而是采用 **Gradually Decaying Penalty（逐渐衰减的惩罚）**。

```text:no-line-numbers
Penalty
   ↑
   │███
   │██████
   │█████████
   │████████████
   │███████████████
   └────────────────→ Decoding Steps
      前期       后期

     强惩罚      弱惩罚
```

- 去噪前期：优先生成有效内容，抑制 PAD。
- 去噪后期：逐渐允许模型确定生成长度。

##### 简化伪代码

```python
for step in range(num_steps):

    logits = model(xt).logits

    # 随去噪过程逐渐减弱惩罚
    progress = step / max(num_steps - 1, 1)

    penalty = initial_penalty * (1 - progress)

    logits[..., PAD_ID] -= penalty

    xt = denoise_step(logits, xt)
```

这里采用线性衰减进行示意，论文正文没有明确给出具体的衰减公式。

---

#### 四、实验效果如何？ {#padding-results}

📄 [Figure 1(b)，第 4 页](https://arxiv.org/pdf/2509.01142#page=4)

作者比较了不同 Temperature 和 Padding Penalty 下的 Pass@K。

![Dream-Coder Figure 1(b)：低温下蓝线和黄线接近，高温加入惩罚后绿线明显高于红线](./assets/dream-coder-fig1b.png)

根据原图近似读数：

| Temperature | Padding Penalty | Pass@1 | Pass@5 |
|---|---|---:|---:|
| 0.1 | 不使用 | 77% | 77% |
| 0.1 | 使用 | 78% | 78% |
| 1.0 | 不使用 | 51% | 62% |
| 1.0 | 使用 | **71%** | **85%** |

可以发现：

- 低温度下，Padding Penalty 的收益很小。
- 高温度下，Padding Penalty 的收益非常明显。
- Temperature = 1.0 时，Pass@5 提升了约 **23 个百分点**。

这说明 Padding Penalty 对高温采样下的生成稳定性尤其重要。

---

#### 五、这一节总结

| | Random Truncation | Padding Penalty |
|---|---|---|
| 使用阶段 | SFT 训练 | Inference 推理 |
| 修改对象 | 输入序列长度 | PAD Token 的 Logits |
| 解决问题 | Padding 过多 | 过早生成 Padding |
| 核心方法 | 随机选择 Batch 内的截断长度 | 逐渐衰减 PAD 惩罚 |
| 主要收益 | 提高有效 Token 占比 | 稳定生成长度和质量 |

**一句话理解：训练时少让模型学习无意义的 Padding，推理时别让模型太早决定结束生成。**

这两个方法都没有涉及复杂的网络结构或数学设计，但却直接解决了扩散语言模型在变长文本生成中的实际问题。
