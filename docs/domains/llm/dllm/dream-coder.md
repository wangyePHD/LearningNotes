---
type: paper
tags: ['LLM', 'Diffusion', 'RL']
status: done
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
4. **[Improved GRPO（强化学习）](#improved-grpo)**：如何通过 Clip-Higher、互补采样、无效样本替换等策略提升 RL 效果？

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

### ③ RL Data Curation（强化学习数据筛选） {#rl-data-curation}

📄 [Dream-Coder §4.2，第 4 页](https://arxiv.org/pdf/2509.01142#page=4)

完成 SFT 之后，作者开始进行 RLVR（Reinforcement Learning with Verifiable Rewards）。

这一阶段首先面临的问题是：

**什么样的编程题，才是有价值的 RL 训练数据？**

#### 一、数据来源

作者从三个开源数据集中筛选数据：

| 数据集 | 内容 |
|---|---|
| [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) | 代码生成任务 |
| [DeepCoder-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset) | 编程与算法推理任务 |
| [Guru-RL-92K](https://huggingface.co/datasets/LLM360/guru-RL-92k) | 强化学习推理数据 |

经过三轮过滤，最终得到 **17K 条带有单元测试的编程题**。

```text:no-line-numbers
       KodCode + DeepCoder + Guru-RL
                      ↓
             ① Quality Filtering
                  质量过滤
                      ↓
             ② Deduplication
                  语义去重
                      ↓
             ③ Difficulty Calibration
                  难度校准
                      ↓
                17K Prompts
```

---

#### 二、Quality Filtering：质量过滤

只保留至少包含 **5 个单元测试（Unit Tests）** 的编程题。

例如：

```python
def add(a, b):
    return a + b
```

对应测试：

```python
assert add(1, 2) == 3
assert add(0, 0) == 0
assert add(-1, 1) == 0
assert add(-2, -3) == -5
assert add(100, 200) == 300
```

为什么要这样做？

因为 RL 依赖 Reward 判断模型回答的好坏。

如果测试用例过少，错误的程序也可能碰巧通过测试，从而获得错误的正向奖励。

```python
# 示例伪代码
dataset = [
    sample for sample in dataset
    if len(sample["unit_tests"]) >= 5
]
```

**目的：提高 Reward 的可靠性。**

---

#### 三、Deduplication：语义去重

假设数据集中存在以下三道题：

```text:no-line-numbers
Q1：实现一个判断质数的函数。

Q2：编写 Python 程序，判断给定整数是否为素数。

Q3：Write a function to check whether a number is prime.
```

虽然文本不同，但本质上是同一个问题。

作者使用轻量级 Embedding 模型：

**[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)**

将每个 Prompt 转换成向量，再根据语义相似度进行去重。

```python
embeddings = model.encode(prompts)

similarity = cosine_similarity(embeddings)

# 删除语义高度相似的样本
```

论文没有给出具体的相似度阈值。

**目的：减少重复训练，提高数据多样性。**

---

#### 四、Difficulty Calibration：难度校准 ⭐ {#difficulty-calibration}

这是三个步骤里面最值得关注的。

作者使用 **Qwen2.5-Coder-7B-Instruct** 作为难度评估模型。

针对每一道题生成 8 个候选回答，分别执行单元测试。

```text:no-line-numbers
                  Prompt
                     ↓
        Qwen2.5-Coder-7B-Instruct
                     ↓
              采样 8 个回答
                     ↓
           分别执行 Unit Tests
                     ↓
             判断是否保留
```

例如：

| 题目 | 8 次采样结果 | 是否保留 |
|---|---|---|
| Q1 | ✅✅✅✅✅✅✅✅ | ❌ 删除 |
| Q2 | ✅✅✅✅✅✅✅❌ | ✅ 保留 |
| Q3 | ✅✅✅✅❌❌❌❌ | ✅ 保留 |
| Q4 | ✅❌❌❌❌❌❌❌ | ✅ 保留 |
| Q5 | ❌❌❌❌❌❌❌❌ | ✅ 保留 |

**作者只明确过滤了 8 次回答全部正确的简单问题。**

简化代码：

```python
for prompt in dataset:

    responses = model.generate(
        prompt,
        num_return_sequences=8
    )

    rewards = [
        run_tests(response)
        for response in responses
    ]

    if all(r == 1 for r in rewards):
        continue

    filtered_dataset.append(prompt)
```

##### 为什么要过滤太简单的题目？

还记得之前学习的 GRPO Advantage 吗？

假设一组回答全部正确：

```text:no-line-numbers
Reward       [1, 1, 1, 1, 1, 1, 1, 1]

Advantage    [0, 0, 0, 0, 0, 0, 0, 0]
```

没有组内奖励差异，就无法提供有效的相对策略优化信号。

而如果是：

```text:no-line-numbers
Reward       [1, 1, 1, 1, 0, 0, 0, 0]

Advantage    [+1,+1,+1,+1,-1,-1,-1,-1]
```

模型就能够区分哪些回答应该强化，哪些回答应该抑制。

##### 那为什么不把全部错误的题目也过滤掉？

全部错误同样可能产生零 Advantage。

但这里需要注意，**负责筛选数据的是 Qwen2.5-Coder，而真正接受 RL 训练的是 Dream-Coder。**

两个模型的能力和探索空间并不完全相同。

论文没有明确解释保留全部错误样本的原因，因此不能确定这是作者的具体考虑。

---

#### 五、和 DiffuCoder 对比

| | DiffuCoder | Dream-Coder |
|---|---|---|
| 原始数据 | AceCoder-87K | 三个开源数据集 |
| 最终数据量 | 21K | 17K |
| 单元测试数量过滤 | 未明确报告 | 至少 5 个 |
| 语义去重 | 未明确报告 | MiniLM |
| 难度筛选 | 低平均通过率、高方差 | 删除 8/8 全对的题目 |

两者都非常重视 RL 数据的难度，而不只是数据数量。

不过 Dream-Coder 还在**实际 RL 训练过程中**设计了一个机制，继续处理零 Advantage 的无效样本。

这就是下一节要讲的 **Informative Substitution（有效样本替换）**。

它和这里的 Difficulty Calibration 有一个重要区别：

- **Difficulty Calibration**：训练之前，离线筛选数据。
- **Informative Substitution**：训练过程中，根据当前模型的实际 Rollout 结果调整训练样本。

### ④ Improved GRPO Training Recipe {#improved-grpo}

📄 [Dream-Coder §4.2，第 4–5 页](https://arxiv.org/pdf/2509.01142#page=5)

Dream-Coder 并没有重新设计一个 RL 算法，而是在已有 GRPO 的基础上，结合 DAPO、DiffuCoder 等工作，引入了几项训练策略。

| 技术 | 核心目的 |
|---|---|
| No Entropy/KL Loss | 减少额外约束，鼓励探索 |
| Clip-Higher | 允许更积极地强化高奖励行为 |
| Coupled Sampling | 改善 Token Log Prob 估计 |
| Informative Substitution | 提高有效训练样本占比 |
| Fast-dLLM | 加速 Rollout |

我们逐个来看。

---

#### 一、No Entropy/KL Loss

传统 GRPO 的训练目标通常可以写成：

```python
loss = policy_loss + beta * kl_loss
```

有些实现还会增加 Entropy Bonus。

而 Dream-Coder 直接去掉了 Entropy 和 KL 正则项。

```python
loss = policy_loss
```

##### 为什么？

KL Loss 的作用是限制当前模型不要偏离 Reference Policy 太远。

但是这种限制也可能阻碍模型探索新的解决方案。

```text:no-line-numbers
传统 GRPO：

Old Policy  ──────→ Ratio / Clip
Current Policy ───→ Policy Loss
Reference Policy ─→ KL Loss


Dream-Coder：

Old Policy  ──────→ Ratio / Clip
Current Policy ───→ Policy Loss
```

去掉 KL 后，还可以省去专门用于计算该项的 Reference Model Forward。

**注意：去掉 Reference Policy，不代表去掉 Old Policy。** Old Policy 仍然用于计算 Ratio。

---

#### 二、Clip-Higher ⭐ {#clip-higher}

这个技术来自 [DAPO](https://arxiv.org/abs/2503.14476)。

##### 2.1 原始 GRPO

假设原来的 Clip 参数为：

$$
\epsilon=0.2
$$

那么 Ratio 的裁剪区间为：

$$
[0.8,\ 1.2]
$$

```python
clipped_ratio = torch.clamp(
    ratio,
    0.8,
    1.2
)
```

##### 2.2 Dream-Coder 的修改

作者采用非对称裁剪：

$$
\epsilon_{low}=0.2
$$

$$
\epsilon_{high}=0.28
$$

因此：

```python
clipped_ratio = torch.clamp(
    ratio,
    0.8,
    1.28
)
```

```text:no-line-numbers
原始 GRPO：

       0.8         1.0         1.2
        ├───────────┼───────────┤


Clip-Higher：

       0.8         1.0         1.2   1.28
        ├───────────┼───────────┼─────┤
                                └─────┘
                               放宽上界
```

##### 2.3 为什么要放宽上界？

假设某个 Token 对应正 Advantage，并且：

```text:no-line-numbers
Old Probability = 0.10
New Probability = 0.125
```

那么：

$$
Ratio=\frac{0.125}{0.10}=1.25
$$

| | 原始 GRPO | Clip-Higher |
|---|---:|---:|
| Ratio | 1.25 | 1.25 |
| Clip 上界 | 1.20 | 1.28 |
| 是否触发上界裁剪 | ✅ | ❌ |
| 能否继续从该策略项获得正向强化 | 否 | 是 |

**原始 GRPO 已经停止鼓励这个 Token 继续提高概率，而 Clip-Higher 仍然允许它继续学习。**

这有助于模型更加积极地探索并强化原本概率较低、但能够带来高奖励的行为。

---

#### 三、Coupled Sampling

这部分我们已经在 DiffuCoder 中深入学习过，直接回顾即可。

```text:no-line-numbers
原始回答      A B C D E

Partial       A M M D E
Complement    M B C M M
```

通过互补 Mask，保证每个 Token 在这一对样本中都恰好参与一次预测。

然后用于估计新旧策略的 Log Probability。

[回顾：DiffuCoder 的 Coupled Sampling 与新旧策略对齐](./diffucoder.md#policy-mask-alignment)

需要注意，Dream-Coder 原文明确说明使用互补采样，但没有在这一节详细说明是否完全沿用了 DiffuCoder 的三份 Mask 评分配置。

---

#### 四、Informative Substitution（有效样本替换）⭐⭐⭐ {#informative-substitution}

我认为这是这一节最值得关注的训练技巧。

##### 4.1 问题：GRPO 中存在大量无效训练样本

假设当前 Batch 包含四道题，每道题生成四个回答。

```text:no-line-numbers
Prompt 1    ✅  ✅  ✅  ✅

Prompt 2    ❌  ❌  ❌  ❌

Prompt 3    ✅  ❌  ✅  ❌

Prompt 4    ✅  ✅  ❌  ✅
```

计算组内 Advantage（示意）：

| Prompt | Rewards | Advantages |
|---|---|---|
| P1 | 1, 1, 1, 1 | 0, 0, 0, 0 |
| P2 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| P3 | 1, 0, 1, 0 | +1, −1, +1, −1 |
| P4 | 1, 1, 0, 1 | +0.58, +0.58, −1.73, +0.58 |

发现问题了吗？

P1 和 P2 的所有回答，Advantage 全部为零。

```python
policy_loss = -ratio * advantage
```

当 Advantage 为零时，这些样本无法提供策略梯度信号。

但是如果不提前处理，依然可能消耗 Forward、Backward 的计算资源。

本例中，16 个回答有 8 个是无效的。

##### 4.2 作者怎么解决？

直接将 Batch 中零 Advantage 的样本，替换为其他具有较高 Advantage 的样本副本。

```text:no-line-numbers
替换前：

Sample 1     Advantage =  0
Sample 2     Advantage =  0
Sample 3     Advantage = +1
Sample 4     Advantage = -1
Sample 5     Advantage =  0
Sample 6     Advantage = +1
```

```text:no-line-numbers
替换后（示意）：

Sample 1     Advantage = +1  ← 复制 Sample 3
Sample 2     Advantage = +1  ← 复制 Sample 6
Sample 3     Advantage = +1
Sample 4     Advantage = -1
Sample 5     Advantage = +1  ← 复制 Sample 3
Sample 6     Advantage = +1
```

简化伪代码：

```python
# 找到零 Advantage 样本
invalid = advantages == 0

# 找到高 Advantage 样本
candidates = torch.where(advantages > 0)[0]

# 从有效样本中采样并替换
if len(candidates) > 0:
    indices = random_sample(
        candidates,
        num=invalid.sum(),
        replacement=True
    )

    batch[invalid] = batch[indices]
```

这里需要复制完整的训练样本，包括对应的 Prompt、Response、Advantage 及相关评分信息，而不是只修改 Advantage 数值。

论文没有公开这一操作的详细筛选阈值和替换比例，以上为原理示意。

##### 4.3 和上一篇的 Difficulty Calibration 有什么区别？

| | [Difficulty Calibration](#difficulty-calibration) | Informative Substitution |
|---|---|---|
| 执行时间 | RL 训练之前 | RL 训练过程中 |
| 依据 | 其他模型的测试表现 | 当前 Rollout 的 Advantage |
| 操作对象 | 原始数据集 | 当前训练 Batch |
| 处理方式 | 删除过于简单的题目 | 替换零 Advantage 样本 |
| 是否需要重新 Rollout | 离线采样评估 | 不需要 |

两者配合使用，尽可能提高有效训练数据的比例。

当然，重复高 Advantage 样本也会改变训练样本的权重分布，并不等同于获得了新的独立训练数据。

---

#### 五、Fast-dLLM：Rollout 加速

作者在 RL 训练中还使用了 [Fast-dLLM](https://arxiv.org/abs/2505.22618) 加速扩散解码。

主要涉及：

- KV Cache 复用。
- 基于置信度的并行解码。

它主要优化的是 Rollout 阶段，而不是 GRPO Loss。

```text:no-line-numbers
Rollout                 ← Fast-dLLM
    ↓
Reward
    ↓
Advantage
    ↓
Batch Processing        ← Informative Substitution
    ↓
Log Prob Estimation     ← Coupled Sampling
    ↓
GRPO Loss               ← Clip-Higher / No KL
    ↓
Parameter Update
```

这张图就把 Dream-Coder 所有的 RL 改进串起来了。

---

#### 六、和 DiffuCoder 的 RL 方案对比

| 技术 | DiffuCoder | Dream-Coder |
|---|---|---|
| RL 数据量 | 21K | 17K |
| Coupled Sampling | ✅ | ✅ |
| KL 系数 | 0.01 | 0 |
| Clip 下界 | 0.5 | 0.8 |
| Clip 上界 | 1.5 | 1.28 |
| 非对称裁剪 | ❌ | ✅ |
| Informative Substitution | 未报告 | ✅ |
| Fast-dLLM 加速 | 未报告 | ✅ |
| HumanEval 最终成绩 | 73.2 | **82.9** |

注意，Clip-Higher 是相对于常见的对称裁剪区间 `[0.8, 1.2]` 而言，并不是说 Dream-Coder 的 Clip 上界比 DiffuCoder 更大。

**Dream-Coder 的 RL 部分并没有提出一个全新的算法，而是集成了多个已有工作的有效训练策略。**

至此，Dream-Coder 方法部分的四个技术点就全部学习完了。

## Dream-Coder · 第五章 Experiments {#experiments}

这一章我们重点看三个问题：

1. 322B Tokens 的扩散预训练，到底带来了多少收益？
2. 为什么 Dream-Coder 经过后训练，比 DiffuCoder 强这么多？
3. 模型是否真的具备自适应生成顺序的能力？

其中第二个问题，是我们[第一阶段开始阅读之前](./coding-reading.md#phase-01-overview)就留下的疑问。

---

### 一、Base Model 性能对比 {#base-models}

📄 [原论文 Table 1，第 6 页](https://arxiv.org/pdf/2509.01142#page=6)

首先比较尚未经过 SFT 和 RL 的基础模型。

#### 1.1 代码生成能力

| Benchmark | Qwen2.5-Coder | DiffuCoder | Dream-Coder |
|---|---:|---:|---:|
| HumanEval | 61.6 | **67.1** | 66.5 |
| HumanEval+ | 53.0 | **60.4** | **60.4** |
| MBPP | **75.9** | 74.2 | **75.9** |
| MBPP+ | **62.9** | 60.9 | 61.6 |
| BigCodeBench Full | **45.8** | 40.2 | 38.5 |
| BigCodeBench Hard | **16.2** | 12.8 | 14.2 |
| **Average** | 52.6 | 52.6 | **52.9** |

三个模型的代码能力几乎处于同一水平。

但是我们回顾一下预训练配置：

| | DiffuCoder | Dream-Coder |
|---|---|---|
| 初始化 | Qwen2.5-Coder-7B | Qwen2.5-Coder-7B |
| 扩散预训练量 | 130B | 322B |
| 自适应噪声调度 | 未明确采用 | CART |
| Coding Average | 52.6 | 52.9 |

Dream-Coder 使用了约 **2.5 倍的扩散预训练数据量**，但是代码 Benchmark 平均分只高出了 0.3 个百分点。

那么多出来的数据白训练了吗？

我们再看看其他能力。

#### 1.2 通用语言理解能力

📄 [Table 2](https://arxiv.org/pdf/2509.01142#page=6)

| Benchmark | Qwen2.5-Coder | DiffuCoder | Dream-Coder |
|---|---:|---:|---:|
| MMLU | **68.1** | 57.3 | 65.6 |
| ARC-C | 48.6 | 48.0 | **53.8** |
| HellaSwag | **75.6** | 60.1 | 67.3 |
| WinoGrande | **72.3** | 60.5 | 66.2 |
| PIQA | **79.6** | 68.9 | 73.3 |
| RACE | 37.8 | 40.2 | **43.4** |
| **Average** | **63.7** | 55.8 | 61.6 |

Dream-Coder 相比 DiffuCoder 提升了 **5.8 个百分点**。

#### 1.3 数学与科学推理能力

📄 [Table 3](https://arxiv.org/pdf/2509.01142#page=6)

| Benchmark | Qwen2.5-Coder | DiffuCoder | Dream-Coder |
|---|---:|---:|---:|
| GSM8K | **84.2** | 51.8 | 71.1 |
| MATH | **43.5** | 17.3 | 33.7 |
| GPQA | **35.9** | 25.7 | 32.4 |
| **Average** | **54.5** | 31.6 | 45.7 |

这次差距更加明显。

Dream-Coder 相比 DiffuCoder 提升了 **14.1 个百分点**。

#### 1.4 第一个重要发现 ⭐

| 能力 | DiffuCoder | Dream-Coder | 提升 |
|---|---:|---:|---:|
| 代码生成 | 52.6 | 52.9 | +0.3 |
| 通用语言理解 | 55.8 | 61.6 | +5.8 |
| 数学与科学推理 | 31.6 | 45.7 | **+14.1** |

**虽然两个 Base Model 在代码生成 Benchmark 上表现接近，但是它们的综合基础能力并不相同。**

还记得我们阅读 [DiffuLLaMA](./diffullama.md#ar-comparison) 时讨论的能力损失问题吗？

```text:no-line-numbers
                 Qwen2.5-Coder
                       │
            ┌──────────┴──────────┐
            ▼                     ▼
        DiffuCoder            Dream-Coder
            │                     │
       代码能力保留            代码能力保留
       通用能力下降            通用能力下降较少
       数学能力明显下降         数学能力下降较少
```

**我的理解：** Dream-Coder 在转换过程中更好地保留了原始 AR 模型的综合能力，这可能为后续 SFT 和 RL 提供了更好的基础。

但论文没有严格控制预训练数据量、数据配比和 CART 等变量，因此不能确定是哪一个因素带来的收益。

---

### 二、Instruct Model 性能对比 ⭐⭐⭐ {#instruct-models}

接下来进入我们最关心的实验。

📄 [原论文 Table 4、Table 5，第 7 页](https://arxiv.org/pdf/2509.01142#page=7)

#### 2.1 后训练后的代码生成能力

| Benchmark | Qwen2.5-Coder-Instruct | DiffuCoder + RL | Dream-Coder-Instruct |
|---|---:|---:|---:|
| HumanEval | **88.4** | 73.2 | 82.9 |
| MBPP | **83.5** | 78.6 | 79.6 |
| EvalPlus | **77.9** | 67.9 | 73.1 |
| BigCodeBench Full | **41.0** | 37.5 | 37.1 |
| BigCodeBench Hard | **18.2** | 10.8 | 17.6 |

Dream-Coder 在五项指标中的四项超过了 DiffuCoder，并且进一步缩小了与原始 AR Instruct 模型的差距。

#### 2.2 更具挑战性的代码任务：LiveCodeBench

LiveCodeBench 包含具有时间划分的编程竞赛题，更适合观察模型解决新算法问题的能力。

本次评测使用 2024.10—2025.05 的题目。

| 模型 | Full | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| Claude 3 Haiku | 21.2 | 63.8 | 12.6 | 3.7 |
| Mercury Coder Small | **22.9** | **69.0** | **15.2** | 2.6 |
| OpenCoder-8B | 10.6 | 34.4 | 5.1 | 1.2 |
| Qwen2.5-Coder-7B | 19.3 | 62.7 | 7.4 | 3.4 |
| Seed-Coder-8B | 20.9 | 62.3 | 15.1 | 1.9 |
| DiffuCoder-7B | 10.3 | 35.7 | 2.9 | 1.3 |
| **Dream-Coder-7B** | **21.4** | **64.3** | **12.4** | **3.9** |

这里比较的都是后训练版本。

看一下性能差距：

```text:no-line-numbers
LiveCodeBench Pass@1

DiffuCoder       ██████████               10.3

Qwen2.5-Coder    ███████████████████      19.3

Seed-Coder       █████████████████████    20.9

Dream-Coder      █████████████████████    21.4

Mercury Coder    ███████████████████████  22.9
```

Dream-Coder 在这个任务上：

- 相比 DiffuCoder 提升 11.1 个百分点。
- 相比 Qwen2.5-Coder-Instruct 提升 2.1 个百分点。
- 已经接近商业扩散代码模型 Mercury Coder Small。

这也是为什么作者在 Abstract 中重点强调 LiveCodeBench 的成绩。

---

### 三、为什么 Dream-Coder 比 DiffuCoder 强这么多？ {#post-training-gap}

终于可以回答我们最初留下的问题了。

#### 3.1 分别观察每个训练阶段

原论文 Figure 2 展示了 Dream-Coder 在 SFT 和 RL 阶段的性能变化。

📄 [Figure 2，第 5 页](https://arxiv.org/pdf/2509.01142#page=5)

![Dream-Coder Figure 2：红柱是 SFT 模型，蓝柱是进一步做完 RL 的 Instruct 模型。第一组是 HumanEval。](./assets/dream-coder-fig2.png)

结合之前 DiffuCoder 的实验结果，我们可以整理出：

| HumanEval | DiffuCoder | Dream-Coder |
|---|---:|---:|
| 原始 AR Base | 61.6 | 61.6 |
| Diffusion Base | 67.1 | 66.5 |
| SFT | 72.0 | 约 79 |
| RL | 73.2 | 82.9 |

*Dream-Coder SFT 成绩根据 Figure 2 近似读取。*

```text:no-line-numbers
              DiffuCoder          Dream-Coder

AR Base          61.6                 61.6
                   ↓                    ↓
Diffusion Base   67.1                 66.5
                   ↓                    ↓
SFT              72.0                 ~79
                   ↓                    ↓
RL               73.2                 82.9
```

发现了吗？

**两个模型的大部分 HumanEval 性能差距，在 SFT 阶段就已经产生了，而不是全部来自 RL。**

#### 3.2 SFT 阶段有什么区别？

| | DiffuCoder | Dream-Coder |
|---|---|---|
| Dataset | OpenCoder SFT | Ling-Coder-SFT |
| 样本数量 | 436K | **5M** |
| Random Truncation | 未采用该方案 | ✅ |
| Padding Penalty（推理） | 未报告 | ✅ |
| HumanEval 增益 | +4.9 | 约 +12.5 |

Dream-Coder 使用的 SFT 样本数量约为 DiffuCoder 的 **11.5 倍**。

同时还优化了 Padding 相关的训练和推理策略。

#### 3.3 RL 阶段有什么区别？

| | DiffuCoder | Dream-Coder |
|---|---|---|
| RL 数据 | 21K | 17K |
| Coupled Sampling | ✅ | ✅ |
| KL Loss | 使用 | 移除 |
| Clip-Higher | 未采用 | ✅ |
| Informative Substitution | 未报告 | ✅ |
| HumanEval 增益 | +1.2 | 约 +3.9 |

Dream-Coder 虽然使用了更少的 RL 数据，但是训练策略更加丰富。

#### 3.4 我的判断

Dream-Coder 最终取得更好的成绩，可能与三个因素共同有关：

```text:no-line-numbers
① 更好的综合基础能力
          +
② 更大规模的 SFT 数据与 Padding 优化
          +
③ 更完善的 RL Training Recipe
          ↓
   更强的 Dream-Coder-Instruct
```

**但是论文没有提供充分的逐项消融实验，因此我们只能判断性能差距主要出现在哪个阶段，不能确定每项技术分别贡献了多少。**

这一点是我认为这篇论文在实验设计上的不足。

---

### 四、Generation Patterns：自适应生成模式 {#generation-patterns}

📄 [Section 5.4，Figure 3，第 7–8 页](https://arxiv.org/pdf/2509.01142#page=8)

还记得我们在 [Motivation](#motivation) 中提出的问题吗？

> 人类面对不同编程任务时，会自然地采用不同的解决顺序。那么扩散模型能否也做到这一点？

作者通过真实的生成轨迹进行了可视化。

![Dream-Coder Figure 3：左侧是 LiveCodeBench 的框架优先生成，右上是 BigCodeBench 的顺序补全，右下是 CRUXEval 的交错推理](./assets/dream-coder-fig3.png)

**读图方式：颜色越浅，生成越早；颜色越深，生成越晚。**

#### 4.1 Sketch-First Scaffolding（先搭框架）

对应 Figure 3(a)，LiveCodeBench。

仔细观察左边的代码。

可以发现不同函数之间的颜色并不是严格从上到下逐渐变深的。

模型可能先确定：

- 函数定义。
- 变量声明。
- 控制流结构。
- 主函数框架。

之后再填充具体实现。

```python
def solve():
    [MASK]

def process():
    [MASK]

def main():
    [MASK]
```

这种方式适用于需要完整程序结构的复杂算法任务。

#### 4.2 Left-to-Right Completion（顺序补全）

对应 Figure 3(b)，BigCodeBench。

对于相对简单的函数补全，模型的生成顺序整体更加接近 AR。

```text:no-line-numbers
def → function → ( → x → ) → : → return → ...
```

说明模型并不需要在所有任务上都刻意追求非自回归生成。

#### 4.3 Interleaved Reasoning（交错推理）

对应 Figure 3(c)，CRUXEval。

在代码理解任务中，模型可能先生成部分关键推理结果，再回头补充中间的逻辑描述。

```text:no-line-numbers
中间推理步骤1    较早生成
中间推理步骤2    较晚生成
关键逻辑判断     较早生成
辅助解释         较晚生成
最终答案         较早生成
```

生成过程并不严格遵循最终文本的排列顺序。

---

#### 4.4 这些行为是人为设计的吗？

不是。

作者明确指出：

> Importantly, these patterns are not pre-programmed but emerge naturally from the diffusion training process.

作者没有显式设计一个 Router：

```python
if task == "complex_algorithm":
    sketch_first_generation()

elif task == "simple_completion":
    autoregressive_generation()
```

而是认为这些行为在扩散训练过程中自然涌现。

不过，我认为这里需要区分三个层次：

| 结论 | 实验证据 |
|---|---|
| 模型确实存在不同的 Token 生成顺序 | ✅ 可视化支持 |
| 不同任务可能呈现不同生成模式 | ✅ 样例支持 |
| 模型真正理解任务复杂度并主动选择最优生成策略 | 尚未充分证明 |

相比上一篇 DiffuCoder 提出的 [Local / Global AR-ness 定量指标](./diffucoder.md#ar-ness)，这篇论文对生成行为的研究主要停留在定性分析层面。

---

### 五、Dream-Coder 全文总结 {#summary}

我认为这篇论文最值得记住的是以下几个技术点。

| 技术 | 核心思想 |
|---|---|
| CART | 根据每个 Token 周围的上下文信息调整训练权重 |
| Random Truncation | 减少 SFT 阶段的 Padding 浪费 |
| Padding Penalty | 推理时抑制过早生成 PAD |
| Difficulty Calibration | 离线过滤过于简单的 RL 题目 |
| Informative Substitution | 在线替换零 Advantage 样本 |
| Improved GRPO Recipe | 结合多种策略改善 RL 训练 |
| Adaptive Generation | 不同任务呈现不同的生成顺序 |

如果让我用一句话评价这篇论文：

**Dream-Coder 的主要价值不在于提出了一个全新的扩散算法，而在于展示了如何通过更加系统的训练配方，将一个 AR 代码模型转换为具有较强竞争力的扩散代码模型。**

---

### 六、第一阶段三篇论文的研究脉络 {#phase-01-summary}

现在回头看，我们已经读完了第一阶段的三篇工作。

| 论文 | 核心研究问题 | 最重要的收获 |
|---|---|---|
| [DiffuLLaMA](./diffullama.md) | 如何将 AR 转换为 Diffusion？ | Attention Adaptation + Shift Operation |
| [DiffuCoder](./diffucoder.md) | 扩散模型究竟是如何生成代码的？ | AR-ness + Entropy Sink + Coupled-GRPO |
| Dream-Coder | 如何构建一个高性能的 Coding dLLM？ | 完整的 Pre-training、SFT、RL Recipe |

```text:no-line-numbers
DiffuLLaMA
解决模型转换的可行性
          ↓
DiffuCoder
理解生成机制，设计后训练算法
          ↓
Dream-Coder
完善整个训练体系，提升最终能力
```

**至此，第一阶段的三篇论文就可以正式结束了。**
