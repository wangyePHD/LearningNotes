---
type: paper
tags: ['LLM', 'Diffusion']
status: reading
group: 'Coding dLLM · 逐篇阅读'
summary: 'Stable-DiffCoder: Pushing the Frontier of Code Diffusion Large Language Model'
prev: false
next: false
---

# 04. Stable-DiffCoder（必读）

*Stable-DiffCoder: Pushing the Frontier of Code Diffusion Large Language Model*

[阅读 PDF](https://arxiv.org/pdf/2601.15892) · [arXiv](https://arxiv.org/abs/2601.15892) · [返回清单](./coding-reading.md) · [下一篇必读：SC-dLLM →](./sc-dllm.md)

## Stable-DiffCoder · ① Motivation {#motivation}

📄 [原论文 Introduction，第 2 页](https://arxiv.org/pdf/2601.15892#page=2)

这篇论文的研究动机，其实可以从一个非常简单的问题出发。

**如果给 AR 和 Diffusion 模型相同的训练数据，谁能够学到更多的知识？**

---

### 一、Diffusion 理论上应该具有更高的数据利用率

假设我们只有一条高质量的代码数据：

```python
def add(a, b):
    return a + b
```

#### AR Training

无论这条数据训练多少次，它的预测关系都是固定的。

```text:no-line-numbers
def                     → add
def add                 → (
def add(a, b):          → return
def add(a, b): return a → +
```

#### Diffusion Training

同一条数据，每次训练都可以产生不同的学习任务。

```python
# 第一次：根据函数体预测函数名
def [MASK](a, b):
    return a + b
```

```python
# 第二次：根据函数名预测运算符
def add(a, b):
    return a [MASK] b
```

```python
# 第三次：根据上下文恢复变量
def add([MASK], b):
    return a + b
```

这实际上就是一种天然的 **Data Augmentation（数据增强）**。

尤其是对于稀缺的高质量代码数据、小众编程语言，这种能力理论上非常有价值。

---

### 二、但是，更多的训练模式一定意味着学得更好吗？

作者在 [Section 3.1.1](https://arxiv.org/pdf/2601.15892#page=4) 中给出了一个非常直观的例子。

假设我们希望模型学习加法。

#### 情况 A：保留关键证据

```text:no-line-numbers
a = 3, b = 4, a + b = [MASK]
```

模型可以根据：

```text:no-line-numbers
3 + 4 → 7
```

学习加法规律。

#### 情况 B：破坏关键证据

```text:no-line-numbers
a = [MASK], b = [MASK], a + b = [MASK]
```

此时最后一个 MASK 的 Ground Truth 依然是 `7`。

但是模型根本没有足够的信息推理出这个答案。

| | 情况 A | 情况 B |
|---|---|---|
| 训练目标 | 7 | 7 |
| 推理证据 | 完整 | 缺失 |
| 能否确定答案 | ✅ | ❌ |
| 学习加法规律的价值 | 高 | 有限 |

**随机 Mask 虽然增加了训练数据的多样性，但也可能破坏学习知识所需要的关键证据。**

这就是 Diffusion 训练面临的一个矛盾。

---

### 三、为什么之前的论文没有解决这个问题？

回顾之前学习的三篇论文：

| 工作 | 扩散继续预训练数据量 |
|---|---:|
| DiffuLLaMA | 60B |
| DiffuCoder | 130B |
| Dream-Coder | 322B |

这些工作往往同时改变了训练数据、训练目标和训练流程。

即使最终扩散模型超过了原始 AR 模型，我们依然无法确定：

**究竟是 Diffusion 更善于学习，还是因为它额外训练了更多的数据？**

因此，作者希望进行更加严格的控制变量实验。

```text:no-line-numbers
              相同的 AR Checkpoint
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
        AR Training       Diffusion Training
             │                   │
         相同数据             相同数据
         相同架构             相同架构
         控制预算             控制预算
             │                   │
             ▼                   ▼
          AR Model          Diffusion Model
             │                   │
             └─────────┬─────────┘
                       ▼
                   比较模型能力
```

---

### 四、整篇论文的核心研究动机

作者在 Introduction 中明确提出：

> Under a fixed data and compute budget, can the additional training modes introduced by diffusion actually improve model capability?

在固定的数据和计算预算下，扩散模型引入的额外训练模式，能否真正提升模型能力？

这也是这篇论文与之前三篇工作最大的区别。

| 论文 | 核心研究问题 |
|---|---|
| DiffuLLaMA | 如何将 AR 模型转换为 Diffusion？ |
| DiffuCoder | Diffusion 究竟如何生成代码？ |
| Dream-Coder | 如何训练一个高性能的代码扩散模型？ |
| **Stable-DiffCoder** | **Diffusion 能否比 AR 更高效地学习知识？** |

**即使完全不考虑推理加速，Diffusion 本身是否也是一种比 AR 更好的预训练范式？**

这就是这篇论文最值得研究的问题。
