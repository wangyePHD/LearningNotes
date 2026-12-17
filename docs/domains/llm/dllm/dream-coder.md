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

1. **自适应噪声调度（Pre-training）**：如何根据上下文调整不同 Token 的训练权重？
2. **Random Truncation & Padding Penalty（SFT & Inference）**：如何减少 Padding 浪费，避免模型过早结束生成？
3. **RL Data Curation（数据筛选）**：如何筛选高质量、难度合适的强化学习数据？
4. **Improved GRPO（强化学习）**：如何通过 Clip-Higher、互补采样、无效样本替换等策略提升 RL 效果？
