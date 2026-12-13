---
type: paper
tags: ['RL', 'LLM', 'GRPO', 'Efficiency']
status: reading
group: '第一梯队 · 优先精读'
summary: '根据部分 Rollout 更新成功率的 Beta 后验，决定保留、放弃或继续采样，把省下的预算转给新题。'
---

# 02 · SARA：一道题应该投入多少算力？

[Early Verdicts, Better Budgets: Sequential Adaptive Rollout Allocation for Compute-Efficient RLVR](https://arxiv.org/abs/2607.26253) · [§3 序贯采样](https://arxiv.org/html/2607.26253v1#S3)

[CGPO](./cgpo.md) 问的是：**应该采哪些题？** SARA 问的是：**每道题应该采多少次？**

## 动机：预测和验证之间的权衡 {#motivation}

RLVR 训练的主要计算开销来自 Rollout。但在二值奖励的 GRPO 中，同一道题如果采出来的回答全对或全错，组内奖励方差就是 0，无法通过组内相对优势提供策略梯度信号。

| 同一道题的 8 次采样（示意） | 组内奖励方差 | 作者的分类 |
|---|---|---|
| ✅ ✅ ✅ ✅ ✅ ✅ ✅ ✅ | 0 | 饱和组（Saturated Group） |
| ❌ ❌ ❌ ❌ ❌ ❌ ❌ ❌ | 0 | 饱和组（Saturated Group） |
| ✅ ❌ ✅ ❌ ✅ ✅ ❌ ❌ | 非零 | 有效组（Effective Group） |

已有两类方法试图减少这种浪费：

- **先生成，再过滤（Evaluate-then-Filter）**：比如 DAPO 的 Dynamic Sampling。每道候选题先采满一组，丢掉全对和全错的组，不足再补采。能准确判断这一组是否有效，但生成的算力已经花掉了。
- **先预测，再选择（Predict-then-Select）**：根据历史 Reward 或额外的预测模型，提前判断哪些题值得采。能省下部分生成开销，但模型在不断更新，历史信息可能已经过时，新题也可能缺少历史。

这就是 **Prediction–Verification Trade-off**：提前预测可能判断错，等全部采完再验证又太贵。

## Key Insight：能不能边采样，边做判断？ {#key-insight}

假设每道题最多采 16 次。看前几次的结果，我们已经能知道什么？

| 已经采到的结果 | 当前能做的判断 |
|---|---|
| ✅ ❌ | 已经有对有错。即使再采 14 次，这一组也一定有效。 |
| ✅ ✅ ✅ ✅ | 可能是简单题，但后面仍有可能答错。 |
| ❌ ❌ ❌ ❌ | 可能是困难题，但后面仍有可能答对。 |

**一对一错就能确定这组有效，连续同样的结果却只能让我们推测它可能饱和。** 判断所需的证据来自本来就要生成的回答，不需要额外做一轮预测采样。

于是，每拿到新的 Rollout 结果，就可以重新问一次：**继续给这道题投入算力，还是提前停止，把剩下的预算交给一道新题？**

作者把这个决策建模为有限预算下的**最优停止问题（Optimal Stopping）**。接下来要解决的就是：连续 4 次全部答对，究竟够不够让我们停下来？
