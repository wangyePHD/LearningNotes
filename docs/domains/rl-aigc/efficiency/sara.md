---
type: paper
tags: ['RL', 'LLM', 'GRPO', 'Efficiency']
status: draft
group: '第一梯队 · 优先精读'
summary: '根据部分 Rollout 更新成功率的 Beta 后验，决定保留、放弃或继续采样，把省下的预算转给新题。'
---

# 02 · SARA：一道题应该投入多少算力？

[Early Verdicts, Better Budgets: Sequential Adaptive Rollout Allocation for Compute-Efficient RLVR](https://arxiv.org/abs/2607.26253) · [§3 序贯采样](https://arxiv.org/html/2607.26253v1#S3)

**阅读重点：** 目标是采 16 次，能否先采 4 次，再决定要不要继续？

根据部分 Rollout 更新成功率的 Beta 后验，决定保留、放弃或继续采样，把省下的预算转给新题。

关键是如何权衡错误过滤和算力节约，以及怎样将二值奖励下的方法迁移到连续奖励。
