---
type: paper
tags: ['RL', 'Diffusion', 'Attention', 'Efficiency']
status: draft
group: '第三梯队 · 补充方法'
summary: '根据注意力熵变化分配不同的 Rollout 数量，在固定总预算下给不同题分配 8 张或 16 张。'
---

# 13 · AEGPO：如何用注意力熵分配采样预算？

[AEGPO: Adaptive Entropy-Guided Policy Optimization for Diffusion Models](https://arxiv.org/abs/2602.06825) · [§4.1 全局自适应分配](https://arxiv.org/html/2602.06825v1#S4.SS1)

**阅读重点：** 总预算不变，每道题都应该采一样多吗？

根据当前模型相对基座模型的注意力熵变化，将题目分成两档，分别采 8 张和 16 张，平均仍然是 12 张。这里是预先分配预算，不是看前几张图的 Reward 再决定是否继续。
