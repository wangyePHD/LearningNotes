---
type: paper
tags: ['RL', 'T2I', 'Data-centric', 'Efficiency']
status: draft
group: '第三梯队 · 补充方法'
summary: '用场景图组织组合生成任务、估计难度并安排课程。'
---

# 14 · CompGen：如何用场景图组织组合生成任务？

[Synthetic Curriculum Reinforces Compositional Text-to-Image Generation](https://arxiv.org/abs/2511.18378)

**阅读重点：** 如何通过场景图估计 Prompt 的组合难度，再据此调整训练时的采样顺序？

关注两种难度之间的区别：题目本身的结构复杂度，以及这道题对当前模型而言有多难。
