---
type: paper
tags: ['RL', 'Diffusion', 'T2I', 'Agent', 'Efficiency']
status: draft
group: '第二梯队 · 完善框架'
summary: '从训练中的图片和逐项得分更新出题与评分策略，跨轮次记住失败模式和出题经验。'
---

# 10 · SAIL-RL：如何用生成结果指导下一轮出题？

[SAIL-RL: Supervising Diffusion Reinforcement Learning with Agents in the Loop](https://arxiv.org/abs/2612.11205)

**阅读重点：** 训练时已经生成了图片，也拿到了逐项得分，如何用这些反馈改变下一轮的题目？

Agent 观察重复出现的错误，更新出题策略（Prompt Skills）和评分策略（Rubric Skills），通过 Review Memory 跨轮次保留经验。
