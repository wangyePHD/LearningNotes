---
type: paper
tags: ['RL', 'LLM', 'Efficiency', 'Data-centric']
status: reading
group: '第一梯队 · 优先精读'
summary: '让相关题目共享 Rollout 反馈，缓解新题没有历史、旧题的历史已经过时这两个问题。'
---

# 04 · 图结构在线难度估计：如何复用相似题的经验？

[Efficient RLVR Scheduling via Graph-Structured Online Difficulty Estimation](https://arxiv.org/abs/2608.17941)

**阅读重点：** 新题没有历史，旧题的历史又可能随着模型更新而过时，如何估计当前难度？

按语义和推理相似性构建样本图，让临近样本共享难度信息。使用 Beta-Binomial 模型聚合历史 Rollout 结果，随着策略更新在线修正样本难度估计。
