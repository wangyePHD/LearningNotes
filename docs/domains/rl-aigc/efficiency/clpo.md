---
type: paper
tags: ['RL', 'LLM', 'Reasoning', 'Efficiency']
status: draft
group: '第三梯队 · 补充方法'
summary: '从当前 Rollout 判断难度，给中等题增加变体，简化困难题。'
---

# 11 · CLPO：如何根据表现重构题目？

[CLPO: Curriculum Learning meets Policy Optimization for LLM Reasoning](https://arxiv.org/abs/2509.25004)

**阅读重点：** 模型能否根据自己的 Rollout 表现，判断一道题当前的难度，再给自己出题？

对于中等难度的题，生成更多变体来促进泛化；对于当前太难的题，先简化问题，让模型有机会获得学习信号。
