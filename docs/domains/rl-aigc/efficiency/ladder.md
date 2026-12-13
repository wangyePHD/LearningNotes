---
type: paper
tags: ['RL', 'LLM', 'Reasoning', 'Efficiency']
status: draft
group: '第二梯队 · 完善框架'
summary: '以具体难题为根，递归生成更简单的变体。先构建变体树，再在树上做 RL。'
---

# 09 · LADDER：怎样给难题补中间练习？

[LADDER: Self-Improving LLMs Through Recursive Problem Decomposition](https://arxiv.org/abs/2503.00735) · [§3 变体树](https://arxiv.org/html/2503.00735v1#S3)

**阅读重点：** 一道难题始终做不对时，能否通过练习更简单的变体学会原题？

以一道积分题为根，递归生成更简单的子题，每个变体只拥有一个父节点。先构建变体树，再在树上做 RL。
