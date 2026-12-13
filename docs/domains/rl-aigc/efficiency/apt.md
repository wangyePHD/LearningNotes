---
type: paper
tags: ['RL', 'T2I', 'Agent', 'Efficiency']
status: draft
group: '第三梯队 · 补充方法'
summary: '用评测反馈诊断当前弱点，生成下一轮训练 Prompt 和评分细则。'
---

# 12 · APT：如何根据评测反馈动态补题？

[APT: Feedback-Driven Agentic Post-Training for Text-to-Image Generation](https://arxiv.org/abs/2610.18097)

**阅读重点：** 如何让每一轮评测暴露的问题决定下一轮的训练数据？

Agent 在固定诊断集上评估生成模型，依据能力报告生成新的训练 Prompt 和对应的评分细则，再训练、再评估。
