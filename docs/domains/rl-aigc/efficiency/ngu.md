---
type: paper
tags: ['RL', 'LLM', 'GRPO', 'Efficiency']
status: draft
group: '第二梯队 · 完善框架'
summary: '简单题尽早停止，把更多采样预算留给还没出现成功轨迹的困难题。'
---

# 07 · NGU：困难题要不要继续采？

[Learning to Solve Hard Problems in RL for LLMs by Never Giving Up](https://arxiv.org/abs/2609.13443)

**阅读重点：** 一组全对和一组全错，虽然都缺少组内奖励差异，但应该采取相同的处理方式吗？

简单题尽早停止，把更多采样预算留给还没出现成功轨迹的困难题。对照实验时要区分训练步数、累计 Rollout 数和实际占卡时间。
