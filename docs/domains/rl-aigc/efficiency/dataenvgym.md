---
type: paper
tags: ['Agent', 'Data-centric', 'Efficiency']
status: draft
group: '第二梯队 · 完善框架'
summary: '用技能树森林组织学习状态。Explore 增加子技能，Exploit 调整已有子技能的数据预算。'
---

# 08 · DataEnvGym：扩展技能树，还是调整数据预算？

[DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback](https://arxiv.org/abs/2410.06215) · [§2.1.3 Skill-Tree](https://arxiv.org/html/2410.06215v1#S2.SS1.SSS3)

**阅读重点：** 如何用多棵技能树记录学生的学习状态？

- **Explore**：发现新的子技能，增加新节点。
- **Exploit**：根据学生表现，调整已有子技能的数据生成数量。

这里的学生主要靠生成的数据做监督微调。
