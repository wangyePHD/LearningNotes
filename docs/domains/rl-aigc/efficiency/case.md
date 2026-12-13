---
type: paper
tags: ['RL', 'LLM', 'GRPO', 'Data-centric', 'Efficiency']
status: draft
group: '第二梯队 · 完善框架'
summary: '重新筛选当前有成功也有失败的题，根据反复出现的错误生成中间练习。'
---

# 06 · CASE：在能力边界上学习，向边界外拓展

[Learning at and Beyond the Competence Boundary for On-Policy Post-Training](https://arxiv.org/abs/2612.06757) · [§4 方法](https://arxiv.org/html/2612.06757v1#S4)

**阅读重点：** 哪些题现在值得直接训练？哪些题暂时学不会，需要先补中间练习？

- **Selection**：重新评估已有题库，保留当前有成功也有失败的题。
- **Generation**：从反复出现的错误中找出能力缺口，针对性地生成新练习。

Teacher 负责出题，不直接教答案。学生用自己的 On-policy 轨迹学习。
