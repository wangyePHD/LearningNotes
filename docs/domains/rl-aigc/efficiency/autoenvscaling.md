---
type: paper
tags: ['RL', 'Agent', 'Efficiency', 'Data-centric']
status: draft
group: '第一梯队 · 优先精读'
summary: '根据父任务的成功率和失败轨迹生成更难或更简单的环境，验证和校准后补回训练池。'
---

# 05 · AutoEnvScaling：如何从父任务生成新任务？

[AutoEnvScaling: Automating the Data Flywheel with Terminal Agents](https://arxiv.org/abs/2610.14163) · [§3 环境生成与校准](https://arxiv.org/html/2610.14163v1#S3)

**阅读重点：** 如何根据模型当前的表现控制新任务的难度？

Proposer 读取 Solver 在父任务上的成功率和失败轨迹。反复失败时生成更简单的变体，稳定成功后增加复杂度。新环境经过验证和难度校准后进入训练池，再用最新的 Rollout 指导下一轮生成。
