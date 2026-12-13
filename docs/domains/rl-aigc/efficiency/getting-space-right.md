---
type: paper
tags: ['RL', 'T2I', 'Reward Model', 'Agent', 'GRPO', 'Efficiency']
status: reading
group: '第一梯队 · 优先精读'
summary: '随着 RL 训练推进，模型在域内的 GenEval 上得分越来越高，但在域外的 SpatialGenEval 上，空间准确率先升后降，最终甚至低于预训练模型。'
---

# 03 · Getting Space Right：如何用能力图管理学习进度？

[Getting Space Right: Agentic Rewards for Image Generation](https://arxiv.org/pdf/2610.14852v1) · [§3 SpatialCritic](https://arxiv.org/html/2610.14852v1#S3) · [§4 空间能力课程学习](https://arxiv.org/html/2610.14852v1#S4)

## 动机：为什么 GenEval 分数涨了，换个评测反而更差？ {#motivation}

作者在文生图的空间关系任务上观察到一个现象：随着 RL 训练推进，模型在域内的 GenEval 上得分越来越高，但在域外的 SpatialGenEval 上，空间准确率先升后降，最终甚至低于预训练模型。

![原论文图 1：GenEval 域内得分上升，SpatialGenEval 域外空间准确率先升后降](./assets/getting-space-right/fig1.png)

[图 1，PDF 第 1 页](https://arxiv.org/pdf/2610.14852v1#page=1)。蓝线读左轴，红线读右轴。看的是两条曲线随训练变化的趋势，不要直接比较它们的高度。

作者认为，除了看模型怎么更新，还要问两个问题：**打分准不准？训练的题目安排得合不合理？**

### 1. Reward 是否可靠？

如果直接拿 GenEval 的题目做训练，再用它配套的规则打分，模型就会朝着这套标准优化。但这些规则换到更复杂的真实场景里，未必还能准确判断物体之间的遮挡、朝向和深度关系。

为此，作者提出了 **SpatialCritic**：让智能体根据需要调用专门的视觉工具，收集证据，再判断生成的图片是否满足提示词里的空间要求。

### 2. 复杂任务依赖哪些基础能力？

举个例子，假设要求模型生成这样一张图：

> 桌子上有三个苹果，两个在杯子左边，另一个被杯子部分遮挡。

这一道题同时考查了计数、位置、拓扑、深度和遮挡。如果模型连苹果的数量和左右位置都画不对，直接反复练整道组合题，未必是最高效的学习方式。

**能不能先让模型掌握基础能力，再逐步学习由这些基础能力组合而成的复杂能力？**

这就引出了组合能力图（Compositional Capability Graph，CCG）。作者预定义 13 个空间能力节点及其依赖关系，根据掌握度解锁后续能力、定期复查和补练。每组生成 24 张，取 4 张评估掌握度；不同于先生成 4 张再决定是否继续。

## SpatialCritic：先用 RL 训练裁判，再用裁判训练生成模型 {#spatialcritic}

这篇论文做了两次 RL，区别在于**谁在学习，谁来打分**。

1. **第一次 RL：训练裁判。** 给 Qwen3-VL-8B 同一个 Prompt 和两张图片，让它自主调用目标检测、图像分割、深度估计等工具，判断哪张图更符合空间要求。用经过人工审核的偏好标签判定对错，再用 GRPO 更新 VLM。视觉工具保持冻结，训练出来的裁判就是 SpatialCritic。
2. **第二次 RL：训练生成模型。** 让 SpatialCritic 评价生成的图片，提供 Reward，再用 Flow-GRPO 更新图像生成模型，提升它画对空间关系的能力。

Agentic Reward 不一定要先用 RL 训练。现成的 VLM 也可以调用工具；这篇论文额外训练裁判，是为了让它学会什么时候用什么工具，以及如何根据工具返回的证据做判断。
