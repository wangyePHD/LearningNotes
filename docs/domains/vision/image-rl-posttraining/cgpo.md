---
type: paper
tags: ['T2I', 'Diffusion', 'RL', 'GRPO', 'Data-centric', 'Efficiency']
status: reading
group: '算法篇'
summary: '利用训练过程中自然产生的组内 Reward 方差，动态识别当前值得学习的 Prompt，并提高它们后续被采样的概率。'
models: ['CGPO', 'Flow-GRPO', 'SD3.5-Medium']
---

# CGPO：模型现在最值得学哪些题？

[Curriculum Group Policy Optimization: Adaptive Sampling for Unleashing the Potential of Text-to-Image Generation](https://arxiv.org/pdf/2605.17807v1) · CVPR 2026

## 动机

CGPO 的动机很简单：**RL 训练过程中，均匀随机采样会把大量算力花在当前学习价值很低的题上。**

对于当前模型而言：

- **太简单的题**：已经学会了，继续训练的收益很低。
- **太难的题**：怎么生成都不对，缺乏有效的学习信号。
- **难度适中的题**：有时做对、有时做错，最有可能提供有效的学习信号。

随着模型能力提升，难度适中的题也在不断变化。同一道题，训练早期可能完全做不对，中期偶尔能做对，后期就能稳定做对。所以，提前离线划分好的难度很难一直适用。

怎么知道一道题现在值不值得学？同一个 Prompt 会生成一组图片。如果有的图得分高、有的图得分低，说明模型可能已经学会了一部分，但还不稳定。

作者的核心想法是：**利用训练过程中自然产生的组内 Reward 方差，动态识别当前值得学习的 Prompt，并提高它们后续被采样的概率。**
