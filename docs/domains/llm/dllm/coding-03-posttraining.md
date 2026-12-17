---
type: survey
tags: ['LLM', 'Diffusion', 'RL', 'Distillation']
status: draft
group: 'Coding dLLM 专题'
summary: '如何通过后训练提升代码生成能力、正确性和效率？'
---

# 03. Post-training：代码扩散模型的后训练

[← 预训练](./coding-02-pretraining.md) · [研究地图](./coding-00-map.md) · [代码推理 →](./coding-04-inference.md)

不重复 GRPO 的基础知识，重点看每篇论文具体怎么做、为什么这么做、效果如何。

| 目录 | 需要搞清楚的问题 | 重点参考工作 |
| --- | --- | --- |
| 3.1 Code SFT | 如何构建代码指令微调数据？ | DiffuCoder、Stable-DiffCoder |
| 3.2 Reinforcement Learning | 如何利用代码任务进行强化学习？ | DiffuCoder |
| 3.3 RLVR & Reward Design | 如何利用编译器、解释器、单元测试构造奖励？非执行奖励是否有效？ | [A Study of RL Reward for Code Generation](https://arxiv.org/abs/2605.17174) |
| 3.4 Policy Optimization | 如何降低 dLLM 的概率估计误差？ | Coupled-GRPO、cd1 |
| 3.5 Credit Assignment | 如何把执行错误定位到具体代码和生成决策？ | [DACA-GRPO](https://arxiv.org/abs/2605.16342)、[DTCA](https://arxiv.org/abs/2610.35201) |
| 3.6 Distillation | 如何从 AR Coder 迁移知识？如何减少代码生成所需的去噪步数？ | NVIDIA Sigma、[PlaidQ](https://arxiv.org/abs/2609.04531) |
| 3.7 Efficiency-aware RL | 如何让模型写得更快、代码更短、程序执行更快？ | ReMaRL |
| 3.8 Agentic RL | 如何训练能够执行、检查、修正代码的 Agent？ | Clover、[LLaDA 2.2](https://github.com/inclusionAI/LLaDA2.X)、[ZAYA1.5](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) |

[按日期查看论文与团队](./coding-00-map.md#papers) · [通用综述：dLLM 强化学习](./survey.md#reinforcement-learning)
