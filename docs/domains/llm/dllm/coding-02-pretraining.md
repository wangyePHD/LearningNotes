---
type: survey
tags: ['LLM', 'Diffusion', 'Data-centric']
status: draft
group: 'Coding dLLM 专题'
summary: '代码具有语法结构、变量依赖和层次结构，是否应该采用与自然语言不同的扩散训练方式？'
---

# 02. Pre-training：代码扩散模型的预训练

[← 领域全景](./coding-01-landscape.md) · [研究地图](./coding-00-map.md) · [后训练 →](./coding-03-posttraining.md)

**如果自己训练一个 Coding dLLM，需要做哪些事情？** 对同一个研究问题，比较不同论文的设计选择与实验依据。

| 目录 | 需要搞清楚的问题 | 重点参考工作 |
| --- | --- | --- |
| 2.1 Dataset & Data Recipe | 使用哪些代码数据？规模多大？不同编程语言如何配比？如何清洗？ | Stable-DiffCoder、Dream-Coder、DiffuCoder |
| 2.2 Tokenizer & Representation | 是否需要针对代码设计特殊的 Tokenizer？ | Seed-Coder、Stable-DiffCoder |
| 2.3 Architecture | Full Diffusion 还是 Block Diffusion？怎样利用程序组件之间的依赖？ | Stable-DiffCoder、SDDC |
| 2.4 Initialization & AR-to-dLLM | 从零训练还是从 AR Coder 转换？如何继承已有编程能力？ | Dream-Coder、SC-dLLM、ReAnchor |
| 2.5 Mask Strategy | 随机 Mask 还是结构化 Mask？如何保留关键的上下文证据？ | SemMask、Stable-DiffCoder |
| 2.6 Training Objective | 如何设计适合代码生成的训练目标？ | DiffuCoder、SDDC |
| 2.7 Training Stability | 如何避免 AR 转换过程中的 Loss Spike 和训练崩溃？ | Stable-DiffCoder、ReAnchor |
| 2.8 Scaling & Efficiency | 训练成本与编程能力是什么关系？如何提高知识学习效率、降低转换成本？ | Stable-DiffCoder、SC-dLLM |

[按日期查看论文与团队](./coding-00-map.md#papers) · [通用综述：AR-to-Diffusion](./survey.md#ar-to-diffusion) · [Block Diffusion Training](./survey.md#block-diffusion-training)
