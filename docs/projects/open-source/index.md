# 开源项目学习

## [Open Instruct · Nathan Lambert](./open-instruct/)

**学习目标：** 通过 [allenai/open-instruct](https://github.com/allenai/open-instruct) 掌握 LLM 的后训练技巧和流程。实验平台：8 × H800。

[从第 01 课开始 →](./open-instruct/01-01-pretraining-to-post-training.md)　·　[RLHF Book 精读](/domains/llm/rlhf-book/)　·　[Cornell 后训练讲义](/domains/llm/nathan-lambert-cornell-post-training)

| 课程 | 专题 | 研究问题 |
| --- | --- | --- |
| 01–03 | [后训练全局认知](./open-instruct/#overview) | 从 Base 到 Instruct 和 Think，训练流程有什么不同？ |
| 04–08 | [数据工程](./open-instruct/#data) | 一条原始数据如何变成训练用的 Tensor？ |
| 09–13 | [监督微调](./open-instruct/#sft) | 一次 SFT 更新中，哪些 Token 贡献了梯度？ |
| 14–18 | [偏好学习](./open-instruct/#preference) | 模型如何从回答之间的比较中学习？ |
| 19–24 | [强化学习](./open-instruct/#rl) | 一组回答的奖励如何影响下一次生成？ |
| 25–27 | [RL 训练效率](./open-instruct/#efficiency) | 八张卡如何分给训练和生成？ |
| 28–29 | [推理模型与 Agent](./open-instruct/#advanced) | 如何直接从 Base 做 RL，或让模型与工具交互？ |
| 30 | [完整流程复现](./open-instruct/#practice) | 如何独立完成并评估一次 7B 后训练？ |
