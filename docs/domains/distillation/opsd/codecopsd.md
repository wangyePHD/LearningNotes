---
type: paper
tags: ['Distillation', 'Video Gen', 'DiT', 'Efficiency']
status: reading
summary: '固定选择策略，训练模型适应压缩后的输入。'
related: ['/domains/multimodal/streaming-video/rl-post-training']
---

# CodecOPSD：完整条件 → 稀疏条件

[On-Policy Codec Distillation for Efficient All-in-One Video Generation](https://arxiv.org/abs/2611.31184) · [项目主页](https://kiteretsu77.github.io/CodecOPSD_website/)

## 1. 它解决了什么问题？

前面讨论的 [OneVision-Encoder](/domains/multimodal/streaming-video/#onevision-encoder) 是将 Codec 应用到**视频理解**，而这篇是将 Codec 应用到**视频生成**。

参考图、参考视频、深度图、草图、人体姿态和运动轨迹都会被 Tokenize，并拼接到 DiT 的输入序列中，产生大量冗余计算。能不能利用 Codec 删除这些条件中的冗余 Token？

直接删除又会导致生成质量下降。**所以作者引入 OPSD，让模型通过后训练适应稀疏条件输入。**

## 2. 具体怎么做？

![CodecOPSD 原文图 3：Codec 剪枝与完整条件 Teacher 对稀疏条件 Student 的监督](/codecopsd-pipeline.png)

Teacher 和 Student 使用相同的基础模型。

- **Teacher**：冻结，看到完整条件 Token。
- **Student**：只看到 Codec 筛选后的条件 Token，训练 LoRA。
- **训练目标**：让 Student 在信息不完整的情况下，尽可能复现 Teacher 的生成行为。

## 3. 为什么是 On-Policy？

作者不是在真实数据加噪得到的状态上训练，而是让 Student 自己进行去噪 Rollout。Teacher 不单独生成一条轨迹，只在 Student 访问到的前几个高噪声状态上提供监督。

原文公式（7）：

$$
\mathcal L_{\mathrm{OPSD}} = \mathbb E\left[\frac{1}{|N|}\sum_{k\in N}\left\|v_S(x_k,\sigma_k)-v_T(x_k,\sigma_k)\right\|_2^2\right]
$$

两者使用相同的 noisy latent 和噪声水平，区别在于能够看到的条件信息不同。这是一种 **Privileged Information Distillation（特权信息蒸馏）**。推理时不再需要 Teacher。

## 4. 实验效果

作者在自己的视频生成模型上报告：

| 指标 | 结果 |
|---|---:|
| 支持条件模态 | 16 种 |
| 平均条件 Token 减少 | 66% |
| 去噪加速 | 2× |
| KV Cache 模式下缓存内存减少 | 70% |
| 生成质量 | 几乎无损 |

项目页部分极端多条件生成案例的去噪加速达到 8.9×，不是平均加速。

## 5. 它和 RL 有什么关系？

CodecOPSD 属于 On-Policy Self-Distillation，而不是基于 Reward 的 GRPO 类强化学习。

| 工作 | Codec 的作用 | 如何适应稀疏输入 |
|---|---|---|
| GRT | 删除冗余 Patch | Training-free |
| OneVision-Encoder | 选择重要 Patch | 重新预训练 |
| Mage-VL | 稀疏流式感知 | 多模态训练 |
| CodecOPSD | 删除冗余条件 Token | **On-Policy Self-Distillation** |
| 我们之前讨论的 RL 思路 | 学习选择重要 Patch | Reward-driven Policy Learning |

- **CodecOPSD：固定选择策略，训练模型适应压缩后的输入。**
- **我们讨论的 RL：利用下游反馈，训练选择策略本身。**

## 6. 对流式视频理解的启发

> 删除这么多视觉 Token，怎么保证 VLM 还能看懂？

除了像 OneVision-Encoder 那样重新预训练，还可以考虑：

```text
Dense Video  → Teacher VLM → Answer Distribution
                                      │
                                 Distillation
                                      │
Sparse Video → Student VLM → Answer Distribution
```

利用完整视觉输入作为特权信息，蒸馏到稀疏视觉输入的 Streaming VLM。流式场景下，完整与稀疏指的是**同一时刻之前**的视频前缀，Teacher 不能看到未来帧。

**能否通过 On-Policy Self-Distillation，让已有的多模态模型在不重新进行大规模预训练的情况下，获得原生的稀疏视频理解能力？**

这是从 CodecOPSD 迁移出来的[研究设想](/domains/multimodal/streaming-video/rl-post-training#codec-opsd)，并非它已经完成的实验。
