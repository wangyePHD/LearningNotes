---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: 'OneVision-Encoder 解决了如何训练稀疏视觉编码器，LLaVA-OneVision-2 解决了如何将它应用到完整的多模态大模型中。'
related: ['/domains/multimodal/lmms-lab/onevision-encoder', '/domains/multimodal/streaming-video/reading/cope-videolm']
---

# LLaVA-OneVision-2

2026.05 ｜ [论文原文 · v2](https://arxiv.org/pdf/2605.25979v2) ｜ [论文精读脑图](../streaming-video/reading/) ｜ [LMMs-Lab 路线图](./)

::: tip 个人判断
我觉得这篇论文其实一般。本质上就是把 OneVision-Encoder 挂到 Qwen 上。我猜直接接上去之后遇到了不少问题，所以又做了很多工程上的处理。

最能说明这一点的是：稀疏选出来的块可能来自不同帧，直接做 2×2 合并会把不相干的内容混在一起。作者改成整组选择原本相邻的四个块，拼成画布后还要保留它们原来的时空位置。论文解释了这些设计要解决的问题，但没有交代实际研发顺序。
:::

> **核心思想：将 OneVision-Encoder 的 Codec 稀疏视觉表征扩展到完整的多模态大模型，实现时空维度上的自适应 Token 分配。**

## 1. Motivation

传统 Video VLM 采用均匀抽帧，不考虑视频不同时间段、不同空间区域的信息密度。

作者希望让视觉 Token 的分配由视频内容决定，而不是由固定的采样间隔决定。

## 2. Architecture

![原文 Figure 2：LLaVA-OneVision-2 整体架构](/llava-ov2-arch.png)

整体采用经典的 LLaVA 架构：

```text
Video / Image
      ↓
OneVision-Encoder
      ↓
  MLP Projector
      ↓
    Qwen3-8B
      ↓
    Response
```

核心创新在于视觉输入的组织方式，而不是 LLM 架构。

## 3. Method：Codec-Stream Tokenization

![原文 Figure 3：Codec-Stream Tokenization](/llava-ov2-codec-stream.png)

主要做了三件事：

- **时间维度：Adaptive GOP。** 根据 Bit-cost 自适应划分视频，动态区域密集采样，静态区域稀疏采样。
- **空间维度：Block Selection。** 利用 Motion Vector、Residual 和 Bit-cost 筛选重要的 RGB 区域。
- **输入组织：Canvas Packing。** 将不同帧的重要区域拼接成紧凑画布，通过 3D-RoPE 保留原始时空位置。

## 4. Training

采用四阶段渐进式训练。

| 阶段 | 训练内容 | 最大帧预算 |
|---|---|---:|
| Stage 1 | 短视频理解 | 30 |
| Stage 2 | 多模态指令微调 | 90 |
| Stage 3 | 长视频理解 | 384 |
| Stage 4 | Codec 视频输入与空间感知 | 768 |

**前面三个阶段均采用普通抽帧，最后一个阶段才对部分长视频数据引入 Codec。**

训练目标为标准 Next-Token Prediction Loss，没有引入 RL。

## 5. Experiments

[原文附录 Table 4](https://arxiv.org/pdf/2605.25979v2)，相同名义帧预算（128）下：

| Benchmark | Uniform | Codec | 提升 |
|---|---:|---:|---:|
| VideoMME-L-sub | 67.1 | 67.0 | −0.1 |
| LVBench | 47.7 | 49.5 | +1.8 |
| VideoEval-Pro | 54.0 | 55.8 | +1.8 |
| JumpScore | 45.4 | 74.9 | **+29.5** |

Codec 对普通视频问答提升有限，但对需要捕捉细粒度时间变化的任务提升显著。

## 6. Limitations

- 工程实现复杂，Token 分配策略依赖大量人工规则。
- Motion Saliency 不等于 Semantic Importance。
- 依赖全视频编码信息，尚不是真正的在线流式理解。
- 主要提升固定预算下的感知能力，并非直接追求推理加速。

## 与前面工作的关系

| 工作 | 核心贡献 |
|---|---|
| [GRT](../streaming-video/#grt) | 删除重复视觉信息 |
| [OneVision-Encoder](./onevision-encoder) | 从预训练阶段学习 Codec 稀疏视觉表征 |
| [CoPE-VideoLM](../streaming-video/reading/cope-videolm) | 直接学习运动和残差的增量表征 |
| **LLaVA-OneVision-2** | **将 Codec 引入完整 MLLM，进一步实现时空自适应 Token 分配** |

**一句话记忆：OneVision-Encoder 解决了如何训练稀疏视觉编码器，LLaVA-OneVision-2 解决了如何将它应用到完整的多模态大模型中。**
