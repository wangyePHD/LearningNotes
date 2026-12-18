---
type: paper
tags: ['Multimodal', 'Efficiency']
status: reading
summary: '运动和残差只负责选块，真正送入视觉编码器的仍是 RGB 图像块。'
related: ['/domains/multimodal/streaming-video/grt']
---

# OneVision-Encoder：用视频编码器的信号选择图像块

[OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence](https://arxiv.org/abs/2602.08683) · Feilong Tang 等

## 动机

视频编码器压缩视频时，已经估计了哪里在运动、哪里难以预测。既然这些信息就在码流里，能否直接用它们分配视觉 Token，让同一个视觉编码器既能看图片，又能高效处理高帧率视频？

## 方法架构图

![OneVision-Encoder 原文图 2：稠密视频、分段抽帧和单图三种输入共享视觉编码器，并与类别中心对齐](/onevision-encoder-fig2.png)

原文图 2，重点看左上角：同样是 2,048 个 Token，左路覆盖 64 帧，中路只看 8 张完整帧。区别在于左路不必对每帧的所有区域都编码。

## 做法

1. **读出运动和残差。** 从 HEVC 码流中提取运动矢量和残差能量。前者反映图像块移动了多远，后者反映按运动矢量补偿后还剩多少预测误差。
2. **选择 RGB 图像块。** I 帧完整保留，P 帧根据这两个信号挑选重要区域。**运动和残差只负责选块，真正送入视觉编码器的仍是 RGB 图像块。**
3. **共享编码器。** 选块后的密集视频、分段抽取的完整帧和单张图片共用一个 Transformer，通过与类别中心做对比学习，同时学习动作和物体类别。
