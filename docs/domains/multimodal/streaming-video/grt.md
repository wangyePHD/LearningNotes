---
type: paper
tags: ['Multimodal', 'Efficiency']
status: reading
summary: '先完整编码一帧，后续帧主要为发生明显变化的区域分配新的视觉 Token。'
related: ['/domains/multimodal/streaming-video/onevision-encoder']
---

# GRT：保留每一帧，只编码变化的区域

[Dense Video Understanding with Gated Residual Tokenization](https://arxiv.org/abs/2509.14199) · Haichao Zhang、Wenhao Chai 等

## 动机

降低帧率会漏掉一闪而过的字幕和动作，逐帧完整编码又会反复处理静态背景。GRT 想保留原始帧率，把压缩单位从**整帧**缩小到**帧内的图像块**。

## 方法架构图

![GRT 原文图 2：先筛选帧内变化块，再合并相似场景的关键帧 Token，最后送入视频大模型](/grt-fig2.png)

原文图 2，沿蓝色和绿色两条线看：蓝色记录场景底图，绿色记录后续变化。

## 做法

1. **保留底图。** 每个场景的关键帧完整编码，得到蓝色的 K-Tokens。
2. **筛选变化。** 后续帧与前一帧逐块比较同一位置的结构相似度（SSIM）。低于阈值的块才进入 ViT 编码，得到绿色的 P-Tokens。
3. **合并相似场景。** 若相邻场景的关键帧表征足够相似，就合并两组 K-Tokens，保留并按顺序拼接两段的 P-Tokens，再交给视频大模型。
