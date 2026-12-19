---
type: paper
tags: ['Multimodal', 'Efficiency']
status: reading
summary: '这个出发点很好：去看它的效率、去测每一个模块的效率，然后针对性地解决'
---

# STC（CVPR 2026）

**Accelerating Streaming Video Large Language Models via Hierarchical Token Compression**

2025.12 ｜ [论文原文](https://arxiv.org/abs/2512.00891)

## 1. Motivation：为什么要做这篇工作？

作者首先分析了 Streaming VideoLM 的推理耗时，发现存在两个主要瓶颈。

```text
Continuous Video Stream
          │
          ▼
         ViT          ← 瓶颈一：重复的视觉计算
          │
          ▼
    Visual Tokens
          │
          ▼
     LLM Prefill      ← 瓶颈二：冗余的视觉 Token
          │
          ▼
     LLM Decode
```

### 问题一：ViT 存在大量重复计算

假设我们正在进行视频会议。

```text
Frame 1 → ViT → Features 1
Frame 2 → ViT → Features 2
Frame 3 → ViT → Features 3
```

实际上，背景、桌子、椅子基本没有变化，只有人物的嘴巴和表情发生了变化。

但传统 ViT 仍然需要对每一帧进行完整的 Forward。

作者在原文 Figure 2 中统计了相邻帧在 ViT 第 20 层的特征余弦相似度：

| 视频处理方式 | 平均特征相似度 |
|---|---:|
| Offline Video | 0.60 |
| Streaming Video | **0.85** |

在作者的实验设置下，流式视频相邻帧的特征具有非常高的相似性。

因此作者提出：

> **既然上一帧已经计算过这些视觉特征，为什么不直接缓存并复用，只重新计算发生变化的区域？**

这就产生了第一个模块 **STC-Cacher**。

### 问题二：即使复用了视觉特征，LLM 的计算量依然没有减少

假设每帧产生 196 个视觉 Token。

即使我们通过缓存复用了其中 90% 的特征，最终每帧仍然输出 196 个 Token。

```text
Frame 1 → 完整计算 → 196 Tokens
Frame 2 → 部分复用 → 196 Tokens
Frame 3 → 部分复用 → 196 Tokens
```

32 帧依然会产生：

$$
32\times196=6272\text{ Tokens}
$$

所以 ViT 加速了，但 LLM Prefill 的负担没有解决。

因此作者进一步提出：

> **能不能在视觉特征进入 LLM 之前，再删除一部分冗余 Token？**

这就产生了第二个模块 **STC-Pruner**。

---

## 2. 整体解决思路

```text
          Video Stream
                │
                ▼
      ┌───────────────────┐
      │    STC-Cacher     │
      │  复用 ViT 中间特征  │
      └───────────────────┘
                │
                ▼
         Visual Tokens
                │
                ▼
      ┌───────────────────┐
      │    STC-Pruner     │
      │  删除冗余视觉Token  │
      └───────────────────┘
                │
                ▼
               LLM
```

| 模块 | 优化对象 | 核心思想 |
|---|---|---|
| STC-Cacher | ViT Encoding | 已经算过的不要重复算 |
| STC-Pruner | LLM Prefill | 没有必要的信息不要重复输入 |

而且整个方法是 Training-free 的，不需要访问未来帧，也不依赖用户提前提出问题。

---

## 3. 与我们之前阅读的 Codec 工作有什么区别？

这是我觉得这篇论文最值得关注的地方。

| 工作 | 如何处理静态背景 |
|---|---|
| OneVision-Encoder | 不选择这些 RGB Patch |
| TileStream | 合并这些区域，降低空间分辨率 |
| **STC** | **直接复用之前已经计算好的视觉特征** |

之前我们研究的主要是输入信息的冗余，而这篇开始研究**神经网络内部计算过程的冗余**。

**从 Information Redundancy（信息冗余）走向 Computation Redundancy（计算冗余）。**

接下来最值得深入理解的就是：ViT 的每一层都存在 Self-Attention，即使某个 Patch 的像素没有变化，它也会受到其他动态 Patch 的影响。那么，作者究竟是如何实现中间特征复用的？
