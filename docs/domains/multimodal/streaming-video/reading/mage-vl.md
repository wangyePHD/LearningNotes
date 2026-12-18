---
type: paper
tags: ['Multimodal', 'Efficiency']
status: reading
summary: '不是所有视觉信息都值得编码，也不是所有视觉事件都值得调用大模型。'
related: ['/domains/multimodal/lmms-lab/llava-onevision-2-5', '/domains/multimodal/lmms-lab/onevision-encoder']
---

# Mage-VL

**An Efficient Codec-Native Streaming Multimodal Foundation Model**

[论文原文](https://arxiv.org/pdf/2607.24904) ｜ [返回流式视频理解](../)

## 1. Motivation：前人的什么问题没有解决？

作者在 Introduction 中提出了一个概念：**Moravec’s Paradox（莫拉维克悖论）**。

> 现有 VLM 已经能够解决复杂的数学、代码和几何推理问题，却很难像人类一样，持续、低成本地感知周围正在发生的事情，并及时做出反应。

作者认为这主要源于两个问题。

### ① 视觉感知成本太高

传统 VLM 使用在海量静态图片上预训练的视觉编码器处理连续视频。

即使只有局部发生变化，仍然需要重复编码大量背景。

**解决方案：Codec-Native Vision Encoder。**

利用 Motion Vector 和 Residual 选择值得编码的区域。这一部分继承了 [OneVision-Encoder](../../lmms-lab/onevision-encoder) 的思想。

### ② 持续感知不应该意味着持续调用大模型

假设让模型实时解说一场足球比赛。

大部分时间只是普通传球，只有部分时刻发生进球、犯规等值得解说的事件。

为什么每次视觉输入都要经过完整的 LLM，才能判断是否需要说话？

作者借鉴了人类的双系统认知机制：

```text
             Continuous Video
                     ↓
                 Mage-ViT
                     ↓
           System 1：轻量级感知
              是否需要响应？
                /       \
              No         Yes
              ↓           ↓
           继续观察    System 2：LLM
                          ↓
                       推理与生成
```

- **System 1**：快速、低成本地判断什么时候需要响应。
- **System 2**：负责复杂的语义理解、推理和语言生成。

### 与刚读完的 LLaVA-OneVision-2.5 有什么区别？

| | [LLaVA-OneVision-2.5](../../lmms-lab/llava-onevision-2-5) | Mage-VL |
|---|---|---|
| 谁决定是否说话？ | LLM 自己 | 独立的轻量级 Gate |
| 决策方式 | 预测特殊 Token | 预测事件触发概率 |
| 核心思路 | 统一感知与响应决策 | 解耦感知决策与语言生成 |

**Mage-VL 的核心动机就是：不是所有视觉信息都值得编码，也不是所有视觉事件都值得调用大模型。**

前者通过 Codec 解决，后者通过双系统架构解决。
