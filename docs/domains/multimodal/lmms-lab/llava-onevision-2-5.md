---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '2.0 解决如何更有效地看视频，2.5 解决如何一边看视频，一边决定什么时候说话。'
related: ['/domains/multimodal/lmms-lab/llava-onevision-2']
---

# LLaVA-OneVision-2.5

[官方模型卡](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) ｜ [训练代码](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5) ｜ [流式推理框架](https://github.com/Kagura-0001/onevision-streaming) ｜ [返回论文精读脑图](../streaming-video/reading/)

LLaVA-OneVision-2.5 的核心就三件事。

## 1. 将离线 Codec 改为在线 Codec

[2.0](./llava-onevision-2) 需要提前获得完整视频，根据全局信息分配 Token。

2.5 的[流式 Codec 实现](https://github.com/Kagura-0001/onevision-streaming/blob/main/docs/codec.md)将视频划分为一秒一个窗口，按窗口进行 Codec 压缩。

```text
第 1 秒 → I-Canvas + P-Canvas
第 2 秒 → I-Canvas + P-Canvas
第 3 秒 → I-Canvas + P-Canvas
```

- I-Canvas：完整参考画面。
- P-Canvas：这一秒内发生变化的重要区域。

这样就不需要提前知道未来的视频内容了。

## 2. 让模型自己决定什么时候说话

这是我认为最核心的变化。

作者引入了特殊的控制 Token：

```text
Frame 1 → <silence>
Frame 2 → <silence>
Frame 3 → <response> 有人进入房间了。
Frame 4 → <silence>
```

通过预测不同的 Token 控制模型行为：

- `<silence>`：继续观察。
- `<response>`：回答问题。
- `<captioning>`：主动解说。

**将「什么时候说话」也转化成了 Next-Token Prediction 问题。**

## 3. 让观察和回答同时进行

模型生成回答的时候，视频仍然在持续输入。

因此推理系统采用两个分支：

```text
持续观察：F1 → F2 → F3 → F4 → F5
                    │
                    └──► 生成回答
```

观察分支持续接收视频，回答分支负责生成文本，完成后将回答写回历史记忆。

## 与 2.0 的本质区别

| | 2.0 | 2.5 |
|---|---|---|
| 视频输入 | 完整视频 | 持续视频流 |
| Codec | 全局分配 | 局部分配 |
| 模型行为 | 被动回答 | 主动响应 |
| 核心能力 | 如何看 | 何时说 |

**2.0 解决如何更有效地看视频，2.5 解决如何一边看视频，一边决定什么时候说话。**

目前没有明确证据表明它使用了 RL，公开代码主要体现的是监督学习机制。

## 暂记：历史决策的训推不一致

训练时，Teacher Forcing 使用样本中预先构造的历史；推理时，模型自己的决策和回答会进入后续上下文。即使上下文格式一致，历史内容的分布也可能不同。**一次错误响应写回 Memory 后，会不会影响后续决策？**

这和视频生成中的 [Self Forcing](https://arxiv.org/abs/2506.08009) 有相似之处。区别是这里的视频始终来自真实观测，模型生成的是交互历史。实际影响尚未验证，暂不作为独立选题。
