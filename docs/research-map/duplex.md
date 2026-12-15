---
type: survey
tags: ['Multimodal', 'Agent']
status: reading
summary: '全双工交互'
sidebar: false
aside: false
prev: false
next: false
---

# 全双工交互

[← 全局脑图](./)　/　[实时可交互视频生成](./interactive-video)

判断一个模型是否全双工，先问：**模型正在输出时，能否继续接收新输入，并据此调整后续回应？** 再单独问：它能看视频，还是也能生成视频？

| 代表工作 | 交互时发生了什么？ |
| --- | --- |
| [Moshi](https://arxiv.org/abs/2410.00037) | 用户和模型的语音并行推进，允许重叠、沉默和打断。 |
| [MOSS-Live 1.1](https://platform.moss.cn/docs/models/moss-live-1.1) | 可以接收摄像头画面和语音，流式输出语音与文本，不输出生成视频。 |
| [Wan-Streamer](https://arxiv.org/abs/2606.25041)、[Duo](https://arxiv.org/abs/2611.15131) | 持续感知用户输入，同时生成自己的语音和视频。 |

如果研究的是人物如何根据新输入改变表情、动作和回答，进入 [全双工视听生成分支](./interactive-video#duplex)。
