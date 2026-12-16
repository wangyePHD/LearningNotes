---
type: survey
tags: ['Video Gen', 'LLM', 'Controllability']
status: draft
summary: 'Code2Video'
sidebar: false
aside: false
prev: false
next: false
---

# Code2Video

[← 全局脑图](./)　/　[视频生成笔记](/domains/video/)

**代码在视频生成中负责什么？** 可以先看最终画面由谁渲染。

| 路线 | 生成过程 | 研究问题 |
| --- | --- | --- |
| 代码直接渲染 | 场景与动画代码 → 渲染器 → 视频 | 修改一个对象的运动时间，能否让其他内容保持不变？ |
| 代码与视频模型协作 | 程序 → 参考画面 → 视频模型 → 最终画面 | 模型丰富画面细节时，能否保留程序指定的位置与运动？ |

Code2Video 关注**如何生成画面**，实时交互关注**用户何时能改变画面**。两者的交叉点是 [实时生成式渲染](./interactive-video#render)：用户操作改变程序中的场景状态，视频模型持续重绘画面。

站内笔记：[视频模型作为生成式渲染器](/domains/video/generative-renderers)
