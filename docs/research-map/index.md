---
sidebar: false
aside: false
prev: false
next: false
---

<script setup>
import ResearchMindMap from '../.vitepress/components/ResearchMindMap.vue'

const directions = [
  { title: 'LLM', hint: '语言、推理与决策', href: '/domains/llm/' },
  { title: 'dLLM', hint: '扩散语言模型', href: '/domains/llm/dllm/' },
  { title: 'UMM', hint: '统一理解与生成', href: '/domains/multimodal/' },
  { title: '后训练', hint: '奖励、对齐与效率', href: '/domains/rl-aigc/' },
  { title: '视频生成', hint: '动态视觉建模', href: '/domains/video/' },
  { title: '实时可交互视频生成', hint: '展开专题脑图', href: '/research-map/interactive-video.html', highlight: true },
  { title: '全双工', hint: '持续感知与响应', href: '/research-map/duplex.html' },
  { title: 'Code2Video', hint: '用代码生成视频', href: '/research-map/code2video.html' },
]
</script>

# 科研地图

点选方向进入笔记专区。想看用户如何改变正在生成的画面，从 **[实时可交互视频生成](./interactive-video)** 开始。

<ResearchMindMap center="科研方向" caption="GLOBAL MAP" target="#guide" :branches="directions" />

## 怎么读这张图？ {#guide}

- **LLM、视频生成**：模型如何做决策，又如何把决策变成连续的画面？
- **UMM、全双工**：前者问理解和生成如何统一，后者问模型输出时能否继续接收新信息。两个问题可以分开研究。
- **[Code2Video](./code2video)**：如何用可执行代码描述场景、动作和时间，再渲染为视频？
- **后训练**：如何让模型更好地响应新指令，同时保留不该改变的内容？

[实时可交互视频生成](./interactive-video) 是这些方向的交叉专题。第二张图按用户的控制方式和生成对象分成六条路线。
