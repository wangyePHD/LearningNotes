---
type: survey
tags: ['LLM', 'Diffusion', 'Structured Output']
status: ongoing
group: 'Coding dLLM 专题'
summary: '如何训练一个既具备强大编程能力，又能够高效并行生成代码的扩散语言模型？'
related: ['/domains/llm/dllm/survey', '/domains/llm/dllm/coding-01-landscape', '/research-map/code2video']
---

<script setup>
import ResearchMindMap from '../../../.vitepress/components/ResearchMindMap.vue'

const chapters = [
  { title: '01 · 领域全景', hint: '模型与开放资源', href: '/domains/llm/dllm/coding-01-landscape.html' },
  { title: '02 · 预训练', hint: '数据、架构与训练稳定性', href: '/domains/llm/dllm/coding-02-pretraining.html', highlight: true },
  { title: '03 · 后训练', hint: '代码奖励与强化学习', href: '/domains/llm/dllm/coding-03-posttraining.html', highlight: true },
  { title: '04 · 代码推理', hint: '补全、编辑与并行生成', href: '/domains/llm/dllm/coding-04-inference.html' },
  { title: '05 · 评测与选题', hint: '从 Coding 到 SVG', href: '/domains/llm/dllm/coding-05-benchmark.html' },
]
</script>

# 00. Coding dLLM 研究地图

[← dLLM 专区](./) · [逐篇阅读 · Paper List](./coding-reading.md) · [通用综述](./survey.md)

**如何训练一个既具备强大编程能力，又能够高效并行生成代码的扩散语言模型？**

这张地图用于按主题查阅，点击分支进入对应章节。逐篇阅读请从 [DiffuCoder](./diffucoder.md) 开始，点击脑图中心可查看完整阅读顺序。

<ResearchMindMap center="Coding dLLM" caption="逐篇阅读" target="/domains/llm/dllm/coding-reading.html" :branches="chapters" />

## 学习路线

| 章节 | 要回答的问题 |
| --- | --- |
| [01. Landscape](./coding-01-landscape.md) | 有哪些模型可以作为 Backbone？与同规模 AR Coder 相比，质量和速度差距有多大？ |
| [02. Pre-training](./coding-02-pretraining.md) | 从头训练还是从 AR 转换？代码的语法、变量依赖和层次结构是否需要特殊的扩散训练方式？ |
| [03. Post-training](./coding-03-posttraining.md) | 如何利用编译、执行和测试反馈，提升代码生成能力与效率？ |
| [04. Coding-specific Inference](./coding-04-inference.md) | 如何并行生成多个函数、对象或代码块，同时保持变量和引用一致？ |
| [05. Benchmark & Research Gap](./coding-05-benchmark.md) | 如何判断高质量代码是否生成得更快？哪些问题适合通过 SVG 验证？ |

## 核心论文池 {#papers}

按 arXiv 首次提交时间倒序排列。P0、P1 是主题调研优先级，章节号对应上面的学习路线。必读与选读顺序见[逐篇阅读清单](./coding-reading.md)。

| 日期 | 工作 | 团队 | 核心问题 | 章节 | 优先级 |
| --- | --- | --- | --- | --- | --- |
| 2026.12.10 | [SC-dLLM](https://arxiv.org/abs/2612.16310) | NUS | 如何降低 AR 到半连续扩散的转换成本？ | 02 | P0 |
| 2026.12.07 | [cd1](https://arxiv.org/abs/2612.11346) | HKUST | 如何在连续位置并行解码下计算轨迹似然并优化策略？ | 03 | P1 |
| 2026.12.04 | [ReAnchor](https://arxiv.org/abs/2612.07364) | 蚂蚁、南科大、鹏城实验室 | 转换成块扩散时，如何保留已有的注意力行为？ | 02 | P1 |
| 2026.12.03 | [Coordination or Conditioning?](https://arxiv.org/abs/2612.06600) | UC Irvine | 并行解码为什么会损害程序正确性？ | 04、05 | P1 |
| 2026.11.18 | [Clover](https://arxiv.org/abs/2611.24636) | DiffuSpace | 如何支持 Agentic Coding？ | 01、03 | P1 |
| 2026.11.17 | [ReMaRL](https://arxiv.org/abs/2611.22576) | JetBrains、Constructor University | 冻结主干后，能否通过 RL 学习填空和修正策略？ | 03、04 | P1 |
| 2026.11.14 | [SemMask](https://arxiv.org/abs/2611.19560) | 南京大学、中科院 | 如何让模型优先生成携带关键信息的 Token？ | 02 | P0 |
| 2026.10.20 | [SDDC](https://arxiv.org/abs/2610.27600) | University of Virginia | 如何先规划接口，再并行生成相互依赖的程序组件？ | 02、04 | P0 |
| 2026.10.02 | [NVIDIA Sigma](https://arxiv.org/abs/2610.02665) | NVIDIA 等 | 连续扩散怎样通过少步蒸馏加速代码生成？ | 02、03 | P1 |
| 2026.01.22 | [Stable-DiffCoder](https://arxiv.org/abs/2601.15892) | ByteDance Seed、华中科技大学 | 怎样稳定地训练分块扩散代码模型？ | 01、02、03 | P0 |
| 2025.09.01 | [Dream-Coder](https://arxiv.org/abs/2509.01142) | Dream Team | 不同编程任务需要怎样的生成顺序？ | 01、02、04 | P0 |
| 2025.06.25 | [DiffuCoder](https://arxiv.org/abs/2506.20639) | Apple | 如何用互补掩码估计概率，进行代码 RL 后训练？ | 01、02、03 | P0 |
