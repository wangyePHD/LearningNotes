---
type: survey
tags: ['LLM', 'Diffusion']
status: ongoing
group: 'Coding dLLM · 逐篇阅读'
summary: '6 篇必读、4 篇选读'
prev: false
next:
  text: '开始必读 · DiffuCoder'
  link: /domains/llm/dllm/diffucoder
---

# 00. Coding dLLM · Paper List

[← dLLM 专区](./) · [论文精读 Overview · 脑图](./reading/) · [按主题查阅](./coding-00-map.md) · [通用综述](./survey.md)

**第一篇：[DiffuCoder 笔记入口](./diffucoder.md) · [直接打开 PDF](https://arxiv.org/pdf/2506.20639)**

只读主线，按 **02 → 03 → 04 → 06 → 07 → 09** 走。编号沿用完整清单，日期为 arXiv 首次提交日。点击论文名进入对应的笔记页，点击 PDF 阅读原文。

## 01 · 起源与基础范式

### Overview：三篇论文，三个问题 {#phase-01-overview}

- **DiffuLLaMA｜怎么改模型？** 从已经训练好的 LLaMA 2 出发，把「从左到右续写」改成「看上下文填空」，尽量保留原有的语言能力。
- **DiffuCoder｜模型真的会打乱顺序写代码吗？** 允许并行生成，不代表模型就会跳出从左到右的习惯。作者用 AR-ness 衡量实际生成顺序，再研究如何用 Coupled-GRPO 提升代码正确率。
- **Dream-Coder｜怎样把代码模型训练好？** 从数据配比、扩散预训练一路读到 SFT 和可验证奖励强化学习，再看模型在什么任务上会先搭框架、再补细节。

**后两篇是同一起点的两条路线。** 它们都从 Qwen2.5-Coder 7B 出发，Dream-Coder 并非接着 DiffuCoder 的权重训练。

**带着一个问题读：两个基础模型的 HumanEval 得分几乎相同，为什么经过后训练却相差 9.7 个百分点？** Dream-Coder 论文中，DiffuCoder 和 Dream-Coder 的 [Base 得分](https://arxiv.org/pdf/2509.01142#page=6)分别是 67.1 和 66.5，[后训练版本](https://arxiv.org/pdf/2509.01142#page=7)则是 73.2 和 82.9。读时对照数据、训练方法和推理设置，别先把差距归因于某一种算法。

| 顺序 | 论文笔记 | 团队 | 日期 | 原文 |
| --- | --- | --- | --- | --- |
| 01 选读 | [DiffuLLaMA](./diffullama.md) | Gong 等 | 2024.10.23 | [PDF](https://arxiv.org/pdf/2410.17891) |
| **02 必读** | [DiffuCoder](./diffucoder.md) | Apple、香港大学 | 2025.06.25 | [PDF](https://arxiv.org/pdf/2506.20639) |
| **03 必读** | [Dream-Coder](./dream-coder.md) | 香港大学、华为诺亚 | 2025.09.01 | [PDF](https://arxiv.org/pdf/2509.01142) |

## 02 · 预训练与模型架构

| 顺序 | 论文笔记 | 团队 | 日期 | 原文 |
| --- | --- | --- | --- | --- |
| **04 必读** | [Stable-DiffCoder](./stable-diffcoder.md) | ByteDance Seed、华中科技大学 | 2026.01.22 | [PDF](https://arxiv.org/pdf/2601.15892) |
| 05 选读 | [SemMask](./semmask.md) | 南京大学、中科院 | 2026.11.14 | [PDF](https://arxiv.org/pdf/2611.19560) |
| **06 必读** | [SC-dLLM](./sc-dllm.md) | NUS | 2026.12.10 | [PDF](https://arxiv.org/pdf/2612.16310) |

## 03 · 强化学习与后训练

| 顺序 | 论文笔记 | 团队 | 日期 | 原文 |
| --- | --- | --- | --- | --- |
| **07 必读** | [A Study of RL Reward for Code Generation](./code-rl-reward.md) | King’s College London、Elm | 2026.05.16 | [PDF](https://arxiv.org/pdf/2605.17174) |
| 08 选读 | [cd1](./cd1.md) | 香港科技大学 | 2026.12.07 | [PDF](https://arxiv.org/pdf/2612.11346) |

## 04 · 并行生成与能力边界

| 顺序 | 论文笔记 | 团队 | 日期 | 原文 |
| --- | --- | --- | --- | --- |
| **09 必读** | [SDDC](./sddc.md) | University of Virginia | 2026.10.20 | [PDF](https://arxiv.org/pdf/2610.27600) |
| 10 选读 | [Coordination or Conditioning?](./coordination-or-conditioning.md) | UC Irvine | 2026.12.03 | [PDF](https://arxiv.org/pdf/2612.06600) |
