---
type: survey
tags: ['LLM', 'Diffusion', 'Benchmark', 'Efficiency']
status: draft
group: 'Coding dLLM 专题'
summary: '特别需要区分代码生成得快和高质量代码生成得快。'
---

# 05. Benchmark & Research Gap：评测与科研选题

[← 代码推理](./coding-04-inference.md) · [研究地图](./coding-00-map.md) · [通用综述：SVG 研究问题](./survey.md#structured-generation-svg)

## 5.1 Coding Benchmark

| Benchmark | 主要评价能力 |
| --- | --- |
| HumanEval | 函数级代码生成 |
| MBPP | 基础编程能力 |
| BigCodeBench | 复杂程序与库调用 |
| LiveCodeBench | 算法编程能力 |
| SWE-bench | 真实软件工程问题 |
| Code Infilling Benchmark | 代码填充能力 |
| SVG Benchmark | 结构化视觉代码生成 |

## 5.2 Efficiency Evaluation

**区分代码生成得快和高质量代码生成得快。** 对照 Pass@1、Pass@k、执行成功率，同时记录 Tokens Per Second、Tokens Per Forward 和端到端延迟。

## 5.3 Limitations

并行生成时，为什么程序正确率会下降？怎样区分变量依赖、并行决策和长度限制带来的问题？

重点参考：[Coordination or Conditioning?](https://arxiv.org/abs/2612.06600)。

## 5.4 Research Opportunities for SVG

- 能否生成得更准确？
- 能否生成得更快？
- 能否利用程序结构获得传统 AR 不具备的优势？

这些问题如何迁移到 SVG、3D Code 和 [Code2Video](/research-map/code2video)？
