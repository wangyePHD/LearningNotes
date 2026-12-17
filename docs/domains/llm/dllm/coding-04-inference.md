---
type: survey
tags: ['LLM', 'Diffusion', 'Efficiency', 'Structured Output']
status: draft
group: 'Coding dLLM 专题'
summary: 'dLLM 相比 AR，在什么编程任务上具有天然优势？'
---

# 04. Coding-specific Inference：代码生成、补全与编辑

[← 后训练](./coding-03-posttraining.md) · [研究地图](./coding-00-map.md) · [评测与选题 →](./coding-05-benchmark.md)

只关注与代码生成直接相关的推理技术。

| 目录 | 需要搞清楚的问题 | 重点参考工作 |
| --- | --- | --- |
| 4.1 Code Generation & Completion | 从零生成和根据前缀续写时，dLLM 写代码的顺序有什么特点？ | Dream-Coder、DiffuCoder |
| 4.2 Code Infilling | 如何利用左右上下文填充中间缺失的代码？ | Stable-DiffCoder |
| 4.3 Code Editing & Repair | 如何局部修改已有程序并修复错误？ | Beyond Replacement、ReMaRL |
| 4.4 Parallel Code Generation | 能否同时生成多个函数、对象或代码块？如何保持变量和引用一致？ | SDDC、SHORE、Coordination or Conditioning? |
| 4.5 Variable-length Generation | 如何动态确定不同函数或对象需要的代码长度？ | LLaDA 2.2、Beyond Replacement |

**与 SVG 的交叉问题**：多个对象可以在什么条件下并行绘制？当每个对象需要的代码长度不同，怎样分配生成位置？

[核心论文池](./coding-00-map.md#papers) · [Beyond Replacement](https://arxiv.org/abs/2611.23750) · [SHORE](https://arxiv.org/abs/2612.20394) · [LLaDA 2.2](https://github.com/inclusionAI/LLaDA2.X)
