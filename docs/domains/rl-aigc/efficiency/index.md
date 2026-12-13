# RL 训练效率专区

::: tip 我们的 Insight
RL 训练不仅需要一个能够更新模型参数的优化器，还需要一个能够感知模型能力变化、动态提供训练数据的调度器。
:::

## 导读：每篇工作在解决什么问题？ {#reading-guide}

| 工作 | 研究问题 |
|---|---|
| [CGPO](./cgpo.md) | 哪些题值得采样？ |
| DAPO（[Dynamic Sampling](./sara.md#refill)） | 如何保证每个 Batch 有足够的有效组？ |
| [SARA](./sara.md) | 需要付出多少采样成本，才能判断一道题是否值得学习？ |
| [Getting Space Right](./getting-space-right.md#motivation) | 如何可靠地判断空间关系是否画对？如何根据能力之间的依赖关系，决定下一步学什么、什么时候回头补练？ |
| [图结构在线难度估计](./graph-structured-difficulty.md) | 不额外试采，能否借用相似题的 Rollout 反馈，判断一道没采过或很久没采的题现在有多难？ |

**学习效率**：有限的算力应该花在哪些样本上？

**能力均衡**：有限的算力应该在不同任务之间如何分配？

## 论文笔记

从 [01 · CGPO](./cgpo.md) 开始，按侧边栏编号逐篇读。标为「目录已建」的页面先收录原文和阅读重点，精读时在原页继续补充。

<NoteList folder="domains/rl-aigc/efficiency" />
