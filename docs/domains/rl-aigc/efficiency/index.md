# RL 训练效率专区

::: tip 我们的 Insight
RL 训练不仅需要一个能够更新模型参数的优化器，还需要一个能够感知模型能力变化、动态提供训练数据的调度器。
:::

## 导读：每篇工作在解决什么问题？ {#reading-guide}

| 工作 | 关注对象 | 研究问题 |
|---|---|---|
| [CGPO](./cgpo.md) | Prompt 选择 | 哪些题值得采样？ |
| DAPO（[Dynamic Sampling](./sara.md#refill)） | Batch 补采 | 如何保证每个 Batch 有足够的有效组？ |
| [SARA](./sara.md) | 单题 Rollout 预算 | 需要付出多少采样成本，才能判断一道题是否值得学习？ |
| [Getting Space Right](./getting-space-right.md#motivation) | 能力评估与调度 | 如何可靠地判断空间关系是否画对？如何根据能力之间的依赖关系，决定下一步学什么、什么时候回头补练？ |
| [图结构在线难度估计](./graph-structured-difficulty.md#motivation) | 跨样本难度估计 | 不额外试采，能否借用相似题的 Rollout 反馈，判断一道没采过或很久没采的题现在有多难？ |
| [AutoEnvScaling](./autoenvscaling.md) | 动态任务供给 | 当现有题库逐渐饱和，如何利用模型刚刚犯的错误，生成下一批值得学的任务？ |

**学习效率**：有限的算力应该花在哪些样本上？

**能力均衡**：有限的算力应该在不同任务之间如何分配？

## 决定采哪道题、采多少次，依据从哪里来？ {#difficulty-estimation}

| 方法 | 用什么信息做判断？ | 主要局限 |
|---|---|---|
| 直接试采（Rollout Probing） | 用当前模型额外采样，统计成功率 | 采得多成本高，采得少估计不稳 |
| [序贯估计（SARA）](./sara.md#stopping-rule) | 边采边判断，估计采满后这一组有对有错的概率 | 仍需先采几次，也可能提前放弃有效组 |
| 历史估计（History-based） | 复用这道题在过去训练中的成败记录 | 新题没有记录，旧记录可能过时 |
| [图结构估计](./graph-structured-difficulty.md#motivation) | 让相关题目共享已有的 Rollout 反馈，估计当前单次成功率 | 依赖样本之间的关联是否可靠 |

**难度估计器**回答「模型现在做这道题有多大把握」，**调度器**决定「这道题要不要采、采多少次」。

## 论文笔记

从 [01 · CGPO](./cgpo.md) 开始，按侧边栏编号逐篇读。标为「目录已建」的页面先收录原文和阅读重点，精读时在原页继续补充。

<NoteList folder="domains/rl-aigc/efficiency" />
