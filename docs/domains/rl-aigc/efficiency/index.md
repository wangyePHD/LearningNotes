# RL 训练效率专区

## 我们的 Insight：RL 训练效率的两条主线 {#insight}

::: tip 策略与数据协同演化（Policy–Data Co-Evolution）
RL 训练不仅需要一个能够更新模型参数的优化器，还需要一个能够感知模型能力变化、动态提供训练数据的调度器。

**训练数据不应该仅仅是 RL 训练过程的输入，也应该是训练过程的产物。**
:::

### 一、Rollout Efficiency：如何减少不必要的计算？

Rollout 是 RL 训练中的主要计算瓶颈。传统做法是每道题都采满一个固定大小的 Group，比如 16 次或 32 次。但不是每道题都值得投入同样多的算力。

| 干预时机 | 核心问题 | 代表工作 |
|---|---|---|
| Rollout 之前 | 能否利用历史反馈或预测模型，提前判断一道题值不值得采？ | [CGPO](./cgpo.md)、[PCL](https://arxiv.org/abs/2510.01135)、[图结构在线难度估计](./graph-structured-difficulty.md) |
| Rollout 过程中 | 看完前几次结果，能否判断该停下来换题，还是继续探索？ | [SARA](./sara.md)、[NGU](./ngu.md) |
| Rollout 之后 | 如何过滤无效组、补采新题，凑齐足够的有效组？ | [DAPO 的 Dynamic Sampling](./sara.md#refill) |

采完再过滤，已经花掉的生成算力收不回来。越早做出可靠判断，能省下的算力就越多，但可用的证据也越少。

### 二、Curriculum Efficiency：如何持续提供有学习价值的数据？

RL 是一个渐进式学习过程。随着模型能力提升，原来的题目会逐渐变得简单。如果池子里已经没有合适的题，再好的采样策略也选不出来。**初始题库应该是种子池（Seed Pool），而不是整个训练过程中固定不变的任务空间。**

| 层次 | 核心问题 | 代表工作 |
|---|---|---|
| 动态选题 | 当前模型最应该学习哪些已有任务？ | [CGPO](./cgpo.md) |
| 能力调度 | 模型已经掌握了什么，下一步应该学什么，什么时候需要回头补练？ | [Getting Space Right](./getting-space-right.md) |
| 动态出题 | 当已有题库逐渐饱和，如何根据模型暴露的能力缺口创造新任务？ | [AutoEnvScaling](./autoenvscaling.md)、[CASE](./case.md) |

### 两条主线指向同一个目标

**Rollout Efficiency 关注减少无效计算，Curriculum Efficiency 关注增加有效学习。** 我们关心的是每一份算力能换来多少能力提升：

$$
\text{RL Efficiency} = \frac{\text{Capability Gain}}{\text{Computational Cost}}
$$

以后读一篇新论文，先问一句：**它是在降低分母的计算成本，提高分子的能力增益，还是同时解决这两个问题？**

## 导读：每篇工作在解决什么问题？ {#reading-guide}

| 工作 | 关注对象 | 研究问题 |
|---|---|---|
| [vLLM Sleep/Wake](./vllm-sleep-wake.md) | 单机画图与打分 | 只有一台机器时，怎么让画图模型和打分模型轮流用同一组显卡？ |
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
