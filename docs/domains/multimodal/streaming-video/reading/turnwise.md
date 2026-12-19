---
type: paper
tags: ['Multimodal', 'RL', 'GRPO']
status: done
summary: 'StreamPro 是一个评分问题，TurnWise 是一个分功劳的问题。'
related: ['/domains/multimodal/streaming-video/reading/streampro', '/domains/multimodal/streaming-video/rl-post-training']
---

# TurnWise：流式多轮决策如何分配信用？

**Turns Matter: Advancing Streaming Video RL via Turn-Level Credit**

2026.11.04 ｜ 复旦、京东、上海创智学院等 ｜ [论文原文](https://arxiv.org/pdf/2611.06728) ｜ [时间轴](./#pipeline) ｜ [方法脑图](./#mindmap)

> **[StreamPro](./streampro) 是一个评分问题，TurnWise 是一个分功劳的问题。**

## 1. 为什么 Reward 已经处罚了，错误行为还可能被强化？ {#credit}

假设用户给模型一个指令：「当有人进入房间时，提醒我一次。」第 3 秒有人进来，之后一直在房间里。对同一个视频进行三次 Rollout，S 表示沉默，R 表示「有人进来了」。

| 轨迹 | 1s | 2s | 3s | 4s | 5s | Reward |
|---|---|---|---|---|---|---:|
| A：答对了，但重复一次 | S | S | R | **R** | S | 8 |
| B：完美回答 | S | S | R | S | S | 10 |
| C：始终沉默，漏报 | S | S | S | S | S | 0 |

以上是为了讲解原理构造的示例，并非论文实际的奖励公式。

传统 GRPO 根据整条回答的 Reward 计算 Advantage：

$$
A_i=\frac{R_i-\mu_R}{\sigma_R+\epsilon},\qquad \mu_R=\frac{8+10+0}{3}=6.
$$

然后，这条 Rollout 中所有参与训练的生成 Token **共享同一个 Advantage**。

```text
轨迹 A：正确提醒 +10，重复提醒 −2
                    ↓
          总分 8，组内均分 6
                    ↓
             Advantage > 0
             ┌──────┴──────┐
             ▼             ▼
        第 3 秒正确提醒    第 4 秒重复提醒
           正向强化          正向强化
              ✓                ✗
```

**第 4 秒明明做出了一个错误的决策，但是它依然获得了正的 Advantage。** 因为它沾了第 3 秒正确回答的光。反过来，前面答错了，也可能让后面有价值的补救回答拿到负的 Advantage。

Reward Function 知道这条轨迹整体表现如何，但没有告诉优化器，究竟是哪一个决策带来了收益，哪一个决策造成了损失。这就是 Credit Assignment Problem。

## 2. Silence-Completed Prefix Scoring：如果从现在起闭嘴，已经能得几分？

![原文 Figure 2：采样交互轨迹，给沉默补全的前缀打分，再计算逐轮优势和按轮平均的损失](/turnwise-fig2.png)

*原文 Figure 2。视频继续播放、评价时间范围不变，只把后面的动作设为沉默。*

保留前 $t$ 个动作，将其余时刻全部替换为 Silence，用同一个评分器重新打分：

$$
U_{i,t}=R(a_{i,1},\ldots,a_{i,t},S,\ldots,S).
$$

继续用刚才的轨迹 A。站在第 4 秒做决定之前：

```text
保留前三秒，之后沉默：[S][S][R][S][S] → 10 分
实际完整轨迹：        [S][S][R][R][S] →  8 分
```

第 3 秒已经赚到了 10 分，从第 4 秒开始的实际行为反而让得分下降了 2 分。这个对照可以复用已有轨迹的评分信息，不需要重新生成一条回答。

## 3. Turn-Level Advantage：只比较从这一轮开始的剩余收益

原文 §3.2 先计算：

$$
F_{i,t}=R_i-U_{i,t-1}.
$$

这里减掉的是**当前决策之前**已经获得的分数。$F_{i,t}$ 衡量从第 $t$ 轮开始的整段后续行为，不是只看当前动作的即时得分。

| 第 4 秒决策前 | 完整轨迹得分 | 前三秒保留、后面沉默 | 剩余收益 |
|---|---:|---:|---:|
| A：重复回答 | 8 | 10 | **−2** |
| B：不再重复 | 10 | 10 | 0 |
| C：始终沉默 | 0 | 0 | 0 |

完全校正时，组内同一轮的剩余收益均值是 $-2/3$。A 的 $-2$ 低于均值，所以第 4 秒的 Advantage 从正变负。注意，**−2 是剩余收益，不是最终 Advantage**；论文还会做组内中心化、用整条轨迹得分的标准差缩放并裁剪。

这就是为什么一条总体得分高于平均水平的轨迹，后面某一轮仍然可以得到负反馈。

## 4. Turn-Mean Loss：沉默 1 个 Token，回答 50 个 Token，如何平衡？

如果直接对所有生成 Token 求平均，长回答在 Loss 中的占比就远大于沉默决策。但是否应该保持沉默，本身也是一个重要决策。

作者先对每一轮内部的 Token Loss 求平均，再对不同轮次的 Loss 求平均。这样，不同长度的决策轮次具有相同的聚合权重。

## 5. 两篇论文直接对比

[TurnWise Table 1](https://arxiv.org/pdf/2611.06728#page=8) 在统一的 Streaming GRPO 框架下复现了 StreamPro。以 Qwen3-VL-4B 为例：

| 方法 | ProactiveVQA PAUC | OVO-Timing F1 | StreamingBench Avg |
|---|---:|---:|---:|
| Base | 29.83 | 8.48 | 53.19 |
| SFT | 30.24 | 1.60 | 56.58 |
| StreamPro | 34.67 | 8.50 | 55.52 |
| TurnWise | **42.44** | **11.15** | **58.96** |

这不是对 StreamPro 原论文发布模型的直接测试。TurnWise 使用基于 PAUC 和重复等惩罚项的轨迹评分，不能把表中所有差异单独归因于信用分配。

```text
Streaming Rollout
       ↓
Reward Evaluation    ← StreamPro：怎样给整段交互打分？
       ↓
Advantage Estimation ← TurnWise：哪些决策应该被强化？
       ↓
Policy Loss          ← TurnWise：沉默和长回答各占多少权重？
```

这种长期轨迹中的信用分配问题，不仅存在于主动响应中，也存在于 Token Pruning 和 Memory Selection 中。
