---
type: paper
tags: ['Multimodal', 'RL', 'GRPO']
status: done
summary: 'StreamPro 解决的是「怎样评价一整段交互的好坏」。'
related: ['/domains/multimodal/streaming-video/reading/turnwise', '/domains/multimodal/streaming-video/reading/svmemagent', '/domains/multimodal/streaming-video/rl-post-training']
---

# StreamPro：如何给主动响应打分？

**Reinforcement Learning with Multi-Grained Rewards for Proactive Streaming Video Understanding**

2026.05.11 ｜ 中国人民大学 AIM3 Lab、小米 MiLM Plus、北京大学 ｜ [论文原文](https://arxiv.org/pdf/2605.16381v2) ｜ [时间轴](./#pipeline) ｜ [方法脑图](./#mindmap)

> **StreamPro 解决的是「怎样评价一整段交互的好坏」，[TurnWise](./turnwise) 解决的是「这一整段交互的好坏，究竟应该归功于哪些决策」。**

## 1. 在系统的什么位置？

两篇工作都在优化 **Response Policy**。它们不再研究视频怎么编码、Memory 怎么压缩，而是研究如何利用 RL，让流式视频模型学会正确地进行主动响应。

假设用户说：「当有人进入房间时提醒我一次。」

```text
时间       1s       2s       3s           4s       5s
画面       空房间    空房间    有人进入      人在房间  人在房间
GT         沉默      沉默      有人进来了！  沉默      沉默
```

如果第 4 秒才回答，算不算正确？如果回答内容正确，但时间稍微晚了一点，应该如何评价？如果连续提醒三次，虽然事实正确，但用户体验很差。如果模型一直沉默，又应该如何惩罚？

这些问题很难通过简单的逐 Token Cross Entropy 完整表达。

## 2. 训练流程和 Rollout

![原文 Figure 4：SFT 平衡沉默和响应，GRPO 结合单次匹配与整体序列质量](/streampro-fig4.png)

*原文 Figure 4。左边看每个时刻的监督，右边看单次回答和整段交互如何评分。*

- **SFT**：使用 CB-Stream Loss，根据每个 Batch 中沉默和响应标签的有效样本数调整权重，缓解模型过度预测沉默的问题。
- **GRPO**：对同一个视频上下文采样 8 条轨迹，探索不同的响应时机和回答内容。

和 [SVMemAgent](./svmemagent) 不同，SVMemAgent 的 Rollout 是一系列记忆更新动作，而这里的 Rollout 是一整段响应决策序列。

```text
                  同一个视频
                      │
                Shared Policy
                      │
       ┌──────────────┼──────────────┐
       ▼              ▼              ▼
   Rollout 1      Rollout 2      Rollout 3
1s   Silent         Silent         Silent
2s   Silent         Answer         Silent
3s   Answer         Answer         Silent
4s   Silent         Answer         Answer
5s   Silent         Silent         Silent
```

## 3. Reward 如何设计？

$$
R=0.1R_{\mathrm{fmt}}+0.45R_{\mathrm{RM}}+0.45R_{\mathrm{SQ}}
$$

| Reward | 作用 |
|---|---|
| Format Reward | 输出格式是否正确？ |
| Response-Matching Reward | 单次回答的内容与时间是否正确？有没有多报或漏报？ |
| Sequence-Quality Reward | 整段回答的粒度、顺序和覆盖是否合理？ |

### RM：单次回答质量

对于匹配到的回答，分别看 Timing Score 和 Semantic Score。原文式（6）：

$$
S'_i=\frac{S_{\mathrm{time},i}+S_{\mathrm{sem},i}}{2},\qquad
R_{\mathrm{RM}}=\frac{2\sum_i S'_i}{N_{\mathrm{pred}}+N_{\mathrm{gt}}}.
$$

作者采用加法平均而不是乘法，并放宽时间容差。这样当回答稍晚但内容正确时，模型仍能获得部分反馈。分母同时计入预测和标注的事件数量，保留对多余回答和遗漏回答的惩罚。

### SQ：整段交互质量

例如模型在解说一个做饭视频：

```text
回答1：他正在切菜。
回答2：他正在切菜。
回答3：他正在切菜。
回答4：他开始炒菜。
```

虽然每句话可能都正确，但是整个交互质量并不好。因此作者从三个维度评价完整序列：

- Granularity：回答粒度是否合理？
- Sequencing：事件顺序是否正确？
- Coverage：关键事件是否得到覆盖？

## 4. 性能如何？

[原文 Table 2](https://arxiv.org/pdf/2605.16381v2#page=7)，在作者自建的 StreamPro-Bench 上：

| 模型 | SFT | SFT + GRPO | StreamPro-F1 提升 |
|---|---:|---:|---:|
| Qwen2.5-VL-3B | 13.3 | 25.1 | +11.8 |
| Qwen3-VL-4B | 19.8 | 32.8 | +13.0 |

## 5. 引出 TurnWise：既然重复回答已经扣分，为什么还可能被强化？

**Reward 评分的粒度和 Advantage 分配的粒度是两件事。** StreamPro 会分别评价每次回答，但最后还是汇总成轨迹分数。如果整条轨迹优于组内平均水平，后面一次多余的提醒也可能分到正的 Advantage。

接着看 [TurnWise 的 8、10、0 分示例](./turnwise#credit)。
