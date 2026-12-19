---
type: survey
tags: ['Multimodal', 'RL', 'Efficiency']
status: reading
summary: '我们能否不仅学习什么值得记住，还能学习什么值得被看见？'
---

# 流式视频理解 × RL Post-training

[← 返回流式视频理解的研究方向脑图](./#研究方向脑图)

**Streaming Video Understanding × RL Post-training 已经成为一个比较活跃的研究方向，尤其是 2026 年下半年。**

不过，目前 RL 主要集中在**记忆管理、主动响应和多轮决策**，而我们前面讨论的 **Codec × Semantic Information × RL** 这个交叉点，目前找到的直接工作相对较少。

我们按照刚才总结的四个趋势分别来看。

## 一、四个趋势与 RL 的结合现状

| 研究趋势 | RL 可以学习什么？ | 已有代表工作 | 相对探索程度 |
|---|---|---|---|
| 减少视觉 Token 的产生 | 什么时候看、看哪里、看多少 | StreamScout、R3-Streaming | 较少，尤其是 ViT 前端 |
| 维护持续更新的世界状态 | 什么值得记忆、什么应该遗忘 | MURL、SVMemAgent、WTI | 较多 |
| 从视觉变化转向信息新颖性 | 什么是真正有价值的新增信息 | SPIKE-RL | 流式场景仍较少 |
| 从在线问答转向主动交互 | 什么时候回答、什么时候沉默 | StreamPro、ThinkStream、TurnWise | 非常活跃 |

我下面选几篇最具代表性的工作，主要关注四件事情：**训练谁、Action 是什么、Reward 是什么、解决什么问题。**

## 二、趋势一：RL for Efficient Perception

### 1. StreamScout：让模型学习什么时候需要看得更仔细

**2026.09｜[Learning When to Look Deeper for Streaming Video Understanding](https://arxiv.org/abs/2609.00291)**

#### 动机

不同的问题需要不同程度的视觉信息。

例如：

- 桌子是什么颜色？可能看最近一帧就够了。
- 这个杯子是谁放在这里的？需要回顾历史视频。
- 两个人什么时候交换了物品？需要定位并仔细观察相关片段。

为什么所有问题都要消耗相同的视觉计算资源？

#### 方法

```text
          User Query
               │
               ▼
       Textual Timeline
               │
          信息足够吗？
           /       \
         Yes        No
          │          ▼
        Answer    Recent Frames
                     │
                信息足够吗？
                 /       \
               Yes        No
                │          ▼
              Answer   History Frames
                            │
                            ▼
                     Salient Retrieval
```

作者先通过监督微调学习决策策略，再使用 RL 进一步优化。

| RL 要素 | 内容 |
|---|---|
| State | 当前问题和已经获得的视觉证据 |
| Action | 直接回答 / 获取更详细的信息 |
| 优化目标 | 正确回答，同时避免不必要的视觉访问 |
| 训练对象 | 模型的停止与继续观察策略 |

**它学习的是 Adaptive Visual Compute。**

不过，它主要发生在用户提出问题之后，而不是视频持续输入时的前端编码决策。

### 2. R3-Streaming

**2026.05｜[An Efficient Streaming Video Understanding Framework with Agentic Control](https://arxiv.org/abs/2605.17921)**

也是通过 RL 学习自适应计算分配，根据问题难度决定需要投入多少视觉计算资源。

这类方法与 Codec 的区别是：

- Codec 根据视频内容决定计算量。
- Agentic RL 根据任务需求决定计算量。

两者实际上可以互补。

## 三、趋势二：RL for Streaming Memory

这条路线已经出现了非常直接的工作。

### 3. MURL ⭐⭐⭐⭐⭐

**2026.12｜[Learning Memory Update Policies for Streaming Video Understanding through Reinforcement Learning](https://arxiv.org/abs/2612.04928)**

这是本月刚出现的工作，我非常建议看一下。

#### 动机

现有 Streaming Video Memory 经常使用人工规则：

- 删除最早的 Token。
- 删除相似度高的 Token。
- 保留 Attention Score 高的 Token。
- 保留变化量大的 Token。

作者认为：

> 为什么不能直接通过 RL 学习哪些 Token 值得保留？

#### 方法

```text
 Historical Memory     New Visual Tokens
         │                     │
         └──────────┬──────────┘
                    ▼
          Lightweight Selector
                 Policy
                    │
                    ▼
            Token Selection
                    │
                    ▼
             Updated Memory
                    │
                    ▼
               Frozen VLM
                    │
                    ▼
             Caption Feedback
                    │
                    └──── RL Reward
```

它冻结原有 VLM，只训练一个轻量级的 Token Selector。

| RL 要素 | 内容 |
|---|---|
| State | 历史视觉 Token + 新视觉 Token |
| Action | 选择保留哪些 Token |
| Reward | 基于视频级 Caption 的反馈 |
| 训练对象 | 轻量级 Memory Selector |
| Backbone | Qwen3.5-4B / 9B，冻结 |

**它将 Memory Compression 从手工设计问题转换成了 Policy Learning 问题。**

这和你前面提出的 Semantic Codec 已经有一点接近了，不过它发生在视觉编码之后。

### 4. SVMemAgent ⭐⭐⭐⭐⭐

**2026.09｜[A Streaming Video Memory Agent for Query-Agnostic Online Frame Selection](https://arxiv.org/abs/2609.18540)** ｜ [速读笔记：Policy 与 Rollout 示例](./reading/svmemagent)

这篇我觉得特别有意思，因为它的实验现象与你刚刚提出的 Semantic Codec 有直接联系。

#### 动机

当用户还没有提问时，模型如何知道未来哪些视频内容有用？

#### 方法

假设模型只能保留 4 帧历史记忆：

```text
Memory: [F1] [F2] [F3] [F4]

New Frame: F5

           RL Policy
               │
      ┌────────┴────────┐
      ▼                 ▼
   Discard F5      Replace Fi
```

每当一帧新画面到来，模型决定：

- 丢弃当前帧。
- 替换历史记忆中的某一帧。

使用 GRPO，根据后续 VideoQA 的表现训练这一策略。

| RL 要素 | 内容 |
|---|---|
| State | 当前帧 + 历史记忆 |
| Action | Discard / Replace |
| Reward | 多种下游视频问答任务的反馈 |
| 算法 | GRPO |
| 推理时是否知道未来问题 | 不知道 |

#### 最值得注意的实验现象

作者在摘要中明确提到：

> SVMemAgent learns an emergent keyframe selection policy that prefers frames containing textual information.

也就是说，**RL 自发学习出了优先保留包含文字信息的画面这一策略。**

作者并没有简单地规定：

```text
有文字的画面 → 必须保留
```

而是通过下游任务反馈，让模型逐渐发现文字对于后续回答问题有价值。

这恰好回应了我们前面的讨论：

黑板上的公式可能完全没有运动，但具有很高的语义价值。RL 有机会发现这种传统 Codec 指标无法反映的信息价值。

## 四、趋势三：RL for Information Novelty

**这是我个人认为最值得你关注的方向。**

### 5. SPIKE-RL ⭐⭐⭐⭐⭐

**ICLR 2026｜[Video-LLMs Meet Bayesian Surprise](https://openreview.net/forum?id=QLiXtWEAkq)**

这篇论文已经将 Surprise 与 RL Post-training 联系了起来。

#### 动机

视觉变化不一定等于新增信息。

假设模型看到一个人拿起杯子：

- 下一帧他喝水，符合模型预期。
- 下一帧他突然把杯子摔碎，超出模型预期。

两者都存在运动，但后者具有更高的意外性。

#### 方法

它利用模型对未来事件的信念变化来估计 Bayesian Surprise。

```text
Historical Observations
          │
          ▼
    Prior Belief
          │
     New Observation
          │
          ▼
   Posterior Belief
          │
          ▼
    Bayesian Surprise
          │
          ▼
   Adaptive Frame Sampling
```

利用 GRPO 改进模型生成预测假设的能力，并根据最终视频描述质量提供反馈，再利用 Surprise 引导视觉采样。

它和之前的 Dreamcatcher 有一定联系。

| | Dreamcatcher | SPIKE-RL |
|---|---|---|
| 新颖性依据 | World Model Prediction Error | Bayesian Surprise |
| 是否使用 RL | 否 | 是 |
| 主要作用 | 在线视觉记忆 | 自适应视频采样 |
| 原生实时流式验证 | 是，流式记忆场景 | 仍需进一步验证 |

这里需要注意，SPIKE-RL 是相关的视频理解工作，不能直接视为已经解决了实时 Streaming Video Understanding。

但它证明了一个很有意思的研究方向：

**新增信息量可以不完全由固定数学规则决定，而是可以通过下游反馈改进其估计方式。**

## 五、趋势四：RL for Proactive Streaming

这是目前 RL Post-training 与流式视频理解结合得最充分的方向之一。

### 6. StreamPro ⭐⭐⭐⭐⭐

**2026.05｜[Reinforcement Learning with Multi-Grained Rewards for Proactive Streaming Video Understanding](https://arxiv.org/abs/2605.16381)** ｜ [速读笔记：怎样给整段交互打分？](./reading/streampro)

#### 动机

传统 VideoQA 只需要回答正确。

Streaming Video Assistant 则需要同时满足：

- 回答内容正确。
- 回答时间正确。
- 回答频率合理。

例如：

> 当有人进入房间时提醒我。

```text
t1 无人       → Silence
t2 无人       → Silence
t3 有人进入   → Answer
t4 人仍在房间 → Silence
t5 人离开     → Silence
```

如果模型一直重复提醒用户，即使每次描述内容正确，也不是好的助手。

#### 方法

先 SFT，再 GRPO。

作者设计了两类 Reward：

| Reward | 作用 |
|---|---|
| Response-Matching Reward | 单次响应是否正确、及时 |
| Sequence-Quality Reward | 整段响应序列是否合理、连贯 |

论文在自建的 StreamPro-Bench 上报告：

- 最强对比方法：9.2 StreamPro-F1。
- StreamPro：32.8 StreamPro-F1。

**这里的 RL 已经不只是学习生成正确文本，而是学习什么时候应该生成文本。**

### 7. TurnWise ⭐⭐⭐⭐⭐

**2026.11｜[Turns Matter: Advancing Streaming Video RL via Turn-Level Credit](https://arxiv.org/abs/2611.06728)** ｜ [速读笔记：为什么扣了分还会强化重复回答？](./reading/turnwise#credit)

如果你从 RL 算法本身的角度研究，这篇尤其值得关注。

它关注的是 **Credit Assignment（信用分配）**。

#### 动机

传统 GRPO 往往给同一条轨迹中的所有生成 Token 分配同一个 Advantage。

但对于 Streaming Video：

```text
Turn 1    Silence      正确
Turn 2    Answer       正确
Turn 3    Answer       错误，重复回答
Turn 4    Silence      正确
```

如果整条轨迹最终得分较高，模型可能连 Turn 3 的错误行为也一起强化。

#### 方法

从 Trajectory-level Advantage 转向 Turn-level Advantage。

```text
传统 GRPO：

Turn 1    Turn 2    Turn 3    Turn 4
  +A        +A        +A        +A

TurnWise：

Turn 1    Turn 2    Turn 3    Turn 4
  +A₁       +A₂       -A₃       +A₄
```

以上是原理示意。

通过对每个决策轮次进行更细粒度的信用分配，使模型能够区分应该鼓励和应该抑制的行为。

它还对每个 Turn 内的 Token Loss 取平均，再对不同 Turn 取平均，避免长文本回答天然比短暂的沉默决策占据更大训练权重。

这一点对于 Streaming RL 很重要，因为：

**在流式视频中，沉默本身也是一个有价值的 Action。**

### 8. Watch-Think-Interact（WTI）

**2026.09｜[Bootstrapping Long-Horizon Multi-Turn Streaming Video Reasoning with Reinforcement Learning](https://arxiv.org/abs/2609.37035)**

这篇进一步将多种决策统一起来。

模型可以选择：

```text
               Streaming Agent
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
      Answer         Watch         Recall
     直接回答       继续观察       回看历史
```

同时维护带时间戳的自然语言记忆。

作者设计 Stream-GDPO，联合优化：

- 回答时机。
- 历史视频检索。
- 记忆更新。
- 多轮问答表现。

这是从单一决策向完整 Streaming Agent 的演进。

## 六、从 RL 的视角重新看 Streaming Video Understanding

我认为可以把整个方向归纳成下面这张表。

| 决策层次 | Action | 代表工作 |
|---|---|---|
| Perception Policy | 看哪些区域？ | 直接相关工作较少 |
| Sampling Policy | 看哪些帧？ | SPIKE-RL |
| Memory Policy | 记住什么、遗忘什么？ | MURL、SVMemAgent |
| Retrieval Policy | 是否需要回看历史？ | StreamScout、WTI |
| Response Policy | 什么时候说话？ | StreamPro |
| Credit Assignment | 哪一步决策应该被奖励？ | TurnWise |

从这里可以发现一个现象：

**目前很多 Streaming RL 工作，都是在视觉信息已经获得之后，学习如何使用这些信息。**

而相对较少的工作是在视觉信息尚未被完整编码之前，就通过 RL 学习如何获取信息。

## 七、这和你刚才提出的 Semantic Codec 能否结合？

我认为可以，而且这里有一个自然的研究问题。

传统 Codec：

```text
Motion Vector + Residual
           ↓
      Fixed Rule
           ↓
     Patch Selection
```

我们可以考虑：

```text
Motion + Residual + Historical Semantic State
                     │
                     ▼
              Lightweight Policy
                     │
                     ▼
               Patch Selection
                     │
                     ▼
                  Sparse ViT
                     │
                     ▼
                    VLM
                     │
                     ▼
               Task Reward
                     │
                     └──── RL
```

让模型通过下游任务反馈，自主发现哪些视觉信息具有价值。

例如，可以考虑如下 RL 建模：

| RL 要素 | 可能的设计 |
|---|---|
| State | Codec 信息、历史语义状态、当前计算预算 |
| Action | 选择 Patch、调整 Tile 分辨率、决定是否刷新关键帧 |
| Reward | 下游任务表现与计算成本的权衡 |
| Policy | 轻量级视觉选择器 |
| Environment | 冻结或联合训练的 Streaming VLM |

一个最简单的研究目标可以写成：

$$
R=R_{\text{task}}-\lambda C_{\text{vision}}
$$

其中视觉成本不仅可以包括 Token 数，还可以包括实际延迟。

这里是我的研究设想，并非上述论文已经完成的方法。

真正困难的地方在于：

- 用户未来的问题未知，如何判断当前信息的价值？
- 早期错误删除的 Patch，可能很久之后才影响最终回答，如何做 Credit Assignment？
- 如何避免 Policy 自身的计算开销抵消压缩收益？
- 如何避免模型只保留运动显著区域，而忽略静态语义？

### 另一条后训练路线：CodecOPSD {#codec-opsd}

[CodecOPSD：完整条件 → 稀疏条件](/domains/distillation/opsd/codecopsd) 在视频生成中固定剪枝规则，用完整条件下的 Teacher 监督稀疏输入的 Student。它训练的是**模型如何适应剪枝**，而上面的 RL 设想训练的是**策略如何选择要保留的块**。

迁移到流式视频理解，值得先问：**固定相同的剪枝规则和 Token 预算，用完整视频前缀做自蒸馏，能否恢复稀疏输入损失的问答能力？** 这是研究设想，不是原论文验证过的结果。

## 八、我建议你优先阅读这五篇

考虑到你同时关注 **UMM、RL Post-training、Streaming Video 和训练效率**，我会优先选下面五篇：

| 优先级 | 论文 | 核心研究问题 |
|---|---|---|
| 1 | [MURL](https://arxiv.org/abs/2612.04928) | 如何通过 RL 学习视觉 Token 的保留策略？ |
| 2 | [SVMemAgent](https://arxiv.org/abs/2609.18540) | 未知未来问题时，RL 如何学会识别有价值的信息？ |
| 3 | [SPIKE-RL](https://openreview.net/forum?id=QLiXtWEAkq) | 如何利用 RL 学习信息新颖性的判断方式？ |
| 4 | [TurnWise](https://arxiv.org/abs/2611.06728) | 长时间流式决策如何进行细粒度信用分配？ |
| 5 | [Mage-VL](https://arxiv.org/abs/2607.24904) | 如何构建原生支持 Codec 的流式视觉模型？ |

其中第五篇主要是架构基础，不是 RL 方法。

**我现在最感兴趣的是 MURL 和 Mage-VL 之间的交叉点。**

MURL 已经证明了可以通过 RL 学习哪些视觉 Token 值得记住，Mage-VL 则证明了可以在 ViT 之前选择哪些 Patch 值得编码。

那么一个非常自然的问题是：

> **Can we learn what is worth seeing, rather than only learning what is worth remembering?**
>
> 我们能否不仅学习什么值得记住，还能学习什么值得被看见？

这可能是一个值得深入调研的研究问题。
