---
type: paper
tags: ['Multimodal', 'RL', 'GRPO', 'Efficiency']
status: done
summary: '训练时利用未来问题的反馈，让模型学会在不知道未来问题的情况下，选择值得记住的历史画面。'
related: ['/domains/multimodal/streaming-video/reading/objectstream', '/domains/multimodal/streaming-video/rl-post-training']
---

# SVMemAgent：用 GRPO 学习在线关键帧选择

**A Streaming Video Memory Agent for Query-Agnostic Online Frame Selection**

2026.09.16 ｜ Meta AI、Korea University、KAIST ｜ [论文原文](https://arxiv.org/pdf/2609.18540) ｜ [全链路时间轴](./#pipeline) ｜ [方法脑图](./#mindmap)

> **训练时利用未来问题的反馈，让模型学会在不知道未来问题的情况下，选择值得记住的历史画面。**

## 1. 在整个系统中的位置

```text
          Video Stream
                ↓
          Incoming Frame
                ↓
        ┌───────────────┐
        │  SVMemAgent   │ ← RL 优化这个模块
        └───────────────┘
                ↓
           Frame Memory
                ↓
User Query → VideoLLM → Answer
```

它优化的是 **Memory Management**，但与 [ObjectStream](./objectstream) 不同，它的记忆单位是完整的视频帧，而不是物体或者 Token。

模型在 08:00 看到你把钥匙放在桌子上，并不知道你在 12:00 会问「我的钥匙在哪里？」。但是 Memory 容量有限，它必须在每一个时刻决定哪些画面值得记住。

之前可以用 FIFO 删除最早的画面，或者根据相似度和新颖性筛选画面。**为什么不能让模型通过下游 VideoQA 的反馈，自己学习哪些画面值得长期保留？**

## 2. Policy Network 到底是什么？

![原文 Figure 2：左侧是语义与时间分支，右侧是多次记忆更新 Rollout 和冻结 VideoLLM 打分](/svmemagent-fig2.png)

*原文 Figure 2。先看左边的 (a)、(b)，理解一次决策；再看右边的 (c)，理解一条完整轨迹怎么得到 Reward。*

**训练的 Policy 不是回答问题的语言模型，而是一个专门管理记忆的帧选择器。** 根据论文 §3.2 和 §4：

| 模块 | 具体架构 |
|---|---|
| Image Encoder | DINOv3-Base |
| Semantic Branch | 8 层 Transformer Encoder |
| Temporal Branch | 2 层 Transformer Encoder |
| Decision Head | Discard Head + Replacement Head |
| 整体参数量 | 196M |
| 训练时 Memory 容量 | 16 帧 |

### 语义分支：内容值得记吗？

假设 Memory 当前保存了 4 帧，新来了一帧 F5。每一帧通过 DINOv3 提取一个视觉特征向量。语义分支一共接收 6 个特征 Token：4 个记忆帧、1 个当前帧、1 个所有过去观测帧的平均特征。

```text
[F1] [F2] [F3] [F4] [F5] [Global Mean]
                  ↓
       8-layer Transformer Encoder
                  ↓
         ┌────────┴────────┐
         ▼                 ▼
    Discard Head     Replacement Head
      丢弃分数           替换分数
```

### 时间分支：记忆覆盖得均匀吗？

这个分支不看视觉内容，只看时间戳。例如，记忆帧来自第 1、5、10、15 秒，当前是第 20 秒。除以当前时间，得到归一化时间位置：

```text
[0.05] [0.25] [0.50] [0.75] [1.00]
                    ↓
          Positional Encoding
                    ↓
         2-layer Transformer
                    ↓
          Discard + Replace
```

即使最近一分钟的画面都很有价值，如果所有名额都给了它们，也会丢失更早的历史。**一个分支考虑信息价值，一个分支考虑时间覆盖。**

### 最终输出：一个二分类，一个 K 分类

两个分支的决策分数经过加权融合，再分别用 Sigmoid 和 Softmax 转为概率。示例：

```python
discard_prob = 0.2
replace_prob = [0.1, 0.6, 0.2, 0.1]
```

1. **丢弃还是保留？** 训练采样时有 20% 的概率丢弃 F5，80% 的概率保留。
2. **如果保留，替换谁？** 条件概率最高的是第二个槽位，替换 F2 后记忆变成 `[F1, F5, F3, F4]`。

GRPO 训练时两次动作都按概率采样。推理时，丢弃概率大于 0.5 就丢弃，否则替换概率最高的槽位。

## 3. Rollout 到底是怎么进行的？

普通 LLM GRPO 每一步采样一个文本 Token，最终生成一条回答。**SVMemAgent 每一步采样的是一个 Memory Update Action，完整走完一段视频的记忆更新过程，才是一次 Rollout。**

### 钥匙案例：同一段视频，三条不同轨迹

| Frame | 内容 |
|---|---|
| F1 | 一个人进入房间 |
| F2 | 把钥匙放在桌子上 |
| F3 | 坐在沙发上 |
| F4 | 开始看电视 |
| F5 | 拿起水杯 |
| F6 | 离开房间 |

为了方便演示，假设 Memory 只能保存 3 帧，前三帧已经填满。每次从相同状态开始，用同一个 Policy 随机采样不同的决策。

```text
Rollout 1                       Rollout 2
初始：[F1] [F2] [F3]            初始：[F1] [F2] [F3]

F4 → Discard                    F4 → Replace Slot 3
     [F1] [F2] [F3]                  [F1] [F2] [F4]

F5 → Replace Slot 2             F5 → Discard
     [F1] [F5] [F3]                  [F1] [F2] [F4]

F6 → Replace Slot 3             F6 → Replace Slot 3
     [F1] [F5] [F6]                  [F1] [F2] [F6]
```

假设第三条轨迹最终留下 `[F3, F4, F5]`。这时只有第二条轨迹还保留着放钥匙的 F2。论文实际使用的 Group Size 是 **32**。

## 4. Rollout 结束后如何计算 Reward？

现在才拿出训练数据中已经准备好的问题和答案。

```text
Question：这个人把钥匙放在哪里了？
GT Answer：桌子上。
```

将每次 Rollout 最终保留的帧和问题送给冻结的 **InternVL3.5-2B**。作者不是简单判断回答正确还是错误，而是计算正确答案的平均 Token Log Probability。原文公式（3）：

$$
R^i=\frac{1}{|y|}\sum_{j=1}^{|y|}\log P_{\mathrm{VideoLLM}}(y_j\mid y_{<j},\mathcal M_T^i,q)
$$

本质上就是正确答案的负平均 Cross Entropy Loss。某条轨迹保留的画面越有利于模型正确回答问题，它获得的 Reward 就越高。

| Rollout | 最终 Memory | Reward（示意） |
|---|---|---:|
| 1 | F1、F5、F6 | −3.2 |
| 2 | F1、F2、F6 | **−0.3** |
| 3 | F3、F4、F5 | −4.1 |

然后通过 GRPO 计算组内相对 Advantage，更新帧选择 Policy。为了避免针对某一个问题过拟合，训练时每个视频使用四个不同的问题。

**问题并不直接参与帧选择，而是通过 Reward 间接影响模型对视觉信息价值的判断。**

### DAAD：选得很不一样，得分却几乎一样怎么办？

不同 Rollout 选出的帧完全不同，Reward 却非常接近，可能是因为视频本身很静态、问题不需要视觉信息就能回答，或者不同帧包含等价的语义信息。

这时 GRPO 的组内归一化可能放大微小的奖励差异。作者提出 **Diversity-Aware Advantage Discounting（DAAD）**：当最终记忆的多样性很高、Reward 的波动却很小时，降低这一组样本的 Advantage 权重。

## 5. 实验：RL 到底带来了多少提升？

[原文 Table 4](https://arxiv.org/pdf/2609.18540#page=10)。先利用人工规则生成伪标签进行 Cold Start，然后使用 GRPO 进一步优化。以下是论文报告的综合平均分。

| 下游回答模型 | Cold Start | + GRPO | 提升 |
|---|---:|---:|---:|
| InternVL3.5-8B | 56.7 | 57.5 | +0.8 |
| Qwen3-VL-8B | 62.6 | 63.4 | +0.8 |

**RL 相对于已有启发式监督初始化的性能收益并不算特别大。** 但作者发现，经过 GRPO 训练之后，Agent 自发地倾向于保留包含文字信息的画面。没有人为规定文字必须保留，而是下游 QA 的 Reward 让模型学习到了这些信息的价值。

## 6. 和我们熟悉的 LLM GRPO 对应起来

| RL 要素 | LLM GRPO | SVMemAgent GRPO |
|---|---|---|
| Policy | LLM | 196M Frame Selector |
| Input | Prompt | 当前帧 + 历史 Memory |
| Action | 生成哪个 Token | 丢弃 / 替换哪个历史帧 |
| Action Space | Vocabulary | Discard + K 个替换位置 |
| Rollout | 生成完整回答 | 完成一系列记忆更新 |
| Rollout Result | Response | 最终保留的 Memory |
| Reward | 回答质量 | 保留的 Memory 对回答有多大帮助 |
| 更新对象 | LLM | Frame Selector |

**普通 GRPO 是让模型探索不同的文本生成轨迹，而 SVMemAgent 是让模型探索不同的记忆管理轨迹。**

对我们之前讨论的 [RL-based Token Pruning](../rl-post-training) 来说，最值得借鉴的是 Reward 设计：没有每一帧是否应该保留的直接标签，也可以利用冻结 VLM 对正确答案的预测概率来评价选择结果。论文做的是帧级记忆更新，不是 Patch 级剪枝。
