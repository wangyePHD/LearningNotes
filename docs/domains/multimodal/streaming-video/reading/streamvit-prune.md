---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '它的核心就是 Attention Importance + Temporal Novelty + Progressive Pruning。'
related: ['/domains/multimodal/streaming-video/reading/stc', '/domains/multimodal/lmms-lab/tilestream', '/domains/multimodal/streaming-video/rl-post-training']
---

# StreamViT-Prune（SVP）

**Causal Token Reduction Inside Vision Transformers for Efficient Streaming Video-LLMs**

2026.12.03 ｜ 上海交通大学 Guo Lu 团队 ｜ [论文原文](https://arxiv.org/pdf/2612.05508) ｜ [全链路时间轴](./#pipeline) ｜ [方法脑图](./#mindmap)

## 1. Position：在整个系统的哪个位置优化？

```text
          Video Stream
                ↓
          Patch Embedding
                ↓
        ┌───────────────┐
        │      ViT      │
        │               │
        │  Layer 1      │
        │     ...       │
        │  Layer 13     │ ← Pruning
        │     ...       │
        │  Layer 17     │ ← Pruning
        │     ...       │
        │  Layer 21     │ ← Pruning
        └───────────────┘
                ↓
            Projector
                ↓
        Weighted Pooling  ← 再次压缩
                ↓
              LLM
```

**它主要在 ViT 内部进行渐进式 Token 剪枝，随后在进入 LLM 前进一步压缩。**

整个方法 Training-free，不需要额外训练。

## 2. Motivation：为什么需要这篇工作？

作者直接针对我们之前读过的 [STC](./stc) 提出了质疑。

![STC 特征复用与 SVP 剪枝对比](/streamvit-prune-fig1.png)

*原文 Figure 1。*

还记得 STC-Cacher 吗？

它是将当前帧中变化较小区域的特征，替换成参考帧的缓存特征。

但作者认为存在一个问题：

**复用历史特征可能导致当前视觉表征与真实画面不一致。**

例如一张桌子上原来放着一个杯子，现在杯子被拿走了，但模型没有正确识别出这个区域的变化，就可能继续复用之前杯子的视觉特征。

因此作者提出：

> 既然历史视觉信息已经保存在 Streaming Context 中，为什么还要将历史特征重新填充到当前帧？

不如直接删除当前帧中冗余的 Token，只保留有价值的信息继续计算。

```text
STC-Cacher：

100 Tokens
    ↓
25 个重新计算 + 75 个复用
    ↓
100 Tokens


StreamViT-Prune：

100 Tokens
    ↓
删除 75 个冗余 Token
    ↓
25 Tokens 继续计算
```

以上是简化示意。

**STC 是 Reuse，SVP 是 Prune。**

## 3. Method：三个核心技术点

![SVP 整体架构：ViT 内渐进式剪枝，Projector 后空间感知加权池化](/streamvit-prune-fig2.png)

*原文 Figure 2，整体架构。*

### 技术点一：Progressive Token Pruning

作者没有在第一层就进行剪枝，因为浅层视觉特征还不够成熟，难以可靠地判断 Token 的重要性。

通过分析不同层的 Attention 分布，作者发现第 13 层之后，不同 Attention Head 对重要区域的判断趋于一致。

因此默认从第 13 层开始，每隔四层剪枝一次。

```text
ViT Layer 1~12     ████████████████
         ↓
ViT Layer 13       ████████████
         ↓
ViT Layer 17       ████████
         ↓
ViT Layer 21       ████
         ↓
Final Pooling      ██
```

示意图中，Token 数量逐步减少。

在执行剪枝的层中：

- 当前 Token 先参与 Self-Attention。
- 根据重要性选择 Top-K。
- 被删除的 Token 不再参与当前层 MLP 和后续 Transformer 层的计算。

### 技术点二：如何判断 Token 的重要性？

这是最值得关注的部分。

作者使用两个指标。

#### ① Attention Importance：空间重要性

一个 Token 被其他 Token 关注得越多，认为它越重要。

例如：

```text
背景墙壁    Attention Score = 0.1
桌子        Attention Score = 0.3
人脸        Attention Score = 0.8
篮球        Attention Score = 0.9
```

具体通过统计不同 Attention Head 中，每个 Token 接收到的平均注意力计算。

#### ② Temporal Novelty：时间新颖性

作者维护了一个历史特征库，默认保存最近两帧中被保留的 Token 特征。

对于当前帧的一个 Token，在历史特征库中寻找与它最相似的 Token。

$$
u_i=1-\max_{b\in B}\cos(\phi_i,b)
$$

其中，$\phi_i$ 是当前 Token 在多个 Attention Head 上取平均后的 Key 特征。

- 如果历史中存在非常相似的 Token，说明信息比较冗余。
- 如果历史中找不到相似的 Token，说明可能出现了新信息。

注意，这里和 STC-Pruner 有一个非常重要的区别。

| | STC-Pruner | StreamViT-Prune |
|---|---|---|
| 历史表示 | 历史特征均值 | 历史 Token 集合 |
| 比较对象 | 历史特征中心 | 历史中最相似的 Token |
| 核心问题 | 你和平均特征有多不同？ | 你之前有没有出现过？ |

还记得我们之前讨论过 STC 的人脸案例吗？

一个人坐在办公室里面一个小时，他的人脸一直与背景均值差异很大。

- STC：人脸可能持续获得较高的新颖性分数。
- SVP：历史特征库中已经存在相似的人脸特征，因此时间新颖性较低。

**SVP 在这方面更接近真正的新增信息判断。**

#### ③ 最终打分

将两个分数分别归一化，然后平均：

$$
S_i=
\frac{1}{2}\operatorname{Norm}(a_i)
+
\frac{1}{2}\operatorname{Norm}(u_i)
$$

再进行跨剪枝层的分数平滑，保留 Top-K Token。

参考帧则使用当前帧内的代表性来替代时间新颖性，同时周期性重置历史特征库。

### 技术点三：Spatial-Aware Weighted Pooling

经过 ViT 内部的渐进剪枝，作者并不直接将剩余 Token 全部送入 LLM。

而是保留一个相对较大的候选集合，再进行一次空间感知的加权池化。

例如最终预算为 20 个 Token：

```text
ViT Pruning
     ↓
80 个候选 Token
     ↓
  Projector
     ↓
Spatial-Aware Pooling
     ↓
20 个最终 Token
     ↓
    LLM
```

为什么不直接选出分数最高的 20 个？

因为这些 Token 可能全部集中在画面的某一个区域，例如人脸，导致其他区域的视觉信息全部消失。

作者将原始空间网格划分成若干区域：

- 每个仍有候选 Token 的区域至少分配一个输出名额。
- 重要区域可以分配更多名额。
- 区域内通过加权池化聚合特征。

这个思想是不是和 [TileStream](../../lmms-lab/tilestream) 很相似？

区别是：

| | TileStream | SVP |
|---|---|---|
| 合并位置 | RGB 空间 | Feature 空间 |
| 合并依据 | Codec Bit-cost | Attention + Novelty |
| 合并时机 | ViT 之前 | ViT 和 Projector 之后 |
| 空间覆盖 | 完整画面 | 保留仍有候选 Token 的区域 |

## 4. Experiments：比 STC 好吗？

原文 Table 3，在 LLaVA-OneVision-7B 上，最终保留 10% 视觉 Token 的配置：

| 方法 | Visual GFLOPs ↓ | ViT 延迟 ↓ | 流式平均得分 ↑ |
|---|---:|---:|---:|
| ReKV 原始模型 | 1283.6 | 34.3 ms | 60.8 |
| STC | **840.5** | 29.8 ms | 52.6 |
| **SVP** | 982.1 | **28.0 ms** | **56.6** |

延迟按每四帧测量。

相比 STC：

- 准确率得分提高 **4.0 个点**。
- ViT 实际编码延迟更低。
- 但理论计算量反而更高。

再次说明，**FLOPs 更低不一定意味着实际运行速度更快。**

## 5. 对我们的研究有什么启发？

我觉得这篇最值得关注的是，它依旧存在大量人工设计的决策。

| 决策 | 作者的方案 |
|---|---|
| 从哪一层开始剪枝？ | 第 13 层 |
| 每隔多少层剪枝？ | 每 4 层 |
| 历史对比多少帧？ | 2 帧 |
| 如何融合重要性和新颖性？ | 0.5 + 0.5 |
| 候选 Token 数量 | 最终预算的 4 倍 |
| 如何选择 Token？ | Top-K |

这和你之前提出的 [RL-based Token Pruning](../rl-post-training) 非常契合。

---

**一句话总结这篇工作：**

STC 认为历史特征有价值，因此应该复用；SVP 认为历史信息已经存在于上下文中，因此当前帧只需要编码重要且新颖的信息。

它的核心就是 **Attention Importance + Temporal Novelty + Progressive Pruning**。
