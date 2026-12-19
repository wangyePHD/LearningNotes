---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '能否将 Codec 提供的先验信息，作为整个流式视频理解系统统一的决策依据？'
related: ['/domains/multimodal/streaming-video/reading/stc', '/domains/multimodal/lmms-lab/llava-onevision-2']
---

# CoTAC

**Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding**

2026.12.03 ｜ 哈尔滨工业大学 ｜ [论文](https://arxiv.org/abs/2612.05248) ｜ [GitHub](https://github.com/Yinghao-Pro/CoTAC) ｜ [返回流式视频理解](../) ｜ [全链路时间轴](./#pipeline)

> **一句话总结：动态地采样，分类地筛选，有区别地记忆。**

## 1. Motivation：为什么要做这篇工作？

我们先不看方法，从作者发现的问题开始。

### 1.1 现有 Streaming Video Understanding 存在什么问题？

经过前面八篇论文的学习，我们已经非常熟悉整个流式视频理解的 Pipeline。

```text
         Video Stream
               ↓
        Frame Sampling
               ↓
              ViT
               ↓
         Visual Tokens
               ↓
          LLM Prefill
               ↓
           KV Cache
               ↓
            Answer
```

随着视频持续输入，视觉 Token 不断累积，导致显存占用和推理延迟不断增加。

因此，之前很多工作都在研究如何压缩 KV Cache、如何管理历史记忆。

**但是作者发现，这些方法存在三个问题。**

### 1.2 问题一：压缩发生得太晚了

![CoTAC Motivation](/cotac-fig1.png)

*原文 Figure 1，传统流式视频理解方法与 CoTAC 的对比。*

假设我们有 100 帧视频，其中存在大量重复信息。

传统的 Memory Compression 方法：

```text
100 Frames
    ↓
   ViT                 ← 已经付出了计算成本
    ↓
19600 Visual Tokens
    ↓
LLM Prefill            ← 已经付出了计算成本
    ↓
 KV Cache
    ↓
Compression            ← 到这里才开始压缩
    ↓
保留 6000 Tokens
```

虽然最终将 Memory 控制在了固定容量内，但前面大量冗余的 ViT Encoding 和 LLM Prefill 已经执行完毕。

**删除已经计算过的信息，并不能追回之前付出的计算成本。**

因此作者希望将冗余判断尽可能前移。

这个出发点其实和我们刚读完的 [STC](./stc) 非常相似。

### 1.3 问题二：固定采样率无法适应视频的信息密度

假设现在有一段 30 秒的视频。

```text
0~10s          10~20s          20~30s

人物静坐         激烈运动         人物静坐
```

传统流式视频理解通常采用固定 FPS 进行采样。

例如每两秒采样一帧：

```text
|● ● ● ● ●|● ● ● ● ●|● ● ● ● ●|
```

三个时间段获得相同的采样预算。

但实际上，我们更希望：

```text
|●       ●|●●●●●●●●●●●|●       ●|
```

**相同的采样预算，应该更多地分配给信息密度高的时间段。**

这时候你可能会问：

这不是 [LLaVA-OneVision-2](../../lmms-lab/llava-onevision-2) 的 Adaptive GOP 已经解决的问题吗？

是的，但是还记得它的阈值公式吗？

$$
\theta=\frac{\text{Total Bit-cost}}{\text{Target GOP Number}}
$$

它需要提前获得完整视频的统计信息。

而在流式视频理解中：

```text
过去           当前             未来
───────────────│────────────────
               ↑
          只能看到这里
```

模型无法知道未来的信息量。

因此，作者需要解决的问题是：

> **如何在严格因果、不知道未来视频内容的情况下，实现自适应采样？**

### 1.4 问题三：不同性质的 Token 不应该采用相同的压缩策略

这是我认为这篇论文最值得关注的动机。

假设现在有一个老师正在黑板前讲课。

```text
┌────────────────────────────┐
│                            │
│   E = mc²          👨      │
│                            │
│   x² + y² = 1      👕      │
│                            │
└────────────────────────────┘
```

画面中实际上存在三类视觉信息：

| 区域 | 信息类型 | 特点 |
|---|---|---|
| 老师的手和身体 | Dynamic | 持续发生运动 |
| 黑板上的数学公式 | Static Details | 静止但具有丰富细节 |
| 空白墙壁 | Background | 静止且信息量低 |

如果只是根据运动信息筛选 Token，就可能把非常重要的数学公式删除掉。

而且，这三种信息在历史记忆中也有不同的冗余模式。

**静态信息：**

```text
t1：E = mc²
t2：E = mc²
t3：E = mc²
t4：E = mc²
```

相同位置、相同内容，保留具有代表性的信息即可。

**动态信息：**

```text
t1：老师拿起粉笔
t2：老师抬起手
t3：老师开始写字
t4：老师放下粉笔
```

这里需要保留动作演化过程，不能简单地按照静态信息的方式去重。

因此，作者认为：

**不同类型的视觉 Token，不仅应该采用不同的筛选策略，还应该采用不同的记忆压缩策略。**

这就是论文标题中 **Token Triage（Token 分类分治）** 的来源。

### 1.5 作者的核心研究问题

论文 Introduction 中有一句非常明确的话：

> Can codec priors serve as unified decision signals throughout the entire streaming video understanding pipeline?

能否将 Codec 提供的先验信息，作为整个流式视频理解系统统一的决策依据？

```text
                Codec Priors
                      │
       ┌──────────────┼──────────────┐
       ▼              ▼              ▼
 Frame Sampling  Token Selection  KV Compression
       │              │              │
   什么时候看？      看什么？        记住什么？
```

而且作者希望整个方法满足：

- **Training-free**：无需额外训练。
- **Strictly Causal**：不依赖未来信息。
- **Plug-and-play**：可以直接应用于已有的多模态模型。

### 1.6 和我们之前读过的工作有什么区别？

| 工作 | 主要解决的计算瓶颈 |
|---|---|
| OneVision-Encoder | 视觉输入的冗余 |
| STC-Cacher | ViT 内部的重复计算 |
| STC-Pruner | LLM Prefill 的 Token 冗余 |
| **CoTAC** | **视频采样、Token 筛选、历史 KV Cache 的联合优化** |

**STC 的出发点是通过 Profiling 找到两个计算瓶颈，分别进行优化。**

**CoTAC 的出发点是发现 Codec 中已有的信息，可能不仅可以用于视觉编码，还可以贯穿整个流式视频理解链路。**

这就是这篇论文的核心动机。

而且它与你昨天提出的 Idea 非常契合：作者通过人工规则联合控制多个决策环节，而你想进一步研究的是，能否让模型自己学习这些决策。

## 2. Method：CoTAC 在整个系统中的位置

![原文 Figure 2：比特触发的非均匀采样、Token 分类筛选和分类型 KV Cache 压缩](/cotac-fig2.png)

*原文 Figure 2。CoTAC 不需要额外训练，不依赖未来帧，也不改变 LLM 的回答机制。*

| 介入位置 | 做了什么 | 节省什么 |
|---|---|---|
| ViT 之前 | 自适应帧采样 | ViT Encoding 计算量 |
| ViT 之后、LLM Prefill 之前 | 分类筛选视觉 Token | LLM Prefill 计算量 |
| KV Cache 内部 | 分类压缩历史信息 | 历史显存占用 |

### ① 什么时候看？

I 帧作为完整的场景参考，始终保留。对 P 帧，累积的编码比特数达到阈值，或当前帧的编码开销突然升高，就发起采样请求。只有 Token 余额足够时才批准。静态场景少采样，动态场景多采样，长期预算仍然受控。

**Bit Pool 决定有没有必要看，Token Budget 决定有没有资源看。** 与 LLaVA-OneVision-2 不同，CoTAC 用已经看到的帧更新统计量，不需要先看完整段视频。

### ② 看什么？

用运动矢量和纹理把画面分成三类。回到黑板前讲课的例子：老师的手是动态区域，黑板上的公式是静态细节，空白墙壁是背景。背景保留少量代表，剩余名额分给动态区域和静态细节，在各自类别内筛选重要 Token。

**选帧和选 Token 是两件事。** 按附录 Algorithm 1，区域可以提前分类，但被采样的 P 帧仍要经过 ViT，再对编码后的 Token 做最终筛选。这里节省的是 LLM Prefill，不是跳过这些块的 ViT 计算。

### ③ 记住什么？

- **静态记忆**：按空间位置比较历史特征，重复出现的同一条公式不需要每帧都存。
- **动态记忆**：把每帧的动态 Token 组织成动作序列，优先删除冗余的中间状态，尽量保留动作的起止和关键变化。

输入端限制的是**每秒流入多少 Token**，记忆端限制的是**历史总共能存多少 Token**。论文实验将视觉 KV Cache 预算设为 6,000 个 Token。

## 3. 和 STC 的区别

- **[STC](./stc)**：一帧已经决定要看了，如何减少这一帧的计算量？
- **CoTAC**：这一帧有没有必要看？看完之后哪些信息值得传递？传递之后哪些信息值得长期保存？

**后续思考**：CoTAC 已经尝试联合优化采样、Token 筛选和记忆管理，但这些决策仍然依赖人工规则。能否通过 RL 学习这些决策？
