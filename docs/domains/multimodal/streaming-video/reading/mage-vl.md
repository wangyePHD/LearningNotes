---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '不是所有视觉信息都值得编码，也不是所有视觉事件都值得调用大模型。'
related: ['/domains/multimodal/lmms-lab/llava-onevision-2-5', '/domains/multimodal/lmms-lab/onevision-encoder']
---

# Mage-VL

**An Efficient Codec-Native Streaming Multimodal Foundation Model**

[论文原文](https://arxiv.org/pdf/2607.24904) ｜ [返回论文精读脑图](./) ｜ [返回流式视频理解](../)

> **Codec 决定哪些视觉信息值得计算，Gate 决定哪些视觉事件值得调用 LLM，LLM 决定具体说什么。**

## 1. Motivation：前人的什么问题没有解决？

作者在 Introduction 中提出了一个概念：**Moravec’s Paradox（莫拉维克悖论）**。

> 现有 VLM 已经能够解决复杂的数学、代码和几何推理问题，却很难像人类一样，持续、低成本地感知周围正在发生的事情，并及时做出反应。

作者认为这主要源于两个问题。

### ① 视觉感知成本太高

传统 VLM 使用在海量静态图片上预训练的视觉编码器处理连续视频。

即使只有局部发生变化，仍然需要重复编码大量背景。

**解决方案：Codec-Native Vision Encoder。**

利用 Motion Vector 和 Residual 选择值得编码的区域。这一部分继承了 [OneVision-Encoder](../../lmms-lab/onevision-encoder) 的思想。

### ② 持续感知不应该意味着持续调用大模型

假设让模型实时解说一场足球比赛。

大部分时间只是普通传球，只有部分时刻发生进球、犯规等值得解说的事件。

为什么每次视觉输入都要经过完整的 LLM，才能判断是否需要说话？

作者借鉴了人类的双系统认知机制：

```text
             Continuous Video
                     ↓
                 Mage-ViT
                     ↓
           System 1：轻量级感知
              是否需要响应？
                /       \
              No         Yes
              ↓           ↓
           继续观察    System 2：LLM
                          ↓
                       推理与生成
```

- **System 1**：快速、低成本地判断什么时候需要响应。
- **System 2**：负责复杂的语义理解、推理和语言生成。

### 与刚读完的 LLaVA-OneVision-2.5 有什么区别？

| | [LLaVA-OneVision-2.5](../../lmms-lab/llava-onevision-2-5) | Mage-VL |
|---|---|---|
| 谁决定是否说话？ | LLM 自己 | 独立的轻量级 Gate |
| 决策方式 | 预测特殊 Token | 预测事件触发概率 |
| 核心思路 | 统一感知与响应决策 | 解耦感知决策与语言生成 |

**Mage-VL 的核心动机就是：不是所有视觉信息都值得编码，也不是所有视觉事件都值得调用大模型。**

前者通过 Codec 解决，后者通过双系统架构解决。

## 2. Architecture：双系统架构

![原文 Figure 3：Gate 预测是否开口，语言解码器在触发后生成解说](/mage-vl-FrameworkV5.png)

*原文 Figure 3。*

整个模型可以拆成三个模块：

| 模块 | 解决的问题 | 核心方法 |
|---|---|---|
| Mage-ViT | What to See | Codec 筛选视觉信息 |
| System 1：Cognition Gate | When to Speak | 基于累积感知记忆的二分类决策 |
| System 2：LLM | What to Speak | 基于近期视觉窗口生成回答 |

**最核心的设计就是将 When to Speak 和 What to Speak 解耦。**

## 3. Method：具体如何实现？

### 3.1 Mage-ViT：减少视觉计算

这一部分和 OneVision-Encoder 基本是同一条路线。

![原文 Figure 2：Mage-ViT 的 Codec 引导选块](/mage-vl-dcvc_hevc_patch_selection.png)

*原文 Figure 2。*

- I-Frame：完整保留。
- P-Frame：根据 Motion Vector 和 Residual Energy 选择重要 RGB Patch。
- 使用 3D-RoPE 保留时空位置。

论文的典型配置：

| | 完整编码 | Mage-ViT |
|---|---:|---:|
| 视频帧数 | 64 | 64 |
| Visual Tokens | 16,384 | 4,096 |
| 压缩比例 | — | 75% |

另外，它不仅支持传统 HEVC，还支持神经视频编码器 DCVC-RT 提供的比特分配信息。

### 3.2 System 1：如何决定什么时候说话？

Mage-ViT 提取出的视觉特征，会进一步经过一个 **EPFE（Event-Preserving Feature Extractor，事件保持特征提取器）**。

EPFE 通过循环状态维护一份持续更新的感知记忆。

```text
Frame 1      Frame 2      Frame 3      Frame 4
   │            │            │            │
   ▼            ▼            ▼            ▼
Mage-ViT     Mage-ViT     Mage-ViT     Mage-ViT
   │            │            │            │
   ▼            ▼            ▼            ▼
 EPFE ───────► EPFE ───────► EPFE ───────► EPFE
   │            │            │            │
   ▼            ▼            ▼            ▼
 Gate         Gate         Gate         Gate
   │            │            │            │
 Silent       Silent        Speak        Silent
```

Gate 根据当前累积的感知状态 $h_t$，预测说话的概率：

$$
p_{\text{speak}}=g(h_t)
$$

当 $p_{\text{speak}}\geq\tau$ 时，就触发语言模型生成。否则继续观察。

从功能上看，它就是一个轻量级的事件触发决策器。论文中具体使用的是自回归的 Speak / Silent 状态预测。

### 3.3 System 2：触发之后，LLM 看什么？

**Gate 和 LLM 使用的历史信息并不相同。**

```text
过去 ────────────────────────────► 当前

F1 F2 F3 F4 F5 F6 ... F97 F98 F99 F100
│                                    │
└──────── 累积感知记忆 ───────────────┘
                 │
                 ▼
                Gate

                      F97 F98 F99 F100
                       └── 最近 N 段 ──┘
                               │
                               ▼
                              LLM
```

- **Gate**：利用 EPFE 维护的累积感知记忆进行决策。
- **LLM**：被触发后，只读取最近 N 个视觉片段组成的滑动窗口，结合文本提示生成回答。

感知记忆并不会直接送入 LLM。

例如足球比赛：

- Gate 发现当前发生了值得解说的事件。
- 随即调用 LLM。
- LLM 根据最近一段比赛画面进行解说。

这种设计避免了每次响应时重新处理整个历史视频，但也限制了语言模型直接回顾久远事件的能力。

## 4. Training：Gate 是怎么训练出来的？

### 4.1 如何构造训练数据？

![原文 Figure 5：从带时间戳的 Caption 构造 Gate 监督信号](/mage-vl-Streaming_Data_V6.png)

*原文 Figure 5。*

作者已经拥有大量带时间戳的视频 Caption 数据。例如：

| 开始时间 | 结束时间 | Caption |
|---|---|---|
| 2s | 4s | 球员开始带球突破 |
| 7s | 9s | 球员完成射门 |
| 11s | 13s | 观众开始欢呼 |

作者将这些数据直接转换为 Gate 的监督标签。

```text
时间        Gate Label

0s          Silent
1s          Silent
2s          Speak    ← Caption 开始
3s          Silent
4s          Silent
5s          Silent
6s          Silent
7s          Speak    ← Caption 开始
8s          Silent
9s          Silent
10s         Silent
11s         Speak    ← Caption 开始
```

- Caption 开始的时间戳：正样本 Speak。
- 其他候选时间戳：负样本 Silent。

所有样本都满足因果约束，决策时不能看到未来画面。最终构造了约 **335 万条流式训练样本**。

### 4.2 训练哪些模块？

Mage-VL 整体多模态训练共五个阶段。

| 阶段 | 训练目标 |
|---|---|
| Stage 1 | 图文描述与多模态对齐 |
| Stage 2 | 多模态指令学习 |
| Stage 3 | 扩展时间感知范围 |
| Stage 4 | Codec 长视频理解 |
| **Stage 5** | **训练主动响应 Gate** |

最值得注意的是第五阶段。

| 模块 | 训练状态 |
|---|---|
| Mage-ViT | 🔒 Frozen |
| EPFE | 🔒 Frozen |
| Qwen3-4B | 🔒 Frozen |
| Cognition Gate | 🔥 Trainable |

**作者不需要重新训练整个多模态大模型，只训练轻量级的 Cognition Gate，就可以为已有模型增加主动响应能力。**

### 4.3 Loss 是什么？

Stage 5 没有使用 RL，而是直接使用带有类别权重的交叉熵。

$$
\mathcal L_{\text{gate}}
=-\sum_t w_{g_t}\log p_\theta(g_t\mid g_{<t},M_{\text{per}})
$$

其中：

- $g_t\in\{\text{silent},\text{speak}\}$：当前时刻的决策标签。
- $g_{<t}$：之前的 Gate 决策。
- $M_{\text{per}}$：累积的感知记忆。
- $w_{g_t}$：类别权重。

为什么需要类别权重？因为绝大多数时间都不需要说话，Silent 样本远多于 Speak 样本。

这和我们上一篇 LLaVA-OneVision-2.5 中讨论的 Silence Imbalance 是同一个问题。

## 5. Experiments：这个 Gate 真的有效吗？

重点看原文 Table 6，作者在 SoccerNet-Caption 足球解说数据集上测试响应时机。

| 方法 | TriggerAcc | TimVal | F1 |
|---|---:|---:|---:|
| StreamMind | 52.18 | 47.36 | — |
| JoyAI-VL-Interaction-9B | **97.98** | 19.25 | 3.55 |
| Mage-VL-4B | 79.21 | **55.54** | **16.35** |

JoyAI 的准确率高达 97.98%，但 F1 只有 3.55%。

原因是 Speak 和 Silent 严重不平衡，模型即使绝大多数时候都保持沉默，也能获得非常高的分类准确率。

因此作者还使用 TimVal，平衡评价说话和沉默两种决策。Mage-VL 在这些更关注类别平衡的指标上表现更好。

但 F1 只有 16.35%，说明准确判断响应时机仍然是一个远没有解决的问题。

## 6. Limitations：它还有什么问题？

### ① Caption 开始时间不一定等于最佳响应时间

视频描述从某一时刻开始，并不意味着模型在那个时刻就应该说话。

例如足球射门刚刚开始，模型可能还不知道最终是否进球。所以，直接使用 Caption 时间戳作为决策监督存在局限。

### ② Gate 和 LLM 是分开优化的

Gate 只学习当前是否符合 Speak 标签。但是它并不知道：

- LLM 最终生成的回答是否正确？
- 现在说话是否太早？
- 等待一秒是否能够获得更充分的证据？

这正是后续引入 [RL Post-training](../rl-post-training) 的潜在切入点。

### ③ 长期记忆不能直接用于回答

Gate 虽然拥有持续更新的感知记忆，但 LLM 生成时只使用近期滑动窗口。

如果用户询问很久之前发生的事件，就需要额外的长期记忆或检索机制。

### 与 LLaVA-OneVision-2.5 的本质区别

| | LLaVA-OneVision-2.5 | Mage-VL |
|---|---|---|
| 视觉编码 | Codec | Codec |
| 谁决定何时说话 | LLM | Cognition Gate |
| 谁负责回答 | LLM | LLM |
| 决策机制 | 特殊 Token | 独立门控 |
| 决策训练 | 公开代码提供状态 Token 监督 | 加权交叉熵 |
| 是否需要持续运行完整 LLM 做决策 | 是，语言模型参与状态预测 | 否 |
| 核心思想 | 统一建模 | 双系统解耦 |

Token 压缩只解决了持续观察的成本，而 Gate 进一步解决了持续决策的成本。

## 读后问答

### 训练主动响应 Gate 时，模型的输入输出是什么？

我们直接从 **Stage 5 训练时的一次 Forward** 来理解。假设现在有一段足球比赛视频，进行到第 10 秒，球员刚刚射门。

```text
Video Stream (0~10s)
         │
         ▼
     Mage-ViT 🔒
         │
         ▼
       EPFE 🔒
         │
         ▼
 Perception Memory + 历史 Gate 决策
         │
         ▼
  Cognition Gate 🔥
         │
         ▼
   [Silent, Speak]
     0.12    0.88
         │
         ▼
   Cross Entropy
         ▲
         │
    GT = Speak
```

🔒 冻结，🔥 参与训练。概率为示例。

| | 内容 |
|---|---|
| Input | 截至当前时刻的累积视觉感知记忆，以及历史 Gate 决策 |
| Output | 当前时刻 Silent / Speak 的概率分布 |
| GT | 根据 Caption 时间戳构建的二值标签 |
| Loss | Weighted Cross Entropy |
| 训练参数 | Cognition Gate |

**Gate 不需要生成「球员正在射门」这句话，它只需要预测现在应不应该说话。**

#### 一个完整训练样本是什么样的？

假设视频有 5 个候选决策时刻：

| 时间 | 画面 | Gate 输入 | Gate GT |
|---|---|---|---|
| t1 | 普通传球 | $M_1$ | Silent |
| t2 | 普通传球 | $M_2$ + 历史决策 | Silent |
| t3 | 球员射门 | $M_3$ + 历史决策 | Speak |
| t4 | 足球飞行 | $M_4$ + 历史决策 | Silent |
| t5 | 足球入网 | $M_5$ + 历史决策 | Speak |

其中 $M_t$ 是 EPFE 根据历史和当前视觉特征维护的感知记忆。模型需要预测的目标序列就是：

```python
labels = [0, 0, 1, 0, 1]

# 0 = Silent
# 1 = Speak
```

它是一个具有时间依赖的二分类问题，而不是普通的文本生成问题。

#### 训练代码大概是什么样的？

按照论文的描述，可以抽象为以下伪代码：

```python
# 冻结已有模型
mage_vit.requires_grad_(False)
epfe.requires_grad_(False)
llm.requires_grad_(False)

# 只训练 Gate
gate.requires_grad_(True)

memory = None
loss = 0

for t in range(T):
    with torch.no_grad():
        # 提取当前视觉特征
        features = mage_vit(video_windows[t])

        # 更新累积视觉记忆
        memory = epfe(features, memory)

    # 预测当前时刻是否应该说话
    logits = gate(memory, labels[:t])

    # 二分类监督
    loss += weighted_cross_entropy(logits, labels[t])

loss.backward()
optimizer.step()
```

这是帮助理解的伪代码，历史标签输入采用 Teacher Forcing 示意，并非作者公开的具体训练实现。

#### 那 Caption 的文本内容参与训练吗？

**在 Stage 5 的 Gate 优化中，论文给出的 Loss 并不直接监督 Caption 文本生成。**

例如：

```text
GT Caption:
[10s - 12s] 球员突然起脚射门

Gate Target:
10s → Speak
```

至于具体生成什么内容，则依赖之前四个阶段训练好的 VLM。推理时：

```text
Gate → Silent → 不调用 LLM 进行主动解说

Gate → Speak  → 最近 N 段视觉 Token + Prompt
                         ↓
                    Frozen LLM
                         ↓
                  球员突然起脚射门
```

论文没有详细披露 Gate 内部网络的具体层数、Hidden Dimension，以及 EPFE 的完整结构，因此不能直接断定它就是一个简单的 MLP 分类头。

**Stage 5 在一个已经具备视频理解能力的冻结 VLM 旁边，额外训练一个具有历史感知能力的事件触发器。它只学习 When to Speak，不再学习 What to Speak。**

### 它没有交互吗？就是模型自己决定什么时候说话？

要区分两种交互模式。

#### 1. 主动响应（Proactive）

不需要用户每次提问，模型持续观察，自主决定什么时候说话。

```text
Video Stream → Gate → Speak / Silent
                         ↓
                        LLM
```

例如足球比赛解说，模型自己判断什么时候值得解说。**这是 Mage-VL 的 Gate 主要解决的问题。**

#### 2. 用户交互（Reactive）

用户仍然可以随时插入问题，由模型进行回答。

```text
Video Stream + User Query → LLM → Answer
```

论文 §4.1 明确提到：

> A text query may be inserted at any time, whereas proactive responses are controlled by the cognition gate.

也就是说，它同时支持用户主动提问和模型主动响应。

不过，**从论文给出的 Gate 训练公式来看，它并没有显式将用户指令作为条件。**

| 场景 | 决策依据 |
|---|---|
| 足球比赛自动解说 | 当前是否发生值得解说的事件 |
| 用户要求「等梅西进球时提醒我」 | 当前事件是否满足用户指定的条件 |

前者是 **Event-driven**，后者是 **Instruction-conditioned**。

Mage-VL 的 Gate 主要体现了前者，论文并未充分证明后者的能力。

**事件重要性不等于用户关心的重要性。**
