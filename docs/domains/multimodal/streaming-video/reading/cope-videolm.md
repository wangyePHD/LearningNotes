---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '第一阶段解决「如何表达变化」，第二阶段解决「如何理解变化」。'
related: ['/domains/multimodal/lmms-lab/onevision-encoder']
---

# CoPE-VideoLM

**Leveraging Codec Primitives For Efficient Video Language Modeling**

2026.02 ｜ Microsoft、Stanford、ETH Zürich ｜ [论文原文](https://arxiv.org/pdf/2602.13191) ｜ [项目主页](https://microsoft.github.io/CoPE/) ｜ [返回论文精读脑图](./)

> **第一阶段解决「如何表达变化」，第二阶段解决「如何理解变化」。**

这篇论文非常适合接在 OneVision-Encoder 后面阅读，因为它提出了一个更进一步的问题：

> **既然视频编码器已经将视频分解成了关键帧、运动矢量和残差，为什么还需要将其还原成 RGB，再交给视觉编码器理解？**

我们先明确三篇工作的区别：

| 工作 | Codec 信息的用途 | 实际编码的内容 |
|---|---|---|
| [GRT](../#grt) | 通过 SSIM 检测变化 | RGB Patch |
| [OneVision-Encoder](../../lmms-lab/onevision-encoder) | 利用运动和残差选择 Patch | RGB Patch |
| **CoPE-VideoLM** | **直接学习运动和残差的表征** | **RGB + Motion + Residual** |

前两篇是选择哪些 RGB 信息值得编码，这一篇则开始改变视觉信息的表示形式。

## 1. Motivation：前人的什么问题没有解决？

以传统 VideoLM 为例。

一段视频原本已经经过了压缩，存储在 MP4 文件中。

```text
原始视频
    ↓
Video Codec
    ↓
I-Frame + Motion Vector + Residual
    ↓
Video Decoder
    ↓
完整 RGB Frames
    ↓
Vision Encoder
    ↓
Visual Tokens
    ↓
LLM
```

作者认为这里存在一个不合理的地方：

**视频编码器已经花费计算资源消除了时间冗余，但 VideoLM 却先将冗余恢复出来，然后重新进行视觉编码。**

即使是 OneVision-Encoder，也仍然需要获取被选中区域的 RGB 内容。

CoPE-VideoLM 希望直接利用压缩域（Compressed Domain）中的信息：

```text
I-Frame ──────────────► Vision Encoder
                              │
Motion Vector ──┐             │
                ├──► Δ-Encoder│
Residual ───────┘             │
                     │        │
                     └────┬───┘
                          ▼
                         LLM
```

也就是说：

- 完整场景由 I-Frame 提供。
- 场景发生的变化由 Motion Vector 和 Residual 提供。
- 不再需要对每个 P-Frame 进行完整的 RGB 视觉编码。

它希望同时降低两个阶段的计算成本：

1. **Vision Encoder**：减少完整 RGB 帧的编码次数。
2. **LLM Prefill**：减少进入 LLM 的视觉 Token 数量。

这一点和上一篇 OneVision-Encoder 不同，**CoPE-VideoLM 明确以实际推理加速为目标。**

## 2. Architecture：整体架构

![CoPE-VideoLM Pipeline](/cope-videolm-pipeline.png)

*论文 Figure 2，整体架构。*

从下往上看，整个模型分为三部分。

### 2.1 I-Frame：传统视觉编码器

图中绿色部分。

作者采用已有的 LLaVA-Video-7B 作为基础模型，其中：

- Vision Encoder：SigLIP
- Language Model：Qwen2-7B

每个 I-Frame 使用原有的视觉编码器，产生 196 个视觉 Token。

$$
X_I^{(t)}=\phi_{\mathrm{RGB}}(I^{(t)})
$$

这部分负责提供完整的视觉语义信息。

### 2.2 P-Frame：新增的 Δ-Encoder

图中蓝色部分，这是整篇论文最核心的创新。

每个 P-Frame 不再经过 SigLIP，而是使用两个输入：

- Motion Vector，记为 $\tau$。
- Residual，记为 $\delta$。

通过一个轻量级的 Δ-Encoder 产生 8 个 Token。

$$
X_P^{(t)}=\phi_\Delta(\tau^{(t)},\delta^{(t)})
$$

| | I-Frame | P-Frame |
|---|---|---|
| 输入 | RGB | Motion + Residual |
| Encoder | SigLIP | Δ-Encoder |
| Token 数量 | 196 | 8 |
| 负责内容 | 完整画面 | 画面变化 |

一个 P-Frame 的核心视觉 Token 数量只有 I-Frame 的约 4.1%。

### 2.3 LLM：交错输入视觉 Token

作者按照时间顺序将两种 Token 拼接起来。

```text
[I-Frame] [P1] [P2] [P3] ... [P7] [I-Frame]
   196      8    8    8        8      196
    └──────────────────────────────────┘
                       ↓
                   Qwen2-7B
                       ↓
                     Answer
```

LLM 的架构不需要改变。

但这里自然会产生一个问题：

**原来的 LLM 接触的都是 RGB 视觉 Token，现在突然加入 Motion 和 Residual Token，它怎么能看懂？**

这就是作者后面专门设计两阶段训练的原因。

## 3. Method：数据到底经过了哪些处理？

### 3.1 首先理解视频压缩的数学形式

一张 P-Frame 可以理解为：

$$
F_t=\operatorname{Warp}(F_{t-1},\tau_t)+\delta_t
$$

其中：

- $F_{t-1}$：之前的参考画面。
- $\tau_t$：运动矢量。
- $\delta_t$：运动补偿之后的预测残差。

例如一个篮球从左向右移动：

```text
上一帧             当前帧

□ □ □ □ □         □ □ □ □ □
□ ● □ □ □   ──►   □ □ □ ● □
□ □ □ □ □         □ □ □ □ □
```

传统视频解码器利用参考画面和运动信息恢复当前画面。

CoPE 的想法则是：

**既然这些信息足以恢复完整 RGB，是否也可以直接用来恢复模型理解画面所需要的语义信息？**

不一定非要经过像素重建这个中间步骤。

### 3.2 P-Frame Fusion：如何进行时间下采样？

这里有一个之前 OneVision-Encoder 没有重点面对的问题。

假设原始视频是 30 FPS。

传统 RGB 视频理解模型可以直接每秒抽取一帧：

```text
F1 F2 F3 ... F30 F31 F32 ... F60 F61
↑                 ↑                ↑
```

但是 Motion Vector 和 Residual 存在帧间依赖。

```text
F1 → F2 → F3 → ... → F30 → F31
```

如果直接跳过中间 29 帧，F31 的运动矢量描述的是相对于其参考帧的变化，而不是直接描述相对于 F1 的变化。

所以作者引入了 **P-Frame Fusion**。

将连续 $s$ 个 P-Frame 的运动和残差信息融合，使其能够表达跨越多个时间步的累计变化。

```text
原始：

I → P1 → P2 → P3 → ... → P30
    └──────────────────────┘
                ↓
              Fusion
                ↓
融合后：

I ───────► P_fused
```

论文默认配置：

| 参数 | 设置 |
|---|---:|
| 视频编码格式 | MPEG-4 |
| 原始 FPS | 30 |
| GOP Size | 240 帧 |
| 每个 GOP 时长 | 8 秒 |
| Fusion Window | 30 |
| 有效 FPS | 1 |

因此，8 秒视频在最紧凑配置下表示为：

```text
I    P    P    P    P    P    P    P
│    │    │    │    │    │    │    │
0s   1s   2s   3s   4s   5s   6s   7s
```

这里的 P 已经是融合之后的变化信息，而不是原始视频中的单个 P-Frame。

**这一步解决的是如何在压缩域中进行时间下采样。**

### 3.3 Δ-Encoder：如何将 Motion 和 Residual 转换成 Token？

![Delta Encoder](/cope-videolm-delta_encoder.png)

*论文 Figure 3，Δ-Encoder 及其预训练架构。*

先只看中间的 Δ-Encoder，右边两个 Transformer 是预训练时的辅助模块，稍后再讲。

它包含两条独立分支。

#### ① Motion Branch

Motion Vector 本质上是描述空间位移的数值信息，因此作者使用 MLP 提取局部特征。

```text
Motion Vectors
      ↓
     MLP
      ↓
Motion Features
      ↓
Motion Transformer ← 4 Learnable Queries
      ↓
4 Motion Tokens
```

原文公式（5）：

$$
\tau_{\mathrm{tok}}^{(t)}
=
\theta_{\mathrm{motion}}
\big(\operatorname{MLP}(\tau^{(t)})\big)
$$

这里可以将 4 个 Learnable Queries 理解为 4 个可学习的信息聚合器。

它们通过 Attention 从整个运动特征网格中提取有用的信息。

#### ② Residual Branch

与 Motion Vector 不同，Residual 是具有空间结构的残差图像。

因此作者采用轻量级 CNN，即 ResNet-18。

```text
Residual Image
      ↓
   ResNet-18
      ↓
Residual Features
      ↓
Residual Transformer ← 4 Learnable Queries
      ↓
4 Residual Tokens
```

原文公式（6）：

$$
\delta_{\mathrm{tok}}^{(t)}
=
\theta_{\mathrm{residual}}
\big(\operatorname{ResNet}(\delta^{(t)})\big)
$$

最终：

```text
4 Motion Tokens + 4 Residual Tokens
                 ↓
             8 Δ-Tokens
```

整个 Δ-Encoder 额外引入的参数量不到 **15M**。

相比 7B 的语言模型非常小。

### 3.4 最终能够节省多少 Token？

我们按照一个 8 秒的视频片段来计算。

传统 LLaVA-Video 在 1 FPS 下需要编码 8 张 RGB 图片：

$$
8\times196=1568
$$

CoPE 使用一个 I-Frame 和七个融合后的 P-Frame：

$$
196+7\times8=252
$$

| | 传统 VideoLM | CoPE-VideoLM |
|---|---:|---:|
| 有效时间采样点 | 8 | 8 |
| RGB 视觉编码次数 | 8 | 1 |
| Δ-Encoder 编码次数 | 0 | 7 |
| 核心视觉 Token 数 | 1,568 | 252 |
| Token 减少比例 | — | **83.9%** |

这里暂时忽略模型额外的位置分隔 Token。

这和上一篇论文形成了非常鲜明的对比：

- **OneVision-Encoder**：固定 Token 数量，提高时间覆盖。
- **CoPE-VideoLM**：固定有效时间采样率，减少 Token 数量。

## 4. Training：训练了什么、冻结了什么、Loss 是什么？

我觉得这是整篇论文最值得我们深入理解的部分。

因为 Motion Vector 和 Residual 原本不是 SigLIP 训练过的输入模态，作者需要解决它们与现有视觉语义空间的对齐问题。

训练分为两个阶段。

| 阶段 | 目标 |
|---|---|
| Stage 1 | 让 Δ-Encoder 学会表达视觉语义的变化 |
| Stage 2 | 让 LLM 学会联合使用 RGB Token 和 Δ-Token |

### 4.1 Stage 1：Δ-Encoder Pretraining

我们再看一次原图。

![Delta Encoder Training](/cope-videolm-delta_encoder.png)

这里作者做了一件很巧妙的事。

既然传统视频编码器满足：

$$
F_t=\operatorname{Warp}(F_{t-1},\tau_t)+\delta_t
$$

那么能不能在 **Feature Space** 中也学习类似的过程？

即：

> 给定上一帧的视觉特征和当前帧的运动、残差信息，预测当前帧的视觉特征。

注意，预测的是 **SigLIP Feature，而不是 RGB 像素**。

#### Step 1：获得上一帧的视觉特征

使用冻结的 SigLIP 编码上一张参考画面。

$$
X_{t-1}=\phi_{\mathrm{RGB}}(F_{t-1})
$$

得到完整的视觉 Token。

#### Step 2：利用 Motion Token 预测特征的运动

将参考画面的视觉特征和 4 个 Motion Token 输入 Reference Transformer。

$$
\hat X_{\mathrm{warped}}
=
\theta_{\mathrm{ref}}
(X_{t-1},\tau_{\mathrm{tok}})
$$

它学习的是类似于运动补偿的过程。

只不过，传统 Codec 是在像素空间进行运动补偿，而这里是在特征空间学习对应的变换。

#### Step 3：利用 Residual Token 修正预测

将上一步预测的特征和 4 个 Residual Token 输入另一个 Warped Transformer。

$$
\hat X_t=
\theta_{\mathrm{warped}}
(\hat X_{\mathrm{warped}},\delta_{\mathrm{tok}})
$$

得到预测的当前帧视觉特征。

#### Step 4：使用真实当前帧构建监督信号

训练时我们可以获取真实的当前 RGB 图片。

因此，可以使用同一个冻结的 SigLIP 获取目标特征：

$$
X_t=\phi_{\mathrm{RGB}}(F_t)
$$

整个训练过程如下：

```text
上一帧 RGB
    │
    ▼
Frozen SigLIP
    │
    ▼
196 Visual Tokens
    │
    ▼
Reference Transformer ◄── 4 Motion Tokens
    │
    ▼
Predicted Warped Features
    │
    ▼
Warped Transformer ◄───── 4 Residual Tokens
    │
    ▼
196 Predicted Features
    │
    │      MSE Loss
    └──────────────────────┐
                           ▲
                  196 Target Features
                           ▲
                    Frozen SigLIP
                           ▲
                      当前帧 RGB
```

#### Step 5：Loss

原文公式（10）采用 Patch-wise MSE Loss：

$$
\mathcal L_{\mathrm{MSE}}
=
\frac{1}{M}
\sum_{i=1}^{M}
\left\|
X_t(i)-\hat X_t(i)
\right\|_2^2
$$

这里 $M$ 是完整图像 Token 的数量。

为什么使用 Patch-wise MSE，而不是全局 Contrastive Loss？

因为运动信息具有非常明确的空间属性。

模型不仅需要知道画面中存在一个篮球，还需要知道篮球从哪个位置移动到了哪个位置。

全局语义对齐可能无法充分约束这种细粒度的空间变化。

#### Stage 1 到底训练了谁？

| 模块 | 状态 |
|---|---|
| SigLIP | Frozen |
| Motion MLP | Trainable |
| Motion Transformer | Trainable |
| Residual ResNet-18 | Trainable |
| Residual Transformer | Trainable |
| Reference Transformer | Trainable |
| Warped Transformer | Trainable |
| LLM | 不参与 |

**本质上，这是利用冻结视觉编码器提供监督，在特征空间学习视频的增量表示。**

### 4.2 Stage 2：VideoLM Fine-tuning

这里有一个非常容易误解的设计。

预训练完成后，作者会直接丢弃：

- Reference Transformer
- Warped Transformer

只保留能够产生 8 个 Δ-Token 的 Δ-Encoder。

#### Stage 1

```text
Motion + Residual
        ↓
    Δ-Encoder
        ↓
    8 Δ-Tokens
        ↓
辅助 Transformer + Reference Features
        ↓
196 Predicted Features
        ↓
      MSE Loss
```

#### Stage 2

```text
Motion + Residual
        ↓
    Δ-Encoder
        ↓
    8 Δ-Tokens ─────┐
                    │
I-Frame → SigLIP ───┤
                    ▼
                   LLM
                    ↓
                  Answer
```

**推理时不再需要将 8 个 Δ-Token 恢复成 196 个 RGB 视觉 Token。**

否则就失去了减少 LLM 输入 Token 数量的意义。

第二阶段直接使用交错排列的 I-Frame Token 和 P-Frame Token 进行多模态指令微调。

训练目标采用标准 Next-Token Prediction Loss：

$$
\mathcal L_{\mathrm{SFT}}
=
-\sum_t\log p_\theta(y_t|y_{<t},X)
$$

让 LLM 学会联合理解完整场景和后续变化信息。

### 4.3 实际训练配置

根据原文 §4.1：

| 参数 | 设置 |
|---|---|
| Base Model | LLaVA-Video-7B |
| Vision Encoder | SigLIP |
| LLM | Qwen2-7B |
| 训练数据 | LLaVA-Video-178K |
| QA 指令数据 | 1.39M |
| Learning Rate | 1e-5 |
| Effective Batch Size | 128 |
| 训练硬件 | 64 × A100 80GB |
| 训练时长 | 14 天 |
| GPU Hours | 约 21K |

第二阶段作者称为完整 VideoLM 的端到端微调，明确包含预训练后的 Δ-Encoder 和 LLM 联合训练。正文没有逐项给出第二阶段所有原始视觉塔参数的冻结配置。

注意，虽然新增 Encoder 不到 15M，但整套训练并不便宜。

## 5. Experiments：哪些实验真正证明了方法有效？

我认为这篇论文有五个非常值得看的实验。

### 5.1 Δ-Token 真的包含有用的信息吗？

**原文 Table 1。**

首先保持关键帧数量相同，比较加入 Δ-Token 前后的性能。

| 配置 | PerceptionTest | NextQA | ActivityNet-QA |
|---|---:|---:|---:|
| LLaVA：1 个关键帧/GOP | 60.4 | 77.9 | 61.7 |
| CoPE：1I + 7P | **65.5** | **78.3** | **62.3** |
| LLaVA：2 个关键帧/GOP | 62.1 | 79.2 | 62.9 |
| CoPE：2I + 6P | **68.7** | **80.4** | **63.6** |
| LLaVA：4 个关键帧/GOP | 63.6 | 80.5 | 63.6 |
| CoPE：4I + 4P | **70.3** | **82.1** | **64.8** |
| LLaVA：总共 64 个关键帧 | 67.9 | 83.2 | 64.1 |

可以看到，加入少量 Δ-Token 后，模型性能得到提升。

在 PerceptionTest 中，2I + 6P 的配置甚至超过了传统 64 帧的 LLaVA-Video。

但这里也存在一个问题：CoPE 经过了额外训练，因此仅凭这个实验不能说明提升完全来自推理时的 Δ-Token。

作者对此进行了进一步消融。

### 5.2 LLM 会不会根本没有使用 Δ-Token？

**附录 Table H.3。**

作者保持同一个训练后的模型，在推理阶段将所有 Δ-Token 设置为零。

| 配置 | PerceptionTest | NextQA |
|---|---:|---:|
| Δ-Token 全部置零 | 64.41 | 74.21 |
| 正常 Δ-Token | **67.33** | **77.37** |
| 提升 | +2.92 | +3.16 |

这说明模型确实利用了 Δ-Token 中包含的信息，而不是仅凭少量关键帧完成理解。

### 5.3 为什么一定要两阶段训练？

**附录 Table H.2。**

如果直接将随机初始化的 Δ-Encoder 接入 VideoLM，一起进行 SFT，不做第一阶段特征对齐，会怎么样？

| Δ-Encoder 预训练 | VideoLM 微调 | PerceptionTest | NextQA |
|---|---|---:|---:|
| ✗ | ✓ | 63.45 | 74.56 |
| ✓ | ✓ | **67.33** | **77.37** |

分别提升 3.88 和 2.81 个点。

说明第一阶段的 Feature Alignment 确实有效。

否则，模型需要在一次指令微调中同时学习：

- 如何解释 Motion Vector。
- 如何解释 Residual。
- 如何将它们与 RGB 特征对齐。
- 如何进行语言推理。

不过，作者也承认，更大规模的数据可能缩小两阶段训练与单阶段训练的差距。

### 5.4 为什么选择 8 个 Δ-Token？

**附录 Table H.1。**

| 每个 P-Frame 的 Δ-Token 数量 | PerceptionTest | NextQA |
|---|---:|---:|
| 2 | 63.26 | 75.04 |
| 4 | 65.68 | 76.08 |
| **8** | **67.33** | **77.37** |
| 16 | 67.69 | 77.89 |

从 2 个增加到 8 个，性能提升明显。

但从 8 个增加到 16 个，收益已经很小。

所以作者最终选择了 8 个 Δ-Token，作为准确率和计算成本之间的折中。

### 5.5 它真的实现了推理加速吗？

**原文 Figure 4。**

这是与 OneVision-Encoder 非常重要的区别。

作者直接测试了：

- TTFT：Time To First Token，首 Token 延迟。
- E2EL：End-to-End Latency，端到端延迟。

在单卡、1 FPS 输入、生成 64 个文本 Token 的测试配置下：

| 模型 | 视觉输入组成 | TTFT | E2EL |
|---|---|---:|---:|
| LLaVA-Video-7B | 64 I | 2.39s | 3.78s |
| CoPE | 32 I + 32 P | 0.90s | 2.28s |
| CoPE | 16 I + 48 P | 0.51s | 1.71s |
| **CoPE** | **8 I + 56 P** | **0.33s** | **1.66s** |

最紧凑配置下：

- TTFT 降低 **86.2%**，约 7.2 倍加速。
- E2EL 降低 **56.1%**，约 2.3 倍加速。

为什么首 Token 加速更明显？

因为它主要优化的是视觉编码和 LLM Prefill，而后续自回归文本生成仍然需要正常执行。

论文还报告在部分基准配置下，Token 消耗最多减少 93%。这和我们前面计算的单个 GOP 核心视觉 Token 减少 83.9% 是不同的统计口径。

**所以这篇论文不仅证明了 Token Efficiency，还给出了实际推理延迟的测量结果。**

## 6. Limitations：还有什么问题没有解决？

### 6.1 固定 8 个 Δ-Token 是否合理？

这篇论文默认使用：

```text
静止画面       → 8 Tokens
缓慢运动       → 8 Tokens
剧烈运动       → 8 Tokens
复杂场景变化   → 8 Tokens
```

虽然输入的运动信息不同，但输出 Token 数量是固定的。

这意味着它没有根据视频当前的信息密度动态分配 Token 预算。

OneVision-Encoder 至少在其全局 Top-K 配置下，可以让不同时刻获得不同数量的 Patch。

而 CoPE 的 Δ-Encoder 使用固定数量的 Learnable Queries。

这是它与前面工作的一个重要区别。

### 6.2 P-Frame Fusion 可能损失瞬时动作

默认将连续 30 帧融合成一次变化表示。

假设一个物体在一秒内快速移动，然后回到原来的位置：

```text
t=0       t=0.5       t=1

  ●           ●         ●
  左          右         左
```

跨时间融合后的变化信息可能无法充分表达中间的完整运动过程。

这也是为什么作者在附录 Table H.5 中测试了不同的 Fusion Window。

| 有效 FPS | Fusion Window | TempCompass | MVBench |
|---|---:|---:|---:|
| 1 | 30 | 66.89 | 59.98 |
| 2 | 15 | **68.86** | **61.87** |
| 3 | 10 | 68.73 | 61.67 |

提高时间分辨率确实有一定收益。

但如何根据视频内容自适应决定融合窗口，仍然没有解决。

### 6.3 对 Codec 格式存在依赖

作者实验中为了简化处理，统一将视频重新编码为 MPEG-4。

而实际视频可能使用：

- H.264
- H.265
- AV1
- 不同的 GOP 长度和码率

此外，当前方法主要处理 I-Frame 和 P-Frame，并不支持具有双向依赖的 B-Frame。

作者也明确将不同编码格式、码率和编码质量的敏感性列为未来工作。

因此，论文报告的推理加速不能直接理解为所有真实视频格式下都具有相同的端到端收益。

### 6.4 它还不是完整的 Streaming Video Understanding 模型

CoPE 的表示形式非常适合增量式视觉处理：

```text
Initial State + Delta + Delta + Delta ...
```

但是它主要解决了输入表示的压缩问题。

并没有直接解决：

- 无限视频流下的有界记忆。
- 历史视觉 KV Cache 管理。
- 主动响应时机。
- 严格在线条件下的自适应计算分配。

因此，它是适合 Streaming 的视觉表示方法，但不是完整的 Streaming Agent。

### 最后：与前两篇工作的逻辑关系

读完这三篇，我们实际上已经接触了三种不同的 Codec-based Video Understanding 范式。

| | GRT | OneVision-Encoder | CoPE-VideoLM |
|---|---|---|---|
| 信息来源 | SSIM | Motion + Residual | Motion + Residual |
| Codec 的作用 | 模仿压缩思想 | 筛选 RGB Patch | 直接构建视觉表征 |
| I-Frame 输入 | RGB | RGB | RGB |
| P-Frame 输入 | RGB Patch | RGB Patch | 运动矢量、残差 |
| 额外训练 | 不需要 | 视觉预训练 | Δ-Encoder 预训练 + SFT |
| 核心训练目标 | 无 | Cluster Discrimination | Patch-wise MSE |
| 主要研究目标 | 消除冗余计算 | 提高单位 Token 信息量 | 降低实际推理成本 |

三篇工作的逻辑关系可以这样记忆：

```text
GRT
有没有必要重复编码没有变化的区域？
        │
        ▼
OneVision-Encoder
能不能利用 Codec 已经计算好的信息，
选择值得编码的 RGB Patch？
        │
        ▼
CoPE-VideoLM
既然 Codec 已经给出了变化信息，
为什么还要回到 RGB 空间？
能不能直接学习变化本身的表示？
```

这里是研究问题上的递进，而不是说三篇论文存在严格的技术继承关系。

**我认为 CoPE 最值得记住的思想是：将视频的完整视觉表示，拆解成场景的基础表征和场景的增量表征。**

而且它通过一个非常巧妙的特征空间重建任务，让这两种不同来源的表征能够被同一个 VideoLM 理解。

## 读后问答

### Motion 和 Residual 也需要可视化成图吗？

**需要将它们组织成具有空间结构的 Tensor，但不需要将它们可视化成彩色图片。**

图 3 中的两张图是为了方便人类观察而进行的可视化。

#### 1. Motion Vector $\tau^{(t)}$

它本质上是一个二维位移场，每个区域记录水平和垂直两个方向的位移。

```text
(0,0)  (0,0)  (0,0)
(0,0)  (3,2)  (3,2)
(0,0)  (3,2)  (3,2)
```

原文 §3.2 中，运动矢量构成的稀疏张量为：

$$
\tau^{(t)}\in\mathbb Z^{H\times W\times 2}
$$

两个通道分别表示 $\Delta x$ 和 $\Delta y$。

截图中的绿色、灰色等颜色，是将运动方向和幅度映射成颜色，方便观察。

模型直接处理数值信息即可。

#### 2. Residual $\delta^{(t)}$

它本质上是运动补偿之后的像素预测误差：

$$
\delta_t=F_t-\operatorname{Warp}(F_{t-1},\tau_t)
$$

原文 §3.2 写作 $\delta^{(t)}\in\mathbb R^{H\times W\times C}$。如果以 RGB 空间表示，可以组织为：

$$
\delta^{(t)}\in\mathbb R^{H\times W\times 3}
$$

它天然具有图像的空间结构，但数值可以为正或负。

截图中的红色和蓝色是残差信息的可视化。

#### 3. 实际送入模型的是什么？

```text
Motion Vector Tensor
        ↓
       MLP
        ↓
Motion Transformer
        ↓
    4 Tokens

Residual Tensor
        ↓
     ResNet-18
        ↓
Residual Transformer
        ↓
    4 Tokens
```

**不是先将它们画成图片，再交给 SigLIP 编码。**

而且作者在论文 Limitations 中明确提到：

> We currently operate on a tensorized version of the codec primitives.

目前使用的是张量化后的 Codec 信息。

未来还可以进一步直接处理原始的块级运动矢量和量化后的 DCT 系数，避免部分张量展开与转换开销。

所以准确来说，CoPE-VideoLM 是在学习**压缩域数值信息的视觉表征**，而不是学习这两张可视化图片的视觉表征。

### 两个阶段分别学什么？

#### Stage 1：训练 Δ-Encoder

**让 Δ-Encoder 学会表达画面发生了什么变化。**

- 输入：Motion Vector 矩阵 + Residual 矩阵。
- 监督：冻结的 SigLIP 提取的当前帧特征。
- Loss：Patch-wise MSE。
- 产物：能够输出 8 个 Δ-Token 的 Δ-Encoder。

#### Stage 2：联合 LLM 训练

**让 LLM 学会理解这些变化。**

- 丢弃第一阶段的两个辅助 Transformer。
- 将 I-Frame 的 196 个 RGB Token 和 P-Frame 的 8 个 Δ-Token 交错输入 LLM。
- 联合微调 Δ-Encoder 和 LLM。
- Loss：标准 Next-Token Prediction Loss。

**第一阶段解决「如何表达变化」，第二阶段解决「如何理解变化」。**
