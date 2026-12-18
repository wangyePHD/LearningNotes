---
type: paper
tags: ['Multimodal', 'Efficiency', 'Contrastive Learning']
status: done
summary: 'Codec 本质上是一种压缩技术，而 OneVision-Encoder 利用这种压缩技术，实现了视觉 Token 预算的重新分配。'
---

# OneVision-Encoder

**Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence**

2026.02 ｜ [论文原文](https://arxiv.org/pdf/2602.08683) ｜ [GitHub](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5) ｜ [返回四项工作总览](./)

这篇论文的核心思想是：

> **既然视频编码器已经知道哪些区域包含新的视觉信息，为什么视觉大模型还要重新计算所有区域？**

作者希望从视觉编码器的预训练阶段，就引入 Codec 引导的时空稀疏性。

## 1. Motivation：前人的什么问题没有解决？

目前主流 Video VLM 的视觉编码器，大多延续了 Image ViT 的设计。

即使是视频，也通常被当成多张独立图片进行处理。

这就存在一个矛盾：

| | 高帧率输入 | 低帧率输入 |
|---|---|---|
| 时间信息 | 完整 | 容易遗漏瞬时动作 |
| 空间冗余 | 大量重复背景 | 相对较少 |
| 计算成本 | 高 | 低 |

例如，识别一段跳水视频。

如果只抽取 8 帧，可能知道运动员正在跳水，但无法准确判断运动员在空中翻转了几圈。

如果输入 64 帧，又需要重复编码大量不变的泳池和背景。

前面我们读过的 [GRT](../streaming-video/#grt) 已经尝试解决这个问题，但它存在两个特点：

- 需要额外计算相邻帧之间的 SSIM。
- 在推理阶段直接改变预训练 ViT 的输入分布。

OneVision-Encoder 进一步提出两个问题：

**① 视频编解码器已经计算出了运动和残差信息，为什么不直接利用？**

**② 既然最终需要使用稀疏视觉输入，为什么不从预训练阶段就让模型学习这种输入？**

这就是它的主要动机。

## 2. Architecture：整体架构

![OneVision-Encoder Figure 2](/onevision-encoder-fig2.png)

*论文 Figure 2，整体架构。*

整个架构分成三部分：

```text
                Input Formulation
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
  Dense Codec      Chunk-wise       Spatial
  64帧稀疏输入       8帧完整输入       单张图片
       │               │               │
       └───────────────┼───────────────┘
                       ▼
              OneVision-Encoder
                ViT + 3D-RoPE
                       │
                       ▼
             Cluster Discrimination
                 聚类判别学习
```

### 2.1 三种输入形式

| | Dense Video-Codec | Chunk-wise | Spatial |
|---|---|---|---|
| 输入 | 64 帧视频 | 8 帧视频 | 单张图片 |
| 时间信息 | 密集 | 稀疏 | 无 |
| 空间信息 | 稀疏 | 完整 | 完整 |
| Token 数（图示） | 2,048 | 2,048 | 256 |
| 主要作用 | 学习细粒度运动 | 学习完整场景及其变化 | 学习静态视觉语义 |

注意，**Dense Video-Codec 中的 Dense 指的是时间维度密集，并不是所有 Patch 都完整保留。**

这三种输入共享同一个 ViT，并不是每个视频都要经过三条路径。

### 2.2 Vision Encoder

根据原文附录 Table 7：

| 参数 | OneVision-Encoder Large |
|---|---:|
| Transformer Layers | 24 |
| Hidden Dimension | 1,024 |
| Attention Heads | 16 |
| Patch Size | 14×14 |
| MLP Ratio | 4× |
| Position Encoding | 3D-RoPE |

可以看出，作者并没有设计一个特别复杂的新型 Transformer。

**创新主要集中在输入如何组织，以及视觉表征如何训练。**

### 2.3 训练目标

架构图最右侧的 Class Embedding 是用于训练的语义类别中心。

作者使用的是 **Cluster Discrimination（聚类判别学习）**，而不是普通 CLIP 的图文对比学习，也不是 MAE 的像素重建。

这个我们在 Training 部分详细讲。

## 3. Method：数据到底经过了哪些处理？

这是整篇论文最核心的部分。

### 3.1 从传统视频编码器中获取信息

作者默认采用 HEVC（H.265）编码器。

一段视频可以被组织成多个 GOP（Group of Pictures）。

按照论文采用的配置：

```text
GOP 1                        GOP 2
┌──────────────────────┐     ┌──────────────────────┐
F1   F2   F3  ...  F32       F33  F34  F35 ...  F64
I    P    P        P         I    P    P        P
```

- **I-Frame**：独立编码完整画面。
- **P-Frame**：参考已有画面进行预测编码。

对于 P-Frame，作者利用两类信息。

#### ① Motion Vector：运动矢量

描述图像块相对于参考帧的位移。

$$
M=\|\mathbf d\|_2
$$

运动幅度越大，意味着该区域存在越明显的运动。

#### ② Residual Energy：残差能量

仅仅知道物体移动了多少是不够的。

例如人脸发生表情变化、新物体出现，这些变化无法完全通过平移来解释。

因此，需要计算运动补偿之后的预测残差。

直观表示为：

$$
R_t=X_t-\operatorname{Warp}(X_{\mathrm{ref}},\mathbf d_t)
$$

其中 Warp 表示根据运动矢量对参考画面进行运动补偿。

这两个信号的区别是：

| 场景 | Motion Vector | Residual Energy |
|---|---|---|
| 静止背景 | 低 | 低 |
| 物体整体匀速平移 | 高 | 低 |
| 静止物体突然变色 | 低 | 高 |
| 复杂运动与形变 | 高 | 高 |

所以，两种信号结合起来，可以发现更多类型的视觉变化。

### 3.2 如何得到 Patch Selection Mask？

HEVC 的编码块大小是可变的，而 ViT Patch 是固定的 14×14。

因此，作者需要将两者对齐。

```text
          HEVC Video
               │
       ┌───────┴────────┐
       ▼                ▼
 Motion Vector      Residual
       │                │
       ▼                ▼
  Pixel-level      Pixel-level
  Motion Field     Residual Map
       │                │
       └───────┬────────┘
               ▼
       14×14 Patch 聚合
               │
               ▼
         Saliency Score
               │
               ▼
         Top-K Selection
```

具体步骤：

1. 将编码块的运动矢量广播到对应像素。
2. 将亮度残差解码到像素空间。
3. 按照 ViT 的 Patch 网格聚合运动幅度和残差能量。
4. 融合为每个 Patch 的重要性分数。
5. 选择重要性最高的 Patch。

抽象表示为：

$$
S_i=f(M_i,R_i)
$$

论文没有明确给出两种信号的具体融合权重。

#### 一个非常重要的细节

**最终输入 ViT 的到底是什么？**

```text
                Original Video
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
      RGB Frames           Codec Information
          │                       │
          │                Motion + Residual
          │                       │
          │                       ▼
          │                 Selection Mask
          │                       │
          └───────────┬───────────┘
                      ▼
              Selected RGB Patches
                      │
                      ▼
                     ViT
```

最终送入 ViT 的仍然是 RGB Patch。

Motion Vector 和 Residual 只是用于筛选，不是作为新的模态输入模型。

**Codec 负责决定看哪里，ViT 负责理解看到了什么。**

### 3.3 如何将 64 帧压缩到 2,048 个 Token？

原文 §4.1 给出了明确的训练配置。

- 视频长度：64 帧
- 分辨率：224×224
- Patch Size：14×14
- GOP Size：32
- Token Budget：2,048

每帧的 Patch 数量：

$$
N=\frac{224}{14}\times\frac{224}{14}=256
$$

完整编码需要：

$$
64\times256=16,384
$$

现在只有 2,048 个 Token 的预算。

**第一步：保留两个完整 I-Frame。**

$$
2\times256=512
$$

**第二步：剩余预算分配给 P-Frame。**

$$
2048-512=1536
$$

62 个 P-Frame 平均每帧只有：

$$
1536/62\approx24.8
$$

相当于平均保留约 9.7% 的 Patch。

| | 完整编码 | 传统均匀抽帧 | Codec |
|---|---:|---:|---:|
| 候选帧数 | 64 | 8 | 64 |
| Token 数 | 16,384 | 2,048 | 2,048 |
| 相对完整编码压缩率 | 0% | 87.5% | 87.5% |
| 时间覆盖 | 密集 | 稀疏 | 密集 |
| 空间覆盖 | 完整 | 完整 | 稀疏 |

这里需要纠正一下我们之前讨论时的一个细节。

根据论文附录 **Table 8**，作者描述的是全局 Top-K 选择，因此不是每帧固定选取 25 个 Patch，而是不同帧之间可以分配不同数量的 Token。

不过正文 §2.1 又描述了逐帧固定比例选择，两处表述存在差异。上述解释以 §4.1 和附录为准。

#### 看一个真实案例

[原文 Figure 9，第 22 页](https://arxiv.org/pdf/2602.08683#page=22) 展示了跳水视频的 Token 分配情况。

![原文 Figure 9：跳水视频的 Token 分配情况](/onevision-encoder-fig9.png)

横轴是视频时间，纵轴是累计使用的视觉 Token。

- 传统抽帧：每次直接消耗 256 个 Token，中间大量时刻没有观测。
- Codec：在更多时间点分配少量 Token，遇到 I-Frame 时集中消耗预算。

两者最终都是 2,048 个 Token。

**所以作者不是单纯为了减少 Token，而是为了在相同 Token 预算下获得更丰富的时间信息。**

### 3.4 删除大量 Patch 后，位置关系怎么办？

作者引入 3D-RoPE。

每个被保留的 Patch 都具有原始时空坐标：

$$
p_i=(t_i,x_i,y_i)
$$

Attention 中的相对位置关系由以下三个维度共同决定：

$$
\Delta p_{ij}=
(t_i-t_j,x_i-x_j,y_i-y_j)
$$

假设筛选后保留了以下几个 Token：

| Token | 时间坐标 | 横坐标 | 纵坐标 |
|---|---:|---:|---:|
| A | 1 | 3 | 5 |
| B | 1 | 4 | 5 |
| C | 2 | 3 | 5 |
| D | 8 | 7 | 8 |

即使它们在压缩后的序列中相邻，模型依然能够区分它们原来的时空关系。

作者还将不同视频输入统一映射到一个 **64 帧的虚拟时间网格**中，通过 Visible Indices 记录实际保留的位置。

这样，同一个 ViT 就可以处理空间和时间密度不同的输入。

## 4. Training：训练了什么、冻结了什么、Loss 是什么？

这是理解这篇论文区别于 GRT 的关键。

作者并不是单纯将筛选后的 RGB Patch 送入已有 ViT，而是重新训练一个能够适应稀疏输入的视觉编码器。

### 4.1 首先生成训练所需的伪标签

作者采用一个独立、冻结的 **MetaCLIP-H/14** 提取视觉特征，然后离线进行一次大规模聚类。

#### 图片数据

```text
Large-scale Images
        ↓
 Frozen MetaCLIP
        ↓
 Image Embeddings
        ↓
 Offline Clustering
        ↓
 2,000,000 Clusters
        ↓
 Top-10 Pseudo Labels
```

作者将图像数据聚成 200 万个语义类别。

每张图片选择距离最近的 10 个聚类中心，作为多标签监督信号。

#### 视频数据

```text
Video
  ↓
均匀采样 8 帧
  ↓
Frozen MetaCLIP
  ↓
逐帧特征归一化
  ↓
按时间顺序拼接
  ↓
再次归一化
  ↓
400,000 Clusters
  ↓
Top-10 Pseudo Labels
```

由于视频特征按照时间顺序拼接，因此包含了一定的时间变化信息。

值得注意的是，正文 §2.3 提到 16 帧，而 §3 的实际数据标注配方写的是 8 帧，这里按照后者理解。

### 4.2 Student 到底在学习什么？

把整个训练过程画出来：

```text
                     同一个视频
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
       均匀采样完整帧             Codec 稀疏采样
            │                         │
            ▼                         ▼
      Frozen MetaCLIP         OneVision-Encoder
            │                     Trainable
            ▼                         │
       离线特征聚类                     ▼
            │                 Projection + Pooling
            ▼                         │
      Top-10 伪标签                    ▼
            │                  Video Embedding
            │                         │
            └────────────┬────────────┘
                         ▼
              Cluster Discrimination Loss
```

这个过程不是同时在线运行两个模型，左侧的伪标签是提前离线生成的。

你可以这样理解：

**Teacher 从完整帧中提取视频的语义信息，Student 尝试从稀疏视频输入中识别相同的语义类别。**

但这里并非直接蒸馏 Teacher 的输出分布，而是利用聚类产生的伪标签进行训练。

### 4.3 Loss 是什么？

作者使用 Multi-label Cluster Discrimination Loss。

原文公式（9），简化后为：

$$
\mathcal L=
\sum_{u,k}
\log\left(1+\exp(-y_{u,k}e_u^\top c_k)\right)
$$

其中：

- $e_u$：学生编码器输出的样本特征。
- $c_k$：第 $k$ 个语义类别中心。
- $y_{u,k}=+1$：正类别。
- $y_{u,k}=-1$：负类别。

优化目标：

- 拉近与正确聚类中心的距离。
- 推远与负类别中心的距离。

论文中每个样本有 10 个正类别，第一阶段负类别中心的采样比例为 0.1。

这里可以和几种熟悉的方法进行比较：

| 方法 | 训练目标 |
|---|---|
| CLIP | 图像与文本对齐 |
| MAE | 重建被遮挡的像素 |
| OneVision-Encoder | 与全局语义聚类中心对齐 |

**OneVision-Encoder 不要求模型恢复被删除的背景像素，而是要求模型在稀疏输入下仍能正确理解语义。**

### 4.4 具体训练配方

整个视觉预训练分两个阶段：

| | Stage 1 | Stage 2 |
|---|---|---|
| 数据 | Image | Image + OCR + Video |
| 训练样本次数 | 13B | 4B |
| 图片分辨率 | 224 | 448 |
| 视频分辨率 | — | 224 |
| 学习率 | 0.001 | 0.0001 |
| 主要目标 | 静态语义学习 | 统一时空表征学习 |

使用 128 张 A800。

第二阶段视频与图片比例为 1:1。

而且根据附录 **Table 9**，视频数据内部还有更具体的划分：

| 视频处理方式 | 占比 |
|---|---:|
| Codec Patchification | 50% |
| Frame Sampling | 37.5% |
| Tiling | 12.5% |

Tiling 是将多帧沿空间方向拼接起来，作为一个整体进行编码。

**所以之前你问为什么不只训练 Codec，实际上作者不仅没有只训练 Codec，还主动引入了多种输入形式。**

### 4.5 如何与 LLM 对齐？

视觉编码器训练完毕后，作者进一步使用 Qwen3-4B-Instruct2507 进行多模态评测。

采用：

1. Vision-Language Alignment。
2. Instruction Tuning。

指令微调数据约 1.5M，包括：

- 740K 单图指令。
- 800K 视频指令。

#### 最后总结一下各个模块的训练状态

| 模块 | 是否训练 |
|---|---|
| HEVC Codec | 不训练，固定算法 |
| Patch Selection | 不训练，基于规则 |
| MetaCLIP Teacher | 冻结 |
| OneVision ViT | 训练 |
| 视觉投影头 | 训练 |
| 冻结探针实验中的 ViT | 冻结 |
| 下游多模态对齐 | 进行额外训练 |

论文没有足够详细地说明下游每个训练阶段具体解冻了哪些 LLM 参数，因此不能直接认为全程冻结 LLM。

## 5. Experiments：哪些实验真正证明了方法有效？

我认为这篇论文最值得看的不是庞大的主实验表，而是以下三个对照实验。

### 5.1 相同 Token 数量下，Codec 真的比抽帧好吗？

**原文 Table 4。**

冻结视觉编码器，只训练一个轻量级 Attention Classification Head，测试视觉表征本身的质量。

固定 2,048 个 Patch 预算：

| Vision Encoder | Average | Diving48 | Kinetics-400 | Epic-Verb |
|---|---:|---:|---:|---:|
| SigLIP2 | 53.1 | 50.1 | 80.9 | 54.2 |
| DINOv3 | 58.0 | 58.6 | 82.9 | 62.5 |
| OV-Encoder (Frame) | 58.4 | 57.6 | 84.3 | 61.4 |
| **OV-Encoder (Codec)** | **60.2** | **67.2** | **84.4** | **62.3** |

最值得关注的是最后两行。

同一个 OV-Encoder，不同输入方式：

| Benchmark | 提升 |
|---|---:|
| Average | +1.8 |
| Diving48 | **+9.6** |
| Kinetics-400 | +0.1 |
| Epic-Verb | +0.9 |

为什么 Diving48 收益特别明显？

因为跳水动作分类高度依赖连续的时间变化，仅仅知道画面中出现了一个跳水运动员是不够的。

反过来，Kinetics-400 中很多类别可以依赖静态外观和场景信息进行识别，因此收益较小。

**这说明 Codec 的优势主要体现在需要细粒度时间信息的任务上。**

另外，作者摘要中强调相对 SigLIP2 的 +17.1 个点，但这个比较包含了编码器与训练方法的差异。要验证 Codec 本身的贡献，应该优先看同编码器的 +9.6。

### 5.2 是不是真的选到了重要的 Patch？

**原文 Table 6。这是我认为设计得最有意思的消融实验。**

作者人为破坏 Codec 选中的 Patch，观察性能变化。

| 实验设置 | 平均准确率 | Diving48 |
|---|---:|---:|
| 正常 Codec | **61.5** | **69.4** |
| 50% 运动块替换成同视频静态块 | 55.4 | 55.4 |
| 50% 运动块替换成其他视频的运动块 | 54.9 | 57.2 |
| 保留内容，打乱时空位置 | 48.1 | 46.3 |

这里有三个重要结论。

**第一，运动区域本身确实有价值。**

替换成静态区域，平均性能下降 6.1 个点。

**第二，不是随便给一些运动信息就有效。**

即使替换成其他视频里的运动区域，性能依然明显下降。模型需要的是与当前视频语义相关的运动内容。

**第三，时空位置非常重要。**

打乱位置后，平均性能从 61.5 降到 48.1，下降 13.4 个点。

这说明模型确实利用了 Patch 之间的时空组织关系，而不是将其视为无序的视觉特征集合。

### 5.3 接入 LLM 后，还能提高视频理解能力吗？

**原文 Table 2。**

统一使用 Qwen3-4B-Instruct2507 作为语言模型。

| Benchmark | OV-Encoder Frame | OV-Encoder Codec | 提升 |
|---|---:|---:|---:|
| MVBench | 49.8 | 52.4 | +2.6 |
| VideoMME | 49.3 | 53.4 | +4.1 |
| NExT-QA | 71.9 | 75.6 | +3.7 |
| Perception Test | 56.7 | 60.3 | +3.6 |
| LongVideoBench | 45.5 | 50.4 | +4.9 |
| MLVU-dev | 49.4 | 46.3 | **−3.1** |

这说明 Codec 提取的视觉信息能够进一步帮助 LLM 完成视频理解任务。

但并不是所有任务都有提升，某些任务可能更依赖完整场景和静态细节。

还需要注意：这组评测是从整个视频均匀采样 64 帧，并从原始码流获取 Codec 信号，与训练阶段连续 64 帧的配置有所区别。

## 6. Limitations：还有什么问题没有解决？

这里我认为有四个问题值得重点思考。

### 6.1 Motion Saliency 不等于 Semantic Importance

这是我们之前已经讨论过的问题。

例如：

| 场景 | 运动显著性 | 语义重要性 |
|---|---|---|
| 树叶随风摆动 | 高 | 低 |
| 摄像机抖动 | 高 | 低 |
| 黑板上的公式 | 低 | 高 |
| 交通灯变色 | 低 | 高 |

论文附录 Figure 8 对 20 万段视频进行了空间偏置分析，发现 Codec 选择的 Patch 存在明显的中心偏置。

<img src="/onevision-encoder-fig8.png" alt="原文 Figure 8：Codec 选块的空间偏置" width="360" />

主体通常位于画面中央，因此运动与残差也更容易集中在那里。

作者通过混合完整帧采样来缓解这一问题，但并没有真正解决：

> **如何根据语义重要性，而不是编码器的运动显著性，决定哪些 Patch 值得保留？**

这就是我们之前提出 Semantic Codec 的出发点。

### 6.2 Patch Selection 本身没有学习

作者的视觉编码器是可学习的，但筛选策略是固定的。

```text
Motion + Residual
        ↓
   Fixed Top-K       ← 不可学习
        ↓
       ViT           ← 可学习
```

即使下游模型发现某些被删除的区域非常重要，也无法通过训练反馈调整筛选策略。

这为后续引入 RL 或其他可学习的选择机制提供了值得探索的方向。

### 6.3 它还不是真正的 Streaming Video Encoder

论文主要基于固定长度的 Clip 进行处理。

假设按照附录中的全局 Top-K 方案，需要比较整段视频中的候选 Patch。

但真实 Streaming 场景中：

```text
Past          Current          Future
───────────────│──────────────────
               ↑
           只能看到这里
```

未来的视频尚未到达。

模型如何知道现在应该消耗多少 Token，又应该为未来保留多少预算？

这个问题本文没有解决。

### 6.4 Token Efficiency 不等于实际训练与推理效率

虽然从完整 64 帧的 16,384 个 Patch 减少到了 2,048 个，但仍然存在：

- Codec 信息提取成本。
- Motion Vector 与 Residual 对齐成本。
- Patch Selection 成本。
- 不规则稀疏数据的组织成本。

而且视觉编码器本身进行了大规模预训练。

因此，论文主要证明的是 **Token Budget 下的表征效率**，不能直接将 87.5% 的 Token 压缩率等价为 8 倍端到端加速。

### 最后：它和 GRT 的本质区别

| | GRT | OneVision-Encoder |
|---|---|---|
| 出发点 | 推理阶段减少冗余计算 | 从预训练阶段学习稀疏视觉表征 |
| 变化判断 | SSIM | Motion Vector + Residual |
| 信息来源 | 相邻 RGB 帧 | 视频编码器码流 |
| 选择方式 | 阈值门控 | 固定预算下的重要性选择 |
| 时空位置 | 复用已有位置编码 | 3D-RoPE |
| 视觉训练 | Training-free | Cluster Discrimination |
| 语言对齐 | 复用已有模型 | 额外对齐训练 |
| 研究层次 | Tokenization Algorithm | Vision Foundation Model |

**我认为这篇论文最值得记住的不是使用了 H.265，而是它改变了视觉编码器的预训练假设。**

以前是：

> 先让模型学习理解完整画面，再想办法删除冗余信息。

现在是：

> 从预训练开始，就让模型学习如何从不完整但具有较高信息密度的视觉输入中理解世界。

这也是为什么论文标题使用了 **Codec-Aligned Sparsity as a Foundational Principle**，而不是简单地叫作 Efficient Video Token Pruning。

---

## 读后问答

> 1. 这个onevision encoder训练完了 怎么使用呢？
> 2. 好像不是加速的对吧？

你这两个问题非常关键，尤其是第二个。**这篇论文的核心目标确实不是直接加速，而是提高固定计算预算下的视觉理解能力。**

### 1. OneVision-Encoder 训练完了怎么使用？

首先，你可以将它理解成一个和 **CLIP、SigLIP、DINOv3 同级别的视觉编码器**。

它本身不是一个能够回答问题的 VLM。

#### 1.1 预训练阶段

```text
Image / Video / Codec Video
            │
            ▼
     OneVision-Encoder
            │
            ▼
      Visual Features
            │
            ▼
    Projection + Pooling
            │
            ▼
 Cluster Discrimination Loss
```

训练完成后，我们主要需要的是中间这个 **OneVision-Encoder**，聚类监督不再是下游推理所必需的。

它有两种主要使用方式。

#### 1.2 使用方式一：作为独立视觉特征提取器

例如输入一个 64 帧视频：

```text
64 Frames
    ↓
Codec Patchification
    ↓
2048 RGB Patches
    ↓
OneVision-Encoder
    ↓
Visual Features [2048, 1024]
```

这里按照论文 Large 版本的配置举例。

输出的视觉特征可以用于：

- 视频分类
- 动作识别
- 视频特征提取

例如论文 Table 4 就是冻结 OneVision-Encoder，仅在其后训练一个轻量级分类头，评估视觉表征质量。

官方已经开源了 [OneVision-Encoder-Large 权重](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large)。

#### 1.3 使用方式二：作为多模态大模型的视觉塔

**这才是我们最关心的使用方式。**

假设原本的 VLM 是：

```text
 Video
   ↓
 SigLIP
   ↓
 Projector
   ↓
 Qwen LLM
   ↓
 Answer
```

现在可以将视觉塔换成 OneVision-Encoder：

```text
 Video
   ↓
 Codec Patchification
   ↓
 OneVision-Encoder
   ↓
 Projector
   ↓
 Qwen LLM
   ↓
 Answer
```

但是，注意！

**不能简单地把 SigLIP 换成 OneVision-Encoder，然后直接推理。**

因为两个 Encoder 输出的视觉特征分布不同，原来的 Projector 和 LLM 未必能够理解新的视觉表征。

所以需要重新进行：

- Vision-Language Alignment
- Multimodal Instruction Tuning

这也是为什么后面还有 LLaVA-OneVision-2 这项工作。

```text
OneVision-Encoder
       │
       │ 提供一个训练好的视觉基座
       ▼
LLaVA-OneVision-2
       │
       │ 将视觉基座与语言模型对齐
       ▼
完整的多模态大模型
```

**OneVision-Encoder 是零部件，LLaVA-OneVision-2 是完整系统。**

### 2. 它好像并不是加速的，对吧？

对，你这个观察很准确。

我们需要区分三个概念：

- **Compression：压缩**
- **Acceleration：加速**
- **Representation Efficiency：表征效率**

这篇论文主要强调第三个。

#### 2.1 它真正比较的是什么？

假设原始视频有 64 帧。

| | 完整编码 | 传统 VLM | OneVision-Encoder |
|---|---:|---:|---:|
| 视频总帧数 | 64 | 64 | 64 |
| 候选采样帧数 | 64 | 8 | 64 |
| 每帧 Patch | 256 | 256 | 平均 32 |
| 输入 ViT 的 Patch | 16,384 | 2,048 | 2,048 |
| Token 预算 | 8× | 1× | 1× |

如果相对于完整编码 64 帧，它确实压缩了 87.5% 的 Patch。

但是现实中的传统 VLM 本来就可能只抽取 8 帧。

**相对于这个 Baseline，它根本没有减少输入 Token！**

它只是改变了这 2,048 个 Token 的分配方式。

#### 2.2 作者追求的是相同预算下更高的性能

看原文 Table 4：

| 方法 | Patch Budget | 平均准确率 | Diving48 |
|---|---:|---:|---:|
| OV-Encoder Frame | 2,048 | 58.4 | 57.6 |
| OV-Encoder Codec | 2,048 | 60.2 | 67.2 |

Token 数完全相同，但理解能力增强了。

所以它的优化目标更接近：

$$
\max \operatorname{Accuracy}
\quad
\text{s.t.}\quad N_{\text{tokens}}=2048
$$

而不是：

$$
\min \operatorname{Latency}
\quad
\text{s.t.}\quad \operatorname{Accuracy}\geq A
$$

这是两个不同的研究目标。

#### 2.3 那它有没有潜在的加速能力？

有。原文 Table 5 其实提供了一些证据。

| 方法 | Patch Budget | 平均准确率 |
|---|---:|---:|
| SigLIP2 | 4,096 | 55.7 |
| OV-Encoder Codec | **1,024** | **56.2** |

可以看到，OneVision-Encoder 使用四分之一的 Patch 预算，就达到了略高的平均准确率。

但是这涉及不同视觉编码器和预训练方式，不能完全归功于 Codec，更不能直接等同于四倍实际加速。

因为它还额外需要：

- Codec 信息提取
- 64 帧候选区域处理
- Saliency 计算与排序
- 稀疏 Patch 的重新组织

论文并没有充分证明这些额外成本下的端到端推理加速。

### 3. 所以我们应该如何定位这篇论文？

我会这样区分前后几篇工作：

| 工作 | 核心研究目标 |
|---|---|
| GRT | 如何减少冗余视觉计算？ |
| **OneVision-Encoder** | **如何在相同 Token 预算下学习更好的视觉表征？** |
| LLaVA-OneVision-2 | 如何将这种表征能力迁移到多模态大模型？ |
| CodecSight | 如何利用 Codec 实现实际推理加速？ |
| CodecOPSD | 如何在维持生成质量的同时实现实际加速？ |

**OneVision-Encoder 本质上是一篇 Representation Learning 的论文，而不是一篇 Inference Acceleration 的论文。**

它只是借助 Codec 这种压缩技术，实现了更合理的视觉信息分配。这个区别非常重要。

## 核心理解

> 那也就是codec 其实是一种压缩技术 他可以在相同的token预算下，拿到更有价值的帧token

对，理解得非常准确。

**Codec 本质上是一种压缩技术，而 OneVision-Encoder 利用这种压缩技术，实现了视觉 Token 预算的重新分配。**

更准确地说，不是选择更有价值的**帧**，而是选择不同帧中更有价值的 **Patch Token**。

```text
传统方法：时间稀疏，空间密集
8 Frames × 256 Tokens = 2048 Tokens

Codec 方法：时间密集，空间稀疏
64 Frames × 平均 32 Tokens = 2048 Tokens
```

它的核心是提高**单位 Token 的有效信息量（Information Density）**。

由此可以衍生出两个研究目标：

| 目标 | 固定条件 | 优化方向 |
|---|---|---|
| 性能导向 | 相同 Token 预算 | 更高的理解准确率 |
| 效率导向 | 相同理解准确率 | 更少的 Token 消耗 |

不过，还有一个值得我们始终记住的问题：

**Codec 认为有价值的信息，不一定是下游理解任务认为有价值的信息。**

- Video Codec：基于运动和预测残差衡量信息价值。
- Semantic Codec：基于语义和任务需求衡量信息价值。

这也是你之前提出 Semantic Codec 这个想法的出发点。
