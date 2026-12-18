# 流式视频理解

[返回多模态学习专区](../)

## 1. 从抽帧到按变化分配视觉 Token

Wenhao Chai 在 [X 帖子](https://x.com/wenhaocha1/status/2133638322123944185)中推测，GPT-6.3 Astra 的视频理解可能借鉴了视频编解码器（Codec）的思路：**先完整编码一帧，后续帧主要为发生明显变化的区域分配新的视觉 Token。** 他在帖子里提到自己参与的 [GRT](#grt)，并推荐了相关工作 [OneVision-Encoder](#onevision-encoder)。

依据来自 [Yuwei Niu 的 API 逆向实验](https://www.lmms-lab.com/posts/openai-visual-token-compression/)。8 帧完全相同的画面只省了约 4 帧的视觉 Token，而非 7 帧。结合局部改动实验，作者推测 Astra 将相邻帧两两配对，第一帧完整保留，第二帧按 32 × 32 像素分块，用结构相似度（SSIM）判断哪些块需要更新。这套规则能解释实测的 Token 用量，但不能据此确认模型内部如何编码。

**对流式视频理解的启发**：传统抽帧决定「哪些时刻值得看」，Codec 则进一步问「这一帧里，哪些区域值得重新看」。在相同的 Token 预算下，减少对静态背景的重复编码，就有机会提高采样帧率，捕捉短暂动作。关键在于，**画面变化小，不代表事件不重要**：如何在压缩冗余时保住这些细节？

## 2. 两篇论文如何选择值得编码的区域？

[GRT](#grt) 比较相邻帧，问「**哪里变了？**」；[OneVision-Encoder](#onevision-encoder) 读取视频编码器的运动矢量和残差，问「**哪里在动，哪里经过运动补偿后仍然预测不准？**」

### 2.1 GRT：保留每一帧，只编码变化的区域 {#grt}

[Dense Video Understanding with Gated Residual Tokenization](https://arxiv.org/abs/2509.14199) · Haichao Zhang、Wenhao Chai 等

#### 动机

降低帧率会漏掉一闪而过的字幕和动作，逐帧完整编码又会反复处理静态背景。GRT 想保留原始帧率，把压缩单位从**整帧**缩小到**帧内的图像块**。

#### 方法架构图

![GRT 原文图 2：先筛选帧内变化块，再合并相似场景的关键帧 Token，最后送入视频大模型](/grt-fig2.png)

原文图 2，沿蓝色和绿色两条线看：蓝色记录场景底图，绿色记录后续变化。

#### 做法

1. **保留底图。** 每个场景的关键帧完整编码，得到蓝色的 K-Tokens。
2. **筛选变化。** 后续帧与前一帧逐块比较同一位置的结构相似度（SSIM）。低于阈值的块才进入 ViT 编码，得到绿色的 P-Tokens。
3. **合并相似场景。** 若相邻场景的关键帧表征足够相似，就合并两组 K-Tokens，保留并按顺序拼接两段的 P-Tokens，再交给视频大模型。

### 2.2 OneVision-Encoder：用视频编码器的信号选择图像块 {#onevision-encoder}

[OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence](https://arxiv.org/abs/2602.08683) · Feilong Tang 等

#### 动机

视频编码器压缩视频时，已经估计了哪里在运动、哪里难以预测。既然这些信息就在码流里，能否直接用它们分配视觉 Token，让同一个视觉编码器既能看图片，又能高效处理高帧率视频？

#### 方法架构图

![OneVision-Encoder 原文图 2：稠密视频、分段抽帧和单图三种输入共享视觉编码器，并与类别中心对齐](/onevision-encoder-fig2.png)

原文图 2，重点看左上角：同样是 2,048 个 Token，左路覆盖 64 帧，中路只看 8 张完整帧。区别在于左路不必对每帧的所有区域都编码。

#### 做法

1. **读出运动和残差。** 从 HEVC 码流中提取运动矢量和残差能量。前者反映图像块移动了多远，后者反映按运动矢量补偿后还剩多少预测误差。
2. **选择 RGB 图像块。** I 帧完整保留，P 帧根据这两个信号挑选重要区域。**运动和残差只负责选块，真正送入视觉编码器的仍是 RGB 图像块。**
3. **共享编码器。** 选块后的密集视频、分段抽取的完整帧和单张图片共用一个 Transformer，通过与类别中心做对比学习，同时学习动作和物体类别。

<NoteList folder="domains/multimodal/streaming-video" />
