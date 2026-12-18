# 流式视频理解

[返回多模态学习专区](../)

## 1. 从抽帧到按变化分配视觉 Token

Wenhao Chai 在 [X 帖子](https://x.com/wenhaocha1/status/2133638322123944185)中推测，GPT-6.3 Astra 的视频理解可能借鉴了视频编解码器（Codec）的思路：**先完整编码一帧，后续帧主要为发生明显变化的区域分配新的视觉 Token。** 他在帖子里提到自己参与的 [GRT](./grt)，并推荐了相关工作 [OneVision-Encoder](./onevision-encoder)。

依据来自 [Yuwei Niu 的 API 逆向实验](https://www.lmms-lab.com/posts/openai-visual-token-compression/)。8 帧完全相同的画面只省了约 4 帧的视觉 Token，而非 7 帧。结合局部改动实验，作者推测 Astra 将相邻帧两两配对，第一帧完整保留，第二帧按 32 × 32 像素分块，用结构相似度（SSIM）判断哪些块需要更新。这套规则能解释实测的 Token 用量，但不能据此确认模型内部如何编码。

**对流式视频理解的启发**：传统抽帧决定「哪些时刻值得看」，Codec 则进一步问「这一帧里，哪些区域值得重新看」。在相同的 Token 预算下，减少对静态背景的重复编码，就有机会提高采样帧率，捕捉短暂动作。关键在于，**画面变化小，不代表事件不重要**：如何在压缩冗余时保住这些细节？

## 2. 两篇论文如何选择值得编码的区域？

[GRT](./grt) 比较相邻帧，问「**哪里变了？**」；[OneVision-Encoder](./onevision-encoder) 读取视频编码器的运动矢量和残差，问「**哪里在动，哪里经过运动补偿后仍然预测不准？**」

<NoteList folder="domains/multimodal/streaming-video" />
