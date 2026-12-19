# 流式视频理解

[返回多模态学习专区](../) ｜ [论文精读 · Overview](./reading/)

## 一、流式视频理解：当前研究进展

流式视频理解（Streaming Video Understanding）正在从早期的**长视频压缩与在线问答**，逐渐发展为具备**持续感知、动态记忆、主动响应和实时交互**能力的多模态系统。早期工作主要解决视频不断输入导致的上下文膨胀问题，通过 Memory Bank、Token Compression 和 KV Cache 管理历史信息；近期工作则开始将优化前移至视觉编码阶段，研究如何根据视觉变化量动态分配计算资源。同时，模型也从被动等待用户提问，发展到自主判断何时观察、何时记忆、何时回答。最新的趋势是结合视频编码器（Codec）、世界模型（World Model）和持久化视觉记忆，使模型只为新增的、有价值的信息付出计算代价。

### 研究方向脑图

绿色标出直接利用视频码流的工作 · 2026.12

<div class="stream-map" role="group" aria-label="流式视频理解的五个研究问题与 RL 后训练">
  <strong>流式视频理解</strong>
  <dl>
    <div>
      <dt>何时看？</dt>
      <dd>按新信息量调整采样频率<br><a class="codec" href="https://arxiv.org/abs/2612.05248">CoTAC</a> · 编码比特数决定采样时机</dd>
    </div>
    <div>
      <dt>看哪里？</dt>
      <dd>选区域、调分辨率、提前停止编码<br><a class="codec" href="https://arxiv.org/abs/2607.24904">Mage-VL</a> · <a class="codec" href="https://arxiv.org/abs/2612.24502">TileStream</a> · <a href="https://arxiv.org/abs/2612.05508">StreamViT-Prune</a></dd>
    </div>
    <div>
      <dt>记什么？</dt>
      <dd>固定容量下留住新增证据<br><a class="codec" href="https://arxiv.org/abs/2612.05248">CoTAC</a> · <a href="https://arxiv.org/abs/2606.25658">CausalMem</a> · <a href="https://arxiv.org/abs/2611.31765">Dreamcatcher</a></dd>
    </div>
    <div>
      <dt>何时说？</dt>
      <dd>判断该继续观察还是主动回应<br><a class="codec" href="https://arxiv.org/abs/2607.24904">Mage-VL</a> · <a class="codec" href="https://arxiv.org/abs/2612.24502">TileStream</a> · <a href="https://arxiv.org/abs/2612.11333">StreamAPD</a></dd>
    </div>
    <div>
      <dt>跟得上吗？</dt>
      <dd>复用重叠计算，实测延迟和积压<br><a class="codec" href="https://arxiv.org/abs/2604.06036">CodecSight</a> · <a href="https://arxiv.org/abs/2603.21493">StreamingEval</a> · <a href="https://arxiv.org/abs/2608.05703">StreamArena</a></dd>
    </div>
    <div class="stream-rl">
      <dt><a href="./rl-post-training.html">RL 后训练 →</a></dt>
      <dd>如何让模型学会看什么、记什么、何时说？<br>Streaming Video Understanding × RL Post-training</dd>
    </div>
  </dl>
</div>

我认为目前可以将整个领域划分为五条主要研究路线。

| 研究方向 | 核心问题 | 代表工作 |
|---|---|---|
| Efficient Perception | 如何减少持续视觉输入的计算量？ | STC、Mage-VL、TileStream |
| Streaming Memory | 如何在有限容量下记住无限的视频？ | ReKV、CausalMem、ObjectStream |
| Proactive Interaction | 模型如何知道什么时候应该主动说话？ | Mage-VL、StreamAPD |
| Predictive Understanding | 如何识别超出预期的新信息？ | Dreamcatcher |
| Real-time System & Evaluation | 模型能否真正跟上现实世界的时间？ | CodecSight、StreamingEval、StreamArena |

**我们目前讨论的 Codec 路线，主要属于第一类，但已经逐渐延伸到了第二类和第三类。**

## 二、近期值得关注的整体研究趋势

在讲 Codec 之前，我觉得有四个趋势值得先了解。

### 趋势一：从压缩历史 Token 转向减少 Token 的产生

以前：

```text
Video → ViT → Visual Tokens → Compression → LLM
```

现在：

```text
Video → Selection → Sparse ViT → LLM
```

因为如果完整执行 ViT 后才删除 Token，视觉编码本身的计算成本并没有消失。

代表工作：

- [STC — CVPR 2026](https://arxiv.org/abs/2512.00891) · [精读笔记](./reading/stc)
- [Mage-VL — 2026.07](https://arxiv.org/abs/2607.24904)
- [StreamViT-Prune — 2026.12](https://arxiv.org/abs/2612.05508)

### 趋势二：从保存历史画面转向维护世界状态

以前的记忆是：

```text
Frame 1 + Frame 2 + Frame 3 + ...
```

现在开始探索：

```text
Previous State + New Evidence → Updated State
```

代表工作：

- [ObjectStream — 2026.07](https://arxiv.org/abs/2607.28312)：以持续存在的物体组织记忆。
- [StreamReason — 2026.12](https://arxiv.org/abs/2612.26331)：基于世界坐标维护空间记忆。
- [CausalMem — 2026.06](https://arxiv.org/abs/2606.25658)：维护在线语义基底，判断新信息是否冗余。

### 趋势三：从视觉变化量转向信息新颖性

以前判断：

> 当前帧和上一帧有什么不同？

现在开始判断：

> 当前观测和模型已有的知识、预期有什么不同？

代表工作：

- [Dreamcatcher — 2026.11](https://arxiv.org/abs/2611.31765)：利用 World Model 的预测误差指导视觉记忆。
- [CausalMem — 2026.06](https://arxiv.org/abs/2606.25658)：利用语义空间中的投影残差判断新增信息。

**这条路线和你刚才提出的 Semantic Codec 非常相关。**

### 趋势四：从在线问答转向主动交互

模型不仅要回答正确，还需要在正确的时间回答。

例如用户说：

> 等锅里的水烧开了告诉我。

模型需要持续观察，保持沉默，直到目标事件发生。

代表工作：

- [Mage-VL — 2026.07](https://arxiv.org/abs/2607.24904)
- [StreamAPD — 2026.12](https://arxiv.org/abs/2612.11333)
- [StreamArena — 2026.08](https://arxiv.org/abs/2608.05703)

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

<style scoped>
.stream-map { display: flex; align-items: center; margin: 1.5rem 0; font-size: 14px; line-height: 1.6; }
.stream-map strong { display: flex; align-items: center; color: var(--vp-c-brand-1); }
.stream-map strong::after, .stream-map dt::before { content: ''; width: 18px; border-top: 1px solid var(--vp-c-divider); }
.stream-map strong::after { margin-left: 8px; }
.stream-map dl { flex: 1; min-width: 0; margin: 0; }
.stream-map dl > div { position: relative; display: flex; align-items: center; padding: 10px 0; }
.stream-map dl > div::before { content: ''; position: absolute; inset: 0 auto 0 0; border-left: 1px solid var(--vp-c-divider); }
.stream-map dl > div:first-child::before { top: 50%; }
.stream-map dl > div:last-child::before { bottom: 50%; }
.stream-map dt { display: flex; align-items: center; flex: 0 0 112px; gap: 8px; font-weight: 600; }
.stream-map dd { margin: 0; }
.stream-map a { font-size: 13px; }
.stream-map .stream-rl a { font-size: 14px; }
.stream-map .stream-rl a::after { content: ''; position: absolute; inset: 0; }
.stream-map .stream-rl:hover dd { color: var(--vp-c-brand-1); }
.stream-map a.codec { color: var(--vp-c-green-1); font-weight: 600; }
@media (max-width: 680px) {
  .stream-map, .stream-map dl > div { display: block; }
  .stream-map strong::after { display: none; }
  .stream-map dl { margin-left: 6px; }
  .stream-map dl > div:first-child::before { top: 0; }
  .stream-map dl > div:last-child::before { bottom: auto; height: 22px; }
  .stream-map dd { margin-left: 26px; }
}
</style>
