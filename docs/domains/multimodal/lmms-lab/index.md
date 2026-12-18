# LMMs-Lab-Yuwei Niu 论文精读

[返回流式视频理解 · 论文精读 Overview](../streaming-video/reading/) ｜ [Yuwei Niu 的原帖](https://x.com/purshow04/status/2133642771240214984) · [LMMs-Lab](https://www.lmms-lab.com/)

## 四项工作的递进关系

共同问题：**视觉 Token 有限，怎样让模型看到更多时刻，又不漏掉重要细节？** 图中箭头表示研究问题的递进，不代表四个模型依次继承权重。

<div class="codec-flow" role="group" aria-label="从稀疏视觉编码到实时音视频交互">
  <section>
    <header><b>01　OneVision-Encoder</b><small>视觉编码器</small></header>
    <strong>同样的预算，怎样从看 8 帧变成看 64 帧？</strong>
    <div>关键帧完整保留，其余帧按运动矢量和残差挑选 RGB 块。让 ViT 从预训练阶段就学习这种稀疏输入。</div>
  </section>
  <aside>视觉编码器能看懂稀疏输入了，语言模型呢？</aside>
  <section>
    <header><b>02　LLaVA-OneVision-2</b><small>多模态大模型</small></header>
    <strong>怎样让语言模型知道选出的块来自何时、何地？</strong>
    <div>把分散的图像块拼成画布，保留原始时空坐标，再与语言模型对齐，让模型能根据这些证据回答视频问题。</div>
  </section>
  <aside>能看完再答了，视频还在播放时怎么办？</aside>
  <section>
    <header><b>03　LLaVA-OneVision-2.5</b><small>在线交互</small></header>
    <strong>新画面到来时，该继续看还是开口？</strong>
    <div>同一套权重支持离线问答和流式交互。视频逐帧到来，模型在每一步选择沉默、回答或解说。</div>
  </section>
  <aside>直接删块可能漏掉静态细节，能否保留整幅画面？</aside>
  <section>
    <header><b>04　TileStream</b><small>实时音视频交互</small></header>
    <strong>哪些地方要看细，哪些地方可以看粗？</strong>
    <div>按编码比特开销合并相邻区域，保留每个采样帧的完整视野。在线模式每秒对齐画面、音频和文本，模型决定是否回应及输出速率。</div>
  </section>
</div>

## 阅读顺序

1. **[OneVision-Encoder](https://arxiv.org/abs/2602.08683)** — Codec 引导的视觉编码器预训练。 [已读 · 精读笔记](./onevision-encoder) ｜ [已有笔记](../streaming-video/#onevision-encoder)
2. **[LLaVA-OneVision-2](https://arxiv.org/abs/2605.25979)** — 将 Codec 范式应用到多模态大模型。 [已读 · 核心笔记](./llava-onevision-2)
3. **[LLaVA-OneVision-2.5](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct)** — 同一个模型支持离线问答与流式交互（官方模型卡）。 [已读 · 核心笔记](./llava-onevision-2-5)
4. **[TileStream](https://arxiv.org/abs/2612.24502)** — 扩展到流式视频理解和全模态交互。 [在读 · 核心笔记](./tilestream)

<NoteList folder="domains/multimodal/lmms-lab" />

<style scoped>
.codec-flow { font-size: 14px; line-height: 1.6; color: var(--vp-c-text-1, var(--foreground, #202734)); }
.codec-flow section { padding: 16px; border: 1px solid var(--vp-c-divider, var(--border, #d4dae4)); border-left: 4px solid var(--vp-c-brand-1, var(--chart-1, #3460af)); border-radius: var(--radius, 10px); }
.codec-flow section:last-child { border-left-color: var(--vp-c-green-1, var(--chart-2, #178165)); }
.codec-flow header { display: flex; align-items: baseline; justify-content: space-between; gap: 2px 12px; flex-wrap: wrap; }
.codec-flow b { font-size: 16px; color: var(--vp-c-brand-1, var(--chart-1, #3460af)); }
.codec-flow section:last-child b { color: var(--vp-c-green-1, var(--chart-2, #178165)); }
.codec-flow strong { display: block; margin: 6px 0 2px; }
.codec-flow small, .codec-flow aside, .codec-flow section div { color: var(--vp-c-text-2, var(--muted-foreground, #596477)); }
.codec-flow aside { display: flex; align-items: center; gap: 12px; padding: 6px 0 6px 18px; font-size: 13px; }
.codec-flow aside::before { content: '↓'; font-size: 23px; line-height: 1.2; color: var(--vp-c-brand-1, var(--chart-1, #3460af)); }
</style>
