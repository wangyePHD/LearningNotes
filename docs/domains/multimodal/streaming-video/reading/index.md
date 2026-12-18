# 流式视频理解 · 论文精读 Overview

[返回专题概览](../) ｜ [LMMs-Lab · 四项工作路线图](../../lmms-lab/)

<!-- 每次用户确认读完并要求归档时，同步更新本页：把新工作接到它回应的问题上，保留方法、与已读工作的区别、关键证据和适用边界。只收已读，不提前列待读论文。 -->

## 一眼回忆：同样是少看一些块，区别在哪？

**[GRT](../#grt) 让已有模型少算重复内容；[OneVision-Encoder](../../lmms-lab/onevision-encoder) 从预训练起就教模型读稀疏输入，把省下的预算用在更多时刻。**

<div class="paper-flow">
  <div><strong>共同问题</strong>　抽帧容易漏掉短暂动作，逐帧编码又反复处理背景。</div>
  <p>↓　能否保留时间采样，只跳过没变的区域？</p>
  <div><strong>01　GRT</strong><br>完整关键帧 → 同位置比较 SSIM → 只编码变化块 → 合并相似场景的关键帧 Token</div>
  <p>↓　直接删块改变了输入分布，能否让模型从训练时就适应？</p>
  <div><strong>02　OneVision-Encoder</strong><br>读取 HEVC 运动矢量和残差 → 挑选 RGB 块 → 用 3D-RoPE 保留时空位置 → 混合稀疏与完整输入预训练</div>
</div>

## 横向对照：选什么、怎么训、证据是什么？

| 快速回忆 | [GRT · 笔记](../#grt) | [OneVision-Encoder · 精读](../../lmms-lab/onevision-encoder) |
|---|---|---|
| 怎么判断值得看？ | 同位置的块与上一帧不够相似，就留下 | 既看哪里在动，也看运动补偿后哪里仍预测不准 |
| 最终送进 ViT 的是什么？ | 关键帧与变化区域的 RGB 块 | 也是 RGB 块。运动矢量和残差只负责选块 |
| 怎么适应稀疏输入？ | 复用预训练权重和原空间位置，不额外训练 | 共享 ViT 混合训练，用聚类伪标签学习语义，再与 LLM 对齐 |
| 哪个实验最值得记？ | [表 3](https://arxiv.org/pdf/2509.14199#page=9)：只开门控，准确率 11.52% → 14.51%；再合并场景，回落到 12.62% | [表 4](https://arxiv.org/pdf/2602.08683#page=12)：同一编码器、同样 2,048 个 Patch，Diving48 提升 9.6 个百分点，Kinetics-400 只提升 0.1 个点 |
| 不能推出什么？ | 保留原位置不代表删块后语义无损 | 固定预算下表征更好，不等于端到端加速 |

## 用一个例子串起来：跳水视频

要分辨空中翻转动作，**8 帧 × 256 块**和**64 帧 × 平均 32 块**都是 2,048 个 Token。前者看清少数时刻的整个泳池，后者把更多预算留给身体姿态的连续变化。这里的 32 是全片平均值，不是每帧固定配额。

## 还没解决的问题

- **变化大就值得看吗？** 树叶晃动可能比交通灯变色更显眼，但对任务未必更重要。→ [Semantic Codec 与 RL 后训练](../rl-post-training#codec-opsd)
- **没有未来帧，预算怎么分？** 整段视频可以把候选块放在一起排 Top-K；直播时，模型不知道最重要的动作何时出现。→ [流式视频理解研究脑图](../#研究方向脑图)

<style scoped>
.paper-flow > div { border-left: 3px solid var(--vp-c-brand-1); padding: 12px 16px; background: var(--vp-c-bg-soft); border-radius: 0 8px 8px 0; line-height: 1.7; }
.paper-flow > p { margin: 8px 0; padding-left: 16px; color: var(--vp-c-text-2); font-size: 14px; }
.paper-flow strong { color: var(--vp-c-brand-1); }
</style>
