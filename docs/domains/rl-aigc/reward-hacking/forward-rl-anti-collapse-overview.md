---
type: survey
tags: ['T2I', 'RL', 'Reward Hacking']
status: reading
summary: '在代理奖励不完美的前提下，如何防止 Forward RL 把基座的分布训塌（掉多样性）或训歪（Reward Hacking）。'
---

# 主线 3：Forward RL 的分布塌缩与 Reward Hacking

[← 返回 T2I 后训练学习索引 · 学习笔记](../t2i-post-training-reading-index.md#study-notes)

主线 3 的唯一主题是：「在代理奖励不完美的前提下，如何防止 Forward RL 把基座的分布训塌（掉多样性）或训歪（Reward Hacking）」。

它的边界只收拢成 3 个递进子问题（不扯裁判怎么训、也不扯多任务怎么合体，那些留给主线 4 和主线 5）：

1. **怎么判断塌没塌（诊断层）**：用 pass@1 vs pass@32、批内多样性、Held-out RM 区分“真涨能力”还是“拿多样性换分 / 刷榜”。
2. **为什么会塌和歪（机理层）**：拆清 Forward 路线里的锚点漂移、高噪步构图挤压、组内 std → 0 梯度爆炸，以及美学/检测器两类典型 Hacking 病型。
3. **怎么稳住分布（止血层）**：时间上保高噪构图（Late Activation）、分布上拉住基座流形（DDRL / DFR / 门控正则）、数据上防 Prompt 窄化与 CFG 双重挤压。
