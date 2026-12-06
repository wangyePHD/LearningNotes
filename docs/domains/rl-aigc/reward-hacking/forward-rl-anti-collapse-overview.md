---
type: survey
tags: ['T2I', 'RL', 'Reward Hacking']
status: reading
summary: '在代理奖励不完美的前提下，如何防止 Forward RL 把基座的分布训塌（掉多样性）或训歪（Reward Hacking）。'
group: '阅读主线与总览'
related: ['/domains/rl-aigc/online-rl-optimizer-evolution', '/domains/rl-aigc/t2i-post-training-reading-index']
---

# 主线 3：Forward RL 的分布塌缩与 Reward Hacking

[← 返回 T2I 后训练学习索引 · 学习笔记](../t2i-post-training-reading-index.md#study-notes)

主线 3 的唯一主题是：「在代理奖励不完美的前提下，如何防止 Forward RL 把基座的分布训塌（掉多样性）或训歪（Reward Hacking）」。

它的边界只收拢成 3 个递进子问题（不扯裁判怎么训、也不扯多任务怎么合体，那些留给主线 4 和主线 5）：

1. **怎么判断塌没塌（诊断层）**：用 pass@1 vs pass@32、批内多样性、Held-out RM 区分“真涨能力”还是“拿多样性换分 / 刷榜”。
2. **为什么会塌和歪（机理层）**：拆清 Forward 路线里的锚点漂移、高噪步构图挤压、组内 std → 0 梯度爆炸，以及美学/检测器两类典型 Hacking 病型。
3. **怎么稳住分布（止血层）**：时间上保高噪构图（Late Activation）、分布上拉住基座流形（DDRL / DFR / 门控正则）、数据上防 Prompt 窄化与 CFG 双重挤压。

## 对应论文（修正版编号）

按这 3 层边界，直接对应到修正版清单里的具体论文（标 **★** 的是 Forward 路线最值得精读的 5 篇）：

| 层级 | 对应论文（修正版编号） | 在这一层解决的具体问题 |
| --- | --- | --- |
| **1. 诊断层** | ★ `#131` [What Does RL Teach](https://arxiv.org/html/2611.33316v1) | 用 `pass@1` vs `pass@32` 区分真解锁能力还是纯锐化 |
|  | ★ `#130` [RL Is Activation Steering](https://rl-is-steering.github.io/) | 诊断 RL 学到的是条件控制还是全局常数层偏移 |
| **2. 机理层** | ★ `#89` [Late Activation](https://arxiv.org/html/2612.02142) | 实测 DiffusionNFT 多样性跌至 38%，定位高噪步是塌缩元凶 |
|  | `#91` [ArtifactReward](https://arxiv.org/html/2601.03468v2) | 解剖美学 / 检测器 / 多模态三类 RM 各自诱发的伪影病型 |
|  | ★ `#86` [GARDO](https://arxiv.org/abs/2512.24138) | 拆解同组 `std → 0` 梯度爆炸与全局固定 KL 失效的原因 |
| **3. 止血层·时间** | ★ `#89` [Late Activation](https://arxiv.org/html/2612.02142) | 高噪步走基座、阈值 $\tau$ 后激活 RL，保住 96% 奖励拉回多样性 |
|  | `#90` Explore or Converge? | 按去噪前中后期切分探索与收敛目标，打破时间同质化 |
| **3. 止血层·分布** | ★ `#87` DDRL | RL 混高质量数据流匹配损失，零改造锚定 Forward 流形 |
|  | `#88` DFR | 从单图 KL 升级为 MMD / Fréchet 群体分布正则保批内覆盖 |
|  | ★ `#86` [GARDO](https://arxiv.org/abs/2512.24138) | 不确定度门控 KL + 质量门控正优势多样性 + 滚动参考锚点 |
|  | `#46` [DiffusionART](https://arxiv.org/html/2610.12572v1) | 用信赖域掩码二次恢复，解决锚点漂移且免调 EMA |
|  | `#92` [Forty Shades of Blue](https://arxiv.org/abs/2609.14896) `[跨领域·LLM]` | 模式条件化 + 质量门控多样性的通用防塌缩思想 |
| **3. 止血层·数据/CFG** | `#113` [Qwen-Image-2.0-RL](https://arxiv.org/abs/2606.27608) | 组内奖励极差筛 Prompt + Hybrid CFG 防止先验退化 |

## 学习笔记 {#study-notes}

- [T2I RL 后训练多样性下降：机理、诊断与解决方案](./t2i-post-training-diversity-reading-list.md)
- [#131 What Does RL Post-Training Teach Text-to-Image Models?](./what-does-rl-teach-t2i.md)
