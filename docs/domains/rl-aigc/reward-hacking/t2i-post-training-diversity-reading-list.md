---
type: survey
tags: ['T2I', 'RL', 'Fine-tuning', 'Reward Hacking']
status: ongoing
summary: 'T2I RL 后训练多样性（Diversity）的完整分类清单（共 15 篇 T2I 本体 + 4 篇 LLM 跨领域高价值借鉴）'
group: '阅读主线与总览'
---

# T2I RL 后训练多样性下降：机理、诊断与解决方案

[← 返回主线 3 · 学习笔记](./forward-rl-anti-collapse-overview.md#study-notes) · [T2I 后训练学习索引](../t2i-post-training-reading-index.md#study-notes)

**T2I RL 后训练多样性（Diversity）** 的完整分类清单（共 **15 篇 T2I 本体 + 4 篇 LLM 跨领域高价值借鉴**），已标出读完的 9 篇。

## 一、机理与诊断（为什么会塌？怎么测？）

* [What Does RL Post-Training Teach Text-to-Image Models? (2611.33316)](https://arxiv.org/html/2611.33316v1) `[已读]` — 拆出 Sharpening vs Unlocking，证明 `pass@1` 锐化必然换多样性。
* [RL Post-Training in Diffusion Transformers Is Activation Steering (2026.11)](https://rl-is-steering.github.io/) — 证明 DiT RL 90%+ 增益来自极小常数层偏移，解释全局风格/构图雷同。
* [When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy (2605.12112)](https://arxiv.org/html/2605.12112v2) — 揭示“每步策略熵恒定但感知多样性照样崩塌”的悖论，提出感知熵正则。

## 二、组内样本级多样性奖励 / 优势塑形（改 Reward / Advantage）

* [GARDO (2512.24138)](https://arxiv.org/html/2512.24138v1) `[已读]` — DINOv3 最近邻距离 × 仅放大正优势 + 门控 KL + 滚动锚点（实测兼容 DiffusionNFT）。
* [**DiverseGRPO** (CVPR 2026 Highlight, arXiv:2512.21514)](https://arxiv.org/abs/2512.21514) `[已读]` — 在 GRPO 中加入组级多样性感知奖励缓解模式塌缩。
* **DPP-GRPO** — 用行列式点过程（DPP）度量组内多样性并注入奖励。
* **Miao et al.** (CVPR 2024) — *Training Diffusion Models Towards Diverse Image Generation with Reinforcement Learning*，早期扩散多样性 RL 基线。

## 三、分布级正则与后验采样（改 Regularizer / Objective）

* [DFR: Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow Models (2610.24897)](https://arxiv.org/html/2610.24897) `[已读]` — 分布凸泛函一阶变分，把 FD / MMD / DreamSim 拆成单样本可加奖励（同奖励多样性 +29%）。
* [**DDRL** (NVIDIA, 2025.12)](https://arxiv.org/abs/2512.04332) `[已读]` — RL 混入高质量真实数据流匹配损失，直接锚定自然图像流形。
* **Gradient-Informed GFlowNets** (ICLR 2025) — 用梯度引导 GFlowNet 对齐扩散后验以保多模式覆盖。
* **Directional Decoupling Alignment** (CVPR 2026) — 通过方向解耦对齐缓解扩散 RL 的偏好模式塌缩。
* **ORW-CFM-W2** — 在流匹配 RL 中引入 Wasserstein-2 分布惩罚。

## 四、采样 / Prompt / 时间步干预（不改主目标，改过程）

* [Late Activation (2612.02142)](https://arxiv.org/html/2612.02142) `[已读]` — 训练全开、推理高噪步关 LoRA，保 96% 奖励并拉高 25% CLIP 多样性（实测 ART 多样性比 NFT 更低）。
* [DRIFT / Beyond the Dirac Delta (2601.12401)](https://arxiv.org/html/2601.12401v4) `[已读]` — 采样选聚集子集 + 随时间退火的 Prompt 嵌入加噪 + 多样性奖励塑形三管齐下。
* **Explore or Converge?** (2026.08) — 按去噪前中后期切分探索与收敛目标，打破时间奖励同质化。

## 五、跨领域 LLM 高价值借鉴（T2I 尚未做透的空白）

* [Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (2504.13837)](https://arxiv.org/abs/2504.13837) — LLM 界 `pass@k` 锐化 vs 覆盖率收缩的奠基诊断论文。
* [Forty Shades of Blue / MoDA (2609.14896)](https://arxiv.org/abs/2609.14896) `[已读]` — 编号 Mode Token + 质量门控群体多样性竞争（T2I 几乎空白）。
* [DivPO: Diverse Preference Optimization (2501.18101)](https://openreview.net/pdf?id=XF9rcsXd1q) — 从高分池里专挑最不撞脸的当正样本。
* [EliteReplay (2610.22290)](https://arxiv.org/html/2610.22290) `[已读]` — 维护“高分且互异”的精英回放池，持续回放防遗忘。

## 学习笔记 {#study-notes}

- [#131 What Does RL Post-Training Teach Text-to-Image Models?](./what-does-rl-teach-t2i.md)
- [DiverseGRPO: Mitigating Mode Collapse in Image Generation via Diversity-Aware GRPO](./diversegrpo.md)
- [DRIFT / Beyond the Dirac Delta](./drift.md)
- [ReNFT: Repairing Mode Collapse in Reward Post-Training](./renft.md)
- [DDRL: Data-regularized Reinforcement Learning for Diffusion Models at Scale](./ddrl.md)
- [Forty Shades of Blue / MoDA: Mode-Conditioned Diversity Alignment](./moda.md)
- [EliteReplay: Preserving Diverse Solutions in RL Post-Training via Quality-Diversity Search](./elite-replay.md)
