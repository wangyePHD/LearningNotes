---
type: paper
tags: ['T2I', 'RL', 'GRPO', 'Reward Hacking']
status: done
summary: '针对 RL 训完后分布缩成“一根针（Dirac Delta，换多种子画同一张图）”的问题，从采样选图、Prompt 退火加噪、步级势能塑形三端同时下手。'
group: '多样性与塌缩防御'
---

# DRIFT / Beyond the Dirac Delta: Mitigating Diversity Collapse in Reinforcement Fine-Tuning for Image Generation

[← 返回 T2I 后训练多样性专题 · 学习笔记](./t2i-post-training-diversity-reading-list.md#study-notes) · [原论文（arXiv:2601.12401v4）](https://arxiv.org/html/2601.12401v4)

## 核心结论速查

* **一句话定位**：针对 RL 训完后分布缩成“一根针（Dirac Delta，换多种子画同一张图）”的问题，从**采样选图、Prompt 退火加噪、步级势能塑形**三端同时下手。
* **对你全参 ART / NFT 的真实取舍**：三招里**只有招式 2（高噪步给 Prompt 嵌入退火加噪）最便宜、可直接迁进 Forward**；招式 1 要多采 1 倍图且有清退小众构图的风险，招式 3 强绑定多步反向 MDP（GRPO），Forward 路线基本用不上。
* **实测数据与审稿实情**：在 SDv1.5 / SD3.5-M（PickScore / HPSv2）上声称同对齐下多样性提升 **3.88%–81.42%**（PickScore 下 DreamSim 多样性 +40%+）；但 [OpenReview 审稿人](https://openreview.net/forum?id=5EU8Z7LSE8) 明确指出两点硬伤——训练和评测都用 DreamSim，且肉眼看论文可视化样图时多样性提升并不明显。

## 1. 动机：为什么分布会缩成一根针？

RL 目标本质上是给原分布乘指数权重 $\exp(\frac{1}{\beta} r(x_0, c))$。组内只要冒出 1–2 个极端高分离群图，更新梯度就会被这几张图垄断，其他还不错的构图全被踩死，分布迅速塌缩成针尖。

## 2. 三板斧拆解与优缺点

1. **招式 1：奖励集中采样（Reward-Concentrated Sampling，Sec. 5.1）**
   * **做法**：每条 Prompt 先多采一倍（$2G$ 张候选图），在 **DreamSim 嵌入空间** 里找“到最近 $G-1$ 个邻居累计距离最小”的那一团 $G$ 张图进训练，扔掉外围离群图，防止极端高分尖峰一步拉塌策略。
   * **明显缺陷**：采样算力直接翻倍（$2G \to G$）；而且按视觉紧凑度挑一团彼此最像的图进训练，反而容易把稀有的小众好构图扔出训练集（防极端尖峰不如直接做 MEND 式奖励封顶）。

2. **招式 2：噪声条件化 Prompt（Noise-Conditioned Prompting，Sec. 5.2）**
   * **做法**：去噪第 $t$ 步时往文本 Prompt 嵌入 $e$ 里混入随时间退火的高斯噪声：

     $$
     \tilde{e}_t = w(t)\,e + \eta\sqrt{1 - w(t)}\,n, \quad n \sim \mathcal{N}(0, I)
     $$

     早期高噪步加的噪声最大（撑开全局构图），后期噪声退火归零（保住语义不跑题）。
   * **适用边界**：对开放美学任务（PickScore / HPS）友好且零额外采样开销；但对 OCR 写字、严格空间位置任务，早期搅乱文本嵌入容易掉准确率。

3. **招式 3：势能型多样性奖励塑形（Potential-Based Reward Shaping，Sec. 5.3）**
   * **做法**：担心直接加 $R_{\text{task}} + \lambda R_{\text{div}}$ 会篡改最优策略，于是把扩散去噪当多步 MDP，用组内 DreamSim 多样性定义状态势能 $\Phi(s_t)$，每步加相邻势能差作为内在奖励：

     $$
     R_{\text{int}}(s_t \to s_{t+1}) = \gamma\,\Phi(s_{t+1}) - \Phi(s_t)
     $$

     沿轨迹累加后中间项首尾相消，理论上满足 Ng et al. (1999) 的**最优策略不变性**。
   * **适用边界**：强绑定多步反向 MDP（GRPO），**不适用于只看终局干净图 $x_0$ 的 Forward 路线（ART / NFT）**。
