---
type: paper
tags: ['T2I', 'RL', 'Flow Matching', 'Fine-tuning', 'Reward Hacking']
status: done
summary: '抛弃传统反向 KL（不用常驻参考模型 $\pi_{\text{ref}}$），直接把在线 RL 损失 + 高质量离线数据的扩散/流匹配监督损失混在一起训（$\mathcal{L}_{\text{RL}} + \lambda\,\mathcal{L}_{\text{FM}}$），数学上等价于用前向 KL（Forward KL）把策略锚定在真实数据分布上。'
group: '多样性与塌缩防御'
---

# DDRL: Data-regularized Reinforcement Learning for Diffusion Models at Scale

[← 返回 T2I 后训练多样性专题 · 学习笔记](./t2i-post-training-diversity-reading-list.md#study-notes) · [原论文（arXiv:2512.04332）](https://arxiv.org/abs/2512.04332)

## 核心结论速查

* **一句话做法**：抛弃传统反向 KL（不用常驻参考模型 $\pi_{\text{ref}}$），直接把**在线 RL 损失 + 高质量离线数据的扩散/流匹配监督损失**混在一起训（$\mathcal{L}_{\text{RL}} + \lambda\,\mathcal{L}_{\text{FM}}$），数学上等价于用前向 KL（Forward KL）把策略锚定在真实数据分布上。
* **真·工业级背书**：DiffusionNFT 原班人马（NVIDIA Cosmos + Stanford + 清华），经**超 100 万 GPU 小时 + 上万次双盲人工评测**验证，已直接用于 Cosmos-Predict2.5 图像/视频后训练。
* **为什么前向 KL 完胜反向 KL**：传统反向 KL 天生缩峰（mode-seeking），且模型漂进 OOD 怪图区时参考模型给的惩罚不可靠；对真实数据的前向 KL（mode-covering）强迫模型覆盖整个真实数据分布，天然防过风格化、防画质崩坏、防忘本。
* **全参 ART / NFT 零成本落地**：省掉一整份全参参考模型的显存，直接在现有前向速度场回归里混入高质量 SFT/真实图文数据算 Flow Matching Loss 即可。
* **明确盲区**：极擅长兜住全局画质和自然感，但如果离线库里每条 Prompt 只有 1 张图，它**不会显式逼迫同一 Prompt 下多 Seed 画出不同构图和人脸**——适合当底盘标配，治同 Prompt 撞脸还需额外机制。

## 1. 动机：传统反向 KL 为什么在百万卡时尺度下失效？

1. **OOD 惩罚失灵**：策略模型为了刷分画出基座没见过的怪图时，参考模型 $\pi_{\text{ref}}$ 在那块区域自己也是瞎的，算出的速度场差值拦不住 Reward Hacking。
2. **天生缩峰（Mode-Seeking）**：反向 KL 只管“画出来的图基座别太讨厌”，哪怕丢掉基座原本会的 9 种构图、只死画 1 种，也不会重罚。

## 2. 解法：前向 KL = 边跑 RL 边混训高质量数据

把正则项从反向 KL $D_{\text{KL}}(p_\theta \Vert{} p_{\text{ref}})$ 换成对离线高质量数据分布 $p_{\text{data}}$ 的前向 KL：

$$
D_{\text{KL}}(p_{\text{data}} \Vert{} p_\theta) = \mathbb{E}_{x \sim p_{\text{data}}}[-\log p_\theta(x)] + \text{const}
$$

最小化数据负对数似然，在流匹配/扩散模型里正好等价于最标准的 Flow Matching / Diffusion Loss。每步训练同时跑在线 RL 批和高质量离线数据监督批，加权相加反传即可。

## 3. 落到全参 ART / NFT 的定位

* **工程上**：直接当全参基座后训练的**标配底盘**，先稳住自然画质、防油腻 AI 味和能力忘本。
* **科研上**：如果发 T2I 多样性论文，DDRL 是必须放进对比表的**最强工程基线**，用来证明“光混真实数据只能保全局画质，治不住同 Prompt 多 Seed 撞脸”。
