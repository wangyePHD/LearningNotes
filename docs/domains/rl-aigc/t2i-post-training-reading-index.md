---
type: survey
tags: ['T2I', 'RL', 'Fine-tuning', 'Reward Model', 'DPO', 'Distillation']
status: ongoing
summary: '本清单在原 115 篇文献的基础上完成结构重构与缺口补全，共收录 131 篇具体工作（外加 3 篇大综述 与 3 个持续追踪仓库），按 6 大正交问题支柱 + 1 个横切理论诊断层 重新归类并统一连续编号（`#1`–`#131`）。'
group: '阅读主线与总览'
---

# T2I 后训练（Post-Training）全栈文献调研清单（2023.03–2026.12 · 修正重构版）

本清单在原 115 篇文献的基础上完成结构重构与缺口补全，共收录 **131 篇具体工作**（外加 **3 篇大综述** 与 **3 个持续追踪仓库**），按 **6 大正交问题支柱 + 1 个横切理论诊断层** 重新归类并统一连续编号（`#1`–`#131`）。

<!-- 保持文献编号稳定。站内笔记统一追加到页末「学习笔记」，不插入文献条目。 -->

### 本次修正说明

1. **修正维度交叉**：将原清单中耦合的“优化器 / 信用分配 / 偏好归一化”归入同一算法支柱；将原“维度六（OPD 与少步蒸馏）”和“维度九（推理搜索与白盒机理）”按问题边界拆分。
2. **修正归类错位**：将 `Pref-GRPO`、`DGPO`、`Diffusion LAIR`、`GDPO` 归回策略优化层；将 `RealGen` 归回奖励信号层；将 `PromptRL` 归回端到端系统与提示词协同层。
3. **补齐 4 大结构缺口（净增 16 篇）**：补入非 RL 监督后训练基座（3 篇）、反刷榜核心评测基准（5 篇）、2026 年 RL 设计空间关键论文（2 篇）、统一多模态 / VAR 后训练（3 篇）以及安全对齐与概念擦除（3 篇）。
4. **显式标注跨领域 / 跨模态文献**：对非 T2I 扩散本体的借鉴工作统一标记 `[跨领域借鉴·LLM]` 或 `[跨模态·Video]`，避免撰写 Related Work 时混淆适用范围。

## 总览结构表

| 维度 | 核心问题 | 子模块 | 篇数 | 编号范围 |
| :--- | :--- | :--- | :---: | :--- |
| **支柱一：监督后训练与数据基座** | RL 之前如何抬高下限 | Quality Tuning / 重标注 / 自博弈微调 | 3 | #1–#3 |
| **支柱二：裁判、奖励信号与评测基准** | 用什么标准打分与防刷榜 | 通用 RM / 潜变量 Critic / Rubric / 评测基准 | 27 | #4–#30 |
| **支柱三：策略优化、信用分配与偏好对齐** | 梯度怎么算、步级怎么分 | 在线 RL / 时空信用 / 离线 DPO / 直反传 | 55 | #31–#85 |
| **支柱四：反 Reward Hacking 与抗塌缩** | 如何防止刷分与视觉同质化 | 正则化 / 群体多样性 / 反伪影护栏 | 7 | #86–#92 |
| **支柱五：多目标合体与少步蒸馏协同** | 如何兼顾多能力与少步数 | 多教师 OPD 合体 / 少步蒸馏 × RL | 8 | #93–#100 |
| **支柱六：推理扩展、跨架构与工业落地** | 推理期涨点与系统级部署 | Test-Time Scaling / 工业配方 / UMM&AR / 安全 | 27 | #101–#127 |
| **横切层：理论总纲、机理诊断与底座** | RL 到底学到了什么 | 路径统一理论 / 白盒机理 / 统一代码库 | 4 | #128–#131 |
| **合计** | **全栈覆盖（不含综述与仓库）** | **7 大板块（保留原 115 篇 + 补缺 16 篇）** | **131** | **#1–#131** |

## 支柱一：监督后训练与数据基座（3 篇）

> 工业界 T2I 后训练的第一阶段：在进入 RL 之前，通过极高质量美学 SFT、高密度 Caption 重标注与自博弈微调抬升画质与图文遵循下限。

1. **[Emu: Enhancing Image Generation Models Using Photogenic Needles in a Haystack](https://arxiv.org/abs/2309.15807)** (2023.09) `[新增]` — 提出 Quality Tuning，证明仅用数千张精选高美学图像做 SFT 即可大幅抬升生成画质而不损失概念泛化。
2. **[DALL-E 3: Improving Image Generation with Better Captions](https://cdn.openai.com/papers/dall-e-3.pdf)** (2023.09) `[新增]` — 系统验证合成高信息密度重标注（Re-captioning）对复杂指令遵循的决定性作用，成为后续工业后训练数据工程标配。
3. **[SPIN-Diffusion: Self-Play Fine-Tuning of Diffusion Models for Text-to-Image Generation](https://arxiv.org/abs/2402.10210)** (2024.02) `[新增]` — 让扩散模型与自身早期版本博弈做迭代自改进，无需成对偏好标注即可打通 SFT 与偏好对齐。

## 支柱二：裁判、奖励信号与评测基准（27 篇）

### 2A. 经典与新一代通用标量 / 多维 RM（12 篇）

4. **ImageReward** (NeurIPS 2023) — 早期 BLIP 人类偏好评分基线。
5. **PickScore** (NeurIPS 2023) — 基于 Pick-a-Pic 的大规模人类偏好评分器。
6. **HPSv2** (2023) — CLIP 微调人类偏好基线。
7. **RichHF-18K** (CVPR 2024) — 细粒度伪影热力图 + 不对齐词位置标注。
8. **VQAScore** (ECCV 2024) — 基于 VQA 概率的组合语义对齐打分。
9. **EvalAlign** (2024.06) — SFT 多模态大模型评估忠实度与图文一致。
10. **HPSv3** (ICCV 2025) — Qwen2.5-VL 底座的宽谱高精度偏好 RM。
11. **VisionReward** (AAAI 2026) — 多维度细粒度图文/视频人类偏好拆解学习。
12. **UnifiedReward / 2.0 / Think** (2025–2026) — 统一理解与生成的思考式多模态 RM 家族。
13. **RewardDance** (2025) — 探索视觉生成奖励模型的 Scaling Law。
14. **Skywork-VL Reward** (2025.05) — 面向多模态理解与推理的高分奖励模型。
15. **RealGen** (2025.12) `[原维度三移入]` — 检测器引导的写实感防失真奖励信号。

### 2B. 原生潜变量 / DiT / 过程裁判（4 篇）

16. **LRM** (2025.02) — 带噪潜空间步级奖励模型。
17. **DRM** (2026.05) — 基于 SD3.5 直接给带噪 $x_t$ 打步级分的扩散奖励模型。
18. **DiT-Reward** (2026.06) — 复用预训练 DiT 中后层潜特征打分，省去 VAE 解码提速 1.65×。
19. **DeFlowCritic** (2026.11) — 带流匹配正则的组合对齐稠密潜变量 Critic，同时服务 GRPO 与推理期搜索。

### 2C. Rubric 规则化、推理式与编辑裁判（6 篇）

20. **RubricRL** (2025.11 / 2026.07) — 按 Prompt 动态构造视觉 Checklist 驱动 RL。
21. **AutoRubric-T2I** (2026.05) — 256 偏好对 + 课程分桶难例挖掘 + $\ell_1$ 稀疏回归学全局加权 Rubric。
22. **Think Before You Score** (2026.09) — 面向视觉生成的先思考再打分推理裁判。
23. **Rethinking Visual Reasoning in T2I RM** (2026.11) — 剖析视觉推理 RM 增益，仅用 1/6 数据超越 HPSv3。
24. **EditReward** (2025.09) — 指令引导图像编辑的专属人类偏好模型。
25. **Edit-R1 / Edit-RRM** (2026.04) — 面向图像编辑的原则拆解 CoT 推理验证器与 GCPO。

### 2D. 核心评测基准与反刷榜对照锚点（5 篇）

26. **GenEval** (NeurIPS 2023) `[新增]` — 基于目标检测的 6 项组合对齐基准（单/双物体、计数、颜色、位置、属性绑定），是 Flow-GRPO 等工作的核心评估场。
27. **DPG-Bench / ELLA** (2403.05135, 2024.03) `[新增]` — 面向密集长 Prompt 与多物体复杂属性关系的 MLLM 问答式评测基准。
28. **[T2I-CompBench++](https://karine-h.github.io/T2I-CompBench-new/)** (TPAMI 2025) `[新增]` — 8,000 条组合提示词，扩展覆盖 3D 空间关系与生成式计数。
29. **[OneIG-Bench](https://arxiv.org/abs/2506.07977)** (2506.07977, NeurIPS 2025) `[新增]` — 覆盖图文对齐、文字渲染、知识推理、风格化与多样性的中英双语全维度基准。
30. **ImgEdit-Bench** (2505.20275, 2025.05) `[新增]` — 面向指令图像编辑的统一数据集与多维评测基准。

## 支柱三：策略优化、信用分配与偏好对齐（55 篇）

### 3A. 在线 RL 核心优化器（25 篇） {#online-rl-optimizers}

**经典奠基（3 篇）**

31. **DDPO** (2023) — 首次把去噪建模为 MDP 做策略梯度。
32. **DPOK** (2023) — 引入 KL 正则稳住扩散在线 RL。
33. **DPPO** (2024) — 扩散策略梯度微调稳定性系统分析。

**反向 SDE 策略梯度流派（7 篇）**

34. **Flow-GRPO** (2505.05470, 2025.05) — ODE 转边际等价 Flow-SDE，开启流模型在线 GRPO。
35. **DanceGRPO** (2025.05) — 常数噪声调度，打通图像与视频生成 GRPO。
36. **Flow-CPS** (2025.09) — 修复 Flow-SDE 破坏噪声调度系数导致的噪点伪影。
37. **GRPO-Guard** (2025.10) — 修复 SDE 策略比率负偏置引发的隐式过优化。
38. **MixGRPO** (2507.21802, ECCV 2026) — 仅在 1–2 个滑动时间窗开 SDE，训练耗时直降 ~71%。
39. **Flow-DPPO** (2026.06) — 用散度近端约束替代 PPO 截断，稳住流模型更新。
40. **V-GRPO** (2026.04) — 简化在线去噪 RL 稳定探索。

**前向无似然 / 隐式策略主线（6 篇）**

41. **[DiffusionNFT](https://arxiv.org/html/2509.16117v1)** (2509.16117, ICLR 2026 Oral) — 抛弃反向 SDE 似然，在前向加噪流匹配里显式组合正负隐式策略。
42. **AWM (Advantage Weighted Matching)** (2025.09) — 优势加权流匹配，对齐预训练目标。
43. **AdvantageFlow** (2026.05) — 将流模型 RL 转化为优势加权最小二乘问题。
44. **MeanFlowNFT** (2026.06) — 把前向无似然 RL 推广至 MeanFlow 少步生成器。
45. **MEND** (2026.10) — 近端速度匹配（Proximal Velocity Matching），按组封顶奖励并直接对标 DiffusionNFT。
46. **[DiffusionART](https://arxiv.org/html/2610.12572v1)** (2610.12572, 2026.10) — 聚合优先奖励倾斜与信赖域掩码更新，无需可微 RM、支持 ODE 采样与成对奖励。

**最优控制 / 伴随匹配 / 有限差分（3 篇）**

47. **Adjoint Matching** (2024/2025) — 连续时间流模型随机最优控制与伴随回归。
48. **RAM** (Microsoft, 2026.05) — Reinforce Adjoint Matching，最高提速 50×。
49. **Finite Difference Flow Optimization** (ECCV 2026) — 有限差分速度场方向导数，避开高方差与网格伪影。

**组内偏好、列表排序与多目标归一化目标（4 篇，原维度三移入）**

50. **Pref-GRPO** (2025.05) `[原维度三移入]` — 组内两两成对胜率取代绝对标量分，遏制高频刷分伪影。
51. **DGPO** (2025.10) `[原维度三移入]` — 直接组内偏好优化扩散模型。
52. **Diffusion LAIR** (2026.04) `[原维度三移入]` — 列表级（Listwise）奖励感知扩散对齐。
53. **GDPO** (NVIDIA, 2026.01) `[原维度三移入]` — 多奖励先各自独立组内归一化再聚合，解决多目标优势冲淡冲突。

**2026 设计空间与似然估计反思（2 篇，新增）**

54. **[Rethinking the Design Space of RL for Diffusion Models](https://openreview.net/forum?id=TxWV9mKim9)** (ICML 2026) `[新增]` — 系统解构损失函数、似然估计与采样策略，证明 ELBO 似然估计配合 ODE 采样比单纯改 Loss 更关键（SD3.5-M 上比 Flow-GRPO 快 4.6×）。
55. **Reward Score Matching** (2026) `[新增]` — 将基于奖励的流/扩散微调统一为带奖励修正的分数匹配回归框架（收录于 [Awesome-Diffusion-RL](https://github.com/YuanaHao/Awesome-Diffusion-RL)）。

### 3B. 时空信用分配、稠密步奖励与探索加速（12 篇）

56. **TempFlow-GRPO** (2508.04324, 2025.08) — 按时间步对 RL 梯度的敏感度非均匀赋权。
57. **BranchGRPO** (2025.09) — 中间去噪步结构化分支，复用前缀稳住组内对比。
58. **G2RPO** (2025.09) — 细粒度流轨迹步级偏好对齐。
59. **TreeGRPO** (ICLR 2026) — 共享前缀树状展开，叶奖励反传聚合为每步边优势，提速 2.4×。
60. **DenseGRPO** (2026.01) — 从稀疏终局转向步级稠密奖励对齐流模型。
61. **Stepwise-Flow-GRPO** (2026.03) — 计算相邻去噪步奖励增量 $r_{t-1}-r_t$ 做精准步级奖惩。
62. **JAGG** (2026.07) — 雅可比聚合组梯度，大幅压缩扩散 GRPO 反传开销。
63. **ExploreNet** (2026.09) — 训练轻量网络输出空间非均匀探索噪声，证明探索分布的形状比幅度和 Rollout 数量更关键。
64. **SGA-Flow-GRPO** (2026.09) — 空间梯度引导的时空联合信用分配。
65. **Semantic-First MixGRPO** (2026.10) — 高噪走 ODE 锁语义结构，低噪固定 4 步开 SDE 调外观。
66. **AEGPO** (2026.02) — 基于 DiffusionNFT 生态的自适应熵引导策略优化。
67. **Routing Policy Optimization** (2026.10) — 策略路由调度提升探索稳定性。

### 3C. 离线偏好优化（DPO 家族，14 篇）

68. **Diffusion-DPO** (CVPR 2024) — 扩散模型直接偏好优化开山基线。
69. **D3PO** (CVPR 2024) — 将去噪视为多步 MDP 的离线直接偏好优化。
70. **Diffusion-KTO** (2024) — 无需成对数据、仅靠单图二值好坏标签的偏好对齐。
71. **SPO (Step-aware Preference Optimization)** (2024/2025) — 引入步级偏好模型做细粒度分步对齐。
72. **MaPO** (2024/2026) — 免参考模型、带 Margin 感知的高效偏好对齐。
73. **IterComp** (2024.10) — 多模型图库迭代组合感知反馈学习。
74. **InPO** (2025) — 反演引导的隐空间直接偏好优化。
75. **LPO** (2025.02) — 基于带噪潜变量奖励模型的步级潜空间偏好优化。
76. **D-Fusion** (2025.05) — 构造视觉一致正负样本对的高效 DPO。
77. **DenseDPO** (2025.06) `[跨模态·Video]` — 面向视频/时序细粒度局部片段的 DPO。
78. **RankDPO** (2025.10) — 基于多图排序列表的扩展偏好优化。
79. **Di3PO** (2026.02) — 双联画（Diptych）最小背景变动造正负对，定向修补文字渲染等短板。
80. **ToPO** (2026.09) — 免局部标注、用参考残差与交叉注意力把 DPO 更新精准路由到时空坐标。
81. **Geometry-Aware PO** (2026.10) — 修正各向同性 DPO 导致的离流形画质漂移。

### 3D. 可微奖励直接反传（4 篇）

82. **ReFL** (2023) — 截断去噪步直反传奖励梯度。
83. **DRaFT** (ICLR 2024) — 多步截断直反传与过优化系统剖析。
84. **AlignProp** (CVPR 2024) — 随机截断步长降低直反传内存与方差。
85. **SRPO** (2025.09) — 文本条件语义相对偏好的全轨迹直接对齐（HunyuanImage 3.0 精修核心之一）。

## 支柱四：反 Reward Hacking、正则化与抗视觉同质化（7 篇）

> 聚焦“如何在拉高奖励的同时不丢失分布多样性、不产生伪影、不遗忘预训练先验”。

86. **GARDO** (2025.12) — 不确定度门控 KL（仅罚分歧 Top ~10%）+ 滚动参考锚点 + DINOv3 正优势多样性塑形 + 去 std。
87. **DDRL** (NVIDIA, 2025.12) — RL 与高质量数据流匹配损失联合优化，防忘本。
88. **DFR** (2026.10) — 从单图 KL 升级为 MMD / Fréchet Distance 群体分布级正则，强保 DreamSim 多样性。
89. **[Late Activation](https://arxiv.org/html/2612.02142)** (2612.02142, 2026.12) — 证明 DiffusionNFT 多样性塌缩主要发生在高噪声定构图步，延迟激活可保住 96% 奖励增益并显著拉回多样性。
90. **Explore or Converge?** (2026.08) — 按去噪前中后期切分探索与收敛目标，打破时间奖励同质化。
91. **Understanding Reward Hacking / ArtifactReward** (2026.01 / 08) — 解剖三类主流奖励诱发的通用结构伪影，用 ~200 对图 + APO 造反伪影护栏。
92. **[Forty Shades of Blue (MoDA)](https://arxiv.org/abs/2609.14896)** (2609.14896, 2026.09) `[跨领域借鉴·LLM]` — 提出模式条件化 RL + 质量门控群体多样性奖励，原实验在文本 LLM（Qwen3-8B）上验证，思想可直接迁移至 T2I 防塌缩。

## 支柱五：多目标合体与少步蒸馏协同（8 篇）

> 原维度六拆分为两个目标完全不同的子方向：**5A 解决多奖励冲突与能力合体**，**5B 解决推理步数压缩与对齐协同**。

### 5A. 多目标 RL 合体与 On-Policy 蒸馏（4 篇）

93. **[DiffusionOPD](https://github.com/ali-vilab/DiffusionOPD)** (SIGGRAPH Asia 2026) — 专才 RL 教师 + 沿学生自采轨迹的闭式反向 KL 在线蒸馏，显著压制联合多奖励 RL 与级联 RL。
94. **Structure-Guided OPD** (2026.10) — 结构引导的扩散在线策略蒸馏。
95. **Centered Reward Distillation** (2026.03) — 中心化奖励蒸馏稳定扩散对齐。
96. **OPD Image-to-Video** (2026.09) `[跨模态·Video]` — 图生视频跨模态在线蒸馏迁移。

### 5B. 少步蒸馏与后训练协同（4 篇）

97. **DMD2** (NeurIPS 2024) — 改进分布匹配少步蒸馏（后续 DMDR 融合基石）。
98. **Hyper-SD** (NeurIPS 2024) — 轨迹分段一致性蒸馏结合人类反馈对齐。
99. **AnyFlow** (2026.05) — 面向任意步数的在线流图蒸馏。
100. **Systematic Post-Train Framework** (2026.04) — 验证 SFT 扩探索 + Prompt Enhancer 同源 RL + 因果蒸馏三段协同。

## 支柱六：推理扩展、跨架构适配与安全/工业落地（27 篇）

### 6A. 推理期扩展（Test-Time Scaling，6 篇）

101. **Inference-Time Scaling for Diffusion** (CVPR 2025) — 超越加步数，系统建立噪声搜索 + 验证器的测试时扩展框架。
102. **FK-SMC** (Singhal et al., 2025) — 费曼-卡茨交互粒子系统无梯度推理对齐。
103. **TTSnap** (2025) — 基于噪声剪枝的扩散测试时搜索。
104. **NR-SMC** (2026.10) — 流模型 ODE 路径引入噪声回春 + 前瞻重采样的 SMC。
105. **EBFKC** (2026.10) — 误差修正的费曼-卡茨粒子引导。
106. **Keystone** (2026.11) — 在关键去噪步评判预览图做渐进式种子剪枝。

### 6B. 工业级旗舰端到端配方与 Prompt 协同（10 篇）

107. **Seedream 3.0** (2025.04) — REPA + 轨迹定制 + 少步加速与双语文字对齐。
108. **Seedream 4.0** (2025.09) — 统一生图与编辑的 4K 高效 DiT 后训练体系。
109. **HunyuanImage 3.0** (2025.09) — 双向验证分层 Caption + CoT 先思考再画 + MixGRPO / SRPO + ReDA。
110. **Z-Image** (2025.11) — BM25 稀有度 SFT + Model Merging + Decoupled DMD & DMDR 少步 RL 一体化。
111. **LongCat-Image** (2025.12) — 开源中英双语生图底座后训练实践。
112. **DeepGen 1.0** (2026.02) — 轻量统一多模态生图/编辑模型后训练。
113. **[Qwen-Image-2.0-RL](https://arxiv.org/abs/2606.27608)** (2606.27608, 2026.06) — VLM CoT 复合裁判 + Hybrid CFG 在线 GRPO + 分任务专才教师 + 多教师 On-Policy Distillation 合体。
114. **OmniGen2** (2025.06 / 2026.04) — 多阶段指令对齐课程与上下文生图。
115. **Human-Preference Post-Training for Image Editing** (CVPR 2026) — 在 Qwen-Image-Edit 上落地的编辑偏好后训练与 RealPref-Bench。
116. **PromptRL** (2026.02) `[原维度二移入]` — 将语言模型作为 Prompt 协同进化者嵌入流模型 RL 训练环。

### 6C. 统一多模态（UMM）/ 自回归（AR & VAR）后训练（8 篇）

117. **T2I-R1** (2025.05) — BiCoT-GRPO 联合优化语义级与像素 Token 级思维链。
118. **GoT-R1** (2025.05 / 2026.04) — 语义-空间显式推理 + 在线 GRPO 专攻组合与方位。
119. **ReasonGen-R1** (2025.05) — 自回归生图 CoT 的 SFT + RL 两阶段激发。
120. **MAR-GRPO** (2026.04) — Masked AR + Diffusion Head 混合架构的稳定在线 GRPO。
121. **Uniworld-V2** (2025.10) — DiffusionNFT 与 MLLM 隐式反馈落地统一编辑。
122. **BAGEL** (2505.14683, 2025.05) `[新增]` — 14B 统一多模态基础模型，系统揭示大规模统一理解与生成后训练中的涌现能力。
123. **[Show-o2](https://arxiv.org/html/2506.15564v3)** (2506.15564, 2025.06) `[新增]` — 结合 3D 因果 VAE、自回归语言头与流匹配视觉头的两阶段原生统一多模态训练范式。
124. **VAR RL Done Right** (2026.01) `[新增]` — 针对视觉自回归（VAR）多尺度生成中的异步策略冲突提出稳定 RL 方案（收录于 [Awesome-RL-for-Multimodal-Foundation-Models](https://github.com/weijiawu/Awesome-RL-for-Multimodal-Foundation-Models)）。

### 6D. 安全对齐与概念擦除（3 篇）

125. **[ESD: Erasing Concepts from Diffusion Models](https://arxiv.org/abs/2303.07345)** (2303.07345, ICCV 2023) `[新增]` — 用负向引导做微调，将特定不安全或版权概念从权重中永久擦除。
126. **[UCE: Unified Concept Editing in Diffusion Models](https://arxiv.org/abs/2308.14761)** (2308.14761, WACV 2024) `[新增]` — 免训练闭式交叉注意力参数编辑，支持同时批量擦除风格、去偏见与内容审核。
127. **MACE: Mass Concept Erasure** (CVPR 2024) `[新增]` — 面向大规模多概念同时擦除且保留无关生成质量的后训练框架。

## 横切层：理论总纲、白盒机理诊断与代码底座（4 篇）

> 决定你对整个领域上限的认知：从数学统一视角、工程统一接口和白盒归因三个角度回答“RL 后训练究竟改变了模型什么”。

128. **Designing RL for Diffusion Models** (2026.08) `[原维度一移入]` — 路径空间统一公式打通 SDE 与前向无似然流派，提出决定稳定性的 Scale-bounded 原则。
129. **[Flow-Factory](https://www.alphaxiv.org/zh/abs/2602.12529)** (2602.12529, 2026.02) `[原维度一移入]` — 同一接口对齐 Flow-SDE / Dance-SDE / CPS 与 Flow-GRPO / GRPO-Guard / NFT / AWM。
130. **[RL Post-Training in Diffusion Transformers Is Activation Steering](https://rl-is-steering.github.io/)** (2026.11) `[原维度九移入]` — 发现 DiT RL 90%+ 增益可由仅占 LoRA 1.5% 参数量的常数层偏移向量复现。
131. **[What Does RL Post-Training Teach Text-to-Image Models?](https://arxiv.org/html/2611.33316v1)** (2611.33316, 2026.11) `[原维度九移入]` — 逐技能解剖 Flow-GRPO，严格区分“概率锐化（Sharpening）”与“空间关系能力解锁（Unlocking）”。

## 附录：大综述与持续追踪雷达库

- **全领域大综述（3 篇）**：
  - *Reinforcement Learning-driven Diffusion Models* (2026.10)
  - *Integrating RL with Visual Generative Models* (2025.08)
  - *A Survey of Flow Matching in RL* (2026.10)
- **实时追踪仓库（3 个）**：
  - [MAIR-Lab-HUST/Awesome-RL-for-Diffusion-Models](https://github.com/MAIR-Lab-HUST/Awesome-RL-for-Diffusion-Models)（覆盖扩散语言/视觉/多模态与 OPD）
  - [YuanaHao/Awesome-Diffusion-RL](https://github.com/YuanaHao/Awesome-Diffusion-RL)（按周更新，图像/视频扩散 RL 分类学清晰）
  - [weijiawu/Awesome-RL-for-Multimodal-Foundation-Models](https://github.com/weijiawu/Awesome-RL-for-Multimodal-Foundation-Models) `[新增]`（覆盖多模态视觉生成 RL 与 VAR RL）

## 修正版三层漏斗读法（131 篇怎么读）

| 层级 | 篇数 | 必读编号与重点 | 读法目标 |
| :--- | :---: | :--- | :--- |
| **Tier 0 · 精读源码与公式** | **17 篇** | `#34 Flow-GRPO`、`#41 DiffusionNFT`、`#46 DiffusionART`、`#48 RAM`、`#53 GDPO`、`#54 Rethinking Design Space`、`#68 Diffusion-DPO`（或 `#85 SRPO`）、`#86 GARDO`、`#89 Late Activation`、`#91 ArtifactReward`、`#18 DiT-Reward`、`#21 AutoRubric-T2I`、`#93 DiffusionOPD`、`#110 Z-Image`、`#113 Qwen-Image-2.0-RL`、`#128 Designing RL`、`#131 What Does RL Teach` | 吃透在线 vs 离线对照、反塌缩机理、潜变量裁判、OPD 合体与白盒归因 |
| **Tier 1 · 读清 Method + 消融表** | **约 35 篇** | 按当前课题定向通读：做算法优化扫支柱三 3A/3B；做裁判与多样性扫支柱二 2B/2C 与支柱四；做评测对齐扫支柱二 2D 与横切层 | 掌握主流变体的改动点、超参敏感性与真实收益边界 |
| **Tier 2 · 字典式查阅** | **约 79 篇** | 其余论文只记上面的一句定位 | 写 Related Work、排查特定子问题（编辑、少步蒸馏、安全擦除、UMM）时按需翻阅 |

## 学习笔记 {#study-notes}

- [主线 1：在线 RL 优化器演进线](./online-rl-optimizer-evolution.md)
- [主线 3：Forward RL 的分布塌缩与 Reward Hacking](./reward-hacking/forward-rl-anti-collapse-overview.md)
- [T2I RL 后训练多样性下降：机理、诊断与解决方案](./reward-hacking/t2i-post-training-diversity-reading-list.md)
- [#34 Flow-GRPO（专题综述）](../vision/image-rl-posttraining/flow-grpo-survey-2026.md)
- [#41 DiffusionNFT 与 DiffusionART（对比笔记）](./diffusionnft-vs-diffusionart.md)
- [#46 DiffusionART](./diffusionart.md)
- [#87 DDRL](./reward-hacking/ddrl.md)
- [#92 Forty Shades of Blue / MoDA](./reward-hacking/moda.md)
- [#93 DiffusionOPD](./opd/diffusionopd.md)
- [#95 Centered Reward Distillation](./reward-hacking/crd-centered-reward-distillation.md)
- [#110 Z-Image](../vision/z-image.md)
- [#112 DeepGen 1.0](../multimodal/deepgen.md)
- [#131 What Does RL Post-Training Teach Text-to-Image Models?](./reward-hacking/what-does-rl-teach-t2i.md)
