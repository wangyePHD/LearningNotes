---
type: survey
tags: ['T2I', 'RL', 'Fine-tuning', 'Reward Model', 'DPO', 'Distillation']
status: ongoing
summary: '把盘子直接扩到了 115 篇可核查的具体论文（外加 3 篇大综述和 2 个持续更新仓库），按 9 个正交维度全量摊开给你：'
---

# AIGC 后训练学习索引：T2I 论文清单（2023–2026）

原论文链接保留在论文名上；有对应笔记的条目另附「站内笔记」。每新增一篇学习笔记，就在对应条目添加链接，不提前建空白页。

<!-- 保持下方条目编号稳定，Tier 0 用编号索引。新论文笔记按所属专题放置，在对应条目后追加相对路径的 [站内笔记](./...)。只做过横向对比的页标成「站内对比笔记」，不当作专篇。 -->

| 维度 | 收录篇数 |
| --- | --- |
| 1. 在线 RL 核心优化器（SDE / 无似然 / 伴随 / 理论） | 21 篇 |
| 2. 时空信用分配、稠密步奖励与探索加速 | 13 篇 |
| 3. 反 Reward Hacking、正则化与抗视觉同质化 | 12 篇 |
| 4. 离线偏好优化（DPO 家族）与可微奖励直反传 | 18 篇 |
| 5. 视觉奖励模型、潜变量裁判与 Rubric 体系 | 21 篇 |
| 6. 多目标合体、On-Policy 蒸馏与少步协同 | 8 篇 |
| 7. 工业级旗舰技术报告（端到端后训练配方） | 9 篇 |
| 8. 统一多模态 / 自回归（AR & Hybrid）T2I 后训练 | 5 篇 |
| 9. 推理期扩展（Test-Time Scaling）与白盒机理反思 | 8 篇 |
| **合计（不含综述与评测基准）** | **115 篇** |

---

## 一、在线 RL 核心优化器（21 篇）

**经典奠基（3 篇）**

1. **DDPO** (2023) — 首次把去噪建为 MDP 做策略梯度
2. **DPOK** (2023) — 引入 KL 正则稳住扩散在线 RL
3. **DPPO** (2024) — 扩散策略梯度微调稳定性系统分析

**反向 SDE 策略梯度流派（7 篇）**

4. **Flow-GRPO** (`2505.05470`, 2025.05) — ODE 转边际等价 Flow-SDE，开启流模型在线 GRPO · [专题综述](../vision/image-rl-posttraining/flow-grpo-survey-2026.md)
5. **DanceGRPO** (2025.05) — 常数噪声调度，打通图像与视频生成 GRPO
6. **[Flow-CPS](https://arxiv.org/abs/2509.05952)** (2025.09) — 修复 Flow-SDE 破坏噪声调度系数导致的噪点伪影
7. **[GRPO-Guard](https://arxiv.org/abs/2510.22319)** (2025.10) — 修复 SDE 策略比率负偏置引发的隐式过优化
8. **MixGRPO** (`2507.21802`, ECCV 2026) — 仅在 1–2 个滑动时间窗开 SDE，训练耗时直降 ~71%
9. **[Flow-DPPO](https://arxiv.org/html/2606.11025v1)** (2026.06) — 用散度近端约束替代 PPO 截断，稳住流模型更新
10. **V-GRPO** (2026.04) — 简化在线去噪 RL 稳定探索

**前向无似然 / 隐式策略主线（6 篇）**

11. **[DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)** (`2509.16117`, ICLR 2026 Oral) — 抛弃反向 SDE 似然，在前向加噪流匹配里显式组合正负隐式策略 · [站内对比笔记](./diffusionnft-vs-diffusionart.md)
12. **AWM** (Advantage Weighted Matching, 2025.09) — 优势加权流匹配，对齐预训练目标
13. **AdvantageFlow** (2026.05) — 将流模型 RL 转化为优势加权最小二乘问题
14. **MeanFlowNFT** (2026.06) — 把前向无似然 RL 推广至 MeanFlow 少步生成器
15. **[MEND](https://arxiv.org/html/2610.05954v1)** (2026.10) — 近端速度匹配（Proximal Velocity Matching），直接对标 DiffusionNFT
16. **[DiffusionART](https://arxiv.org/abs/2610.12572)** (2026.10) — 仅用标量奖励值、无需 RM 反传的可扩展高效扩散 RL · [站内笔记](./diffusionart.md)

**最优控制 / 伴随匹配 / 有限差分（3 篇）**

17. **Adjoint Matching** (2024/2025) — 连续时间流模型随机最优控制与伴随回归
18. **[RAM](https://arxiv.org/abs/2605.10759)** (Microsoft, 2026.05) — Reinforce Adjoint Matching，最高提速 50×
19. **Finite Difference Flow Optimization** (ECCV 2026) — 有限差分速度场方向导数，避开高方差与网格伪影

**理论总纲与统一代码底座（2 篇）**

20. **[Designing RL for Diffusion Models](https://arxiv.org/html/2608.14430v1)** (2026.08) — 路径空间统一公式打通 SDE 与前向无似然流派，提出决定稳定性的 **Scale-bounded 原则**
21. **[Flow-Factory](https://arxiv.org/html/2602.12529v2)** (2026.02) — 同一接口对齐 Flow-SDE / Dance-SDE / CPS 与 Flow-GRPO / GRPO-Guard / NFT / AWM

---

## 二、时空信用分配、稠密步奖励与探索加速（13 篇）

22. **TempFlow-GRPO** (`2508.04324`, 2025.08) — 按时间步对 RL 梯度的敏感度非均匀赋权
23. **BranchGRPO** (2025.09) — 中间去噪步结构化分支，复用前缀稳住组内对比
24. **G2RPO** (2025.09) — 细粒度流轨迹步级偏好对齐
25. **[TreeGRPO](https://openreview.net/pdf?id=3rZdp4TmUb)** (ICLR 2026) — 共享前缀树状展开，叶奖励反传聚合为每步边优势，提速 2.4×
26. **[DenseGRPO](https://arxiv.org/html/2601.20218v2)** (2026.01) — 从稀疏终局转向步级稠密奖励对齐流模型
27. **[Stepwise-Flow-GRPO](https://arxiv.org/html/2603.28718v1)** (2026.03) — 计算相邻去噪步奖励增量 $r_{t-1}-r_t$ 做精准步级奖惩
28. **[JAGG](https://arxiv.org/abs/2607.17572)** (2026.07) — 雅可比聚合组梯度，大幅压缩扩散 GRPO 反传开销
29. **[ExploreNet](https://arxiv.org/html/2609.38329v1)** (2026.09) — 训练轻量网络输出空间非均匀探索噪声，证明探索分布的形状比幅度和 Rollout 数量更关键
30. **[SGA-Flow-GRPO](https://arxiv.org/html/2609.32340v1)** (2026.09) — 空间梯度引导的时空联合信用分配
31. **[Semantic-First MixGRPO](https://arxiv.org/html/2610.33460v1)** (2026.10) — 高噪走 ODE 锁语义结构，低噪固定 4 步开 SDE 调外观
32. **AEGPO** (2026.02) — 基于 DiffusionNFT 生态的自适应熵引导策略优化
33. **[Routing Policy Optimization](https://arxiv.org/html/2610.22282)** (2026.10) — 策略路由调度提升探索稳定性
34. **[PromptRL](https://arxiv.org/html/2602.01382v1)** (2026.02) — 将语言模型作为 Prompt 协同进化者嵌入流模型 RL 训练环

---

## 三、反 Reward Hacking、正则化与抗视觉同质化（12 篇）

35. **[GARDO](https://arxiv.org/html/2512.24138v1)** (2025.12) — 不确定度门控 KL（仅罚分歧 Top ~10%）+ 滚动参考锚点 + DINOv3 正优势多样性塑形 + 去 `std`
36. **DDRL** (NVIDIA, 2025.12) — RL 与高质量数据流匹配损失联合优化，防忘本
37. **[DFR](https://arxiv.org/html/2610.24897v1)** (2026.10) — 从单图 KL 升级为 MMD / Fréchet Distance 群体分布级正则，强保 DreamSim 多样性
38. **Late Activation** (2026.12) — 证明 DiffusionNFT 多样性塌缩几乎全在高噪声定构图步，延迟激活保住 96% 奖励并拉回 24% 多样性
39. **[Explore or Converge?](https://arxiv.org/html/2608.06768v1)** (2026.08) — 按去噪前中后期切分探索与收敛目标，打破时间奖励同质化
40. **[Understanding Reward Hacking / ArtifactReward](https://arxiv.org/pdf/2601.03468)** (2026.01/08) — 解剖三类主流奖励诱发的通用结构伪影，用 ~200 对图 + APO 造反伪影护栏
41. **Pref-GRPO** (2025.05) — 组内两两成对胜率取代绝对标量分，遏制高频刷分伪影
42. **DGPO** (2025.10) — 直接组内偏好优化扩散模型
43. **Diffusion LAIR** (2026.04) — 列表级（Listwise）奖励感知扩散对齐
44. **[GDPO](https://huggingface.co/papers/2601.05242)** (NVIDIA, 2026.01) — 多奖励先各自独立组内归一化再聚合，彻底解决多目标冲淡冲突
45. **RealGen** (2025.12) — 检测器引导的写实感防失真奖励
46. **Forty Shades of Blue** (`2609.14896`, 2026.09) — 质量门控 × 群体多样性 + 负向惩罚的通用防塌缩范式

---

## 四、离线偏好优化（DPO 家族）与可微奖励直反传（18 篇）

**离线偏好优化（14 篇）**

47. **[Diffusion-DPO](https://arxiv.org/abs/2311.12908)** (CVPR 2024) — 扩散模型直接偏好优化开山基线
48. **D3PO** (CVPR 2024) — 将去噪视为多步 MDP 的离线直接偏好优化
49. **Diffusion-KTO** (2024) — 无需成对数据、仅靠单图二值好坏标签的偏好对齐
50. **SPO** (Step-aware Preference Optimization, 2024/2025) — 引入步级偏好模型做细粒度分步对齐
51. **[MaPO](https://arxiv.org/html/2406.06424v2)** (2024/2026) — 免参考模型、带 Margin 感知的高效偏好对齐
52. **[IterComp](https://arxiv.org/abs/2410.07171)** (2024.10) — 多模型图库迭代组合感知反馈学习
53. **InPO** (2025) — 反演引导的隐空间直接偏好优化
54. **[LPO](https://arxiv.org/abs/2502.01051)** (2025.02) — 基于带噪潜变量奖励模型的步级潜空间偏好优化
55. **[D-Fusion](https://arxiv.org/abs/2505.22002)** (2025.05) — 构造视觉一致正负样本对的高效 DPO
56. **[DenseDPO](https://arxiv.org/abs/2506.03517)** (2025.06) — 面向视频/时序细粒度局部片段的 DPO
57. **[RankDPO](https://arxiv.org/html/2510.18353v1)** (2025.10) — 基于多图排序列表的扩展偏好优化
58. **[Di3PO](https://arxiv.org/html/2602.06355v1)** (2026.02) — 双联画（Diptych）最小背景变动造正负对，定向修补文字渲染等短板
59. **[ToPO](https://arxiv.org/html/2609.03688v2)** (2026.09) — 免局部标注、用参考残差与交叉注意力把 DPO 更新精准路由到时空坐标
60. **[Geometry-Aware PO](https://arxiv.org/html/2610.04980v1)** (2026.10) — 修正各向同性 DPO 导致的离流形画质漂移

**可微奖励直接反传（4 篇）**

61. **ReFL** (2023) — 截断去噪步直反传奖励梯度
62. **DRaFT** (ICLR 2024) — 多步截断直反传与过优化系统剖析
63. **AlignProp** (CVPR 2024) — 随机截断步长降低直反传内存与方差
64. **[SRPO](https://arxiv.org/abs/2509.06942)** (2025.09) — 文本条件语义相对偏好的全轨迹直接对齐（HunyuanImage 3.0 精修核心之一）

---

## 五、视觉奖励模型、潜变量裁判与 Rubric 体系（21 篇）

**经典与新一代通用标量 / 多维 RM（11 篇）**

65. **ImageReward** (NeurIPS 2023) — 早期 BLIP 人类偏好基线
66. **PickScore** (NeurIPS 2023) — Pick-a-Pic 大规模人类偏好评分器
67. **HPSv2** (2023) — CLIP 微调人类偏好基线
68. **RichHF-18K** (CVPR 2024) — 细粒度伪影热力图 + 不对齐词位置标注
69. **VQAScore** (ECCV 2024) — 基于 VQA 概率的组合语义对齐打分
70. **[EvalAlign](https://arxiv.org/abs/2406.16562)** (2024.06) — SFT 多模态大模型评估忠实度与图文一致
71. **HPSv3** (ICCV 2025) — Qwen2.5-VL 底座的宽谱高精度偏好 RM
72. **VisionReward** (AAAI 2026) — 多维度细粒度图文/视频人类偏好拆解学习
73. **[UnifiedReward / 2.0 / Think](https://github.com/codegoat24/UnifiedReward)** (2025–2026) — 统一理解与生成的思考式多模态 RM 家族
74. **RewardDance** (2025) — 探索视觉生成奖励模型的 Scaling Law
75. **[Skywork-VL Reward](https://arxiv.org/abs/2505.07263)** (2025.05) — 面向多模态理解与推理的高分奖励模型

**原生潜变量 / DiT / 过程裁判（4 篇）**

76. **[LRM](https://arxiv.org/abs/2502.01051)** (2025.02) — 带噪潜空间步级奖励模型
77. **[DRM](https://arxiv.org/abs/2605.25661)** (2026.05) — 基于 SD3.5 直接给带噪 $x_t$ 打步级分的扩散奖励模型
78. **[DiT-Reward](https://arxiv.org/html/2606.23626v1)** (2026.06) — 复用预训练 DiT 中后层潜特征打分，省去 VAE 解码提速 1.65×
79. **[DeFlowCritic](https://arxiv.org/html/2611.28265v1)** (2026.11) — 带流匹配正则的组合对齐稠密潜变量 Critic，同时服务 GRPO 与推理期搜索

**Rubric 规则化、推理式与编辑裁判（6 篇）**

80. **[RubricRL](https://arxiv.org/html/2511.20651v4)** (2025.11/2026.07) — 按 Prompt 动态构造视觉 Checklist 驱动 RL
81. **[AutoRubric-T2I](https://arxiv.org/html/2605.17602v1)** (2026.05) — 256 偏好对 + 课程分桶难例挖掘 + $\ell_1$ 稀疏回归学全局加权 Rubric
82. **[Think Before You Score](https://arxiv.org/html/2609.37372v2)** (2026.09) — 面向视觉生成的先思考再打分推理裁判
83. **[Rethinking Visual Reasoning in T2I RM](https://arxiv.org/html/2611.17585v1)** (2026.11) — 剖析视觉推理 RM 增益，仅用 1/6 数据超越 HPSv3
84. **[EditReward](https://arxiv.org/abs/2509.26346)** (2025.09) — 指令引导图像编辑的专属人类偏好模型
85. **[Edit-R1 / Edit-RRM](https://arxiv.org/html/2604.27505v1)** (2026.04) — 面向图像编辑的原则拆解 CoT 推理验证器与 GCPO

---

## 六、多目标合体、On-Policy 蒸馏与少步协同（8 篇）

86. **[DiffusionOPD](https://arxiv.org/html/2605.15055v2)** (SIGGRAPH Asia 2026) — 专才 RL 教师 + 沿学生自采轨迹闭式反向 KL 在线蒸馏，全面压制多奖励 RL · [站内笔记](./opd/diffusionopd.md)
87. **[Structure-Guided OPD](https://arxiv.org/html/2610.21250v1)** (2026.10) — 结构引导的扩散在线策略蒸馏
88. **[Centered Reward Distillation](https://arxiv.org/abs/2603.14128)** (2026.03) — 中心化奖励蒸馏稳定扩散对齐 · [站内笔记](./reward-hacking/crd-centered-reward-distillation.md)
89. **AnyFlow** (2026.05) — 面向任意步数的在线流图蒸馏
90. **DMD2** (NeurIPS 2024) — 改进分布匹配少步蒸馏（后续 DMDR 融合基石）
91. **Hyper-SD** (NeurIPS 2024) — 轨迹分段一致性蒸馏结合人类反馈对齐
92. **[OPD Image-to-Video](https://arxiv.org/html/2609.34371v1)** (2026.09) — 图生视频跨模态在线蒸馏迁移
93. **[Systematic Post-Train Framework](https://arxiv.org/html/2604.25427v1)** (2026.04) — 验证 SFT 扩探索 + Prompt Enhancer 同源 RL + 因果蒸馏三段协同

---

## 七、工业级旗舰技术报告（9 篇）

94. **[Seedream 3.0](https://arxiv.org/html/2504.11346v2)** (2025.04) — REPA + 轨迹定制 + 少步加速与双语文字对齐
95. **[Seedream 4.0](https://arxiv.org/html/2509.20427v2)** (2025.09) — 统一生图与编辑的 4K 高效 DiT 后训练体系
96. **[HunyuanImage 3.0](https://arxiv.org/html/2509.23951v1)** (2025.09) — 双向验证分层 Caption + CoT 先思考再画 + MixGRPO / SRPO + ReDA
97. **[Z-Image](https://arxiv.org/html/2511.22699v2)** (2025.11) — BM25 稀有度 SFT + Model Merging + Decoupled DMD & DMDR 少步 RL 一体化 · [站内笔记](../vision/z-image.md)
98. **[LongCat-Image](https://arxiv.org/abs/2512.07584)** (2025.12) — 开源中英双语生图底座后训练实践
99. **[DeepGen 1.0](https://arxiv.org/abs/2602.12205)** (2026.02) — 轻量统一多模态生图/编辑模型后训练 · [站内笔记](../vision/deepgen.md)
100. **[Qwen-Image-2.0-RL](https://arxiv.org/html/2606.27608v1)** (2026.06) — Hybrid CFG 在线 RL + 分任务专才教师 + 多教师 On-Policy Distillation 合体
101. **[OmniGen2](https://arxiv.org/html/2506.18871v4)** (2025.06/2026.04) — 多阶段指令对齐课程与上下文生图
102. **[Human-Preference Post-Training for Image Editing](https://arxiv.org/abs/2604.19406)** (CVPR 2026) — 在 Qwen-Image-Edit 上落地的编辑偏好后训练与 RealPref-Bench

---

## 八、统一多模态 / 自回归 T2I 后训练（5 篇）

103. **T2I-R1** (2025.05) — BiCoT-GRPO 联合优化语义级与像素 Token 级思维链
104. **[GoT-R1](https://arxiv.org/html/2505.17022v2)** (2025.05/2026.04) — 语义-空间显式推理 + 在线 GRPO 专攻组合与方位
105. **[ReasonGen-R1](https://arxiv.org/abs/2505.24875)** (2025.05) — 自回归生图 CoT 的 SFT + RL 两阶段激发
106. **[MAR-GRPO](https://arxiv.org/html/2604.06966v1)** (2026.04) — Masked AR + Diffusion Head 混合架构的稳定在线 GRPO
107. **Uniworld-V2** (2025.10) — DiffusionNFT 与 MLLM 隐式反馈落地统一编辑

---

## 九、推理期扩展与白盒机理反思（8 篇）

108. **[Inference-Time Scaling for Diffusion](https://arxiv.org/abs/2501.09732)** (CVPR 2025) — 超越加步数，系统建立噪声搜索 + 验证器的测试时扩展框架
109. **FK-SMC** (Singhal et al., 2025) — 费曼-卡茨交互粒子系统无梯度推理对齐
110. **TTSnap** (2025) — 基于噪声剪枝的扩散测试时搜索
111. **[NR-SMC](https://arxiv.org/html/2610.25479v2)** (2026.10) — 流模型 ODE 路径引入噪声回春 + 前瞻重采样的 SMC
112. **[EBFKC](https://arxiv.org/html/2610.01933v1)** (2026.10) — 误差修正的费曼-卡茨粒子引导
113. **[Keystone](https://arxiv.org/html/2611.25530v1)** (2026.11) — 在关键去噪步评判预览图做渐进式种子剪枝
114. **[RL Post-Training Is Activation Steering](https://arxiv.org/abs/2611.26627)** (2026.11) — 发现 DiT RL 90%+ 增益可由仅占 LoRA 1.5% 参数量的常数层偏移向量复现
115. **[What Does RL Post-Training Teach T2I Models?](https://arxiv.org/html/2611.33316v1)** (2026.11) — 逐技能解剖 Flow-GRPO，严格区分“概率锐化（Sharpening）”与“空间关系能力解锁（Unlocking）”

---

### 补充：3 篇全领域大综述 & 2 个持续追踪雷达库

* **大综述**：[Reinforcement Learning-driven Diffusion Models](https://arxiv.org/html/2610.21539v1) (2026.10) · *Integrating RL with Visual Generative Models* (2025.08) · *A Survey of Flow Matching in RL* (2026.10)
* **实时追踪仓库**：[MAIR-Lab-HUST/Awesome-RL-for-Diffusion-Models](https://github.com/MAIR-Lab-HUST/Awesome-RL-for-Diffusion-Models) · [YuanaHao/Awesome-Diffusion-RL](https://github.com/YuanaHao/Awesome-Diffusion-RL)

---

### 115 篇怎么刷才不会看吐？（三层漏斗读法）

* **Tier 0 · 精读源码与公式（15 篇，决定你的上限）**：`#4 Flow-GRPO`、`#11 DiffusionNFT`、`#16 DiffusionART`、`#18 RAM`、`#20 Designing RL`、`#21 Flow-Factory`、`#35 GARDO`、`#38 Late Activation`、`#40 ArtifactReward`、`#44 GDPO`、`#78 DiT-Reward`、`#81 AutoRubric-T2I`、`#86 DiffusionOPD`、`#97 Z-Image`、`#100 Qwen-Image-2.0-RL`。
* **Tier 1 · 读清 Method + 消融表（约 35 篇）**：按你正在解的具体问题挑——比如在做 Rubric/多样性就扫完维度三和维度五；在改优化器就扫完维度一和维度二。
* **Tier 2 · 当字典查（其余 ~65 篇）**：只记上面那一句定位，写 Related Work 或碰到特定子问题（如图像编辑、少步蒸馏、离线 DPO）再翻原文。
