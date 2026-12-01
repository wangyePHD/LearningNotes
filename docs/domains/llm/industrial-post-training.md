---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'DPO', 'GRPO', 'Distillation', 'Infra']
status: reading
summary: '先建全景 → 啃透算法防崩 → 吃透 2026 在线蒸馏 → 落地工程基建'
---

# 大语言模型工业界后训练技术方案

## 学习计划

这是一份按“先建全景 → 啃透算法防崩 → 吃透 2026 在线蒸馏 → 落地工程基建”排布的 **14 天高密度学习计划**，把前面提到的 2026 年最新博客/Slides 和经典工业界技术报告全部串在了一起，每阶段都附带了往 **AIGC（Diffusion RL）** 迁移的切入点。

---

### 阶段一：建立 2026 全景地图（Day 1–2）

**目标**：先搞清 2022–2026 年后训练的四代演进（InstructGPT → RLVR → 大规模 RL → MOPD/Agentic RL），不被具体公式带偏。

| 顺序 | 资料 | 核心看点 |
| --- | --- | --- |
| **1** | **Nathan Lambert 康奈尔 Slides** (2026.11) | 52 页终极目录：四代演进、大厂算力账本、MOPD 趋势与 6 大未解难题 |
| **2** | **Baseten Engineering Blog** (2026.11) | *A guide to LLM post-training*：SFT / DPO / RLVR / OPSD 工程级横向对比 |
| **3** | **Hugging Face Blog** (2026.08) | *How frontier models train on outcomes in 2026*：理解从单轮刷题到环境级 Agentic RL 的转向 |

* **产出**：画出一张 LLM 工业级后训练管线总图，标出哪些环节是 AIGC 目前缺失的。

---

### 阶段二：核心 RL 算法与防坍塌配方（Day 3–6）

**目标**：精读 GRPO 家族的工业改良。**这一阶段对你解决 DiffusionART 20 步撞脸和模式坍塌启发最直接。**

| 顺序 | 论文 / 报告 | 必看模块与核心 Trick |
| --- | --- | --- |
| **1** | **DeepSeek-R1 & V4** | 标杆管线：`冷启动 SFT → RLVR → 拒绝采样 → 通用 RL` |
| **2** | **ByteDance DAPO** | **Clip-Higher**（非对称裁剪保探索/防熵坍塌）、**Dynamic Sampling**（过滤零方差组） |
| **3** | **Qwen3 / GSPO** | Sequence-level 重要性采样，专门治 MoE 与长周期 RL 崩坏 |
| **4** | **MiniMax CISPO & Dr. GRPO** | 裁剪重要性采样权重本身（CISPO）；去掉长度/难度隐性偏置（Dr. GRPO） |

* **AIGC 迁移对照**：把 DAPO 的“过滤零方差组”和“防熵坍塌”思路，对照你手头的 DiffusionART（`G_local` + `t_gate` + 单向熔断 `mask`），看看哪些技巧可以直接搬进扩散模型。

---

### 阶段三：2026 核心红利——在线蒸馏与细则监督（Day 7–9）

**目标**：搞懂为什么 2026 年工业界都在从纯 RLVR 转向 **OPD / OPSD / MOPD**，解决稀疏奖励“用吸管喝水”的效率瓶颈。

| 顺序 | 资料 | 核心看点 |
| --- | --- | --- |
| **1** | **VESSL AI 长文** (2026.07) | *On-policy distillation, part 1*：多领域混合 RL 的跷跷板效应、为什么 Reverse KL 省 50~100 倍算力 |
| **2** | **Thinking Machines Lab** | *On-Policy Distillation* 原创帖 + *One Year of Tinker* (2026.10，验证 CISPO / DRO / Top-k logprobs 蒸馏) |
| **3** | **MIT HAN Lab** | *Lightning OPD / OPD 2.0*：如何把大厂昂贵的在线蒸馏配方轻量化 |

* **AIGC 迁移对照**：思考怎么用 **Rubrics（细粒度视觉检查清单）** 替代单一美学标量 RM，从根源上干掉“全员牛仔衣”这类 Reward Hacking。

---

### 阶段四：工业基建、Agentic RL 与底层压榨（Day 10–14）

**目标**：补齐工程视角，看清大厂怎么在万卡集群上把长周期 RL 跑稳、跑快。

| 顺序 | 资料 | 核心看点 |
| --- | --- | --- |
| **1** | **Microsoft AI 工程博客** (2026.11) | *RL infrastructure at Microsoft AI*：3T 模型异步 Rollout 的 **Staleness（策略过时）** 与 **训推数值对齐** |
| **2** | **GLM-5 & Kimi k1.5 / K3** | 多轮 Agentic RL 信用分配、长上下文策略优化与长度控制 |
| **3** | **Thinking Machines Lab** (2026.11) | *End-to-End 4-Bit Training*：FP4 端到端训练在 RL 阶段提速 20% 且不掉点 |
| **4** | **veRL / OpenRLHF 文档** | 异步解耦架构、Hybrid Engine 显存调度、Staleness-Bounded Replay Buffer 实现 |

---

### 日常追踪与索引（长期备用）

* **GitHub 索引库**：`SergioTermann/awesome-post-training-RL`（查具体细分方向论文时当字典用）。
* **X 必看账号**：`@natolambert`、`@rasbt`、`@thinkymachines`、`@PrimeIntellect`、`@Alibaba_Qwen`、`@deepseek_ai`、`@ByteDance_Seed`。
