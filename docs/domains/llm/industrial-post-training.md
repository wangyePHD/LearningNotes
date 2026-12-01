---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'DPO', 'GRPO', 'Distillation', 'Infra']
status: reading
summary: '先建全景 → 再啃大厂一手报告 → 最后看开源工程实现'
---

# 大语言模型工业界后训练技术方案

## 学习计划

按“先建全景 → 再啃大厂一手报告 → 最后看开源工程实现”的顺序，挑了最值得读的几份资料（涵盖 2025–2026 年最新工业实践）：

### 一、先建立全景认知（2 篇 2026 年高质量长文）

1. **Baseten Engineering Blog — *A guide to LLM post-training*（2026.11）**
   - **看什么**：直接把工业界目前所有的主流后训练路线（SFT、DPO、RLVR/GRPO、Distillation）放在一起做工程级对比。最难得的是把 2026 年很火的 **OPSD（On-Policy Self-Distillation）** 的真实坑点（比如前缀出错后 Teacher 信号退化、Forward KL vs Reverse KL 的取舍）讲得非常透彻。
2. **Hugging Face Blog — *How frontier models train on outcomes in 2026*（2026.08）**
   - **看什么**：专门梳理从早期 GRPO 到 2026 年 **Agentic RL（基于真实环境结果训练）** 的范式转移，读完能迅速理解为什么工业界现在都在卷多轮交互和沙盒环境，而不是单轮刷题。

---

### 二、必读的大厂一手技术报告（直接看工业配方）

如果时间有限，优先挑下面这 5 份报告的 **Post-Training / RL 章节**精读，基本覆盖了 90% 的工业界核心 trick：

| 报告 / 论文 | 机构 | 核心干货（重点看什么） |
| --- | --- | --- |
| **DAPO Technical Report** | ByteDance Seed | **治熵坍塌的工业圣经**。开源了大规模 RL 系统细节，重点看 **Clip-Higher**（非对称裁剪保多样性）和 **Dynamic Sampling**（过滤零方差样本），对你做 AIGC 防模式坍塌最有直接启发。 |
| **DeepSeek-R1 & DeepSeek-V4** | DeepSeek | **RLVR 标杆管线**。看纯 RL 涌现、多阶段 `冷启动 SFT → RLVR → 拒绝采样 → 通用 RL` 的完整流水线，以及长上下文下的高效后训练策略。 |
| **Qwen3 / GSPO 系列报告** | Alibaba Qwen | **MoE 与长周期 RL 稳定性**。重点看 **GSPO（Sequence-level 重要性采样）** 怎么解决大规模 MoE 模型在 RL 里的路由抖动崩坏，以及多阶段能力融合。 |
| **Kimi k1.5 / K3 技术报告** | Moonshot AI | **长上下文 RL 与策略优化**。在在线策略优化、长度惩罚控制、以及从单轮推理迈向多模态/Agentic 后训练上的工程细节给得非常实在。 |
| **GLM-5: from Vibe Coding to Agentic Engineering** | Zhipu AI & 清华 | **2026 年 Agentic RL 代表**。重点看怎么把代码仓库、工具调用和多轮交互环境接进后训练管线，解决长程稀疏奖励问题。 |

---

### 三、看真实工程基建与持续追踪

- **开源 RL 引擎文档：`veRL`（字节火山引擎） & `OpenRLHF`**
  - 论文通常只写公式，真正决定能不能跑通的工程细节（**异步 Rollout 与 Training 解耦、Hybrid Engine 显存调度、训推精度对齐、带时效控制的 Replay Buffer**）都在这两个框架的官方文档和 Tech Blog 里。
- **MIT HAN Lab — *LLM Post Training* 项目主页**
  - 2026 年产出了大量高性价比后训练工作（如 **Lightning OPD / OPD 2.0** 离线在线蒸馏、**QeRL** 量化强化学习、**SMEPO** 语义掩码引导），适合看学术界怎么把大厂昂贵的 RL 配方做轻量化。
- **GitHub 持续追踪库：`SergioTermann/awesome-post-training-RL`**
  - 整理得非常干净且更新到 2026 年底，按**防熵坍塌、Experience Replay、Off-policy GRPO、Agentic Credit Assignment、前沿大厂报告**分好了类，查具体细分方向时当索引库用最省时间。

**阅读顺序建议**：先花 30 分钟扫完 **Baseten** 和 **Hugging Face** 那两篇 2026 博客建立全局地图，然后精读 **DAPO**（直接对标你关心的防多样性坍塌）和 **GSPO / DeepSeek-R1** 的后训练章节，最后按需去翻 **veRL** 的异步架构文档。
