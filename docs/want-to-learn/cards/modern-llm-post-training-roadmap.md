---
added: '2026-12-02'
firstStep: '精读 Tülu 3 Sec 3–6 与 8.2；OLMo 2 只跳读 32B 段落.'
---

# 现代 LLM 后训练演进图谱（2024–2026）：循着 Nathan Lambert 的视角，从 RLVR 奠基到环境级 Agentic RL

> **总纲锚点**：以 [康奈尔 2026 演讲](https://natolambert.com/slides/2026/cornell-post-training/talk) 为全景地图，以 [RLHF Book](https://rlhfbook.com/) 与 [Post-Training Course](https://rlhfbook.com/course)（重点补读 **MIT 6.7920 v2** 及 **Lecture 4 / 7 / 10**）为底座词典，配合 [How frontier models train on outcomes in 2026](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) 作 GRPO 算法家族横向速查表。

1. **打通全流程后训练 1.0 底座:** 精读 Tülu 3 Sec 3–6 与 8.2；OLMo 2 只跳读 32B 段落.
* **[Tülu 3 (arXiv:2411.15124)](https://arxiv.org/pdf/2411.15124)**（2024.11，v5 定稿于 2025.04）：现代开源后训练的工程基本功教材。完整吃透多技能 Persona 数据合成、8-gram 去污染、Dev/Unseen 盲测防过拟合、SFT `sum loss` 修复梯度累积畸变、On-policy 长度归一化 DPO，以及初代 PPO 版 RLVR 与负面避坑经验。
* **[OLMo 2 (arXiv:2501.00656)](https://arxiv.org/abs/2501.00656)**（2024.12 / 2025.03）：承上启下的过渡作。跳过预训练，只看 **32B 后训练段落**——重点把握团队首次将 RLVR 优化器从 PPO 切换为无 Critic 的 **GRPO**，以及中期退火（Midtraining）对后训练上限的托举作用。


2. **切入长思维链与现代 RLVR 2.0:** 跳过预训练，精读 Olmo 3 后训练章，点读 Olmicro Sec 4.
* **[Olmo 3 & 3.1 (arXiv:2512.13961)](https://arxiv.org/html/2512.13961)**（2025.12）：实质上的“Tülu 4”，也是长思维链时代的开源完全体。精读 **Think / Instruct / RL-Zero** 三条分支、**`Dolci`** 长推理数据套件、取代普通 DPO 的 **Delta Learning**，以及集齐零梯度组过滤、Clip-Higher 与主动采样的 **OlmoRL**；结合 3.1 观察长周期 RL 的持续涨点。
* **[Olmicro (2026.11)](https://allenai.org/papers/olmicro)**：把 OlmoRL 与 `Dolci Think SFT` 压进 2.7B 以下混合架构小底座的低算力实验台。直接翻 **Section 4**，看清极小模型直跑纯 **RL-Zero** 与长推理 SFT 蒸馏的真实能力边界。


3. **攻克 RL 采样效率与算力缩放定律:** 两篇均建议全文精读，直击大算力 RL 的核心算法瓶颈.
* **[Never Give Up / NGU (arXiv:2609.13443)](https://arxiv.org/abs/2609.13443)**（2026.09）：正面攻克 OlmoRL 仍未彻底解决的**马太效应与难题零梯度僵局**。吃透 Signal Efficiency 假说、异步队列 + 小 $K$ 快速滤除简单题、失败按概率 $p_{\text{NGU}}$ 重采、陈旧度截断（$T=4$）以及 **Anchor Pos** 优势重缩放。
* **[ScaleRL (arXiv:2510.13786)](https://arxiv.org/abs/2510.13786)**（2025.10）：回应“RL 越跑越贵却不知道终点在哪”的缩放难题。重点看其异步流式配方（CISPO + 剔除零方差与高通过率题）以及用 S 型曲线拟合、外推单环境 RL 算力与期望奖励的预测方法。


4. **迈向环境级 Agentic RL 与二次后训练:** 按沙盒合成 → 脚手架内化 → 开放任务三阶段顺序推进.
* **[TMax (arXiv:2606.23321)](https://arxiv.org/abs/2606.23321)**（2026.06）：把交互式 RL 环境构建做成可复用的工程范式。重点掌握 **9 维正交属性组合采样**、**`Auditor → Repairer` 自动审计修复单测闭环**、跳过生成期预求解过滤的减法哲学，以及用 **DPPO** 抑制推训漂移的终端 Agent 训练配方。
* **CLM / Context Language Models (Shao et al., 2026)**：对应脚手架专用化难题，研究如何通过在线 RL 让模型自主管理长程上下文，摆脱脆弱的外部硬编码 Harness 命令。
* **[Baseten × Genspark Deep Research (2026.11)](https://www.baseten.co/blog/how-baseten-and-genspark-trained-a-research-model-to-outperform-opus/)**：走出数学与代码的纯单元测试舒适区，看开放研究任务如何通过 **Search RL（半可验证奖励）→ Writing SFT（带搜索轮次锚定）→ End-to-End RL** 跑通全链路。


5. **补齐最后两块拼图：蒸馏合体与性格对齐:** 读完前面 RL 主线后再补，每篇约 30 分钟.
* **[On-Policy Distillation (Thinking Machines Lab)](https://thinkingmachines.ai/blog/on-policy-distillation/)**：补齐“多领域 RL 专家如何低成本无损合体”这一隐形支柱——学生按当前策略自采轨迹，冻结老师在每个 Token 上给 Reverse KL 稠密反馈，兼顾 RL 的在策略探索与蒸馏的高信息密度。
* **[Open Character Training (arXiv:2511.01689)](https://arxiv.org/abs/2511.01689)**（2025.11）：把模型性格与品味从大厂黑盒拉回开源实证——用宪法原则 + DPO 蒸馏 + 内省 SFT 塑形，并用显露偏好（Elo）定量验证在不损伤通用能力的前提下实现人格对齐。


---

### 贯通 5 个阶段的 3 条核心演化暗线

* **优化器与系统耦合**：从带 Critic 的同步 **PPO**（Tülu 3）→ 无 Critic **GRPO**（OLMo 2）→ 现代修补家族 **OlmoRL / DAPO / CISPO / DPPO** → 与异步推理队列深度绑定的动态采样和离策略截断（NGU、ScaleRL）。
* **信号与环境形态**：从人工/模型两两偏好对比（DPO）→ 单轮可执行答案校验（RLVR 1.0）→ 可交互沙盒环境 + 自动审计修复测试（TMax）与开放任务半可验证奖励（Genspark）。
* **整体训练配方**：从“单一全能模型一锅烩”转向**底座退火打底 → 分领域 RL 探索能力上限 → SFT / 在线蒸馏（OPD）稠密吸收合体 → 面向具体环境的二次后训练**。

[← 返回想学清单](../index.md)
