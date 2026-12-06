---
type: survey
tags: ['LLM', 'Reasoning', 'Fine-tuning', 'RL', 'DPO']
status: reading
summary: '按这四个层级，每一级挑了 2~3 篇最经典、最值得精读的代表作，方便你后续按图索骥：'
group: '推理与强化学习'
---

# RFT 拓展阅读：Rejection Sampling 的四个层级

按这四个层级，每一级挑了 2~3 篇最经典、最值得精读的代表作，方便你后续按图索骥：

---

## 1. 初级：单轮 Best-of-N SFT（Vanilla RFT）

- **RFT**（*Scaling Relationship on Learning Mathematical Reasoning with LLMs*, Yuan et al., 2023）
  - **看什么**：正式把 **Rejection Sampling Fine-Tuning (RFT)** 命名并做系统缩放实验的开山之作，证明了哪怕只用单轮“多采 + 过滤 + SFT”，也能显著拉高数学推理上限。
- **Llama 2**（Meta, 2023）
  - **看什么**：工业界最早公开大规模用 Rejection Sampling 做对齐的案例（在 PPO 之前先跑 RS 稳住分布，还对比了 RS 和 PPO 的各自优势）。

---

## 2. 中级：多轮迭代 + 负样本复用（Iterative RS）

- **ReST-EM**（*Beyond Human Data: Scaling Self-Training for Problem-Solving*, Google DeepMind, 2023）
  - **看什么**：把多轮迭代 RS 形式化成了 **EM 算法**（E 步采样过滤，M 步微调更新），是多轮自训练飞轮的标准理论与实验参考。
- **RAFT**（*Reward rAnked FineTuning*, Dong et al., 2023）
  - **看什么**：用 Reward Model 排序挑 Top-K 做迭代微调的经典框架，思路极其简洁，后来也被大量搬到扩散模型（T2I）对齐里。
- **Llama 3 Herd of Models**（Meta, 2024）
  - **看什么**：工业界“多轮 RS + 负样本复用给 DPO”的标准教科书。报告里的 Post-Training 章节写得很细：每一轮都用采样数据同时做 RS-SFT 和 DPO，并且加入了长度、去重等过滤规则。

---

## 3. 进阶：过程级筛选 + 提示词破冰

- **STaR**（*Self-Taught Reasoner*, Zelikman et al., 2022）
  - **看什么**：Rationalization（带 Hint 破冰）的源头。难题采全错时，把标准答案塞进上下文让模型倒推过程，再剥离答案拿去 SFT——这个思路在 2026 年的 OPSD（在线自蒸馏）里依然能看到影子。
- **ReST-MCTS\***（*LLM Self-Training via Process Reward Guided Tree Search*, Zhang et al., 2024）
  - **看什么**：把 **MCTS 树搜索 + PRM（过程奖励模型）** 接进 RS，不再等整条回答写完才扔，而是在中间步骤就剪枝筛选高分推理路径。
- **V-STaR**（*Training Verifiers for Self-Taught Reasoners*, Hosseini et al., 2024）
  - **看什么**：解决“被拒绝的负样本浪费了”的另一条高阶思路——拿 RS 过滤出来的正确和错误轨迹，专门去训一个 **Verifier（验证器）**，下一轮反过来指导采样筛选。

---

## 4. 高级：RL 专家的“能力封装”与 Agentic 轨迹 RS

- **DeepSeek-R1**（DeepSeek-AI, 2025）
  - **看什么**：**RL-to-RS 能力封装**的标杆。先用纯 RL 训出推理极强的检查点，再用它做大规模 Rejection Sampling（产出了约 60 万条推理数据），叠加语言一致性、可读性和规则过滤，混入通用数据重新 SFT 回主模型并蒸馏给小模型。
- **SWE-Gym**（*Training Software Engineering Agents and Verifiers with SWE-Gym*, Pan et al., 2024）
  - **看什么**：**长程 Agentic 轨迹 RS** 的代表。直接在真实代码仓库沙盒里跑多轮交互，以单元测试通过作为天然过滤器，收集完整的“思考 → 调工具 → 报错修正 → 通过测试”轨迹做 RS-SFT，是现在做 Agent 后训练冷启动的经典范式。

---

这套清单存着当索引就行，我们接着看你的 Slides——准备好可以翻到第 6 页。
