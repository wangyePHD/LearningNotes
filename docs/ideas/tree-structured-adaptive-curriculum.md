---
type: idea
tags: ['RL', 'Diffusion', 'T2I', 'Data-centric', 'Efficiency', 'Hypothesis']
status: ongoing
summary: '题库应该是训练过程的产物之一，而不只是训练的输入。'
models: ['SeFi-Image-5B', 'DiffusionART']
related: ['/projects/sefi-5b-art-rl-eval', '/domains/rl-aigc/diffusionart']
---

# Tree-Structured Adaptive Curriculum for RL Post-Training

**面向 RL 后训练的树结构自适应课程学习**

聚焦到图像生成和算力预算，也可以叫 **Budget-Aware Task Tree Evolution for Diffusion Reinforcement Learning**（面向扩散模型强化学习的计算预算感知任务树演化）。

> 题库应该是训练过程的产物之一，而不只是训练的输入。

## 从 EXP54 后期的训练信号说起

[EXP54](/projects/sefi-5b-art-rl-eval) 每轮抽 8 道题，每题生成 16 张图。原版 Dynamic Filtering 用的是塑形前的结构分：组内均值 ≥ 0.85 且标准差 < 0.05，就不让这组参与更新。

| 训练阶段 | 抽到的组数 | 过滤后保留 | 保留率 |
|---|---:|---:|---:|
| 第 1–10 轮 | 80 | 55 | 68.75% |
| 第 11–20 轮 | 80 | 29 | 36.25% |
| 第 21–30 轮 | 80 | 14 | 17.50% |

已经饱和的组被过滤掉了，但生成 16 张图的算力已经花出去了。更重要的是，**过滤之后，拿什么题补进来？**

看起来有 1,815 条不同的 Prompt，实际只有 81 个动作模板。到第 30 轮，RL 只抽到过 233 条不同的 Prompt，却已经覆盖了 75 个动作模板。即使继续扩充文本，如果只是换人物、衣服、光线和背景，也未必能持续提供新的训练难度。

我关心两件事：

1. 怎么在 RL 训练当中，快速知道模型对这个题已经学得很好了？
2. 在当前的算法设计下，怎么去动态补一些数据进来？模型现在最应该学什么？哪些已经学会了，哪些暂时学不会，应该先给它一些中间难度的题？

## 用任务树记住模型学到了哪里

每道种子题都可以作为一个根节点，合起来是一片任务森林。**节点是一道具体的题，边表示一道题是从哪道题演化来的。** 这里的树跨训练轮次保留，不是同一个 Prompt 内部的去噪轨迹树。

每个节点记下 Prompt、父子关系、在哪个训练阶段采过多少张、多少张合格、当时的 Reward 和掌握状态。保留历史，但判断当前状态时更看重近期结果：早期的 2/16 和后期的 16/16 不应该直接平均。

### 节点内：先采 4 张，再决定是否采到 8 张或 16 张

先用一个简单的定义：单张图的 Reward 超过阈值算合格，组内全部合格，或者合格比例达到要求，就暂时认为这道题已经掌握。这里的「掌握」只针对当前 Reward 的判定标准。

例如目标是 16 张，先采 4 张。如果 4 张分数都很高，可以提前停，也可以再采 4 张确认；如果有好有坏，就补齐到 16 张用于 ART 训练。如果一直没有成功样本，记下这道题，考虑先给模型出一道中间题。

用 EXP54 已有的 240 组日志，按原始 `sample_index` 顺序回放，以 `struct_reward ≥ 0.8` 为单图合格标准：

| 提前停止条件 | 满足条件的组 | 其中最终 16/16 合格 | 理论减少的采样量 |
|---|---:|---:|---:|
| 前 4 张全部合格 | 176 | 137（77.8%） | 55.0% |
| 前 8 张全部合格 | 156 | 137（87.8%） | 32.5% |

这是历史回放，不是实际 GPU 加速比。前 4 张全部合格的 176 组里，有 39 组在后续仍出现了不合格的图。**这一次是否值得继续采，和以后是否还要再看这道题，是两个决定。**

### 节点间：学会了就加难，学不会就补中间题

```text
一个人单手拿杯子（已掌握）
├── 一个人双手拿杯子（已掌握）
│   └── 一个人双手拿两个不同的杯子（正在学习）
└── 两个人分别拿着杯子（中间题）
    └── 两个人交接一个杯子（暂时学不会）
```

假如「一个人拿杯子」已经很稳定，但「两个人交接一个杯子」一直做不对，就在两者之间补一道「两个人分别拿着杯子」。中间题是否真的更容易、学完能否迁移回原题，需要让当前模型自己试。

训练时优先从**当前能力边界（Active Frontier）**选题。已经掌握的节点降低采样频率，偶尔复查；有成功也有失败的节点继续训练；暂时没有成功样本的节点，尝试增加探索或拆出中间任务。树的结构随模型能力变化，不需要离线预先定义好未来每一步的题库。

还有一个值得想的问题：EXP54 的 240 组里有 233 条不同的 Prompt。如果只按 Prompt ID 记忆，历史很少能被复用。模型已经会拿苹果、拿橘子、拿杯子，第一次遇到「拿梨」时，能否借用相邻节点的经验，而不必从零开始估计难度？

## 相关工作

### 图像生成 RL

| 论文 | 与这个想法的关系 |
|---|---|
| [Getting Space Right: Agentic Rewards for Image Generation · §4](https://arxiv.org/html/2610.14852v1#S4) | 预定义 13 个空间能力节点及其依赖关系，根据掌握度解锁、复查和补练。每组生成 24 张，取 4 张评估掌握度；不同于先生成 4 张再决定是否继续。 |
| [SAIL-RL: Supervising Diffusion Reinforcement Learning with Agents in the Loop](https://arxiv.org/abs/2612.11205) | 从训练中的图片和逐项得分更新出题与评分策略，跨轮次记住失败模式和出题经验。 |
| [CGPO: Curriculum Group Policy Optimization · §3.1](https://arxiv.org/html/2605.17807v1#S3.SS1) | 根据组内奖励方差更新已有 Prompt 的采样概率，平滑历史记录，并给未抽到的题保留机会。 |
| [APT: Feedback-Driven Agentic Post-Training for Text-to-Image Generation](https://arxiv.org/abs/2610.18097) | 用评测反馈诊断当前弱点，生成下一轮训练 Prompt 和评分细则。 |
| [AEGPO: Adaptive Entropy-Guided Policy Optimization for Diffusion Models · §4.1](https://arxiv.org/html/2602.06825v1#S4.SS1) | 根据注意力熵变化分配不同的 Rollout 数量，在固定总预算下给不同题分配 8 张或 16 张。 |
| [CompGen: Synthetic Curriculum Reinforces Compositional Text-to-Image Generation](https://arxiv.org/abs/2511.18378) | 用场景图组织组合生成任务、估计难度并安排课程。 |

### LLM、Agent RL 与自动课程学习

| 论文 | 与这个想法的关系 |
|---|---|
| [DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback · §2.1.3](https://arxiv.org/html/2410.06215v1#S2.SS1.SSS3) | 用技能树森林组织学习状态。Explore 增加子技能，Exploit 调整已有子技能的数据预算。学生主要靠生成数据做监督微调。 |
| [LADDER: Self-Improving LLMs Through Recursive Problem Decomposition · §3](https://arxiv.org/html/2503.00735v1#S3) | 以具体难题为根，递归生成更简单的变体。先构建变体树，再在树上做 RL。 |
| [CLPO: Curriculum Learning meets Policy Optimization for LLM Reasoning](https://arxiv.org/abs/2509.25004) | 从当前 Rollout 判断难度，给中等题增加变体，简化困难题。 |
| [SARA: Early Verdicts, Better Budgets · §3](https://arxiv.org/html/2607.26253v1#S3) | 根据部分 Rollout 更新成功率的 Beta 后验，决定保留、放弃或继续采样，把省下的预算转给新题。 |
| [Efficient RLVR Scheduling via Graph-Structured Online Difficulty Estimation](https://arxiv.org/abs/2608.17941) | 让相关题目共享 Rollout 反馈，缓解新题没有历史、旧题的历史已经过时这两个问题。 |
| [NGU: Learning to Solve Hard Problems in RL for LLMs by Never Giving Up](https://arxiv.org/abs/2609.13443) | 简单题尽早停止，把更多采样预算留给还没出现成功轨迹的困难题。 |
| [AutoEnvScaling: Automating the Data Flywheel with Terminal Agents · §3](https://arxiv.org/html/2610.14163v1#S3) | 根据父任务的成功率和失败轨迹生成更难或更简单的环境，验证和校准后补回训练池。 |
| [CASE: Learning at and Beyond the Competence Boundary for On-Policy Post-Training · §4](https://arxiv.org/html/2612.06757v1#S4) | 重新筛选当前有成功也有失败的题，根据反复出现的错误生成中间练习。Teacher 出题，学生用自己的 On-policy 轨迹学习。 |

## 真正想验证的问题

树结构、动态出题、序贯采样各自都有先例。放到 EXP54 里，我最想弄清楚的是：**同一道题前 4 张都合格后，下一份算力应该花在哪里？**

- 再采 4 张，确认这道题是否已经掌握？
- 从这个节点出一道更难的子题？
- 把预算转给另一个仍在学习的节点，或者给始终失败的任务补一道中间题？

保留 DiffusionART 的优化目标，把选题、补题和采样数量放在一起考虑。最终比较的是固定计算预算下的能力增长，而不只是过滤后剩下多少组。
