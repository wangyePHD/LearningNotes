---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'Reward Model', 'DPO', 'Distillation']
status: done
summary: '上半场把标准 RL 改造成 RLHF 的核心公式，下半场梳理了从 InstructGPT 到 2026 年 MOPD / Agent 的四代经典后训练配方'
pageClass: book
---

# 03 · Training Overview

[← 返回 RLHF Book 目录](./index.md)

第三章 **[Training Overview](https://rlhfbook.com/c/03-training-overview#training-overview)** 是全书承上启下的总纲，正好分成两半：**上半场把标准 RL 改造成 RLHF 的核心公式**，**下半场梳理了从 InstructGPT 到 2026 年 MOPD / Agent 的四代经典后训练配方**（其中最后一节是网页版刚新增的 2026 前沿内容）。

---

## 一、从经典 RL 到 LLM RLHF：做了哪三刀手术？

开头 [Problem Formulation](https://rlhfbook.com/c/03-training-overview#problem-formulation) 里的 [恒温器](https://rlhfbook.com/c/03-training-overview#example-rl-thermostat) 和 [倒立摆 CartPole](https://rlhfbook.com/c/03-training-overview#classic-rl-example-cartpole) 属于给初学者补 RL 基础概念的例子，可以直接跳过；真正的干货从 **[Manipulating the Standard RL Setup](https://rlhfbook.com/c/03-training-overview#manipulating-the-standard-rl-setup)** 开始：

| 维度 | 标准 RL | LLM RLHF |
| --- | --- | --- |
| **策略起点** | 随机初始化，从零试错 | 从极强的预训练底座微调 |
| **奖励信号** | 环境固定给出的函数 $r(s_t, a_t)$ | 学出来的偏好/奖励模型 $r_\theta(x, y)$ |
| **状态转移** | 存在环境动力学 $p(s_{t+1} \mid s_t, a_t)$ | 通常**无转移**：Prompt $x$ 来自数据集，回复 $y$ 不决定下一题 |
| **动作与粒度** | 单步动作；每步给分，通常折扣 $\gamma$ 小于 1 | 整段回复序列 $y$ 视作单步动作（上下文老虎机）；回复级打分且不折扣（$\gamma = 1$） |

<div class="training-loop-comparison">

<figure class="training-figure">

![标准 RL 回路](./assets/training-overview/rl.png)

<figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:rl">图 1 · 标准 RL 回路</a>（Nathan Lambert，CC BY-NC-SA 4.0）</figcaption>
</figure>

<figure class="training-figure">

![标准 RLHF 回路](./assets/training-overview/rlhf.png)

<figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:rlhf">图 4 · 标准 RLHF 回路</a>（Nathan Lambert，CC BY-NC-SA 4.0）</figcaption>
</figure>

</div>

单轮设定下，时间步和折扣因子直接消掉；再叠加上 **[Fine-Tuning and Regularization](https://rlhfbook.com/c/03-training-overview#fine-tuning-and-regularization)** 的核心约束——因为起点已经很强，必须防止策略为了刷代理高分而跑偏——就得到贯穿全书的 **RLHF 总目标（Eq. 11）**：

$$
\max_{\pi} \mathbb{E}_{\tau \sim \pi}[r_\theta(s_t, a_t)] - \beta D_{\text{KL}}\big(\pi(\cdot \mid s_t) \;\Vert{}\; \pi_{\text{ref}}(\cdot \mid s_t)\big)
$$

* **$\beta$ 决定“KL 预算（KL budget）”**：$\beta$ 越大越贴近初始参考模型 $\pi_{\text{ref}}$；$\beta$ 越小越放飞追奖励，也越容易过优化。后面的优化工作很大一部分都在研究“如何把有限的 KL 预算花在刀刃上”。

---

## 二、为什么大家宁可砸重金搭 RL 基建，也不用更简单的替代品？

在简要列出全书五大 **[Optimization Tools](https://rlhfbook.com/c/03-training-overview#optimization-tools)**（指令微调 IFT、奖励建模 RM、拒绝采样、策略梯度、直接对齐算法 DAAs）之后，Nathan 专门写了一节极具一线体感的 **[Subtle Advantages of RL](https://rlhfbook.com/c/03-training-overview#subtle-advantages-of-rl-in-post-training-language-models)**——明明 DPO 和拒绝采样好写得多，为什么前沿模型还是死磕在线 RL？除了显而易见的推理期扩展（RLVR），还有两条很难写进论文指标、但工程上反复应验的隐性红利：

1. **能磨平模型的“毛刺”与脆弱点**：RL 阶段往往能让模型聊起来更自然稳健，甚至连带修复在 vLLM 等推理引擎上的数值稳定性问题（虽然学界还没彻底解释清底层机理）。
2. **极强的“手术刀”精度（Surgical）**：RL 非常擅长精准识别 Prompt 分布边界，只动目标技能而**不会把其他通用能力“压扁（squash）”**——典型例证就是 Tülu 3 只在数学题上跑 RLVR，通用任务池完全没掉点。

---

## 三、四代经典后训练配方演进（[Canonical Training Recipes](https://rlhfbook.com/c/03-training-overview#canonical-training-recipes)）

下半场是全章最值钱的部分，按时间把 2022 到 2026 的工业界标准配方拉成了一条清晰的演化链：

<div class="roadmap-timeline">

1. **2022 · 奠基期: InstructGPT：经典三段式 RLHF**

   <em>见 [InstructGPT](https://rlhfbook.com/c/03-training-overview#instructgpt-foundational-rlhf-tools)。</em>确立了最早的标准流水线：

   * **SFT**：约 10K 人工高质量问答，教格式与基础技能；
   * **奖励模型**：约 33K Prompt（量级约 100K 偏好对）从 SFT 权重训出 RM；
   * **RLHF**：另取约 31K Prompt，让模型在线采样并按 RM 打分迭代更新。

   <figure class="training-figure">

   ![InstructGPT 的 SFT、奖励建模和 RLHF 三段式配方](./assets/training-overview/rlhf-basic.png)

   <figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:rlhf-basic-repeat">图 5 · 经典三段式 RLHF</a>（Nathan Lambert，CC BY-NC-SA 4.0）</figcaption>
   </figure>

2. **2024 · 开源全栈期: Tülu 3：多阶段数据工程 + 引入 RLVR**

   <em>见 [Tülu 3](https://rlhfbook.com/c/03-training-overview#t%C3%BClu-3-introducing-rlvr-to-instruct-models)。</em>此时闭源旗舰（如 ChatGPT、Claude）已演进到多轮迭代甚至分领域训练再合并权重（如 Cohere Command A）；Tülu 3 给出了一套完全开源的三段现代配方，并成功复用到 Llama 3.1、OLMo 2 和 SmolLM：

   * **约 1M 合成 SFT**：融合 GPT-4o / Llama 3.1 405B 合成数据打牢通用、数学与代码地基；
   * **约 1M On-policy 偏好数据**：用 DPO 大幅拉升对话体验并兼顾核心技能；
   * **约 10K Prompt 的 RLVR**：小规模可验证奖励 RL 精准拔高数学等硬技能，同时稳住全盘不掉点。

   <figure class="training-figure">

   ![Tülu 3 的目标技能与多阶段训练配方](./assets/training-overview/tulu3.png)

   <figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:tulu-3">图 7 · Tülu 3 的目标技能与多阶段配方</a>（Lambert et al., 2024，CC BY）</figcaption>
   </figure>

3. **2025 · 长推理爆发期: DeepSeek R1：把 RLVR 算力拉满**

   <em>见 [DeepSeek R1](https://rlhfbook.com/c/03-training-overview#deepseek-r1-scaling-rlvr-for-reasoning)。</em>以 o1 和 R1 为标志，算力重心彻底倒向 RLVR，这套四步骨架随后被 Qwen 3（32B / 235B）和 MiMo 7B 复现：

   * **冷启动 SFT**：从早期纯 RL 权重 R1-Zero 采 100K+ 轨迹并重度清洗，注入规范推理格式；
   * **大规模 RLVR**：在可验证推理题上直接训到收敛；
   * **拒绝采样 + SFT**：在收敛点附近做拒绝采样凑出约 800K 数据（约 3/4 推理 + 1/4 通用）重训回通用底座；
   * **混合 RL 终轮打磨**：同时叠可验证奖励与通用偏好 RM 完成收尾。

   <figure class="training-figure">

   ![DeepSeek R1 多阶段训练管线](./assets/training-overview/deepseek-r1-pipeline.png)

   <figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:deepseek-r1-pipeline">图 8 · DeepSeek R1 多阶段训练管线</a>（Guo et al., <a href="https://www.nature.com/articles/s41586-025-09422-z/figures/2">Nature 原文 Fig. 2</a>，CC BY 4.0）</figcaption>
   </figure>

4. **2026 · Agent 与多专家合体期: 转向 MOPD（多教师在线蒸馏）与 Agent 管线**

   <em>见 [Transition to MOPD and Agents](https://rlhfbook.com/c/03-training-overview#transition-to-mopd-and-agents)（**2026 网页版新增核心**）。</em>当推理模型找到编码 Agent 这个核心 PMF 后，配方出现了两大拐点——RL 算力继续狂飙，且 **MOPD（Multi-Teacher On-Policy Distillation）** 成为主流合体手段：

   * **从“拼深度”转向“拼广度”**：过去是在同一套主线上做多轮深层迭代（depth）；现在变成 **共享 SFT → 各领域分头做专属 SFT + 重度 RL 训出一批专才教师 → 用 MOPD 把多教师能力无损蒸馏进同一个最终学生模型**（breadth）。
   * **2026 工业界实况**：小米 [MiMo-V2-Flash](https://doi.org/10.48550/arXiv.2601.02780) 最先公开记录现代 MOPD 并补发专文 [MOPD](https://doi.org/10.48550/arXiv.2606.30406)；随后 [Nemotron 3 Ultra](https://doi.org/10.48550/arXiv.2606.15007)（超过 10 个专家，甚至做了两轮连续 MOPD）、[Kimi K3](https://doi.org/10.48550/arXiv.2607.24653)（9 个专家）、[DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)（超过 10 个专家）悉数跟进；而 [GLM-5](https://doi.org/10.48550/arXiv.2602.15763) 在进 MOPD 之前还叠了一套三阶段 RL 流程——说明工具箱丰富之后，各家顶级实验室的配方分化反而越来越大。

   <figure class="training-figure">

   ![共享 SFT、领域专才训练与 MOPD 合体的示意图](./assets/training-overview/rlhf-mopd.png)

   <figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:rlhf-mopd">图 9 · 多教师在线蒸馏（MOPD）</a>（Nathan Lambert，CC BY-NC-SA 4.0）</figcaption>
   </figure>

   <figure class="training-figure">

   ![GLM-5 全流程，包含 MOPD 前的三阶段 RL](./assets/training-overview/glm5-pipeline.png)

   <figcaption><a href="https://rlhfbook.com/c/03-training-overview#fig:rlhf-sequential-rl">图 10 · GLM-5 总体训练流程</a>（GLM-5 Team，<a href="https://arxiv.org/pdf/2602.15763v2#page=4">原文 Fig. 5</a>，CC BY 4.0）</figcaption>
   </figure>

</div>

---

整章到此全部学完！你会发现这一章的最后一段（`Transition to MOPD and Agents`）刚好把你前面读过的 **Nathan 康奈尔报告 + HF 2026 综述 + On-Policy Distillation** 无缝焊在了一起。

<style scoped>
.roadmap-timeline {
  --roadmap-ink: #161616;
  --roadmap-link: #1556d8;
  --roadmap-code-bg: #efeded;
  --roadmap-code-ink: #5f5f5f;
  --roadmap-gutter: clamp(2rem, 5vw, 3.4rem);
  --roadmap-rail: .72rem;
  --roadmap-badge: 1.45rem;
  font-size: clamp(1rem, 1.4vw, 1.13rem);
  overflow-wrap: anywhere;
}

.dark .roadmap-timeline {
  --roadmap-ink: var(--vp-c-text-1);
  --roadmap-link: #a6bfff;
  --roadmap-code-bg: var(--vp-c-bg-mute);
  --roadmap-code-ink: var(--vp-c-text-2);
}

.roadmap-timeline p,
.roadmap-timeline li,
.roadmap-timeline strong {
  color: var(--roadmap-ink);
  line-height: 1.75;
}

.roadmap-timeline a {
  color: var(--roadmap-link);
  text-decoration: underline;
  text-underline-offset: .12em;
}

.roadmap-timeline strong > a { font-weight: inherit; }

.roadmap-timeline :not(pre) > code {
  padding: .13em .45em;
  border-radius: 999px;
  background: var(--roadmap-code-bg);
  color: var(--roadmap-code-ink);
  font-size: .95em;
}

.roadmap-timeline > blockquote {
  margin: 1.5rem 0 1.35rem var(--roadmap-rail);
  padding: 0 0 0 calc(var(--roadmap-gutter) - var(--roadmap-rail) - 1px);
  border-left: 1px dotted var(--roadmap-ink);
}

.roadmap-timeline > blockquote > p {
  margin: 0;
  color: var(--roadmap-ink);
  font-family: inherit;
  font-size: inherit;
  font-style: italic;
  line-height: 1.75;
}

.roadmap-timeline > blockquote strong { font-style: normal; }

.roadmap-timeline > ol {
  margin: 0;
  padding: 0 0 0 var(--roadmap-gutter);
  counter-reset: roadmap-stage;
}

.roadmap-timeline > ol > li {
  position: relative;
  margin: 0;
  padding: 0 0 1.5rem;
  counter-increment: roadmap-stage;
}

.roadmap-timeline > ol > li:last-child { padding-bottom: 0; }
.roadmap-timeline > ol > li::marker { content: ''; }

.roadmap-timeline > ol > li::before {
  content: counter(roadmap-stage);
  position: absolute;
  top: calc((1.75em - var(--roadmap-badge)) / 2);
  left: calc(var(--roadmap-rail) - var(--roadmap-gutter));
  transform: translateX(-50%);
  display: grid;
  place-items: center;
  width: var(--roadmap-badge);
  height: var(--roadmap-badge);
  border: 1px solid currentColor;
  border-radius: 50%;
  color: var(--roadmap-ink);
  line-height: 1;
}

.roadmap-timeline > ol > li::after {
  content: '';
  position: absolute;
  inset: calc((1.75em + var(--roadmap-badge)) / 2 + .4rem) auto .25rem calc(var(--roadmap-rail) - var(--roadmap-gutter));
  border-left: 1px dotted var(--roadmap-ink);
}

.roadmap-timeline > ol > li > p { margin: 0; }
.roadmap-timeline > ol > li > p + p { margin-top: .45rem; font-size: .92em; }

.roadmap-timeline > ol > li > ul {
  margin: .85rem 0 0;
  padding: 0 0 0 clamp(1.1rem, 3vw, 1.95rem);
  list-style: disc;
}

.roadmap-timeline > ol > li > ul > li + li { margin-top: .7rem; }

.training-loop-comparison {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: start;
  gap: 1rem;
  margin: 1.5rem 0;
}

.training-figure { margin: 1rem 0 0; }
.training-loop-comparison .training-figure { margin: 0; }
.training-figure p { margin: 0; }
.training-figure p > img {
  width: 100%;
  margin: 0;
  background: #fff;
}

.training-figure figcaption {
  margin-top: .45rem;
  color: var(--vp-c-text-2);
  font-size: .8rem;
  line-height: 1.55;
}

@media (max-width: 580px) {
  .training-loop-comparison { grid-template-columns: minmax(0, 1fr); }
}
</style>
