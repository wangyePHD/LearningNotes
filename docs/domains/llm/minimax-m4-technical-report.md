---
type: paper
tags: ['LLM', 'Agent', 'Attention', 'Infra', 'Efficiency', 'RL', 'Distillation', 'Multimodal']
status: reading
summary: '在算力与显存受限的异构硬件上，通过模型—系统—硬件协同设计与先分后合的 RL，继续把开源模型的智能边界往上推。'
models: ['MiniMax-M4']
group: '模型与架构'
related: ['/domains/llm/mercor-skyrl-agent-rl', '/domains/llm/looped-llm-survey', '/infra/vllm-paged-attention']
---

# MiniMax-M4 技术报告精读：在算力约束下继续扩展智能

> 原文：[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) · [官方仓库](https://github.com/MiniMax-AI/MiniMax-M4) · [官方博客](https://www.minimax.io/blog/m4) · 本地副本 `~/paper/MiniMax_M4_Technical_Report.pdf`

![论文标题、作者与摘要（原文 p.1）](./assets/minimax-m4/m4-title-abstract.png)

M4 是一个开放权重、原生多模态的 MoE 模型：总参数 2.74T，每个 token 激活 66B，上下文窗口 1M。这篇报告真正的主线不是某一个新模块，而是回答一个问题——当算力和显存都受限时，怎么继续把模型智能往上推。

## 阅读规划（7 个 Part）

1. **背景与核心思路**（§1）：算力瓶颈到底卡在哪，作者总体怎么应对。
2. **模型架构**（§2）：MSA2 稀疏注意力、原生多模态、Muon 优化器与其它结构细节。
3. **系统栈**（§3）：KV cache 怎么卸载到 SSD，训练与推理框架怎么把硬件跑到功耗墙。
4. **预训练与中期训练**（§4–5）：数据怎么建，24K → 192K → 1M 三段怎么走。
5. **后训练（一）：任务与领域 RL**（§6.1–6.2）：RL 任务怎么批量合成，28 个领域专家怎么训。
6. **后训练（二）：MOPD 蒸馏与 Forge**（§6.3–6.4）：28 个专家怎么并回一个模型。
7. **实验与局限**（§6.5–7 + 附录）：基准与真实任务结果、结论边界、没有披露的地方。

---

## Part 1 · 问题与核心思路

### 卡在哪：算力还在涨，显存先不够了

过去两年大模型的主线就两件事：把模型做大，把强化学习（RL）的计算拉长。长程 agent 是这条路线跑出来的产物。但继续往下推，撞上的是一堵很具体的墙——**推理在总计算里占比越来越高，而 HBM 显存不够用**。一个 agent 任务跑得越久，累积的 KV cache 越大，能同时塞进显存的请求就越少；模型越大，光权重占的显存就越多，留给 KV cache 的空间更小。作者还特别强调他们要在异构硬件上训练，包括国产加速器，这些卡的显存和峰值算力本身就比英伟达旗舰少一截。所以这篇报告要解决的问题不是"怎么让模型更聪明"，而是"在算力和显存都受限的硬件上，怎么继续把智能往上推"。

### 目标与做法：模型—系统—硬件协同设计

论文的目标写得很直白，是双目标：一边推开源模型的智能上限，一边最大化**每单位算力换来的智能**，训练和推理两头都要算。做法也不是某个单点技巧，而是**模型—系统—硬件协同设计**：模型结构迁就硬件特性，软件栈把机器跑到功耗墙，同一套东西还能跨不同加速卡用。

### 训练三段式：先扩底子，再分头长专长，最后合并

预训练和中期训练管底子：从 24K 序列长度开始、从头就用稀疏注意力做预训练；中期训练再把上下文依次拉到 192K 和 1M，同时大量掺入 agentic 轨迹，把预训练和后训练的分布平滑接起来，最后用 SFT 冷启动策略。后训练管专长：先 **scale out**，在多个集群上并行训 28 个领域 RL 专家（代码与软件工程、推理与科学、设计、计算机操作、agent 等），再 **scale in**，用多教师 on-policy 蒸馏（MOPD）把 28 个专家合并成单一模型。算力分配上，中期训练和 RL 分别只占预训练预算的 20% 和 21%——大部分钱还是花在预训练上。

![Figure 2：后训练 scale-out / scale-in 与 RL scaling 总览（原文 p.4）](./assets/minimax-m4/m4-figure2-overview.png)

### 关键证据：RL 还没到顶，效率有具体数字

支持这套主张的关键证据有两条。第一，**RL 还没到天花板**：报告 Figure 2 右图显示，RL 计算从 1× 拉到 100×，综合基准分数一路上升，作者用虚线外推说仍在涨、没有饱和迹象；论文也明确说全程训练没有 loss spike，各阶段能力持续增长，RL 阶段最明显。第二，**效率主张有具体数字**：在昇腾 Ascend 950DT 上，2.7T 参数的 M4 每芯片解码吞吐 1589 tokens/s（每用户 100 tokens/s），匹配 GB300 上更小的开源模型，并超过所有 GB200 baseline。

![Figure 1：六个核心 agentic 基准与推理效率对比（原文 p.1）](./assets/minimax-m4/m4-figure1-teaser.png)

需要标一句出处：Figure 1 脚注说明 GB200/GB300 的数据来自 SemiAnalysis InferenceX，不是作者自己实测的。

### 一句话结论

M4 的核心不是发明了某个新注意力机制，而是把"稀疏架构 + 显存卸载 + 异构硬件栈 + 先分后合的 RL"打包成一套在算力约束下继续扩智能的完整方案。

> Part 1 到此为止。下一 Part 进架构，重点讲 MSA2 的 Index Branch / Main Branch 到底怎么挑 KV 块、为什么这么设计。
