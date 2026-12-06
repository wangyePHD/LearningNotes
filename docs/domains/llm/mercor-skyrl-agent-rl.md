---
type: playbook
tags: ['LLM', 'Agent', 'RL', 'Fine-tuning', 'Infra']
status: draft
summary: '近 400B 参数量 MoE 模型 + 真实多轮 Agent 环境 + 开源 RL 框架（SkyRL）'
group: '智能体 RL'
---

# Training frontier knowledge work agents: A 397B RL training guide with SkyRL

这篇 **[Mercor and SkyRL, Sep. 2026](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)** 确实是整份 Slides 里**最适合拿来做工程精读和代码复现的实战标杆**。

如果说前面几页讲的都是大厂的宏观架构图，这篇博客则是直接把“近 400B 参数量 MoE 模型 + 真实多轮 Agent 环境 + 开源 RL 框架（SkyRL）”的完整训练脚本和排雷细节全盘托出了。你可以直接把下面这份精读索引收进笔记：

---

## 精读清单：Mercor × SkyRL 397B Agent RL 实战指南

### 1. 为什么这篇含金量极高？（三大稀缺性）

* **超大规模 MoE 真实落地（`Qwen3.5-397B-A17B`）**：学术界大多数 RL 教程停留在 7B/32B Dense 模型上；而这篇直接跑通了近 400B 总参数、17B 激活参数的 MoE 旗舰模型，且**同时开源了完整训练脚本（Full Training Script）与训练后权重**。
* **罕见的“Hero Run 之前排雷（Derisking）全记录”**：绝大多数论文只展示最终拉满算力跑出来的漂亮曲线（Hero Run），却把开跑前最关键的基础设施搭建、环境校验、长尾超时处理和奖励漏洞排查一笔带过，这篇专门把这部分工程暗箱拆开了。
* **从闭源栈彻底迁移到开源框架（SkyRL）**：文章明确对比了他们早期（2026 年 1–2 月）依赖私有闭源 RL 栈的实验，以及这次如何用 UC Berkeley 开源的 **SkyRL** 彻底复现并超越此前成绩，非常适合用来学习现代 Agentic RL 框架的架构设计。

---

### 2. 精读时重点盯紧的 4 个核心技术点

* **极高数据杠杆的 Post-post-training 配方**
  * 结合文中披露的系列实验数据：用**不到 1,000 条**专家标注任务就能让开源模型在 `APEX-Agents` 基准上得分近乎翻倍；扩充到约 **2,000 条**专家案例（此前在 `GLM-4.7 355B` 上验证）就能在公司法评测拿下第一、总榜第四。
  * **关注点**：看他们是如何构造这 1,000–2,000 条高质量专家任务与对应裁判标准（Rubrics / Verifiers）的。
* **多轮长周期交互的异步系统架构（SkyRL 核心）**
  * 知识工作 Agent 动辄几十上百轮工具调用与文档检索（呼应[第 13 页](./nathan-lambert-cornell-post-training.md#第-13-页)的耗时瓶颈）。
  * **关注点**：看 SkyRL 如何把 **Environment/Harness 执行、Rollout 推理采样、Policy 训练更新** 解耦，以及如何处理大尺寸 MoE 模型在异步 Rollout 下的显存分配与吞吐调度。
* **大规模 MoE 跑在线 RL 的稳定性控制（Derisking）**
  * MoE 模型在多轮 RL 中极易出现路由震荡、专家负载失衡和 KL 散度突增。
  * **关注点**：重点看他们在正式大规模开跑前设置的小规模验证指标（Sanity Checks）、学习率与 KL 惩罚超参策略。
* **代码结构与可复用组件**
  * **关注点**：直接对照他们开源的训练脚本，提取其中对**多轮对话轨迹掩码（Multi-turn Loss Masking）**（确保只对模型生成的 Action/Token 算梯度，不对环境返回的观察结果算梯度）和**异步奖励回传**的标准写法。

---

### 3. 与整份 Slides 主线的对应位置

* **承接[第 10 页](./nathan-lambert-cornell-post-training.md#第-10-页)（分赛道训 RL 专家）**：演示了如何针对“复杂知识工作”这一垂直赛道训出专精 `RL Teacher`。
* **落地[第 15 页](./nathan-lambert-cornell-post-training.md#第-15-页)（Post-post-training）**：不碰预训练，直接拿成品大底座（`Qwen3.5-397B-A17B`）配合专业 Harness 做低数据量、高回报的二次强化学习。

---

记好这个标签后，我们可以继续往后看——准备好就翻 **第 18 页**！
