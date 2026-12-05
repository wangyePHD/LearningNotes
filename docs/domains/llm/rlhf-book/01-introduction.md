---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'Reward Model', 'DPO']
status: reading
summary: 'RLHF 就是把这种模糊偏好变成优化信号。'
pageClass: book
---

# 01 · Introduction

[← 返回 RLHF Book 目录](./index.md) · [英文原章（2026 网页版）](https://rlhfbook.com/c/01-introduction#introduction)

## 1. 现代后训练的三类核心方法

原书：[RLHF in Three Steps](https://rlhfbook.com/c/01-introduction#rlhf-in-three-steps)

**RLHF 的本质**：解决难以用明确规则描述的问题（hard-to-specify problems）。人类很难用公式定义什么叫「好回复」，却往往能比出两条回复哪条更好。RLHF 把这种模糊偏好变成优化信号。

**经典三步**：训练能回答问题的 SFT 模型 → 收集人类偏好数据，训练奖励模型（RM）→ 用 RL 优化器采样、打分并迭代更新语言模型。

| 方法 | 学什么 | 在后训练中的作用 |
| --- | --- | --- |
| **IFT / SFT（指令微调）** | 语言特征（features） | 教问答格式和基本指令遵循。 |
| **PreFT（偏好微调 / RLHF）** | 语言风格（style） | 对齐难以量化的细微人类偏好，能力也可能小幅提升；这是全书主轴。 |
| **RLVR（可验证奖励强化学习）** | 可验证领域的能力 | 用大规模 RL 直接提高可验证任务的表现。 |

## 2. RLHF 给模型带来了什么？

原书：[What Does RLHF Do?](https://rlhfbook.com/c/01-introduction#what-does-rlhf-do)

| 变化 | 书中的例子 |
| --- | --- |
| **从续写到回答** | 面对「2006 年美国总统是谁」，**Llama 3.1 405B Base** 会继续往下写，把州长、法案和日期等无关信息一起带出来；经过后训练的 **Tülu 3 405B** 用两句话直接作答。 |
| **风格（Style）：语气和态度** | 用户为明天的演讲焦虑时，直白版只说「多练练、早点睡」；共情版先承认压力，再建议抓住 1–2 个核心点，然后安心休息。 |
| **格式（Format）：排版和结构** | 同样是改善睡眠的建议，早期模型只给一句纯文本；现代模型会用 Markdown 分层、划重点，并附上就医提醒。 |

**优化信号的区别**：SFT 是逐 Token（per-token）模仿，学习训练样本中的目标下一词；RLHF 在整段回复（response-level）上比较好坏，既提供「哪条更好」的偏好信号，也提供「哪些行为应避开」的负反馈。这是书中解释 RLHF 为何更容易跨领域泛化的直觉。

**代价**：RLHF 比 SFT 更难落地。奖励模型只是目标的近似代理；直接优化这个代理容易导致**过优化（over-optimization）**，需要正则化约束；还可能产生**长度偏置（length bias）**。

[Walkthrough of an RLHF Recipe](https://rlhfbook.com/c/01-introduction#walkthrough-of-an-rlhf-recipe) 用无公式的方式重走了一遍 2022 年 InstructGPT 的经典三阶段流程，熟悉流程时可跳读。

## 3. 引出理论、表层对齐与算力边界

原书：[An Intuition for Post-Training](https://rlhfbook.com/c/01-introduction#an-intuition-for-post-training)

### 引出理论：底座像 F1 赛车的底盘

预训练底座像 **F1 赛车的底盘和引擎**，划定性能天花板；后训练（中期退火、SFT、RLHF、RLVR）像车队在整个赛季调校空气动力学和各项系统。一个赛季里的调校涨幅，往往超过单纯换底盘带来的提升。

**OLMoE Instruct** 从 v1 到 v2 几乎没动预训练，后训练升级就把评测均分从 **35 拉到 48**。**GPT-4.5** 虽然作为消费级产品太大、太贵，但作为底座仍有很大潜力。

### 表层对齐：改风格不等于只改风格

**LIMA 的表层对齐假说**认为，知识和能力主要在预训练阶段获得，几千条样本便可以教会模型交互风格。Nathan 的判断是：**局部对，大局错**。少量样本确实能快速改变语气、提高 AlpacaEval 和 MT-Bench 等偏风格评测的分数，但纯底座直接做数学 RL，也能出现长思维链（Long CoT），并提升 BBH、Zebra Logic、AIME 等推理评测的表现。**风格是叠加在深层行为之上的。**

### 算力演进：引出理论的边界

| 案例 | 算力规模 |
| --- | --- |
| **DeepSeek-R1** | RL 用了 **14.7 万 H800 GPU 小时**，约为 V3 预训练 **280 万 GPU 小时**的 5%。 |
| **Olmo 3.1 Think 32B**（2025 年底） | 光 RL 就用了 **200 张卡、跑了 4 周**。 |
| **2026 年的 RL 缩放实验** | 单次消融就可能需要 **1 万至 10 万 GPU 小时**。 |

随着 RLVR 和 Agentic RL 的发展，后训练算力占比正在上升。**引出理论可能更适合解释轻量级垂直特化**；前沿模型的后训练已经进入用大算力重塑能力的阶段。

## 4. 开源后训练演进简史

原书：[How We Got Here](https://rlhfbook.com/c/01-introduction#how-we-got-here)

1. **Vibes 狂热期（2023 上半年）**：Alpaca、Vicuna、Koala、Dolly 靠少量数据加 Self-Instruct 带来了令人惊艳的对话效果，开源社区一度盖过闭源大厂的风头。
2. **第一次掉队（质疑 RLHF）**：开源界难以负担 **10 万至 100 万美元**的数据预算，「指令微调就够了」一度流行；Anthropic 则从 2022 年就持续投入 RLHF，建立了后训练优势。
3. **DPO 破局（2023 下半年）**：DPO 论文在 5 月发表，近半年后，**Zephyr-Beta** 和 **Tülu 2** 才借助**更低的学习率**与 **UltraFeedback** 跑出标杆效果。Chris Manning 后来感谢 Nathan「拯救了 DPO」。
4. **第二次瓶颈与全流程觉醒（2024 以后）**：当开源社区集中尝试 DPO 变体时，**Llama 3.1** 和 **Nemotron 4 340B** 的报告展示了多阶段、全链路后训练的复杂度。**Tülu 3** 随后为开源社区提供了一套全流程配方，这也是本书的写作背景。

## 5. 后半段导览

从 [Scope of This Book](https://rlhfbook.com/c/01-introduction#scope-of-this-book) 到 [Future of RLHF](https://rlhfbook.com/c/01-introduction#future-of-rlhf)，主要是全书目录、读者定位和作者简介。第一章的技术主线集中在前四节。
