---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'Reward Model', 'Reward Hacking', 'DPO']
status: done
summary: 'RLHF 其实极其年轻，今天 LLM 后训练流水线里很多看似“理所当然”的组件，其实最早是从玩 Atari 游戏和传统控制里借过来的'
pageClass: book
---

# 02 · A Tiny History of RLHF

[← 返回 RLHF Book 目录](./index.md)

第二章 **[A Tiny History of RLHF](https://rlhfbook.com/c/02-related-works#a-tiny-history-of-rlhf)** 篇幅很短，但作用非常明确：Nathan 想用最短的篇幅让你看清一件事——**RLHF 其实极其年轻，今天 LLM 后训练流水线里很多看似“理所当然”的组件，其实最早是从玩 Atari 游戏和传统控制里借过来的**。正因为底层范式刚刚成型不久，全书才会反复提醒：核心主干很稳，但外围工程细节随时在剧烈演进。

整章把这段极简史切成三个清晰阶段：

<div class="roadmap-timeline">

1. **起源 – 2018: 偏好强化学习的诞生（RL on Preferences）**

   <em>见本节 [Origins to 2018](https://rlhfbook.com/c/02-related-works#origins-to-2018-rl-on-preferences)。</em>这一阶段的主战场还不是语言模型，而是**传统控制与深度强化学习（Deep RL）**：

   * **最早雏形**：**[TAMER](https://rlhfbook.com/c/02-related-works#ref-knox2008tamer)** 让人类迭代给智能体的动作打分，先学一个奖励模型再推策略；同期或稍晚的 **[COACH](https://rlhfbook.com/c/02-related-works#ref-macglashan2017interactive)** 则走 Actor-Critic 路线，直接拿人类的正负反馈去调优势函数（Advantage）。
   * **里程碑奠基（Figure 2）**：**[Christiano et al. (2017)](https://rlhfbook.com/c/02-related-works#ref-christiano2017deep)** 紧跟 DeepMind 的 DQN 浪潮，把 RLHF 搬进了 **Atari 游戏**——让人类在两段游戏轨迹片段之间做“二选一偏好对比”，异步训练出奖励预测器，再驱动智能体最大化预测奖励。它证明了一件很反直觉的事：**在不少任务里，人只需要对比两段轨迹谁更好，比直接手把手教或交互环境更有效。**
   * **关键思想转向**：随着 Deep TAMER 等深度网络版本出现，学界开始把“奖励模型”从单纯解 RL 游戏题的工具，升格为**研究 AI 对齐（Alignment）的通用范式**。

2. **2019 – 2022: RLHF 正式登陆语言模型（GPT-2 到 GPT-3 之间）**

   <em>见本节 [2019 to 2022](https://rlhfbook.com/c/02-related-works#to-2022-rl-from-human-preferences-on-language-models)。</em>这一时期被称为“基于人类偏好的强化学习”，现代 RLHF 的绝大多数术语和范式都在这四年定型：

   * **开山定调之作**：2019 年的 **[Fine-Tuning Language Models from Human Preferences](https://rlhfbook.com/c/02-related-works#ref-ziegler2019fine)**（Ziegler et al.）就已经把今天的核心组件全部形式化了——包括**学习奖励模型、KL 散度约束、反馈闭环图**，只是当时评测任务还很早期。
   * **六大经典落地应用**：随后 RLHF 迅速铺开到 [通用文本摘要](https://rlhfbook.com/c/02-related-works#ref-stiennon2020learning)、[长书递归摘要](https://rlhfbook.com/c/02-related-works#ref-wu2021recursively)、指令遵循（**[InstructGPT](https://rlhfbook.com/c/02-related-works#ref-ouyang2022training)**）、带浏览器检索的问答（**[WebGPT](https://rlhfbook.com/c/02-related-works#ref-nakano2021webgpt)**）、带引用的回答（**[GopherCite](https://rlhfbook.com/c/02-related-works#ref-menick2022teaching)**）以及通用对话（**[Sparrow](https://rlhfbook.com/c/02-related-works#ref-glaese2022improving)**）。
   * **奠定未来议题的三篇硬核论文**：
     1. **[奖励模型过优化（Over-optimization）](https://rlhfbook.com/c/02-related-works#ref-gao2023scaling)**：揭示 RL 优化器会过度拟合代理奖励模型，导致分高但真实效果崩塌；
     2. **[以语言模型作为对齐研究主阵地](https://rlhfbook.com/c/02-related-works#ref-askell2021general)**：正式把 LLM 确立为研究对齐问题的通用载体；
     3. **[红队测试（Red teaming）](https://rlhfbook.com/c/02-related-works#ref-ganguli2022red)**：建立系统化评估语言模型安全边界的方法。
   * **迈向对话与开源起步**：Anthropic 把 RLHF 大规模用在早期 Claude 上，同时社区诞生了第一批开源 RLHF 工具库（`RL4LMs`、`trlX`、`TRL`）。

3. **2023 – 至今: ChatGPT 时代与向广义后训练外扩**

   <em>见本节 [2023 to the Present](https://rlhfbook.com/c/02-related-works#to-the-present-the-chatgpt-era)。</em>ChatGPT 发布公告直接点明它沿用了 InstructGPT 同套 RLHF 方法（仅微调了数据收集方式），从此彻底引爆全行业：

   * **成为旗舰模型标配**：Anthropic 的 **Constitutional AI（Claude）**、Meta 的 **Llama 2 / Llama 3**、NVIDIA 的 **Nemotron**、Ai2 的 **Tülu 3** 全部把 RLHF 作为核心支柱。
   * **从经典 RLHF 裂变成现代后训练全景**：RLHF 开始向更广义的 **偏好微调（PreFT）** 与推理对齐扩张，衍生出四条书里后面会逐章展开的新支线：
     1. **过程奖励模型（PRMs）**：给推理中间步骤打分（第 5 章）；
     2. **直接对齐算法（DAAs）**：以 **DPO** 为代表跳过显式奖励模型（第 8 章）；
     3. **从代码与数学执行反馈中学习**：对应今天可验证奖励的早期源头；
     4. **受 OpenAI o1 启发的在线推理强化学习**。

</div>

---

### 读完这一章，最值得带走的 2 个底层洞见

1. **看懂“历史包袱”，才懂为什么 2025–2026 要做减法**：
   今天大家看 **PPO + 独立奖励模型 + KL 惩罚** 觉得沉重，其实是因为这套骨架直接继承自 2017 年 Atari 轨迹对比和 2019 年 GPT-2 摘要实验。后来无论是 DPO 砍掉奖励模型、GRPO 砍掉 Critic、还是 RLVR 用可执行脚本取代代理奖励模型，本质都是在**把原本为游戏控制和模糊偏好设计的历史遗留件，一步步重构成更贴合 LLM 的专用形态**。
2. **三大问题从 2022 年就没真正消失过**：
   第二阶段点出的**过优化（Reward Hacking）**、**对齐评价难**和**安全红队**，放到 2026 年的 Agentic RL 和 TMax 沙盒验证器审计里，依然是同一个底层幽灵的不同马甲。

这一章本来就只有这三节（后面就是参考文献了），到这里整章已经完全学完！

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
</style>
