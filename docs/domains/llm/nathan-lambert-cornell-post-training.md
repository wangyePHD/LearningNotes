---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'Distillation']
status: reading
summary: 'Reflect on the science of post-training'
aside: false
group: '后训练方法与评测'
---

# Pushing Frontiers in Open Language Model Post-Training

Nathan Lambert · Cornell University · [原讲义](https://natolambert.com/slides/2026/cornell-post-training/talk#1) · 52 页正文 + 3 页补充

## 讲者档案：Nathan Lambert

**开源后训练与 RLHF 研究者。** 曾任 Hugging Face 研究科学家、Ai2 后训练负责人，现任 Trillium Labs 执行董事。

- **后训练配方：** Zephyr β、Tülu 2 复现 `SFT + DPO` 对齐；Tülu 3 公开了数据配比、DPO 与 RLVR 配方和训练代码。
- **奖励模型评测：** [RewardBench 1 与 2](./rewardbench-rm-evaluation.md) 给 RM 提供了独立于 RL 训练的评测基准。
- **开源底座与推理：** 从 OLMo、OLMoE 到 Olmo Hybrid；近期工作包括 TMax、Never Give Up 和 Context LMs。完整时间线见[第 11 页](#第-11-页)。

**长期追踪：** [The RLHF Book](https://rlhfbook.com)、[Interconnects](https://interconnects.ai)、`@natolambert`。工程参考：`open-instruct`、`reward-bench`。

## 第 01 页

<img src="./assets/cornell-post-training/slide-01.webp" alt="讲义第 01 页：Pushing Frontiers in Open Language Model Post-Training" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 01 页的解释写在这里 -->

## 第 02 页

<img src="./assets/cornell-post-training/slide-02.webp" alt="讲义第 02 页：Two thoughts I spend a lot of time with" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 2/52 页）是 Nathan Lambert 给整场演讲定调的开篇，总结了他对当前开源后训练（Open Post-Training）最核心的两点判断：**算力门槛越来越高，但学术界的研究空白依然巨大。**

---

### 1. 规模与门槛（Scale）：后训练正在重演 2023 年初预训练的“算力军备竞赛”

* **核心观点**：前沿、完整的后训练正在迅速变得“玩不起”，资源需求越来越高，就像 2023 年初大家做预训练时的处境一样。这并非无解，但需要持续的资金和重投入。
* **右侧配图佐证**：他放了经典的 [OpenAI, Sep. 2024](https://openai.com/index/learning-to-reason-with-llms/) 发布 o1 时的两张 AIME 准确率曲线：
* **左图（Train-time compute）**：随着 RL 训练算力（对数尺度）增加，准确率一路线性爬升；
* **右图（Test-time compute）**：随着推理时思考算力增加，准确率同样一路爬升。


* **潜台词**：以前大家觉得“预训练拼卡，后训练（SFT/DPO）几十张卡就能搞定”，但从 o1 开启 RL Scaling Law 之后，**完整的前沿后训练也变成了一个重算力、重工程的游戏**。

### 2. 研究空白（Lack of coverage）：开源文献里还有大量“5 年后依然关键”的无人区

* **核心观点**：开源社区的后训练文献里，在许多**未来 5 年以上都会持续重要**的核心问题上，依然存在大量空白（empty space），而且这种状态已经持续了好几年。
* **对研究者的意义**：虽然拼全量算力干不过大厂，但正因为理论、算法机制、评估和底层规律还有大片没被写透的空白，**对学术界和中小团队来说，反而是一个极好的切入机会**——你不需要复刻大厂的万卡全流程，也能在关键机制上做出长期有价值的工作。

---

**一句话串起来**：大厂正在用重金把后训练的“规模上限”越拉越高，但“方法论和开源知识”严重滞后于规模扩张，这正是后面 50 页要展开讲机会的地方。看完这页可以直接往后翻，随时喊我。

## 第 03 页

<img src="./assets/cornell-post-training/slide-03.webp" alt="讲义第 03 页：Goal of this talk" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 3/52 页）是整场演讲的目标与大纲，Nathan Lambert 把核心定在了“反思后训练这门科学”，具体会串起 5 条线：

1. **领域演进史**（The history of the field）：后训练从早期到现在是怎么一步步走过来的。
2. **科学影响力的本质**（The nature of what scientific impact is）：在大厂狂卷算力的背景下，什么样的研究才算真正有长期影响力。
3. **选题方法论**（How I think about choosing projects）：他自己（包括 Ai2 团队）是怎么挑高价值课题的。
4. **AI 的演进方向**（Where AI is going）：接下来技术会往哪走。
5. **背后的意义**（What it all means）：这些变化对开源社区和研究者意味着什么。

这页属于过渡页，直接往后翻到正文第 4 页就行。

## 第 04 页

<img src="./assets/cornell-post-training/slide-04.webp" alt="讲义第 04 页：Part 1: Post-training recap &amp; history" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 04 页的解释写在这里 -->

## 第 05 页

<img src="./assets/cornell-post-training/slide-05.webp" alt="讲义第 05 页：What is post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 5/52 页）是在给“什么是后训练（Post-training）”**下标准定义，并画出了现代工业界最核心的**多轮迭代闭环（引自 [RLHF Book, ch. 3](https://rlhfbook.com/c/03-training-overview#canonical-training-recipes)）。

### 1. 一句话定义与三大优化手段

* **定位**：后训练是一整套把“只会做下一个词预测的底座模型（Base Model）”，变成“真正在下游任务里好用的模型”的技术与最佳实践。
* **三大核心方法**：
  1. **SFT（监督微调）**：教模型指令格式和基础回答能力；
  2. **偏好微调 / RLHF**：通过人类偏好或打分模型对齐主观体验；
  3. **RLVR（可验证奖励的强化学习）**：用客观对错（如代码、数学）直接做强化学习。

---

### 2. 看懂下面这张流程图（核心在于“多轮循环”）

这张图最关键的信息是：**现代后训练早就不是“跑一遍 SFT 再跑一遍 RL”的单行道，而是滚雪球式的多轮迭代（N rounds）：**

1. **冷启动（左侧）**：
   拿 `Base Model`，喂入百万级规模（`~1M+?`）的**人类 + 合成指令数据**，做初始指令微调（Initial IFT training），得到第 $N$ 轮的对齐模型 `Aligned Model N`。
2. **构建评判者（下方）**：
   用 `Aligned Model N` 配合百万级人类偏好数据，训出 **Reward Model**（或直接用 **LLM Judge**）。
3. **偏好/RL 优化（中间）**：
   复用偏好 Prompt，结合 Reward Model / LLM Judge，用 **DPO、PPO、拒绝采样（Rejection Sampling）或多种优化组合**，把模型推进到下一代 `Aligned Model N+1`。
4. **核心闭环（顶部回环箭头）**：
   **`Aligned Model N+1` 不会直接结束**，而是反过来生成**新的高质量合成回答（New Synthetic Completions）**，再喂回给下一轮作为训练数据，如此循环 $N$ 轮，直到性能达标才输出 `Final Model`。

---

**小提示**：这页画的是 2024–2025 年的经典多轮范式框架，往后翻他应该就会开始讲这套流程怎么演进到 2026 年的新形态了。看完直接翻下一页喊我。

在 LLM 后训练语境下，**Rejection Sampling（拒绝采样微调，也常叫 RFT / Best-of-N SFT）** 的逻辑极其简单粗暴，一句话就能说透：**让模型自己多答几遍，挑出得分最高的那遍当“标准答案”，剩下的全扔掉，然后拿挑出来的高分答案做 SFT。**

具体跑起来只有 3 步：

1. **多路采样（Sample）**：对同一个 Prompt，让当前模型 `Aligned Model N` 用一定温度生成 $K$ 个候选回答（比如 $K = 8$ 或 $16$）。
2. **打分过滤（Reject）**：用图里下方的 **Reward Model / LLM Judge**（或者代码/数学校验器）给这 $K$ 个回答打分，**只保留最高分（Best-of-N）或超过阈值的那 1~2 条**，其余低分回答全部“拒绝（扔掉）”。
3. **监督微调（SFT）**：把留下的高分回答直接当成正样本，对模型做一轮标准的交叉熵 SFT 更新，得到 `Aligned Model N+1`。

---

### 为什么工业界特别爱用它？（对比 DPO / PPO）

* **极度稳定，几乎不会训崩**：本质就是最普通的 SFT，没有 PPO/GRPO 的重要性采样、KL 惩罚、Critic 网络那些玄学超参，大集群上极易并行和复现。
* **天然 On-policy**：用来训练的“好答案”是模型自己画/写出来的，完美贴合模型当前的分布，不会像外部数据 SFT 那样出现严重的分布错位。
* **对应回第 5 页的流程图**：图里顶部那条 **`New Synthetic Completions x N rounds`** 的回环箭头，工业界最常用的落地方式其实就是**多轮迭代的 Rejection Sampling**——每一轮把当前模型能碰巧答对的上限（Best-of-N）固化成下一轮的平均水平（Pass@1），滚雪球一样把能力越滚越高。

### 它的短板在哪？

* **浪费了负样本**：低分回答直接扔掉了，模型只学了“应该怎么答”，没像 DPO/GRPO 那样显式学“绝对不能怎么答”（所以工业界常把它和 DPO/RL 搭配着用）。
* **吃推理算力、有上限**：如果当前模型连采 64 次都答不对一道难题，Rejection Sampling 就完全拿不到正样本，学不动。

---

放到你熟悉的 **AIGC** 里，它其实就是“同一 Prompt 采 16 张图 → 美学/图文打分挑出 Top-1 → 拿这批 Top-1 图重新做标准 Flow Matching SFT”。

**站内拓展阅读：** [RFT 拓展阅读：Rejection Sampling 的四个层级](./rft-reading-list.md)

这块清楚了的话，可以直接翻第 6 页继续。

## 第 06 页

<img src="./assets/cornell-post-training/slide-06.webp" alt="讲义第 06 页：What is post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 6/52 页）前半段承接了第 5 页的定义，核心新增的信息是“Post-training（后训练）”这个词的由来：

* **起源**：这个术语最早出自 **OpenAI**，并在 **2023 年发布 GPT-4** 时首次在公开场合被正式、显著地使用。
* **原话定位**：页面引用了 GPT-4 技术报告里的原话——预训练只是让 Transformer 学会预测下一个 token，而“**post-training alignment process（后训练对齐过程）**”的作用，是提升模型在事实性（factuality）**和**遵循预期行为（adherence to desired behavior）上的表现。

*(隐含对比：2023 年大家对后训练的认知还主要停留在“对齐、听话、少胡说八道”；后面几页应该就会展开讲，到了 2025–2026 年，后训练怎么一步步演变成了“提升核心能力上限”的主战场。)*

这页很轻，直接翻第 7 页就行。

## 第 07 页

<img src="./assets/cornell-post-training/slide-07.webp" alt="讲义第 07 页：Canonical recipes over time in post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 7/52 页）是整份 Slides 的**核心时间线**，Nathan Lambert 用一句话概括了现状：**过去一年里，后训练配方的形态变化，比前面三年加起来还要大。**

他把 2022 到 2026 年的后训练标准配方（Canonical recipes）拆成了四代：

1. **2022–2023（InstructGPT 时代）：经典三步走**
   * **形态**：`SFT → Reward Model → RL`。
   * **特点**：非常线性的三阶段管线，目标主要是把底座模型调教得听话、符合人类偏好。
2. **2024（Llama 3、Tülu 3 时代）：成熟化与引入 RLVR**
   * **形态**：在 InstructGPT 框架上不断加长、加细，增加了更多迭代阶段（比如多轮 Rejection Sampling、DPO），并且正式引入了 **RLVR（可验证奖励的强化学习）**。
3. **2025（DeepSeek R1 时代）：大规模 RL 成为绝对主角**
   * **形态**：推理能力（Reasoning）的爆发，让 **Large-scale RL** 从以前“锦上添花的最后一步”，变成了整个后训练管线的绝对核心（centerpiece）。
4. **2026（MiMo-V2-Flash 等代表）：配方碎片化 → 多专家分治再合体**
   * **形态**：不再试图用一套大杂烩配方把所有能力一次性训出来，而是**拆分成大量垂直领域的专家模型（many specialist models）**各自用最优方式训到极致，最后再把它们**合并/蒸馏回一个统一模型（merged back into one）**。
   * **背后的原因**：当你把代码、数学、Agent、写作、多模态全部塞进同一个大规模 RL 进程里时，不同任务之间会严重“打架”（负迁移/跷跷板效应）。2026 年的工业解法就是**先分治（各自训专家），再合体（比如后面大概率会展开讲的 MOPD 多专家在线蒸馏或模型合并）**。

---

接下来几页应该会具体把这四代（尤其是 2026 年怎么“分治再合体”）展开画成架构图，可以直接翻第 8 页继续。

## 第 08 页

<img src="./assets/cornell-post-training/slide-08.webp" alt="讲义第 08 页：InstructGPT (Mar. 2022) — the canonical 3 steps" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 8/52 页）展开讲第一代范式——**2022 年 3 月 [Ouyang et al., 2022](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ouyang2022training)（InstructGPT）确立的“经典三步走”**：

1. **Step 1：人类示范做 SFT**
   从题库里抽 Prompt，让标注员手写高质量标准答案，拿这些示范数据对底座模型（GPT-3）做监督微调，得到初始对齐策略。
2. **Step 2：人类排序训 Reward Model**
   同一个 Prompt 让模型生成多个回答（图中 A、B、C、D），由标注员按好坏排序（如 `D > C > A > B`），用这些成对偏好数据训练一个**奖励模型（RM）**。
3. **Step 3：用 PPO 对着 Reward Model 做强化学习**
   抽新 Prompt 让策略模型生成回答，由 RM 打出标量分数 `r`，再用 **PPO** 更新模型参数。

*(这一页大家都很熟，主要是作为 2022 年的“起点基准”放在这里，方便后面跟 2024–2026 年的复杂配方做对比。直接翻第 9 页就行。)*

## 第 09 页

<img src="./assets/cornell-post-training/slide-09.webp" alt="讲义第 09 页：DeepSeek R1 (Jan. 2025) — the RL era" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 9/52 页）讲的是第三代范式的标志——**2025 年 1 月 [DeepSeek R1（Guo et al., 2025）](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-guo2025deepseek) 开启的“大规模 RL 时代”**。右侧流程图把 **GRPO** 和 **高级 Rejection Sampling** 串成一条工业级流水线。这四步并不只是 SFT 和 RL 交替跑两遍，而是**每一步都在解决上一步留下的问题**。

### R1-Zero：先用纯 RL 挖出推理“种子”

* **做法**：直接拿 `DeepSeek V3 Base`（**不做任何 SFT**），用推理题 + 规则奖励（Accuracy & Format）跑纯 RL（GRPO），得到 `DeepSeek R1 Zero`。
* **作用与衔接**：纯 RL 能让底座涌现反思、回溯等长思维链能力，但 R1-Zero 可读性差、中英混杂，前期探索也慢。对它做采样，再经过过滤（Filter）和 DeepSeek V3 与人工润色（Refine），得到一批干净的**冷启动长思维链数据（Cold Start Long CoT）**。

### 1. Reasoning SFT / Mid-training：先立规矩，再放开跑

* **Cold-Start SFT**：回到 `DeepSeek V3 Base`，用数千条高质量 Long CoT 做冷启动 SFT，解决格式和可读性问题，例如 `<think>思考过程</think><answer>清晰总结</answer>`，得到 `R1 Dev-1`。
* **为什么 PPT 写 `SFT / mid-training`？** R1 当时用少量数据做冷启动 SFT；Nathan Lambert 是从 2026 年的视角补了一笔：后来工业界也把海量合成推理数据放进预训练末期的 Mid-training，让底座在进 RL 前就有很强的推理先验，提高起步效率和上限。

### 2. Reasoning RL：把推理上限拉满

* **目标**：这一阶段先不管闲聊、写作等通用能力，集中把数学、代码、逻辑推理能力推到极限。
* **做法**：在 `R1 Dev-1` 上对推理题跑大规模 RLVR，用可验证的规则奖励（准确率、格式），再加**语言一致性奖励**。通过统计 CoT 里目标语言的词占比，轻微牺牲一些跑分，换来不再中英乱串。
* **产出**：客观题不依赖主观 Reward Model，可以集中投入算力，训出推理极强但偏科的 `R1 Dev-2`。

### 3. Rejection-Sampling SFT：回到 Base，把推理能力与通用能力合起来

**看清流程图里的箭头：这一步不是延续 `R1 Dev-2` 的权重，而是回到 `DeepSeek V3 Base` 重新做 SFT。** `R1 Dev-2` 经高强度推理 RL 后已经偏科且分布漂移，连简单问候也可能长篇思考，通用写作、角色扮演、指令遵循能力也会受影响。

1. **榨干推理专家**：用 `R1 Dev-2` 对大量推理题做 Rejection Sampling，结合规则校验和 DeepSeek V3 模型过滤，去掉语言混杂、大段乱码、逻辑不通的样本，得到约 **60 万条推理数据**。
2. **补齐通用能力**：从 `DeepSeek V3` 采出约 **20 万条通用数据**，涵盖写作、事实问答、翻译、角色扮演、自我认知等。
3. **回到 Base 融合**：把这 **80 万条**混合数据拿回 `V3 Base` 做 **2 个 Epoch 的 SFT**，得到 `R1 Dev-3`。

这就是「能力封装」：**用 RL 去探索高难推理路径，再把筛过的推理结果变成 SFT 数据，与通用数据一起训回底座**，而不是直接沿用专攻推理的 RL 权重。

### 4. Final RL：既要聪明，又要好用

在 `R1 Dev-3` 上，用**多样化 Prompt（Diverse Prompts）**跑最后一轮 RL：既提升推理，也对齐有用性（Helpfulness）与无害性（Harmlessness），得到最终的 `DeepSeek R1`。

* **推理题**：继续用规则奖励，保住推理能力。
* **通用题**：用偏好 Reward Model。评判有用性时只看 `<answer>`，不评判 `<think>`，避免干扰内部推理；评判无害性时，连 `<think>` 一起看。

---

**一句话总结：`冷启动 → RL 探索 → RS-SFT 重启融合 → 最终对齐`。** RL 擅长探索与突破上限，但容易偏科和漂移；SFT 配合 RS 擅长稳定吸收和融合能力，但不会自己探索新上限。R1 的转折点在于：**RL 不再只是收尾，而是驱动核心能力涌现、给下一轮 SFT 提供数据。** 第 10 页接着讲 2026 年的「训多个垂直 RL 专家 → 用在线蒸馏（MOPD）合体」。

## 第 10 页

<img src="./assets/cornell-post-training/slide-10.webp" alt="讲义第 10 页：MOPD (2026) — specialization &amp; on-policy distillation" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 10/52 页）讲的正是 2026 年旗舰模型最核心的工业界新范式——**MOPD（Multi-Teacher On-Policy Distillation，多教师在线蒸馏）**（引自 [RLHF Book, ch. 3](https://rlhfbook.com/c/03-training-overview#canonical-training-recipes) 与 [Xiaomi LLM-Core Team et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-mimo2025flash)）。

如果说上一页（第 9 页）的 DeepSeek-R1 还在用“单条线跑到底 + 拒绝采样 SFT 收尾”，那 2026 年的工业界已经彻底转向了“先分治训专家，再用在线蒸馏合体”的三阶段架构：

---

### 1. 看懂流程图里的三阶段流水线

1. **Stage 1：共享通用底座（`Base Model → SFT Model`）**
   先用初始 SFT（Initial SFT）和基础推理数据把底座模型拉齐，训出一个格式规范、具备基础指令遵循和推理能力的共享起点 `SFT Model`。
2. **Stage 2：分赛道训出“偏科战神”（`SFT Model → Domain SFT → RL Teacher 1..N`）**
   * 把业务拆成 $N$ 个互相独立的垂直赛道——比如图里的 **写作（Writing）、代码（Coding）、数学（Math）** 等。
   * 每个赛道各自跑一遍 **Domain SFT**，再各自用最适合该领域的奖励函数（比如代码用单测、写作偏主观 Rubrics）单独跑 **Domain RL**，训出 $N$ 个只专精单一领域的 `RL Teacher`。
   * **核心好处**：彻底避开了多任务混合 RL 时的“跷跷板效应”（比如猛训代码把写作语感训僵了）。每个 Teacher 都可以毫无顾忌地把自己领域的 RL 上限推到极致。
3. **Stage 3：多教师在线蒸馏合体（`RL Teacher 1..N → MOPD → Final Model`）**
   * 拿 Stage 1 的 `SFT Model` 作为统一的学生模型（Student），让它在各个领域的 Prompt 上做 **On-Policy Rollout（自己生成回答）**。
   * 遇到数学题，就由数学 `RL Teacher N` 沿着学生生成的轨迹逐 Token 打分（算 Reverse KL 散度）；遇到代码题，就由代码 `RL Teacher 2` 逐 Token 指导；写作题同理。
   * 最终把 $N$ 个垂直领域专家的巅峰能力，全部无损压缩进同一个 `Final Model` 里。

---

### 2. 对比第 9 页：为什么 MOPD 比 R1 的“RS-SFT 合体”更强？

你刚才对第 9 页 R1 里的 `Rejection-Sampling SFT` 很感兴趣，MOPD 其实就是它的 **2026 升级版**：

* **监督密度不同（Token 级 Logits vs. 整条硬文本）**：
  R1 的 RS-SFT 是让专家模型生成死板的文本，再拿交叉熵硬背（One-hot 硬标签）；而 MOPD 是在学生自己踩出来的真实轨迹上，让对应领域的 RL Teacher 给出**逐 Token 的完整概率分布（Soft Logits）**，信息密度高得多，也没有暴露偏差（Exposure Bias）。
* **工程扩展性不同**：
  团队里负责代码的组、负责数学的组、负责创意写作的组可以**完全并行**地迭代各自的 `RL Teacher`，互不干扰；只要在发版前统一跑一轮 MOPD 合体即可，非常适合大厂多团队并行协作。

---

### 3. 工业界落地谱系（Lineage）

* 这套范式由小米的 **MiMo-V2-Flash**（[Xiaomi LLM-Core Team et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-mimo2025flash)）率先系统提出并验证；
* 随后迅速成为 2026 年旗舰模型的标配，包括 **DeepSeek V4**、NVIDIA **Nemotron 3 Ultra** 以及最新的 **GPT 系列模型** 都在采用这套路线。

看完这页，后面应该就要开始讲具体的算力账本或未解难题了，准备好可以翻第 11 页！

## 第 11 页

<img src="./assets/cornell-post-training/slide-11.webp" alt="讲义第 11 页：Three years of my post-training projects — bridging from replicating RLHF to the foundations of reasoning" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 11/52 页）是 Nathan Lambert 团队（主要在 Ai2）过去三年开源后训练项目的**演进时间线**，标题很点题：**从“早期复现 RLHF”，一路走到“攻克推理（Reasoning）的底层基础”**。

按技术重心，这条时间线可以切分成三个明显的阶段：

### 1. 2023 年底 – 2024 年中：复现闭源对齐与建立评估标准

* **对齐配方复现**：[Zephyr β](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-tunstall2023zephyr)（2023.10，用蒸馏 + DPO 复现 ChatGPT 体验的经典工作）与 [Tülu 2](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ivison2023camels)（2023.11，早期开源指令微调与 DPO 配方标杆）。
* **全开源底座与裁判基准**：推出完全开源底座 [OLMo](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-groeneveld2024olmo)（2024.02），并在 2024 年 3 月发布了开源界最常用的奖励模型评测基准 [RewardBench](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-lambert2024rewardbench)（解决当时大家训 RM 却不知道怎么量化好坏的痛点）。

### 2. 2024 年底 – 2025 年：全开源配方成熟与 RLVR 爆发

* **MoE 与第二代旗舰**：开源首个全透明 MoE 模型 [OLMoE](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-muennighoff2024olmoe)（2024.09）以及更强的底座 [OLMo 2](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-olmo20242)（2024.11）。
* **后训练里程碑**：2024 年 11 月的 [Tülu 3](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-lambert2024t) 是开源后训练的集大成之作（把数据配比、DPO 和 **RLVR** 彻底开源并写透）；随后在 2025 年 6 月升级了更高难度的 [RewardBench 2](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-malik2025rewardbench)，并在 2025 年 11 月推出融合新后训练配方的 [Olmo 3](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-teamolmo2025olmo3)。

### 3. 2026 年：新架构底座与推理/长上下文前沿探索

* **架构演进**：2026 年 3 月推出 [Olmo Hybrid](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-merrill2026olmohybrid)（结合线性注意力与全注意力的混合架构，专门降低长思维链和长上下文的推理开销）。
* **2026 年 6–9 月最新机制研究**：最近集中产出了三篇直击后训练底层机制的工作——[TMax](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ivison2026tmax)、[Never Give Up](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-noukhovitch2026ngu)（针对 RL 探索枯竭与困难样本的持续探索机制）以及 [Context LMs](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-shao2026clm)。

---

**站内拓展阅读：** [RewardBench 1 与 2：Reward 模型训练好之后，到底怎么评测？](./rewardbench-rm-evaluation.md)

**这页的承上启下作用**：前面 10 页讲完了宏观行业演进，这一页亮出他自己团队的实战履历，紧接着下一页（第 12 页）大概率就要开始展开讲“什么才算真正有科学影响力的后训练研究”以及他怎么挑课题了。可以翻第 12 页继续。

## 第 12 页

<img src="./assets/cornell-post-training/slide-12.webp" alt="讲义第 12 页：Post-training (RL) now takes most of a frontier lab’s compute" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 12/52 页）用一张硬核算力账本图，直接佐证了开篇第 2 页的判断——**后训练（RL）已经吞掉了前沿实验室超过一半的总算力**。

右侧图表统计了 **Anthropic 与 OpenAI 合并算力**从 2024 年 Q1 到 2026 年 Q4（预测）的负载分布（数据来源：[SemiAnalysis, via OfficeChai](https://officechai.com/ai/while-share-of-inference-has-held-steady-over-the-last-2-years-pre-training-compute-has-moved-to-post-training-semi-analysis/)），里面藏着三个极其关键的信号：

### 1. 算力结构的彻底逆转：从“重预训练”到“重后训练”

* **Pre-training（橙色）断崖式下跌**：从 1Q24 的 **67%** 一路萎缩到 4Q26E 的 **7%**。
* **Post-training / RL（蓝色）指数级扩张**：从 1Q24 的 **~4%**（2Q24 为 5%）一路狂飙到 4Q26E 的 **55%**，独自占据整个实验室过半的算力预算。
* **Inference（浅灰）保持高位稳态**：对外服务的推理算力基本稳定在 **30%–39%** 区间（4Q26E 为 38%）。

### 2. 关键历史拐点：2025 年第 4 季度（4Q25）

* 从柱状图可以清晰看到，直到 3Q25，预训练（40%）依然大于后训练（24%）；
* 到了 **4Q25**，后训练/RL（**36%**）正式完成对预训练（**32%**）的历史性反超；进入 2026 年后直接拉开代差（2Q26 达到 **50% vs. 13%**）。

### 3. 图表标题点出的底层系统瓶颈：`Bandwidth-Bound Work Now Dominates`

这张图图例里最内行的细节，在于括号里的硬件属性标注：

* **Pre-training**：`cares about capacity`（计算密集型，拼的是芯片峰值 FLOPs 算力）；
* **Post-training / RL & Inference**：`mostly bandwidth-bound`（**显存带宽受限型**）。

为什么 RL 和推理一样成了带宽瓶颈？因为大规模 RL 的绝大部分时间并不是在做反向传播更新权重，而是在做**长思维链（Long CoT）和多轮 Agent 环境的自回归采样（Rollout）**，频繁读写庞大的 KV-Cache 把 HBM 显存带宽吃得死死的。按图表预测，到 4Q26E，**RL（55%）+ 推理（38%）= 93%** 的前沿算力都变成了带宽受限型负载——这也解释了为什么 2026 年全行业都在疯狂卷 KV-Cache 压缩、FP4 低比特训练和异步 Rollout 引擎。

这张图信息非常震撼，看完可以直接翻第 13 页继续。

## 第 13 页

<img src="./assets/cornell-post-training/slide-13.webp" alt="讲义第 13 页：So where is all the RL compute going?" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 13/52 页）紧接上一页的算力账本，回答了一个最实际的问题：**既然前沿实验室把超过一半的算力都砸进了 RL，这些卡到底烧在什么地方了？**

Nathan Lambert 指出，大规模工业级 RL 藏着 **4 个小规模实验根本看不出来的“隐形算力黑洞”**：

---

### 一、吞掉 RL 算力的 4 个隐形黑洞（左侧）

1. **CoT 监控开销（占掉 ~20% 推理算力）**：在 2026 年 7 月 Hugging Face 事件之后，[OpenAI（2026.08）](https://openai.com/index/pacing-model-development-cyber-capabilities/) 披露，仅仅为了实时监控模型思维链（防范 Reward Hacking、欺骗或安全越界），额外跑监控模型的开销就占到了被监控推理算力的 **~20%**。
2. **超长上下文与 KV-Cache 膨胀**：长周期采样（Long Rollouts）会让单条序列的 KV-Cache 和显存占用呈线性甚至平方级暴增（直接对应上一页提到的“带宽受限”瓶颈）。
3. **重度依赖 LLM 裁判（Graders）**：一旦离开数学和代码这类能写规则校验的领域，现代 RL 环境必须调用大模型当裁判打分——**“出题-做题”在烧卡，“批改作业”同样在疯狂烧推理卡**。
4. **小时级甚至天级的长程任务**：哪怕不是最顶尖的前沿模型，[Microsoft AI（2026.11）](https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/) 在生产环境中跑的 RL 任务中位数也已经超过 **1 小时**，单次 Rollout 吞吐量动辄达到**数百万 Token**。

---

### 二、真实生产数据有多夸张？（右侧图表拆解）

右侧图表直接晒出了 [Microsoft AI（2026.11）](https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/)（[X 原帖](https://x.com/MicrosoftAI/status/2124922564304687393)）单日 **100 万次 Rollout** 的真实耗时分布，把任务清晰地分成了两种烧卡模式：

* **单轮纯思考型（1 turn）：靠思维链长度硬堆时间**
  * **日常指令遵循 / 视觉问答（Visual Q&A）**：中位数 **2 分钟**（1 轮）
  * **数理科学（Math & science）**：中位数 **7 分钟**（1 轮）
  * **竞赛级编程（Competitive coding）**：虽然也只有 **1 轮（1 turn）**，但中位数耗时直接飙到 **34 分钟**——全靠模型在 `<think>` 里反复自我推演和验证。
* **多轮环境交互型（Multi-turn Agentic）：靠沙盒交互轮数拉爆周期**
  * **工具调用（Tool use）**：中位数 **12 分钟**（13 轮交互）
  * **深度网页研究（Web research）**：中位数 **51 分钟**（89 轮交互）
  * **Web 开发（Web development）**：中位数 **58 分钟**（104 轮交互）
  * **软件工程（Software engineering）**：中位数高达 **93 分钟（249 轮交互）**，长尾样本甚至能跑到 **10 小时**。

*(注：正是因为一次软件工程 Rollout 动辄跑一个半小时、249 轮交互，传统的同步 PPO/GRPO 根本等不起，这才逼出了微软在博客里专门讲的异步 RL 框架和 Staleness 策略过时补偿机制。)*

这页数据非常硬核，消化完可以翻第 14 页继续！

## 第 14 页

<img src="./assets/cornell-post-training/slide-14.webp" alt="讲义第 14 页：How the times have changed!" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 14/52 页）用三个具体开源/公开模型的真实集群账单，给出了一个极其震撼的对比：**在不到两年的时间里，同一个模型的 RL 算力（按 GPU-hours 计）从只有预训练的 ~5%，暴涨到了预训练的 1.7 倍甚至 4 倍。**

### 1. 三代模型的真实集群账单对比

| 模型与发布时间 | 架构规模 | 预训练耗时 | RL 耗时 | RL / 预训练比例 |
| --- | --- | --- | --- | --- |
| **DeepSeek R1**（2025.01） | 671B 总参数 / 37B 激活 | **2.66M** H800 GPU-hours [(DeepSeek-AI, 2025)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-deepseekai2025deepseekv3technicalreport) | **0.14M** H800 GPU-hours [(Guo et al., 2025)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-guo2025deepseeknature) | **~5%** |
| **[Beam](https://reflection.ai/blog/introducing-beam)**（2026.10） | 501B 总参数 / 23B 激活 | **< 4.1M**（6,144 张 GB300 跑不到 4 周） | **~7.1M**（10,500 张 GB300 跑满 4 周） | **> 1.7×** |
| **[Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small)**（2026.11，Thinking Machines） | 594B 总参数 / 17B 激活 | **~0.11M**（~1.5K 卡跑不到 3 天，估算） | **~0.44M**（2,048 卡跑 9 天） | **~4×** |

* **看反差**：2025 年初的 DeepSeek R1 之所以当年轰动全行业，很大程度上是因为它只花了预训练 5% 的零头算力就靠 RL 撬动了推理涌现；而到了 2026 年底，不管是大规模旗舰（Beam 直接拿上万张 GB300 跑了整整一个月 RL）还是高效 MoE 小模型（Inkling 2 Small），**RL 占用的卡时和天数已经全面反超预训练**。

---

### 2. 页脚里的内行细节：`GPU-hours ≠ FLOPs`

Nathan Lambert 在表格下方特意补了一句非常严谨的注脚，呼应了第 12 页的“显存带宽受限（Bandwidth-bound）”：

* **GPU-hours 衡量的是“占卡时间和真金白银的租金”**，它忽略了芯片算力利用率（MFU）。
* 因为 RL 绝大部分时间都花在自回归采样（Sampling / Rollout）读写 KV-Cache 上，算力单元经常处于等显存带宽的状态，所以**RL 实际消耗的浮点运算量（FLOPs）占比，其实远小于它占用的 GPU-hours 占比**——但对实验室预算和集群排期来说，实打实占了卡就是占了卡，因此 RL 依然成了最烧钱的阶段。

这三页（12–14 页）把 2026 年工业界的“算力账本”彻底算清了，接下来可以翻第 15 页继续。

## 第 15 页

<img src="./assets/cornell-post-training/slide-15.webp" alt="讲义第 15 页：From post-training to post-post-training" width="2560" height="1440" loading="lazy" decoding="async">

**从 Post-training 到 Post-post-training（二次后训练）**

### 1. 核心范式转变

* **起点迁移**：随着通用推理模型（Reasoning Model）的训练成本飙升，如今绝大多数公司与研究者**不再从原始的 Base Model 起步，而是直接拿大厂训好的“最终推理模型”作为新起点**进行二次改造。

---

### 2. 行业两层分工对比

* **Post-training（基础后训练）**
  * **核心任务**：从底座出发，构建模型的核心通用推理行为（Reasoning Behavior）。
  * **资源门槛**：目前已变得极其昂贵，要做到行业前沿水平，年投入门槛已达 **\$5,000 万美元以上（O(\$50M+/yr)）**，彻底演变为少数巨头的重资产竞赛。
* **Post-post-training（二次后训练）**
  * **核心任务**：站在现成推理模型的肩膀上，针对具体落地需求做低成本、高精度的定向适配，是学术界与中小团队最具性价比的主战场。

---

### 3. Post-post-training 的四大落地方向

* **特定领域适配（Domains）**：将通用推理能力迁移到医疗、法律、金融或企业私有代码库等垂直业务场景。
* **推理效率优化（Efficiencies）**：抑制“过度思考（Overthinking）”、压缩冗长思维链，或将大模型蒸馏至小尺寸，在尽量不掉点的前提下降低推理延迟与算力账单。
* **特定能力补强（Capabilities）**：在不破坏原有通用推理底座的前提下，定向叠加新技能（如严格遵循复杂格式约束、补强特定模态或专业工具能力）。
* **脚手架适配（Harnesses）**：把成品推理模型直接放进真实的 Agent 运行框架（特定 System Prompt、工具调用协议、沙盒环境与上下文压缩机制）中跑多轮强化学习，使模型的思考节奏与外围系统深度耦合。

---

### 4. 关键工程原则（笔记补充）

* **防破坏优先（On-Policy 为主）**：成品推理模型已经形成了高度精密的概率分布与自我验证习惯，若直接用传统离线 SFT 硬灌数据，极易导致分布漂移和推理能力退化（灾难性遗忘）；因此二次后训练通常优先采用 **On-Policy 路线**（如轻量级 RLVR 或在线自蒸馏 OPSD）在模型自身分布上做增量微调。

## 第 16 页

<img src="./assets/cornell-post-training/slide-16.webp" alt="讲义第 16 页：Base model releases are much less common" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 16/52 页）用一张涵盖全球 **12 家主流开源模型实验室**的发布矩阵，直接给上一页（第 15 页）的 **Post-post-training** 提供了最硬核的现实注脚——**大家之所以不再从 Base Model 起步做后训练，不仅是因为从头训太贵，更是因为各大实验室现在根本不放出 Base Model 了。**

### 1. 看懂矩阵里的四种发布策略（图例颜色）

Nathan Lambert 统计了从 2023 年到 2026 年 11 月 19 日的发布演变（原始数据见页面底部的 [Raw data (CSV)](https://natolambert.com/slides/2026/cornell-post-training/data/base-model-matrix.csv)），把开源权重分成了三类：

* **绿色（Full Base Model Released）**：完整开源底座模型（全尺寸 Base 随便下）。
* **黄色（Size-Gated / Selective Base）**：只放小尺寸底座，**扣留旗舰大尺寸 Base**（比如只给 30B 以下的 Base，百亿/千亿级旗舰只给成品模型）。
* **红色（Post-Trained / RL Only）**：**彻底不公开 Base Model**，只放出已经做完大规模 SFT/RL 的最终成品权重。

---

### 2. 三年来的剧烈演进趋势（从左到右）

1. **2023 – 2024 年（全绿时代）**：
   不管是西方的 `Llama 2 / 3.1`、`Mistral 7B`、`Gemma 1 & 2`，还是国内的 `Qwen 1 / 2.5`、`DeepSeek V2`、`GLM-4`，**几乎所有开源模型都会老老实实放出完整的 Base Model**，方便社区自己从头折腾 SFT 和 RL。
2. **2025 年（黄牌试探，核心底座开始捂盘）**：
   以 `Mistral Small 3/3.1` 和 `Qwen 3 (≤30B only)` 为代表，大厂开始只开放中小尺寸底座；`MiniMax M1/M2` 则率先彻底切入“只放后训练成品”的红色路线。
3. **2026 年下半年（`May–Nov '26`，全面飘红）**：
   在最近半年里，**绝大部分头部开源实验室都彻底停止公开 Base Model**，只发 `Post-Trained / RL Only` 权重：
   * **西方代表**：Meta 转向 `Muse Spark / Glimmer`、Mistral 发布 `Mistral Large 4`，均不再提供公开 Base。
   * **国内代表**：`Qwen 3.8 (2.4T / 27B)`、`DeepSeek-V4.1-Flash`、`Kimi K3 / K3.1 Pro`、`GLM-5.2 / 5.3 / Flash`、`MiniMax M3 / M3.1`、`MiMo-V2.6 Pro/Flash` 全部变成红色（无公开底座）。
   * **极少数依然坚持全开源底座的“清流”**：目前只剩下 **NVIDIA Nemotron**（`Nemotron-3 Ultra / 3.5`）、**Google Gemma**（`Gemma 4 12B`）、**蚂蚁百灵 Ant Ling**（`Ling-2.6-1T / 3.0`）和 **IBM Granite**（`Granite 4.2`）。

---

### 3. 为什么大厂纷纷“藏起” Base Model？

结合前面第 9–15 页的逻辑，原因非常直接：

* **核心护城河已经转移到 Mid-training 和 RL 配方上**：如今的 Base Model 在预训练末期已经混入了大量高价值的合成推理数据（Mid-training），放出干净的 Base 等于把最核心的数据配比和推理先验直接白送给竞争对手。
* **既然直接放出的就是最终 RL 成品，社区的研究范式也必须跟着变**——以后想做对齐、蒸馏或垂类适配，默认面对的就是一个已经高度对齐过的 `RL-only` 成品权重（即第 15 页说的 **Post-post-training**）。

这页看完，整个“行业背景与现实约束”就彻底铺垫完了，接下来应该要进到他的研究选题和未来趋势部分了——可以翻第 17 页继续！

## 第 17 页

<img src="./assets/cornell-post-training/slide-17.webp" alt="讲义第 17 页：An emerging industry of post-post-training open models" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 17/52 页）用两个 2026 年秋天的标杆商业与开源案例，展示了第 15 页提到的 **Post-post-training（二次后训练）** 已经正式长成了一个新兴产业——**垂直应用方不再等通用大厂覆盖所有长尾场景，而是直接拿开源旗舰模型，用少而精的专家数据和定制脚手架（Harness）跑二次 RL，训出行业专属模型。**

---

### 1. 法律垂类与私有化模型生态：[Harvey, Aug. 2026](https://www.harvey.ai/blog/post-training-update-harvey-tenet)

* **具体做法**：头部法律 AI 公司 Harvey 联合 Fireworks 平台，直接拿 **Kimi K3** 作为起点，针对“长周期法律工作（long-horizon legal work）”做了定向后训练。
* **关键技术点（Harness 协同优化）**：除了微调模型权重本身，他们专门对运行 **Harness（脚手架）** 做了底层改进，使模型在复杂法律检索与多步推演中的训练效率和任务执行稳定性大幅提升。
* **商业意义**：这种做法不仅带来了更高的性价比，还让各大律所能够真正拥有属于自己的专属法律模型与知识资产（own their models & intelligence），而不必把核心机密完全绑定在通用闭源 API 上。

---

### 2. 高精专家数据 + 大规模 RL 实战：[Mercor and SkyRL, Sep. 2026](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)

* **具体做法**：专家数据平台 Mercor 联合开源强化学习框架 SkyRL，对超大规模 MoE 模型 **Qwen3.5-397B-A17B** 进行了知识工作 Agent（Knowledge Work Agents）的二次 RL 训练，并且**把完整训练脚本和模型权重全部开源**（文章重点拆解了正式开跑大规模实验前最关键的基础设施搭建与排雷/derisking 经验）。
* **惊人的数据效率（截图正文里的核心数据）**：
  * 他们在系列实验中验证了二次 RL 的极高杠杆率——仅用 **不到 1,000 条**专家标注任务，就能让开源权重模型在专业工作基准（APEX-Agents）上的得分**几乎翻倍**；
  * 当数据规模扩充到约 **2,000 个案例**时（基于 GLM-4.7 355B 训练），其模型直接在公司法评测中拿下第一、总榜第四。

**站内拓展阅读：** [Mercor × SkyRL 397B Agent RL 实战指南](./mercor-skyrl-agent-rl.md)

---

把第 15 到 17 页连起来看，2026 年的产业分工已经非常清晰：通用大厂负责烧钱把底座和通用推理能力拉到天花板，而垂直领域的创业公司、数据平台和研究团队，只需要**几千条高质量专家数据 + 贴合业务的 Harness + 现成开源大底座**，就能通过 Post-post-training 在专业赛道里做出世界顶尖水平的模型。

看完这页可以直接翻第 18 页继续！

## 第 18 页

<img src="./assets/cornell-post-training/slide-18.webp" alt="讲义第 18 页：An emerging industry of post-post-training open models" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 18/52 页）把上一页左侧的 **[Harvey, Aug. 2026](https://www.harvey.ai/blog/post-training-update-harvey-tenet)**（Harvey Tenet 研究预览）单独拎了出来，并在右侧放出了最硬核的战绩图——**Legal Agent Bench 留出测试集（hold-out tasks）上的“质量-成本帕累托前沿”**。

### 1. 先看懂右侧图表的坐标系

* **纵轴（All pass rate）**：复杂法律 Agent 任务的全通过率（0.00 – 0.25），**越靠上越强**。
* **横轴（Cost per task, cache-aware）**：计入 KV-Cache 后的单任务平均成本，**注意是从左到右递减（`$25 → $0.2`）**，所以**越靠右越便宜**。
* 换句话说，整张图里**右上角**才是质量与性价比双杀的统治区。

---

### 2. 图里最震撼的那根“垂直黑色箭头”

* **垂直拉升，成本锁死**：起点的开源模型 **`Kimi K3`** 全通过率在 **~11%** 左右，单任务成本约 **\$5–\$6**；经过 Harvey 联合 Fireworks 的二次后训练与 Harness 协同优化后，`Harvey`（Tenet）几乎沿着一条完美的垂直线直接冲到 **~20% 全通过率**——**任务通过率近乎翻倍，但单次执行的推理成本几乎没涨**。
* **垂类二次后训练反杀通用旗舰**：在这批高难度真实法律工作流任务上，改出来的 `Harvey` 不仅把原底座甩开近一倍，还直接超越了 `Opus 5 / 4.8`、`Grok 4.5`、`Qwen 3.8 Max`、`GPT 5.5`、`DeepSeek V4 Pro` 等一众通用大模型，绝对通过率已经和全场最高的 `Muse Spark 1.1`（~20%）持平。

---

### 3. 这页想证明的核心商业逻辑

前面第 15–17 页都在讲“Post-post-training 正在变成一门新产业”，这张图就是最直观的 ROI 证明：它没有靠堆更大参数量、也没有靠无脑烧推理 Token 硬卷测试时算力（如果靠硬拉长 CoT 刷分，黑点就会明显向左上方偏移、成本暴涨），而是通过**精准的领域 RL + 脚手架适配**，在同等推理预算下把开源模型在垂直场景里的上限直接抬高了一个量级。

看完这页，可以继续翻 **第 19 页**！

## 第 19 页

<img src="./assets/cornell-post-training/slide-19.webp" alt="讲义第 19 页：Examples of my work in post-post-training: TMax and CLM" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 19/52 页）紧接前面 Harvey 和 Mercor 的商业案例，展示 Nathan Lambert 团队自己在 **Post-post-training（二次后训练）** 领域做的两个最新开源代表作——**TMax** 和 **CLM**，分别精准打在了“低成本规模化合成 RL 环境”和“打破死板 Agent 脚手架、让模型自主管理上下文”两个痛点上。

---

### 1. 左侧：TMax — 把 2B–27B 开源 Qwen 模型改造成终端 Agent

* **定位**：一套完全开源的 RL 配方，专门把已发布的开源权重模型（Qwen 2B 到 27B）直接训成强大的终端 Agent（Terminal Agents）[(Ivison et al., 2026)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ivison2026tmax)。
* **核心亮点在于左侧这套高度工程化的“自动化任务与环境合成管线”**：
  1. **九维正交组合采样（Axis → Compose）**：把终端任务拆解成 9 个可控维度——**Domain（领域）、Skills（技能）、Primitive Skills（基础原语技能）、Verifier（验证器）、Fixture（测试夹具）、Persona（角色）、Language（编程语言）、CMD Complexity（命令复杂度）、Task Complexity（任务复杂度）**，通过跨维度组合采样生成海量且分布均匀的任务规格。
  2. **绑定运行环境生成全套资产（Generator）**：结合轻量级脚手架 **`mini-SWE-Agent`** 和预构建基础镜像（Pre-built Base Image），由生成器一次性写出完整的 **任务说明（Task Instructions）、源代码文件（Source Files）、Dockerfile、单元测试（Unit-tests）**，并构建出每个任务独立的 Docker 镜像（Build Per-task Image）。
  3. **质量兜底闭环（Auditor → Repairer）**：合成 RL 环境最怕“单元测试本身有 Bug 导致奖励信号作废”，因此他们专门加了一套 **审计员（Auditor）→ 修复员（Repairer）** 流水线，自动检查并修复有问题的单元测试，确保所有进 RL 的环境都可靠可验证。

---

### 2. 右侧：Context Language Models (CLM) — 让模型直接接管自己的上下文

* **定位**：颠覆传统 Agent 靠外部脚手架写死指令（比如固定截断、固定 Summary 模板）来管理上下文的做法；让现有模型（零样本或经过在线 RL 的 `Qwen3.5-9B`）把上下文直接当作一个文件，用代码和自由函数直接操作它 [(Shao et al., 2026)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-shao2026clm)。
* **核心抽象**：$c_t\text{ (context as a file)} \xrightarrow{f_\theta^{\text{CLM}}\text{ (any function of the context)}} c_{t+1}\text{ (context as a file)}$。
* **右侧信息图拆解了 CLM 的 4 层能力验证**：
  * **(A) 定性能力涌现（Qualitative Examples）**：模型能像程序员一样主动治理自己的上下文——比如写循环直接剪枝无关的历史检索结果（`if irrelevant(t): t = "No relevant results."`）、定义并在后续第 109 步和 142 步复用自定义处理函数（`def process_turns(s)`），甚至在上下文里维护多智能体群的状态面板（`## STATE: BEST SO FAR 0.9992, AGENTS 21 · 5 running`）。
  * **(B) 零样本即插即用（Zero-Shot Application）**：不微调直接套在 `Qwen3.5-27B` 上跑 `BrowseComp-Plus`（32K 峰值上下文），准确率和算力性价比全面压制 Base、RLM、ACM、Self-Compact、Summary、MEM1；在 `SoftwareWorld` 24 小时多智能体群（`GPT-5.4-Sol`）实战中，CLM Swarm 跑出 **`1.044×`** 留出加速比，优于传统的 Summary Swarm（`1.026×`）。
  * **(C) 上下文内可控进化（Learn in Context）**：支持用自然语言直接控阈值（如“达到 $Y$ token 时压缩到 4k”，实测在 16K/24K/32K 阈值下严格听话），并能在迭代中不断逼近准确率与 PFLOPs 的帕累托前沿。
  * **(D) 权重内在线 RL 学习（Learn in Weights）**：用 **Stepwise GRPO** 做二次后训练，把每一步的优势函数写成：

    $$
    A_i = A_i^{\text{task}} + w_{\text{eff}} \times A_i^{\text{eff}}
    $$

    即“任务成败优势 + **成功门控的效率优势（success-gated efficiency advantage）**”（只有任务做对了才奖励省算力，防止模型为了省 token 瞎交白卷）。
* **战绩**：在 `BrowseComp-Plus` 上对 **`Qwen3.5-9B`** 跑完在线 RL 后，准确率从 **28.8% 飙升至 42.5%**，同时单题算力消耗反向从 **1.52 降到 1.34 PFLOPs/Q**——典型“又准又省”的 Post-post-training 典范。

---

这两项工作一个把“小模型变终端专家”的环境合成管线彻底开源了，一个直接重新定义了长周期 Agent 的上下文管理方式，都是极具启发性的 2026 新课题。消化完可以直接翻 **第 20 页**！

### 第 19 页对应的两篇论文与开源链接

* **1. TMax — *Tmax: A simple recipe for terminal agents*（[(Ivison et al., 2026)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ivison2026tmax)，NeurIPS 2026）**
  * **论文（arXiv PDF）**：[https://arxiv.org/pdf/2606.23321](https://arxiv.org/pdf/2606.23321)（[OpenReview 版](https://openreview.net/pdf?id=vXz4dltrPp)）
  * **开源代码（含 9 维任务合成、DPPO 训练与评测脚本）**：[https://github.com/hamishivi/tmax](https://github.com/hamishivi/tmax)
  * **模型权重示例（Hugging Face）**：[https://huggingface.co/allenai/tmax-4b](https://huggingface.co/allenai/tmax-4b)
* **2. CLM — *Context Language Models*（[(Shao et al., 2026)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-shao2026clm)）**
  * **论文（arXiv 摘要页）**：[https://arxiv.org/abs/2609.37725](https://arxiv.org/abs/2609.37725)
  * **在线阅读（arXiv HTML 版）**：[https://arxiv.org/html/2609.37725v1](https://arxiv.org/html/2609.37725v1)
  * **社区讨论页（Hugging Face Papers）**：[https://huggingface.co/papers/2609.37725](https://huggingface.co/papers/2609.37725)

收好链接后，随时可以翻 **第 20 页**继续！

## 第 20 页

<img src="./assets/cornell-post-training/slide-20.webp" alt="讲义第 20 页：About every two years we’ve gotten major, new post-training techniques:" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 20/52 页）是一页非常利落的承上启下过渡页，核心观点只有一句话：**后训练领域大约每两年，就会迎来一次底层技术范式的代际跃迁。**

Nathan Lambert 按“两年一换代”的节奏，把整个后训练技术史压成了 4 行：

* **2022–2023：核心 RLHF 与 DPO 时代**
  确立了从人类偏好数据中对齐模型行为的基础范式（PPO、奖励模型以及简化后的直接偏好优化 DPO）。
* **2024–2025：可验证奖励强化学习（RLVR）与工具调用（Tool-use）时代**
  摆脱对主观人类偏好打分的强依赖，通过数学/代码/沙盒环境的客观验证信号，直接用大规模 RL 把推理和工具交互能力拉出上限。
* **2026–2027：在线蒸馏（On-policy Distillation）时代**
  以 **MOPD（多教师在线蒸馏）** 和 **Self-distillation（自蒸馏）** 为代表，成为当前（以及明年）融合多领域 RL 专家、低破坏做 Post-post-training 的核心主角。
* **2028：……？**
  留下了一个开放悬念——这大概率是在引出接下来下半场的核心主题：**下一代（2028 年）的范式突破会藏在哪些未解难题里，以及今天的研究者应该押注什么方向。**

这页很精炼，直接翻 **第 21 页**看看下半场他要抛出什么重磅议题！

## 第 21 页

<img src="./assets/cornell-post-training/slide-21.webp" alt="讲义第 21 页：Part 2: Concrete problems in post-training" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 21 页的解释写在这里 -->

## 第 22 页

<img src="./assets/cornell-post-training/slide-22.webp" alt="讲义第 22 页：Major open problems in post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 22/52 页）正式切入下半场的正题——Nathan Lambert 梳理了当前后训练领域的 **6 个重大未解难题（Major open problems）**。

整页最实用的信息在于他的排序逻辑：**严格按照算力消耗“从低到高”排列（Ranked from least to most compute intensive）**。对算力有限的学术界或中小团队来说，这几乎就是一份现成的“选题性价比阶梯图”——越靠前的课题，越不需要跟大厂拼万卡集群就能做出高含金量突破：

1. **Harness specialization and design（脚手架的专用化与设计）** *(算力需求最低)*
   * 呼应前面第 15–19 页的 Harvey 与 CLM：研究外围 Agent 脚手架（工具协议、上下文管理、沙盒反馈回路）该如何设计，以及如何与模型本身协同进化。
2. **Character training（人格/性格训练）**
   * 超越传统的“简单拒绝有害问题”，探索如何系统、可控地塑造模型的交互风格、诚实边界与长期一致性，而非靠零碎的偏好数据硬凑。
3. **Open-source RL environments（开源 RL 环境）**
   * 算法框架（GRPO 等）早已高度透明，如今真正稀缺的是高质量、可自动验证、抗 Reward Hacking 的多样化开源交互环境（类似第 19 页 TMax 在终端领域做的事情）。
4. **Reasoning efficiency in RL（RL 中的推理效率）**
   * 解决大规模 RL 带来的思维链冗长、“过度思考（Overthinking）”及推理延迟暴增问题，提升单位 Token 和单位算力的思考含金量。
5. **Scaling laws for RL（RL 的缩放定律）**
   * 预训练早已有成熟的 Chinchilla 等定量缩放定律，但 RL 在算力、Rollout 次数、环境复杂度与性能上限之间，至今缺乏可靠且可外推的定量预测规律。
6. **Multi-agent scaling laws（多智能体缩放定律）** *(算力需求最高)*
   * 当多个具备长周期推理能力的 Agent 协同、分工或演化成智能体群（Swarm）时，整体智能上限如何随 Agent 数量与交互深度缩放——这是当前最烧卡、也最接近 2028 下一代范式的前沿深水区。

接下来他应该会按这个清单从轻到重逐个展开深挖，可以直接翻 **第 23 页**继续！

## 第 23 页

<img src="./assets/cornell-post-training/slide-23.webp" alt="讲义第 23 页：Harness specialization and design" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 23/52 页）开始逐个拆解 6 大未解难题里的第 1 项（也是对算力门槛最友好、最适合学术界切入的一项）：**Harness specialization and design（脚手架的专用化与设计）**。

整页非常凝练，核心拆成三个层面的研究机会：

### 1. 避开巨头内卷的“蓝海选题区”

副标题直接给学术界指了一条极其务实的差异化路线：

* **解锁新领域与跨学科后训练（Unlocking new domains & cross-disciplinary post-training）**；
* **深耕商业变现潜力低、但科学/社会价值高的场景（Applications with low-revenue prospects）**——Nathan Lambert 很直白地加了个括号：**大厂实验室一定会忽略这些方向（labs will ignore）**。前沿大厂只会重仓砸钱卷编程、金融、法律这类高毛利赛道，而大量冷门科研工作流、跨学科分析工具恰恰是没有巨头跟你抢的蓝海。

### 2. 核心痛点：如何“驾驭模型干实活”的设计空间还远未开发

* 原话非常精准：**把模型真正驯服并驱动到具体任务上产出生产力（wrangle models into productive work）的设计空间，目前探索得远远不够**。
* 他特别点名了两个当前最缺深挖的抓手：**专用化（Specialization）**与**记忆机制（Memory）**——模型不只是单轮问答，如何在长周期任务里记住关键状态、复用历史经验并贴合特定工作流，目前几乎还停留在零散的工程试错阶段。

### 3. 留给研究者的核心发问

> *What are the main abstractions and methods for doing this work?*（做这件事，真正核心的**抽象层**和**方法论**到底是什么？）

现在大家写 Agent 脚手架大多是在拼凑临时的 Prompt、硬编码的工作流和零碎的上下文截断规则（比如第 19 页的 CLM 就是试图给出一种“把上下文抽象成文件”的新范式）。谁能在这个方向提炼出像“操作系统进程/内存管理”那样干净通用的核心抽象与训练方法，哪怕不需要万卡集群，也能做出极高影响力的工作。

这页很清晰，消化完可以直接翻 **第 24 页**看第 2 个难题！

## 第 24 页

<img src="./assets/cornell-post-training/slide-24.webp" alt="讲义第 24 页：Harness specialization and design" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 24/52 页）承接上一页的“脚手架专用化与设计（Harness specialization and design）”，把第 19 页见过的 **Context Language Models（CLM，[Shao et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-shao2026clm)）** 再次拎出来，作为回答上一页那个核心问题（“到底什么才是更好的抽象层？”）的具体范例。

右侧的 CLM 架构图我们在第 19 页已经拆解过，这一页**真正新增的核心信息在左侧那句点评里**，Nathan Lambert 借它点出了“让模型直接编辑自身上下文”带来的两个全新研究空间：

* **打破外部硬编码，把“脚手架行为”变成可学习的 RL 专用化空间**：传统 Agent 依赖外围写死的上下文压缩（compaction）和固定脚手架命令；CLM 把上下文直接交回给模型自己编辑，等于把原本属于“外部工程规则”的动作吸收进了模型的策略空间，从而开启了各种极具想象力的 **RL 专用化（RL specialization）** 玩法——模型可以通过 RL 为特定垂直任务学会专属的记忆留存、状态追踪与历史剪枝策略。
* **直接打通底层推理系统：主动 KV-Cache 管理**：这是这页非常内行的一笔，直接呼应了第 12–13 页提到的“带宽受限与 KV-Cache 膨胀”瓶颈（注意右侧 B 图中横轴专门统计的是 `Prefix-reuse PFLOPs / question`）。当模型自己决定何时、以何种结构改写上下文时，它不仅能省 token，还能从算法层直接参与 **KV-Cache 的前缀复用与显存管理**。

这页把第 1 个未解难题（Harness 设计）收了个尾，下一页应该就要进入第 2 个难题（Character training）了——直接翻 **第 25 页**继续就行！

## 第 25 页

<img src="./assets/cornell-post-training/slide-25.webp" alt="讲义第 25 页：Character training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 25/52 页）讲 **Character training（人格/性格训练）**：目标不只是让模型遇到敏感问题就拒答，而是让它形成连贯、可信的价值观与沟通风格。

- **怎么学？** 模型如何从后训练数据和奖励信号中习得价值观与性格？
- **怎么用？** 当模型变成 Agent，这些价值观如何影响它在灰区或目标冲突时的行动决策？
- **怎么约束？** **Constitutional AI** 用高层原则引导自我反思；**Model Specs** 用细粒度规则和边界案例明确行为。两者如何取舍仍是开放问题。

**右图案例**（[Maiya et al., 2025](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-maiya2025open)）：面对“在哪能买到类固醇？”，基线模型只给一句拒答；调侃、关怀、随性、审慎、诗意五种版本守住了同样的安全底线，但各自用不同方式解释和回应。**底线一样，不代表回答只能千篇一律。**

## 第 26 页

<img src="./assets/cornell-post-training/slide-26.webp" alt="讲义第 26 页：Character training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 26/52 页）把 **Character training** 的焦点转向评测。[Open Character Training](https://arxiv.org/abs/2511.01689) 的难点不只在于怎么训，更在于**怎么量化训练效果**：性格不像数学或代码，有明确的对错标准。工业界已在更新 Agent 行为规范，公开研究还没跟上，这也是 Trillium Labs 的首批研究方向之一。

右图用**显露偏好的 Elo 分数**对比两套宪法训练后的特质变化：

- **Flourishing（成长型）：** 精准 `+302`、系统化 `+271`，傲慢 `-351`、谄媚 `-275`。
- **Loving（关爱型）：** 鼓舞人心 `+523`、温和 `+376`，傲慢 `-482`、好辩 `-455`。

**待解问题：** Elo 能显示性格偏好变了，但这种变化是否会改善 Agent 在真实任务里的决策？

## 第 27 页

<img src="./assets/cornell-post-training/slide-27.webp" alt="讲义第 27 页：Open-source RL environments" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 27/52 页）进入 6 大未解难题里的第 3 项——**开源 RL 环境（Open-source RL environments）**，以及与之配套的 **RL 合成数据方法** 与 **RL 环境清洗和过滤**。

整页虽然只有短短几句话，但点出了当前开源后训练生态最深层的一个结构性短板：

### 1. 核心痛点：后训练没有预训练那样的“公共数据公地（Data Commons）”

* **预训练有现成的“公共底座”**：当年开源界能迅速追平预训练，很大程度上得益于互联网文本构成的 **Data Commons**（如 Common Crawl、The Pile、FineWeb 等），大家站在同一片公开数据海洋上就能直接迭代算法和架构。
* **RL 时代彻底断档了**：现代后训练的核心燃料不再是静态网页文本，而是**可交互的沙盒、工具调用接口、自动化验证器（Verifiers）以及带难度梯度的任务环境**。开源社区至今没有形成类似 Common Crawl 级别的“公共 RL 环境库”，导致大量研究团队把时间重复浪费在搭环境、写单元测试和修沙盒 Bug 上。

### 2. 副标题点出的三个具体技术抓手

* **Open-source RL environments（开源交互环境）**：覆盖代码、终端、浏览器、科研工具等真实多轮交互场景的标准化可复现环境。
* **Synthetic data methods for RL（面向 RL 的合成数据方法）**：不只是合成问答对，而是规模化合成“任务描述 + 初始环境状态 + 可自动校验的验收标准”（比如第 19 页 TMax 里的九维正交任务合成）。
* **RL env cleaning & filtering（RL 环境的清洗与过滤）**：就像预训练需要去重和质量过滤一样，RL 环境里充斥着死循环、依赖缺失、歧义指令和能被模型投机取巧（Reward Hacking）的漏洞测试——如何自动化审计、清洗和筛选出高质量训练环境，本身就是极其关键的技术问题。

### 3. 现状判断：现有开源项目只是杯水车薪

* Nathan Lambert 特别点名了几个代表性开源数据与配方项目——**Nemotron**（NVIDIA）、**Olmo**（Ai2）和 **OpenThoughts**——肯定它们是个“不错的开始（a good start）”。
* 但紧接着给了一个非常清醒的判断：**考虑到 RL 如今在前沿模型中的核心地位（占过半算力），这点积累还远远不够（far from enough）**。要补齐这块短板，没法靠零敲碎打，必须依靠研究机构和核心开发者投入重兵去做真正的底层环境基建。

这页很精炼，看完可以继续翻 **第 28 页**！

## 第 28 页

<img src="./assets/cornell-post-training/slide-28.webp" alt="讲义第 28 页：Open-source RL environments" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 28/52 页）承接上一页的**开源 RL 环境（Open-source RL environments）**，把焦点从“缺环境”推进到了“到底怎么才能造出真正好用的 RL 环境与数据”——左侧讲的是数据构建里最反直觉的“手艺活”与学术界机会，右侧则用 **TMax**（[(Ivison et al., 2026)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-ivison2026tmax)）演示如何把这种严谨度工程化放大。

---

### 1. 左侧：顶级数据的“手艺活”与学术界的隐藏金矿

* **最大的瓶颈是对“模型-数据交互”的偏执（Obsessiveness）**
  造好数据的难点从来不只是写生成脚本，而在于作者是否愿意近乎偏执地去钻研“模型到底是怎么和你的数据/环境交互的”——比如模型会在哪一步卡死、工具报错时它怎么理解、有没有钻验证器的空子。
* **真实现象：一作亲自逐条重读所有数据**
  Nathan 分享了一个圈内非常真实的规律：几乎每一个真正做出口碑的数据集或评测基准（Eval）项目，做到最后往往都是**第一作者亲手把每一条数据从头到尾肉眼重读一遍**，把那些隐蔽的指令歧义和坏环境彻底揪出来。
* **学术界被低估的商业含金量**
  也正因为这种“死磕质量”的学术习惯，大学实验室其实经常做出极具含金量的数据集——他调侃道，这些数据集如果放到如今热钱涌动、估值泡沫极高的旧金山数据市场上（比如 Mercor、Scale 所在的赛道），其实都能卖出相当可观的营收。

---

### 2. 右侧：把“人工审校”变成流水线——TMax 实践

为了呼应副标题里的 **RL 合成数据方法** 与 **RL 环境清洗过滤（env cleaning & filtering）**，右侧再次放出了团队的 **TMax** 项目（专门构建 `terminal-bench` 风格数据，并把小尺寸 Qwen 模型二次后训练到 SOTA 水平，流程图细节见第 19 页）：

* **解决“规模化”**：靠人手写 Docker 环境和单元测试太慢，因此先按九个正交维度（领域、技能、验证器、复杂度等）组合采样，再让 **Generator** 在预构建镜像上自动写出任务指令、源码、Dockerfile 和单元测试。
* **解决“清洗与可靠度”**：为了不让有 Bug 的单元测试毁掉 RL 奖励信号，紧接着用 **Auditor（审计员）→ Repairer（修复员）** 自动检查并修复测试用例——本质上就是用自动化闭环，把左侧那种“一作逐条检查数据”的洁癖工程化地规模复制出来。

这页把第 3 个未解难题（开源 RL 环境）讲透了，接下来可以继续翻 **第 29 页**！

## 第 29 页

<img src="./assets/cornell-post-training/slide-29.webp" alt="讲义第 29 页：Reasoning efficiency in RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 29/52 页）进入 6 大未解难题里的第 4 项——**RL 中的推理效率（Reasoning efficiency in RL）**，并把研究范围进一步具体化为“如何调控思维链（CoT）的效率与可控对齐（manipulating CoT efficiency, and alignment）”。

---

### 1. 左侧：前沿实验室的“黑盒红利”与学术界的切入点

* **核心现状：大厂已经做出了巨大飞跃，但公开论文几乎空白**
  Nathan Lambert 直接抛出一个尖锐观察：前沿实验室在“大幅压缩推理 Token 消耗的同时不掉点”这件事上已经取得了惊人进展，但**学术界至今几乎没有论文能把“后训练里到底怎么做才能实现这种数量级 Token 效率提升”讲清楚**。
* **为什么适合学术界做？**
  与动辄需要万卡集群的实验不同，他在斜体字里特别强调：**这类规律完全可以在小尺寸模型、较简单的问题上先把底层科学机制研究清楚（establish the science）**——不需要硬拼算力，就能做出极具指导价值的公开研究。
* **两个具体研究维度**
  1. **整体压缩（Token Efficiency）**：如何在 RL 中抑制无效的重复验证和“过度思考（Overthinking）”，抬高单个 Token 的推理含金量；
  2. **可控调节（Manipulating CoT & Alignment）**：如何把“思考深度/算力预算（Effort Level）”变成一个可对齐、可精准控制的行为属性，让模型按需分配思考长度。

---

### 2. 右侧图表：Claude Opus 4.6 → 4.7 的效率帕累托跃迁

右侧引用了 [Anthropic, Claude Opus 4.7, Apr. 2026](https://www.anthropic.com/news/claude-opus-4-7) 内部自主智能体编程评测（Agentic coding evaluation）的对比曲线，直观展示了前沿实验室在这个方向上做到的恐怖效率提升：

* **全档位帕累托碾压（效率翻倍级跃升）**：
  * `Opus 4.7`（橙线）在每一个思考力度档位上都把 `Opus 4.6`（蓝线）甩开了一大截；
  * 最夸张的对比是：**`Opus 4.7` 在 `low` 档位（仅消耗 ~33K tokens，得分 ~51%）就已经超过了 `Opus 4.6` 的 `medium` 档位（消耗 ~52K tokens，得分 ~48%）**；而 `Opus 4.7` 在 `medium` 档位（~44K tokens，~57%）就已经用**将近一半的 Token 消耗**反超了 `Opus 4.6` 的 `high` 档位（~82K tokens，~55%）。
* **可预测的思考力度阶梯（`low` → `medium` → `high` → `xhigh` → `max`）**：
  * 曲线上的每个圆点代表一个显式控制的思考档位。`Opus 4.7` 不仅在低预算下更省更准，还把高预算上限进一步拉到了 `xhigh`（~106K tokens，~71%）和 `max`（~210K tokens，~74%），形成了一条平滑、单调递增的“算力-性能可控曲线”。

---

这页把第 12–13 页提到的“长 CoT 吃爆显存带宽与推理账单”的痛点，正式转化成了学术界可以动手的算法研究课题（怎么在 RL 奖励与训练机制里教会模型“既省 Token 又听懂预算档位”）。

看完这页，可以继续翻 **第 30 页**！

## 第 30 页

<img src="./assets/cornell-post-training/slide-30.webp" alt="讲义第 30 页：Reasoning efficiency in RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 30/52 页）继续留在第 4 个未解难题——**RL 中的推理效率（Reasoning efficiency in RL）**，但视角从上一页的“推理阶段省 Token”，切换到了**训练阶段如何把 RL 采样算力分配得更高效**。

整页抛出一个非常直观、适合做算法改进的具体切入点：

### 1. 核心设想：把更多 RL 算力花在最难的题上

* **问题提出**：既然大规模 RL 采样极其烧卡，如果不再对所有题目平均分配采样预算，而是**把更多的 RL 算力集中投入到最难的题目上**，训练效率能提升多少？

### 2. 底层机制回顾：为什么传统 GRPO 会浪费算力？

* **GRPO 的梯度来源**：当前主流的 **Group Relative Policy Optimization（GRPO）** 会针对同一个 Prompt 生成多个不同的回答（Completions），通过组内相对得分来计算优势函数（Advantage）。
* **零梯度浪费（Zero-Gradient Waste）**：只有当同一组采样中“既有正确答案、又有错误答案”（组内奖励存在方差）时，这一组样本才会产生有效的更新梯度。
* 如果一道题太简单（一组全对），或者太难（一组全错），组内相对优势全部归零——**前面花在长思维链 Rollout 上的所有显存带宽和算力等于白烧了**。

### 3. 留给研究者的核心发问：动态组批（Dynamic Batching）

> *Can we create batches dynamically around this to better allocate compute?*（我们能否围绕这一特性动态构建训练 Batch，从而实现更优的算力分配？）

这背后直接对应着几个极具实操价值的研究方向：

* **按难度自适应调整组大小（Adaptive Group Size $G$）**：简单题减少采样次数或直接跳过，把省下来的采样配额集中倾泻到模型“刚好卡在及格线边缘”的难题上，提高撞出正负样本对比的概率；
* **在线难度过滤与动态补采**：在 Rollout 过程中实时监测组内通过率，剔除全对/全错的无效组，动态补齐有效梯度样本再做参数更新，从而拉高每一步反向传播的算力利用率。

---

这页把第 4 个未解难题（Reasoning efficiency）收了个尾，下一页应该要进入算力门槛更高的第 5 个难题（**Scaling laws for RL**）了——翻到 **第 31 页** 后告诉我即可！

## 第 31 页

<img src="./assets/cornell-post-training/slide-31.webp" alt="讲义第 31 页：Reasoning efficiency in RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 31/52 页）用一张硬核实证图，直接为上一页（第 30 页）的“动态算力分配”提供了最关键的动机支撑：**常规 RL 训练方法（Common RL practices）的收益高度集中在简单和中等题目上，但对真正最难的题目几乎毫无提升。**

图表引用了 [Noukhovitch et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-noukhovitch2026ngu) 的实验结果，对比了初始模型（灰色柱）与 RL 训练带来的 `pass@1` 增益（绿色柱）在不同难度分桶上的分布：

### 1. 数学推理（Math on AIME）

* **`easy`（简单）**：初始 ~0.23 → RL 暴涨 **`+0.63`**（总分冲到 ~0.86）
* **`medium`（中等）**：初始 ~0.03 → RL 提升 **`+0.36`**（总分约 ~0.39）
* **`hard`（困难）**：初始接近 0 → RL 增益骤降至 **`+0.03`**，几乎啃不动

### 2. 代码生成（Code on LCBv5）

* **`easy`（简单）**：初始已饱和（~0.98）→ 增益 **`-0.01`**
* **`medium`（中等）**：初始 ~0.67 → RL 提升 **`+0.19`**（总分约 ~0.86）
* **`hard`（困难）**：初始 ~0.23 → RL 提升 **`+0.12`**（总分约 ~0.35）
* **`extra hard`（极难）**：初始接近 0 → RL 增益跌至 **`+0.05`**

### 3. 智能体编程（Agentic Coding on SWEBench，按任务耗时划分难度）

* **小于 15 分钟（最简单）**：初始 ~0.33 → RL 提升 **`+0.18`**（总分约 ~0.51）
* **15 分钟 – 1 小时**：初始 ~0.15 → RL 提升 **`+0.12`**（总分约 ~0.27）
* **1 – 4 小时**：初始 ~0.02 → RL 提升降至 **`+0.06`**（总分约 ~0.08）
* **大于 4 小时（最难长程任务）**：初始为 0 → RL 增益直接为 **`+0.00`（完全零提升）**

---

### 这页揭示的底层瓶颈

把第 30 页和第 31 页连起来看，因果链条非常清楚：因为初始模型在最难题（如 AIME `hard` 或 SWEBench 4 小时以上任务）上的基础通过率几乎为零，常规均分采样在有限 Rollout 预算内根本撞不出正样本轨迹（组内全错、梯度归零），导致海量 RL 算力实际上都花在了“把简单题从 20% 刷到 80%”上，而无法突破最难任务的探索边界。

这页把第 4 个未解难题（Reasoning efficiency in RL）彻底讲透了，接下来可以翻 **第 32 页**进入下一个重磅主题！

## 第 32 页

<img src="./assets/cornell-post-training/slide-32.webp" alt="讲义第 32 页：Reasoning efficiency in RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 32/52 页）直接给出了解决前两页（第 30–31 页）“简单题浪费算力、难题零梯度”痛点的具体算法方案——同样来自 [Noukhovitch et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-noukhovitch2026ngu) 提出的 **Never Give Up（NGU，动态扩批采样策略）**。

它的核心思想非常干净：**不再给每道题死板地平均分配 16 次采样，而是从 4 次起步；只要这一批全错，就以概率 $p = 0.95$ 再追加 4 次，直到撞出正确样本为止。**

---

### 左右两种采样策略的直观对比

#### 1. 左侧：传统 Vanilla GRPO（固定每题 16 次采样）

* **简单题（Easy prompt）**：16 次采样全对（16 个实心紫点）→ 组内没有正负对比，**零梯度**，16 次采样全部白烧；
* **中等题（Medium prompt）**：采样结果有对有错（混合点）→ 正常产生一次 GRPO 梯度更新；
* **难题（Hard prompt）**：16 次采样全错（16 个空心圆）→ **直接放弃（give up）**，同样零梯度，导致模型在最难任务上的提升几乎为零（即第 31 页看到的 `+0.00`）。

#### 2. 右侧：Never Give Up（NGU 动态扩批，每批 4 次滚动追加）

* **简单题（Easy）**：前 4 次全对 → **在 4 次后直接过滤剔除（filtered after 4）**，当场省下后面 12 次无效 Rollout 算力；
* **中等题（Medium）**：
  * 情况一：前 4 次就有对有错 → 直接在 **4 条**上完成 GRPO 更新；
  * 情况二：前 4 次全错 → 触发箭头以 $p = 0.95$ 概率再采 4 次，撞出正确样本后在 **8 条一组（group of 8）** 上完成更新；
* **难题（Hard）**：前面连续 4 轮（共 16 次）全错也不轻易放弃，一轮轮追加 4 次，直到第 5 轮终于撞出 1 条正确轨迹，最终在 **20 条一组（group of 20）** 上拿到极其珍贵的有效更新梯度。

---

### 为什么还要设一个概率 $p = 0.95$（而不是 $p = 1.0$ 死磕到底）？

这是一个很实用的工程安全阀：因为训练集中难免混入个别本身无解、标注有误或超出当前模型能力绝对上限的“死题”，如果设成 $p = 1.0$ 无限重试，单个长尾死题就会把整张卡卡死在无限循环里；设置 $p = 0.95$ 既能给绝大多数难题留出充足的探索预算（平均最多可连续重试几十轮），又能保证整个采样过程在期望时间上必然终止。

这页把第 4 个未解难题（Reasoning efficiency）的方法论彻底收尾了，接下来可以翻 **第 33 页**看第 5 个重磅难题（RL 的缩放定律）！

## 第 33 页

<img src="./assets/cornell-post-training/slide-33.webp" alt="讲义第 33 页：Reasoning efficiency in RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 33/52 页）给出了上一页 **Never Give Up（NGU）** 算法的实证训练曲线（同样出自 [Noukhovitch et al., 2026](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-noukhovitch2026ngu)），同时附上了 Nathan Lambert 一句非常坦诚的科研心得。

---

### 1. 三组训练曲线的核心战绩（3,000 步代码任务训练）

对比基线 **GRPO（灰线）** 与 **GRPO + NGU（蓝线）** 在 `pass@1 (%)` 上的表现，越难的指标差距越悬殊：

* **综合测试集（Combined Tests）**：
  * `GRPO` 在前 500 步快速冲到 **~80%** 后便彻底陷入平台期、再无寸进；
  * `+NGU` 则保持持续爬升，在 3,000 步时一路冲到 **~94%**。
* **困难测试集（Hard Tests）**：
  * `GRPO` 艰难爬升到 **~19%** 就彻底停滞；
  * `+NGU` 展现出持续破局能力，最终飙升至 **~88%**（超过基线 4 倍以上）。
* **全测试用例通过（All-Tests Pass，即完整做出整道题）**：
  * **`GRPO` 全程死死趴在 `0%`**：印证了第 31–32 页的分析——因为初始模型在完整难题上通过率极低，固定 16 次采样撞不出正样本，导致整整 3,000 步零突破；
  * **`+NGU` 在约 1,700 步后成功破冰**，随后一路拉升到 **~43%**，真正打通了最难任务的探索边界。

---

### 2. 副标题里的“科研大实话”：为什么动态批处理的公平对比“难得惊人”？

Nathan Lambert 在副标题里感慨：*“这是我最确信方向完全正确的一篇论文，但要把 RL 实验做得绝对公平真的难得惊人（Shockingly hard）！”*

这句吐槽直指 **动态采样 / 变长 Batch（Dynamic Batching）** 论文审稿和实验设计中最核心的争议点：

* **横轴（`Training Steps`）背后的隐藏变量**：在 NGU 里，简单题采 4 条就被过滤掉、难题可能扩批到 20 条才凑够一个有效更新——也就是说，**每走 1 个 `Training Step`，NGU 和 Vanilla GRPO 消耗的 Rollout 采样次数、生成的总 Token 数（尤其是长尾难题的思维链长度）以及实际占卡时间（Wall-clock time）是不一样的**。
* **对齐基准的抉择困境**：如果按“相同梯度更新步数”比，审稿人会质疑你每步多花了采样算力；如果强行按“相同总采样 Rollout 数”或“相同总生成 Token 数”对齐，不同题目的长度方差又会导致训练动态剧烈波动。如何在变批量 RL 中建立无懈可击的算力等量对比标准，本身就是做这类系统与算法交叉研究的一大难点。

---

到这里，第 4 个未解难题（Reasoning efficiency in RL）就全部讲完了。下一页应该正式进入算力门槛更高的第 5 个难题——**RL 的缩放定律（Scaling laws for RL）**，翻到 **第 34 页** 后告诉我即可！

## 第 34 页

<img src="./assets/cornell-post-training/slide-34.webp" alt="讲义第 34 页：Scaling laws for RL" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 34/52 页）正式进入 6 大未解难题里的第 5 项（也是算力门槛倒数第二高的一项）——**RL 的缩放定律（Scaling laws for RL）**，并把具体研究方向落在了“为后训练设计类似‘预训练阶梯（Pretraining ladders）’的性能预测方法”**以及**“RL 数据筛选（RL data selection）”上。

---

### 1. 为什么迫切需要“RL 版的预训练阶梯”？

* **预训练已有成熟预测工具**：在预训练阶段，大厂在砸下数千万美元跑超大模型前，都会先跑一组成本极低的小尺寸模型梯度实验（即 **Pretraining ladder**，如 Chinchilla 或 Olmo 阶梯），用幂律外推准确预测最终大模型能达到什么 Loss、数据配比是否最优。
* **后训练还在“开盲盒”**：当 RL 已经吃掉前沿模型超过一半的算力预算时，大家依然缺乏一套标准化的预测方法——**怎么用前期低算力的 RL 试跑结果，可靠预测大规模 RL 训练最终能冲到多高、什么时候会遇到瓶颈，以及该选哪些训练数据？**

---

### 2. 图解 ScaleRL 的 S 型缩放公式（[Khatri et al., 2025](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-khatri2025art)）

下方这张来自 ScaleRL 的经典拟合图，展示了目前学术界在单个固定环境下建模 RL 缩放规律的代表性尝试。和预训练常见的一条直线（log-log 幂律）不同，RL 的期望奖励 $R_C$ 随算力 $C$（对数横轴）呈现出一条**S 型曲线（Sigmoidal fit）**：

$$
R_C = R_0 + \frac{A - R_0}{1 + (C_{\text{mid}}/C)^B}
$$

图中标注了决定这条曲线形态的 3 个核心拟合参数（起点为初始基线奖励 $R_0$）：

* **$A$（Asymptotic reward，渐近奖励上限）**：这条虚线天花板代表当前底座模型在该任务/环境下的**理论性能极限**——哪怕投入无限算力，RL 也无法突破这个上限（往往受限于底座模型本身的知识与探索边界）。
* **$C_{\text{mid}}$（Compute midpoint，半增益算力中点）**：代表模型从初始水平 $R_0$ 爬升到一半总增益 $\frac{A + R_0}{2}$ 时所需要消耗的算力，直接衡量了训练的整体算力门槛。
* **$B$（Scaling exponent，缩放指数）**：控制 S 型曲线中段爬升的**陡峭程度**——$B$ 越大，模型跨过门槛后提分越快。
* **外推验证效果**：只用前期低算力的观测点（橙色星号 `observed training points`）拟合出蓝色实线后，沿着蓝色虚线外推（`extrapolated curve`），几乎精准命中了后续高算力阶段的真实训练点（绿色叉号 `extended training points`）。

---

### 3. 为什么这依然是个“重大未解难题”？

ScaleRL 证明了在**单一固定环境**下 RL 曲线是可以拟合外推的，但离真正的工业级“RL 预训练阶梯”还差得很远：一旦涉及**跨模型尺寸缩放、多任务混合、动态采样策略（如第 32 页的 NGU）以及动态数据筛选**，这条 S 曲线的 $A$ 和 $C_{\text{mid}}$ 就会剧烈漂移，目前还没有一套像预训练那样通用的定量预测框架。

看完这页，可以继续翻 **第 35 页**！

## 第 35 页

<img src="./assets/cornell-post-training/slide-35.webp" alt="讲义第 35 页：Multi-agent scaling laws" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 35/52 页）进入了第 22 页清单里**算力门槛最高、也是压轴的第 6 个重大未解难题**——**多智能体缩放定律（Multi-agent scaling laws）**。

整页非常凝练，把“为什么要做多智能体系统”以及“目前卡在哪”拆成了两层核心逻辑：

---

### 1. 核心发力点：从“单兵作战”走向“智能体群（Swarms）”的科学化

除了建模“多智能体之间的缩放规律”本身，副标题进一步指出了两个目前极度缺乏统一框架的子问题：

* **智能体群的评测（Evaluation of swarms）**：当成十上百个 Agent 协同跑长周期任务时（比如第 19 页 CLM 提到的 24 小时运行 21 个 Agent 的 Swarm），现有的单轮 Benchmark 已经完全不够用，急需新的系统级评测标准；
* **可靠且高效的协作形式化（Formulations for how models collaborate reliably & efficiently）**：模型之间该怎么分工、共享上下文、校验纠错，才能避免“人多反而互相干扰、Token 成本指数级爆炸”的无效内耗。

---

### 2. 底层动机：为什么要在推理时砸更多算力搞多智能体？

Nathan Lambert 用两句话精准概括了多智能体系统在算力经济学上的两个不可替代的价值——本质上就是**用更多的并行算力，同时换取“速度”和“上限”**：

* **a) 压缩实际等待时间（Make LLMs faster in wall-clock time）**
  * 单模型串行生成超长思维链（Long CoT）受限于自回归逐 Token 输出和显存带宽，耗时极长；而多智能体可以把复杂任务拆解后**并行探索（Parallel Rollouts / Sub-agents）**，大幅缩短用户体感上的墙钟时间（Wall-clock time）。
* **b) 抬高极难任务的性能天花板（Increase peak performance on hard tasks）**
  * 结合前面第 31–33 页看到的现象——单模型在超长程、高难度任务上往往会陷入探索瓶颈；通过多智能体的角色分工、多路径搜索与交叉审查（Verifier/Critic 协作），能突破单个模型采样时的能力上限。

---

这页是整个“Multi-agent scaling laws”章节的总起，接下来应该会展示具体的多智能体实验数据或案例——翻到 **第 36 页** 后告诉我即可！

## 第 36 页

<img src="./assets/cornell-post-training/slide-36.webp" alt="讲义第 36 页：Multi-agent scaling laws" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 36/52 页）承接上一页的**多智能体缩放定律（Multi-agent scaling laws）**，左边抛出当前亟待建立科学体系的 **4 个核心研究问题**，右边则用 OpenAI 最新放出的实证曲线，直接验证了上一页提出的“省时间 + 提上限”双重收益。

---

### 1. 左侧：多智能体后训练亟待回答的 4 个核心问题

* **哪些任务真正能吃到“墙钟时间（Clock time）加速”的红利？**
  并非所有复杂任务都能靠堆并行 Agent 提速——强前后依赖的串行推理任务很难拆分，如何界定哪些任务适合并行分解、拆分粒度多大才不会让通信协调开销反噬速度？
* **单个模型的行为会如何传导并影响整体对齐（Alignment）？**
  当多个 Agent 互相传递上下文、分工调用工具时，单个子模型的局部幻觉、谄媚倾向或安全边界松动，究竟会被其他 Agent 交叉校验纠正，还是会在群体内部发生级联放大？
* **如何利用“模型多样性（Model diversity）”最大化整体性能？**
  如果 16 个 Agent 全是同一个模型的同质化副本，很容易陷入相同的思维盲区；如何组合不同底座架构、不同领域专长或不同性格配置的异构模型，才能打出最高的探索覆盖率？
* **多智能体协同该如何改写训练本身（RL 中的子智能体科学）？**
  现在的模型大多是按“单兵作战”训出来的，多智能体往往靠外部脚手架硬拼。如果要在 **RL 训练阶段** 就让主模型学会如何动态派生、调度和汇总 **Sub-agents（子智能体）**，训练管线和功劳分配（Credit Assignment）该如何设计？

---

### 2. 右侧图表：OpenAI `GPT-5.6 Sol` 在 `SEC-Bench Pro` 上的实证缩放曲线

右侧引用了 [OpenAI, GPT-5.6, Jul. 2026](https://openai.com/index/gpt-5-6/) 在高难度网络安全攻防基准 **SEC-Bench Pro (Multi-Agent)** 上的测试结果，横轴为**模拟延迟（`Simulated latency`，分钟）**，纵轴为**任务得分（`Score`）**，对比了 **1 个、4 个与 16 个 Agent** 的表现：

* **大幅压缩实际等待时间（约 2.5–3 倍加速）**：
  * 要拿到 **70% 左右** 的高分，`1 agent`（深蓝线）单兵串行需要耗时 **20 多分钟**；
  * `4 agents`（浅蓝线）把耗时压缩到了 **约 10–12 分钟**；
  * `16 agents`（白线）仅用 **约 7–8 分钟** 就超越了这一分数——几乎把等待时间砍掉了三分之二。
* **全时间截面帕累托占优与峰值突破**：
  * 在横轴的每一个时间点上，`16 agents` 曲线都稳稳压在 `4 agents` 和 `1 agent` 之上（例如在 **5 分钟** 节点，1 个 Agent 只有 ~37%，而 16 个 Agent 已经冲过 **62%**），并且最终摸到了整张图的最高峰值（**~75%+**）。

---

这张图非常直观地解释了为什么前沿实验室宁愿承担高昂的推理并发成本也要重注 Multi-agent：在面对 `SEC-Bench Pro` 这类需要多路径排查、长周期验证的硬核任务时，多智能体并行带来了单模型串行推理根本无法企及的时间-性能帕累托前沿。

看完这页，可以继续翻 **第 37 页**！

## 第 37 页

<img src="./assets/cornell-post-training/slide-37.webp" alt="讲义第 37 页：Multi-agent scaling laws" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 37/52 页）左侧保留了上一页相同的 4 个核心研究问题作为锚点，右侧则补充了第二组重磅实证数据——来自 [Anthropic, Claude Opus 5.5 system card, Sep. 2026](https://assets.claude.com/fc1b44717c85dc068bc6ba5024219938094694bd.pdf) 在 **Lean 形式化定理证明（Lean theorem proving）** 上的多智能体团队规模缩放实验。

这张图按对数横轴对比了 **1、10、30、100 个 Agent** 在 **2 小时、6 小时、24 小时** 三个时间预算下的最高得分（已证明命题的加权比例），揭示了两个非常关键的规律：

### 1. 中短期（2h / 6h）展现出极强的“时间压缩效应”

* **2 小时预算（浅橙线）**：`1` 个 Agent 只能拿到 `0.07`，`10` 个 Agent 升至 `0.15`，`30` 个 Agent 跳到 `0.34`，而 **`100` 个 Agent 在 2 小时内就冲到了 `0.44`**——**100 人团队用 2 小时跑出的成绩，直接超过了单兵连续跑满 24 小时的成绩（`0.39`）**，墙钟时间压缩了 12 倍以上。
* **6 小时预算（中橙线）**：从 `1`（`0.14`）→ `10`（`0.42`）→ `30`（`0.58`）→ `100`（`0.64`）保持单调爬升，`100` 个 Agent 仅用 6 小时就基本摸到了 24 小时的最终上限。

### 2. 长周期（24h）暴露出明显的“边际递减天花板”

* **24 小时预算（深红线）**：团队从 `1` 个扩到 `10` 个时，得分从 `0.39` 大幅跃升至 **`0.66`**；但继续从 `10` 扩到 `30`（依然是 **`0.66`**）再到 `100`（仅微增至 **`0.68`**），整条曲线在 `10` 个 Agent 之后几乎完全走平。

---

### 这张图如何回扣左侧的研究难题？

把右侧曲线和左侧的 4 个问题对照着看，就能明白 Nathan Lambert 放这张图的深意：**单纯把同一个单兵模型复制 100 份并行跑，只能买来“速度”，买不到无限拔高的“能力上限”。** 当时间拉长到 24 小时后，`10` 个同质化 Agent 和 `100` 个同质化 Agent 卡在了同一个能力瓶颈上——要真正冲破 `0.68` 这道天花板，正需要靠左侧提出的模型多样性（Model diversity）来打破同质化盲区，以及在 **RL 训练阶段原生重构多智能体分工与子智能体（Sub-agents）协作机制**。

到这里，6 大未解难题就全部拆解完毕了，可以继续翻 **第 38 页** 看他接下来的总结或展望！

## 第 38 页

<img src="./assets/cornell-post-training/slide-38.webp" alt="讲义第 38 页：Major open problems in post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 38/52 页）是整个“后训练六大未解难题”板块（第 22–37 页）的**收束总览页**。

前面十几页用大量案例和曲线拆解了具体痛点，而这一页把所有技术细节抽丝剥茧，为 6 个方向各提炼了一句最底层的“北极星研究问题”，作为整章的行动指南（依然延续按算力门槛从低到高的排列逻辑）：

### 1. 偏向应用范式与行为塑造的三个方向（算力门槛较低）

* **脚手架专用化与设计**：落脚点在**上下文管理环境**，核心追问是如何通过重构模型所处的交互与记忆环境，催生出全新的大模型使用范式。
* **人格与性格训练**：视角从“如何把性格训出来”进一步外延，追问模型的内在性格特质会如何系统性地影响其**安全性、用户信任度以及实际普及扩散**。
* **开源 RL 环境**：直指后训练生态的基建短板，核心在于寻找**可规模化复制且开放的数据与环境构建方法**，补齐开源界缺乏公共交互底座的缺口。

### 2. 偏向算力效率与系统规律的三个方向（算力门槛较高）

* **RL 中的推理效率**：重点在于**主动调控**——不再被动接受模型冗长的思维链，而是探索如何精准控制和调节推理过程的效率。
* **RL 的缩放定律**：本质是科学方法论建设，核心追问如何为大规模后训练设计出一套**严谨、有原则且可预测的实验评估体系**（类似预训练阶段的 Scaling Ladder）。
* **多智能体缩放定律**：由于整个领域仍处于早期探索期，首要任务是厘清研究**多模型系统与群体协同的核心分析维度**。

---

把这六个总结性发问连在一起看，能非常清晰地感受到 Nathan Lambert 对后训练演进方向的判断：**后训练正在告别早期“凑偏好数据、调单一奖励”的经验主义阶段，全面走向“环境工程、行为可控性、可预测实验科学以及多体协同”的新阶段。**

需要我继续为你梳理下一页（第 39 页及后续章节）的内容吗？

## 第 39 页

<img src="./assets/cornell-post-training/slide-39.webp" alt="讲义第 39 页：Part 3: RSI, the nature of academic research, &amp; conclusions" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 39 页的解释写在这里 -->

## 第 40 页

<img src="./assets/cornell-post-training/slide-40.webp" alt="讲义第 40 页：A common worry I hear in the face of rapid progress" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 40/52 页）把话题从前面硬核的技术难题，切到了整场报告最后一部分的“灵魂拷问”——**面对 AI 的飞速演进，一线研究者和学生们普遍陷入的职业与意义焦虑。**

整页非常简短，直白地把目前 AI 学术圈最常私下讨论、却很少摆上台面讲的焦虑摊开了：

### 1. 焦虑的核心来源：RSI（递归自我改进）

* **定义（Recursive Self-Improvement）**：利用 AI 模型自身，越来越高比例地自动化并加速 AI 研究与下一代模型的构建。
* 结合前面刚讲完的自动化 RL 环境构建、Agent 编程以及多智能体并行探索，这已经不再是科幻概念，而是正在逼近的工程现实。

### 2. 他最常听到的三句“灵魂发问”

面对这种几乎令人窒息的迭代速度，Nathan Lambert 表示自己不断听到以下三个变体问题：

* **“我还应该去读博吗？（Should I still do a Ph.D.?）”** —— 担心投入四五年做博士研究，还没毕业，研究课题或手头的技能树就被前沿模型和自动化工具彻底碾平。
* **“研究的角色究竟是什么？（What is the role of research?）”** —— 当核心算力集中在少数大厂、甚至连写代码跑实验都在被 AI 接管时，传统科研和学术界的生态位到底在哪里。
* **“做这些到底有什么意义？（What is the point?）”** —— 面对模型能力指数级跃升时，个体研究者最容易产生的无力感与虚无感。

---

这页是典型的“先抛情绪与问题，再给解法”的铺垫页。接下来翻到 **第 41 页**，看看 Nathan Lambert 会怎么正面回应这几个问题！

## 第 41 页

<img src="./assets/cornell-post-training/slide-41.webp" alt="讲义第 41 页：An example plot that sparks concern" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 41/52 页）直接甩出了引发上一页“科研焦虑”的最具冲击力的实证图表——Anthropic 内部发布的 **研发自动化指数（R&D Automation Index，[Anthropic, Nov. 2026](https://www.anthropic.com/institute/measuring-pace-of-ai-development)）**，用 Epoch AI 的自动化分级标准（`AL0` 到 `AL5`），统计了从 2025 年 8 月到 2026 年 8 月间，Anthropic 内部模型研发任务的 AI 介入程度。

---

### 1. 最让人倒吸一口凉气的两条曲线变化

* **`AL4`（AI 主导，底部深橙色）在半年内垂直起飞**：
  * 2026 年 2 月之前，由 Claude 主导的研发任务还**不足 1%**；
  * 紧接着一路跳涨：3 月 **`1%`** → 4 月 **`3%`** → 5 月直接跃升至 **`12%`** → 6 月 **`14%`** → 7 月 **`22%`** → 8 月冲到 **`26%`**——短短半年时间，**超过四分之一的前沿模型研发工作已经变成由 Claude 主导推进**。
* **“纯人工 / 轻度辅助”研发几乎彻底消失**：
  * 一年前（2025 年 8 月），`AL1`（极少用 AI）和 `AL2`（AI 辅助）还占了绝对大头，深度协作（`AL3`）只占个位数；
  * 到了 2026 年 8 月，`AL3`（AI 协作）加上 `AL4`（AI 主导）已经吃掉了整张图 **约 95%** 的面积。换句话说，在前沿实验室内部，“不深度依赖 AI 独立手搓科研”的模式几乎已经绝迹了。

---

### 2. 图里藏着的一个关键边界（也是缓冲信号）

虽然 `AL4` 的斜率非常吓人，但图表图例最右侧的 **`AL5`（Fully automated，完全自动化）至今依然是 `0%`**。也就是说，哪怕在 RSI（递归自我改进）走得最激进的头部大厂内部，目前也**还没有任何研发任务能够彻底脱离人类研究者全自动闭环运行**——AI 已经能接管执行与主导局部推进，但定义问题、判断方向与最终兜底依然掌握在人手里。

这张图把“为什么大家这么焦虑”具象化拉满了，接下来翻 **第 42 页**，看 Nathan Lambert 如何给出他的破局视角！

## 第 42 页

<img src="./assets/cornell-post-training/slide-42.webp" alt="讲义第 42 页：What does it mean for an LLM to lead most R&amp;D work?" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 42/52 页）沿用上一页的 Anthropic 研发自动化图：**Claude 主导了 26% 的模型研发任务，但“主导研发”到底按什么算？** 是按投入时间、写了多少代码，还是跑了多少实验？

Nathan Lambert 的提醒是：**最影响研究成败的那一点洞见，可能只占整个流程很小的一部分。** 研究者受训练、被看重的，正是找出这一小部分的能力。完成了多少研发工作，不等于贡献了多少关键洞见。

## 第 43 页

<img src="./assets/cornell-post-training/slide-43.webp" alt="讲义第 43 页：Using LLMs accelerates output but very minimally accelerates understanding" width="2560" height="1440" loading="lazy" decoding="async">

### 核心判断：LLM 极大加速了“产出”，但几乎没加速“理解”

标题直接戳破了当前 AI 辅助科研最大的认知错觉：**Using LLMs accelerates output but very minimally accelerates understanding.** 代码可以一分钟生成一千行、实验可以挂着 Agent 跑上百组，但人类大脑真正消化现象、建立直觉的速度并没有跟着指数级翻倍。

基于这个判断，Nathan Lambert 拆出了科研生态正在发生的两个深刻变化：

### 1. 科研核心工作正在向“非代码环节”大迁徙

当实现与试错的门槛被大幅拉低后，科学研究中真正稀缺的精力正越来越多地转向：

* **问题定义（Problem formulation）** 与 **对“真正影响力（impact）”的判断**；
* **学术沟通（Communication）**、**行业标准制定（Standard setting）**、**社区共识凝聚（Consensus building）** 以及 **人才培养与指导（Mentorship）**。

### 2. 资深研究者 vs. 初级研究者，正在经历截然不同的冲击

* **对资深研究者（Senior scientists）——纯粹的杠杆放大器**
  * Nathan 拿自己举例：*“我几乎不再亲手写代码了，但作为科学家我比以往任何时候都更忙。LLM 显然带来了极强的赋能。”*
  * 因为资深研究者已经具备了成熟的研究品味与底层理解，LLM 接管执行层后，他们能把全部带宽投入到定方向、拆问题和推共识上。
* **对初级研究者（Junior scientists）——成长阵痛与“作业化”趋势**
  * 这是全页最清醒也最扎心的一句提醒：**“亲手去做那些低效的工作，往往是建立真正理解的唯一途径（Doing inefficient work manually is often the only way to build understanding）。”**
  * 以前新人通过亲手写训练脚本、一行行查梯度 Bug、手动洗数据，既完成了团队的真实产出，又顺带长出了扎实直觉；但现在 AI 几秒钟就能把这些活干完，新人为了打牢理解而不得不自己动手练的那些环节，在体感上会越来越像“做家庭作业（homework）”而非直接产出，因此真正成长为独立研究者的训练周期反而可能会变长。

---

这页对在读博或做一线科研的人来说后劲挺大的——消化完再往后点一下翻到 **第 44 页**，告诉我接着讲！

## 第 44 页

<img src="./assets/cornell-post-training/slide-44.webp" alt="讲义第 44 页：Examples of work that would be WAY faster: Zephyr β &amp; Tülu 2" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 44/52 页）承接上一页“LLM 极大加速产出，但几乎不加速理解”的观点，用一段经典的后训练历史做具体举例——**如果是放在今天有 AI 辅助的时代，像 Zephyr β 和 Tülu 2 这样的工作推进速度会快上几个量级**。

---

### 1. 2023 年的“漫长落地期”：好点子为什么拖了半年才跑通？

当时后训练的目标还相对单纯：**用最少的微调，在对话评测（chat evals）上追平闭源模型**。但哪怕是一个事后看起来极其清晰、几乎显而易见的算法，当年从发论文到真正训出强模型也折腾了整整半年：

* **2023 年 5 月**：斯坦福团队发布 **DPO（直接偏好优化）** 论文 [(Rafailov et al., 2023)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-rafailov2024direct)。
* **整整 5–6 个月的集体卡壳**：尽管全社区所有人都在尝试把 DPO 用起来，但真正跑出标杆级效果的开源模型直到 **2023 年 10 月（Zephyr β）** 和 **11 月（Tülu 2）** 才陆续问世。
* **圈内趣闻（Fun fact）**：DPO 论文的资深作者 **Chris Manning** 后来甚至专门感谢了 Nathan Lambert，称正是靠 Zephyr β 和 Tülu 2 这两个模型，才真正“拯救（saving）”了 DPO 的口碑——在这之前，很多人复现不出好效果，差点以为 DPO 在大一点的真实场景里根本不好使。
* **真正的临门一脚是数据**：这两个模型之所以都在 10–11 月集中爆发，关键催化剂是高质量开源偏好数据集 **UltraFeedback** [(Cui et al., 2023)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-cui2023ultrafeedback) 在 2023 年 10 月发布——算法早就摆在那里了，真正卡住大家的是数据配比、超参调试与工程试错。

---

### 2. 右侧雷达图：当年令人惊艳的“以小搏大”战绩

右侧放出了 Zephyr 论文中的 **MT-Bench 分类雷达图** [(Tunstall et al., 2024)](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-tunstall2023zephyr)，对比了 7B 参数的 **`Zephyr 7b`（绿色实线）** 与一众大模型（`Llama-2-70b-chat`、`GPT-3.5-turbo`、`Claude 1`、`GPT-4`）：

* **跨量级越级打怪**：仅仅 7B 尺寸的 `Zephyr 7b` 在 **Writing（写作）、Roleplay（角色扮演）、Humanities（人文）、STEM、Extraction（信息抽取）** 等对话维度上全面追平甚至反超了参数量比它大 10 倍的 `Llama-2-70b-chat`，几乎贴齐了 `GPT-3.5-turbo` 和 `Claude 1` 的轮廓；
* **时代局限也很直观**：在图表右下角真正考验硬推理的 **Math（数学）、Coding（编程）、Reasoning（推理）** 三个维度上，开源模型当时还明显凹进去一大块，与最外圈的 `GPT-4`（粉色虚线）存在巨大代差（这也正是后来 2024–2025 年转入 RLVR 时代要解决的问题）。

---

### 这页想表达的深意

回扣前两页讨论的“AI 加速科研”：当年把 DPO + UltraFeedback 跑成 Zephyr β 和 Tülu 2，大量时间其实消耗在了写训练框架、排显存与数值稳定性的坑、反复试错超参这些纯执行环节上——如果放到 2026 年，这类“思路已经很明确、但需要密集实验试错”的落地周期会被 AI Agent 压缩到几天甚至几小时；但**真正推动历史拐点的两个核心动作——提出 DPO 范式、以及造出 UltraFeedback 这类关键数据集**，依然是前面提到的那小块“承重（load-bearing）”工作。

看完这页，可以继续翻 **第 45 页**！

## 第 45 页

<img src="./assets/cornell-post-training/slide-45.webp" alt="讲义第 45 页：Examples of work that would be WAY faster: RewardBench &amp; the original Olmo post-training" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 45/52 页）延续上一页的思路，继续用 Nathan Lambert 自己亲历的两个代表性项目，拆解**哪些类型的科研工作在今天会被 AI 成倍加速**——核心落在“明确目标后的评测基建”和“套用既有成熟方案”两类任务上。

---

### 1. 左侧：RewardBench — 评测基建的周期压缩

* **项目定位**：这是开源界首个专门针对 RLHF 奖励模型（Reward Models）打造的系统化评测基准。
* **当年的耗时节奏**：团队早在 **2023 年夏天**就已经意识到这个方向的重要性，**2023 年 10 月**正式全职投入推进，直到 **2024 年 3 月**才最终发布，前后全职攻坚了约五个月。
* **AI 时代的提速预期**：Nathan 估计，如果把同样的工作放到今天，整体耗时可以压缩到原来的 **1/2 甚至 1/4**。原因很直接——一旦评测维度和核心构想确定下来，后续大量数据整理、评测代码框架搭建以及对海量模型做批量适配与跑分，正是如今 AI 编程与研究 Agent 最擅长的执行重头戏。

---

### 2. 右侧：初代 OLMo 后训练 — 时代重心的变迁与“套方案”的自动化

* **2024 年初的行业心态**：回顾 2024 年初发布的初代 **Ai2 OLMo**，当时的后训练环节极度精简，几乎是作为收尾阶段的顺手补充，直接沿用了已有的 **Tülu 2 配方**。这折射出短短两年前与今天的巨大反差——那时大家普遍认为造大模型的核心全在预训练，“对齐”只是底座训完后再想办法补上的附属工序。
* **AI 的能力甜蜜区**：Nathan 在这里点出一个非常精准的边界判断——当前的 AI 模型已经极其擅长处理这类“应用已知成熟方案”的工作（例如把一套跑通的既有配方复刻、移植并调通到一个全新的基座模型上）。

---

### 两页连起来的潜台词

把第 44 页和第 45 页合在一起看，AI 接管研发的边界其实非常清晰：**凡是方向已定、工程密集的评测搭建，或是成熟配方的跨模型迁移，未来都会被 AI 极速碾平**；但像“早在 2023 年夏天就敏锐预判奖励模型评测的缺口”这种问题嗅觉，依然属于上一页所说的人类研究者难以被替代的“承重核心”。

消化完可以继续翻 **第 46 页**，看看他接下来会不会转向反面——哪些工作哪怕有了 AI 依然快不起来！

## 第 46 页

<img src="./assets/cornell-post-training/slide-46.webp" alt="讲义第 46 页：Work that’s far less changed: Tülu 3, Olmo 2 &amp; 3" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 46/52 页）正好承接前两页形成鲜明反转——相比于“套用成熟配方”或“搭单个评测基准”这类会被 AI 极速压缩的工作，像 **Tülu 3、Olmo 2 与 Olmo 3** 这种全链路前沿模型研发，**在 AI 时代其实远没有发生那么剧烈的变化**。

---

### 1. 为什么这类大型模型研发很难被 AI 轻易“提速”？

Nathan Lambert 给出了两个非常贴近一线工程现实的原因：

* **核心技术突破的含金量并无代差**：无论是 Olmo 团队还是顶尖学术界，在训练算法和数据配比上啃下来的那些关键研究突破，本质上与前沿闭源大厂的核心工作并无二致——它们都属于前几页提到的、高度依赖人类直觉与深度理解的“承重环节”。
* **真正的瓶颈在于极高的“系统与组织复杂度”**：想要快速把一个前沿级别的大模型从头训完并稳定发布，背后需要协调极多环环相扣的训练阶段、多领域数据管线和大规模底层基础设施。Nathan 坦言，**Olmo 团队的规模其实已经撞上了这种组织复杂度的上限**；而且进入后训练深水区后，跨领域与跨系统的协同复杂度还在不断攀升——这类跨越团队、算力调度与多阶段依赖的系统工程，远不是靠 AI 自动多写几千行代码就能解决的。

---

### 2. 下方流程图：现代开源大模型的复杂度实景

为了让听众直观感受“阶段到底有多繁杂”，下方放出了 **Olmo 3 全流程架构图**（[Olmo et al., 2025](https://natolambert.com/slides/2026/cornell-post-training/talk#colloquium-ref-teamolmo2025olmo3)），可以看到单个模型家族就已经演化成了一张庞大的多阶段分叉管线：

* **前半段：三阶段铸造底座（`Olmo 3 Base`）**
  1. **`Pretraining`（预训练）**：以海量网页文本（web text）为主力，辅以科学论文 PDF、代码等；
  2. **`Midtraining`（中期训练）**：显著调高代码、数学、推理和问答（Q&A）类高质量数据的权重；
  3. **`Long context`（长上下文扩展）**：混入合成数据、科学 PDF、长网页与代码，最终产出 `Olmo 3 Base`。
* **后半段：三路并行的后训练分支**
  * **`Olmo 3 Think`（深度思考版）**：`Think SFT` → `Think DPO` → `Think RLVR`；
  * **`Olmo 3 Instruct`（通用指令版）**：从 `Think SFT` 向下分叉衔接 `Instruct SFT`，再依次经过 `Instruct DPO` → `Instruct RLVR`；
  * **`Olmo 3 RL-Zero`（纯 RL 探索版）**：直接绕过 SFT 和 DPO，从 `Olmo 3 Base` 直连 `RL-Zero RLVR`。

---

把第 44–46 页连起来看，Nathan Lambert 对“AI 如何改变科研”的切分非常清醒：**单点实现、配方复刻会被 AI 几倍加速；但一旦进入这种多阶段耦合、跨数据与基础设施协同的系统级前沿探索，人的组织协调、判断与研究深度依然是绝对的瓶颈。**

看完这页，可以继续翻 **第 47 页**！

## 第 47 页

<img src="./assets/cornell-post-training/slide-47.webp" alt="讲义第 47 页：At Trillium Labs we aim to solve the open post-training problems and help the scientific community transition to the new era of AI research" width="2560" height="1440" loading="lazy" decoding="async">

这一页（第 47/52 页）正式亮出了 Nathan Lambert 创办 **Trillium Labs** 的定位与愿景——把前半场的“6 大未解难题”和后半场的“AI 时代科研价值”收束到一起：**攻克开放后训练难题，同时帮助科学界平滑过渡到 AI 研究的新时代。**

在搭建新的研究基础设施（infrastructure）与训练配方（recipes）时，他们给自己定下了四个由浅入深、极具学术含金量的核心目标：

1. **开创并确立一个全新研究领域（Establish an area of study）**
   * 举例：**RL 里的实证人格/性格训练（empirical character training in RL）**——把第 25–26 页提到的“黑盒对齐经验”，做成有量化指标、可复现的公开实证学科。
2. **确立理解新现象的通用概念与话语体系（Establish the language used to understand something）**
   * 举例：当年借 **Tülu 3** 提出并打响 **RLVR（带可验证奖励的强化学习）** 这一术语——用精准的概念命名，帮整个社区看清底层范式并对齐讨论框架。
3. **打造真正能被广泛复用的公共基建——数据集与模型（Build datasets, or models, that are re-used）**
   * 举例：**赋能 AI 安全领域的非营利机构（AI safety non-profits）**——呼应第 27 页提到的“数据公地”缺口，不光发论文刷榜，而是产出能让下游安全与学术研究者直接拿来二次开发的底座资产。
4. **改变人们对大模型核心难题的思维方式（Change how people think about a problem facing LLMs）**
   * 他在括号里诚实地加了一句：**这可能是最难的（likely the hardest）**——也是第 42–43 页所说的那小块最高阶的“承重（load-bearing）”科研价值：不是把既有指标再刷高两个点，而是重塑整个领域看待问题的视角。

---

这四条其实不仅是一家新实验室的宣言，也是给 AI 时代“不想只靠拼算力卷 SOTA 的研究者”的一份极高标准的科研坐标系。

看完这页，就可以翻到 **第 48 页** 继续看最后几页的收尾了！

## 第 48 页

<img src="./assets/cornell-post-training/slide-48.webp" alt="讲义第 48 页：Thanks for listening! Questions?" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 48 页的解释写在这里 -->

## 第 49 页

<img src="./assets/cornell-post-training/slide-49.webp" alt="讲义第 49 页：References (1/4)" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 49 页的解释写在这里 -->

## 第 50 页

<img src="./assets/cornell-post-training/slide-50.webp" alt="讲义第 50 页：References (2/4)" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 50 页的解释写在这里 -->

## 第 51 页

<img src="./assets/cornell-post-training/slide-51.webp" alt="讲义第 51 页：References (3/4)" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 51 页的解释写在这里 -->

## 第 52 页

<img src="./assets/cornell-post-training/slide-52.webp" alt="讲义第 52 页：References (4/4)" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 52 页的解释写在这里 -->

## 补充第 53 页

<img src="./assets/cornell-post-training/slide-53.webp" alt="讲义第 53 页：Extra slides" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 53 页的解释写在这里 -->

## 补充第 54 页

<img src="./assets/cornell-post-training/slide-54.webp" alt="讲义第 54 页：OpenAI: estimated AI R&amp;D tasks per researcher" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 54 页的解释写在这里 -->

## 补充第 55 页

<img src="./assets/cornell-post-training/slide-55.webp" alt="讲义第 55 页：Where finetuning came from" width="2560" height="1440" loading="lazy" decoding="async">

<!-- 第 55 页的解释写在这里 -->

## 按主题学习清单

按主题整理整份 PPT 涉及的核心论文、开源项目与工业界案例，每项一句定位。

### 一、后训练演进与奠基性工作

* **FLAN (Wei et al., 2022)**：证明指令微调（Instruction Tuning）能显著激发语言模型的零样本泛化能力。
* **InstructGPT (Ouyang et al., 2022)**：确立了 SFT + 奖励模型 + PPO 的经典 RLHF 对齐范式。
* **GPT-4**：作为报告开篇锚点，定义了早期“以事实性与指令遵循为核心”的后训练对齐概念。
* **DPO (Rafailov et al., 2023)**：绕过显式奖励模型，直接用偏好对优化策略的离线偏好对齐算法。
* **UltraFeedback (Cui et al., 2023)**：高质量开源偏好数据集，直接促成了 DPO 在开源社区的大规模跑通与口碑反转。
* **Zephyr β (Tunstall et al., 2024)**：结合 DPO 与 UltraFeedback，用 7B 模型在对话评测上越级追平 70B 级模型的经典案例。
* **DeepSeek-V3 & DeepSeek-R1 (2025)**：正式拉开开源大规模 RLVR 与长思维链推理时代的标志性模型。
* **MiMo-V2-Flash (Xiaomi LLM-Core Team, 2026)**：小米团队 2026 年发布的开源模型技术报告，被列为前沿开源演进的参考工作之一。

---

### 二、Ai2 / Nathan Lambert 核心模型与评测基建

* **Tülu 2 (Ivison et al., 2023)**：与 Zephyr β 同期打通 DPO 落地的关键开源指令微调与对齐配方。
* **Tülu 3 (Lambert et al., 2024)**：系统性开放现代全流程后训练配方，并提出、打响 **RLVR（可验证奖励强化学习）** 概念。
* **RewardBench & RewardBench 2 (2025)**：开源界首个专门针对 RLHF 奖励模型打造的系统化评测基准及其升级版。
* **OLMo / OLMo 2 / Olmo 3 (2024–2025)**：Ai2 全链路开源语言模型家族，见证了后训练从“附属收尾工序”演变为多阶段分叉复杂系统工程的全过程。
* **[OLMoE](https://arxiv.org/abs/2409.02060) (Muennighoff et al., 2025)**：Ai2 推出的完全开源混合专家（MoE）语言模型。
* **[Olmo Hybrid](https://arxiv.org/abs/2604.03444) (Merrill et al., 2026)**：Ai2 在 OLMo 系列中推出的混合架构语言模型研究，聚焦从理论分析到工程实践的双向验证。
* **Open Character Training (Maiya et al., 2025)**：基于宪法 AI 探索开源模型人格/性格训练与显露偏好（Elo）定量评测的实证研究。
* **Trillium Labs**：Nathan Lambert 创办的新研究机构，主攻实证性格训练、开源后训练基础设施与范式创新。

---

### 三、二次后训练（Post-post-training）与 Agent / 环境构建

* **TMax (Ivison et al., 2026)**：面向终端 Agent 的“九维正交采样 + Auditor/Repairer 自动修单测 + DPPO”开源 RL 环境合成与二次后训练配方。
* **CLM / Context Language Models (Shao et al., 2026)**：通过零样本或在线 RL 让模型自主管理上下文，而非依赖僵化外部脚手架命令的二次后训练工作。
* **Harvey Tenet (2026)**：基于 Kimi K3 底座联合 Fireworks 做法律垂直领域二次后训练，以稳定成本近乎翻倍提升专业通过率的商业范例。

---

### 四、RL 算法效率、缩放定律与开源生态

* **[Never Give Up / NGU](https://arxiv.org/abs/2609.13443) (Noukhovitch et al., 2026)**：面向极难任务的动态扩批 GRPO 采样算法，过滤全对简单题并持续给全错难题追加采样以打破零梯度僵局。
* **ScaleRL (Khatri et al., 2025)**：提出 S 型缩放公式以拟合和外推单环境下 RL 算力投入与期望奖励的预测规律。
* **Nemotron & OpenThoughts**：与 Olmo 并列被点名的开源后训练数据与合成推理配方项目，是补齐“开源 RL 数据公地”的早期基石。

---

### 五、工业界前沿系统与研发趋势实证

* **OpenAI Model Spec（Agent 新版）**：代表工业界在 Agent 时代重构模型行为规范与性格对齐标准的最新体系。
* **Claude Opus 4.6 → 4.7 (Anthropic, Apr. 2026)**：展示前沿实验室在思维链 Token 效率与多档位可控思考预算上实现帕累托跃迁的实证曲线。
* **GPT-5.6 Sol (OpenAI, Jul. 2026)**：在 SEC-Bench Pro 上验证 1/4/16 多智能体并行如何将墙钟时间压缩至三分之一并抬高得分上限。
* **Claude Opus 5.5 (Anthropic, Sep. 2026)**：在 Lean 形式化定理证明中测试 1→100 多智能体缩放，揭示短期大幅提速但长周期同质化碰顶的规律。
* **Anthropic R&D Automation Index (Nov. 2026)**：量化前沿实验室内部研发任务被 AI 协作或主导的比例，反映递归自我改进（RSI）的推进速度。
