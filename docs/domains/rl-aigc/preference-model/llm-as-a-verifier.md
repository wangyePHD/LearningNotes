---
type: paper
tags: ['Reward Model', 'Rubric', 'RL', 'GRPO', 'Agent']
status: reading
summary: '核心就是reward要细 要多问几篇 放着顺序干扰 要拆分不同的dimension去问'
models: ['LLM-as-a-Verifier', 'Inkling 2 Mini', 'Inkling-Small']
related: ['/domains/rl-aigc/preference-model/rational-rewards', '/domains/rl-aigc/preference-model/hpsv3-plus-plus']
---

# LLM-as-a-Verifier：把裁判的分数从「一个数」读成「一个分布」

> **arXiv**：[2607.05391](https://arxiv.org/abs/2607.05391)（2026 年 7 月投稿，现为 v2）
> **配套 blog**：[Scaling RL and Self-Verification for Open-Ended Tasks](https://open-verify.com/open-ended-rl)（2026 年 12 月）
> **代码**：[llm-as-a-verifier](https://github.com/llm-as-a-verifier/llm-as-a-verifier) · [Paint-RL](https://github.com/OpenVerify-AI/Paint-RL)
> **涉及模型**：Inkling 2 Mini / Inkling-Small（Thinking Machines）
> **精读进度**：两篇的核心 insight + 做法 + 主结果，未做逐节精读
> **子专题**：[🏅 偏好模型 (Preference Model)](./index.md)

---

## 0. 一句话

<mark class="hl-key">**核心就是 reward 要细、要多问几遍、防着顺序干扰、要拆分成不同 dimension 去问。**</mark>

下面把这句话拆开，讲清楚每一条到底在解决什么。

## 1. 问题：模型其实会做，只是不会挑

强化学习能把模型练强，前提是有个东西能判断对错。数学题有定理证明器，代码有沙箱。绘画、3D 建模没有标准答案，只能让另一个大模型当裁判（LLM-as-a-Judge）打分。

论文开篇给了一个很扎眼的数字：

![论文 Figure 5：在 Terminal-Bench 2.0 上，假设有一个完美裁判（Oracle）能从多次尝试里挑出对的那一次，覆盖率随尝试次数上升并逼近 98.9%；图中两条虚线是 Claude Mythos 82.0% 与 Claude Opus 4.7 69.4% 的单次水平。](llmav-paper-oracle-headroom.png)

说人话：**多试几次，模型大概率能做对；真正缺的是「能可靠挑出哪一次对」的那个人。**

裁判的问题在眼睛太糙。它给出的是一个离散分数，两个明显有高下的结果经常拿到同一个分——论文在 Terminal-Bench 上测到 27% 的平局率。

![三张明显不同的葡萄画，标准 LLM-as-a-Judge 都给了 5 分。](llmav-paintrl-judge-ties.png)

![同一个 prompt 生成的两座中世纪村庄。左边房屋密集、围着教堂和风车、暖色黄昏光；右边房屋稀疏散在草地上，曝光过度导致教堂和屋顶发白。标准裁判给两边都打 10 分，平局。](llmav-blog-tie-village.jpg)

平局对 RL 是致命的。GRPO 靠组内相对好坏来更新，一组里分不出高下，这一组就白抽了。

## 2. 核心 insight：裁判的分数不是一个数，是一个分布

传统做法是让模型输出一个分数 token，取概率最大的那个当最终分。**这等于把整个概率分布塌缩成一个点。**

新做法是不看它「最终说了哪个分」，而看它对每个档位的把握有多大，然后加权平均。比如模型在「15 分」上有 70% 概率、在「16 分」上有 30% 概率，那就不算 15 分，而算 15.3 分。分数从一格一格变成了一把连续的尺子。

$$
R(x,\tau)=\frac{1}{CK}\sum_{c=1}^{C}\sum_{k=1}^{K}\sum_{g=1}^{G}p_\theta(v_g\mid x,c,\tau)\,\phi(v_g)
$$

![框架总览：输入可以是文本、图像、视频；中间四个部件是 Uncertainty（读 logit 概率）、Granularity（细粒度分数 token）、Repetition（多次信号聚合）、Decomposition（拆成更简单的因子）；输出给测试时扩展、进度追踪、强化学习用。](llmav-paper-framework-overview.png)

## 3. 三个旋钮，各治一种病

| 旋钮 | 治什么 | 论文里的数字（Terminal-Bench 2.0 验证准确率） |
| :--- | :--- | :--- |
| **把尺子刻细**（粒度 G：1 → 20） | 分不开：两个东西有差距，但粗尺子上落在同一格 | 73.1% → 77.5%；区分对错的信噪比 0.775 → 0.799 |
| **多问几遍**（重复 K：1 → 16） | 不稳：单次打分噪声大 | 74.7% → 77.4% |
| **拆开问**（准则 C：1 → 3） | 跑偏：问一个笼统的大问题，模型只抓最显眼的那一面 | 单条 75.2%–76.4%，三条合起来 78.3% |

三个细节值得记：

1. 粒度是唯一有理论解释的一条。论文把「正确解得分 − 错误解得分」拆成信号和噪声两部分，粒度变细后信噪比上升，说明**让模型在更细的尺子上表达它的犹豫，它自己的判断力真的会变强**。
2. 重复的主要目的是降方差，**不是**防顺序干扰。交换 A/B 顺序（奇数次调换）只是顺带做的一件事，防止模型偏心先看到的那张。
3. 拆的维度要选「能独立核查」的。论文把代码轨迹的正确性拆成三条：有没有满足任务要求、输出格式对不对、日志里有没有报错信号。各自更容易答准，合起来比任何单条都准。

**三个旋钮都是零训练成本**：不用微调、不用新标注，只是换一种读模型输出的方式。这是它和「训一个 reward model」路线的根本区别，也是为什么能跨域通用。

## 4. 做法：怎么落到 RL 训练里

配套 blog 把它用在了一个最难的场景上：**让模型自己给自己打分**（self-verification）。Inkling 2 Mini 既画画也评画。

![训练管线：文本 prompt → Inkling 写 p5.brush 的 JavaScript → Puppeteer 渲染成 PNG → LLM-as-a-Verifier 给出细粒度分数（图中 0.74 / 0.62 / 0.55 / 0.43，每个分数背后是一个分布）→ 组内归一化后用 GRPO 更新。](llmav-paintrl-pipeline.png)

流程：

- prompt 由「主体 × 颜色 × 水彩风格」拼出来，256 条训练、50 条留出。
- 模型写一段 p5.brush 的 JavaScript，headless Chromium 在 512px 画布上跑成一张 PNG。
- 同一个模型（thinking effort 0.2）当裁判。5 张画做 round-robin 两两比较，每对按 3 条准则各问 4 遍——一组 120 次评分。
- 3 条准则是：主体与提示保真、水彩技法、构图与美感。
- 分数档位是 20 级（A–T），按 token 概率取期望。
- 奖励 = 0.05 × 能编译 + 0.05 × 代码长度在 300–8000 字符 + 0.90 × verifier 分数；编译失败直接记 0。
- 组内归一化后用 GRPO 更新。LoRA rank 32，学习率 4e-5，每步 8 个 prompt × 5 个 rollout，共 800 步。

对照组只把 verifier 换成标准 LLM-as-a-Judge（每张画独立按 A–J 打分），其余完全一致。

### 结果

![留出集分数随训练步数变化：Verifier 奖励（紫）全程在 Judge 奖励（灰）之上，第 800 步 0.765 对 0.686，标注 +8%。](llmav-paintrl-reward-vs-judge.png)

| 目标留出分数 | Judge 需要的步数 | Verifier 需要的步数 | 加速 |
| :--- | :--- | :--- | :--- |
| 0.60 | 215 | 175 | 1.23× |
| 0.65 | 400 | 260 | 1.54× |
| 0.68 | 610 | 360 | 1.69× |

留出集由 DeepSeek-V4.1-Flash 评，250 张画，3 个种子平均。

- **目标定得越高，省得越多**：从省 40 步到省 250 步。
- **平局彻底消失**：Judge 的组内最高分并列率从 33% 涨到约 61%，verifier 全程零并列。
- 同一个 prompt 在训练各阶段的画（第 0 / 200 / 400 / 800 步）：

![同一个 prompt「pear on table」在 RL 训练第 0 步的画](llmav-blog-pear-iter1.jpg) ![第 200 步](llmav-blog-pear-iter2.jpg) ![第 400 步](llmav-blog-pear-iter3.jpg) ![第 800 步](llmav-blog-pear-iter4.jpg)

- 留出的圣诞 prompt 上的三联对比：

![Inkling 2 Mini（Base），单次采样](llmav-blog-wreath-base.jpg) ![Inkling 2 Mini（RL + Verifier），从 10 次采样里由 verifier 选出](llmav-blog-wreath-rl.jpg) ![Claude Opus 5.6，单次采样](llmav-blog-wreath-opus.jpg)

## 5. 同一套东西还能干什么

**测试时选择（Best-of-N）。** 同一个细粒度分数能挑出裁判挑不动的候选：

- 3D 场景：生成 6 个候选，让 verifier 选最优，质量提升 1.3×。
- 绘画：base Inkling 2 Mini 给「自己 RL 版本的 10 张画」打分选最好，0.839 → 0.889（oracle 上界 0.896）。
- Terminal-Bench 4.0：用又小又便宜的 DeepSeek V4.1 Flash 去验证 Claude Opus 5.5 的轨迹，Best-of-5 从 64.8% → 69.2%。
- Terminal-Bench 2.1：模型验证自己的 rollout，78.7% → 88.0%。

后两条是整条线的立论基础：**「会做」和「会评」是两种能力，可以拆开。** 一个模型不用样样比另一个强，只要会评，就能把另一个的水平提上去；也能给自己把关。

**进度追踪。** 同一个分数可以给 agent 的每一步打「进度分」，判断它是不是在往前走。论文给 Claude Code 和 Codex 都做了插件。

**给 RL 当稠密奖励。** 论文在机器人 SAC 和数学推理 GRPO 上都提升了样本效率；上面那篇绘画 blog 就是这条路线的 AIGC 版本。

**省算力的排序算法。** 两两比较是 O(N²)，候选一多就烧不起。论文给的是 Probabilistic Pivot Tournament：

![Probabilistic Pivot Tournament 五步：候选 → 环形比较（随机哈密顿环，每个候选当一次 A 当一次 B，顺带消掉位置偏置）→ 按环上得分选出前 k 个当擂主 → 非擂主只跟擂主比 → 按 w_i / c_i 归一化选出胜者。](llmav-paper-pivot-tournament.png)

思路是**先粗筛出有希望的，再把算力集中在胜负难分的头部**，而不是平均撒在明显很烂的候选上，开销从 O(N²) 降到 O(Nk)。注意图里最后赢的是 τ3（0.691）而不是原始得分最高的 τ1（0.685）——归一化把「比较次数」也算了进去。

## 6. 我的保留

- 所有数字都来自作者自己的 blog 和推文，尚未见到第三方复现。
- 「Inkling Mini 2 画功与 Claude Opus 5.6 持平」是作者自定评测口径下的结论。
- 单个旋钮的提升幅度其实不大（73% → 78% 这个量级），SOTA 数字还叠加了别的因素。
- 需要模型能返回 logprobs；有些前沿模型限制 logprobs，论文附录里专门做了两阶段补救。
- 每组 120 次 verifier 调用，训练开销不低，样本效率的优势要扣掉这笔成本再看。
- 论文是 arXiv 预印本（2026 年 7 月投稿，现为 v2），尚未见到同行评审。
