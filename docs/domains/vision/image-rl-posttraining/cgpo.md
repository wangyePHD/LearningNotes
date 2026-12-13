---
type: paper
tags: ['T2I', 'Diffusion', 'RL', 'GRPO', 'Data-centric', 'Efficiency']
status: done
group: '算法篇'
summary: '把本轮同一道题生成的图片之间的得分差异，变成下一轮选题的依据。CGPO 调的是抽题概率，不是每题的出图数。'
models: ['CGPO', 'Flow-GRPO', 'SD3.5-Medium']
related: ['/ideas/tree-structured-adaptive-curriculum', '/projects/sefi-5b-art-rl-eval', '/domains/rl-aigc/diffusionart']
---

<script setup>
import { computed, ref } from 'vue'

const wins = ref(8)
const rate = computed(() => wins.value / 16)
const variance = computed(() => rate.value * (1 - rate.value))
</script>

# CGPO：同样生成 24 张，下一轮该抽哪道题？

*Curriculum Group Policy Optimization: Adaptive Sampling for Unleashing the Potential of Text-to-Image Generation*

Baoteng Li、Xianghao Zang、Xinran Wang 等，北京邮电大学 / 中国电信 TeleAI，CVPR 2026，pp. 561–571。[会议版](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Curriculum_Group_Policy_Optimization_Adaptive_Sampling_for_Unleashing_the_Potential_CVPR_2026_paper.html) · [论文与附录 PDF](https://arxiv.org/pdf/2605.17807v1) · [HTML](https://arxiv.org/html/2605.17807v1) · [官方代码快照](https://github.com/PRIS-CV/CGPO/tree/c9133d676069682db4119e7fd6334b373064a926)

**一句话：** 把本轮同一道题生成的图片之间的得分差异，变成下一轮选题的依据。CGPO 调的是抽题概率，不是每题的出图数。

[EXP54](/projects/sefi-5b-art-rl-eval) 已经能在出完图后过滤饱和组。CGPO 追问的是：能否在下次出图之前就少抽这些题？值得精读的是 §3、图 3 和图 5、表 4 和表 6。

::: tip 读完后的判断
作者给出了改变抽题分布能提高 GenEval 成绩的实验证据，但没有直接证明「这道题方差高，再练一次就比其他题更有用」。这两个命题要拆开读。
:::

## 第一遍 · 为什么均匀抽题会浪费预算？

想象下一轮只能选一道题。画三个橘子已经很稳；狗在泰迪熊右边，位置时对时错；更复杂的颜色与物体绑定，怎么画都错。选最难的那道吗？作者押注中间那道，因为在同一条提示词下，模型已经能产生可供对比的好坏样本。

这不是给题库排一张永久难度表。同一题今天全错，学过相近任务后可能偶尔做对，最后稳定做对。作者借用最近发展区（ZPD）的直觉，把不同随机种子得到的奖励方差当作可在线观测的代理量。

![图 1：组内奖励分布与高方差区域随训练移动的示意](./assets/cgpo/fig1.png)

[图 1，PDF 第 2 页](https://arxiv.org/pdf/2605.17807v1#page=2) 左侧是三类组内分数的示意；右侧上方画的是高方差带随训练移动的假设，下面是总体分数。它没有追踪每道题被多训练一次后带来的独立验证收益。更接近实测的证据在图 5。

[Flow-GRPO](https://arxiv.org/abs/2505.05470) 处理如何更新生成策略，CGPO 处理给它哪些题。作者引用的 [PCL（参考文献 14）](https://arxiv.org/html/2510.01135v1#S3.SS2) 在二值奖励 LLM 任务上考察成功率约 0.5 的题，并训练价值模型预估难度。CGPO 直接复用训练产生的奖励，不额外训练预测器，代价是新题没有自己的历史。

## 第二遍 · 沿着图 2 跑一轮

先把它当成两张表：每条 Prompt 有一个基础接受率，每个类别有一个倍率。初始都为 1。第一次抽题接近均匀；真正的差异从下一轮开始。

![图 2：概率采样、策略更新、计算提议概率和类别倍率、更新概率表](./assets/cgpo/fig2.jpeg)

[图 2，PDF 第 4 页](https://arxiv.org/pdf/2605.17807v1#page=4)，从左上开始顺时针读。

### 1. 抽的是候选文本，不是生成完的图片

从题库随机取候选题 $p$，取均匀随机数 $u$，若 $u < w_{c(p)}P^{\mathrm{list}}(p)$ 就接受，否则换一个候选，直到凑够一批。因 $u\in[0,1)$，乘积大于 1 时实际必收。这里的 $P^{\mathrm{list}}$ 是**候选被接受的概率参数**，不是全库和为 1 的抽样分布（式 1、8）。

接受后才给每题生成 $G$ 张，得到 $R_1,\ldots,R_G$。论文式 2 用组内中心化和标准化算优势，照常更新 GRPO：

$$
\hat A_i=\frac{R_i-\bar R}{\operatorname{std}(R)}.
$$

分母为零需另处理。**算优势决定本轮怎么学，算方差决定下次挑谁。**

### 2. 方差究竟在测什么？

对每道题计算组内方差，再在本批题目之间做 min–max 缩放（式 3–4）：

$$
V_p=\frac{1}{G}\sum_{i=1}^{G}(R_i-\bar R)^2,\qquad
P^{\mathrm{var}}(p)=\frac{V_p-V_{\min}}{V_{\max}-V_{\min}}.
$$

若奖励是 0/1，记 $\hat p$ 为本组成功比例。因为 $R_i^2=R_i$，上式恰好给出 $V_p=\hat p(1-\hat p)$。一半成功、一半失败时最高；全对与全错无法由方差区分。

::: info 交互推导 · 二值奖励示例，非论文实验
<label for="cgpo-wins">拖动一组 16 张中的合格数：<strong>{{ wins }} / 16</strong></label>
<input id="cgpo-wins" v-model.number="wins" type="range" min="0" max="16" step="1" style="display:block;width:100%;margin:14px 0;accent-color:var(--vp-c-brand-1)" />
<div aria-hidden="true" style="display:flex;gap:4px"><span v-for="i in 16" :key="i" :style="{ flex: 1, height: '10px', borderRadius: '2px', background: i <= wins ? 'var(--vp-c-brand-1)' : 'var(--vp-c-divider)' }"></span></div>
<p aria-live="polite">经验成功率 <strong>{{ rate * 100 }}%</strong> · 组内方差 <strong>{{ variance.toFixed(4) }}</strong></p>
<p v-if="wins === 0">全错：没有正例，不能当成已掌握。</p>
<p v-else-if="wins === 16">全对：这次可以考虑暂停，但仍需留出复查机会。</p>
<p v-else-if="wins === 8">方差达到最大值。是否学得最多，仍要看更新后的独立表现。</p>
<p v-else>与 {{ 16 - wins }}/16 的方差相同；稳定程度相似，掌握程度不同。</p>
:::

**连续奖励反例（推导）：** 一组分数为 0.79、0.81 各半，另一组为 0.10、0.99 各半。按 0.8 判定，两组都是 50% 合格，方差却分别是 0.0001 和 0.198025。反过来，0.1/0.2 与 0.85/0.95 各半的方差一样，前者全错，后者全对。因此 EXP54 的「合格率」与 CGPO 的「连续方差」不能互换。

**再看相对性：** 如果本批方差是 0、0.04、0.20，中间题得 0.20；若最大值变成 0.08，同一道题就得 0.50。模型没变，只是同批对手变了。若所有方差相同，论文式 4 分母为零，公开实现另有回退。

### 3. 记住最近表现，也让久未入选的题回来

式 5 对抽到的题使用最近三条提议值的平均，避免一次低方差就导致长期冷落；对未抽到的题，把列表值增加 $1/N$，其中 $N$ 是题库大小。探索补偿很重要：从前全错的题，也可能因其他题学会了相关技能而变得值得重试。代码的增加量并非原式，见第三遍的代码核对。

### 4. 为什么还需要类别校准？

同样低方差，可能是一类题早已掌握，也可能是一类题一直不会。作者额外看类别平均奖励 $r_i$，让低分的类别有更多机会。设有 $c$ 类、各 $r_i>0$，式 6–8 为：

$$
v_i=\frac{1/r_i}{\sum_j 1/r_j},\qquad
\max_{q\in\Delta}\left[\sum_i\log q_i-\lambda\,D_{\mathrm{KL}}(v\Vert q)\right].
$$

展开 KL，去掉与 $q$ 无关的常数，得到 $\sum_i(1+\lambda v_i)\log q_i$。约束 $\sum_i q_i=1$，拉格朗日一阶条件给出 $q_i\propto1+\lambda v_i$，因此：

$$
q_i=\frac{1+\lambda v_i}{c+\lambda}=\frac{c}{c+\lambda}\frac1c+\frac{\lambda}{c+\lambda}v_i,\qquad w_i=1+\lambda v_i.
$$

即在均匀分配和低分倾斜间折中。实际乘到 Prompt 上的是 $w_i$，并非 $q_i$。候选类别的原始占比和接受率上限都会影响最终分布，不能把 $q_i$ 当作实际采到的类别比例。这里的 KL 约束的是**类别分配**，不是模型权重。

## 哪些实验能回答我们的疑问？

原文 §4.1、附录 §7–8：SD3.5-Medium，Flow-GRPO，部分实验用 Fast；8 × H100，LoRA r=32、α=64，训练 10 步、评测 40 步，分辨率 256，噪声 0.8，KL 系数 0.004（Fast 为 0.04）。每批 48 道题 × 每题 24 张 = 1,152 张；主实验使用 GenEval 训练数据与奖励。

### 证据一：不换模型，只换选题，分数涨多少？

| Table 4 · 累加组件 | GenEval | 相对上行（百分点） | 相对基线（百分点） |
|---|---:|---:|---:|
| Flow-GRPO | 94.42% | — | — |
| ＋概率采样 | 95.15% | +0.73 | +0.73 |
| ＋探索补偿 | 95.74% | +0.59 | +1.32 |
| ＋类别校准 | **96.10%** | +0.36 | +1.68 |

相邻增量由表中数值相减。累加消融不能分离组件间的交互。

读表 1 时用作者复现的 Flow-GRPO 作对照，不要把 SD3.5-M 的 0.63 → 0.96 全归给课程。最大分项变化是属性绑定 0.82 → 0.89；计数、颜色、位置各涨 0.01，单物体和双物体不变。表 1 的 0.94 → 0.96 是四舍五入后的值。

![图 4：SD3.5-M、Flow-GRPO 和 CGPO 在 GenEval 上的样例对比](./assets/cgpo/fig4.png)

[图 4，PDF 第 8 页](https://arxiv.org/pdf/2605.17807v1#page=8)。看第四列 “three computer keyboards”：前两行只有两把键盘，CGPO 样例有三把。可视化展示了差异，不是成功率估计。

在训练分布之外，表 2 的 T2I-CompBench++ 七项中六项高于 Flow-GRPO，例如 Numeracy 0.6664 → 0.6955；Shape 反而从 0.6235 降到 0.6170。表 3 的 DPG Bench 总分 85.4 → 85.5，Global 和 Relation 略降。没有误差条，不宜据此声称普遍显著提升。

### 证据二：“两倍快”省掉的是什么？

![图 3：GenEval 分数随训练 GPU 小时变化，橙色为 Flow-GRPO，蓝色为 CGPO](./assets/cgpo/fig3.png)

[图 3，PDF 第 6 页](https://arxiv.org/pdf/2605.17807v1#page=6)。横轴是 GPU 小时，纵轴是 GenEval，注意参照虚线 0.944 和纵轴断点。

正文 §4.2 报告：以 Flow-GRPO 的峰值 0.944 为目标，CGPO 约用 160 GPU·h 达到，作者称约 2×。图中基线约在 310 GPU·h 到该水平。蓝线在约 155 GPU·h 的实测点仍略低于目标、约 194 时已超过，故 160 应按作者报告理解，不能从图精确读出。

::: warning 这是达到指定分数所需的算力，不是吞吐翻倍
两者都按每题 24 张生成。约 80 GPU·h 时橙线还领先。换一个目标分数，倍率也会变。文中没有给出到达该阈值时的累计出图数，以及生成、打分、反传各自的耗时。
:::

### 证据三：课程真的会自动变难吗？

![图 5：不同计数难度下，高概率 Prompt 的数量随训练步数变化](./assets/cgpo/fig5.png)

[图 5，PDF 第 8 页](https://arxiv.org/pdf/2605.17807v1#page=8)。作者只看 Counting：3–4（绿）、6–7（蓝）、9–10（红）个物体分成三档，每档 160 条。

纵轴是**列表值超过 0.7 的 Prompt 个数**，不是实际抽样次数、正确率或学习增益。早期绿线领先，中段蓝线一度领先，后期红线领先。纵轴从 75 开始，三组都还有大量高概率题。图支持偏好发生移动，不支持所有能力都按难度单调进阶。

### 证据四：作者直接验证过方差吗？

![表 6：按奖励方差、优势幅度和多指标筛选子集后的 GenEval 对比](./assets/cgpo/tab6.png)

[表 6，PDF 第 13 页](https://arxiv.org/pdf/2605.17807v1#page=13)。有比较，但不是逐题因果验证。附录 §8.2 先用不同指标筛出子集，再各自训练 Flow-GRPO。整体分数：奖励方差 0.83、优势幅度 0.80、多指标 0.82；属性绑定则是多指标 0.65 略高于方差 0.63。**这不是表 4 的在线消融，不能拿 0.83 与 0.961 直接比较。**

表 5 的 GenEval、OCR、PickScore 是三次独立训练，不是一轮同时优化三个奖励。表 7 中 $\lambda=5,8,10,12,15$ 分别得到 0.95、0.94、0.96、0.94、0.94。10 是本次扫描的最高点，并非可直接移植的常数。

## 证据账本 · 哪一步还是假设？

| 主张 | 证据 | 强度 | 注意事项与待验证项 |
|---|---|---|---|
| 改采样能提高 GenEval | 表 4 同框架逐项增加，94.42 → 96.10 | 较强 | 限论文设置，待看多种子波动 |
| 训练重点随能力迁移 | 图 5 计数任务各档的高概率题数 | 有限 | 只看一类，待看实际入选次数与分层成功率 |
| 高方差题每多练一次就更有用 | 表 6 仅比较用不同代理筛出的训练集 | 不足 | 缺少固定策略与更新预算下的独立评测增量 |
| 约 2× 效率 | 图 3、§4.2 到 0.944 的 GPU·h | 有条件 | 依赖阈值与读点，待看多阈值与累计出图量 |
| 能持续创造可学习的新题 | 方法只有已有题目的概率表 | 未研究 | 不是本文主张，固定题库饱和后的供给仍待解决 |

## 第三遍 · 不看公式，能否重建采样器？

最小复现需要题库、题目到类别的映射、每题历史接受率和每类倍率。下面是论文逻辑的重建，并非作者代码原样摘录。

```text
初始化：每题的 P = 1，每类的 w = 1
重复：
    随机提出候选题 p，按 min(1, P[p] × w[类别]) 接受
    拒绝就换题；文本阶段凑齐一批
    每题完整生成 G 张，用同批奖励更新策略
    对每题求组内方差，在本批内做 min–max 归一化
    入选题：平滑最近三次提议值；未入选题：逐步恢复概率
    按类别奖励的倒数更新倍率，供下轮使用
```

### 公开代码核对：先别照抄式 5

静态阅读 [PRIS-CV/CGPO @ c9133d6](https://github.com/PRIS-CV/CGPO/tree/c9133d676069682db4119e7fd6334b373064a926)。以下代码细节不代表论文当时的确切运行配置，未启动训练。

| 环节 | 论文 | 公开代码中看到的差异 |
|---|---|---|
| 未抽中题的恢复 | 式 5 加 $1/N$ | [Fast L961–1003](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/scripts/train_sd3_fast_cgpo.py#L961-L1003) 加 $M/N$，$M$ 为本次不同题的数量，封顶 1。所有题都记历史，当前值与前两次记录平滑。 |
| 方差与极差 | 分母 $G$；min–max | [统计器](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/flow_grpo/stat_tracking_cur_type.py#L30-L62) 使用 `ddof=1`；[Fast 脚本](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/scripts/train_sd3_fast_cgpo.py#L932-L946) 方差截到 0.6，极差为零时取 0.5，基础提议下限 0.1。等组长且不触发截断时，分母的常数差在 min–max 中抵消。 |
| 类别均值 | 批内类别平均奖励 | [Fast L871–921](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/scripts/train_sd3_fast_cgpo.py#L871-L921) 逐题与之前的值两两平均，并非等权均值；只对正分求倒数，非正分沿用旧倍率，新旧倍率各占一半。 |
| 优势与参数 | 组内标准差；附录分辨率 256、普通版 KL 0.004 | [geneval_sd3](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/config/grpo.py#L78-L114) 写的是 `global_std=True`、512、`beta=0.04`，且按 32 卡推算批数。[Fast 配置](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/config/grpo.py#L158-L201) 按 8 卡。不要混用。 |
| 启动与同步 | 8 卡 | [启动脚本](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/scripts/single_node/cgpo.sh) 指向 `train_sd3_cur.py`，快照里实际是 `train_sd3_cgpo.py` 和 `train_sd3_fast_cgpo.py`。Fast 的概率更新在 local main 分支；复现前应核对各 rank 分布是否同步。普通脚本的更新段未见同样的类别倍率。 |

**数据核对：** 对仓库 [GenEval 训练文件](https://github.com/PRIS-CV/CGPO/blob/c9133d676069682db4119e7fd6334b373064a926/dataset/geneval/train_metadata.jsonl) 的静态计数为 50,000 行、33,199 种不同的 Prompt 文本。其中标为 counting 的 14,706 行只有 160 种文本，目标计数为 2、3、4。图 5 的 6–7、9–10 档不能从这个默认文件直接还原；需要确认作者的可视化专用数据与生成脚本。不能由此断定论文报告错误。

**批判性评价：** 最值得借鉴的是用已有 Rollout 更新下一批的抽题机会，无须为全库专门跑一次模型。最容易误读的是将不稳定当成可学习：随机评分噪声也会产生高方差；相同方差的稳定高分和稳定低分也应得到不同处理。类别校准能改善类别曝光，却不能识别每个低方差样本属于哪一种。

## 回到 EXP54：历史来得及被复用吗？

以下为结合已有 [EXP54 日志](/projects/sefi-5b-art-rl-eval) 的分析与推断，不是 CGPO 的实验结果。

EXP54 前、中、后各 80 组，动态过滤后保留 55、29、14 组。CGPO 试图让饱和组下次少被抽到。但这里有个前提：**历史必须来得及被再次利用。**

| 第 21–30 轮的 80 次抽题 | 前 20 轮出现过 | 历史命中率 |
|---|---:|---:|
| 按完整 Prompt 匹配 | 6 / 80 | 7.5% |
| 按动作模板 ID 匹配 | 63 / 80 | 78.75% |

这不是新采样器的预计收益。它只说明，按动作共享历史有更多使用机会；同一个动作换了人数和景别之后，难度能否迁移仍需验证。

原版 240 次抽题里出现了 233 道不同的题。若保持原来的候选流，只靠精确题名的历史，遇到全新题时没有自己的方差可查。CGPO 的类别项仍能影响一部分候选，但默认概率为 1 且倍率不低于 1 时，首次提议会饱和为必收。**我们的[任务树](/ideas/tree-structured-adaptive-curriculum)要回答的，正是第一次看到子题时能否借用父节点的信息。**

成功率判断「掌握到什么程度」，连续方差提示「同题表现是否稳定」，历史时效决定「这次还信多少」。它们可以指导调度，但不能单独充当单位算力学习收益。本文没有解决 4 → 8 → 16 的序贯停止，也没有生成新的中间题。

沿着这个问题继续读：[SARA](https://arxiv.org/abs/2607.26253) 研究一组采到什么时候停；[图结构在线难度估计](https://arxiv.org/abs/2608.17941) 研究历史如何在关联题间复用。

## 附图 · 回到原始曲线和样例

![图 6：训练平均奖励上涨，组内奖励标准差的均值下降](./assets/cgpo/fig6.png)

[图 6，PDF 第 13 页](https://arxiv.org/pdf/2605.17807v1#page=13)。上：平均奖励。下：组内标准差的均值，不是方差。模型和抽题分布同时改变，不能仅凭这两条曲线判断固定题库是否学完。

::: details 图 7–8 · 更多属性绑定、空间和计数样例
从左到右为 SD3.5-M、Flow-GRPO、CGPO。

![图 7：属性绑定和空间关系样例](./assets/cgpo/fig7.jpeg)

![图 8：颜色和计数样例](./assets/cgpo/fig8.jpeg)
:::

原图与原表来自 Baoteng Li 等人的 [arXiv:2605.17807v1](https://arxiv.org/pdf/2605.17807v1)。中文解读、推导和代码核对不属于原文。
