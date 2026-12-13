---
type: paper
tags: ['T2I', 'Diffusion', 'RL', 'GRPO', 'Data-centric', 'Efficiency']
status: reading
group: '第一梯队 · 优先精读'
summary: '利用训练过程中自然产生的组内 Reward 方差，动态识别当前值得学习的 Prompt，并提高它们后续被采样的概率。'
models: ['CGPO', 'Flow-GRPO', 'SD3.5-Medium']
---

# 01 · CGPO：模型现在最值得学哪些题？

[Curriculum Group Policy Optimization: Adaptive Sampling for Unleashing the Potential of Text-to-Image Generation](https://arxiv.org/pdf/2605.17807v1) · CVPR 2026

## 动机

CGPO 的动机很简单：**RL 训练过程中，均匀随机采样会把大量算力花在当前学习价值很低的题上。**

对于当前模型而言：

- **太简单的题**：已经学会了，继续训练的收益很低。
- **太难的题**：怎么生成都不对，缺乏有效的学习信号。
- **难度适中的题**：有时做对、有时做错，最有可能提供有效的学习信号。

随着模型能力提升，难度适中的题也在不断变化。同一道题，训练早期可能完全做不对，中期偶尔能做对，后期就能稳定做对。所以，提前离线划分好的难度很难一直适用。

怎么知道一道题现在值不值得学？同一个 Prompt 会生成一组图片。如果有的图得分高、有的图得分低，说明模型可能已经学会了一部分，但还不稳定。

作者的核心想法是：**利用训练过程中自然产生的组内 Reward 方差，动态识别当前值得学习的 Prompt，并提高它们后续被采样的概率。**

## Key Insight：为什么优先学时对时错的题？

CGPO 借用了教育学中「最近发展区」（Zone of Proximal Development，ZPD）的直觉：模型最值得学习的，可能是那些**已经部分掌握、但还不能稳定完成的任务**。

对于二值奖励，成功率为 50% 时，Reward 方差最大。但我们真正关心的是：**奖励的波动，和模型更新时的梯度有什么关系？**

### PCL 的推导：从策略梯度到奖励方差

这部分来自 CGPO 引用的 [Prompt Curriculum Learning for Efficient LLM Post-Training（PCL），附录 D，式 11–17](https://arxiv.org/html/2510.01135v1#A4)。

固定一道题 $x$，从当前策略采样回答 $y\sim\pi_\theta(\cdot\mid x)$。答对得 1，答错得 0。记成功率为 $p=\mathbb E[R\mid x]$。PCL 在这里用的是**减去均值、不除以标准差**的优势 $A=R-p$。

**第一步：把策略梯度拆成两项。** 记 $g(y)=\nabla_\theta\log\pi_\theta(y\mid x)$，则这道题的期望奖励 $J_x(\theta)$ 对应的策略梯度为：

$$
\nabla_\theta J_x(\theta)=\mathbb E_y[A\,g(y)].
$$

先用 Jensen 不等式，再用 Cauchy–Schwarz 不等式：

$$
\begin{aligned}
\|\nabla_\theta J_x(\theta)\|_2
&=\|\mathbb E_y[A\,g(y)]\|_2 \\
&\leq \mathbb E_y[|A|\,\|g(y)\|_2] \\
&\leq \sqrt{\mathbb E_y[A^2]}\;\sqrt{\mathbb E_y[\|g(y)\|_2^2]}.
\end{aligned}
$$

第一项衡量奖励相对均值的波动，第二项衡量回答的对数概率对模型参数有多敏感。先看第一项。

**第二步：分别算答对和答错时的优势。**

| 结果 | 概率 | 奖励 $R$ | 优势 $A=R-p$ |
|---|---:|---:|---:|
| 答对 | $p$ | $1$ | $1-p$ |
| 答错 | $1-p$ | $0$ | $-p$ |

所以：

$$
\begin{aligned}
\mathbb E_y[A^2]
&=p(1-p)^2+(1-p)p^2 \\
&=p(1-p) \\
&=\frac14-\left(p-\frac12\right)^2.
\end{aligned}
$$

这恰好就是二值奖励的方差。代回去：

$$
\|\nabla_\theta J_x(\theta)\|_2
\leq \underbrace{\sqrt{p(1-p)}}_{\text{奖励标准差}}\;\sqrt{\mathbb E_y[\|g(y)\|_2^2]}.
$$

**这段推导能说明什么？** 当 $p$ 接近 0 或 1 时，奖励这一项接近 0；当 $p=0.5$ 时，它达到最大值。但第二项也会随题目变化，而且不同回答的梯度方向可能相互抵消。**最大的是梯度上界中的奖励项，不一定是实际梯度，更不等于学完这道题的收益最大。**

[PCL §3.2，图 4–5](https://arxiv.org/html/2510.01135v1#S3.SS2) 还做了实验：在其数学推理设置下，优先选择估计成功率接近 50% 的题，观测到了更大的梯度范数和更高的测试准确率。这是实验结果，和上面的数学上界要分开看。

### 回到 CGPO：课程为什么会自动变难？

同一道题，模型最初几乎全错，后来有时做对、有时做错，最后几乎全对。对应的二值奖励方差就会**先升高，再降低**。这时，原来更难的题可能刚好进入时对时错的阶段。

CGPO 直接复用同一 Prompt 下多张图片的得分，优先抽取组内方差较高的题。这样，训练重点就有机会随着模型能力提升向更难的题移动，不需要预先规定何时从 Easy 切换到 Hard。见 [CGPO 图 1(b)](https://arxiv.org/html/2605.17807v1#S1.F1)。

这里有个适用范围：$\operatorname{Var}(R)=p(1-p)$ 依赖二值奖励。换成连续图像评分，方差大只能直接说明同题得分不稳定。把它当作学习价值的代理，是 CGPO 的假设。

## 方法 §3.1：Adaptive Sampling（自适应采样） {#adaptive-sampling}

知道哪些题值得学之后，怎么让模型多练这些题？CGPO 为每条 Prompt 维护一个动态更新的接受概率。**同一批 Reward 用两次：一次算 Advantage，决定本轮怎么更新模型；一次算方差，决定下一轮更可能抽到哪些题。**

![CGPO 图 2：概率采样、策略更新、计算采样概率、更新概率表](./assets/cgpo/fig2.jpeg)

[原论文图 2，PDF 第 4 页](https://arxiv.org/pdf/2605.17807v1#page=4)。从左上角顺时针读。先看右下角的 Sampling Probability 分支，类别校准（Category Calibration）留到 §3.2。

### 1. Probability Sampling：先抽题，再决定是否接受

假设训练集有 $N$ 条 Prompt。论文式（1）用一张表记录每道题 $p_i$ 和它的基础接受概率 $P_i^{\mathrm{list}}$：

$$
L_{\mathrm{probability}}=\big[(p_1,P_1^{\mathrm{list}}),\ldots,(p_N,P_N^{\mathrm{list}})\big].
$$

初始化时，所有题的接受概率都是 1。**这些数不需要加起来等于 1**，因为它们表示的是「随机抽到这道候选题后，有多大概率接受它」，而不是「从整个题库抽到这道题的概率」。

先忽略类别倍率，拒绝采样（Rejection Sampling）的逻辑就是：

```python
batch = []
while len(batch) < batch_size:
    prompt = random.choice(dataset)
    if random.random() < probability[prompt]:
        batch.append(prompt)
```

如果拒绝，就换一道候选题，直到填满 Batch。这个判断发生在**生成图片之前**，拒绝一道题不需要先为它出图。

### 2. Policy Update：正常进行 GRPO 更新

每道入选的题生成 $G$ 张图片，组成一个 Group。记第 $i$ 张图的得分为 $R_i$，这组得分的均值和标准差分别为 $\bar R_p$ 和 $\sigma_p$。按论文式（2）计算组内优势：

$$
\hat A_i=\frac{R_i-\bar R_p}{\sigma_p}.
$$

接下来照常使用 GRPO Loss 更新模型。CGPO 的改动主要在选题，不在 Loss。

### 3. Probability Calculation：Group 内算方差，Batch 内做归一化

以论文的训练配置为例，一个 Batch 里有 48 个 Prompt，每个 Prompt 生成 24 张图。

```text
Reward          [48, 24]   每行对应一道题，每列对应一张图
                   ↓       Group 内：对每行的 24 个分数求方差
Variance        [48]       每道题只剩一个方差值
                   ↓       Batch 内：对 48 个方差做 Min-Max 归一化
Proposal        [48]       每道题得到一个新的提议概率
```

**第一步，在 Group 内计算方差**（式 3）。比较的是同一道题生成的 24 张图，看看模型在这道题上表现得稳不稳定：

$$
V_p=\frac{1}{G}\sum_{i=1}^{G}(R_i-\bar R_p)^2.
$$

**第二步，在 Batch 内做 Min-Max Normalization**（式 4）。此时每个 Group 只剩下一个标量，最大值和最小值要从当前 Batch 的 48 个方差中取：

$$
P^{\mathrm{var}}(p)=\frac{V_p-\min(V)}{\max(V)-\min(V)}.
$$

用 5 道题举例（示意数据）：

| Prompt | 组内 Reward 方差 | 批内归一化后的提议概率 |
|---|---:|---:|
| A | 0.01 | 0.00 |
| B | 0.06 | 0.25 |
| C | 0.11 | 0.50 |
| D | 0.16 | 0.75 |
| E | 0.21 | 1.00 |

这里有一个值得思考的问题：**同一道题的方差没有变化，仅仅因为同批的其他题变了，它的提议概率就可能不同。** 这种相对比较是否合理？

### 4. Probability Update：历史平滑与探索补偿

为什么不直接把刚算出的提议概率写回去？因为一次采样有偶然性，而模型的能力也在变化。

- **本轮选中的题，做历史平滑（Historical Smoothing）。** 这次碰巧全部做对，不代表已经稳定掌握。取最近三次提议概率的平均，避免一次结果就让概率骤降。
- **本轮没选中的题，做探索补偿（Exploration Balance）。** 一道难题在训练早期可能次次都错，方差为零。如果以后再也不抽它，模型从其他题学到相关能力后，就没有机会回来重试。论文给未入选的题每轮增加 $1/N$ 的接受概率。

记本轮入选的 Prompt 集合为 $S_b$，两条规则合起来就是论文式（5）：

$$
P^{\mathrm{list}\prime}(p)=
\begin{cases}
\displaystyle\frac{1}{3}\sum_{k=t-2}^{t}P_k^{\mathrm{var}}(p), & p\in S_b,\\[8pt]
\displaystyle P^{\mathrm{list}}(p)+\frac{1}{N}, & p\notin S_b.
\end{cases}
$$

更新后的概率表用于下一轮选题。**CGPO 调整的是每道题以后被选中的机会，不是这道题本轮生成多少张图。**

## 方法 §3.2：Category Calibration（类别校准） {#category-calibration}

只看方差有个问题：计数题次次做对，位置题次次做错，两者的方差都很小。前者已经学会了，后者却是模型的短板。

所以作者又看了一眼每个类别的平均 Reward。**哪个类别的平均分越低，就给这个类别的题越大的采样倍率。**

具体只需要三步：

1. 对每个类别的平均奖励 $r_i$ 取倒数，再归一化：$v_i=\frac{1/r_i}{\sum_j 1/r_j}$。
2. 算出类别倍率：$w_i=1+\lambda v_i$。其中 $\lambda$ 控制补偿力度。
3. 对属于类别 $i$ 的题 $p$，把倍率乘到上一节的基础接受概率上：$P^{\mathrm{sampling}}(p)=w_i P^{\mathrm{list}}(p)$。乘积达到或超过 1 时，候选题直接接受。

## 从 CGPO 看 RL Data Scheduling：有限的算力该花在哪里？ {#rl-data-scheduling}

跳出具体公式，CGPO 其实在解决两个层次的强化学习数据调度问题。

### 1. 样本级别：Learnability（可学习性）

**当前模型最值得学习哪些题？**

同一道题的 Reward 方差越大，CGPO 就越优先采样。随着模型能力变化，原来太难的题可能变得值得练，原来值得练的题也可能已经学会了。

### 2. 任务级别：Task Balancing（任务平衡）

**不同能力之间，应该如何分配训练资源？**

同一类题的 Reward 均值越低，CGPO 就越多给它一些采样机会。这样可以把一部分算力留给模型的薄弱能力，避免某些任务长期得不到充分训练。

::: tip 更值得记住的两个问题
- **学习效率**：有限的算力应该花在哪些样本上？
- **能力均衡**：有限的算力应该在不同任务之间如何分配？
:::

我觉得，这两个问题本身的研究价值，可能比 CGPO 提出的具体解决方案更大。
