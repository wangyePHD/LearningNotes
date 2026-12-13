---
type: paper
tags: ['T2I', 'Diffusion', 'RL', 'GRPO', 'Data-centric', 'Efficiency']
status: reading
group: '算法篇'
summary: '利用训练过程中自然产生的组内 Reward 方差，动态识别当前值得学习的 Prompt，并提高它们后续被采样的概率。'
models: ['CGPO', 'Flow-GRPO', 'SD3.5-Medium']
---

# CGPO：模型现在最值得学哪些题？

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
