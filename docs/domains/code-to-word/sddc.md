---
type: paper
tags: ['Diffusion', 'LLM', 'Planning', 'Fine-tuning']
status: reading
summary: '先要有一个 sketch，然后在这个 sketch 的基础上，再去精细描绘。'
---

# SDDC：先画出程序的 Sketch，再并行写代码

[Self-Decomposing Diffusion for Code Generation](https://arxiv.org/abs/2610.27600) · [PDF](https://arxiv.org/pdf/2610.27600) · Lize Shao 等，University of Virginia

> 先要有一个 sketch，然后在这个 sketch 的基础上，再去精细描绘。

读 SDDC 时，我们把 Contract 理解成一张草图。画街景时，先定好透视、道路走向、建筑和人物的位置，不同的人就可以同时去画车轮、窗户和衣服。**写程序时，哪些决定相当于画画时的透视和布局，值得在动笔之前先定下来？**

## 动机：每个位置都预测对了，程序为什么还会错？

先看一个我们讨论时用的例子。假设一个账户类里有两个待填的位置：

```python
def __init__(self, balance):
    self.[MASK] = balance

def withdraw(self, amount):
    self.[MASK] -= amount
```

叫 `balance` 可以，叫 `money` 也可以。两个函数共享账户状态，**选哪个名字并不重要，重要的是两处选同一个。**

AR 写到 `withdraw` 时，已经能看到 `__init__` 里的选择。Masked dLLM 则可以在一次前向计算中预测两个位置。虽然它有双向 Attention，但这次前向计算看到的仍是两个 `[MASK]`，并没有看到另一个位置在这一轮最终采到了什么。

假设两种正确写法各占一半。即使模型把每个位置的边缘概率都预测得完全正确，分别独立采样仍然会得到：

| 定义处 | 使用处 | 目标联合概率 | 从两个边缘分布独立采样 |
|---|---|---:|---:|
| `balance` | `balance` | 50% | 25% |
| `balance` | `money` | 0% | 25% |
| `money` | `balance` | 0% | 25% |
| `money` | `money` | 50% | 25% |

一半概率会拼出一个不一致的程序。这个 50% 来自示例中的假设，不是论文测得的错误率。

**双向 Attention 不等于联合采样。** 如果先确定定义处，再让使用处看到这个决定，就能避免例子中的冲突。但如果每次都只确定一个位置，dLLM 的并行优势又从何而来？

### 并行采样的误差来自哪里？

[原文 §3–4，式 (2)–(3)](https://arxiv.org/html/2610.27600v1#S4) 把这个直觉写成了一个分布误差。记当前已知的指令和已确定的 token 为 $\eta$，在采样前选定本轮要一起确定的位置集合 $Q$。即使边缘分布完全准确，也有：

$$
D_{\mathrm{KL}}\!\left(
 p_*(X^Q\mid\eta)\;\middle\|\;
 \prod_{i\in Q}p_*(X^i\mid\eta)
\right)
=\operatorname{TC}_*(X^Q\mid\eta).
$$

右边是总相关性（Total Correlation）。只有两个位置时，它就是给定当前上下文后的互信息。只有这些位置在当前条件下相互独立，右边才为零。上例中，如果上下文已经明确字段叫 `balance`，两处就不必分别猜一次名字了。

再把程序分成多个单元，用 $Q_k$ 表示本轮位置中属于第 $k$ 个单元的部分。换成模型实际预测的边缘分布后，作者在 Proposition 1 中把总误差拆成三项：

$$
\begin{aligned}
&D_{\mathrm{KL}}\!\left(p_*(X^Q\mid\eta)\;\middle\|\;\prod_{i\in Q}p_{\theta,i}(X^i\mid\eta)\right)\\
&=\underbrace{\operatorname{TC}_*((X^{Q_k})_k\mid\eta)}_{R_1}
+\underbrace{\sum_k\operatorname{TC}_*(X^{Q_k}\mid\eta)}_{R_2}\\
&\quad+\underbrace{\sum_{i\in Q}D_{\mathrm{KL}}\!\left(p_*(X^i\mid\eta)\,\|\,p_{\theta,i}(X^i\mid\eta)\right)}_{R_3}.
\end{aligned}
$$

| 误差 | 用账户例子理解 | SDDC 怎么处理 |
|---|---|---|
| $R_1$：模块之间的依赖 | 构造函数和取款函数必须用同一个字段 | 先生成 Contract，约定各模块定义和使用的名字 |
| $R_2$：模块内部的依赖 | 取款条件和余额更新逻辑必须配合 | 每个模块先推进一个位置，额外位置达到置信度阈值才一起确定 |
| $R_3$：边缘分布预测不准 | 模型不清楚当前模块的职责，或不了解其他模块写到了哪里 | 固定模块 Header，并允许各模块看到彼此的部分实现 |

这个分解解释了作者为什么这样设计方法。它针对的是独立采样的分布误差，不是对实际解码器的程序错误率保证。**先画 Sketch 的作用，是把一部分原本要在并行生成中互相协调的决定，提前变成共同的已知条件。**

## 方法：沿着原图走一遍数独求解器

![论文图 2：数独求解器从生成 Contract、分配 Canvas、联合去噪到拼装程序的四步](./assets/sddc/fig-2.png)

*原论文 Figure 2，PDF 第 2 页。作者根据模型在 KodCode 留出任务上的输出删改。按左上 → 右上 → 右下 → 左下阅读。*

[原文 §5](https://arxiv.org/html/2610.27600v1#S5) 的四步里，真正需要模型生成的有两步：**先用扩散生成 Contract，再用扩散并行生成实现。** 中间分配空间，最后拼装程序。

### ① Contract：先决定分几个模块、彼此怎么引用

给定自然语言题目，模型从一段全 `[MASK]` 的序列开始，对整份 Contract 做双向去噪。图中紫色的第二条是：

```text
13 B2 function | def solve | use is_valid,solve
```

| 字段 | 图里具体是什么意思？ |
|---|---|
| `13` | 分配 13 个预算单位，不是 13 个 token，也不是精确的代码长度 |
| `B2` | 第 2 个程序单元 |
| `function` | 结构角色是函数 |
| `def solve` | 这个单元定义 `solve` |
| `use is_valid,solve` | 它调用 `is_valid`，还会递归调用自己 |

这张 Sketch 已经给三个模块约好了名字，但没写出递归搜索的控制流，甚至没有规定两个辅助函数是否嵌套在外层函数中。**Contract 主要规划跨模块的标识符依赖，并没有预先画完模块内部的逻辑。**

### ② Canvas：不同函数长短不一，怎么同时开写？

每个单元分配一段自己的生成区域，叫 Canvas。预算为 $b_k$，分配容量为 $\ell_k=\lambda b_k$。开头固定一个去掉预算字段的 Header，剩余位置全部填 `[MASK]`。

```text
B1  [固定 Header：sudoku_solver …] [MASK] [MASK] …
B2  [固定 Header：solve …]         [MASK] [MASK] [MASK] …
B3  [固定 Header：is_valid …]      [MASK] [MASK] [MASK] [MASK] …
```

Header 告诉模型这段空间负责实现谁。容量可以比实际代码长，用不完的部分由 `[PAD]` 填满。这样不用等第一个函数写完，才知道第二个函数从哪里开始。

### ③ Coupled Decoding：并行写，但不隔离

模型把题目与生成的 Contract 编码一次。每个 Canvas 都能看到这份共享上下文，也能看到所有 Canvas 当前的部分实现。这里的并行不是分别发出几个互不可见的请求。

根据论文 Algorithm 1，每轮对每个尚未完成的 Canvas：

1. 在每个被遮住的位置采一个候选 token，先确定其中候选概率最高的那个位置。
2. 对其余位置，如果最大预测概率达到阈值，就额外确定该位置概率最高的 token。
3. 若已确定 `[PAD]`，将其后仍被遮住的位置补成 `[PAD]`。没有 `[MASK]` 的 Canvas 不再更新，其余继续。

这里有两层并行性：**多个模块在同一轮各自向前推进；同一模块内，置信度足够高的额外位置也可以一起确定。**

### ④ Assembly：为什么最后一句写在第三块里？

再看图 2 右下角橙色区域高亮的 `return solve(board)`。它由第三个 Canvas 写出，却属于最外层的 `sudoku_solver`，不是 `is_valid` 的返回语句。

这正是整张图最值得看的地方：三个单元协调好了辅助函数的嵌套和最后一行的缩进，而 Contract 并没有事先写明这些决定。最后只需去掉 Header 和 Padding，按顺序拼接各段代码。

这也解释了为什么先规划之后还需要联合去噪：**Contract 解决一部分依赖，剩下的决定仍然需要各模块在实现过程中互相参照。**

## 训练：Contract 是不是要提前离线构建？

是的。[原文 §6](https://arxiv.org/html/2610.27600v1#S6) 里，作者从已有的指令和参考代码 $(C,X)$ 中离线提取参考 Contract $Z^\star$，不需要另一个大模型逐条写规划。

```text
参考代码 X
  → AST 按定义边界切分：类头与构造函数、方法、顶层函数
  → 名称分析：每段定义哪些名字、绑定前读取哪些名字
  → 根据语法类别确定角色，根据代码和 Header 长度分配预算
  → 参考 Contract Z*
```

默认每段是一个单元；部分精选数据还会按标注合并相邻片段。静态分析器只负责构造训练目标，推理时模型手里只有题目。

### 推理分两步，训练是同一条数据的两个视图

| | Contract View：学画 Sketch | Unit View：学填细节 |
|---|---|---|
| 已知条件 | 指令 $C$ | 指令 $C$、参考 Contract $Z^\star$、固定 Header |
| 随机遮住什么 | Contract 序列，包括补齐位置 | 各 Canvas 中的代码和 Padding，Header 不遮、不计损失 |
| 学习目标 | 恢复 Contract，学会分几个单元、每段做什么 | 同时恢复各单元实现，学会何时停止填充 |

两个视图共享同一套参数。两项主要损失都是重加权的 masked-token 交叉熵；另外还在因果上下文中的 Contract token 上计算辅助的 next-token loss：

$$
\mathcal L=\mathbb E_{(C,X)}\left[
\mathcal L_{\mathrm{con}}+\mathcal L_{\mathrm{unit}}+\mathcal L_{\mathrm{ctx}}
\right].
$$

有辅助 AR 损失，不代表推理时需要 AR Planner。标准推理的两次生成都使用扩散。真正的训练与推理差异在于：训练实现时给的是参考草图 $Z^\star$，推理时给的是模型自己画的 $\hat Z$。如果草图漏了函数或预算不足，后面的实现还能修正多少？这是我们读实验时要追问的问题。

## 两张结果图：加速是和谁比？

![论文图 1：Dream-Coder 7B 在三个程序级基准上的准确率和单题延迟](./assets/sddc/fig-1.png)

*原论文 Figure 1，PDF 第 1 页。左侧是准确率，右侧是单题延迟。ClassEval 和 ClassEval-Pro 左图用的是测试通过率，不是整个类全部通过的比例。*

看 KodCode 一行就能分清参照系：[Table 1](https://arxiv.org/html/2610.27600v1#S7.T1) 中，Dream-Coder 7B 的 Vanilla、Diffusion SFT 和 SDDC 单题延迟分别为 61.9、9.7 和 7.6 秒。图上 **8.2× 是 61.9 秒相对于 7.6 秒，不是相对 AR，也不是相对普通 Diffusion SFT。**

![论文图 3：两个骨干模型在 KodCode 上不同解码配置的延迟与 pass@1](./assets/sddc/fig-3.png)

*原论文 Figure 3，PDF 第 6 页。横轴是单题延迟（对数尺度），纵轴是 pass@1，越靠左上越好。蓝色星号为 SDDC 默认配置。*

图 3 把不同解码配置放在一起，便于判断加速是否只是少跑几轮换来的。它比较的是通用代码任务上的扩散模型配置，不能替我们回答多物体场景中能否胜过并行 AR。

## 回到 Diffusion World Coder：世界的 Sketch 里应该画什么？

以下是我们的研究设想，不是 SDDC 的论文结论。

想象一个球沿斜坡滚下，撞倒第一块多米诺骨牌。斜坡、球和骨牌的代码都能运行，名字也完全一致，但球的轨迹可能根本不经过第一块骨牌。**程序里的引用关系都对了，世界里的交互关系仍然可能是错的。**

这给了我们一个比「把 Function 换成 Object」更具体的问题：哪些空间和时间上的共同决定，值得在并行生成物体代码之前先约定？

| SDDC 的做法 | 我们可以追问什么？ |
|---|---|
| 静态分析参考代码，提取标识符依赖 | 能否再离线执行模拟，从物体状态和碰撞事件中提取交互监督？ |
| Contract 约定模块定义和使用的名字 | World Sketch 是否需要约定斜坡出口、球的运动方向、第一次接触的位置或时间范围？ |
| 各 Canvas 联合生成剩余实现 | 哪些物体可以各自生成，哪些物体必须一起协调？ |
| 生成结束后拼装程序 | 如果球没有撞到骨牌，能否定位相关代码，保留正确物体，只对冲突区域重新去噪？ |

我们最初的直觉是先画全局 Sketch，再画物体之间的关系，必要时继续画物体内部的结构。这里还有一个约束：如果 Sketch 必须提前预测每一帧的轨迹，规划本身可能已经接近完成整个任务。

**什么样的 Sketch，能够以最小的规划成本，最大程度地降低后续生成过程中的依赖？**
