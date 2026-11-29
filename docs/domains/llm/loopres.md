---
type: paper
tags: ['LLM', 'Reasoning']
status: reading
summary: '在模型参数量基本不变的情况下，如何有效地将额外的计算量转化为推理能力？'
models: ['LoopRes']
---

<script setup>
import { withBase } from 'vitepress'
</script>

# LoopRes 论文学习笔记（01–03）

**论文：** Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals\
**论文链接：** <https://arxiv.org/abs/2611.31094>\
**代码：** <https://github.com/NUS-HPC-AI-Lab/LoopRes>

> 研究主线：在模型参数量基本不变的情况下，如何有效地将额外的计算量转化为推理能力？

## 01｜Teaser：研究动机与主要结论

![原论文 Figure 1](./assets/loopres/loopres-figure1.png)

### Figure 1(a)：相同计算预算下的性能

Qwen3-1.7B-Base，七项数学与代码任务平均得分。SFT 指相同基座模型进行普通监督微调，不使用循环。

| 方法 | 2× Compute | 4× Compute |
|---|---:|---:|
| LoopRes | **55.8** | **57.8** |
| Huginn | 49.0 | 51.8 |
| Hyperloop | 48.8 | 48.9 |
| BRT | 49.2 | 47.9 |
| CloseLoop | 45.8 | 47.4 |
| TaH2-fixed | 45.0 | 46.8 |
| InfiLoop | 43.5 | 43.6 |
| WMRE | 43.8 | 43.4 |
| Ouro | 42.9 | 42.3 |
| 普通 SFT（1× 基准） | 43.2 | 43.2 |

2× Compute 下，相对于 SFT 的增益为 55.8 − 43.2 = 12.6 分；最强对比方法 BRT 的增益为 6.0 分，因此增益比为 2.1×，而不是准确率变为 2.1 倍。4× Compute 下，增益比约为 (57.8 − 43.2)/(51.8 − 43.2) = 1.7×。

**结论：** 增加循环次数并不保证性能提升（BRT、Ouro 即为反例）；关键在于如何利用额外计算。

### Figure 1(b)：计算扩展能力（Test-Time Scaling）

横轴是每个回答的解码计算量（TFLOPs，对数坐标），纵轴是平均得分。LoopRes 固定单 Token 约 2× 的计算预算，将最大思考长度从 1K 扩展到 30K tokens。

普通 SFT 主要通过增加输出 Token 数进行显式推理；LoopRes 同时增加隐空间计算深度与输出长度。在相同总计算量下，可以比较两者的得分。例如，假设普通模型每 Token 消耗 1 单位计算，LoopRes 每 Token 消耗 2 单位，则前者生成 10 个 Token 和后者生成 5 个 Token 的总预算相同（仅为教学示例）。

曲线表明，LoopRes 在较高预算下明显领先，达到约 58 分；普通 SFT 在约 47 分附近饱和。这里比较的是理论解码 FLOPs，不是实际端到端延迟，也不能据此直接断言 LoopRes 更快。

### Figure 1(c)：不同模型规模

Qwen3-4B 和 Qwen3-8B 上，低计算预算时 LoopRes 可能落后于 SFT，高预算下则反超。高预算下图中 LoopRes 约为 47、53 分。一个可能解释是循环提高了单 Token 成本，预算不足时限制了显式推理长度，但图本身并未证明该因果关系。此处使用五项任务，不能与 (a)(b) 的七项任务绝对分数直接比较。

**Teaser 总结：** (a) 同预算性能优势；(b) 更好的计算扩展能力；(c) 优势可扩展到更大模型，但并非所有预算均占优。

## 02｜Looped Transformer 基础架构

### 普通 Transformer

假设六个独立 Block A–F，每层参数量为 P。输入是 Hidden States，形状 [B,N,D]（批大小、序列长度、特征维度）。各层顺序执行一次：

```text
A → B → C → D → E → F
```

参数量为 6P，计算深度为 6（仅统计 Block）。

### Layer Loop：局部循环

```text
A → A → A → B → B → B → C → C → C
→ D → D → D → E → E → E → F → F → F
```

单层先重复计算，再进入下一层；A 的三次执行使用相同参数，但输入不同：h_A^(r) = A(h_A^(r−1); θ_A)。参数量 6P，计算深度 18。Layer Loop 也可扩展为小组循环。局限是 A 的重复执行不能利用尚未执行的后续层信息。

### Stack Loop：整体循环

```text
A → B → C → D → E → F  # Loop 1
A → B → C → D → E → F  # Loop 2
A → B → C → D → E → F  # Loop 3
```

令 G = F ∘ E ∘ D ∘ C ∘ B ∘ A，则 h^(r) = G(h^(r−1); θ_G)。参数量同样为 6P，深度同样为 18，但下一轮 A 能接收上一轮全部层处理后的信息。它更像是整组特征的迭代细化。

### Huginn：Prelude → Core Loop → Coda

```text
A                 # Prelude，仅一次
B → C → D → E     # Loop 1
B → C → D → E     # Loop 2
B → C → D → E     # Loop 3
F                 # Coda，仅一次
```

Prelude 提取初始特征，Core 多轮处理隐空间特征，Coda 将最终特征转换为输出表示。这是直观的职责划分，而非独立监督任务。只有 Core 权重被重复使用。原始 Huginn 还有 Input Injection：每轮将 Prelude 特征 p 与上一轮状态拼接，经线性映射后送入 Core，即 h^(r) = G(Linear([p; h^(r−1)]))（简化表示）。这使每轮都可获取初始信息。LoopRes 沿用三段式结构，但修改跨循环信息传递。

### LoopRes 的计算预算

以 Qwen3-1.7B 的 28 层为例，Prelude 7 层、Core 14 层、Coda 7 层。Core 执行 L 次时，有效深度 D(L) = 7 + 14L + 7，相对层执行预算 R(L) = (L+1)/2。

| Core 执行次数 | 有效深度 | 相对预算 |
|---:|---:|---:|
| 1 | 28 | 1× |
| 3 | 56 | 2× |
| 5 | 84 | 3× |
| 7 | 112 | 4× |

独立 Block 数保持 28；额外模块可能增加少量参数。此预算按层执行次数计算，不等同于精确 FLOPs 或实测耗时。

<p><a :href="withBase('/loopres-compute-budget.html')" target="_blank" rel="noopener noreferrer">在新标签页打开计算预算滑块</a></p>

<iframe
  :src="withBase('/loopres-compute-budget.html')"
  title="LoopRes 的计算预算：Core 执行次数演示"
  loading="lazy"
  sandbox="allow-scripts"
  style="display: block; width: 100%; height: 270px; border: 1px solid var(--vp-c-divider); border-radius: 12px;"
></iframe>

### 训练与梯度传播

```python
x = embedding(input_ids)
p = prelude(x)
h = p
for t in range(num_loops):
    h = core(h)
h = coda(h)
logits = lm_head(h)
loss = cross_entropy(logits, labels)
loss.backward()
```

这是基础循环教学伪代码，省略 Input Injection、LoopRes 残差机制及实际训练中的标签移位等细节。Core 每轮输入输出都是连续 Hidden States，不生成离散 Token；在完整反向传播下，多次执行的梯度共同更新同一套权重。

### 三种架构对比

| 结构 | 循环范围 | 六层示例、三次执行的深度 | 直观特点 |
|---|---|---:|---|
| Layer Loop | 单层或局部小组 | 18 | 局部重复处理 |
| Stack Loop | 整组层 | 18 | 整体迭代处理 |
| Huginn | 中间 Core | 14 | 前后层一次，中间多次 |

### 下一部分的研究问题

在普通 Stack Loop 中，第三轮 A3 的输入主要来自第二轮最后一层 C2。即便存在 Input Injection，A3 仍不能直接读取此前任意中间层输出。能否通过跨循环残差连接直接利用 A1、B1、A2、B2 等历史特征？这是后续学习 Attention Residuals 与 LoopRes 的切入点。

**研究提示：** 动态循环次数、跨循环特征交互、实际延迟与计算预算的关系，以及向 DiT 迁移的可能性，均是后续待验证的研究问题，不是已经证明的新贡献。

## 03｜现有 Loop 方法的局限性

普通 Loop 像是**下一轮只能接过上一轮的最终稿**，翻不到更早的中间结果。Kimi 的 Attention Residuals（AttnRes）让模型能回看这些中间结果，但**看得到，不等于用得好**。

### 1. Similar Iterates：不同轮的特征太像

各轮共用同一套参数，同一个 Block 在不同轮的输出可能很像。**如果 Key 只看特征内容，Attention 就很难分清是在读哪一轮的结果。**

### 2. Early Convergence：注意力可能太早定型

Query 是直接学的，按内容生成的 Key 则要等网络特征变化才会跟着变。Figure 2(c) 里，**Query 的范数在训练早期就趋于稳定**，这提示注意力连接模式可能太早形成，限制后续调整。

### 3. Growing Sources：历史结果越多，越容易走捷径

循环越多，Attention 能回看的结果越多，也更容易跳过中间几轮。论文里，**经过所有轮次的路径权重**，从 **3 轮时的 33.7%** 降到 **7 轮时的 0.05%**。这意味着即使多花了计算和存储，额外轮次的结果也可能没有被充分用上。

### 4. 总结

| 问题 | 对应方案 |
| --- | --- |
| 不同轮特征太像，难以区分 | Loop-aware Key |
| 注意力可能太早定型 | Loop-aware Key |
| 历史结果越来越多，容易走捷径 | Residual Window |

**核心动机：模型实际多算了几轮，不等于它有效地用了这几轮。**

*参考：LoopRes §2.3 和 Figure 2。Query 范数和路径权重是诊断线索，不能直接当作各轮的因果贡献。*

---
01–02 整理自前两次学习讨论及用户提供的 Figure 1；示意结构、计算例子和伪代码用于教学，不是原论文图或官方实现。尚未重新核验论文全文及代码版本。
