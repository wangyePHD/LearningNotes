---
type: paper
tags: ['LLM', 'Reasoning']
status: reading
summary: '在模型参数量基本不变的情况下，如何有效地将额外的计算量转化为推理能力？'
models: ['LoopRes']
group: '模型与架构'
related: ['/domains/llm/looped-llm-survey', '/domains/llm/deepseek-r1-reasoning']
---

<script setup>
import { withBase } from 'vitepress'
</script>

# LoopRes 论文学习笔记（01–04）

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

## 04｜Kimi Attention Residuals（AttnRes）

原论文：[Attention Residuals](https://arxiv.org/abs/2603.15031)，Kimi Team，2026 年 3 月 16 日。

这是理解 LoopRes 的基础。先记一句：**普通残差把历史特征全部相加，AttnRes 让当前层挑自己需要的历史特征。**

### 1. 传统 Residual Connection 的问题

传统残差连接是 $h_{i+1}=h_i+F_i(h_i)$。设第 1 层输入 $h_1$ 就是初始 Embedding $h_0$，$v_i=F_i(h_i)$ 是第 $i$ 层新产生的特征。计算第 4 层之前，输入就是：

$$
h_4=h_0+v_1+v_2+v_3
$$

**所有历史特征的系数都是 1。** 网络变深后，残差流的幅值可能持续增长，单层新增特征相对没那么显眼；固定求和也不能按当前需求选择历史特征。这就是笔记里说的 **PreNorm Dilution（预归一化稀释）** 问题。

### 2. AttnRes 的核心思想

把固定求和改成动态加权：

$$
h_4=\alpha_0 h_0+\alpha_1v_1+\alpha_2v_2+\alpha_3v_3
$$

所有 $\alpha$ 由 Attention 算出，加起来等于 1。例如，第 4 层需要第 2 层的特征，可以给它分配 **60%** 的权重（教学示例）。**这里的 Attention 沿网络深度走，不是在不同 Token 之间做 Attention。**

### 3. Q、K、V 分别来自哪里？

| 变量 | 普通 Self-Attention | AttnRes |
| --- | --- | --- |
| Query | 输入特征经过 $W_Q$ 投影 | 当前层直接学习的向量 |
| Key | 输入特征经过 $W_K$ 投影 | 历史特征经过 RMSNorm |
| Value | 输入特征经过 $W_V$ 投影 | 历史特征本身 |
| Attention 的维度 | Token 维度 | 网络深度维度 |

以隐藏维度 `4096` 为例，当前层的 Query 可以直接定义为：

```python
self.query = nn.Parameter(torch.zeros(4096))
```

可以把它理解成**当前层想从历史里找什么**。Query 对不同输入相同，但 Key 随历史特征内容变化，所以最终权重仍然会变。

### 4. 计算过程与数值演示

| 步骤 | 计算 | 直观理解 |
| --- | --- | --- |
| 1. 收集 Value | $V=[v_0,v_1,v_2,v_3]$，其中 $v_0=h_0$ | 拿到可选的历史特征 |
| 2. 构造 Key | $k_i=\operatorname{RMSNorm}(v_i)$ | 用归一化后的特征做匹配 |
| 3. 算权重 | $s_i=q^\top k_i$，$\alpha_i=\exp(s_i)/\sum_j\exp(s_j)$ | 打分，再沿历史来源做 Softmax |
| 4. 融合 | $h_4=\sum_{i=0}^{3}\alpha_i v_i$ | 按权重加权原始 Value |

下面把特征简化成二维，直接调节 QK 点积得到的分数。初始分数为 `[0.5, 1.0, 2.5, 0.5]`，对应权重约为 `[9.1%, 14.9%, 66.9%, 9.1%]`，融合结果为 **`[2.488, 3.099]`**。

<p><a :href="withBase('/loopres-attnres-demo.html')" target="_blank" rel="noopener noreferrer">在新标签页打开 AttnRes 计算模拟器</a></p>

<iframe
  :src="withBase('/loopres-attnres-demo.html')"
  title="AttnRes 计算模拟器：分数、权重与融合结果"
  loading="lazy"
  sandbox="allow-scripts"
  style="display: block; width: 100%; height: 380px; border: 1px solid var(--vp-c-divider); border-radius: 12px;"
></iframe>

整个过程可微，不需要额外监督 Attention 权重。

### 5. Tensor Shape：Softmax 沿哪一维？

以 `B=2`、`N=1024`、`D=4096`、历史特征数量 `S=4` 为例：

| Tensor | Shape |
| --- | --- |
| Query | `[4096]` |
| Keys、Values | `[4, 2, 1024, 4096]` |
| Attention Scores、Weights | `[4, 2, 1024]` |
| Output | `[2, 1024, 4096]` |

```python
# values: [S, B, N, D]；query: [D]
keys = rmsnorm(values)
scores = torch.einsum("d,sbnd->sbn", query, keys)
weights = scores.softmax(dim=0)  # 在历史特征 S 上归一化，不是在 Token 维 N 上
output = torch.einsum("sbn,sbnd->bnd", weights, values)
```

**每个 Token 都可以独立挑选自己需要的历史层特征。**

### 6. Full AttnRes 和 Block AttnRes

**Full AttnRes** 把每层输出都当成独立历史来源。48 层都这样访问此前特征，保存和传输的开销会增大。**Block AttnRes** 则把多层先汇总：例如 8 层分成两组，每组 4 层，8 份特征聚合成 2 个已完成的 Block 特征。

$$
\begin{aligned}
b_1&=v_1+v_2+v_3+v_4 \\
b_2&=v_5+v_6+v_7+v_8
\end{aligned}
$$

这样就不必把每层输出都单独存下来传给后续层。

### 7. Partial Sum：当前 Block 还没算完怎么办？

LoopRes 采用的是 **Block AttnRes**。假设每 4 层一组，现在要算 **Layer 7**：第一个 Block 已经完成，当前 Block 只做完了 Layer 5 和 6，Layer 7 和 8 的输出还不存在。可用的历史来源是：

$$
V=[h_0,b_1,b_2^{\mathrm{partial}}],\qquad b_2^{\mathrm{partial}}=v_5+v_6
$$

也就是说，除了 **初始 Embedding** 和 **已完成的 Block**，当前 Block 已经算出来的部分也能用，不必等它算完。上面按 Layer 举例；Attention 和 FFN 子层也可以分别参与聚合。

### 8. 怎么训练？

仍用语言模型的 **Cross-Entropy Loss**。同一个 Loss 一起更新 Transformer、AttnRes 的 Query 和 Key 归一化参数，不需要额外的 Loss。

Query 零初始化时，所有 $q^\top k_i=0$，所以初始权重均为 $1/S$。随后模型逐渐学会关注不同的历史特征。**均匀加权是取平均，不等于传统残差求和**，所以不能认为零初始化就能完全保持预训练模型的行为。

### 9. 总结

| 概念 | 记住什么 |
| --- | --- |
| Traditional Residual | 历史特征固定求和 |
| Full AttnRes | 对历史层特征动态加权 |
| Block AttnRes | 先聚合历史层，降低存储与通信开销 |
| Partial Sum | 当前 Block 没算完，已算出的部分也能用 |
| Learnable Query | 学当前层想从历史里找什么 |

### 10. 接到 LoopRes 的下一部分

同一个 Block 在不同 Loop 中共享参数，特征可能很像。仅靠 Content Key，Query 对两轮的打分也可能接近：

$$
q^\top\operatorname{RMSNorm}(v_A^{(1)})\approx q^\top\operatorname{RMSNorm}(v_A^{(2)})
$$

这就接到下一节：**Loop-aware Key** 怎么区分不同轮次，**Residual Window** 怎么控制可访问的历史来源，再看它们的参数、公式、Tensor Shape 和代码。

## A1. 全局模型架构

<p><a :href="withBase('/loopres-a1.html')" target="_blank" rel="noopener noreferrer">打开 A1 交互图及 Forward 执行模拟器</a></p>

### 1. 输入输出

```text
Input IDs [B,N] → Embedding → Prelude (7 layers) → Core (14 layers × 3 loops)
→ Readout → Coda (7 layers) → RMSNorm → LM Head → Logits [B,N,V]
```

Qwen3-1.7B：28 层，`D=2048`，`FFN=6144`，16 Q heads，8 KV heads，`head dim=128`，`V=151936`。每个 Block 特征均为 `[B,N,D]`。独立层数 **28**，执行 **56 次** Layer 计算。

### 2. 代码组织

- `LoopResConfig`：循环、分块与窗口配置。
- `LoopResForCausalLM`：语言模型及 LM Head。
- `LoopResModel`：全局调度。
- `LoopLayer`：单层残差机制。
- `static_read()`：残差注意力聚合。

### 3. 层划分

Prelude `0–6`；Core A `7–13`；Core B `14–20`；Coda `21–27`。`steps=3`，`loop_layers=(7,21)`，`attn_res_blocks=2`，`previous_step=1`。

### 4. 核心状态

这四个变量就是 **一份一直保留的「底稿」**，加上 **三个生命周期不同的容器**。

<img src="./assets/loopres/forward-state-lifecycle.svg" alt="LoopRes 四种状态的生命周期：prelude 留在 window；hidden 满 7 层后进入 blocks；下一轮把已完成块移入 window。" style="display: block; width: 100%; background-color: #fff; border-radius: 12px;">

1. **`prelude`：锚点底稿。** 开头的 `L0–L6` 只跑一遍，输出的隐藏状态全程保留，不会被淘汰。
2. **`window`：跨轮历史池。** 保存 `prelude` 和前几轮已完成的块。这里默认只留前一轮：进入下一轮时，用刚完成的块替换更早的块，历史不会无限增长。
3. **`blocks`：本轮已完成池。** 只存当前轮已经算完的块。比如跑完 `L7–L13` 就先存进去，供 `L14–L20` 读取；换轮时把成品滑进 `window`，再清空本轮的 `blocks`。
4. **`hidden`：当前块的实时累加器。** 新块开始时重置为 `None`，块内逐层累加 Attention 和 MLP 的更新量。满 7 层后，这份 Partial Sum 就作为成品存进 `blocks`。

**串起来看：** `static_read` 从 `window`、`blocks` 和已有的 `hidden` 加权读出子层输入；算出的增量加回 `hidden`。**算完一块**就存进 `blocks`，**还有下一轮**才把 `blocks` 滑进 `window`；最后一轮直接进入 `readout`。

`window` 和 `blocks` 保存 `(feature, static_key)`，shape 分别为 `[B,N,D]` 和 `[D]`。

### 5. Forward（教学伪代码）

<p><strong>可视化理解：</strong><a href="https://share.gemini.google/hNTT8zJWKeVR" target="_blank" rel="noopener noreferrer">在 Gemini 打开 LoopRes Forward 交互动图</a></p>

```python
p = run_prelude(embedding(input_ids))
window = [(p, prelude_key)]
for step in range(3):
    blocks = []
    for block_id in range(2):
        hidden = None
        for layer in core_blocks[block_id]:
            hidden = layer(hidden, sources=window + blocks,
                           step=step, update_key=update_keys[step][block_id])
        blocks.append((hidden, block_keys[step][block_id]))
    if step < 2:
        window = update_window(window, blocks)
x = readout(window + blocks)
logits = lm_head(final_norm(run_coda(x)))
```

### 6. 核心区别

**Block 输出不是最后一层的普通 Hidden State，而是 7 层内 14 个 Attention/MLP 更新量的累加。** `read` 是聚合后的子层输入，`hidden` 是累加量。每个 `LoopLayer` 执行两次 `static_read`，分别在 Attention 和 MLP 前。

下一步：深入 `LoopLayer.forward()`。

参考：[model.py](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/loopres/model.py)、[kernels.py](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/loopres/kernels.py)。本笔记依据此前 A1 讲解整理；未重新运行模型或核验源码版本，伪代码及交互均为教学示意。

## 源码解析

### 01｜`LoopResModel.__init__`：半成品与成品的 Key

**同一轮、同一块，在计算中和计算完成后用的是两把不同的 Key。** `update_key` 贴在正在累加的 `hidden` 上；`block_key` 贴在封箱后的 Block 输出上。

[`LoopResModel.__init__` · 官方源码第 141–149 行](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/f5315fd5221fb5a19469459eb03b272fe33b4121/loopres/model.py#L141-L149)（固定到此次核对的 commit）：

```python
self.prelude_key = nn.Parameter(torch.randn(hidden))          # 1 个 [D] 向量
self.block_keys = nn.ModuleList(                              # 3 轮 × 2 块，共 6 个 [D] 向量
    nn.ParameterList(nn.Parameter(torch.randn(hidden)) for _ in range(config.attn_res_blocks))
    for _ in range(config.steps)
)
self.update_keys = nn.ModuleList(                             # 3 轮 × 2 块，共 6 个 [D] 向量
    nn.ParameterList(nn.Parameter(torch.randn(hidden)) for _ in range(config.attn_res_blocks))
    for _ in range(config.steps)
)
```

- **`prelude_key`：底稿标签。** 和 `prelude` 一起放进 `window`，每轮都能读到。
- **`update_keys[step][b]`：半成品标签。** 在第 `step` 轮、第 `b` 块还在计算时，这块的 7 层共用同一把 Key，只要 `hidden` 已有内容，`static_read` 就能把这份草稿也读进去。**新块的第一次 Attention 例外**：那时 `hidden=None`，还没有半成品；Attention 算出第一个更新后，同一层的 MLP 就能读到它。
- **`block_keys[step][b]`：成品标签。** 7 层跑完，把最终累加量与这把 Key 一起存进 `blocks`，供本轮后续块读取；滑入 `window` 后，下一轮也能读取。

在 `steps=3`、`attn_res_blocks=2` 的设置下，两个列表都是 **3 轮 × 2 块**，各有 **6 个 `[D]` 向量**，按 `[step][b]` 一一对应，但彼此不共享参数。「标签」是比喻：它们是可训练的向量，会与 Query 点积，参与 `static_read` 的打分。

调用处：[`LoopResModel.forward`：传入半成品 Key、保存成品 Key](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/f5315fd5221fb5a19469459eb03b272fe33b4121/loopres/model.py#L222-L241) · [`LoopLayer.forward`：何时读半成品](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/f5315fd5221fb5a19469459eb03b272fe33b4121/loopres/model.py#L78-L98) · [`static_read`：Key 如何参与打分](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/f5315fd5221fb5a19469459eb03b272fe33b4121/loopres/kernels.py#L149-L156)。

### 02｜全局调度：`LoopResModel.forward`

> 核心架构代码阅读笔记。对照 [LoopRes `model.py`](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/loopres/model.py)、[`kernels.py`](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/loopres/kernels.py)、[LoopRes 论文](https://arxiv.org/html/2611.31094v1) 与 [Kimi Attention Residuals](https://arxiv.org/pdf/2603.15031)。

LoopRes 不增加主干权重参数，而是把预训练 Qwen3 解码器拆成三段：**Prelude（前 7 层，跑 1 遍） → Core（中 14 层，分 2 块循环跑 3 遍） → Readout + Coda（后 7 层，跑 1 遍）**。

#### 1. 四个核心状态

| 状态变量 | 生命周期与职责 |
| --- | --- |
| `prelude` | `L0–L6` 跑一遍得到的锚点底稿，全程保留。 |
| `window` | 跨轮历史池：`prelude` 加前 `previous_step`（默认 `1`）轮的块输出；换轮时用 `del window[1 : 1 + attn_res_blocks]` 淘汰更早的块。 |
| `blocks` | 本轮已完成池：例如 `L7–L13` 跑完先放进去，供 `L14–L20` 读取；切换到下一轮时移入 `window`，新一轮从空列表开始。 |
| `hidden` | 当前块累加器：对应 `LoopLayer` 里的 `hidden_states`。每个新块从 `None` 开始，累加 Attention 和 MLP 更新，满 7 层封入 `blocks`。 |

#### 2. 新增的可训练参数

1. **静态 Key：** 共 13 个向量，按 $\mathcal{N}(0,1)$ 初始化：`prelude_key` 1 个、`block_keys` 6 个（贴成品）、`update_keys` 6 个（贴半成品）。后两类都是 3 轮 × 2 块。
2. **Core 每层每轮的 Query：** `L7–L20` 的 Attention 与 MLP 各有 `query` 和 `value_query`，每种各存 `steps=3` 个零初始化向量。`attn_res_norm` 和 `mlp_res_norm` 在各轮之间复用。
3. **Readout：** 模型另有 `attn_res_output_query`、`attn_res_output_value_query`（都从零开始）和 `attn_res_output_norm`，用于循环结束后的汇总。

#### 3. 主调度流程源码摘录

```python
        first, last = self.config.loop_layers
        for layer in self.layers[:first]:
            prelude = layer(prelude, **attention)[0]

        window = [(prelude, self.prelude_key)]
        size = (last - first) // self.config.attn_res_blocks
        for step in range(self.config.steps):
            blocks, hidden = [], None
            for index in range(first, last):
                self.layers[index].self_attn.layer_idx = index + step * (last - first)
                if not (index - first) % size:
                    hidden = None
                hidden = self.layers[index](
                    hidden, step=step, sources=(*window, *blocks),
                    update_key=self.update_keys[step][len(blocks)], **attention,
                )[0]
                if not (index + 1 - first) % size:
                    blocks.append((hidden, self.block_keys[step][len(blocks)]))

            if step + 1 < self.config.steps:
                window += blocks
                if step >= self.config.previous_step:
                    del window[1 : 1 + self.config.attn_res_blocks]

        hidden = static_read(
            [*window, *blocks], self.attn_res_output_query,
            self.attn_res_output_value_query, self.attn_res_output_norm,
        )
        for layer in self.layers[last:]:
            hidden = layer(hidden, **attention)[0]
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=past_key_values)
```

**细节备忘：** `sources=(*window, *blocks)` 为当次调用保存一份不可变的来源快照。即使后面 `blocks.append(...)`，gradient checkpointing 在反向重算时仍能读到该层第一次看到的来源。

### 03｜`static_read()`：内容分 + 位置分

Self-Attention 沿序列维 `T` 用 `W_Q / W_K / W_V` 投影做「词看词」；`static_read` 沿深度和循环来源维 `S` 做「当前层看历史块」，不使用这三种投影矩阵。

#### 1. 两部分公式

**内容分（Kimi Block AttnRes）：** Value 是源特征 $\mathbf{v}_s$ 本身，Key 是 $\operatorname{RMSNorm}(\mathbf{v}_s)$，Query 是当前子层的 `value_query`。代码把 `norm.weight` 提前乘进 Query，但归一化分母仍用源特征计算：

$$
\text{logit}_s = \mathbf{q}^\top \operatorname{RMSNorm}(\mathbf{v}_s) = \frac{\mathbf{v}_s \cdot (\boldsymbol{\gamma} \odot \mathbf{q})}{\sqrt{\frac{1}{D}\sum_{d=1}^{D} v_{s,d}^2 + \varepsilon}}
$$

**位置分（Loop-aware Key）：** 每个源带一个 `static_key`，和当前子层的 `query` 做点积，得到与输入 Token 无关的标量偏置：

$$
b_s = (\mathbf{q}^{\text{loop}})^\top \mathbf{k}_s^{\text{loop}}
$$

两项相加，沿来源维做 Softmax，再对**未归一化的原始 Value** 加权：

$$
\alpha_s = \frac{\exp(\text{logit}_s+b_s)}{\sum_{s'=1}^{S}\exp(\text{logit}_{s'}+b_{s'})},\qquad \mathbf{x}_{\text{out}} = \sum_{s=1}^{S}\alpha_s\mathbf{v}_s
$$

#### 2. 源码摘录（[`loopres/kernels.py`](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/loopres/kernels.py)）

```python
def static_read(
    sources: list[tuple[torch.Tensor, torch.Tensor]], query: torch.Tensor, value_query: torch.Tensor, norm: nn.Module
) -> torch.Tensor:
    """The weighted average of `sources`, each a `[..., hidden]` tensor paired with its `[hidden]` static key; a
    source's softmax logit is `key . query + value_query . norm(tensor)`, in float32."""
    tensors = [tensor for tensor, _ in sources]
    bias = torch.stack([static_key for _, static_key in sources]).float() @ query.float()
    # The norm's weight folds into the query: norm(s) @ q = (s @ (weight * q)) * rsqrt(mean(s^2) + eps).
    key = norm.weight.float() * value_query.float()
    eps = norm.variance_epsilon
    if tensors[0].is_cuda:
        # The kernel reads every source as the first's dtype; without FSDP's uniform bfloat16 the prelude arrives
        # in float32 beside bfloat16 update sums.
        tensors = [tensor.to(tensors[0].dtype) for tensor in tensors]
        return _Mix.apply(key, bias, eps, *tensors)
    logits = torch.stack(
        [(tensor.float() @ key) * torch.rsqrt(tensor.float().pow(2).mean(-1) + eps) for tensor in tensors]
    )
    weights = (logits + bias.view(-1, *[1] * (logits.dim() - 1))).softmax(0)
    return sum(weight.unsqueeze(-1) * tensor.float() for weight, tensor in zip(weights, tensors)).to(tensors[0].dtype)
```

### 04｜`LoopLayer.forward`：Attention 和 MLP 怎么接力

`LoopLayer` 继承 `Qwen3DecoderLayer`。Core 的每层在 **Attention 前**和 **MLP 前**各调用一次 `static_read`：

```python
class LoopLayer(Qwen3DecoderLayer):
    def forward(self, hidden_states, sources=None, step: int = 0, update_key=None, **attention):
        # ------------------------------------------------------------------
        # 1. Attention: read the sources, add the attention output to the update sum.
        # ------------------------------------------------------------------
        read = hidden_states
        if sources is not None:
            # At the block's start there is no update sum to read yet.
            pairs = [*sources] if hidden_states is None else [*sources, (hidden_states, update_key)]
            read = static_read(pairs, self.attn_res_query[step], self.attn_res_value_query[step], self.attn_res_norm)
        update = self.self_attn(hidden_states=self.input_layernorm(read), **attention)[0]
        hidden_states = update if hidden_states is None else hidden_states + update

        # ------------------------------------------------------------------
        # 2. MLP: read again, the grown sum included, and add the MLP output to it.
        # ------------------------------------------------------------------
        read = hidden_states
        if sources is not None:
            pairs = [*sources, (hidden_states, update_key)]
            read = static_read(pairs, self.mlp_res_query[step], self.mlp_res_value_query[step], self.mlp_res_norm)
        return (hidden_states + self.mlp(self.post_attention_layernorm(read)),)
```

**关键是 `read` 与 `hidden_states` 分开：**

- **Prelude / Coda：** `sources=None`，跳过 `static_read`，`read` 就是当前 `hidden_states`，走原来的残差相加。
- **Core：** `read` 是 `[B,T,D]` 的临时融合输入，送给 Attention 或 MLP；算出的更新只加回 `hidden_states`，不加回 `read`。因此最后封进 `blocks` 的是**本块净增量**。

### 05｜容易混淆的实现细节

1. **`key = norm.weight.float() * value_query.float()` 不是对 Query 做 RMSNorm。** 只是把 RMSNorm 的逐维权重提前乘进去；`torch.rsqrt(tensor.float().pow(2).mean(-1) + eps)` 仍按源 `tensor` 算，也方便把 `key` 传给 Triton 内核。
2. **为什么静态点积叫 `bias`？** `static_key @ query` 对每个来源给一个固定分数，形状 `[S]`，广播加到 `[S,B,T]` 的内容分上。[mini-SGLang 推理实现](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/main/minisgl/README.md)在加载权重时会预计算这项。
3. **CUDA 和 CPU 不是两套公式。** CUDA 路径直接 `return _Mix.apply(...)`，用 Triton 融合实现，避免 `torch.stack` 显存峰值；后面的 `logits`、`weights` 和加权求和是 CPU 回退路径，计算的是同一套公式。
4. **两套 Key 对应同一轮、同一块。** 累加中用半成品 `update_keys[step][b]`，封箱后才用成品 `block_keys[step][b]`，供后续块或下一轮读取。
5. **两个 Query 各查什么？** `attn_res_value_query[step]` 查内容 `RMSNorm(tensor)`，`attn_res_query[step]` 查位置 `static_key`。两者都零初始化，因此初始时所有来源等权平均。

---
01–02 整理自前两次学习讨论及用户提供的 Figure 1；示意结构、计算例子和伪代码用于教学，不是原论文图或官方实现。尚未重新核验论文全文及代码版本。
