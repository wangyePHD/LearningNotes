---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
title: '03. Denoising Forward（去噪前向计算）'
summary: '即使当前只需要确定一个 Token，模型仍然需要对整个序列执行前向计算。'
---

好，我们现在正式进入 **Transformer 前向计算**。

前面两章解决了两个问题：

- 第一章：初始化待生成的 Mask 区域。
- 第二章：提前确定每轮需要解码多少个 Token。

现在的问题是：**模型如何预测这些 Mask 对应的 Token？**

# 第三章：Denoising Forward（去噪前向计算）

文件：

```text
/gpfs/wy/Projects/LLaDA/generate.py
```

[GitHub 对应源码 · 第141–158行](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py#L141-L158)

这一节主要阅读下面这段代码：

```python
for i in range(steps):

    mask_index = (x == mask_id)

    block_start = prompt.shape[1] + num_block * block_length
    block_end = prompt.shape[1] + (num_block + 1) * block_length

    candidate_mask_index = mask_index.clone()
    candidate_mask_index[:, :block_start] = False
    candidate_mask_index[:, block_end:] = False

    if cfg_scale > 0.:
        un_x = x.clone()
        un_x[prompt_index] = mask_id
        x_ = torch.cat([x, un_x], dim=0)

        if attention_mask is not None:
            attention_mask_ = torch.cat(
                [attention_mask, attention_mask], dim=0
            )

        logits = model(x_, attention_mask=attention_mask_).logits

        logits, un_logits = torch.chunk(logits, 2, dim=0)

        logits = un_logits + (cfg_scale + 1) * (logits - un_logits)

    else:
        logits = model(x, attention_mask=attention_mask).logits
```

---

# 1. 进入真正的去噪循环

第141行：

```python
for i in range(steps):
```

继续沿用之前的配置：

```python
batch_size = 3
prompt_length = 64
gen_length = 128
block_length = 32
num_blocks = 4
steps = 32  # 每个 Block 的步数
```

目前我们处于：

```python
num_block = 0
i = 0
```

即第一个 Block 的第一次去噪。

完整的循环嵌套关系：

```python
for num_block in range(4):

    num_transfer_tokens = get_num_transfer_tokens(...)

    for i in range(32):

        # 我们现在进入这里
```

当前 Tensor 状态：

```text
      Prompt      Block 0     Block 1     Block 2     Block 3
     ←──64──→    ←──32──→    ←──32──→    ←──32──→    ←──32──→

x    [P]...[P]   [M]...[M]   [M]...[M]   [M]...[M]   [M]...[M]

位置  0     63    64    95    96   127   128   159   160   191
                 └───────┘
                  当前 Block
```

```python
x.shape
# [3, 192]
```

---

# 2. 获取整个序列的 Mask 位置

第142行：

```python
mask_index = (x == mask_id)
```

这一行非常简单，就是判断当前序列中哪些位置还是 Mask。

假设：

```python
mask_id = 126336
```

为了方便理解，我们缩小一下例子。

```python
x = [
    [101, 102, 103, 126336, 126336, 126336, 126336]
]
```

执行：

```python
mask_index = (x == 126336)
```

得到：

```python
mask_index = [
    [False, False, False, True, True, True, True]
]
```

对应：

```text
x             [P][P][P][M][M][M][M]

mask_index     F  F  F  T  T  T  T
```

Tensor Shape：

```python
mask_index.shape
# [3, 192]

mask_index.dtype
# torch.bool
```

注意，这里是对**整个序列**进行判断，而不是仅对当前 Block 判断。

## 2.1 为什么每一轮都需要重新计算？

因为每轮都会有新的 Token 被确定。

例如：

```text
Step 0

x             [P][P][P][M][M][M][M]
mask_index     F  F  F  T  T  T  T


Step 1

x             [P][P][P][A][M][M][M]
mask_index     F  F  F  F  T  T  T


Step 2

x             [P][P][P][A][M][C][M]
mask_index     F  F  F  F  T  F  T
```

因此，`mask_index` 是一个不断变化的状态变量。

---

# 3. 为什么之前已经有了 block_mask_index，现在又有 mask_index？

这是一个容易混淆的地方。

上一节第139行：

```python
block_mask_index = (
    x[:, block_start:block_end] == mask_id
)
```

现在第142行：

```python
mask_index = (x == mask_id)
```

二者有什么区别？

| 对比项 | `block_mask_index` | `mask_index` |
|---|---|---|
| Shape | `[3, 32]` | `[3, 192]` |
| 范围 | 当前 Block | 完整序列 |
| 计算频率 | 每个 Block 一次 | 每轮去噪一次 |
| 主要用途 | 分配解码数量 | 识别当前未确定的位置 |
| 是否反映每轮状态变化 | 否 | 是 |

用图表示：

```text
                 Prompt       B0       B1       B2       B3

x                PPPPPP      MMMM     MMMM     MMMM     MMMM

block_mask_index              TTTT

mask_index       FFFFFF      TTTT     TTTT     TTTT     TTTT
```

所以：

- `block_mask_index` 是用来制定计划的。
- `mask_index` 是用来执行计划的。

---

# 4. 计算当前 Block 的边界

第143–144行：

```python
block_start = (
    prompt.shape[1]
    + num_block * block_length
)

block_end = (
    prompt.shape[1]
    + (num_block + 1) * block_length
)
```

这个我们在上一章已经讲过了。

当前：

```python
num_block = 0
```

所以：

```python
block_start = 64 + 0 * 32 = 64

block_end = 64 + 1 * 32 = 96
```

意味着当前允许解码的位置为：

```python
[64, 96)
```

即：

```text
64, 65, 66, ..., 95
```

一共32个位置。

---

# 5. 构造 candidate_mask_index

第145–147行：

```python
candidate_mask_index = mask_index.clone()

candidate_mask_index[:, :block_start] = False

candidate_mask_index[:, block_end:] = False
```

这三行代码的目的是：

**从所有尚未确定的位置中，单独标记当前 Block 内尚未确定的位置。**

## 5.1 复制 Mask 索引

```python
candidate_mask_index = mask_index.clone()
```

为什么要使用 `.clone()`？

因为后面需要修改 `candidate_mask_index`，但是又不能影响原始的 `mask_index`。

如果写成：

```python
candidate_mask_index = mask_index
```

那么两个变量将引用同一个 Tensor。

修改其中一个，另外一个也会发生变化。

而：

```python
candidate_mask_index = mask_index.clone()
```

会创建独立的 Tensor 存储。

目前：

```python
mask_index.shape
# [3, 192]

candidate_mask_index.shape
# [3, 192]
```

---

## 5.2 排除当前 Block 之前的位置

```python
candidate_mask_index[:, :block_start] = False
```

代入：

```python
candidate_mask_index[:, :64] = False
```

将当前 Block 之前的所有位置设为 False。

```text
            Prompt       B0       B1       B2       B3

修改前      FFFFFF      TTTT     TTTT     TTTT     TTTT

修改后      FFFFFF      TTTT     TTTT     TTTT     TTTT
            └────┘
            强制False
```

对于第一个 Block，Prompt 本身就不是 Mask，因此通常没有实际变化。

---

## 5.3 排除当前 Block 之后的位置

```python
candidate_mask_index[:, block_end:] = False
```

代入：

```python
candidate_mask_index[:, 96:] = False
```

将未来所有 Block 的位置设为 False。

```text
            Prompt       B0       B1       B2       B3

修改前      FFFFFF      TTTT     TTTT     TTTT     TTTT

修改后      FFFFFF      TTTT     FFFF     FFFF     FFFF
                                 └────────────────────┘
                                      强制False
```

最终我们得到：

```text
                         当前允许解码的位置
                              ↓
            Prompt       B0       B1       B2       B3

x           PPPPPP      MMMM     MMMM     MMMM     MMMM

mask_index  FFFFFF      TTTT     TTTT     TTTT     TTTT

candidate   FFFFFF      TTTT     FFFF     FFFF     FFFF
```

假设当前 Block 已经经过几轮去噪：

```text
x           PPPPPP      AMCM     MMMM     MMMM     MMMM

mask_index  FFFFFF      FTFT     TTTT     TTTT     TTTT

candidate   FFFFFF      FTFT     FFFF     FFFF     FFFF
```

这里就非常直观了。

### 但有一个值得注意的源码细节

在当前官方版本中，`candidate_mask_index` 主要传给后面的：

```python
apply_end_think_logit_boost()
```

而普通解码路径真正限制未来 Block 不被选择的代码，是第189行：

```python
x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
```

所以不能仅凭变量名称认为 `candidate_mask_index` 直接控制了后面的 Top-K 选择，更不能认为它限制了 Transformer 的计算范围。

这两个问题我们后面还会具体分析。

---

# 6. 到目前为止，我们已经遇到了多少种 Mask？

这是一个非常重要的总结。

| 变量 | Shape | 含义 |
|---|---|---|
| `attention_mask` | `[3,192]` | 哪些位置是有效输入 |
| `prompt_index` | `[3,192]` | 哪些位置初始不是 Mask |
| `block_mask_index` | `[3,32]` | 进入当前 Block 时有哪些 Mask |
| `mask_index` | `[3,192]` | 当前整条序列还有哪些 Mask |
| `candidate_mask_index` | `[3,192]` | 当前 Block 内还有哪些 Mask |

我们用一个完整的小例子来看。

假设：

```python
prompt_length = 3
gen_length = 8
block_length = 4
```

当前是第一个 Block 的中间阶段。

```text
                       Prompt     Block 0      Block 1
                      ────────   ──────────   ──────────

x                      P  P  P    A  M  C  M   M  M  M  M

attention_mask         1  1  1    1  1  1  1   1  1  1  1

prompt_index           T  T  T    F  F  F  F   F  F  F  F

block_mask_index                  T  T  T  T

mask_index             F  F  F    F  T  F  T   T  T  T  T

candidate_mask_index   F  F  F    F  T  F  T   F  F  F  F
```

注意，`block_mask_index` 是进入该 Block 时的快照，所以仍然是四个 True。

**这五个变量虽然都与 Mask 有关，但承担的是完全不同的职责。**

---

# 7. Classifier-Free Guidance（CFG）

第148–156行：

```python
if cfg_scale > 0.:

    un_x = x.clone()

    un_x[prompt_index] = mask_id

    x_ = torch.cat([x, un_x], dim=0)

    if attention_mask is not None:

        attention_mask_ = torch.cat(
            [attention_mask, attention_mask],
            dim=0
        )

    logits = model(
        x_,
        attention_mask=attention_mask_
    ).logits

    logits, un_logits = torch.chunk(
        logits,
        2,
        dim=0
    )

    logits = un_logits + (cfg_scale + 1) * (
        logits - un_logits
    )
```

这个机制你应该比较熟悉，因为在图像扩散模型中也经常使用 CFG。

它的目的是增强生成结果对输入条件的依赖。

对于 Language Model，输入条件就是 Prompt。

## 7.1 构造无条件输入

```python
un_x = x.clone()

un_x[prompt_index] = mask_id
```

假设当前：

```text
x       [P₁][P₂][P₃][A][M][C][M]
```

其中：

```text
         └─ Prompt ─┘
```

执行之后：

```text
x       [P₁][P₂][P₃][A][M][C][M]

un_x    [M] [M] [M] [A][M][C][M]
```

注意：

这里并不是把所有内容重新 Mask。

已经生成的 A 和 C 仍然保留，只是移除了 Prompt 条件。

---

## 7.2 将有条件和无条件输入拼接

```python
x_ = torch.cat([x, un_x], dim=0)
```

原本：

```python
x.shape
# [3, 192]

un_x.shape
# [3, 192]
```

在 Batch 维度拼接：

```python
x_.shape
# [6, 192]
```

```text
Batch 0    Conditional
Batch 1    Conditional
Batch 2    Conditional
─────────────────────────
Batch 3    Unconditional
Batch 4    Unconditional
Batch 5    Unconditional
```

这样只需要调用一次模型，就可以同时得到两套预测结果。

但这不意味着计算量不变。

因为 Batch Size 翻倍了，主要模型计算量也接近翻倍。

---

## 7.3 分离两套预测结果

```python
logits, un_logits = torch.chunk(
    logits,
    2,
    dim=0
)
```

假设词表输出维度为 \(V\)。

模型输出：

```python
logits.shape
# [6, 192, V]
```

拆分后：

```python
logits.shape
# [3, 192, V]

un_logits.shape
# [3, 192, V]
```

分别对应：

- `logits`：有 Prompt 条件下的预测。
- `un_logits`：没有 Prompt 条件下的预测。

---

## 7.4 CFG 公式

```python
logits = un_logits + (cfg_scale + 1) * (
    logits - un_logits
)
```

数学形式：

$$
z_{\text{guided}}
=
z_{\text{uncond}}
+
(1+w)
(z_{\text{cond}}-z_{\text{uncond}})
$$

等价于：

$$
z_{\text{guided}}
=
z_{\text{cond}}
+
w(z_{\text{cond}}-z_{\text{uncond}})
$$

其中：

$$
w=\text{cfg\_scale}
$$

这与图像扩散模型中 CFG 的思想是一致的。

通过放大有条件预测与无条件预测之间的差值，强化模型对 Prompt 的响应。

不过，我们当前官方示例配置是：

```python
cfg_scale = 0.
```

因此：

```python
if cfg_scale > 0.:
```

不会进入。

我们真正执行的是下面这一行。

---

# 8. 真正的模型前向计算 ⭐⭐⭐⭐⭐

第158行：

```python
logits = model(
    x,
    attention_mask=attention_mask
).logits
```

终于，经过前面所有的准备工作，我们第一次调用了 Transformer。

这一行是整个 Vanilla LLaDA 推理过程中计算量最大的核心操作。

## 8.1 输入是什么？

```python
x.shape
# [3, 192]

attention_mask.shape
# [3, 192]
```

输入模型的内容：

```text
                    Prompt        Block 0      Block 1      Block 2      Block 3

Batch 0             [P]...[P]     [M]...[M]   [M]...[M]   [M]...[M]   [M]...[M]

Batch 1             [P]...[P]     [M]...[M]   [M]...[M]   [M]...[M]   [M]...[M]

Batch 2             [P]...[P]     [M]...[M]   [M]...[M]   [M]...[M]   [M]...[M]

                    └──────────────────────────────────────────────────────────┘
                                         全部送入模型
```

注意，它传入的是：

```python
model(x)
```

而不是：

```python
model(x[:, block_start:block_end])
```

更不是：

```python
model(x[candidate_mask_index])
```

这一点非常关键。

**即使当前只需要确定一个 Token，模型仍然需要对整个序列执行前向计算。**

---

## 8.2 模型内部发生了什么？

以 LLaDA-8B 为例。

```text
Input Token IDs
[3, 192]
      │
      ▼
Token Embedding
[3, 192, 4096]
      │
      ▼
┌─────────────────────────────┐
│      Transformer Block      │
│                             │
│      RMSNorm                │
│         ↓                   │
│      QKV Projection         │
│         ↓                   │
│      RoPE                   │
│         ↓                   │
│      Bidirectional Attention│
│         ↓                   │
│      Output Projection      │
│         ↓                   │
│      Residual               │
│         ↓                   │
│      FFN                    │
│         ↓                   │
│      Residual               │
└─────────────────────────────┘
      │
      │ × 32 Layers
      ▼
Final Norm
[3, 192, 4096]
      │
      ▼
LM Head
[3, 192, V]
      │
      ▼
Logits
```

从输入到输出：

| 阶段 | Tensor Shape |
|---|---|
| Token IDs | `[3,192]` |
| Embedding | `[3,192,4096]` |
| Q | `[3,32,192,128]` |
| K | `[3,32,192,128]` |
| V | `[3,32,192,128]` |
| Attention 分数矩阵（逻辑形状） | `[3,32,192,192]` |
| Attention Output | `[3,192,4096]` |
| Transformer Output | `[3,192,4096]` |
| Logits | `[3,192,V]` |

其中：

- Batch Size：3
- Sequence Length：192
- Hidden Dimension：4096
- Attention Heads：32
- Head Dimension：128
- \(V\)：输出词表维度

这里说的是逻辑 Tensor 形状，不意味着底层 Attention 实现一定会显式分配完整的注意力矩阵。

---

## 8.3 输出的 logits 到底是什么？

```python
logits.shape
# [3, 192, V]
```

可以将它拆成三个维度来理解：

```text
logits[请求编号, 序列位置, 词表编号]
```

例如：

```python
logits[0, 64, :]
```

表示：

> 第一个请求，在第64号位置上，模型对整个词表中所有 Token 给出的预测分数。

因为 Prompt 长度为64，所以位置64恰好是第一个待生成位置。

假设为了简化，词表只有5个 Token：

```python
vocab = ["The", "A", "is", "42", "."]
```

那么：

```python
logits[0, 64, :]
```

可能为：

```python
tensor([8.2, 3.1, 1.2, -0.8, 0.4])
```

这里还不是概率。

后面需要通过：

```python
F.softmax(logits, dim=-1)
```

转换成概率分布，再决定预测词和置信度。

---

# 9. 为什么这里存在巨大的计算冗余？

现在我们终于可以从源码的角度来理解 Flash-dLLM 的研究动机了。

当前配置：

```python
prompt_length = 64
gen_length = 128
block_length = 32
steps = 128  # 总步数
```

每一个请求：

| 项目 | Token 数量 |
|---|---:|
| 完整序列 | 192 |
| 当前活动 Block | 32 |
| 第一轮实际确定 | 1 |
| 每轮进入 Transformer 的位置 | 192 |

第一次前向：

```text
[P][P][P][P] [M][M][M][M][M][M][M][M]
```

假设确定一个 Token：

```text
[P][P][P][P] [M][M][C][M][M][M][M][M]
```

第二次前向：

```text
[P][P][P][P] [M][M][C][M][M][M][M][M]
 └───────────────────────────────────┘
             全部重新计算
```

明明只有一个位置的 Token ID 发生了变化，但是整个序列又重新经过了32层 Transformer。

对于当前示例，每个请求完整生成需要处理的输入位置累计数为：

$$
192\times128=24576
$$

然而最终生成的 Token 数量只有：

$$
128
$$

这里统计的是累计进入 Transformer 的位置数，不是 FLOPs，也不是实际生成数量。

如果换成我们之前 GSM8K 的长 Prompt 配置，假设：

```python
prompt_length = 850
gen_length = 512
total_steps = 512
```

那么每个请求累计需要处理：

$$
(850+512)\times512
$$

$$
=697344
$$

个输入位置。

最终仅生成512个 Token。

这就是原始扩散语言模型推理成本高的重要原因之一。

---

# 10. 为什么不直接只计算当前 Block？

你现在可能马上会想到一个问题。

既然只需要从当前 Block 的32个位置中解码，为什么不直接修改为：

```python
logits = model(
    x[:, block_start:block_end]
).logits
```

这样计算量不就大幅下降了吗？

答案是：**直接这样修改会丢失上下文。**

假设当前输入为：

```text
Prompt:

What is 2 + 3?

Generation:

[M][M][M][M][M][M][M][M]
```

如果仅仅将当前 Mask Block 送入模型：

```text
[M][M][M][M][M][M][M][M]
```

那么模型甚至不知道问题是什么。

它需要通过 Attention 读取 Prompt 以及其他上下文信息。

标准 Attention：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt{d}}
\right)V
$$

这里实际上存在两个不同的需求：

- **Query：哪些位置需要更新自己的表示？**
- **Key / Value：这些位置需要读取哪些上下文？**

这两个范围未必必须相同。

Vanilla LLaDA 的做法是：

```text
Q：完整序列
K：完整序列
V：完整序列
```

而 Flash-Cache 的核心思路是：

```text
Q：选择性计算部分位置
K：读取完整有效上下文的缓存
V：读取完整有效上下文的缓存
```

被选中的位置重新计算并更新 KV，其余位置尽可能复用历史 KV。

当然，由于双向 Attention 的存在，旧 KV 可能已经过期，因此这种复用通常不是严格等价计算。

**这就是为什么 Flash-dLLM 需要设计一整套缓存刷新机制，而不仅仅是简单地对输入 Tensor 进行切片。**

---

# 11. 第158行执行完成后的状态

| 变量 | Shape | 含义 |
|---|---|---|
| `x` | `[3,192]` | 当前完整 Token 序列 |
| `mask_index` | `[3,192]` | 当前尚未确定的位置 |
| `candidate_mask_index` | `[3,192]` | 当前 Block 的候选位置 |
| `attention_mask` | `[3,192]` | 有效输入位置 |
| `num_transfer_tokens` | `[3,32]` | 每轮解码数量计划 |
| `logits` | `[3,192,V]` | 每个位置对整个词表的预测分数 |

到这里：

```text
初始化生成序列                ✅
      ↓
划分 Block                   ✅
      ↓
确定每轮解码数量              ✅
      ↓
识别当前 Mask 位置            ✅
      ↓
Transformer Forward          ✅  ← 我们现在的位置
      ↓
预测 Token 内容              ⬜
      ↓
计算预测置信度                ⬜
      ↓
选择 Top-K 位置              ⬜
      ↓
写入预测结果                  ⬜
      ↓
进入下一轮去噪                ⬜
```

**虽然我们已经完成了一次完整的模型前向计算，但是到目前为止，还没有任何一个 Mask 被真正替换。**

现在只是得到了所有位置的预测分数 `logits`。

下一段，我们就要研究：

```python
logits_with_noise = add_gumbel_noise(
    logits,
    temperature=temperature
)

x0 = torch.argmax(
    logits_with_noise,
    dim=-1
)
```

即：**LLaDA 究竟如何从一个 `[3,192,V]` 的 Logits Tensor，得到每个位置所预测的 Token ID。**
