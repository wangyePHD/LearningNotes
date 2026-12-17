---
type: method
tags: ['LLM', 'Diffusion']
status: done
summary: 'AR-to-Diffusion 的基础转换，本质上就是这三个操作。'
related: ['/domains/llm/dllm/survey', '/domains/llm/dllm/diffullama', '/domains/llm/dllm/dream-coder']
---

# AR-to-Diffusion：双向注意力、Shift 与掩码去噪

以 [DiffuLLaMA](./diffullama.md#method)、[Dream-Coder](./dream-coder.md#method) 这类保留 Shift 的掩码扩散模型为例，继承已有 AR 权重后，基础转换可以拆成三个操作。

| 技术 | 核心问题 | 本质 |
|---|---|---|
| [Bidirectional Attention](#attention) | 模型能看到谁？ | 左右两边都能看 |
| [Shift Operation](#shift) | 哪个位置负责预测谁？ | 用当前位置预测下一个位置 |
| [Masked Diffusion Denoising](#denoising) | 模型在学习什么？ | 随机遮盖，只对被遮盖的目标计算加权 CE |

全程使用同一个例子：

```text:no-line-numbers
原始序列 x0：A  B   C   D  E
带噪输入 xt：A [M] [M]  D  E
```

## ① Bidirectional Attention（双向注意力） {#attention}

### 原来的 AR 模型

使用 Causal Attention，每个位置只能看到自己和左边的信息。下图每行代表发起查询的位置，每列代表被读取的位置。`■` 表示可见，`·` 表示不可见。

```text:no-line-numbers
       A  B  C  D  E
    A  ■  ·  ·  ·  ·
    B  ■  ■  ·  ·  ·
    C  ■  ■  ■  ·  ·
    D  ■  ■  ■  ■  ·
    E  ■  ■  ■  ■  ■
```

### 转换后的 Diffusion 模型

先随机遮盖 B、C，再使用 Full Attention。

```text:no-line-numbers
       A  M  M  D  E
    A  ■  ■  ■  ■  ■
    M  ■  ■  ■  ■  ■
    M  ■  ■  ■  ■  ■
    D  ■  ■  ■  ■  ■
    E  ■  ■  ■  ■  ■
```

现在每个位置都可以利用左右两侧的信息，且 B、C 的真实内容已经被遮盖，不会直接泄漏答案。

### 代码如何修改？

以 PyTorch SDPA 为例，不考虑 Padding 等额外掩码：

```python
# AR
F.scaled_dot_product_attention(q, k, v, is_causal=True)

# Diffusion
F.scaled_dot_product_attention(q, k, v, is_causal=False)
```

QKV 权重、FFN、RoPE 等主干结构均可保留，只需要改变注意力的可见性规则，并通过继续预训练适应新的信息流。

**核心：Token Mask 负责隐藏答案，Attention Mask 负责控制信息流。**

## ② Shift Operation（错位预测） {#shift}

这个技术点解决的是：**哪个位置的 Hidden State 负责预测哪个 Token？**

### 1. 原始 AR 模型

```text:no-line-numbers
位置        1     2     3     4     5
Input       A     B     C     D     E
            ↓     ↓     ↓     ↓
Target      B     C     D     E
```

第 1 个位置预测第 2 个 Token。即 $h_i \rightarrow x_{i+1}$。

### 2. 普通 Masked Diffusion（原位预测）

```text:no-line-numbers
位置        1     2     3     4     5
Input       A    [M]   [M]    D     E
                  ↓     ↓
Target            B     C
```

哪个位置被 Mask，就用哪个位置的 Hidden State 预测原词。即 $h_i \rightarrow x_i$。

### 3. Dream-Coder 的 Shift Operation

```text:no-line-numbers
位置        1     2     3     4     5
Input       A    [M]   [M]    D     E
            ↓     ↓
Target      B     C
```

仍然保留 AR 的预测位置关系 $h_i \rightarrow x_{i+1}$，但使用的是双向 Attention。

### 为什么第 2 个位置自己是 MASK，还能预测 C？

因为经过 Transformer 之后，Hidden State 已经不是原始的 Token Embedding 了。

```text:no-line-numbers
          A    [M]   [M]    D     E
          │     │     │     │     │
          └─────┴─────┼─────┴─────┘
                      ↓
              Full Attention
                      ↓
         h₁    h₂    h₃    h₄    h₅
          ↓     ↓
          B     C
```

虽然第 2 个位置的输入是 `[MASK]`，但它的 Hidden State 已经聚合了整个序列的上下文信息，因此可以用来预测 C。**不用先填出 B，再预测 C。**

### 代码怎么实现？三个切片逐行看 {#shift-slices}

```python
logits = model(xt).logits  # [B, L, V]，尚未做位置对齐

pred = logits[:, :-1, :]
target = x0[:, 1:]
mask = (xt[:, 1:] == MASK_ID)

loss = F.cross_entropy(pred[mask], target[mask])
```

我们直接把每一行代码执行后的结果写出来。以下只展示 Batch 中的一条样本，暂时省略时间权重。

```text:no-line-numbers
x0 = [A, B, C, D, E]  原始文本
xt = [A, M, M, D, E]  加噪文本
```

经过模型 Forward：

```text:no-line-numbers
Input     A     M     M     D     E
          ↓     ↓     ↓     ↓     ↓
Logits    P1    P2    P3    P4    P5
```

每个 P 都是一个词表大小的预测分数向量。

**第一行：去掉最后一个预测。**

```python
pred = logits[:, :-1, :]
```

```text:no-line-numbers
原来： P1  P2  P3  P4  P5
现在： P1  P2  P3  P4
```

**第二行：去掉第一个标签。**

```python
target = x0[:, 1:]
```

```text:no-line-numbers
原来： A   B   C   D   E
现在：     B   C   D   E
```

现在把两者对齐：

```text:no-line-numbers
pred      P1    P2    P3    P4
           ↓     ↓     ↓     ↓
target     B     C     D     E
```

这就是 Shift Operation。

**第三行：找到需要计算 Loss 的位置。**

```python
mask = (xt[:, 1:] == MASK_ID)
```

```text:no-line-numbers
xt              A     M     M     D     E

xt[:, 1:]             M     M     D     E

mask                True  True  False False
```

**最终合起来看：**

| | 位置 1 | 位置 2 | 位置 3 | 位置 4 |
|---|---|---|---|---|
| pred | P1 | P2 | P3 | P4 |
| target | B | C | D | E |
| mask | True | True | False | False |
| 计算 Loss | ✅ | ✅ | ❌ | ❌ |

因此：

```python
loss = F.cross_entropy(pred[mask], target[mask])
```

实际上就是拿 `[P1, P2]` 和 `[B, C]` 计算交叉熵。

**三个切片的目的，就是让预测位置、真实标签、Mask 标记三者正确对齐。** 我们问的是「要预测的词有没有被遮住」，所以 `mask` 跟着 `target` 切，而不是跟着 `pred` 切。

### 为什么要保留 Shift？

因为 AR 模型经过大量预训练，已经习惯使用当前位置预测下一个位置。保留这种关系有利于继承已有的模型能力。

[DiffuLLaMA 的消融实验](./diffullama.md#experiments)也验证了这一点：

| GPT2-M | GSM8K-Symbolic 准确率 |
|---|---:|
| 不使用 Shift | 34.5% |
| 使用 Shift | **49.7%** |

**核心：保留 AR 的预测位置关系，但不保留 AR 的生成顺序限制。**

## ③ Masked Diffusion Denoising（掩码扩散去噪） {#denoising}

这个技术点解决的是：**模型到底在学习什么？**

### 1. AR 的训练目标

```text:no-line-numbers
Input      A     B     C     D     E
           ↓     ↓     ↓     ↓
Target     B     C     D     E

Loss       ✓     ✓     ✓     ✓
```

所有有效预测位置都计算交叉熵。

### 2. Diffusion 的训练目标

随机采样一个噪声时间步，假设 `t = 0.4`。

以 40% 的概率随机遮盖每个 Token，假设遮住了 B 和 C。

```text:no-line-numbers
Input      A    [M]   [M]    D     E
           ↓     ↓     ↓     ↓
Target     B     C     D     E

Loss       ✓     ✓     ✗     ✗
```

注意，这里保留了刚才讲的 Shift Operation。

**只对被遮盖的目标 Token 计算损失。**

### 3. 为什么要乘以 1/t？

假设有 100 个可参与监督的 Token。

| Mask 概率 t | 期望遮盖数量 | Loss 权重 |
|---|---:|---:|
| 0.1 | 10 | 10 |
| 0.5 | 50 | 2 |
| 1.0 | 100 | 1 |

乘以 $1/t$，可以抵消不同噪声水平下参与监督的 Token 数量差异。

### 4. 完整训练代码 {#training-step}

将我们刚刚学习的三个技术点结合起来：

```python
# x0 是 [B, L] 的 Token ID 张量，示例原文为 A B C D E
B, L = x0.shape

# ① 随机加噪
t = 1 - torch.rand(B, 1, device=x0.device)
mask = torch.rand(B, L, device=x0.device) < t
xt = torch.where(mask, MASK_ID, x0)

# ② 双向 Attention（示意接口）
logits = model(xt, is_causal=False).logits

# ③ Shift Operation
pred = logits[:, :-1, :]
target = x0[:, 1:]
mask = mask[:, 1:]

# ④ 每个 Token 的交叉熵
ce = F.cross_entropy(
    pred.transpose(1, 2),
    target,
    reduction="none"
)

# ⑤ 只计算 Mask 位置，并进行时间加权
loss = (ce * mask / t).mean()

# ⑥ 更新模型
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

以上是标准线性 Mask 调度下的简化伪代码，省略了 BOS、Padding 等细节。这里先将未遮盖位置的损失置零，再对所有位置取平均；前面讲切片时的 `pred[mask]` 只用来展示哪些预测参与计算。

**回到同一个例子：** `A [M] [M] D E` 中，双向注意力让模型看见右边的 D、E；Shift 让 P1、P2 分别负责预测 B、C；去噪目标只对这两个被遮住的词计算加权交叉熵。

这三个操作是这条路线的基础，不是所有 dLLM 的硬性要求。不同转换方案可对照[通用综述 §3.2](./survey.md#ar-to-diffusion)。