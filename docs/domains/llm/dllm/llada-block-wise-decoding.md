---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
title: '02. Block-wise Decoding 与解码步数分配'
summary: '它均匀分配的是每一步需要确定（Unmask）的 Token 数量，而不是需要预测（Predict）的 Mask 数量。'
---

好，我们继续阅读 Vanilla LLaDA 的 `generate.py`。

上一节已经完成了初始化，这一节开始进入**扩散解码算法本身**。

# 第二章：Block-wise Decoding 与解码步数分配

文件：

```text
/gpfs/wy/Projects/LLaDA/generate.py
```

[GitHub 对应源码](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py#L127-L141)

这一节主要阅读两段代码：

- 第127–141行：Block 划分与去噪循环。
- 第22–40行：`get_num_transfer_tokens()`。

我们需要彻底理解三个问题：

1. LLaDA 如何划分生成区域？
2. LLaDA 如何决定每轮生成多少个 Token？
3. LLaDA 如何控制并行解码程度？

---

# 1. 回顾当前 Tensor 状态

继续沿用上一节的参数：

```python
batch_size = 3
prompt_length = 64

gen_length = 128
block_length = 32
steps = 128
```

当前已经执行完：

```python
x = torch.full(
    (prompt.shape[0], prompt.shape[1] + gen_length),
    mask_id,
    dtype=torch.long
).to(model.device)

x[:, :prompt.shape[1]] = prompt.clone()
```

此时：

```python
x.shape
# torch.Size([3, 192])
```

对应：

```text
                  Prompt                  Generation
              ←──── 64 ────→←────────────── 128 ──────────────→

Batch 0       [P][P]...[P]  [M][M][M][M][M][M] .......... [M]
Batch 1       [P][P]...[P]  [M][M][M][M][M][M] .......... [M]
Batch 2       [P][P]...[P]  [M][M][M][M][M][M] .......... [M]
```

所有待生成的位置目前都是 Mask。

模型尚未执行任何一次前向传播。

---

# 2. 划分 Generation Blocks

第127–131行：

```python
assert gen_length % block_length == 0
num_blocks = gen_length // block_length

assert steps % num_blocks == 0
steps = steps // num_blocks
```

这是整个 Vanilla LLaDA 解码算法的第一个核心设计。

我们逐行来看。

## 2.1 检查生成长度是否可以整除块长度

```python
assert gen_length % block_length == 0
```

代入：

```python
assert 128 % 32 == 0
```

结果：

```python
True
```

为什么需要这个限制？

因为官方实现要求将整个生成区域划分为若干个**等长的 Block**。

例如：

```python
gen_length = 128
block_length = 32
```

可以划分成：

```text
32 + 32 + 32 + 32 = 128
```

但是如果：

```python
gen_length = 128
block_length = 30
```

就会得到：

```text
30 + 30 + 30 + 30 + 8 = 128
```

最后一个 Block 长度不一致。

当前代码没有专门处理这种残缺的 Block，所以直接通过 `assert` 限制。

注意，这是**当前采样代码的实现约束，而不是扩散语言模型在数学上必须满足的条件。**

---

## 2.2 计算 Block 数量

```python
num_blocks = gen_length // block_length
```

代入：

```python
num_blocks = 128 // 32
           = 4
```

因此，整个序列会被逻辑划分成：

```text
                    完整序列 x，长度为192

        Prompt          Block 0    Block 1    Block 2    Block 3
      ←─── 64 ───→     ←─ 32 ─→   ←─ 32 ─→   ←─ 32 ─→   ←─ 32 ─→

      [P][P]...[P]     [M]...[M]  [M]...[M]  [M]...[M]  [M]...[M]

位置   0          63    64    95   96   127   128  159   160  191
```

对应的 Python 索引关系：

| 区域 | 起始位置 | 结束位置（包含） | Python 切片 |
|---|---:|---:|---|
| Prompt | 0 | 63 | `x[:, 0:64]` |
| Block 0 | 64 | 95 | `x[:, 64:96]` |
| Block 1 | 96 | 127 | `x[:, 96:128]` |
| Block 2 | 128 | 159 | `x[:, 128:160]` |
| Block 3 | 160 | 191 | `x[:, 160:192]` |

注意，Python 切片是左闭右开区间。

比如：

```python
x[:, 64:96]
```

包含位置64到95，共32个 Token。

---

# 3. 为什么扩散语言模型还要划分 Block？

在继续阅读代码之前，我们需要理解作者为什么这样设计。

理论上，扩散语言模型可以在整个生成区域中进行并行去噪。

那为什么不直接让128个 Mask 一起参与解码？

这里涉及三种不同的生成范式。

## 3.1 Autoregressive Decoding

传统自回归生成，例如 Qwen。

```text
Step 0    [M][M][M][M][M][M][M][M]

Step 1    [A][M][M][M][M][M][M][M]

Step 2    [A][B][M][M][M][M][M][M]

Step 3    [A][B][C][M][M][M][M][M]

Step 4    [A][B][C][D][M][M][M][M]
```

特点：

- 严格从左到右。
- 标准贪心解码每次生成一个 Token。
- 后面的 Token 可以利用前面已经生成的内容。
- 可以精确复用历史 KV Cache。

## 3.2 Fully Diffusion Decoding

假设：

```python
gen_length = 8
block_length = 8
```

即整个生成区域只有一个 Block。

```text
Step 0    [M][M][M][M][M][M][M][M]

Step 1    [A][M][M][D][M][M][M][H]

Step 2    [A][M][C][D][M][F][M][H]

Step 3    [A][B][C][D][E][F][G][H]
```

特点：

- 可以在整个序列的任意位置解码。
- 可以同时确定多个 Token。
- 具有更高的潜在并行性。
- 但是不同位置的预测可能缺少彼此之间最新的条件信息。

例如，一个数学推理过程还没有确定中间计算结果，模型就已经提前确定了最终答案。

这个答案可能与随后生成的推理过程不一致。

## 3.3 Semi-Autoregressive Decoding

这就是我们当前使用的方式。

假设：

```python
gen_length = 8
block_length = 4
```

那么：

```text
              Block 0          Block 1
           ┌───────────┐   ┌───────────┐

Step 0     [M][M][M][M]    [M][M][M][M]

Step 1     [A][M][C][M]    [M][M][M][M]

Step 2     [A][B][C][D]    [M][M][M][M]

Step 3     [A][B][C][D]    [E][M][M][H]

Step 4     [A][B][C][D]    [E][F][G][H]
```

它结合了两者的特点：

- **Block 之间：按照从左到右的顺序生成。**
- **Block 内部：采用扩散方式，允许任意位置并行解码。**

可以理解为：

```text
               自回归方向
       ──────────────────────────→

       Block 0   Block 1   Block 2   Block 3
          │         │         │         │
          ↓         ↓         ↓         ↓
        并行        并行      并行       并行
        去噪        去噪      去噪       去噪
```

这也是为什么官方注释中写道：

```python
If less than gen_length, it means using
semi_autoregressive remasking.
```

### 一个非常重要的区别

这里所谓的 Semi-Autoregressive，限制的是**哪些位置允许被确定**，并不意味着 Attention 已经变成了 Causal Attention。

Vanilla LLaDA 仍然执行双向 Attention，包括未来的 Mask 位置。

这个区别非常重要。

---

# 4. 分配每个 Block 的去噪步数

继续看第130–131行：

```python
assert steps % num_blocks == 0

steps = steps // num_blocks
```

## 4.1 检查总步数是否可以均分

```python
assert steps % num_blocks == 0
```

代入：

```python
assert 128 % 4 == 0
```

成立。

说明每一个 Block 都可以被分配相同数量的去噪步骤。

---

## 4.2 计算每个 Block 的 Steps

```python
steps = steps // num_blocks
```

代入：

```python
steps = 128 // 4
      = 32
```

注意，这里有一个非常容易忽略的编程细节。

**作者直接覆盖了原来的 `steps` 变量。**

执行之前：

```python
steps = 128  # 整个序列的总去噪步数
```

执行之后：

```python
steps = 32   # 每个 Block 的去噪步数
```

如果是我来编写这段代码，会更倾向于：

```python
total_steps = 128

steps_per_block = total_steps // num_blocks
```

这样语义更加清晰。

但是阅读官方代码时，我们必须记住，从第131行开始，后面出现的 `steps` 都已经指代每个 Block 内部的步数。

---

## 4.3 当前完整的计算关系

定义：

- \(G\)：生成长度 `gen_length`
- \(B_l\)：Block 长度 `block_length`
- \(T\)：总去噪步数 `steps`
- \(N\)：Block 数量
- \(S\)：每个 Block 的去噪步数

那么：

$$
N=\frac{G}{B_l}
$$

$$
S=\frac{T}{N}
$$

代入：

$$
N=\frac{128}{32}=4
$$

$$
S=\frac{128}{4}=32
$$

最终：

| Block | Mask 数量 | 分配的去噪步数 |
|---|---:|---:|
| Block 0 | 32 | 32 |
| Block 1 | 32 | 32 |
| Block 2 | 32 | 32 |
| Block 3 | 32 | 32 |
| 合计 | 128 | 128 |

所以平均每一步确定的 Token 数量为：

$$
K=\frac{B_l}{S}
$$

进一步代入：

$$
K=\frac{B_l}{T/(G/B_l)}
$$

化简：

$$
\boxed{K=\frac{G}{T}}
$$

这是一个非常值得注意的结论。

**对于原始 LLaDA 的均匀解码调度，在初始生成位置均为 Mask、满足整除约束的情况下，平均每轮计划解码的 Token 数量由生成长度和总去噪步数决定，而不是由 Block Length 决定。**

---

# 5. Block Length 和 Steps 分别控制什么？

这里我们专门讨论一下，因为它和后面做推理加速实验直接相关。

## 5.1 固定 Block Length，改变 Steps

假设：

```python
gen_length = 128
block_length = 32
```

改变总步数：

| 总 Steps | Block 数量 | 每个 Block 的 Steps | 平均每步解码 Token 数 |
|---:|---:|---:|---:|
| 128 | 4 | 32 | 1 |
| 64 | 4 | 16 | 2 |
| 32 | 4 | 8 | 4 |
| 16 | 4 | 4 | 8 |
| 8 | 4 | 2 | 16 |
| 4 | 4 | 1 | 32 |

可以看到，随着 Steps 减少：

- 每次需要并行确定更多 Token。
- 模型前向次数减少。
- 生成速度具有提升空间。
- 同一轮预测之间缺少更新条件信息，可能造成质量下降。

这就是扩散语言模型中非常基础的 Speed-Quality Trade-off。

---

## 5.2 固定 Steps，改变 Block Length

假设：

```python
gen_length = 128
steps = 32
```

改变 Block Length：

| Block Length | Block 数量 | 每块 Steps | 平均每步解码 Token 数 |
|---:|---:|---:|---:|
| 128 | 1 | 32 | 4 |
| 64 | 2 | 16 | 4 |
| 32 | 4 | 8 | 4 |
| 16 | 8 | 4 | 4 |
| 8 | 16 | 2 | 4 |
| 4 | 32 | 1 | 4 |

你会发现，平均每步解码数量没有发生变化。

但是可供选择的位置范围发生了变化。

例如：

```python
block_length = 128
```

第一轮：

```text
从128个候选位置中选择置信度最高的4个。
```

而：

```python
block_length = 16
```

第一轮：

```text
从16个候选位置中选择置信度最高的4个。
```

这两种策略虽然都生成4个 Token，但是它们选择的 Token 可能完全不同，最终生成轨迹也可能完全不同。

因此：

| 参数 | 核心控制对象 |
|---|---|
| `gen_length` | 总共需要生成多少个位置 |
| `steps` | 平均每轮需要确定多少个位置 |
| `block_length` | 当前允许从多大的位置范围内选择 |

**Steps 控制解码并行度，Block Length 控制解码自由度与空间范围。**

---

# 6. 进入外层 Block 循环

第133–141行：

```python
if end_think_context_start is None:
    end_think_context_start = prompt.shape[1]

if end_think_total_gen_length is None:
    end_think_total_gen_length = gen_length

for num_block in range(num_blocks):

    block_mask_index = (
        x[:,
          prompt.shape[1] + num_block * block_length:
          prompt.shape[1] + (num_block + 1) * block_length:
        ] == mask_id
    )

    num_transfer_tokens = get_num_transfer_tokens(
        block_mask_index,
        steps
    )

    for i in range(steps):
```

前面的 `end_think` 是后续扩展功能，当前参数下不影响我们的普通生成路径，暂时跳过。

重点看：

```python
for num_block in range(num_blocks):
```

代入：

```python
for num_block in range(4):
```

意味着：

```python
num_block = 0
num_block = 1
num_block = 2
num_block = 3
```

每次处理一个生成块。

整个生成过程实际上有两层循环：

```python
for num_block in range(4):

    for i in range(32):

        logits = model(x).logits
```

因此，在 `cfg_scale=0` 的当前配置下，正常完成整个生成过程需要：

$$
4\times32=128
$$

次模型前向调用。

---

# 7. 获取当前 Block 的 Mask 位置

第139行：

```python
block_mask_index = (
    x[:,
      prompt.shape[1] + num_block * block_length:
      prompt.shape[1] + (num_block + 1) * block_length:
    ] == mask_id
)
```

这一行虽然看起来很长，但本质上就是两个操作：

1. 从完整序列中切出当前 Block。
2. 判断每个位置是不是 Mask Token。

---

## 7.1 拆解位置索引

为了便于理解，把原始代码等价拆分成：

```python
block_start = (
    prompt.shape[1]
    + num_block * block_length
)

block_end = (
    prompt.shape[1]
    + (num_block + 1) * block_length
)

block_tokens = x[:, block_start:block_end]

block_mask_index = (block_tokens == mask_id)
```

### 第一个 Block

```python
num_block = 0
```

代入：

```python
block_start = 64 + 0 * 32
            = 64

block_end = 64 + 1 * 32
          = 96
```

因此：

```python
block_tokens = x[:, 64:96]
```

Shape 变化：

```python
x.shape
# [3, 192]

block_tokens.shape
# [3, 32]
```

可视化：

```text
      Prompt         Block 0      Block 1      Block 2      Block 3

      [P]...[P]      [M]...[M]    [M]...[M]    [M]...[M]    [M]...[M]
                     └───────┘
                     x[:,64:96]
```

### 第二个 Block

当：

```python
num_block = 1
```

那么：

```python
block_start = 64 + 1 * 32 = 96

block_end = 64 + 2 * 32 = 128
```

对应：

```python
block_tokens = x[:, 96:128]
```

依次类推。

---

## 7.2 判断哪些位置是 Mask

```python
block_mask_index = (block_tokens == mask_id)
```

假设：

```python
mask_id = 126336
```

当前 Block 的所有位置都没有解码：

```python
block_tokens = [
    [126336, 126336, 126336, ...],
    [126336, 126336, 126336, ...],
    [126336, 126336, 126336, ...]
]
```

那么：

```python
block_mask_index = [
    [True, True, True, ...],
    [True, True, True, ...],
    [True, True, True, ...]
]
```

Shape：

```python
block_mask_index.shape
# [3, 32]

block_mask_index.dtype
# torch.bool
```

此时它记录了每个请求在当前 Block 中，还有哪些位置需要生成。

从显存操作来看：

```python
block_tokens = x[:, 64:96]
```

这是普通切片，通常只是创建一个共享原始存储的 View，不需要复制整个 Token Tensor。

而：

```python
block_mask_index = (block_tokens == mask_id)
```

会执行一次逐元素比较，并产生新的 Bool Tensor。

---

# 8. 核心函数：get_num_transfer_tokens()

现在我们终于遇到了第一个真正决定解码策略的函数。

第140行：

```python
num_transfer_tokens = get_num_transfer_tokens(
    block_mask_index,
    steps
)
```

请跳转到第22行。

完整源码：

```python
def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is
    uniformly discretized into steps intervals.

    Furthermore, because LLaDA employs a linear
    noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned
    at each step should be consistent.

    This function is designed to precompute the
    number of tokens that need to be transitioned
    at each step.
    '''

    mask_num = mask_index.sum(
        dim=1,
        keepdim=True
    )

    base = mask_num // steps

    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(
        mask_num.size(0),
        steps,
        device=mask_index.device,
        dtype=torch.int64
    ) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens
```

## 8.1 这个函数的核心目的是什么？

一句话：

**在进入去噪循环之前，提前确定当前 Block 中每一步需要生成多少个 Token。**

注意，是提前确定。

甚至此时模型还没有执行前向传播。

它不知道：

- 当前问题有多困难；
- 模型对哪些位置比较确定；
- 哪些 Token 之间存在依赖关系；
- 哪些位置适合同时生成。

它只知道：

```python
当前有多少个 Mask
总共允许多少步
```

然后近似均匀地进行分配。

---

## 8.2 为什么采用均匀分配？

先看原作者的注释：

> In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.

在反向去噪过程中，将时间区间 \([0,1]\) 均匀离散化。

> Furthermore, because LLaDA employs a linear noise schedule, the expected number of tokens transitioned at each step should be consistent.

由于 LLaDA 采用线性噪声调度，每一步发生状态转移的期望 Token 数量应该保持一致。

可以这样理解。

假设我们有100个 Token，采用线性的 Mask 比例调度。

正向加噪过程：

```text
t = 0.0     0 个 Mask
t = 0.2    20 个 Mask
t = 0.4    40 个 Mask
t = 0.6    60 个 Mask
t = 0.8    80 个 Mask
t = 1.0   100 个 Mask
```

这里表示期望数量，而非每次随机加噪都恰好如此。

反向去噪过程：

```text
t = 1.0   100 个 Mask
             ↓ 确定20个
t = 0.8    80 个 Mask
             ↓ 确定20个
t = 0.6    60 个 Mask
             ↓ 确定20个
t = 0.4    40 个 Mask
             ↓ 确定20个
t = 0.2    20 个 Mask
             ↓ 确定20个
t = 0.0     0 个 Mask
```

这就是原始 `get_num_transfer_tokens()` 均匀分配策略背后的动机。

它把这种期望数量落实成了确定性的整数解码计划。

---

# 9. 逐行拆解 get_num_transfer_tokens()

## 9.1 统计每个请求的 Mask 数量

```python
mask_num = mask_index.sum(
    dim=1,
    keepdim=True
)
```

当前输入：

```python
mask_index.shape
# [3, 32]
```

其中：

```python
True  = 1
False = 0
```

因此，沿着 `dim=1` 求和：

```python
mask_num = tensor([
    [32],
    [32],
    [32]
])
```

Shape 变化：

```text
[3, 32]
    │
    │ sum(dim=1, keepdim=True)
    ▼
[3, 1]
```

为什么需要：

```python
keepdim=True
```

因为后面需要利用 PyTorch 的 Broadcasting 机制，将每个请求的基础解码数量扩展到所有时间步。

后面马上就会看到。

---

## 9.2 计算每一步的基础解码数量

```python
base = mask_num // steps
```

当前：

```python
mask_num = tensor([
    [32],
    [32],
    [32]
])

steps = 32
```

结果：

```python
base = tensor([
    [1],
    [1],
    [1]
])
```

Shape：

```python
base.shape
# [3, 1]
```

表示每个请求、每个去噪步骤，至少计划确定1个 Token。

---

## 9.3 计算不能整除的剩余 Token

```python
remainder = mask_num % steps
```

代入：

```python
remainder = 32 % 32
          = 0
```

结果：

```python
remainder = tensor([
    [0],
    [0],
    [0]
])
```

当前配置不存在余数。

但我们来看一个不能整除的例子。

假设：

```python
mask_num = 32
steps = 6
```

这里的6指每个 Block 的去噪步数，对应整个四块序列总共24步。

那么：

```python
base = 32 // 6
     = 5

remainder = 32 % 6
          = 2
```

意味着：

```text
每一步先分配5个 Token。

6 × 5 = 30

还剩2个 Token。
```

这两个额外的 Token 会被分配到前两个时间步。

最终：

```python
[6, 6, 5, 5, 5, 5]
```

总数：

```python
6 + 6 + 5 + 5 + 5 + 5 = 32
```

---

## 9.4 构建完整的解码计划 Tensor

```python
num_transfer_tokens = torch.zeros(
    mask_num.size(0),
    steps,
    device=mask_index.device,
    dtype=torch.int64
) + base
```

我们继续使用：

```python
batch_size = 3
steps = 6
```

首先：

```python
mask_num.size(0)
# 3
```

因此：

```python
torch.zeros(3, 6)
```

得到：

```python
tensor([
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0]
])
```

然后加上：

```python
base = tensor([
    [5],
    [5],
    [5]
])
```

此时发生 Broadcasting：

```text
     zeros                 base

     [3, 6]       +        [3, 1]

                     ↓ Broadcasting

     [3, 6]       +        [3, 6]

                     ↓

                  [3, 6]
```

最终：

```python
num_transfer_tokens = tensor([
    [5, 5, 5, 5, 5, 5],
    [5, 5, 5, 5, 5, 5],
    [5, 5, 5, 5, 5, 5]
])
```

这也解释了为什么刚才需要：

```python
keepdim=True
```

如果不保留维度：

```python
base.shape = [3]
```

那么：

```python
[3, 6] + [3]
```

按照 Broadcasting 的尾部维度对齐规则，6和3不匹配，会报错。

---

## 9.5 分配剩余的 Token

```python
for i in range(mask_num.size(0)):

    num_transfer_tokens[i, :remainder[i]] += 1
```

注意：

这里的 `i` 表示 **Batch 内请求编号**，并不是去噪时间步。

当前：

```python
remainder = tensor([
    [2],
    [2],
    [2]
])
```

第一次循环：

```python
i = 0
```

执行：

```python
num_transfer_tokens[0, :2] += 1
```

变化：

```python
[5, 5, 5, 5, 5, 5]
```

变成：

```python
[6, 6, 5, 5, 5, 5]
```

完整执行后：

```python
num_transfer_tokens = tensor([
    [6, 6, 5, 5, 5, 5],
    [6, 6, 5, 5, 5, 5],
    [6, 6, 5, 5, 5, 5]
])
```

最后：

```python
return num_transfer_tokens
```

---

# 10. 返回主函数

回到第140行：

```python
num_transfer_tokens = get_num_transfer_tokens(
    block_mask_index,
    steps
)
```

继续使用官方原始示例配置：

```python
batch_size = 3

gen_length = 128
block_length = 32

total_steps = 128
steps = 32
```

最终返回：

```python
num_transfer_tokens.shape
# [3, 32]
```

具体内容：

```python
tensor([
    [1, 1, 1, 1, 1, ..., 1],
    [1, 1, 1, 1, 1, ..., 1],
    [1, 1, 1, 1, 1, ..., 1]
])
```

行表示不同请求，列表示不同去噪时间步。

```text
                       Denoising Steps

               0    1    2    3    4   ...   31

Batch 0        1    1    1    1    1   ...    1

Batch 1        1    1    1    1    1   ...    1

Batch 2        1    1    1    1    1   ...    1
```

后面进行 Token 选择时，会使用：

```python
num_transfer_tokens[j, i]
```

其中：

- `j`：第几个请求。
- `i`：当前 Block 内的第几轮去噪。

例如：

```python
num_transfer_tokens[2, 15]
```

表示第3个请求在当前 Block 第16次去噪时，需要确定多少个 Token。

---

# 11. 从算法研究角度重新审视这段代码

现在，我们还没有执行任何一次 Transformer Forward。

但是 Vanilla LLaDA 已经确定了整个 Block 的解码数量计划。

这意味着什么？

假设存在两个不同的请求。

### 请求 A：简单问题

```text
What is 1 + 1?
```

模型第一次前向后，可能有大量位置具备很高的置信度。

```python
confidence = [
    0.99, 0.98, 0.99, 0.97,
    0.96, 0.99, 0.98, 0.95
]
```

### 请求 B：复杂数学推理

模型第一次前向后，可能所有位置的置信度都比较低。

```python
confidence = [
    0.42, 0.31, 0.28, 0.51,
    0.22, 0.35, 0.41, 0.37
]
```

假设预先确定：

```python
K = 4
```

那么：

| | 请求 A | 请求 B |
|---|---:|---:|
| 置信度超过0.9的位置 | 8 | 0 |
| 计划提交数量 | 4 | 4 |
| 实际选择数量 | 4 | 4 |

即便模型对两个请求的确定程度完全不同，当前调度仍然要求它们确定相同数量的位置。

可能产生两个问题：

- 对于简单请求，本来可以一次生成更多 Token，却受到固定数量限制。
- 对于困难请求，模型尚未准备好，却被要求一次确定多个低置信度 Token。

这正是后续理解自适应解码算法的重要切入点。

## Vanilla LLaDA 与 Flash-dLLM 的第一次对比

| 维度 | Vanilla LLaDA | Flash-dLLM |
|---|---|---|
| 解码数量 | 预先计算 | 动态决定 |
| 控制参数 | `steps` | `threshold`、`gamma` |
| 是否依赖当前预测置信度决定数量 | 否 | 是 |
| 是否依赖置信度选择位置 | 是，当前策略下 | 是 |
| 是否提前确定总迭代次数 | 是 | 否 |
| 是否额外进行草稿验证 | 否 | 是 |

用数学形式表达。

Vanilla LLaDA：

$$
K_t=\operatorname{Schedule}(G,T,t)
$$

$$
S_t=\operatorname{TopK}(c_t,K_t)
$$

Flash-dLLM 的直接提交部分：

$$
K_t=
\max\left(
1,\sum_i\mathbb{1}[c_i^{(t)}\geq\tau]
\right)
$$

其中只考虑当前有效候选位置。

Flash 后面还会通过 Verification 进一步追加 Token。

**Vanilla 是先决定数量，再选择位置；Flash 是观察预测结果之后，再决定数量和位置。**

这就是我们目前从源码中看到的第一个核心算法差异。

---

# 12. 当前所有变量的状态

执行到第140行之后：

| 变量 | Shape / 数值 | 含义 |
|---|---|---|
| `prompt` | `[3,64]` | 原始输入 |
| `x` | `[3,192]` | 完整待去噪序列 |
| `attention_mask` | `[3,192]` | 有效位置 |
| `prompt_index` | `[3,192]` | 初始非 Mask 位置 |
| `gen_length` | 128 | 生成长度 |
| `block_length` | 32 | 每个 Block 长度 |
| `num_blocks` | 4 | Block 数量 |
| `steps` | 32 | 每个 Block 的去噪步数 |
| `num_block` | 0 | 当前第一个 Block |
| `block_mask_index` | `[3,32]` | 当前 Block 的 Mask 标记 |
| `num_transfer_tokens` | `[3,32]` | 每个请求、每轮的解码计划 |

到这里，模型仍然没有执行任何一次前向传播。

---

下一段终于要开始真正的神经网络计算了。

第141–158行：

```python
for i in range(steps):

    mask_index = (x == mask_id)

    block_start = prompt.shape[1] + num_block * block_length

    block_end = prompt.shape[1] + (num_block + 1) * block_length

    candidate_mask_index = mask_index.clone()

    candidate_mask_index[:, :block_start] = False

    candidate_mask_index[:, block_end:] = False

    if cfg_scale > 0.:
        ...
    else:
        logits = model(
            x,
            attention_mask=attention_mask
        ).logits
```

下一节最重要的问题是：

**既然当前只允许从32个位置中解码，而且每轮只确定1个 Token，那么为什么还要将完整的192个 Token 全部送入 Transformer 进行计算？**

这恰恰是我们理解 Flash-Cache 的起点。

准确地说，**它均匀分配的是每一步需要确定（Unmask）的 Token 数量，而不是需要预测（Predict）的 Mask 数量。**

这两个概念有本质区别。

假设8个 Mask，4个 Steps。

```python
num_transfer_tokens = [2, 2, 2, 2]
```

实际执行过程是：

| 轮次 | 剩余 Mask | 模型对 Mask 进行预测的数量 | 最终确定的数量 |
|---|---:|---:|---:|
| Step 1 | 8 | 8 | 2 |
| Step 2 | 6 | 6 | 2 |
| Step 3 | 4 | 4 | 2 |
| Step 4 | 2 | 2 | 2 |

第一轮模型实际上已经对全部8个 Mask 给出了预测结果，但是只保留置信度最高的2个。

剩下6个仍然保持 Mask 状态，等待下一轮重新预测。

对应源码：

```python
# 决定每轮确定多少个 Token
num_transfer_tokens = get_num_transfer_tokens(
    block_mask_index, steps
)

# 每轮仍然对完整序列执行前向
logits = model(x, attention_mask=attention_mask).logits

# 获得所有位置的预测词
x0 = torch.argmax(logits_with_noise, dim=-1)

# 只选择指定数量的高置信度位置
_, select_index = torch.topk(
    confidence[j],
    k=num_transfer_tokens[j, i]
)

# 写回选中的位置
x[transfer_index] = x0[transfer_index]
```

所以它叫 `transfer_tokens`，而不是 `predict_tokens`。

**Transfer 指的是从 Mask 状态转移到确定 Token 状态。**

至于模型每一轮的前向计算范围，Vanilla LLaDA 始终是完整序列，包括 Prompt、已经确定的 Token 和尚未确定的 Mask。
