---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
title: '01. Vanilla LLaDA 原始解码算法'
summary: 'Vanilla LLaDA 是先确定每一轮需要解码多少个 Token，再根据置信度决定解码哪些位置。'
---

已经将 **Vanilla LLaDA 官方完整仓库** Clone 到 TS1 上了。

- 官方仓库：[ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)
- Commit：`9182493`
- 完整 Git 历史：146 个提交
- 1760 个文件
- `generate.py` SHA-256 校验一致
- 未修改任何官方源码

现在我们的三个研究仓库已经齐全了。

```text
/gpfs/wy/Projects/
│
├── LLaDA/                         # 原始算法
│   └── generate.py
│
├── Flash-dLLM/                    # Flash 算法
│   └── llada/generate.py
│
├── Turbo-DLLM/                    # 我们的算法
│   └── src/turbo_dllm/generate_turbo.py
│
└── Flash-dLLM-Research/           # 环境、权重、历史实验
```

---

# 第一章：Vanilla LLaDA 原始解码算法

请打开：

```text
/gpfs/wy/Projects/LLaDA/generate.py
```

[GitHub 对应源码](https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/generate.py)

当前官方仓库已经加入了一些后续扩展功能，例如 iLLaDA、思考结束引导和变长生成。我们先忽略这些扩展，专注于最原始的扩散解码路径。

## 1. 整个文件的代码结构

| 行号 | 函数 | 功能 | 重要程度 |
|---|---|---|---|
| 8–19 | `add_gumbel_noise()` | 采样噪声 | ⭐⭐⭐ |
| 22–40 | `get_num_transfer_tokens()` | 决定每轮解码多少个 Token | ⭐⭐⭐⭐⭐ |
| 43–92 | 思考结束相关辅助函数 | 后续扩展功能 | 暂时跳过 |
| 95–200 | `generate()` | **原始扩散解码核心** | ⭐⭐⭐⭐⭐ |
| 204–227 | `var_generate()` | 逐块变长生成 | 后续再看 |
| 230–269 | `main()` | 模型加载与示例调用 | ⭐⭐ |

实际上，真正的核心算法只有一百行左右。

---

# 2. Vanilla LLaDA 的全局解码逻辑

在逐行阅读之前，我们先把它抽象成伪代码。

```python
def generate(model, prompt):

    # 初始化：Prompt + 全部 Mask
    x = initialize(prompt)

    # 划分生成块
    for block in blocks:

        # 决定每轮需要确定多少个 Token
        schedule = get_num_transfer_tokens()

        # 迭代去噪
        for step in steps:

            # 1. 整个序列进行模型前向
            logits = model(x)

            # 2. 预测每个位置的 Token
            x0 = argmax(logits)

            # 3. 计算预测置信度
            confidence = softmax(logits)

            # 4. 选择置信度最高的 K 个位置
            positions = topk(confidence, k)

            # 5. 将这些位置的预测结果写回
            x[positions] = x0[positions]

    return x
```

可以将其概括为：

```text
初始化全部 Mask
       │
       ▼
┌─────────────────────────────┐
│    Full Sequence Forward    │
│           ↓                 │
│    Predict All Tokens       │
│           ↓                 │
│    Calculate Confidence     │
│           ↓                 │
│    Select Top-K Positions   │
│           ↓                 │
│    Update Selected Tokens   │
└───────────┬─────────────────┘
            │
       当前块完成？
       否 ↺    是 ↓
              下一块
                │
           全部完成
                ↓
              输出
```

这里有一个与 Flash 非常重要的区别。

**Vanilla LLaDA 是先确定每一轮需要解码多少个 Token，再根据置信度决定解码哪些位置。**

而 Flash 的直接提交是根据置信度阈值动态决定这一轮解码多少个 Token。

这是两者在解码策略上的一个本质区别。

---

# 3. 从实际调用入口开始

先看第261行。

```python
out = generate(
    model,
    input_ids,
    attention_mask,
    steps=128,
    gen_length=128,
    block_length=32,
    temperature=0.,
    cfg_scale=0.,
    remasking='low_confidence'
)
```

这是官方 `main()` 给出的实际示例配置。

注意，当前我们先完全按照 Vanilla LLaDA 官方示例学习，不混入之前 Flash 实验的参数。

| 参数 | 实际值 | 含义 |
|---|---:|---|
| `steps` | 128 | 总去噪步数 |
| `gen_length` | 128 | 生成长度 |
| `block_length` | 32 | 每个生成块的长度 |
| `temperature` | 0 | 确定性选词 |
| `cfg_scale` | 0 | 不开启 CFG |
| `remasking` | low_confidence | 优先确定高置信度位置 |

这三个参数需要首先理解：

```python
steps = 128
gen_length = 128
block_length = 32
```

意味着：

```text
                         Generation = 128

             Block 0     Block 1     Block 2     Block 3
             ←─ 32 ─→    ←─ 32 ─→    ←─ 32 ─→    ←─ 32 ─→

[ Prompt ]  [MMMMMMMM]  [MMMMMMMM]  [MMMMMMMM]  [MMMMMMMM]
```

一共划分：

$$
N_{\text{blocks}}=\frac{128}{32}=4
$$

每个 Block 分配：

$$
N_{\text{steps per block}}=\frac{128}{4}=32
$$

每个 Block 有32个 Mask，需要经过32轮去噪。

因此当前配置下，每轮计划确定：

$$
K=\frac{32}{32}=1
$$

个 Token。

**也就是说，官方这个示例虽然是扩散语言模型，但每一轮只确定一个 Token。**

区别在于它不一定从左到右生成，而是可以在当前块内选择任意高置信度位置。

---

# 4. 正式进入 `generate()` 函数

第94–99行：

```python
@torch.no_grad()
def generate(
    model,
    prompt,
    attention_mask=None,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.,
    cfg_scale=0.,
    remasking='low_confidence',
    mask_id=126336,
    logits_eos_inf=False,
    confidence_eos_eot_inf=False,
    end_think_token_ids=None,
    end_think_logit_boost=0.,
    end_think_boost_power=2.,
    end_think_context_start=None,
    end_think_total_gen_length=None
):
```

这里重点关注输入 Tensor 的维度。

## 4.1 `prompt`

这是已经经过 Tokenization 的输入。

假设：

```python
batch_size = 3
prompt_length = 64
```

那么：

```python
prompt.shape
# torch.Size([3, 64])

prompt.dtype
# torch.int64
```

官方 `main()` 中恰好提供了3道数学题。

由于每道题的实际长度不同，Tokenizer 会通过左侧 Padding 将它们补齐。

例如：

```text
Question 0    [PAD][PAD][PAD][P₁][P₂][P₃][P₄][P₅]
Question 1    [PAD][P₁] [P₂] [P₃][P₄][P₅][P₆][P₇]
Question 2    [P₁] [P₂] [P₃] [P₄][P₅][P₆][P₇][P₈]
```

此时：

```python
prompt.shape = [B, L]
```

其中：

- \(B\)：Batch Size。
- \(L\)：Padding 后的 Prompt 长度。

## 4.2 `attention_mask`

用于标记哪些位置是有效输入，哪些位置是 Padding。

```python
attention_mask.shape = [B, L]
```

对应上面的例子：

```python
attention_mask = [
    [0, 0, 0, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1]
]
```

这里一定要区分三个概念：

| 名称 | 含义 |
|---|---|
| Padding Token | 为了对齐不同长度的输入而补充的位置 |
| Mask Token | 扩散模型中等待预测的位置 |
| Attention Mask | 控制哪些输入位置参与 Attention 的标记 |

**Mask Token 不代表该位置不能参与 Attention。**

恰恰相反，LLaDA 中大量尚未解码的 Mask Token 也会参与双向 Attention 计算。

---

# 5. 初始化生成序列（第114–125行）

## 5.1 兼容性检查

```python
base_model = getattr(model, 'module', model)

model_name = getattr(
    getattr(base_model, 'config', None),
    '_name_or_path',
    ''
)

if 'illada' in model_name.lower():
    assert prompt.shape[0] == 1, \
        'iLLaDA currently does not support padded batch generation.'
```

这是后续增加的 iLLaDA 兼容性检查。

```python
getattr(model, 'module', model)
```

等价于：

```python
if hasattr(model, 'module'):
    base_model = model.module
else:
    base_model = model
```

主要用于兼容被其他模块包装过的模型。

我们当前研究普通 LLaDA，可以暂时跳过。

---

## 5.2 创建全部为 Mask 的 Tensor ⭐

第119行：

```python
x = torch.full(
    (prompt.shape[0], prompt.shape[1] + gen_length),
    mask_id,
    dtype=torch.long
).to(model.device)
```

这是扩散语言模型真正开始生成的第一行核心代码。

代入参数：

```python
prompt.shape = [3, 64]

gen_length = 128

mask_id = 126336
```

等价于：

```python
x = torch.full(
    (3, 192),
    126336,
    dtype=torch.long
).to("cuda")
```

此时：

```python
x.shape
# [3, 192]
```

Tensor 的实际内容全部为126336。

```text
                 192 个位置
        ←─────────────────────────→

Batch 0 [M][M][M][M][M][M] ...... [M]
Batch 1 [M][M][M][M][M][M] ...... [M]
Batch 2 [M][M][M][M][M][M] ...... [M]
```

数学上：

$$
x\in\mathbb{Z}^{B\times(L+G)}
$$

其中：

- \(B=3\)
- \(L=64\)
- \(G=128\)

注意，此时 `x` 里面存储的是 **Token ID，不是 Embedding，也不是 Hidden States**。

每个位置只存储一个整数。

---

## 5.3 将 Prompt 写入生成序列 ⭐

第120行：

```python
x[:, :prompt.shape[1]] = prompt.clone()
```

拆开来看：

```python
x[:, :64] = prompt.clone()
```

其中：

```python
:
```

表示所有 Batch。

```python
:64
```

表示每个请求的前64个位置。

因此：

```python
x[:, :64].shape
# [3, 64]
```

恰好与：

```python
prompt.shape
# [3, 64]
```

一致。

赋值之前：

```text
x:

[M][M][M][M][M][M] ... [M]
```

赋值之后：

```text
             Prompt                       Generation
       ←────── 64 ──────→←──────────────── 128 ────────────────→

Batch 0 [P][P] ... [P][P] [M][M][M][M][M][M] ............ [M]
Batch 1 [P][P] ... [P][P] [M][M][M][M][M][M] ............ [M]
Batch 2 [P][P] ... [P][P] [M][M][M][M][M][M] ............ [M]
```

此时：

```python
x.shape = [3, 192]
```

形状没有发生变化，只是前64个位置的内容被替换了。

为什么使用：

```python
prompt.clone()
```

它会创建一份独立的 Tensor 副本。不过对于这里的普通切片赋值，赋值操作本身已经会复制数据，所以在当前场景下这个额外的 `clone()` 通常是可以省略的。

---

## 5.4 扩展 Attention Mask

第122–123行：

```python
if attention_mask is not None:

    attention_mask = torch.cat([
        attention_mask,

        torch.ones(
            (prompt.shape[0], gen_length),
            dtype=attention_mask.dtype,
            device=model.device
        )

    ], dim=-1)
```

原本：

```python
attention_mask.shape
# [3, 64]
```

但是现在：

```python
x.shape
# [3, 192]
```

两者长度不一致，所以必须扩展 Attention Mask。

新增：

```python
torch.ones((3, 128))
```

然后沿最后一个维度拼接：

```text
原始 Attention Mask      新增 Attention Mask

       [3,64]          +         [3,128]

                       ↓

                    [3,192]
```

用一个小例子表示：

```text
x:

[PAD][PAD][P₁][P₂][P₃] [M][M][M][M][M]

attention_mask:

[ 0 ][ 0 ][ 1][ 1][ 1] [1][1][1][1][1]
```

**注意，新增的生成区域全部填的是1，而不是0。**

这是为什么？

因为这些 Mask Token 虽然还不知道真实的词值，但它们是有效的序列位置，需要参与模型的双向 Attention 计算。

这与 Padding Token 完全不同。

---

## 5.5 记录 Prompt 位置

第125行：

```python
prompt_index = (x != mask_id)
```

这个操作返回一个 Bool Tensor。

假设：

```python
x = [
    [101, 205, 309, 126336, 126336, 126336]
]
```

那么：

```python
prompt_index = [
    [True, True, True, False, False, False]
]
```

对应：

```text
             Prompt              Generation

x             P   P   P          M   M   M

prompt_index  T   T   T          F   F   F
```

Tensor Shape：

```python
prompt_index.shape
# [B, L + G]

prompt_index.dtype
# torch.bool
```

严格来说，这里识别的是初始化时所有非 Mask 位置，因此还会包括非 Mask ID 的 Padding 位置。

它主要用于后续 Classifier-Free Guidance：

```python
un_x = x.clone()
un_x[prompt_index] = mask_id
```

即构造一个去掉 Prompt 条件的输入。

由于当前：

```python
cfg_scale = 0.
```

所以后面不会进入这条分支。

---

# 6. 到目前为止的完整 Tensor 状态

执行完第125行之后：

| 变量 | Shape | 类型 | 含义 |
|---|---|---|---|
| `prompt` | `[3,64]` | int64 | 原始输入 Token |
| `x` | `[3,192]` | int64 | 完整待去噪序列 |
| `attention_mask` | `[3,192]` | 通常为 int64 | 有效位置标记 |
| `prompt_index` | `[3,192]` | bool | 初始非 Mask 位置 |

可视化：

```text
                     Prompt            Generation
                  ←────64────→    ←──────128──────→

x                 [P][P]...[P]    [M][M][M] ... [M]

attention_mask    [1][1]...[1]    [1][1][1] ... [1]

prompt_index      [T][T]...[T]    [F][F][F] ... [F]
```

这里为了简化展示，省略了 Padding。

到这里，我们还没有调用任何一次 Transformer Forward，仅仅完成了扩散解码的初始状态构建。

---

**下一段就是原始 LLaDA 解码算法的第一个核心设计：**

```python
assert gen_length % block_length == 0

num_blocks = gen_length // block_length

assert steps % num_blocks == 0

steps = steps // num_blocks
```

以及：

```python
num_transfer_tokens = get_num_transfer_tokens(
    block_mask_index,
    steps
)
```

它决定了一个非常重要的问题：

**扩散语言模型究竟是如何控制并行解码程度的？为什么有时候一次只生成1个 Token，有时候却可以并行生成4个、8个甚至16个 Token？**

这个问题也是后面理解 Flash-dLLM 加速原理的基础。
