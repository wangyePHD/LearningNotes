---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
summary: 'Flash-Cache：降低每次迭代的计算成本。Flash-Verify：增加每次迭代生成的 Token，减少总迭代次数。'
---

# Flash-dLLM 源码阅读

[← dLLM 专区](./) · [官方源码 · a667345](https://github.com/VILA-Lab/Flash-dLLM/tree/a667345f5746bb74f060c87bae5997fc3de9710c/llada) · [推理主循环](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L192-L472)

先看全局逻辑。以 LLaDA-1.5 跑 GSM8K 为例，沿着 `verify=True` 的路径，跟踪一个请求从输入 Prompt 到返回答案的全过程。下文的窗口大小和阈值是这组实验的参数，不是函数默认值。

## 一、Flash-dLLM 到底做了什么？

Flash-dLLM 没有重新训练 LLaDA。它改变了推理时**每轮计算哪些位置**，以及**算完后可以确定哪些词**。

$$
T_{\text{total}}=\sum_{t=1}^{N_{\text{iter}}}T_{\text{iteration}}^{(t)}
$$

- **[Flash-Cache](#flash-cache)** 降低单轮成本：只更新一部分位置，其余位置复用历史 KV。
- **Flash-Verify** 争取减少迭代次数：直接提交高置信度词后，再验证剩余草稿，尝试一次多提交几个词。验证本身需要额外一次前向，能否提速取决于省下的迭代是否抵得过这次开销。
- **连续批处理** 处理不同请求的进度差异：一个请求结束，就把下一道题放进空出的槽位，不等整批同时结束。

## 二、整个项目的软件架构

| 层级 | 核心文件 | 它决定什么？ |
|---|---|---|
| 评测层 | `eval_llada.py` | 怎么组织问题、分词、调用生成函数、返回答案？ |
| 解码算法层 | `generate.py` | 下一轮计算哪些位置？哪些词现在写入，哪些只当草稿？ |
| 模型结构层 | `model/modeling_llada.py` | Token ID 如何经过 Embedding、Transformer 和 LM Head 得到 logits？ |
| GPU 算子层 | `flash_cache_triton.py` | 怎样执行 QKV 投影、RoPE、缓存读写与 Attention？ |

研究解码策略，先读 `generate.py`。要判断一个策略究竟省掉了什么计算，再沿 `model()` 进入底层算子。

## 三、从 Shell 脚本到 GPU 的完整调用链

```text
eval_gsm8k.sh
└── accelerate launch eval_llada.py
    └── lm-evaluation-harness
        ├── LLaDAEvalHarness.__init__()        加载模型和 Tokenizer
        └── LLaDAEvalHarness.generate_until()  构造 prompts，分词
            └── generate_with_Flash_dLLM()
                ├── 初始化 Token、位置表、每层 KV Cache
                └── while True
                    ├── model()  普通前向，更新持久 KV，预测草稿
                    ├── 直接提交高置信度词
                    ├── model()  临时前向，验证剩余草稿
                    ├── 追加通过验证的词
                    ├── 选择下轮查询位置，或结束请求并补槽
                    └── 所有请求结束后返回 responses
```

两次 `model()` 使用同一套权重。区分它们最直接的方法是看传入的 `lengths` 列表最后一项：普通前向为 `False`，验证前向为 `True`。外层配置 `verify=True` 表示启用第二次前向，不表示两次调用都走验证内核。

| 断点 | 看什么 |
|---|---|
| [eval_llada.py:50–123](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/eval_llada.py#L50-L123) | 评测类和模型初始化 |
| [eval_llada.py:285–358](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/eval_llada.py#L285-L358) | `generate_until()` 收集所有请求，第 341 行进入生成函数 |
| [generate.py:62–191](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L62-L191) | 初始化槽位、位置表、RoPE 和各层缓存 |
| [generate.py:192–253](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L192-L253) | 第 198 行普通前向，随后排序并直接提交 |
| [generate.py:254–362](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L254-L362) | 构造验证输入，第 301 行验证前向，随后按累积概率接受草稿 |
| [generate.py:363–472](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L363-L472) | 选择下轮查询、判断结束、补槽、重新打包 |

## 四、先理解 Vanilla LLaDA 的推理过程

假设 Prompt 有 4 个词，要生成 8 个词。`M` 表示 Mask。为了与 Flash 对比，下面用 0.9 阈值举例；原始 LLaDA 也可以预先安排每轮解码数量。

```text
初始输入   [P₁][P₂][P₃][P₄]  [M][M][M][M][M][M][M][M]
预测词                         A   B   C   D   E   F   G   H
置信度                        .96 .31 .93 .42 .22 .98 .53 .15
直接提交   [P₁][P₂][P₃][P₄]  [A][M][C][M][M][F][M][M]
```

只有 A、C、F 三个位置的 Token ID 发生了变化。但如果下一轮仍将整个序列送进 Transformer，另外九个位置也要重新执行归一化、QKV 投影、Attention 和 FFN。能不能只算一部分？

## 五、Flash-Cache：为什么可以减少计算？ {#flash-cache}

> 按第一轮、第二轮梳理的流程与具体数字见 [Flash-Cache：第一轮与第二轮](./flash-cache.md)。

**局部更新，全局读取。** Vanilla LLaDA 每轮把完整序列 `x` 送进 Transformer。Flash 先选出本轮要更新的位置，只把这些位置的 Token ID 打包成 `x_query`。每层用它们算出新的 Q、K、V，把 K、V 写回原地址，再让这些 Q 读取该请求的整段 KV。

为什么不能一直用旧 KV？假设位置 858 刚从 Mask 变成了一个词。写入 `x[858]` 改变了 Token ID，但持久缓存里还是此前根据 Mask 算出的 KV。其他位置即使词值不变，也可能在双向 Attention 中读到这个新词，进而改变后续层的 KV。**只刷新部分位置能省计算，但复用旧 KV 会引入近似误差。**

### 第一轮：`x_query` 里到底装了什么？

沿用两个槽位的例子：Prompt 分别长 850、720，`gen_length=512`，`block_m=16`，`block_n=128`。先看 [generate.py:76–133](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L76-L133)。`x` 最初是一个全为 Mask 的一维 Tensor。槽 0 写入前 850 个 Prompt Token，再将末尾 46 个位置填为 EOS，中间自然留下 512 个 Mask。

```text
槽 0 的物理地址   0              850        866             1362     1408
                 | Prompt × 850 | Mask × 16 | 其余 Mask × 496 | EOS × 46 |
首次查询类型      |    Tracked   |  Masked   |          Tracked          |
```

`max_length=1408` 是每个槽位的存储跨度；`seqlen_k[j]` 是该请求实际读取的、按 128 对齐的 KV 长度。`num_decoded[j]` 初始等于 Prompt 长度。`full_pos[j]` 存的是全局物理地址，初始按原文顺序排列。

```python
# generate.py:125–133，首次装入请求
query_masked_pos.append(
    full_pos[j, num_decoded[j] : num_decoded[j] + block_m],
)
query_tracked_pos.append(
    torch.cat([
        full_pos[j, : num_decoded[j]],
        full_pos[j, num_decoded[j] + block_m : seqlen_k[j]]
    ], dim=0)
)
```

两个列表装的都是**地址**。`Masked` 是本轮要选词的 16 个位置；`Tracked` 是本轮也要计算表示、写入 KV，但不直接选词的位置。第一轮缓存为空，不能跳过其余位置。未来 Mask 也能参与双向 Attention，只是不能在本轮直接提交。

| 槽位 | Masked 地址（左闭右开） | Tracked 地址（左闭右开） | 首次查询行数 |
|---|---|---|---:|
| 0 | `[850, 866)` | `[0, 850)`、`[866, 1408)` | 16 + 1392 = 1408 |
| 1 | `[2128, 2144)` | `[1408, 2128)`、`[2144, 2688)` | 16 + 1264 = 1280 |

[generate.py:167–168](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L167-L168) 先拼地址，再按地址取词：

```python
query_pos_flat = torch.cat(query_masked_pos + query_tracked_pos, dim=0)
x_query = x[query_pos_flat].unsqueeze(0)
```

```text
x 的物理存储     [槽 0：1408 个位置][槽 1：1408 个位置]           shape [2816]
x_query 的顺序   [M₀：16][M₁：16][T₀：1392][T₁：1264]           shape [1, 2688]
```

所以 `x_query` 不是 Attention 里的 Q，而是**这一轮送入模型的 Token ID**。两个请求的活动 Mask 都排在最前面，便于取出对应的 logits。Block Table 记录每个查询块属于哪个槽位、应读取哪段 KV，两个问题不会互相做 Attention。

### 第一轮前向：谁对谁算分，下一轮用谁的分数？

只看槽 0。第一次普通前向有 1408 个 Query，但**给历史位置打分的只有当前 16 个 Mask Query**。它们各自与槽 0 的 1408 个 Key 做点积。比如第一个 Mask 在物理位置 850，它对位置 100 的打分就是这一层、这个 Head 上的 `Q[850] · K[100]`，这里的下标指原文位置。

[flash_cache_triton.py:151–160](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/flash_cache_triton.py#L151-L160) 的执行顺序是：

```python
qk = tl.dot(q, k)
# 省略边界处理和地址计算
# tl.store(...) 将 qk 写入 S
qk = qk * softmax_scale
```

`S` 保存的是**缩放、Softmax 之前的 QK 点积**，不是词表概率，也不是归一化的注意力权重。沿着位置 100 这一列看，每个活动 Mask、每个 Head 都给它一个分数。

```python
# flash_cache_triton.py:614–615
if block_idx > 1:
    attn_scores += S.mean((0, 1)).view(-1)
```

这里的「每层」是**一次 `model()` 内部依次经过的 32 层 Transformer**。每层有自己的 Q 和 K。32 层都正常计算 Attention，但只有层编号 2–31 的分数参与这次统计。

```text
S：[16 个活动 Mask, 32 个 Head, 2 个槽位, 1408 个 Key 位置]
   → 对 Mask 和 Head 求平均：[2, 1408]
   → 按物理地址展平：[2816]
   → 跨层累加：每个位置得到一个 attn_scores 值
```

`attn_scores[100]` 回答的是「这一轮的 Mask 有多关注位置 100」，不是「位置 100 的 KV 已经过期多少」。作者用前者估计下一轮的刷新价值。排好下一轮查询后，[第 469 行](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L469) 会把分数清零，所以上面是跨层累加，不是跨轮累加。

### 从第一轮到第二轮：853 个已解码位置，怎么选出 64 个？

假设槽 0 在第一轮直接提交了位置 855、850，验证又追加了位置 858。此时 `num_decoded[0] = 850 + 2 + 1 = 853`。`x` 仍按原文顺序存放，变的是 `full_pos` 里的地址顺序：

```text
full_pos[0]  [0, 1, …, 849 | 855, 850 | 858] [其余待解码位置 …]
              850 个 Prompt    直接提交   验证追加 ↑
                                             顺位 853，下一段开始
```

看 [generate.py:363–381](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L363-L381)。开启 `verify=True` 时，执行到这里的 `keep_num` 已经是**验证追加数**，本例为 1，而不是本轮总提交数 3。

```python
decoded_ranks = attn_scores[full_pos[j, : num_decoded[j] - keep_num]].sort(dim=0, descending=False).indices
full_pos[j, : num_decoded[j] - keep_num] = full_pos[j, : num_decoded[j] - keep_num][decoded_ranks]
```

先用物理地址查分，再把前 `853 − 1 = 852` 个地址按分数升序排列。最后的 858 不参与排序。`track_num=4`、`block_m=16`，所以历史预算是 64，从已解码区域尾部取 `full_pos[0, 789:853]`：

```text
解码顺位       0 … 788       789 … 851        852
             [低分 789 个]  [高分 63 个]  [验证追加的 858]
                复用旧 KV    └────── 下一轮刷新 64 个 ──────┘
```

**顺位 852 存的是物理地址 858。** 刷新时要写回缓存的第 858 行，而不是第 852 行。直接提交的 855、850 和 Prompt 一起竞争前 63 个名额，并不保证入选。

接下来，`mask_num=4` 决定了未解码侧的范围。把上面的历史选择与未解码侧放在一起，就是下一轮普通前向的查询布局：

```text
            已解码区域                  未解码区域
   ──────────────────────────┬──────────────────────────────
   其余历史    选中的历史      当前 Mask    未来 Mask    远端 Mask
    复用 KV      更新 64        预测 16      更新 48      复用 KV
```

这是**解码顺位**上的划分，不是原文中的连续区间。`mask_num=4` 包括当前块，所以未来位置是 `4 × 16 − 16 = 48`，不是额外 64 个。

- `query_masked_pos`：16 个当前 Mask，参与本轮选词。
- `query_tracked_pos`：最多 64 个历史位置和 48 个未来位置，更新表示，不参加本轮直接选词。
- 其余位置不作为本轮 Query，但它们的 KV 仍可被读取。

### 第二轮：只算 128 个 Query，怎么保留完整上下文？

本例中，[第 466–467 行](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L466-L467) 再次拼接查询。单看槽 0，打包顺序为 `[当前 16][历史 64][未来 48]`。沿着位置 858 看：输入取的是 `x[858]` 中刚提交的词，每层都用原始位置做 RoPE，并将该位置的新 KV 写回这一层缓存的第 858 行。

```python
# 单层示意：省略归一化、残差等细节，pos 为选中位置的物理地址
Q_new, K_new, V_new = projection(X_selected)
Q_new, K_new = apply_rope(Q_new, K_new, pos)
K_cache[pos] = K_new
V_cache[pos] = V_new
output = attention(Q_new, K_cache, V_cache)
```

槽 0 仍保有 1408 行 KV，其中 128 行刚更新，其他行沿用旧值。只有选中的 128 个位置继续经过这一层的 FFN。忽略 Batch 和 Head 维度，Attention 分数矩阵由 `1408 × 1408` 变为：

$$
Q_{\text{selected}}K_{\text{cache}}^\top
\in \mathbb R^{128\times1408}.
$$

在这个例子中，Attention 分数矩阵的元素数量降到原来的 `1/11`。选中位置以外的 FFN 等计算也省掉了。但 KV 读取、验证、首次预填充和调度仍有成本，不能据此推断端到端加速 11 倍。

### Triton 还省掉了哪些显存读写？

上面的伪代码把投影、RoPE、缓存写入分开写，便于理解。若分别启动 Kernel，中间结果就需要写到 GPU 显存（HBM），再由下一个 Kernel 读回来。Flash 把这三步合并到 [`_flash_qkv_proj_cache_fwd`](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/flash_cache_triton.py#L16-L100) 中。

```text
分开执行：投影 → 写回/读出中间结果 → RoPE → 写回/读出中间结果 → 写入 KV Cache
融合执行：在片上完成投影和 RoPE → 按原始地址直接写入 KV Cache
```

```python
# flash_cache_triton.py:49、97–100。pos 是原始位置，不是打包顺序。
offs_k = pos[:, None] * D_MODEL + offs_h[None, :]
tl.store(K + offs_k, rk1, mask=q_mask[:, None])
tl.store(K + offs_k + HALF, rk2, mask=q_mask[:, None])
tl.store(V + offs_k, acc_v1, mask=q_mask[:, None])
tl.store(V + offs_k + HALF, acc_v2, mask=q_mask[:, None])
```

后续 Attention 仍由[单独的 Kernel](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/flash_cache_triton.py#L561-L607) 执行。论文 §2.2 报告融合优化在 RTX 3090 上带来 1.37× 加速，这是作者的测量结果，不是本地 H800 的实测值。

**选择性刷新减少参与重算的位置数；算子融合减少这些位置在投影、RoPE 和缓存写入之间的显存读写。**

## 六、Flash-Verify：怎样一次生成更多 Token？

> 用「十五个苹果」看懂草稿行和复核行：[Flash-Verify：一次 Forward 怎样复核多个草稿词？](./flash-verify.md)

### 第一步：直接提交（Direct Commit）

换一个例子。活动窗口有 16 个 Mask，下面只展示其中 8 个，按原文位置排列：

```text
物理位置     0    1    2    3    4    5    6    7
预测词       A    B    C    D    E    F    G    H
置信度      .98  .85  .96  .81  .72  .93  .88  .52

降序排列     A    C    F    G    B    D    E    H
置信度      .98  .96  .93  .88  .85  .81  .72  .52
```

`threshold=0.9` 时直接提交 A、C、F。若没有词达到阈值，`keep_num = max(keep_num, 1)` 仍会推进一个。未被直接提交的预测保留在 `x_draft` 中。

### 第二步：并行验证（Verification）

现在已经确定了 A、C、F。对剩余候选 G、B、D、E、H，Flash 按置信度顺序验证原草稿词值，不按原文从左向右验证。

| 验证目标 | 除已提交词和缓存上下文外，可以看到哪些前序草稿？ |
|---|---|
| G | 无 |
| B | G |
| D | G、B |
| E | G、B、D |
| H | G、B、D、E |

关键是**同一个候选位置放入两次**：一次放草稿词，供后面的候选读取；一次保留 Mask，用来预测该位置。特殊 Attention Mask 控制每行可见的草稿，避免直接读到自己的答案。这样只需一次额外前向，不必串行调用五次模型。

```text
每个请求的临时验证输入，共 32 行：
[ 32 − 2S 个历史位置 ][ S 个草稿词 ][ S 个同位置的 Mask ]
```

`S` 最多为 `block_m // 2 = 8`。没有放进临时块的其他上下文，通过 `key_pos_flat` 从持久 KV 读取。

### 第三步：追加通过验证的词（Verified Commit）

[原始实现 · generate.py:318–331](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L318-L331) 从 Mask 视图的输出分布中，用 `gather` 取出**原草稿词**的概率。这里不是再做一次 `argmax` 重新选词。

```python
x0_p_verify = x0_p_verify.cumprod(dim=0)
keep_idx = (x0_p_verify >= gamma)
keep_num = keep_idx.sum().item()
```

设第 $i$ 个草稿词的验证概率为 $p_i$，接受条件是前缀累积概率 $P_k=\prod_{i=1}^{k}p_i\geq\gamma$。以 `gamma=0.8` 为例：

| 草稿 | 验证概率 | 累积概率 | 接受？ |
|---|---:|---:|---|
| G | 0.98 | 0.980 | 是 |
| B | 0.96 | 0.941 | 是 |
| D | 0.91 | 0.856 | 是 |
| E | 0.82 | 0.702 | 否 |
| H | 0.73 | 0.512 | 否 |

E 自己的概率是 0.82，仍然被拒绝，因为累积概率已经低于 0.8。后续乘上的概率不超过 1，所以只能接受一个连续前缀。最终直接提交 A、C、F，验证追加 G、B、D，共 6 个词。

### 两次模型前向有什么区别？

| 对比项 | Draft Forward | Verification Forward |
|---|---|---|
| 代码位置 | `generate.py:198` | `generate.py:301` |
| 目标 | 预测新词 | 验证旧草稿词值 |
| 常规每请求 Query 行数 | 最多 128 | 固定 32 |
| Attention | 双向 | 特殊验证 Mask |
| 持久 KV | 更新选中位置 | 不把临时 KV 直接写回 |
| 接受条件 | 单位置置信度 `threshold` | 前缀累积概率 `gamma` |
| 提交数量 | 1–16 | 0–8 |

常规满窗口下，每请求每轮处理 `128 + 32 = 160` 个 Query 行。这是计算输入行数，不是提交词数，也不是模型调用次数。

## 七、模型内部做了什么？

以 LLaDA-1.5 为例，两次前向都会经过同一模型：

```text
Token IDs → Embedding
  → Transformer Block × 32
      RMSNorm → QKV 投影 → RoPE → KV 读写 → Attention
      → 输出投影 → 残差连接 → RMSNorm → FFN → 残差连接
  → Final Norm → LM Head → logits
```

从 [modeling_llada.py:1418](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/model/modeling_llada.py#L1418) 的逐层循环，进入 [第 760 行](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/model/modeling_llada.py#L760) 的调用，再看 [flash_cache_triton.py:462](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/flash_cache_triton.py#L462) 的 `flash_fused_elastic_cache()`。它根据 `verify` 选择两条路径。

| 行号 | Triton Kernel | 作用 |
|---:|---|---|
| 16 | `_flash_qkv_proj_cache_fwd` | 普通前向：QKV、位置编码、持久缓存写入 |
| 104 | `_flash_masked_attention_fwd` | 当前 Mask 的 Attention 与重要性统计 |
| 181 | `_flash_tracked_attention_fwd` | 跟踪位置的 Attention |
| 256 | `_flash_verify_qkv_proj_fwd` | 验证前向：临时 QKV |
| 342 | `_flash_verify_attention_fwd` | 特殊验证 Attention |

## 八、核心数据结构：不要把解码顺序当成文本顺序

延续 A、C、F 的例子，忽略 Prompt 和槽位偏移：

```text
物理位置       0   1   2   3   4   5   6   7
x              A   M   C   M   M   F   M   M
x_draft        A   B   C   D   E   F   G   H

解码顺位       0   1   2 │ 3   4   5   6   7
full_pos       0   2   5 │ 6   1   3   4   7
x[full_pos]    A   C   F │ M   M   M   M   M
                       已提交 ↑ 未提交
```

`full_pos[3] = 6` 表示解码顺位 3 对应原文位置 6，也就是候选 G。**排序改变的是索引表，而不是原文位置。** 后续还会根据注意力分数重排部分已解码位置，决定下一轮更新哪些历史 KV。

| 变量 | 物理含义 |
|---|---|
| `x` / `x_draft` | 按物理地址存储的真实序列 / 候选草稿 |
| `full_pos` | 每个槽位从解码顺位到物理地址的映射 |
| `num_decoded` | 包含 Prompt 的已确定位置数，是顺位分界，不是文本右端点 |
| `attn_scores` | 按物理位置累计的重要性分数 |
| `query_masked_pos` / `query_tracked_pos` | 本轮选词的位置 / 只更新表示的位置 |
| `query_verify_pos` | 验证前向的查询地址，候选地址会重复出现 |
| `query_pos_flat` / `key_pos_flat` | 整批打包的查询地址 / 验证时从持久缓存读取的外部 KV 地址 |
| `active_batch` | 当前 GPU 槽位对应的原始请求编号 |
| `seqlen_k` | 每个请求对齐后的有效 KV 长度 |
| `k_cache` / `v_cache` | 各 Transformer 层的持久 K、V 缓存 |

## 九、把主循环压缩成伪代码

以下只表达 `verify=True` 的数据依赖，省略了批处理索引和边界条件，不是官方可执行代码。

```python
x, x_draft, full_pos = initialize_tokens_and_positions(prompts)
kv_cache = allocate_kv_cache()
active_batch = initialize_batch()

while has_live_requests(active_batch):
    # 1. 普通前向：新请求预填充，继续中的请求选择性更新
    logits, attn_scores = draft_forward(x, masked_pos, tracked_pos, kv_cache)

    # 2. 直接提交：先排序，再写入高置信度词
    candidates = rank_by_confidence(logits, full_pos, x_draft)
    direct = select_by_threshold(candidates, threshold=0.9, minimum=1)
    commit(x, direct)

    # 3. 临时前向：构造草稿词与同位置 Mask 的两种视图
    drafts = remaining_candidates(candidates, max_num=8)
    verify_input, mask = build_verify_input(x, drafts)
    verify_logits = verify_forward(verify_input, mask, kv_cache)

    # 4. 只接受原草稿中累积概率过阈值的前缀
    probs = get_draft_probabilities(verify_logits, drafts)
    commit(x, drafts[cumprod(probs) >= gamma])

    # 5. 继续中的请求选下一轮查询；已完成的请求返回答案并补槽
    schedule_next_queries(full_pos, attn_scores)
    finish_and_refill(active_batch)
```

## 十、Turbo-DLLM 在哪里做了修改？

下面是我们在 Flash 框架上的改动，不是官方实现。速度来自原实验，不能当作静态重构版已经通过 GPU 回归的结果。

### B：批量化工程优化

将原版逐请求 Python 循环中的置信度计算、排序、位置选择和验证接受改成批量 Tensor 运算，减少 `.item()` 等操作造成的 CPU/GPU 同步。历史 GSM8K、BS32 的 F → B 对照约为 **1.24–1.26×**。

### U：自适应缓存刷新

按请求累计近期提交数量，在轻刷新与宽刷新之间切换。以 GSM8K 常规满窗口为例：

| 每请求每轮 Query 行数 | Flash | Turbo 轻刷新 | Turbo 宽刷新 |
|---|---:|---:|---:|
| 历史位置 | 64 | 16 | 64 |
| 当前 Mask | 16 | 16 | 16 |
| 未来 Mask | 48 | 0 | 48 |
| 验证 | 32 | 32 | 32 |
| **合计** | **160** | **64** | **160** |

轻刷轮的输入行数减少 `1 − 64/160 = 60%`。这不等于整次推理耗时减少 60%。

### R：条件重算

直接提交之后，普通请求继续验证旧草稿；满足特定低置信条件的请求则用同样的 32 行临时预算重新预测，允许改变候选位置和词值。原版验证只能接受旧草稿的前缀，重算则可以给出旧草稿里没有的答案。

历史实验中 U → R 的独立加速约为 **1.018×**。相对 Flash 约 **1.8×** 是整个系统的收益，不能归到条件重算这一项上。

## 十一、逐行阅读路线

| 顺序 | 学习内容 | 源码 |
|---:|---|---|
| 01 | Token 初始化、存储跨度、位置索引 | `generate.py:62–145` |
| 02 | Query 打包、Block Table、RoPE、KV 分配 | `generate.py:146–191` |
| 03 | 第一次模型前向 | `generate.py:192–209` |
| 04 | LLaDA Transformer 内部结构 | `model/modeling_llada.py` |
| 05 | Flash-Cache 底层实现 | `flash_cache_triton.py` |
| 06 | 置信度排序与直接提交 | `generate.py:210–253` |
| 07 | 验证输入与特殊 Attention Mask | `generate.py:254–301` |
| 08 | 验证内核、累积概率与追加提交 | `generate.py:302–362` |
| 09 | 缓存更新、EOS、连续批处理 | `generate.py:363–472` |
| 10 | Turbo 批量化改造 | `generate_turbo.py` |
| 11 | Turbo 自适应刷新 | `refresh.py` |
| 12 | Turbo 条件重算 | `verification.py` |
| 13 | 实验运行、结果对齐与性能分析 | `benchmarks/` |
