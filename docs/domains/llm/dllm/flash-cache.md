---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
summary: '第一轮全量前向建立 KV 缓存；第二轮起每轮只重算 128 个位置，其余位置复用旧 KV。'
related: ['/domains/llm/dllm/flash-dllm']
---

# Flash-Cache：第一轮与第二轮

[← dLLM 专区](./) · [Flash-dLLM 源码阅读](./flash-dllm.md) · [下一篇：Flash-Verify →](./flash-verify.md) · [官方源码 · a667345](https://github.com/VILA-Lab/Flash-dLLM/tree/a667345f5746bb74f060c87bae5997fc3de9710c/llada)

配置来自官方 `eval_gsm8k.sh` 的 Flash-Cache 路径：`gen_length=512, block_length=16, track_num=4, mask_num=4, threshold=0.9, verify=False`。`block_m=16`；`block_n=128` 是 KV 方向的分块大小，和每轮 Query 行数无关。假设 Prompt 长 850，EOS 填充后 `max_length=1408`。

## 第一轮

### 初始状态

```text
x          0…849          850…1361      1362…1407
           850个Prompt    512个Mask      46个EOS
full_pos   [0, 1, ..., 1407]
num_decoded = 850
```

每层一块空的 `k_cache`、`v_cache`，形状 `[1408, 4096]`。`attn_scores` 长度 1408，全零。

### 本轮位置

```python
query_masked_pos  = full_pos[850:866]                         # 16个当前Mask
query_tracked_pos = cat(full_pos[0:850], full_pos[866:1408])  # 1392个其余有效位置
query_pos_flat    = cat(query_masked_pos, query_tracked_pos)  # 1408
x_query           = x[query_pos_flat]                         # [1, 1408]
```

第一轮缓存是空的，全部 1408 个位置都要算。

### 每层做的事（32 层）

1. **QKV + RoPE**：1408 个位置全部投影，按原始物理地址写回本层缓存。第一轮结束，每层 1408 行缓存全部填满。
2. **Attention**：1408 个 Query 每个读本层全部 1408 行缓存，和普通全序列双向 Attention 一样。
3. **记分**：只有 16 个当前 Mask 的原始 `q·k`（未缩放、未 softmax）被写进 `S`，形状 `[16 个Mask, 32 Head, batch, 1408 个Key]`。第 0、1 层不统计；第 2～31 层对 16 个 Mask 和 32 个 Head 求平均后累加，得到 `attn_scores`，每个物理位置一个数。1408 个 Key 都有分数，后面只会用已确定位置的分数。
4. 照常做输出投影、残差、FFN。

### 预测与提交

只取前 16 行 logits（物理地址 850～865）：

```python
p = softmax(logits[:16], dim=-1)   # float64
confidence, token = max(p, dim=-1)

按置信度降序排
keep_num = 置信度 ≥ 0.9 的个数，至少 1 个
full_pos[850:866] 按该顺序重排
x[full_pos[850 : 850+keep_num]] = 预测词
num_decoded += keep_num
```

示例：物理地址 850「小明」、855「苹果」过线，提交 2 个，`num_decoded = 852`。

### 第一轮结束时的三样东西

```text
① 每层的KV表写满1408行（依据提交前的 x）
   → 850、855 两行仍是 Mask 时的 K/V，已过期
② x 已更新，num_decoded = 852
③ attn_scores：每个位置一个分数，由第一轮16个Mask产生
```

## 第二轮

### 用第一轮分数挑位置

**历史**：对除刚提交的 `keep_num` 个以外的已确定位置按分数升序排：

```python
decoded_ranks = attn_scores[full_pos[: num_decoded - keep_num]].sort(ascending).indices
full_pos[: num_decoded - keep_num] = full_pos[: num_decoded - keep_num][decoded_ranks]
```

排序后本例的 `full_pos` 逻辑布局：

```text
逻辑下标  0…787        788…849       850   851
        低分788个      高分62个      小明   苹果
```

**切三组位置**：

```python
当前Mask = full_pos[852:868]   # 16个：上一窗口剩的14个 + 后面补2个
历史     = full_pos[788:852]   # 64个：高分62个 + 刚提交2个
未来Mask = full_pos[868:916]   # 48个
query_pos = cat(当前Mask, 历史, 未来)   # 16 + 64 + 48 = 128
x_query   = x[query_pos]
attn_scores.fill_(0)
```

数量关系：

```text
block_length = 16
track_num    = 4  → 历史 4×16 = 64
mask_num     = 4  → 未确定侧 4×16 = 64 = 当前16 + 未来48
总Query数 = (4+4)×16 = 128
```

1408 个位置的去向：

```text
重算 128：高分历史62 + 刚提交2 + 当前Mask16 + 未来Mask48
不动1280：低分历史788 + 其余Mask446 + EOS 46
```

（若某轮提交 `keep_num` 个，历史 64 = 分数最高的 `64 − keep_num` 个 + 这 `keep_num` 个刚提交位置。示例为提交 2 个。）

### 第二轮 Forward：128 行输入，读 1408 行缓存

每层：

1. **只算这 128 个位置的 QKV**，按原始物理地址做 RoPE，写回缓存中对应的 128 行。其余 1280 行没有写入，保留第一轮的值。
2. **Attention**：这 128 个 Query 每个读整张表的 1408 行——128 行新 KV + 1280 行旧 KV。旧 KV 没有重新计算，但仍被读取，这就是复用。
3. **记分**：只有其中的 16 个当前 Mask 记录原始 `q·k`，按与第一轮相同的方式跨层累加，得到第二轮的新 `attn_scores`。另外 112 个位置（历史 64 + 未来 48）只刷新自己的 KV，不用于预测，也不记分。
4. 照常做输出投影、残差、FFN。

### 预测、提交、进入下一轮

LM head 输出 128 行 logits，前 16 行对应当前 Mask；预测与提交规则同第一轮。然后用第二轮的 `attn_scores` 选第三轮的历史 64，重新切当前 16 与未来 48，清零分数后继续。

## 几个容易混的点

- **为什么历史也要刷新**：位置 A 的 Token 没变，但它在第 1 层以上的 K/V 是在其他位置还是 Mask 时算出来的。双向 Attention 下，其他位置变成词后，A 的深层 K/V 也会变；不重算就会过期，而每一轮的 Mask 都会读取它。
- **为什么不能只送 16 个**：只送 16 个当前 Mask，只有这 16 行的 K/V 会更新；刚提交的词、未来位置和历史位置都留在旧值。送 128 个是为了把一部分其他位置的缓存也刷新。
- **为什么是 128**：`(track_num + mask_num) × block_length`，是作者的速度与质量折中。每轮重算全部 1408 个位置就是精确的全量计算，但更慢。
- **分数为什么算了 1408 个只用历史**：Attention 本来就要和全部 1408 个 Key 算 `q·k`，顺手记录，不是额外计算。当前 16 个必须算；未来 48 个按位置顺序取（同为 `[MASK]`，近的先进入窗口）；EOS 是补齐填充，不参与；只有历史位置多而名额少，需要用分数挑。
- **时序**：第 t 轮 16 个 Mask 产生的分数，在第 t 轮提交之后用来选第 t+1 轮的历史 64；用完清空。第 t 轮自己的 128 个位置是上一轮分数选出的。
