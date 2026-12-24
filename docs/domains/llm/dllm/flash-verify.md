---
type: method
tags: ['LLM', 'Diffusion', 'Efficiency']
status: reading
group: '推理专区'
summary: '每个复核行只能看到排在自己之前的草稿，不能看到自己以及后面的草稿。'
related: ['/domains/llm/dllm/flash-cache', '/domains/llm/dllm/flash-dllm']
---

# Flash-Verify：一次 Forward 怎样复核多个草稿词？

[← Flash-Cache：第一轮与第二轮](./flash-cache.md) · [Flash-dLLM 源码阅读](./flash-dllm.md)

假设模型已经猜出了「十五、个、苹、果」。**复核「十五」时，第一个位置必须是空白；复核「个」时，同一个位置又得填上「十五」。** Flash-Verify 怎么在一次 Forward 里同时满足这两个要求？

## 先把想问模型的四个问题写出来

沿用官方 GSM8K 配置，打开 `verify=True`。普通前向先预测 16 个 Mask。假设本轮有 12 个词达到 `threshold=0.9`，已经写入 `x`。剩下 4 个位置在 `x` 里仍是 Mask，但预测词已经保存在 `x_draft` 里。

下面把「十五」「个」「苹」「果」各当成一个 Token。源码按草稿置信度从高到低验证，这里假设恰好与阅读顺序一致。只展开答案这一小段：

```text
已提交：小明现在一共有 [MASK] [MASK] [MASK] [MASK]
草稿：  小明现在一共有   十五     个     苹     果
```

如果逐个复核，我们想问的是：

```text
小明现在一共有 [MASK] [MASK] [MASK] [MASK]  → 第一个空填「十五」有多大把握？
小明现在一共有   十五  [MASK] [MASK] [MASK]  → 已知「十五」，下一个填「个」呢？
小明现在一共有   十五    个   [MASK] [MASK]  → 已知「十五个」，下一个填「苹」呢？
小明现在一共有   十五    个     苹   [MASK]  → 已知「十五个苹」，最后填「果」呢？
```

这里的「已知」只是**假设前面的草稿已经通过**，还没有把它们写入 `x`。因此这四个问题可以同时问，最后再决定哪些假设成立。

## 一份输入，四个复核行各自看到什么？

[generate.py:254–276](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L254-L276) 为每个请求安排 `2 × block_length = 32` 个 Token。候选数 `S` 最多为 8，本例 `S=4`。每个候选占两行，剩下 `32 − 2 × 4 = 24` 行放已确定的上下文。

```text
实际送入模型的是一条拼接序列，不是 32 个句子：

  第 0～23 行          第 24～27 行           第 28～31 行
[ 24 个上下文词 ]  [ 十五  个  苹  果 ]  [ MASK  MASK  MASK  MASK ]
                      草稿行                    复核行
```

第 24 行的「十五」和第 28 行的 `[MASK]` 使用**同一个原文位置**。第 28 行要自己答题，不能看第 24 行；第 29 行要在「十五」已经填好的条件下答题，就需要读第 24 行。

下表只看复核行对四个草稿词的可见性。每行都能读上下文；看不到草稿词的位置，读的是对应的 `[MASK]`。

| 复核行 | 十五 | 个 | 苹 | 果 | 这一行要检查的词 |
|---|:---:|:---:|:---:|:---:|---|
| 第 28 行 | ✗ | ✗ | ✗ | ✗ | 十五 |
| 第 29 行 | ✓ | ✗ | ✗ | ✗ | 个 |
| 第 30 行 | ✓ | ✓ | ✗ | ✗ | 苹 |
| 第 31 行 | ✓ | ✓ | ✓ | ✗ | 果 |

对应 [generate.py:266](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L266) 的严格下三角矩阵：

```python
m21 = indices.view(-1, 1) > indices.view(1, -1)
```

**同一次 Forward 里，每个复核行通过 Attention Mask 扮演一种不同的假设状态。** 上面的四句话画的是各行能看到的内容，不是四份独立输入，也不意味着数值上等同于四次全量重算。

## 输出看谁？四个草稿最后接受几个？

只看第 28～31 行的输出。比如检查「果」，模型先根据「小明现在一共有十五个苹 `[MASK]`」输出一个词表分布。**预测时，第 31 行看不到第 27 行的「果」；预测完，程序才拿「果」去查这个分布。**

[generate.py:318–328](https://github.com/VILA-Lab/Flash-dLLM/blob/a667345f5746bb74f060c87bae5997fc3de9710c/llada/generate.py#L318-L328) 中，`logits_verify_j` 来自复核行的输出，`x_verify_j` 来自草稿行的输入。`gather` 查询原草稿词的概率，不重新选词。

```python
p_verify = F.softmax(logits_verify_j.to(torch.float64), dim=-1)
x0_p_verify = p_verify.gather(1, x_verify_j.unsqueeze(1)).view(-1)

x0_p_verify = x0_p_verify.cumprod(dim=0)
keep_idx = (x0_p_verify >= gamma)
keep_num = keep_idx.sum().item()
```

假设查到下面四个概率。官方 GSM8K 设置 `gamma=0.8`，比较的是**从第一个词开始的累乘概率**：

| 复核目标 | 单词概率（示例） | 累乘概率 | 是否接受 |
|---|---:|---:|---|
| 十五 | 0.95 | 0.9500 | 是 |
| 个 | 0.92 | 0.8740 | 是 |
| 苹 | 0.90 | 0.7866 | 否 |
| 果 | 0.98 | 0.7709 | 否 |

「果」的 0.98 是在假设前面已经填了「苹」的条件下得到的。「苹」没有通过，就不能跳过它单独接受「果」。

```text
验证前：小明现在一共有 [MASK] [MASK] [MASK] [MASK]
验证后：小明现在一共有   十五    个   [MASK] [MASK]
```

这次验证额外提交了两个词。本轮合计直接提交 12 个、验证追加 2 个。验证使用临时 KV，不把假设中的草稿写回持久 KV Cache，也不改普通前向留下的 `attn_scores`。
