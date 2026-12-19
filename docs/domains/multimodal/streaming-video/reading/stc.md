---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
related: ['/domains/multimodal/lmms-lab/tilestream', '/domains/multimodal/streaming-video/rl-post-training']
summary: '这个出发点很好：去看它的效率、去测每一个模块的效率，然后针对性地解决'
---

# STC（CVPR 2026）

**Accelerating Streaming Video Large Language Models via Hierarchical Token Compression**

2025.12 ｜ [论文原文](https://arxiv.org/abs/2512.00891) ｜ [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf) ｜ [GitHub](https://github.com/lern-to-write/STC) ｜ [返回论文精读脑图](./)

> **读后感：** 这个出发点很好：去看它的效率、去测每一个模块的效率，然后针对性地解决。

## 1. Motivation：为什么要做这篇工作？

作者首先分析了 Streaming VideoLM 的推理耗时，发现存在两个主要瓶颈。

```text
Continuous Video Stream
          │
          ▼
         ViT          ← 瓶颈一：重复的视觉计算
          │
          ▼
    Visual Tokens
          │
          ▼
     LLM Prefill      ← 瓶颈二：冗余的视觉 Token
          │
          ▼
     LLM Decode
```

### 问题一：ViT 存在大量重复计算

假设我们正在进行视频会议。

```text
Frame 1 → ViT → Features 1
Frame 2 → ViT → Features 2
Frame 3 → ViT → Features 3
```

实际上，背景、桌子、椅子基本没有变化，只有人物的嘴巴和表情发生了变化。

但传统 ViT 仍然需要对每一帧进行完整的 Forward。

作者在原文 Figure 2 中统计了相邻帧在 ViT 第 20 层的特征余弦相似度：

| 视频处理方式 | 平均特征相似度 |
|---|---:|
| Offline Video | 0.60 |
| Streaming Video | **0.85** |

在作者的实验设置下，流式视频相邻帧的特征具有非常高的相似性。

因此作者提出：

> **既然上一帧已经计算过这些视觉特征，为什么不直接缓存并复用，只重新计算发生变化的区域？**

这就产生了第一个模块 **STC-Cacher**。

### 问题二：即使复用了视觉特征，LLM 的计算量依然没有减少

假设每帧产生 196 个视觉 Token。

即使我们通过缓存复用了其中 90% 的特征，最终每帧仍然输出 196 个 Token。

```text
Frame 1 → 完整计算 → 196 Tokens
Frame 2 → 部分复用 → 196 Tokens
Frame 3 → 部分复用 → 196 Tokens
```

32 帧依然会产生：

$$
32\times196=6272\text{ Tokens}
$$

所以 ViT 加速了，但 LLM Prefill 的负担没有解决。

因此作者进一步提出：

> **能不能在视觉特征进入 LLM 之前，再删除一部分冗余 Token？**

这就产生了第二个模块 **STC-Pruner**。

---

## 2. 整体解决思路

![原文 Figure 3：STC-Cacher 在 ViT 内部复用特征，STC-Pruner 在 LLM 之前剪枝](/stc-overview.png)

*原文 Figure 3，STC 整体架构。*

```text
          Video Stream
                │
                ▼
      ┌───────────────────┐
      │    STC-Cacher     │
      │  复用 ViT 中间特征  │
      └───────────────────┘
                │
                ▼
         Visual Tokens
                │
                ▼
      ┌───────────────────┐
      │    STC-Pruner     │
      │  删除冗余视觉Token  │
      └───────────────────┘
                │
                ▼
               LLM
```

| 模块 | 优化对象 | 核心思想 |
|---|---|---|
| STC-Cacher | ViT Encoding | 已经算过的不要重复算 |
| STC-Pruner | LLM Prefill | 没有必要的信息不要重复输入 |

而且整个方法是 Training-free 的，不需要访问未来帧，也不依赖用户提前提出问题。

---

## 3. 与我们之前阅读的 Codec 工作有什么区别？

这是我觉得这篇论文最值得关注的地方。

| 工作 | 如何处理静态背景 |
|---|---|
| OneVision-Encoder | 不选择这些 RGB Patch |
| TileStream | 合并这些区域，降低空间分辨率 |
| **STC** | **直接复用之前已经计算好的视觉特征** |

之前我们研究的主要是输入信息的冗余，而这篇开始研究**神经网络内部计算过程的冗余**。

**从 Information Redundancy（信息冗余）走向 Computation Redundancy（计算冗余）。**

接下来最值得深入理解的就是：ViT 的每一层都存在 Self-Attention，即使某个 Patch 的像素没有变化，它也会受到其他动态 Patch 的影响。那么，作者究竟是如何实现中间特征复用的？

| 模块 | 技术点 | 解决的问题 |
|---|---|---|
| STC-Cacher | ① Reference Frame Caching | 缓存什么？ |
| STC-Cacher | ② Dynamic Token Selection | 哪些 Token 需要重新计算？ |
| STC-Cacher | ③ Selective Attention & MLP | 如何只计算部分 Token？ |
| STC-Pruner | ④ Dual-Anchor Scoring | 哪些 Token 值得送入 LLM？ |
| STC-Pruner | ⑤ Token Pruning | 如何压缩最终的视觉序列？ |

### 3.1 STC-Cacher：如何复用 ViT 的中间特征？

![原文 Figure 4：参考帧完整计算，非参考帧只重算动态区域](/stc-caching_visualizations.png)

*原文 Figure 4。*

作者将视频帧分成两类：

- **Reference Frame**：完整执行 ViT，并缓存中间特征。
- **Non-reference Frame**：复用静态区域的特征，只对动态区域进行部分重计算。

假设每四帧更新一次缓存：

```text
时间      F1       F2       F3       F4       F5

          ↓        ↓        ↓        ↓        ↓
计算      Full    Partial  Partial  Partial   Full
          │        ↑        ↑        ↑        │
缓存      └────────┴────────┴────────┘        更新
```

注意，这里的 Reference Frame 和之前 Codec 中的 I-Frame 思想类似，但并不是直接使用视频编码器中的 I-Frame。它是 STC 自己定义的**特征缓存参考帧**。

#### 技术点一：Reference Frame Caching

对于参考帧，作者在 ViT 的**每一层**都缓存四种特征。原文公式（1）：

$$
C_{\mathrm{ref}}^l=\{K_{\mathrm{ref}}^l,V_{\mathrm{ref}}^l,A_{\mathrm{ref}}^l,M_{\mathrm{ref}}^l\}
$$

| 缓存内容 | 含义 | 后续用途 |
|---|---|---|
| $K_{\mathrm{ref}}$ | Key 特征 | 判断哪些 Token 发生变化 |
| $V_{\mathrm{ref}}$ | Value 特征 | 复用静态区域的 Value |
| $A_{\mathrm{ref}}$ | Attention 模块输出 | 跳过静态区域的 Attention 重计算 |
| $M_{\mathrm{ref}}$ | MLP 模块输出 | 跳过静态区域的 MLP 重计算 |

这里缓存的是 Attention 的输出特征，而不是整个 $N\times N$ 的 Attention Score 矩阵。后续帧经过第 $l$ 层时，就可以使用参考帧第 $l$ 层对应的缓存。

**它不是简单地缓存 ViT 最终输出，而是缓存整个 ViT Forward 过程中的中间计算结果。**

#### 技术点二：Dynamic Token Selection

作者直接利用 Transformer 中已有的 Key Projection。先计算当前帧所有 Token 的 Key：

$$
K_{\mathrm{curr}}=\mathrm{LN}(X_{\mathrm{curr}})W_K
$$

然后逐位置比较当前帧和参考帧 Key 的余弦相似度：

$$
S_i=\frac{K_{\mathrm{curr},i}\cdot K_{\mathrm{ref},i}}{\|K_{\mathrm{curr},i}\|\|K_{\mathrm{ref},i}\|}
$$

假设参考帧和当前帧分别有 16 个 Token，得到以下相似度矩阵：

```text
0.99   0.98   0.99   0.97
0.98   0.21   0.95   0.32
0.99   0.15   0.96   0.28
0.97   0.99   0.98   0.99
```

相似度越低，说明该位置的特征变化越大。假设缓存复用率为 75%，那么只需要选择变化最大的 25% Token 重新计算。

```text
🟦 🟦 🟦 🟦
🟦 🟥 🟦 🟥
🟦 🟥 🟦 🟥
🟦 🟦 🟦 🟦
```

🟦 复用缓存，🟥 重新计算。

$$
\mathcal I=\operatorname{TopK}(1-S),\qquad k=\lfloor T(1-R_{\mathrm{Cacher}})\rfloor
$$

$T$ 是 Token 总数，$R_{\mathrm{Cacher}}$ 是复用比例。

**为了判断哪些 Token 可以复用，当前帧完整的 Key 仍然需要计算。** 并不是说 75% 的 Token 完全不参与任何计算。

#### 技术点三：Selective Attention & MLP

![原文 Figure 5：参考帧与非参考帧的 Attention 和 MLP 计算路径](/stc-cacher.png)

*原文 Figure 5。左侧是参考帧，右侧是非参考帧。*

假设一张图片有 100 个 Token，隐藏维度是 1,024。根据刚才的 Dynamic Token Selection，只有 25 个 Token 需要重新计算。

**Step 1：只计算动态 Token 的 Q 和 V。** 当前帧的 K 已经全部计算完了，用于相似度判断。

```text
Q_selected：[25, 1024]
K_current： [100, 1024]
V_selected：[25, 1024]
```

**Step 2：利用缓存构造完整的 V。** 将发生变化的 25 个位置替换掉，其余 75 个来自参考帧。

```python
V_new = V_ref.clone()
V_new[dynamic_indices] = V_selected
```

**Step 3：只计算动态 Token 的 Attention。**

$$
A_{\mathrm{sel}}=\operatorname{Softmax}\left(\frac{Q_{\mathrm{sel}}K_{\mathrm{curr}}^\top}{\sqrt d}\right)\bar V
$$

这里为了方便理解，省略多头维度。注意矩阵的形状变化：

```text
传统 Attention：
[100,1024] × [1024,100] → [100,100]

Selective Attention：
[25,1024] × [1024,100]  → [25,100]
```

Attention Score 的计算规模减少了 75%。而且，**这 25 个动态 Token 仍然能够与全部 100 个位置进行 Attention**，否则就会丢失静态背景提供的上下文信息。

**Step 4：恢复完整的 Attention 输出。** 剩下的 75 个位置直接复用参考帧缓存的 Attention Output，然后与当前帧的残差相加。

```python
A_new = A_ref.clone()
A_new[dynamic_indices] = A_selected
X = X + A_new
```

**Step 5：MLP 同样只计算动态 Token。** 不同 Token 的 MLP 计算相互独立。最后再经过残差连接，进入下一层。

```python
M_selected = MLP(LayerNorm(X)[dynamic_indices])
M_new = M_ref.clone()
M_new[dynamic_indices] = M_selected
X = X + M_new
```

| 计算模块 | 普通 ViT | STC-Cacher（75% 复用） |
|---|---:|---:|
| K Projection | 100 Tokens | 100 Tokens |
| Q Projection | 100 Tokens | 25 Tokens |
| V Projection | 100 Tokens | 25 Tokens |
| Attention Score | 100×100 | 25×100 |
| MLP | 100 Tokens | 25 Tokens |
| 最终输出 | 100 Tokens | 100 Tokens |

**减少计算量，但不减少输出 Token 数量。**

这是一种近似计算。静态区域虽然自身变化很小，但它与动态区域的 Attention 关系仍然可能发生变化，直接复用旧输出会引入误差。

论文公式（4）至（6）附近的文字和符号有些不一致，这里按[官方 Cacher 源码](https://github.com/lern-to-write/STC/blob/cf53f781d8740df5c07d7924756acc429641ffd0/stc/cacher/reference_forward.py#L260-L330)解释。

**一个 Token 是否需要重新计算自己的输出，和它是否需要作为其他 Token 的上下文，是两件事。** 静态 Token 可以不重新计算自己的输出，但仍然可以为动态 Token 提供上下文。

### 3.2 STC-Pruner：如何减少 LLM 的输入 Token？

**在不知道用户未来会问什么的情况下，如何判断一个视觉 Token 是否值得保留？**

假设经过 ViT 和 STC-Cacher，我们已经获得了当前帧的视觉特征：`[196, 1024]`。现在只希望保留其中 30% 的 Token，送入 LLM。

如果是离线视频理解，我们可以根据用户的问题进行筛选。例如用户问：「这个人手里拿着什么？」那么就重点保留手部区域。

但是在 Streaming 场景中，用户还没有提问，未来的问题是未知的。所以作者需要一个 **Query-agnostic（与用户问题无关）的重要性判断标准**。

作者选择的标准是 **Novelty（新颖性）**。

#### 技术点四：Dual-Anchor Scoring

![原文 Figure 6：当前 Token 分别与时间和空间锚点比较，再按新颖性筛选](/stc-pruner.png)

*原文 Figure 6。*

作者认为，一个 Token 的信息价值可以从两个角度衡量：

- **时间维度**：这个 Token 与过去看到的内容有多不同？
- **空间维度**：这个 Token 与当前画面的整体内容有多不同？

#### ① Temporal Context Anchor（TCA）

假设现在已经处理了 4 帧视频，每帧有 196 个 Token，每个 Token 是 1,024 维。

```text
Frame 1：[196, 1024] → Mean → [1, 1024]
Frame 2：[196, 1024] → Mean → [1, 1024]
Frame 3：[196, 1024] → Mean → [1, 1024]
Frame 4：[196, 1024] → Mean → [1, 1024]
                              │
                              ▼
                             Mean
                              │
                              ▼
                         [1, 1024]
                              │
                             TCA
```

这个操作其实非常简单，就是两次 Average Pooling。

```python
# 历史4帧
history = torch.randn(4, 196, 1024)

# 每帧提取一个平均特征
frame_means = history.mean(dim=1)  # [4, 1024]

# 历史平均特征
TCA = frame_means.mean(dim=0)     # [1024]
```

**TCA 可以理解为过去一段时间视觉内容的特征中心。**

#### ② Spatial Context Anchor（SCA）

现在第 5 帧到来了。我们对当前帧的 196 个 Token 直接求平均。

```text
Frame 5：[196, 1024]
              ↓
             Mean
              ↓
          [1, 1024]
              ↓
             SCA
```

```python
current = torch.randn(196, 1024)
SCA = current.mean(dim=0)  # [1024]
```

**SCA 可以理解为当前这张图片的视觉特征中心。**

#### ③ 计算每个 Token 的重要性

现在我们手中有三个 Tensor：

| Tensor | Shape | 含义 |
|---|---|---|
| Current Tokens | `[196, 1024]` | 当前帧的所有视觉特征 |
| TCA | `[1024]` | 历史视觉特征中心 |
| SCA | `[1024]` | 当前视觉特征中心 |

接下来，将当前帧的每一个 Token 分别与两个 Anchor 计算余弦距离。

$$
d_{\cos}(x,y)=1-\cos(x,y)
$$

最终重要性分数，原文公式（8）：

$$
\boxed{S(z_i)=\alpha\underbrace{d_{\cos}(z_i,\mathrm{TCA})}_{\text{时间新颖性}}+(1-\alpha)\underbrace{d_{\cos}(z_i,\mathrm{SCA})}_{\text{空间新颖性}}}
$$

分数越高，说明这个 Token 越具有新颖性。

#### 技术点五：Token Pruning

假设之前四帧都是一个人坐在办公室里，第五帧这个人突然举起了一杯咖啡。

```text
历史画面                  当前画面

⬜⬜⬜⬜⬜              ⬜⬜⬜⬜⬜
⬜⬜👨⬜⬜              ⬜⬜👨☕⬜
⬜⬜👕⬜⬜              ⬜⬜👕⬜⬜
🟫🟫🟫🟫🟫              🟫🟫🟫🟫🟫
```

假设 $\alpha=0.5$，我们构造一组示意性的特征距离。

| Token | Temporal Distance | Spatial Distance | 最终 Score |
|---|---:|---:|---:|
| 墙壁 | 0.05 | 0.10 | 0.075 |
| 桌子 | 0.15 | 0.20 | 0.175 |
| 衣服 | 0.30 | 0.35 | 0.325 |
| 人脸 | 0.50 | 0.65 | 0.575 |
| 咖啡杯 | 0.90 | 0.85 | **0.875** |

如果只保留两个 Token，那么在这个例子中就会保留**咖啡杯和人脸**。因为咖啡杯既不同于过去的整体视觉内容，也不同于当前画面的主体背景。

整个算法的简化实现其实只有几行：

```python
from torch.nn.functional import cosine_similarity

# 当前帧视觉特征，以及前面算出的历史帧均值
Z = current  # [196, 1024]
SCA = Z.mean(dim=0)
TCA = frame_means.mean(dim=0)

# 计算新颖性
temporal_dist = 1 - cosine_similarity(Z, TCA, dim=-1)
spatial_dist = 1 - cosine_similarity(Z, SCA, dim=-1)

# 加权求和
alpha = 0.5
score = alpha * temporal_dist + (1 - alpha) * spatial_dist

# 保留30%的Token
indices = score.topk(int(196 * 0.3)).indices
selected_tokens = Z[indices]
```

然后将当前帧的 SCA 加入历史缓存，用于下一帧的时间 Anchor 计算。整个过程不需要提前知道用户的问题，也不需要访问未来帧。

论文公式（8）和附录 Algorithm 2 使用的是加权求和。[官方打分代码](https://github.com/lern-to-write/STC/blob/cf53f781d8740df5c07d7924756acc429641ffd0/stc/pruner/scoring.py#L51-L72)提供了对应的 `dual_anchor` 实现，同时还提供了[默认的 Gaussian 打分策略](https://github.com/lern-to-write/STC/blob/cf53f781d8740df5c07d7924756acc429641ffd0/stc/config.py#L132)，复现时需要注意区分。

## 4. 整个方法如何串起来？

假设现在输入一张包含 100 个 Token 的非参考帧。

```text
                100 Tokens
                     │
                     ▼
             STC-Cacher
                     │
           计算所有 Token 的 K
                     │
           与参考帧 K 比较相似度
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
      75 Static             25 Dynamic
       复用缓存               重新计算
          │                     │
          └──────────┬──────────┘
                     ▼
                100 Tokens
                     │
                     ▼
              STC-Pruner
                     │
          Temporal + Spatial Anchor
                     │
               Top-K Selection
                     │
                     ▼
                 30 Tokens
                     │
                     ▼
                    LLM
```

| | STC-Cacher | STC-Pruner |
|---|---|---|
| 发生位置 | ViT 内部 | ViT 之后、LLM 之前 |
| 判断依据 | Key Feature Similarity | Dual-Anchor Novelty |
| 核心操作 | Reuse | Drop |
| 减少 ViT 计算量 | ✅ | ❌ |
| 减少 LLM 输入长度 | ❌ | ✅ |
| 额外训练 | 无 | 无 |

## 5. 新颖性真的等于新增信息量吗？

你仔细观察一下它的 Temporal Anchor。作者判断一个 Token 是否具有时间新颖性，是通过：

$$
d(z_i^t,\mathrm{TCA})
$$

而不是：

$$
d(z_i^t,z_i^{t-1})
$$

这两个有什么区别？

- 后者：当前这个位置相比之前发生了什么变化？
- 前者：当前这个 Token 相比历史画面的平均特征有多特殊？

**一个长期存在但非常独特的物体，即使从来没有发生变化，也可能始终获得很高的 Novelty Score。**

例如办公室里的人脸。虽然这个人已经坐了一个小时，但是他的特征与整个房间的平均特征仍然可能相差很大。

所以严格来说，作者这里定义的 Novelty，并不完全等价于真正的新增信息量，而是**相对于上下文特征中心的差异程度**。

这也是我认为 STC-Pruner 最值得深入讨论的地方。它看起来已经开始接近我们之前提出的 Semantic Codec，但仍然是一个基于特征距离的人工启发式规则。

> **后续改进方向：** 我觉得以后的改进可以通过强化学习去选 token 和做剪枝，这块是比较重要的。
