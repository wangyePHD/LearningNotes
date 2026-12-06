---
type: idea
tags: ['Diffusion', 'Flow Matching', 'RL', 'Reward Hacking', 'Hypothesis']
status: draft
summary: '解耦 ART 的“盲目全局推力”'
models: ['DiffusionART', 'DiffusionNFT']
related: ['/domains/rl-aigc/diffusionart', '/domains/rl-aigc/diffusionnft-vs-diffusionart']
---

# DiffusionART 改进设想：解耦“盲目全局推力”

这是个非常扎实的研究切入点。ART 的核心红利是**单权重（无 EMA、无 Ref Model）+ 极速收敛**，所以新算法的设计铁律是：**绝对不能为了防 Hacking 把笨重的 EMA 或 Reference KL 又加回来**，必须在“单模型、低显存、快收敛”的前提下，精准修掉它的三个病根。

按你观察到的三个现象（**过饱和/塑料感、画面趋同/掉多样性、结构僵硬**），直接对应 3 个可以落地的核心改动，每个都能用几行 PyTorch 代码跑出消融实验：

---

## 方向一：治“过饱和 & 塑料感” —— 速度空间的统计量/流形锚定

**病根**：`v_target = v_old + alpha * G` 不断往速度场里硬塞增量，导致预测速度的**范数（Norm）和通道均值/方差**一路漂移出预训练底座的数据流形，在 VAE 解码后直接表现为过饱和、高频塑料感。

**改法**：不加 Reference Model，直接在构造 `v_target` 时做**分布约束（Norm/Stat Preserving）**，或者引入**零额外开销的流形锚点**：

### 1. 正交投影 / 通道统计量锁定（最轻量，零显存开销）

只允许 `G` 改变 `v_old` 的**方向**，不许它把 `v_old` 的整体能量（均值/方差）拉爆：

```python
# 算出原始目标
v_raw = v_old + alpha * G

# 强制把 v_raw 的通道均值和标准差拉回与 v_old 一致（类似 AdaIN）
old_mean = v_old.mean(dim=(2, 3), keepdim=True)
old_std  = v_old.std(dim=(2, 3), keepdim=True) + 1e-6
raw_mean = v_raw.mean(dim=(2, 3), keepdim=True)
raw_std  = v_raw.std(dim=(2, 3), keepdim=True) + 1e-6

v_target = (v_raw - raw_mean) / raw_std * old_std + old_mean
```

* **效果**：直接卡死 Latent 能量爆炸，从根源上干掉过饱和与偏色，同时保留 `G` 的结构修改方向。

### 2. 轻量 Top-K `u_t` 锚定（结合 NFT 的优点）

不拿所有图拟合 `u_t`（方差太大），只拿当前组里 **Reward 最高的那 1~2 张图**，给 Loss 加一个极小权重的标准 Flow Matching 项：

```python
# 只对最高分样本算 u_t 锚定，把模型死死按在真实数据流形上
best_idx = r.argmax()
loss_anchor = (v_theta[best_idx] - (x0[best_idx] - eps[best_idx])).pow(2).mean()
loss = loss_art + lambda_anchor * loss_anchor  # lambda_anchor 取 0.05 ~ 0.1
```

---

## 方向二：治“所有图长得越来越像” —— 把全局 `G` 改成样本自适应 `G_i`

**病根**：把 $K$ 张图硬压成一张 `[1, C, H, W]` 的全局 `G`，强行逼着所有构图往同一个“平均态”坍塌。

**改法**：从 `[1, C, H, W]` 升级为 **`[K, C, H, W]` 的局部邻域方向 `G_i`**——每张图只向“跟自己构图相似的高分图”**学习，远离**“跟自己构图相似的低分图”：

```python
# x0: [K, C, H, W], r: [K]
# 1. 在 Latent 空间（或 DINO/CLIP 特征空间）算两两余弦相似度矩阵 [K, K]
flat_x0 = torch.nn.functional.normalize(x0.flatten(1), dim=1)
sim = flat_x0 @ flat_x0.T                                # [K, K]
sim_weight = torch.softmax(sim / tau, dim=1)             # 温度系数 tau 控制局部范围

# 2. 计算每张图相对于其他图的 Reward 差值 [K, K]
r_diff = r.unsqueeze(0) - r.unsqueeze(1)                 # r_j - r_i

# 3. 组合成每张图专属的加权矩阵 [K, K]，并按行去均值防偏移
W = sim_weight * r_diff                                  # 既相似、分又高的图权重最大
W = W - W.mean(dim=1, keepdim=True)

# 4. 每张图算出自己专属的 G_i: [K, C, H, W]
G_local = torch.einsum("ij,jchw->ichw", W, x0)
v_target = v_old + alpha * G_local
```

* **效果**：构图在左边的图只参考左边的好图，构图在右边的图只参考右边的好图。**保留了多解（多样性不掉），又彻底消除了空间错位重影**。这在论文里非常容易讲成一个干净的 **Local/Clustered ART** 故事。

---

## 方向三：治“画面僵硬 & 错位噪声” —— 空间信噪比门控（SNR-Gated `G`）

**病根**：哪怕在同组图里，不同像素位置上 `G` 的可靠性完全不同——有些位置好图和坏图差异极其一致（真信号），有些位置只是随机背景错位（纯噪声）。ART 对整张图一视同仁乘 `alpha`，把背景噪声也硬推了。

**改法**：在空间上算一下每个像素位置的方向一致性（均值 / 标准差），**只推信噪比高的区域，把错位噪声区域直接门控掉**：

```python
# weighted_x0: [K, C, H, W]
G_mean = weighted_x0.mean(dim=0, keepdim=True)           # [1, C, H, W]
G_std  = weighted_x0.std(dim=0, keepdim=True) + 1e-6     # [1, C, H, W]

# 像素级信噪比门控：方差太大（说明这位置各图没对齐）就自动压小权重
snr_gate = torch.sigmoid((G_mean.abs() / G_std) - threshold)
G_clean = G_mean * snr_gate
```

* 配合**时间步解耦**：在加噪步 `t` 靠近纯噪声（定构图阶段）时把 `alpha(t)` 衰减掉，只在中低噪期（修结构、质感阶段）放开 `alpha(t)`，可以大幅缓解“构图越训越僵硬”的问题。

---

## 怎么串成一个完整的新算法？

如果打算写成一篇方法完整的论文，这三个改动其实正好对应同一个核心动机——**解耦 ART 的“盲目全局推力”**：

1. **空间上**：用 **相似度加权 `G_i`（方向二）** 替代全局平均 `G`，解决空间错位与模式坍塌；
2. **分布上**：用 **速度统计量锁定 / 轻量 Top-K 锚定（方向一）** 替代无约束叠加，解决 OOD 漂移与过饱和；
3. **机制上**：保留 ART 的**单权重 + 两步 MSE 纠偏 + 单向熔断**，保住它的极速收敛和低显存优势。

你可以先在现有实验脚本里，单独把方向一（统计量锁定，5 行代码）**和**方向二（`G_local`，6 行代码）接上去跑一组快速消融，看 Reward 涨分速度、美学分和多样性指标（比如同 Prompt 生成图的 LPIPS / DINO 多样性）的变化，很快就能验证哪块收益最大。
