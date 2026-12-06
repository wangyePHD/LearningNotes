---
type: paper
tags: ['Diffusion', 'DiT']
status: reading
summary: 'Section 2.2 梳理了像素空间扩散模型从“早于潜在扩散诞生 $\to$ 因算力瓶颈受阻 $\to$ 近年借新架构重返舞台”的完整演进脉络。'
related: ['/domains/vision/sfd-semantic-first-diffusion', '/domains/vision/mage-flow']
---

<script setup>
import { withBase } from 'vitepress'
</script>

# PixelDiT

## Section 2.2 相关工作

![像素空间扩散演进脑图：早期直接去噪与级联 → 省显存卷积架构 → 多种生成范式并行 → 同期路线与 PixelDiT 的定位](./pixeldit-related-work.svg)

<details>
<summary>展开完整文字笔记</summary>

**Section 2.2** 梳理了像素空间扩散模型从“早于潜在扩散诞生 $\to$ 因算力瓶颈受阻 $\to$ 近年借新架构重返舞台”的完整演进脉络。核心主线始终围绕一个痛点：**如何在没有 VAE 压缩的情况下，克服分辨率升高带来的平方级计算与显存爆炸**。

### 2021–2022: 早期奠基与级联探索

像素空间扩散其实早于潜在扩散（LDM）出现：

* **ADM [27]**：首次在像素空间通过直接去噪确立了超越 GAN 的高画质。
* **CDM [20]**：通过**多尺度级联管线**（低分生成 + 逐级超分）来解决高分辨率合成问题。
* **瓶颈**：图像分辨率一高，计算和显存开销呈平方级暴涨，导致端到端训练百万像素（$1024^2$）模型代价高到不可行。

### 2023–2025: 省显存卷积架构的回归

* **Simple Diffusion (SiD / SiD2) [18, 19]**：通过简化网络结构、优化带跳跃连接（skip connections）的高效卷积/混合架构，大幅降低显存占用，让端到端像素扩散重新具备竞争力。

### 2025: 多范式架构创新，重返像素空间

研究者开始从不同生成范式切入，试图绕开纯像素 Attention 的算力墙：

* **JetFormer [13]**：直接在原始像素和文本上做**自回归**生成。
* **Fractal Generative Models [21]**：引入分形（Fractal）递归结构来建模长程空间依赖。
* **PixelFlow [17]**：提出**层次化流匹配**（多尺度渐进）像素空间模型。
* **PixNerd [12]**：引入轻量级神经场（Neural Field）层来实现高效的像素空间扩散。

### 2025 同期: 同期工作与纯 Transformer 破局

与 PixelDiT 同期出现的三条新思路，以及本文的差异化定位：

* **EPG [15]**：采用**两阶段框架**，先做自监督预训练，再做生成式微调。
* **FARMER [14]**：将归一化流（Normalizing Flows）与自回归建模结合，处理高维像素。
* **JiT [16]**：证明朴素 Transformer 只要把预测目标改为直接预测干净图像（**$x_0$-prediction**），就能高效建模高维像素。
* **PixelDiT（本文）**：区别于上述所有路线，提出**纯 Transformer、单阶段端到端**的双层架构，直接把像素空间扩散训到了 **$1024^2$** 分辨率。

---

如果用一句话串联整段逻辑：**过去几年像素空间生成一直在“卷积/混合架构”、“自回归/分形/神经场”和“两阶段/改预测目标”之间寻找出路，而 PixelDiT 的野心是用最纯粹的 Transformer 架构，直接端到端打通 $1024^2$ 高清像素生成。**

</details>

## Section 3 方法：全局理解

### 3.1 Dual-level DiT Architecture

**核心思想：** 把图像生成拆成「先定大局、再修细节」两级流水线，让语义推理在低分辨率网格上快速完成，减轻像素级计算的负担。

![PixelDiT 论文 Figure 2：左侧为双层总体架构，右侧为 PiT Block 的内部结构](./pixeldit-fig02-architecture.png)

*来源：Yongsheng Yu et al., PixelDiT，[arXiv v2 PDF 第 3 页，Figure 2](https://arxiv.org/pdf/2511.20645v2#page=3)，保留原图与图注。*

#### 一、双层分工

**Patch-level 路径（$N$ 层 DiT Block）—— 抓全局语义**

- 将输入图像切成大块（Patch），在短序列上做全局交互。
- 通过时间步与类别构成的全局条件进行统一调制，所有 Patch 共享同一套调制参数。
- **输出：** 提炼好的全局语义特征（结合时间步），作为「指导信号」传给下一级。

**Pixel-level 路径（$M$ 层 PiT Block）—— 修局部纹理**

- 直接在逐像素级别处理图像，接收来自 Patch 路径的语义指导信号。
- 专门负责恢复高频纹理与精细边缘，并生成最终输出。

#### 二、为什么这样设计有效？（Design Notes）

- **大 Patch 提速：** 细节精修交给 Pixel 路径，Patch 路径可以使用更大的 Patch 尺寸，大幅缩短序列长度、加快推理速度。
- **小维度省算力：** Pixel 路径虽然要处理密集的像素，但只需要极小的隐藏维度（远小于 Patch 路径），保证逐像素计算依然高效。

#### 三、Patch-level 核心代码

官方仓库：[NVlabs/PixelDiT](https://github.com/NVlabs/PixelDiT)。这里看的是论文 §3.1 最直接对应的**类别条件生成版**：[`PixDiT.forward()`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L249-L265) 和 [`AugmentedDiTBlock`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L22-L38)。

**从带噪图像到语义条件（逐行注释）**

```python
# 步长等于块大小，切出 L 个不重叠的 p×p Patch：[B, L, C*p*p]。
# ImageNet-256 XL 用 p=16，每张图得到 16×16=256 个 Patch。
patches = unfold(x, kernel_size=p, stride=p).transpose(1, 2)

# 每个 Patch 线性投影为一个 token：[B, L, C*p*p] → [B, L, D]。
s = patch_projection(patches)

# 在 Patch 网格上计算 2D RoPE，供各层 Attention 使用（见下方的位置编码）。
pos = patch_grid_rope(H // p, W // p)

# 时间步嵌入与类别嵌入各自保留一个长度为 1 的 token 维。
t_emb = timestep_embedding(t)  # [B, 1, D]：当前去噪时间步
y_emb = class_embedding(y)     # [B, 1, D]：图像类别
c = silu(t_emb + y_emb)         # [B, 1, D]：整张图共享的调制条件

# N 层 DiT 都接收同一个 c，但各层有自己的 AdaLN 投影。
for block in patch_blocks:
    # Patch 之间通过 Attention 交互；输出仍是每个 Patch 一个 token。
    s = block(s, c, pos)        # [B, L, D] → [B, L, D]

# 论文写 s_cond = s_N + t；实现中相加后还过一次 SiLU。
# 合并 batch 和 Patch 维后，每行仍对应一个 Patch，交给 PiT 调制像素。
s_cond = silu(s + t_emb).reshape(B * L, D)
```

源码对照：[`PatchTokenEmbedder`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/modules.py#L258-L275)、[ImageNet-256 XL 配置](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pix256_xl.yaml#L48-L57)。

**一个 Patch DiT Block 内部（逐行注释）**

```python
# 当前层由全局条件 c 生成六组参数：[B, 1, D] → [B, 1, 6*D]。
params = adaln_projection(c)

# Attention 和 FFN 各一组 shift、scale、gate，每组为 [B, 1, D]。
shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = params.chunk(6, dim=-1)

# Attention 分支：先做 RMSNorm，再把 AdaLN 调制广播给 L 个 Patch。
h = rmsnorm1(s)
h = h * (1 + scale_a) + shift_a  # apply_adaln：各 Patch 用同一套参数
h = rotary_attention(h, pos)     # 用 2D RoPE 做 Patch 间的全局 Attention
s = s + gate_a * h               # 门控后加回原来的语义 token

# FFN 分支：对 Attention 更新后的 token 再做归一化与调制。
h = rmsnorm2(s)
h = h * (1 + scale_f) + shift_f  # FFN 用自己的 shift 和 scale
h = ffn(h)                       # 逐 token 更新特征
s = s + gate_f * h               # 门控残差；各 Patch 的语义 token 仍独立保留
```

源码对照：[`AugmentedDiTBlock.forward()`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L34-L38)、[`apply_adaln`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/modules.py#L59-L60)。以上两段均为对照源码的示意代码。

##### Patch 网格上的 2D RoPE

**Patch 的 `idx` 从左上角的 `0` 开始，每行从左往右编号，走完一行再接下一行。** 行号 `row` 和列号 `col` 都从 `0` 开始：

```python
Gw = W // p           # 图片宽度 ÷ Patch 边长 = 每行的 Patch 数
idx = row * Gw + col  # 跳过前面 row 行，再向右走 col 格
```

例如，`256×256` 的图用 `16×16` 的 Patch，切成 `16×16` 的网格。每行有 `16` 块，编号如下：

```text
第 0 行：  0    1    2  …   15
第 1 行： 16   17   18  …   31
   …
第 15 行：240  241  242  …  255
```

所以 `(row=1, col=2)` 那块的编号是 **`1 * 16 + 2 = 18`**。`unfold` 切出的 token 和 `pos` 表用同样的顺序：**`pos[18]` 对应 `idx=18` 的 Patch**。

<details>
<summary>展开实现细节与源码</summary>

```python
# 示意代码：对应类别条件版的 fetch_pos / precompute_freqs_cis_2d。
Gh, Gw = H // p, W // p            # Patch 网格的行数和列数
L, d = Gh * Gw, D // num_heads    # token 数；d 是单个 Attention head 的宽度

# 官方实现不是直接用整数行列号，而是把各轴均匀取点到 [0, 16]。
xs, ys = torch.linspace(0, 16, Gw), torch.linspace(0, 16, Gh)

# 先行后列排成网格；展平后顺序与 unfold 产生的 Patch token 一致。
ys, xs = torch.meshgrid(ys, xs, indexing="ij")

# 每轴用 d/4 个频率：每个旋转占 2 个实数通道，横、纵各占一半。
inv_freq = 10000 ** (-4 * torch.arange(d // 4).float() / d)

# 每个位置的旋转角度 = 轴坐标 × 频率；angle_x / angle_y 都是 [L, d/4]。
angle_x = xs.reshape(L, 1) * inv_freq
angle_y = ys.reshape(L, 1) * inv_freq

# 按 x₀, y₀, x₁, y₁, … 交错排列角度，再变成单位复数旋转因子。
angles = torch.stack((angle_x, angle_y), dim=-1).reshape(L, d // 2)
pos = torch.exp(1j * angles)       # [L, d/2]，每个因子旋转一对实数通道
```

进入 Attention 后，代码把 **Q、K 的相邻两个通道**视为一个复数，乘上该 Patch 的 `pos`，再转回实数；**V 不做旋转**。这样，Q 和 K 做点积时，旋转产生的相位差由两个 Patch 的横、纵坐标差决定。以 ImageNet-256 XL 为例：网格是 `16×16`，单头宽度是 `1152 / 16 = 72`，所以 `pos` 是 **`[256, 36]`** 的复数表。同一网格大小下，这张表由 `fetch_pos` 缓存复用。

源码对照：[`fetch_pos`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L225-L231)、[`precompute_freqs_cis_2d`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/modules.py#L137-L149)、[`apply_rotary_emb`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/modules.py#L170-L180)。

</details>

### 3.2 Pixel Transformer Block

**PiT Block 可以理解成「拿着 Patch 给的指导，逐像素修图」。** 它用 **Pixel-wise AdaLN** 决定同一个 Patch 里的每个像素怎么更新；但如果让全图像素直接做 Attention，就会太贵，所以它先把每个 Patch 的像素临时压成一个 token，做完全图 Attention 再展开回像素。这后一件事叫 **Pixel Token Compaction**。

#### Pixel-wise AdaLN Modulation

![PixelDiT Figure 3：全局共享、Patch 内共享、逐像素调制三种方式](./pixeldit-fig03-adaln.png)

*来源：Yongsheng Yu et al., PixelDiT，[arXiv v2 PDF 第 4 页，Figure 3](https://arxiv.org/pdf/2511.20645v2#page=4)，保留原图与图注。*

**读图 3 时，只看一件事：谁共用一套调制参数？**

| 图中方案 | 调制参数怎么分 |
| --- | --- |
| **A · Global** | 整张图只用一套。 |
| **B · Patch-wise** | 每个 Patch 有自己的一套，但块内所有像素都复制这一套。 |
| **C · Pixel-wise（本文）** | 还是每个 Patch 提供一个语义 token，但它一次生成 $p^2$ 套参数，块内每个像素位置取自己那一套。 |

**B 和 C 的差别不在输入，而在输出。** 两者都用同一个 Patch 的语义 token；B 把一套参数复制给所有像素，C 直接为各个像素位置生成参数。比如 `16×16` 的 Patch，C 会为这 **256 个像素位置**各留一套参数。图 C 把这一步标为 `MLP`；论文式（7）和[公开实现](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L125-L127)具体用的是一层线性投影 `Linear`，不是给每个像素单独建一层网络。

**源码怎么把参数分到每个像素？**

[`PixelTokenEmbedder.forward()`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L74-L92) 先把每个像素投影成一个 token，再按 Patch 分组。像前面的 Patch 编号一样，块内像素也是**从左到右、从上到下**：`pixel_idx = 块内行号 × p + 块内列号`。因此，`x` 的某个像素位置和 `params` 的同一个位置就能直接对上。

```python
# 示意代码：对应 PiTBlock.forward 的默认六组参数路径。
# x: [B*L, p*p, D_pix]，每个 Patch 有 p*p 个像素 token。
# s_cond: [B*L, D]，每个 Patch 有一个语义 token。

# 对每个 Patch，一次生成它所有像素的调制参数，不做 repeat。
flat_params = adaln_projection(s_cond)              # [B*L, p*p*6*D_pix]

# 展开像素维：params[g, i] 就配给第 g 个 Patch 的第 i 个像素。
params = flat_params.reshape(B * L, p * p, 6 * D_pix)

# 沿最后一维切六组：Attention、FFN 各一套 shift / scale / gate。
shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = params.chunk(6, dim=-1)

# Attention 前：每个像素先归一化，再用自己的 scale / shift 调整特征。
h = rmsnorm1(x) * (1 + scale_a) + shift_a

# Attention 内部的压缩和展开先略过；结果已回到逐像素的形状。
attn_pixels = compact_attend_expand(h)

# 每个像素用自己的 gate 决定 Attention 的更新加回多少。
x = x + gate_a * attn_pixels

# FFN 同理：用它自己的 scale / shift 调输入，用 gate 控制加回量。
h = rmsnorm2(x) * (1 + scale_f) + shift_f
x = x + gate_f * ffn(h)
```

源码对照：[`PiTBlock.forward()`：展开参数、切六组、应用逐像素调制](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L138-L168)。

#### Pixel Token Compaction

**每个 Patch 先派一个「代表」跟全图其他 Patch 交流，再把交流结果分回块里的每个像素。** 这样需要做全局 Attention 的不是全图每个像素，而是每个 Patch 的代表。对照 [Figure 2 右半图](https://arxiv.org/pdf/2511.20645v2#page=3)，只看中间三个框：**Linear Compress → MHSA → Linear Expand**。

1. **压缩：** 把一个 Patch 内的像素特征拼接起来，用一层可学习的 `Linear` 变成一个 token。这个 token 来自 **像素路径的当前特征**，不是上一节用来指导像素的 Patch 语义 token。
2. **交流：** 全图每个 Patch 一个 token，它们之间做全局 Attention。以 `256×256` 的图、`16×16` 的 Patch 为例，Attention 只看 **256 个 token**，而不是 **65,536 个像素 token**。缩短的是 Attention 的序列长度。
3. **展开：** 再用一层 `Linear` 把每个代表的结果拆成 `16×16` 份，给块内每个像素各一份更新。更新通过**残差**加回原来的像素特征，所以展开不需要从代表 token 里重建原来的像素。

<details>
<summary>展开逐行源码对照</summary>

```python
# 示意代码：h 是经过 Pixel-wise AdaLN 的像素特征。
# [B*L, p*p, D_pix]：每个 Patch 仍有 p*p 个像素 token。
flat = h.reshape(B * L, p * p * D_pix)          # 拼接块内像素特征，不是取平均

# 学习如何汇总一个 Patch：p*p*D_pix → D_attn。
reps = compress_to_attn(flat).reshape(B, L, D_attn)

# 全图的 L 个代表做 Attention；pos_comp 对应 Patch 网格。
updated = attention(reps, pos_comp)            # [B, L, D_attn]

# 学习如何把一份交流结果分给块内每个像素：D_attn → p*p*D_pix。
delta = expand_from_attn(updated).reshape(B * L, p * p, D_pix)

# 默认 AdaLN 路径：原像素特征 x 走残差，gate_a 决定各像素加回多少。
x = x + gate_a * delta
```

源码对照：[`PiTBlock.__init__()` 的两层线性投影](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L109-L121)、[`PiTBlock.forward()` 的压缩、Attention、展开和残差](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L152-L167)。

</details>

### 3.3 PixelDiT for Text-to-Image Generation

**文字只进 Patch 路径，Pixel 路径不用改。** 提示词先由冻结的 Gemma-2 编成文本 token，再和图像的 Patch token 一起进入 MM-DiT，让文本信息融入 Patch 的语义特征。Pixel 路径还是用这些语义特征和时间步来修细节，不直接接收文本 token。简单说：**文字告诉 Patch 路径画什么，Patch 路径再指导 Pixel 路径怎么修细节。**

### 3.4 Training Objectives

**训练损失示意代码**

```python
# 1. 前向传播：同时拿到最终预测的速度场，以及 Patch 路径第 8 层的中间特征
v_pred, mid_feat = model(x_t, t, y)           # v_pred: [B, 3, H, W], mid_feat: [B, L, D]

# 2. Rectified Flow 速度匹配损失 (Eq. 8)
loss_diff = F.mse_loss(v_pred, v_target)

# 3. REPA 特征对齐损失 (对齐冻结的 DINOv2)
with torch.no_grad():
    dino_feat = frozen_dinov2(x_clean)        # [B, L, D_dino]
loss_repa = repa_cosine_loss(proj(mid_feat), dino_feat)

# 4. 总损失
loss = loss_diff + 0.5 * loss_repa
```

### 交互动图

<p><a :href="withBase('/pixeldit-architecture.html')" target="_blank" rel="noopener noreferrer">在新标签页打开交互动图</a></p>

<iframe
  :src="withBase('/pixeldit-architecture.html')"
  title="PixelDiT 宏观架构与数据流动图"
  loading="lazy"
  sandbox="allow-scripts"
  style="display: block; width: 100%; height: 660px; border: 1px solid var(--vp-c-divider); border-radius: 12px;"
></iframe>

## Section 4 实验

### 4.1 Implementation Details

两条训练路线都先在较低分辨率训练，再微调到较高分辨率：**ImageNet `256 → 512`，文生图 `512 → 1024`**。[论文 §4.1（PDF 第 6–7 页）](https://arxiv.org/pdf/2511.20645v2#page=6)

#### 类别条件生成（ImageNet）

- **模型与数据：** PixelDiT-XL，隐藏维度 `1152`，Patch / Pixel 路径分别 `26 / 4` 层。按 DiT 的设置在 ImageNet-1K 上训练；论文描述使用 [41] 的工具把图像缩放到 `512×512`，并采用 ADM 预处理流程。
- **共同设置：** logit-normal 采样、EMA 衰减 `0.9999`、AdamW（β = `0.9, 0.999`）、batch size `256`、BF16 混合精度。REPA 对齐用 Patch 路径**第 8 个 block**，权重 `λ_repa = 0.5`。

| 训练分辨率 | 训练安排 | 学习率 | 梯度裁剪 |
| --- | --- | --- | --- |
| `256×256` | 先训练；第 `320` epoch 的 checkpoint 用于下一阶段 | 前 `160` epochs：`1e-4`；之后 `1e-5` | 起初 `1.0`，之后 `0.5` |
| `512×512` | 从上面的 `256×256` checkpoint 微调 `530` epochs | `1e-5` | `0.5` |

#### 文生图（PixelDiT-T2I）

- **模型与数据：** Gemma-2 文本编码器，Patch 路径用 MM-DiT。隐藏维度 `1536`，Patch / Pixel 路径分别 `14 / 2` 层。数据是约 **2,600 万**对 `1024²` 分辨率量级的图文样本，包含不同宽高比。
- **共同设置：** 两阶段均用 AdamW 和论文 [3] 的 shifting 策略；论文在 `512×512` 预训练处给出的 AdamW β 为 `0.9, 0.999`。

| 训练分辨率 | 训练安排 | 学习率 | Batch size | Shift α | 梯度裁剪 |
| --- | --- | --- | --- | --- | --- |
| `512×512` | 从零预训练 `400K` 步 | `1e-4` | `1024` | `3.0` | `0.5` |
| `1024×1024` | 接着微调 `100K` 步 | `2e-5` | `768` | `4.0` | `0.1` |

#### 评估与推理

| 评估对象 | 评估样本与指标 | Guidance scale | Guidance 生效区间 / Shift |
| --- | --- | --- | --- |
| ImageNet `256×256` · `80` epoch checkpoint | 按 ADM 口径，用 `50K` 样本报告 gFID、sFID、Inception Score、Precision / Recall | `3.25` | `[0.1, 1.0]` |
| ImageNet `256×256` · 其余评估默认 | 同上 | `2.75` | `[0.1, 0.9]` |
| ImageNet `512×512` | 同上 | `3.5` | `[0.1, 1.0]` |
| 文生图 `512×512`、`1024×1024` | GenEval：`533` 条 prompt；DPG-Bench：`1065` 条 prompt | 默认 `4.5` | Shift 跟随对应分辨率的训练设置：`3.0` / `4.0` |

**推理采样：** 两类任务都用 BF16 的 **FlowDPMSolver**（Rectified Flow 下改造的 DPMSolver++）；默认 **ImageNet `100` 步，文生图 `25` 步**。

### 4.2–4.5 实验结果：3 个主战场 + 1 组核心消融

#### 一、ImageNet 类条件生成（Table 1、2、15）

**想证明什么：** 像素空间模型也能做到表内领先的 gFID、较快收敛，单次前向算力和潜在扩散在同一量级。

- **$256\times256$（Table 1）：** PixelDiT-XL（797M）训 **320 epochs** 得到 **gFID 1.61**，优于 PixelFlow（1.98）、PixNerd（1.93）和 JiT-G（1.82，2B 参数）；**80 epochs** 时已到 **2.36**。
- **$512\times512$（Table 2）：** **gFID 1.81**，是表中像素模型的最佳 gFID，也优于潜在扩散模型 REPA（2.08）。
- **单次前向算力（Table 15）：** 在 $256\times256$ 下是 **311 GFLOPs**，与表中潜在扩散模型的 **238–292 GFLOPs** 在同一量级。

![Table 1：ImageNet 256×256 类条件生成对比](./experiments/table01-imagenet256.png)

*[Table 1 · arXiv v2 PDF 第 5 页](https://arxiv.org/pdf/2511.20645v2#page=5)*

![Table 2：ImageNet 512×512 类条件生成对比](./experiments/table02-imagenet512.png)

*[Table 2 · arXiv v2 PDF 第 6 页](https://arxiv.org/pdf/2511.20645v2#page=6)*

<details>
<summary>展开 Table 15：单次前向算力对照</summary>

![Table 15：ImageNet 256×256 单次前向 GFLOPs 对比](./experiments/table15-compute-comparison.png)

*[Table 15 · arXiv v2 PDF 第 17 页](https://arxiv.org/pdf/2511.20645v2#page=17)*

</details>

#### 二、文生图 T2I（Table 4）

**想证明什么：** 纯像素架构可以扩到 $1024\times1024$，用 **1.3B** 参数在画质评测和吞吐量上保持竞争力。

- **$512\times512$：** **GenEval 0.78 / DPG 83.7**，吞吐量 **1.07 samples/s**；这三项都高于表中的 PixelFlow 和 PixNerd。
- **$1024\times1024$：** **GenEval 0.74 / DPG 83.5**。GenEval 高于 12B 的 FLUX-dev 和 DALL-E 3（均为 0.67）；DPG 与 DALL-E 3 持平，略低于 FLUX-dev（84.0）。按表中口径，吞吐量是 **0.33 vs. 0.04 samples/s**（PixelDiT vs. FLUX-dev）。

![Table 4：512 与 1024 分辨率的 GenEval、DPG 和吞吐量对比](./experiments/table04-text-to-image.png)

*[Table 4 · arXiv v2 PDF 第 7 页](https://arxiv.org/pdf/2511.20645v2#page=7)*

#### 三、图像编辑保细节（§4.4、Figure 1b、Table 14）

**想证明什么：** 不用 VAE，可以避免编辑前的重建损失，更好地保留未编辑区域的细节。

- **Figure 1b：** 用 FlowEdit 把自行车改成摩托车。看背景墙的小字：FLUX 和 SD3 单独做 VAE 重建时，小字就已经变形；PixelDiT 在完成编辑的同时保留了更多背景细节。
- **Table 14：** 在 **281 个 FlowEdit 样本**上，只统计编辑框外的背景。PixelDiT 的背景 MSE 约为 FLUX 的 **1/6**（**0.0015 vs. 0.0091**）。

![Figure 1b：自行车改摩托车，比较小字在编辑和 VAE 重建后的变化](./experiments/fig01b-flowedit.png)

*[Figure 1b · arXiv v2 PDF 第 1 页](https://arxiv.org/pdf/2511.20645v2#page=1)*

![Table 14：281 个 FlowEdit 样本的背景保真对比](./experiments/table14-background-preservation.png)

*[Table 14 · arXiv v2 PDF 第 16 页](https://arxiv.org/pdf/2511.20645v2#page=16)*

#### 四、核心消融（Table 5、6、Figure 5）

**1. 组件递增（Table 5，80 epochs）**

朴素 DiT/16 **9.84** → 加 RoPE/RMSNorm **8.53** → 双层架构 + Patch-wise AdaLN、但无 Compaction **OOM** → 加 Token Compaction **3.50** → 换成 **Pixel-wise AdaLN，2.36**。数值是 gFID，越低越好。

![Table 5：核心组件递增消融，与 Figure 3 的 A、B、C 对应](./experiments/table05-core-components.png)

*[Table 5 · arXiv v2 PDF 第 8 页](https://arxiv.org/pdf/2511.20645v2#page=8)*

**2. 为什么不能省掉 Compaction 或像素路径的 Attention（Table 6）**

- **去掉 Compaction：** 从 **311** 飙到 **82,247 GFLOPs**，并且训练 OOM。
- **直接删掉像素路径的 Attention：** 80 epochs 的 FID 从 **2.36** 退化到 **2.56**。省掉交互不等于实现同等画质的低成本交互。

![Table 6：移除 Compaction 或像素路径 Attention 的对比](./experiments/table06-token-compaction.png)

*[Table 6 · arXiv v2 PDF 第 9 页](https://arxiv.org/pdf/2511.20645v2#page=9)*

**3. Patch Size 与模型规模（Figure 5）**

看 **Figure 5(a)**：B 模型用小 Patch 的收益明显；到了 **XL**，$p=8$ 和 $p=16$ 的 gFID 曲线差距几乎消失，所以 XL 默认用算力代价更低的 **$p=16$**。

![Figure 5：Patch 尺寸和模型规模如何影响收敛](./experiments/fig05-patch-and-model-size.png)

*[Figure 5 · arXiv v2 PDF 第 8 页](https://arxiv.org/pdf/2511.20645v2#page=8)*

**延伸：** [附录 G：Empirical Insights and Failed Attempts（PDF 第 17–19 页）](https://arxiv.org/pdf/2511.20645v2#page=17)记录了 DCT 调制、Haar 小波、未超过速度预测的 x-prediction，以及去掉 REPA 后训练发散的尝试。
