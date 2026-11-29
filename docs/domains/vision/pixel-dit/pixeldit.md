---
type: paper
tags: ['Diffusion', 'DiT']
status: reading
summary: 'Section 2.2 梳理了像素空间扩散模型从“早于潜在扩散诞生 $\to$ 因算力瓶颈受阻 $\to$ 近年借新架构重返舞台”的完整演进脉络。'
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

### 交互动图

<p><a :href="withBase('/pixeldit-architecture.html')" target="_blank" rel="noopener noreferrer">在新标签页打开交互动图</a></p>

<iframe
  :src="withBase('/pixeldit-architecture.html')"
  title="PixelDiT 宏观架构与数据流动图"
  loading="lazy"
  sandbox="allow-scripts"
  style="display: block; width: 100%; height: 660px; border: 1px solid var(--vp-c-divider); border-radius: 12px;"
></iframe>
