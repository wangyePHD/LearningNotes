---
type: paper
tags: ['Multimodal', 'Efficiency']
status: reading
summary: 'Tile 的核心特点：最终大小相同，但代表原始画面的空间范围不同。'
related: ['/domains/multimodal/lmms-lab/llava-onevision-2-5', '/domains/multimodal/streaming-video/reading/mage-vl']
---

# TileStream

**A Codec-Guided Omni Model for Offline and Streaming Video Understanding**

[论文原文](https://arxiv.org/pdf/2612.24502) ｜ [返回四项工作总览](./)

## 3.1 Codec-guided RGB Tile Merging

我们先完全忘记模型架构、训练和流式交互，**只看一张图片是怎么被压缩的。**

假设现在有一张视频中的非关键帧，左边是静态背景，右边是正在运动的篮球。原始分辨率为 64×128。

![篮球示例：切块、打分、合并、缩放，背景从四块变成一块，篮球保留四块](/tilestream-basketball.svg)

*TileStream 四步压缩过程：8 Tokens → 5 Tokens。图中 Bit-cost 和预算均为示例。对应[论文 §3.2](https://arxiv.org/html/2612.24502v1#S3.SS2) 和附录 Figure 7。*

### Step 1：将图片切成 32×32 的 Block

这一步和普通 ViT 的 Patchification 思想类似。

```text
┌────┬────┬────┬────┐
│ A  │ B  │ C  │ D  │
├────┼────┼────┼────┤
│ E  │ F  │ G  │ H  │
└────┴────┴────┴────┘
```

每个 Block 对应最终的一个视觉 Token。原本需要 **8 个 Token**。

### Step 2：获取每个 Block 的 Bit-cost

通过 x265 视频编码器，获得编码每个区域所消耗的 Bit 数量。

假设结果如下：

```text
┌────┬────┬────┬────┐
│ 1  │ 2  │ 16 │ 21 │
├────┼────┼────┼────┤
│ 3  │ 4  │ 22 │ 17 │
└────┴────┴────┴────┘
```

- 左边背景基本没有变化，编码开销很低。
- 右边篮球正在运动，编码开销很高。

**Bit-cost 越低，代表这个区域越容易预测，越适合被压缩。**

### Step 3：合并 Bit-cost 最小的相邻区域

作者采用贪心算法。每次寻找两个相邻、能够组成矩形、编码开销之和最小的区域进行合并。

假设我们希望压缩到 5 个 Token。

第一次合并 A 和 B：1 + 2 = 3。

```text
┌─────────┬────┬────┐
│    3    │ 16 │ 21 │
├────┬────┼────┼────┤
│ 3  │ 4  │ 22 │ 17 │
└────┴────┴────┴────┘
```

第二次合并 E 和 F：3 + 4 = 7。

```text
┌─────────┬────┬────┐
│    3    │ 16 │ 21 │
├─────────┼────┼────┤
│    7    │ 22 │ 17 │
└─────────┴────┴────┘
```

第三次合并上下两个区域：3 + 7 = 10。

```text
┌─────────┬────┬────┐
│         │ 16 │ 21 │
│   10    ├────┼────┤
│         │ 22 │ 17 │
└─────────┴────┴────┘
```

现在整个画面被划分为了 5 个区域：

- 1 个 64×64 的大区域。
- 4 个 32×32 的小区域。

**注意！到目前为止，还没有进行任何视觉编码，也没有删除任何像素，只是确定了新的区域划分方式。**

### Step 4：将所有区域 Resize 到 32×32

这是最关键的一步。无论一个区域原本有多大，最终都 Resize 到固定的 32×32。

| 区域 | 原始大小 | Resize 后 | 最终 Token |
|---|---|---|---:|
| A+B+E+F | 64×64 | 32×32 | 1 |
| C | 32×32 | 32×32 | 1 |
| D | 32×32 | 32×32 | 1 |
| G | 32×32 | 32×32 | 1 |
| H | 32×32 | 32×32 | 1 |

每个区域都变成一个标准大小的 RGB Tile，然后再送入原有的视觉编码器。

```text
32×32 RGB Tile
       ↓
4 个 16×16 Patch
       ↓
      ViT
       ↓
  2×2 Patch Merge
       ↓
  1 Visual Token
```

最终从 8 个 Token 变成了 5 个 Token。背景的分辨率降低了，但篮球的分辨率完全没有损失。

### Tile 是什么意思？

**Tile 直译就是「瓷砖」或「图块」。**

在 TileStream 中，Tile 指的是从原始图像中划分出来的、经过 Resize 后统一大小的 RGB 图块。

| | Patch | Tile |
|---|---|---|
| 原始区域大小 | 固定 | 可变 |
| 输入模型的大小 | 16×16 | 32×32 |
| 关系 | 基础视觉单元 | 包含 4 个 Patch |

```text
背景区域 128×128 → Resize → 32×32 Tile → 1 Token
人物区域  32×32 → Resize → 32×32 Tile → 1 Token
```

**Tile 的核心特点：最终大小相同，但代表原始画面的空间范围不同。**

重要区域用小块精细表示，不重要区域用大块粗略表示。

### 和之前几篇论文的本质区别

面对一个不重要的静态背景：

- **[OneVision-Encoder](./onevision-encoder)**：这个区域不重要，直接不要了。
- **TileStream**：这个区域不重要，原来用 4 个 Token 表示，现在用 1 个 Token 表示就够了。

所以特别注意，**TileStream 的区域合并发生在 RGB 像素空间、ViT 编码之前，而不是在 Feature Space 中将多个 Token 求平均。**

本质上，它利用 Codec 实现了一种**空间自适应的下采样（Spatially Adaptive Downsampling）**。
