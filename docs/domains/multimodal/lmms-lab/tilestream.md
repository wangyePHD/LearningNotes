---
type: paper
tags: ['Multimodal', 'Efficiency']
status: done
summary: '3.1 解决输入端的 Token 预算问题，3.2 解决输出端的 Token 预算问题。'
related: ['/domains/multimodal/lmms-lab/llava-onevision-2-5', '/domains/multimodal/streaming-video/reading/mage-vl']
---

# TileStream

**A Codec-Guided Omni Model for Offline and Streaming Video Understanding**

2026.12.15 ｜ [论文原文](https://arxiv.org/pdf/2612.24502) ｜ [HTML](https://arxiv.org/html/2612.24502v1) ｜ [返回四项工作总览](./) ｜ [论文精读脑图](../streaming-video/reading/)

> **输入端：** 低信息量区域不直接丢弃，而是先合并，再 Resize。牺牲局部细节，保留完整的空间覆盖。
>
> **输出端：** LLM 预测一个 Decision Token，决定这一秒要不要说话，如果说，说多少。

## 1. Motivation：前人的什么问题没有解决？

> 既然某个区域的信息量比较低，为什么一定要删除它？能不能只是降低它的分辨率？

这是从 **Token Selection（选择）到 Token Merging（合并）** 的转变。

### ① Patch Selection 会破坏空间完整性

假设一个人在组装电脑。他的手不断移动，但桌子上的主板、螺丝、零件可能长期保持静止。

如果仅仅保留运动区域，模型可能看到了手的运动，却不知道手正在操作什么东西。

![原文 Figure 6：组装电脑时，合并区域与直接选择 Patch 的对照](/tilestream-qualitative_tiles.png)

*原文 Figure 6。从上往下：原始视频画面、Codec Bit-cost 分布、TileStream 合并后的画面、传统 Codec Patch Selection。*

注意第三行和第四行的差异。传统方法直接删除低重要性区域，导致大量画面缺失。而 TileStream 即使只使用几十个 Token，仍然保留完整画面的空间覆盖，只是部分区域变得模糊。

### ② 直接编码 Codec 信息需要额外的模型和训练

例如 [CoPE-VideoLM](../streaming-video/reading/cope-videolm)，需要单独设计 Δ-Encoder，还需要进行特征空间对齐训练。

TileStream 希望同时满足三个目标：

- 降低视觉 Token 数量。
- 保留每个采样帧的完整空间覆盖。
- 直接复用已有的预训练 RGB Vision Encoder。

它的解决方案就是：**根据区域的信息量，动态分配空间分辨率。**

## 2. Architecture：整体架构

![原文 Figure 2：左侧为 Codec 引导的视觉输入，右侧为流式音视频交互](/tilestream-model_arch.png)

*原文 Figure 2。左边看如何根据 Codec 信息压缩视觉输入，右边看如何实现流式音视频交互。*

| 模块 | 初始化来源 |
|---|---|
| Vision Encoder | Qwen3.5-9B 的视觉编码器 |
| Audio Encoder | Qwen2-Audio |
| LLM | Qwen3.5-9B |
| Audio Adapter | 新增线性映射层 |

**它没有使用 OneVision-Encoder，也没有重新训练一个类似 Mage-ViT 的视觉基座，而是直接复用 Qwen3.5 的视觉编码器架构和预训练权重。**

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

## 3.2 Unified Offline and Online Inference

先记住一个前提：**TileStream 将连续的视频流按照一秒为单位进行处理。**

<div class="ts-figure">
  <img src="/tilestream-fig2b.png" alt="原文 Figure 2(b)：从左列的音视频输入、LLM、决策 Token 到输出，再看右列的下一个窗口" />
  <span style="top:22%">1</span><span style="top:56%">2</span><span style="top:70%">3</span><span style="top:84%">4</span>
</div>

*原文 Figure 2(b)，左侧加了阅读顺序标记。左列表示第 k 秒，右列表示第 k+1 秒。两个窗口共用一个模型。*

我们先只看左列，从上往下看。

### ① Input Window：接收当前一秒的信息

假设正在播放一个做饭的视频。这一秒同时有画面和声音。

```text
         第 k 秒
       /         \
    视频           音频
     │              │
 Tile Merging       │
     │              │
 Vision Tower    Audio Tower
     │              │
Visual Tokens    Audio Tokens
```

- **Vision Tower**：就是刚才 3.1 学习的内容，将不同区域划分成不同大小的 Tile，再进行视觉编码。
- **Audio Tower**：使用 Qwen2-Audio 的音频编码器，将这一秒的声音编码成 25 个 Audio Token。

因此每一秒输入模型的内容就是：

$$
[V_k,A_k,Q_k]
$$

其中 $Q_k$ 是用户在这一秒提出的问题，如果没有提问就为空。

### ② LLM：理解当前发生了什么

图中绿色的长方形就是 Qwen3.5-9B。

它接收当前一秒的视觉和音频信息，同时利用 KV Cache 访问之前的历史上下文。

```text
历史窗口（KV Cache）
         │
         ▼
[V₁ A₁ Q₁ O₁] ... [Vₖ Aₖ Qₖ]
                         │
                         ▼
                        LLM
```

所以模型知道之前发生了什么，而不是独立地理解每一秒的视频。

### ③ Decision Token：决定要不要说话

注意原图中紫色的 **Decision Token**，这是最关键的地方。

LLM 并不是直接生成回答，而是首先预测一个决策 Token。它有四种选择：

| 第一个输出 Token | 含义 |
|---|---|
| `<sil>` | 这一秒保持沉默 |
| $\rho_{13}$ | 回答，采用低输出速率 |
| $\rho_{25}$ | 回答，采用中等输出速率 |
| $\rho_{50}$ | 回答，采用高输出速率 |

**一个 Decision Token 同时决定了两件事情：是否说话，以及这一秒允许输出多少文本。**

不需要像 [Mage-VL](../streaming-video/reading/mage-vl) 一样额外训练一个独立 Gate。

### ④ Control-rate Output：生成具体回答

现在看原图最下面的部分。

```text
[She] [cuts] [the] [roast.] ... [fill] [eos]
```

也就是：

> 她正在切烤肉。

假设模型刚才选择了一个允许生成 13 个文本 Token 的速率档位，但当前回答只用了 4 个 Token。那么剩余位置使用填充 Token 补齐。

```text
[Rate Token]
     ↓
[She][cuts][the][roast.][PAD]...[PAD][EOS]
```

如果回答内容太长，这一秒说不完，则可以延续到后面的窗口。

这样做的目的是**限制每一秒的生成计算量，避免一次过长的回答阻塞后续视频处理。**

### 为什么输入是 k，输出却是 k+1？

你仔细看原图：

- 左上角：**Input window k**
- 左下角：**Output Window k+1**
- 右上角：**Input window k+1**

这是因为模型需要等第 $k$ 秒的视频收集完毕，才能根据这一秒的信息生成回答。因此，在收集下一秒视频的同时，生成上一秒对应的回答。

<div class="ts-time" role="group" aria-label="同色对应同一段内容，输出比输入晚一个窗口">
  <b></b><b>第 1 秒</b><b>第 2 秒</b><b>第 3 秒</b>
  <b>收集输入</b><span class="a">A · 切开烤肉</span><span class="b">B · 展示馅料</span><span>下一段画面</span>
  <b>生成输出</b><span>等待首个窗口</span><span class="a">描述 A</span><span class="b">描述 B</span>
</div>

同色表示同一段内容。第 2 秒收集 B，同时生成对 A 的描述。这就是图中标注的 **Overlap with input k+1**。

所以它天然存在一个一秒窗口的延迟下限，并不是画面发生变化的瞬间就能响应。

### 如何同时支持离线和在线理解？

```text
离线模式：
[V1 A1] [V2 A2] [V3 A3] [Question] → Answer

在线模式：
[V1 A1 Q1] → Silence
[V2 A2]    → Silence
[V3 A3]    → Response
[V4 A4]    → Silence
```

两者使用相同的模型权重和序列格式，区别在于问题与回答出现的时间位置。

原文附录 Table 11 有一个真实案例。用户给模型播放数学教学视频，并要求：

> 每当视频中出现一个新的几何绘制步骤时，用一句话告诉我。

| 时间 | 视频内容或用户输入 | 模型输出 |
|---|---|---|
| 0s | 用户提出要求 | Silence |
| 1–6s | 持续观察 | Silence |
| 7s | 绘制直角三角形 | 正在绘制一个直角三角形。 |
| 8–10s | 持续观察 | Silence |
| 11s | 标注三角形边长 | 三角形的边上出现了标注。 |
| 15s | 绘制两个圆 | 三角形内部绘制了两个圆。 |
| 2min29s | 用户询问正在使用什么定理 | 回答定理名称 |

**TileStream 的主动响应可以直接结合用户指令。** 这正是我们上一节讨论的 Instruction-conditioned Proactive Response。

### 把 3.1 和 3.2 串起来

```text
           每一秒的视频和声音
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
    3.1 Tile Merging      Audio Encoder
          │                   │
   动态数量 Visual Tokens   25 Audio Tokens
          │                   │
          └─────────┬─────────┘
                    ▼
                   LLM
                    │
                    ▼
           3.2 Decision Token
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
        Silence          Rate Token
          │                   │
        不回答           按预算生成文本
```

**3.1 解决输入端的 Token 预算问题，3.2 解决输出端的 Token 预算问题。**

## 4. Training：怎么训练的？

**Single-Stage Post-training，单阶段后训练。**

```text
Pretrained Qwen3.5-9B
          +
Pretrained Qwen2-Audio
          │
          ▼
  Unified Multimodal Data
          │
          ▼
   Full-Parameter SFT
          │
          ▼
      TileStream
```

### 4.1 训练数据

作者将不同任务统一转换为带时间戳的序列格式。

| 任务 | 训练形式 |
|---|---|
| 离线视频问答 | 视频结束之后回答 |
| 流式视频问答 | 用户提问后在对应时间窗口回答 |
| 视频解说 | 在对应事件发生时输出描述 |
| ASR | 按时间窗口输出语音转录 |
| 主动响应 | 在指定事件发生时输出回答 |

没有输出的时刻使用 Silence Token 进行监督。

### 4.2 训练配置

根据附录 Table 5：

| 参数 | 设置 |
|---|---|
| 训练样本量 | 约 2.16M |
| 训练数据来源 | 20 个 |
| 训练 Token | 10.2B |
| Training Steps | 3,200 |
| Learning Rate | 5e-5 |
| Optimizer | AdamW |
| 最大 Packed Sequence | 110K Tokens |
| GPU | 64 张 |
| 训练时间 | 94.6 小时 |
| 训练模块 | 全参数 |
| Loss | Next-Token Prediction |
| RL | 无 |

训练目标就是标准的：

$$
\mathcal L=-\sum_t\log p_\theta(y_t\mid y_{<t},X)
$$

其中监督目标包括 Silence Token、Rate Token 和实际生成的文本 Token。

### 为什么只需要一个阶段？

因为它始终使用 RGB 输入。不像 CoPE 需要重新学习运动矢量和残差的视觉特征对齐，也不像 Mage-VL 需要重新预训练完整的视觉基座。

它主要需要让已有模型适应动态分辨率的 RGB Tiles、新加入的音频信息和流式交互的特殊 Token。

## 5. Experiments：哪些实验真正证明了方法有效？

### 5.1 Merge 真的比 Selection 好吗？

**原文 Table 3**。作者在相同的 1,000 个训练 Step、256 帧设置下，对比了两种视觉 Tokenization 方法。

| 方法 | OVO-Bench | StreamingBench |
|---|---:|---:|
| Patch Selection | 57.91 | 46.95 |
| Tile Merging | **58.77** | **52.07** |
| 提升 | +0.86 | **+5.12** |

其中 OVO-Bench 的实时视觉感知子任务从 62.69 提升至 68.76，提升 **6.07 个点**。

说明至少在这组实验中，保留完整空间覆盖、降低部分区域的分辨率，比直接删除区域更有利于实时视觉感知。

### 5.2 是否真的实现了加速？

原文 Figure 4。

| 输入帧数 | Dense TTFT | TileStream TTFT | 加速比 |
|---|---:|---:|---:|
| 256 | 10.50s | 3.51s | 3.0× |
| 1,024 | 60.85s | 15.90s | 3.8× |

在六个 Benchmark 中，视觉 Token 数量整体减少了 **2.5–3.5 倍**。作者将 CPU 端 Codec 预处理时间单独统计，没有包含在上述 TTFT 中。

### 5.3 真的能够持续进行流式理解吗？

假设视频以现实世界的速度持续输入，如果模型每处理一秒视频需要两秒，那么输入队列就会不断积压。

作者测试了不同方案能够维持多长时间的连续处理。

| 输入帧率 | Dense | TileStream |
|---|---:|---:|
| 8 FPS | 102 秒 | **436 秒** |
| 16 FPS | 28 秒 | **281 秒** |

8 FPS 下，TileStream 的 P95 响应延迟为 1.14 秒。但该延迟是在每个一秒窗口收集完成后开始计量的，且不包含单独计时的 CPU Codec 处理。

这说明 **Token 压缩不仅能够加快单次推理，还可以延长流式系统不发生积压的运行时间。**

## 6. Limitations：还有什么问题没有解决？

### 6.1 Bit-cost 仍然不等于 Semantic Importance

虽然 TileStream 不再直接删除区域，但它依然会降低低编码成本区域的空间分辨率。

例如黑板上的数学公式、屏幕上的微小数字、仪器上的静态读数。这些内容即使完整保留了空间覆盖，也可能因为 Resize 而失去辨识所需的细节。

所以，它缓解了我们之前讨论的语义信息丢失问题，但没有彻底解决。

### 6.2 主动响应能力并没有全面提升

原文 Table 1：

| OVO-Bench | Qwen3.5-9B | TileStream |
|---|---:|---:|
| 实时感知 | 67.19 | **71.83** |
| 历史回溯 | 60.29 | **66.85** |
| 主动响应 | **60.38** | 50.56 |
| Overall | 62.62 | **63.08** |

主动响应反而下降了 **9.82 个点**。因此，高效的视觉输入并不一定意味着更好的主动响应决策。

这也为后续 [RL Post-training](../streaming-video/rl-post-training) 留下了值得探索的问题。

### 6.3 视觉压缩并非没有成本

作者报告每个一秒窗口的 CPU Codec 预处理 P95 时间：

| FPS | 预处理时间 |
|---|---:|
| 8 FPS | 0.42s |
| 16 FPS | 0.70s |
| 24 FPS | 0.92s |

在 24 FPS 下，预处理本身就已经接近实时计算预算。而且作者需要重新使用 x265 编码采样后的视频，而不是简单地读取已有视频码流。

### 6.4 仍然没有解决无限上下文问题

TileStream 使用 KV Cache 持续追加历史窗口。虽然每一秒产生的视觉 Token 更少，但随着视频时长增加，历史上下文仍然会增长。

它解决的是「如何减缓记忆容量的消耗」，而不是「如何使用固定容量的记忆理解无限视频流」。

## 核心理解：输入端和输出端的 Token 预算

| | 输入端 | 输出端 |
|---|---|---|
| 核心技术 | Tile Merging | Decision Token |
| 分配对象 | Visual Token | Text Token |
| 决策依据 | Codec Bit-cost | LLM 预测 |
| 是否可学习 | 固定规则 | 可学习 |

**输入端**，面对低信息区域，原来直接丢弃，现在合并 → Resize → 更少的 Token。不是完全不损失信息，而是牺牲局部细节，保留完整的空间覆盖和粗粒度语义。

**输出端**，从「要不要说话？」到「要不要说话？如果说，说多少？」通过预测一个特殊 Token，统一控制沉默和当前窗口的文本输出预算。

**输出预算已经可以通过模型学习，而输入预算依然由人工规则决定。**

<style scoped>
.ts-figure { position: relative; padding: 0 0 0 14px; background: white; }
.ts-figure img { width: 100%; }
.ts-figure span { position: absolute; left: 0; transform: translateY(-50%); color: white; background: #214883; font: 700 13px/23px system-ui; width: 23px; text-align: center; border-radius: 50%; }
.ts-figure span:nth-of-type(2) { background: #087353; }
.ts-figure span:nth-of-type(3) { background: #933572; }
.ts-figure span:nth-of-type(4) { background: #13717d; }
.ts-time { display: grid; grid-template-columns: auto repeat(3, minmax(0, 1fr)); gap: 5px; font-size: 13px; text-align: center; }
.ts-time > * { padding: 7px 2px; align-content: center; border-radius: 5px; }
.ts-time span { background: var(--vp-c-bg-soft); }
.ts-time .a { background: var(--vp-c-brand-soft); }
.ts-time .b { background: var(--vp-c-green-soft); }
</style>
