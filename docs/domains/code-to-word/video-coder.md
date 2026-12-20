---
type: paper
tags: ['Agent', 'LLM', 'RL']
status: done
summary: '让 Coding Agent 负责世界怎么运动，让 Video Generator 负责世界看起来是什么样子。'
---

# Video-Coder：为什么视频生成需要一个 Coding Agent？

我们先看论文的第一张图。这张图其实已经把整篇论文的 Motivation 讲得非常清楚了。

![Video-Coder Figure 1](./assets/video-coder/fig-1.png)

[原图及项目主页](https://cywang735.github.io/Video-Coder/) · [论文 Introduction](https://arxiv.org/html/2611.09894v2#S1)

---

## 1. 第一个动机：现在的视频模型已经能够生成非常逼真的视频，但是很难精确地控制一个世界

我们先看作者给出的 Prompt。

> A sphere rolls down a long inclined ramp, hits three cubes stacked at the bottom and knocks them over. The camera slowly orbits 90 degrees around the scene from the left side.

一个球沿着长斜坡滚下，撞击底部堆叠的三个立方体，并将它们撞倒。摄像机从左侧开始，缓慢地围绕场景旋转 90 度。

这看起来是一个非常简单的视频生成任务。

但是如果我们仔细拆解一下，这个 Prompt 实际上包含了大量需要同时满足的约束。

| 维度 | 具体要求 |
|---|---|
| Object | 一个球、一个斜坡、三个立方体 |
| Count | 必须恰好是三个立方体 |
| Spatial Relationship | 立方体堆叠在斜坡底部 |
| Motion | 球沿着斜坡向下滚动 |
| Interaction | 球必须撞到立方体 |
| Causality | 立方体因为受到撞击而倒下 |
| Camera | 摄像机绕场景旋转 90 度 |

对于目前的视频生成模型来说，生成一个看起来非常真实的木质斜坡、红色小球、蓝色立方体，其实并不是最困难的事情。

真正困难的是：

- 如何保证三个立方体不会在运动过程中变成四个？
- 如何保证球准确地撞到立方体？
- 如何保证立方体不是在球还没有接触它的时候就提前倒下？
- 如何保证摄像机旋转之后，场景中的物体仍然保持一致？

看原图上面一排，作者展示的就是直接生成视频时出现的物体数量和运动错误。

**视频在视觉上可能非常真实，但是它所描述的世界却可能是错误的。**

---

## 2. 为什么会出现这个问题？

作者在 Introduction 里面有一句非常关键的话：

> However, these models learn to fit the video distribution in pixel or latent space without explicitly modeling the underlying 3D world.

这些模型在 Pixel Space 或者 Latent Space 中学习视频的分布，但是并没有显式地对视频背后的三维世界进行建模。

我们从你熟悉的 Video Diffusion Model 出发理解。

传统的视频生成过程：

```text
                  Text Prompt
                       │
                  Text Encoder
                       │
                       ▼
Noise ───────────► Video DiT
                       │
                       ▼
                  Video Latent
                       │
                   VAE Decoder
                       │
                       ▼
                     Video
```

在整个过程中，模型需要通过学习到的视频分布，同时解决很多事情：

- 这个世界中有什么物体？
- 物体的三维位置在哪里？
- 物体应该怎么运动？
- 物体之间如何发生交互？
- 光照、材质、纹理是什么样的？
- 摄像机如何移动？

这些信息可能隐式地存在于模型的 Representation 中，但是通常没有被显式地拆解出来。

例如，我们很难直接从一个普通的视频生成模型中读出：

```python
ball.position = (0, 0, 5)
ball.velocity = (1, 0, -2)

cube_count = 3

camera.rotation = 90
```

因此，当生成结果出现错误时，用户往往只能重新修改 Prompt，再生成一次。

但是如果我们只是想把三个立方体改成四个，同时保持其他所有内容不变呢？

直接的视频生成模型就不一定能够很好地完成这样的精确修改。

---

## 3. 第二个动机：既然代码可以精确描述一个世界，为什么不用代码？

这里就是作者思路的转折点。

作者观察到，现在的 LLM 已经具有很强的 Coding 能力。

而 Code 恰好具有视频生成模型所欠缺的一些特性。

> Code is a precise, executable, and composable representation that naturally describes scene geometry, object motion, and camera trajectories.

代码是一种精确的、可执行的、可组合的表示方式，天然适合描述场景几何、物体运动以及摄像机轨迹。

例如，刚才那个任务，如果我们使用代码来描述，可以非常直观地写成下面这样。

```python
# 创建斜坡
ramp = create_ramp(angle=30)

# 创建小球
ball = create_sphere()
ball.position = ramp.top

# 创建三个立方体
for i in range(3):
    create_cube(position=(10, 0, i + 0.5))

# 开启物理模拟
enable_rigid_body_simulation()

# 设置摄像机运动
camera.orbit(angle=90)
```

这里是帮助理解的伪代码，不是论文实际生成的 Blender API。

你会发现，有些视频模型很难精确满足的要求，在代码中表达起来非常简单。

例如：

```python
for i in range(3):
    create_cube()
```

三个立方体就是三个立方体。

如果需要修改成五个：

```python
for i in range(5):
    create_cube()
```

甚至只需要修改一个数字。

这就是代码作为世界表示的优势。

| 能力 | Direct Video Generation | Executable Code |
|---|---|---|
| 物体数量 | 隐式学习 | 显式指定 |
| 空间位置 | 隐式学习 | 坐标指定 |
| 摄像机轨迹 | 条件引导 | 参数控制 |
| 物体运动 | 生成模型预测 | 动画或物理模拟 |
| 局部编辑 | 较难精确控制 | 修改对应代码 |
| 可验证性 | 主要通过视觉观察 | 可以检查运行状态 |
| 可复现性 | 依赖采样与运行条件 | 可以重新执行程序 |

当然，代码能够精确表达约束，并不意味着 LLM 一定能够写出正确的代码。

这也是后面为什么需要训练 Coding Agent。

---

## 4. 第三个动机：既然代码这么好，为什么不直接用 Blender 生成最终视频？

这是我觉得理解这篇论文非常关键的一个问题。

假设我们已经能够通过 Blender Python 构建一个三维世界了。

那直接渲染不就行了吗？为什么后面还要接一个 Video Generation Model？

原因是，**精确地描述世界结构和生成逼真的视觉效果，是两个不同的问题。**

假设我们想生成一个非常逼真的城市街景。

通过代码指定：

- 汽车的位置；
- 道路的宽度；
- 行人的运动轨迹；
- 建筑物的高度。

相对容易。

但是如果要求 Coding Agent 同时完成：

- 汽车表面的金属反射；
- 建筑物复杂的纹理；
- 路面不规则的磨损；
- 行人的服装细节；
- 真实世界的光照与阴影。

那么它就需要拥有非常专业的三维建模、资产和渲染能力。

这显然会大幅增加任务难度。

但是这些视觉细节，恰好是现有视频生成模型比较擅长的东西。

所以，作者做了一个非常自然的任务分解。

```text
                  Video Generation
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
    Structure & Motion          Visual Appearance
       结构与运动                    视觉表现
            │                         │
       Coding Agent              Video Generator
            │                         │
    Geometry                      Texture
    Object Count                  Lighting
    Spatial Layout                Material
    Motion                        Appearance
    Camera                        Visual Details
```

**让 Coding Agent 负责世界怎么运动，让 Video Generator 负责世界看起来是什么样子。**

这是整篇论文最核心的设计思想之一。

---

## 5. 所以，作者引入了一个中间表示：Draft Video

我们再看一遍论文的 Figure 1，重点看下面这一排。

![Video-Coder Figure 1](./assets/video-coder/fig-1.png)

你会注意到，在 Video-Coder 和 Video Generator 之间，有一个灰色的视频。

这个就是作者所谓的 **Draft Video（白模视频）**。

它不需要复杂的材质，不需要逼真的纹理，也不追求最终的视觉效果。

它只需要准确表达：

- 场景里有什么；
- 物体在哪里；
- 物体如何运动；
- 物体之间如何交互；
- 摄像机如何运动。

完整流程是：

```text
                    Text Prompt
                         │
                         ▼
                    Video-Coder
                         │
                  Blender Python
                         │
                         ▼
                  Blender Renderer
                         │
                         ▼
                    Draft Video
                   （灰色白模视频）
                         │
                         │    Text Prompt
                         └─────────┬───────┘
                                   ▼
                            Video Generator
                                   │
                                   ▼
                              Final Video
```

最终的视频生成模型同时接收：

- Text Prompt：告诉模型最终视频应该呈现什么内容和视觉效果。
- Draft Video：告诉模型场景结构和运动应该是什么样的。

白模视频提供的是引导信号，而不是保证最终视频严格遵守物理约束的硬性规则。

---

## 6. 第四个动机：为什么需要训练一个 Coding Agent？

到这里，其实会产生一个非常自然的问题。

既然整个流程已经这么清楚了，直接调用 GPT、Claude 或者 Gemini，让它写 Blender Python 不就行了吗？

为什么还需要专门训练一个模型？

实际上，之前已经有工作这样做了。

| 工作 | 做法 |
|---|---|
| GPT4Motion | 用 LLM 生成 Blender 物理运动代码，引导视频扩散模型 |
| Video-CoCo | 将可执行代码作为视频生成的中间推理过程 |
| Video-Coder | 专门训练一个能够编写、执行和修改代码的多模态 Agent |

作者认为，之前很多方法依赖冻结的通用大模型和固定的 Prompt Pipeline，并没有针对最终视频的质量直接优化 Coding Model。

这会带来两个问题。

### 问题一：代码能够执行，不代表生成的场景正确

例如：

```python
ball.position = (0, 0, 5)
cube.position = (100, 0, 0)
```

这段代码可能完全可以运行。

但是球永远撞不到立方体。

如果只检查代码有没有报错，根本无法发现这个问题。

### 问题二：模型需要看到自己生成的结果，才能进一步修改

一个真正的 Coding Agent 应该具有这样的能力：

```text
                  Write Code
                      │
                      ▼
                  Execute Code
                      │
                      ▼
                  Render Video
                      │
                      ▼
                 Observe Result
                      │
              球没有撞到立方体
                      │
                      ▼
                  Revise Code
                      │
                      ▼
                  Execute Again
```

它不仅要学会写代码，还要学会：

- 调用工具；
- 理解执行报错；
- 观察渲染结果；
- 判断运动和布局是否正确；
- 根据反馈修改自己的代码。

因此，作者希望通过 SFT 和 Agentic RL，专门训练一个具备上述能力的 Coding Agent。

**这才是 Video-Coder 相比之前 Code-based Video Generation 工作最值得我们关注的地方。**

---

# 7. 我们再回过头看，这篇论文和 SDDC 有什么联系？

我觉得很有意思的是，这两篇论文实际上有一个非常相似的思想。

还记得你上一轮读 SDDC 时提出的观点吗？

> 先要有一个 Sketch，然后在这个 Sketch 的基础上，再去精细描绘。

你看这两篇工作：

### SDDC

```text
Instruction
     ↓
Program Contract     ← Sketch
     ↓
Detailed Code        ← Refinement
```

### Video-Coder

```text
Text Prompt
     ↓
Draft Video          ← Sketch
     ↓
Final Video          ← Refinement
```

SDDC 认为直接生成完整程序太难，所以先生成程序草图。

Video-Coder 认为直接生成结构精确、运动合理、视觉逼真的视频太难，所以先生成世界的运动草图。

那么，如果把我们目前学过的两篇工作组合起来呢？

```text
                    Text Prompt
                         │
                         ▼
                   World Contract
                  世界的结构化草图
                         │
                         ▼
                Parallel Code Diffusion
                  并行生成物体代码
                         │
                         ▼
                Executable 3D World
                         │
                         ▼
                     Draft Video
                   世界的运动草图
                         │
                         ▼
                   Video Generator
                         │
                         ▼
                     Final Video
```

这里实际上存在两层 Sketch：

| 层次 | 中间表示 | 解决的问题 |
|---|---|---|
| 第一层 | World Contract | 如何协调多个物体的程序生成 |
| 第二层 | Draft Video | 如何协调世界结构、运动与视觉表现 |

这是我们自己的研究设想。

而且到目前为止，我们的研究定位已经越来越清晰了：

**Video-Coder 研究的是如何通过 Coding Agent 帮助视频生成模型构建世界，而我们希望进一步研究，如何利用 Diffusion Language Model 更高效、更一致地构建这个世界。**

接下来我觉得，最值得研究的是它的训练数据。

因为 SDDC 的训练数据可以通过已有代码进行离线分析，但是 Video-Coder 需要的东西复杂得多：

> 一条自然语言指令、一段正确的 Blender 程序、一条完整的 Agent 交互轨迹，以及一个对应的视频。这样的 SFT 数据究竟从哪里来？

这也是我们未来真正要做这个方向时，首先需要解决的问题。

---

# Video-Coder：Method

[论文原文 · Section 3](https://arxiv.org/html/2611.09894v2#S3)

我们已经知道，Video-Coder 的核心思想就是让 Coding Agent 生成一个动态的三维世界，然后渲染成一个白模视频（Draft Video），最后交给视频生成模型进行视觉细化。

那么，接下来的问题就非常明确了：

**我们如何训练出一个能够根据用户指令，编写 Blender 代码、运行代码、观察生成结果，并且自主修改代码的模型？**

作者将整个方法分成了三个部分。

| 章节 | 内容 | 解决什么问题 |
|---|---|---|
| 3.1 Dataset Construction | 数据构建 | Coding Agent 的训练数据从哪里来？ |
| 3.2 Video-Coder Harness | 交互环境 | 模型如何执行代码、观察结果、修改代码？ |
| 3.3 Training Recipe | 模型训练 | 如何通过 SFT 和 RL 训练这个 Agent？ |

我们按照这个顺序来学习。

---

# 1. Dataset Construction：训练数据怎么构建？

我们先来看论文的 Figure 2。

![Video-Coder 数据构建流程](./assets/video-coder/fig-2.png)

[查看高清原图](https://arxiv.org/html/2611.09894v2/data_curate.png)

这张图非常重要，因为它基本上回答了我们未来如果要做 Diffusion World Coder，训练数据应该从哪里来的问题。

作者将整个数据构建过程分成四步：

```text
Step 1：Text Prompt Construction
        构建适合通过代码生成的文本指令
                     ↓
Step 2：Agentic Trajectory Generation
        让强大的 Teacher Model 写代码并不断修改
                     ↓
Step 3：Ground-Truth Video Synthesis
        根据白模视频生成高质量的参考视频
                     ↓
Step 4：Data Cleaning & Filtering
        清洗数据，构建 SFT 和 RL 数据集
```

但是在具体看这四步之前，我们先思考一个问题。

## 1.1 我们究竟需要什么样的训练数据？

还记得刚才读 SDDC 的时候，它的原始训练数据是什么吗？

```text
Instruction + Ground Truth Code
```

通过离线 AST 分析之后，变成：

```text
Instruction + Ground Truth Contract + Ground Truth Code
```

那么现在，如果要训练 Video-Coder，我们是不是只需要收集：

```text
Text Prompt + Blender Python Code
```

就可以了？

例如：

**Input：**

> 一个红色的球从斜坡滚下来，撞倒三个蓝色立方体。

**Output：**

```python
import bpy

# Create ramp
...

# Create sphere
...

# Create cubes
...

# Configure physics
...

# Render video
...
```

使用这样的数据进行 SFT，确实可以训练一个能够写 Blender Code 的模型。

但是，我们希望训练的是一个 **Coding Agent**。

Coding Model 和 Coding Agent 是有区别的。

| Coding Model | Coding Agent |
|---|---|
| 根据指令生成代码 | 根据指令规划任务 |
| 输出一段程序 | 编写程序并调用工具 |
| 通常一次生成 | 多轮交互 |
| 不一定知道代码执行结果 | 能够观察执行结果 |
| 不一定知道视频生成效果 | 能够观察渲染结果 |
| 生成结束 | 根据反馈主动修改代码 |

因此，作者需要的数据不仅仅是最终正确的代码，还需要模型得到这段正确代码的整个过程。

论文原文中明确指出，每条原始样本需要同时包含三部分：

> Each sample must simultaneously contain (i) a text prompt describing a dynamic scene; (ii) a complete multi-turn agentic coding trajectory; and (iii) a grounded video.

即：

```text
One Training Sample
│
├── Text Prompt
│   用户想生成什么视频
│
├── Agentic Coding Trajectory
│   ├── 如何规划场景
│   ├── 如何编写代码
│   ├── 如何调用工具
│   ├── 获得了什么反馈
│   ├── 如何修改代码
│   └── 最终如何完成任务
│
└── Ground-Truth Reference Video
    对应的高质量参考视频
```

但是现实中几乎不存在天然包含这三种信息的数据集。

所以作者需要自己构建。

---

## 1.2 Step 1：Text Prompt Construction

### 为什么不能直接使用现有的视频生成数据集？

目前已经有非常多的视频生成数据集，其中包含大量的 Video-Caption Pair。

例如：

```text
Video 1  ↔  Caption 1
Video 2  ↔  Caption 2
Video 3  ↔  Caption 3
...
```

作者首先从多个公开的视频生成训练数据集中收集 Caption，作为候选的用户指令。

但是这些 Caption 是为 Pixel-level Video Generation 服务的，不一定适合 Code-based Video Generation。

什么意思？

例如，假设一个视频的 Caption 是这样的。

> 在温暖的夕阳下，一颗表面光滑、具有金属反射质感的红色小球沿着带有自然木质纹理的斜坡缓缓滚落，柔和的阳光穿过窗户，在地面上留下斑驳的光影。

对于一个视频生成模型来说，这是一个很好的 Prompt。

但是对于我们要训练的 Coding Agent 来说，其中很多信息其实并不重要。

因为我们生成的是白模视频。

- 金属反射不重要。
- 木质纹理不重要。
- 夕阳光照不重要。
- 斑驳的光影也不重要。

真正重要的是：

- 有几个物体？
- 每个物体在哪里？
- 物体如何运动？
- 物体之间如何交互？
- 摄像机如何运动？

因此，作者使用 LLM 对原始 Caption 进行重写和过滤。

### 从 Appearance-centric 到 Scene-centric

用一个示意性的例子来理解：

**原始 Caption：**

> 一个具有光泽的红色小球在温暖的阳光下，沿着木质斜坡滚落，撞向几个精致的蓝色积木。

**重写后的 Scene-centric Prompt：**

> 一个球从斜坡顶部开始沿斜坡向下滚动。三个立方体垂直堆叠在斜坡底部。球撞击最下方的立方体，导致三个立方体倒下。摄像机从场景左侧缓慢旋转 90 度。

注意，这里强调的是两种描述方式的区别，不是论文展示的真实数据对。

| 信息 | 原始 Caption | Scene-centric Prompt |
|---|---|---|
| 外观细节 | 强调 | 弱化 |
| 材质纹理 | 强调 | 弱化 |
| 物体数量 | 可能模糊 | 明确 |
| 空间布局 | 可能模糊 | 明确 |
| 运动过程 | 相对简单 | 明确 |
| 相机行为 | 可能缺失 | 明确 |

此外，作者还会过滤掉那些很难通过简单三维几何结构和关键帧动画表达的内容。

例如：

- 高度依赖精细外观的场景；
- 复杂的人物面部表情；
- 难以通过三维场景编程表达的内容。

### 这一阶段的输出

```text
Existing Video Dataset
          │
      Captions
          │
          ▼
   Gemini 3.8 Flash
  Rewriting & Filtering
          │
          ▼
  Scene-centric Prompts
```

这里我们需要注意一个细节：

**作者在数据构建的第一步，主要利用的是已有视频数据集中的文本描述，而不是直接把原始视频作为最终的监督目标。**

原因我们到第三步就能理解了。

---

# 2. Step 2：Agentic Trajectory Generation

这是我认为整个数据构建过程中最核心的部分。

现在我们已经有了大量 Scene-centric Prompts，但是还没有对应的 Blender Code，更没有 Coding Agent 的交互轨迹。

怎么办？

作者选择了一个能力足够强的 Teacher Model，让它替我们完成这些任务，然后把它完成任务的全过程记录下来。

Teacher Model 使用的是 **Gemini 3.8 Flash**。

```text
              Scene-centric Prompt
                       │
                       ▼
                Gemini 3.8 Flash
                       │
               Write Blender Code
                       │
                       ▼
              Video-Coder Harness
                       │
                Execute & Render
                       │
                 Return Feedback
                       │
                       ▼
                Gemini 3.8 Flash
                       │
                   Revise Code
                       │
                      ...
```

这种数据构建方法本质上可以理解为 **Agentic Trajectory Distillation**。

我们不只是蒸馏 Teacher Model 的最终答案，还要蒸馏它解决问题的过程。

---

## 2.1 一条 Agentic Trajectory 究竟长什么样？

我们继续使用前面小球撞击立方体的例子。

下面我模拟一条符合论文机制的交互轨迹，帮助你理解训练数据的实际组织方式。它不是作者公开数据中的原始样本。

### Round 0：User Instruction

```text
一个球从斜坡顶部滚下，
撞倒堆叠在斜坡底部的三个立方体。
摄像机围绕场景旋转 90 度。
```

### Round 1：模型规划场景

模型首先需要理解任务，并决定如何通过程序构建这个场景。

```text
Scene Planning:

1. 创建一个倾斜的平面作为斜坡。
2. 在斜坡顶部放置一个球。
3. 在斜坡底部创建三个堆叠的立方体。
4. 配置刚体与碰撞。
5. 设置摄像机运动。
6. 渲染动画。
```

### Round 2：编写 Blender Code

```python
import bpy

# Create scene
...

# Create ramp
...

# Create sphere
...

# Create three cubes
...

# Configure camera
...
```

然后模型调用工具检查代码。

```text
Tool Call: check_script
```

### Round 3：获得执行反馈

假设代码存在问题。

```text
Observation:

Error: No active camera found.
```

模型发现自己虽然创建了摄像机，但是没有正确设置当前场景使用的摄像机。

于是修改代码。

```python
bpy.context.scene.camera = camera
```

再次执行：

```text
Tool Call: run_blender
```

### Round 4：获得视觉反馈

这一次，代码成功执行，并且 Blender 渲染出了视频。

但是通过观察返回的几张关键帧，模型发现：

```text
Observation:

小球成功沿着斜坡滚下，
但从立方体旁边经过，
没有发生碰撞。
```

注意，这里已经不再是代码语法错误，而是场景内容错误。

模型需要重新修改小球的位置或者立方体的位置。

### Round 5：修改代码并重新执行

```text
Action:

调整立方体坐标，
使其位于小球的运动路径上。

Tool Call: run_blender
```

最后，渲染结果满足要求。

```text
Observation:

小球滚下。
小球撞击立方体。
三个立方体依次倒下。
摄像机运动正常。

Task Completed.
```

---

## 2.2 为什么需要记录整个过程？

我们最终得到了一段正确的 Blender Python Code。

但如果只保存最终代码：

```text
Prompt → Correct Code
```

那么学生模型可能学会如何写代码，却没有机会学习：

- 什么时候应该调用工具；
- 出现错误之后应该怎么办；
- 如何根据视觉结果定位问题；
- 如何确定任务是否已经完成。

所以，作者将整个交互过程记录下来。

```text
Trajectory
│
├── User Prompt
├── Assistant Planning
├── Assistant Code
├── Tool Call
├── Execution Feedback
├── Assistant Revision
├── Tool Call
├── Rendered Frames
├── Assistant Revision
├── Tool Call
├── Rendered Frames
└── Final Submission
```

这就是后面进行 Agentic SFT 的数据基础。

**这里训练的已经不是一个单纯的 Code Generator，而是一个能够在环境中不断尝试、观察和修正自己的多模态 Agent。**

---

# 3. Video-Coder Harness：模型究竟如何与 Blender 交互？

在继续数据构建的第三步之前，我们先插入论文的 Section 3.2，因为理解了这个环境，才能真正理解前面的轨迹是怎么生成的。

## 3.1 什么是 Harness？

Harness 这个词可以简单理解成：

**给 Agent 提供的一整套工具、执行环境、反馈机制和任务完成规则。**

模型本身不会直接执行 Python，也不会凭空看到 Blender 渲染出来的视频。

它需要一个外部环境替它完成这些事情。

```text
┌─────────────────────────────────────────┐
│              Coding Agent               │
│                                         │
│              Qwen3.5-9B                 │
└───────────────────┬─────────────────────┘
                    │
                 Tool Call
                    │
                    ▼
┌─────────────────────────────────────────┐
│          Video-Coder Harness            │
│                                         │
│   ┌─────────────┐   ┌────────────────┐  │
│   │ Python Code │   │ Blender Engine │  │
│   └─────────────┘   └────────────────┘  │
│                                         │
│   ┌─────────────┐   ┌────────────────┐  │
│   │ Code Check  │   │ Video Renderer │  │
│   └─────────────┘   └────────────────┘  │
│                                         │
│        Isolated Sandbox                 │
└───────────────────┬─────────────────────┘
                    │
           Execution & Visual Feedback
                    │
                    ▼
               Coding Agent
```

这个环境在三个地方使用：

1. Teacher Model 生成 SFT 数据。
2. Agentic RL 训练。
3. 模型实际推理。

---

## 3.2 作者提供了哪些工具？

模型可以通过普通 Shell 命令编辑 Python 文件，此外作者提供了两个核心工具。

| Tool | 功能 |
|---|---|
| `check_script` | 快速静态检查代码 |
| `run_blender` | 真正执行 Blender Python 并渲染视频 |

为什么需要两个工具？

因为真正执行 Blender 可能比较昂贵。

如果每次都等到完整渲染才发现语法错误，就会浪费大量计算资源。

因此可以先进行快速检查，再决定是否调用完整渲染。

---

## 3.3 环境会返回什么反馈？

作者设计了三类 Feedback。

### ① Execution Feedback：代码执行反馈

```text
Syntax Error
Runtime Error
Missing Camera
Missing Render Call
...
```

判断代码是否能正确运行。

### ② Content Checks：内容检查

```text
是否生成了空白画面？
视频是否完全静止？
主要物体是否离开了摄像机视野？
视频格式是否符合要求？
```

判断虽然程序运行成功，但是生成的视频是否存在明显问题。

### ③ Visual Feedback：视觉反馈

从渲染的视频中均匀采样若干帧，作为图像返回给模型。

模型可以直接观察：

- 物体数量是否正确；
- 物体位置是否合理；
- 运动过程是否正确；
- 摄像机角度是否合适。

这也是为什么作者需要使用多模态模型，而不是单纯的文本 Coding Model。

---

## 3.4 什么情况下认为任务真正完成了？

这里有一个细节，我觉得作者设计得非常好。

模型自己提交完成，并不代表任务真的完成。

Harness 会将最终的代码放到一个干净的目录中，重新独立执行一次。

```text
Agent Submission
       │
       ▼
 Clean Environment
       │
       ▼
 Re-execute Script
       │
       ▼
  Run All Checks
       │
   ┌───┴───┐
   ▼       ▼
 Pass     Fail
   │
   ▼
Accept Draft Video
```

这样可以避免模型依赖之前执行过程中产生的临时状态或文件。

作者希望最终得到的是：

**仅凭这段代码，就能够重新构建对应的动态三维场景。**

这对我们的 Executable World 研究同样重要。

---

# 4. Step 3：Ground-Truth Video Synthesis

现在，经过前面的处理，我们已经拥有：

```text
Text Prompt

Agentic Coding Trajectory

Executable Blender Code

Draft Video
```

那么还有一个问题。

**为什么已经有 Draft Video 了，还要再生成一个 Ground-Truth Video？**

这是理解后续 RL 训练的关键。

## 4.1 Draft Video 不等于最终目标视频

白模视频主要描述结构和运动。

它没有我们最终想要的真实纹理、材质、光照等视觉信息。

而我们真正希望优化的是：

> Coding Agent 生成的代码，能不能帮助下游视频生成模型生成更好的最终视频？

因此，作者将 Text Prompt 和 Draft Video 一起输入一个强大的视频生成模型。

这个模型是 **MiniMax-H3**。

```text
               Text Prompt
                    │
                    │
Draft Video ────────┤
                    ▼
              MiniMax-H3
                    │
                    ▼
          Ground-Truth Video
```

最终得到一个由模型合成的高质量参考视频。

## 4.2 为什么不用原始数据集里的真实视频？

这是我的理解。

假设原始视频中，小球撞向积木的过程非常复杂。

Teacher Model 根据 Caption 写出了一段 Blender Code，但它生成的小球轨迹、摄像机视角、积木排列，并不一定与原始视频严格一致。

如果直接使用原始视频作为监督目标，就可能出现问题：

```text
Teacher Code → Draft Video A

Original Dataset → Real Video B
```

A 和 B 都符合文本要求，但它们在具体运动和布局上存在差异。

而作者通过 Draft Video 重新合成参考视频，可以让参考视频与实际代码生成的场景更加匹配。

```text
Teacher Code
     ↓
Draft Video A
     ↓
MiniMax-H3
     ↓
Reference Video A'
```

这里要记住一个很重要的事实：

**这篇论文所谓的 Ground Truth Video，本质上是 Synthetic Ground Truth，而不是真实世界采集的 Ground Truth。**

---

# 5. Step 4：Data Cleaning & Filtering

Teacher Model 生成的代码和视频不一定都是高质量的。

所以作者从三个层面进行数据清洗。

| 过滤阶段 | 过滤内容 |
|---|---|
| Execution Validity | 代码始终无法执行、超过交互轮数或 Token 限制、非法工具调用 |
| White-model Quality | 空白视频、几乎静止的视频、主体出画、异常摄像机视角 |
| Prompt Consistency | 物体数量、空间关系、运动过程与 Prompt 不一致 |

第三部分使用 Seed2.0 作为 Judge，对 Prompt 和白模视频之间的一致性进行判断。

最终按照论文 Section 3.1 的描述，构建两个互不重叠的数据集。

| Dataset | 数量 | 包含内容 | 用途 |
|---|---:|---|---|
| Video-Coder-SFT-6k | 6,000 | Prompt + Agent Trajectory + Reference Video | SFT |
| Video-Coder-RL-2k | 2,000 | Prompt + Reference Video | RL |

这里有一个非常典型的 SFT 和 RL 数据区别。

### SFT 数据

```text
Question + How to solve + Reference
```

告诉模型应该怎么做。

### RL 数据

```text
Question + Reference
```

不再提供 Teacher 的正确操作轨迹，让模型自己去探索解决方案，通过最终结果评价它做得怎么样。

另外，论文 Section 4.1 中又出现了 SFT-10k 和 RL-4k 的描述，与摘要、方法和项目主页的 6k、2k 不一致。这一点如果后续需要复现，我们需要根据实际开源数据进一步确认。

---

# 6. Training Recipe：模型到底怎么训练？

现在所有东西都准备好了。

- 有训练数据。
- 有代码执行环境。
- 有渲染工具。
- 有高质量参考视频。

接下来，作者使用经典的两阶段训练方案。

```text
                  Qwen3.5-9B
                       │
                       ▼
              Stage 1: Agentic SFT
                       │
              学习基本的 Agent 能力
                       │
                       ▼
              Stage 2: Agentic RL
                       │
             优化最终的视频生成质量
                       │
                       ▼
                Video-Coder-9B
```

注意和上一篇 SDDC 的区别。

SDDC 是两种训练样本联合训练一个模型。

**Video-Coder 则是真正先进行 SFT，再进行 RL 的两阶段训练。**

---

## 6.1 Stage 1：Agentic SFT

这一阶段使用前面构建的 Teacher Trajectory 进行监督微调。

学生模型 Qwen3.5-9B 学习模仿 Gemini 的行为。

```text
Teacher: Gemini 3.8 Flash
             │
      Agentic Trajectory
             │
             ▼
        Supervised FT
             │
             ▼
Student: Qwen3.5-9B
```

主要学习五种能力：

1. 根据 Prompt 规划三维场景。
2. 编写 Blender Python。
3. 正确调用工具。
4. 理解执行错误和视觉反馈。
5. 根据反馈修改代码。

经过 SFT 之后，模型应该已经具备基本的 Coding Agent 能力。

但是 SFT 有一个局限：它主要学习 Teacher 是怎么做的，而不是直接学习什么行为能够获得更好的最终视频。

因此需要第二阶段。

---

## 6.2 Stage 2：Agentic RL

这一部分应该是你比较熟悉的内容。

作者使用的是 **GRPO**。

假设现在有一条 Prompt：

> 一个球从斜坡滚下，撞倒三个立方体。

模型需要针对这个 Prompt 自己进行多次 Rollout。

论文在实验设置中使用的 Group Size 为 8。

```text
                    Prompt
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       Rollout 1   Rollout 2   ... Rollout 8
          │           │             │
       Code 1      Code 2         Code 8
          │           │             │
       Execute     Execute        Execute
          │           │             │
       Revise      Revise         Revise
          │           │             │
       Draft 1     Draft 2        Draft 8
          │           │             │
       Video 1     Video 2        Video 8
          │           │             │
       Reward 1    Reward 2       Reward 8
          │           │             │
          └───────────┼─────────────┘
                      ▼
                 GRPO Update
```

这里的一个 Rollout 不是生成一段简单的文本答案，而是完成一次多轮的 Agent 交互过程。

甚至还需要调用下游 Video Generation Model。

**这意味着它的 RL Rollout 成本可能远高于普通的数学和代码 RL。**

---

# 7. Reward 怎么设计？这是训练部分最值得看的地方

假设我们现在让模型写出了八段不同的 Blender Code。

我们应该如何判断哪一段最好？

只看代码能不能运行吗？

显然不够。

只看最终视频好不好吗？

也存在问题。因为训练早期，模型可能连代码都无法正确执行，根本拿不到有效的视频反馈。

所以作者设计了两个 Reward。

## 7.1 Execution Reward

判断代码能不能成功执行。

$$
R_{\mathrm{exe}}=
\begin{cases}
1,&\text{执行成功且通过环境检查}\\
0,&\text{执行失败或检查不通过}
\end{cases}
$$

例如：

| 情况 | Reward |
|---|---:|
| Python 语法错误 | 0 |
| 工具调用格式错误 | 0 |
| 渲染空白画面且未通过检查 | 0 |
| 成功生成符合环境要求的白模视频 | 1 |

这是相对容易获得的、可验证的 Reward。

---

## 7.2 Video Reward

这是我觉得这篇论文最值得关注的设计之一。

作者不是只评价生成的 Blender Code，也不是只评价 Draft Video。

而是进一步评价经过下游视频生成模型处理后的 **Final Video**。

```text
              Generated Code
                    │
                    ▼
               Draft Video
                    │
                    ▼
               MiniMax-H3
                    │
                    ▼
               Final Video
                    │
                    ▼
             Multimodal Judge
              ▲           ▲
              │           │
         Text Prompt   Reference Video
```

作者使用 Qwen3.8-Omni-Flash 作为 Judge，主要评价：

- Object Categories：物体类别；
- Spatial Layout：空间布局；
- Motion Dynamics：运动过程；
- Camera Behavior：摄像机行为。

最后归一化到：

$$
R_{\mathrm{video}}\in[0,1]
$$

这里相当于把最终视频的质量反馈给上游 Coding Agent。

非常重要的一点是：

**整个训练过程中，下游视频生成模型保持冻结，真正被 RL 更新的是 Qwen3.5-9B Coding Agent。**

因此，不需要对 Blender 和视频生成模型进行端到端反向传播。

只需要通过它们获得 Reward，再使用策略梯度优化 Coding Agent。

---

## 7.3 Reward Annealing：为什么不能直接把两个 Reward 加起来？

作者观察到，模型在不同训练阶段面临的主要问题是不一样的。

### 训练早期

模型可能频繁出现：

- 代码语法错误；
- 工具调用错误；
- Blender API 使用错误；
- 无法正常渲染视频。

这个时候，模型首先需要学会把代码写对。

### 训练后期

当大部分代码已经能够成功执行时，Execution Reward 的区分能力就会下降。

例如，八个 Rollout 全部执行成功。

```text
Execution Reward

[1, 1, 1, 1, 1, 1, 1, 1]
```

单看这个 Reward，GRPO 无法判断哪一条轨迹更好。

但实际生成的视频质量可能差别很大。

```text
Video Reward

[0.3, 0.7, 0.4, 0.9, 0.5, 0.8, 0.2, 0.6]
```

这时候 Video Reward 就更加重要。

因此作者使用了一个非常简单的动态权重设计。

论文 Equation 3：

$$
\boxed{
R=
\alpha R_{\mathrm{video}}
+
e^{-\frac{\mathrm{steps}}{T}}
R_{\mathrm{exe}}
}
$$

其中：

- $\alpha=0.5$；
- $\mathrm{steps}$：当前训练步数；
- $T$：总训练步数。

我们直接算一下。

| 训练进度 | Execution Reward 权重 | Video Reward 权重 |
|---|---:|---:|
| 0% | 1.000 | 0.5 |
| 25% | 0.779 | 0.5 |
| 50% | 0.607 | 0.5 |
| 75% | 0.472 | 0.5 |
| 100% | 0.368 | 0.5 |

你会发现，作者并没有增加 Video Reward 的权重，而是在逐渐降低 Execution Reward 的权重。

大约在训练进度达到 69% 之后，Video Reward 的系数才超过 Execution Reward 的系数。

而且执行奖励直到训练结束也没有完全消失。

整体就是一个比较简单的 Curriculum Learning 思想：

> 先学会把程序运行起来，再学会让程序产生好的视频。

---

# 8. 现在我们把整个方法串起来

```text
════════════════ 数据构建 ════════════════

          Existing Video Captions
                     │
              LLM Rewriting
                     │
             Scene-centric Prompt
                     │
                     ▼
             Gemini 3.8 Flash
                     ↕
             Video-Coder Harness
                     │
           ┌─────────┴─────────┐
           ▼                   ▼
   Agentic Trajectory      Draft Video
           │                   │
           │               MiniMax-H3
           │                   │
           │             Reference Video
           │                   │
           └─────────┬─────────┘
                     ▼
              Data Filtering
                     │
           ┌─────────┴─────────┐
           ▼                   ▼
       SFT Dataset          RL Dataset


════════════════ 模型训练 ════════════════

                 Qwen3.5-9B
                     │
                  Agent SFT
                     │
                     ▼
                  Agent RL
                     │
             Video-Coder Harness
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
    Execution Reward       Draft Video
                                │
                           MiniMax-H3
                                │
                           Final Video
                                │
                           Video Reward
          │                     │
          └──────────┬──────────┘
                     ▼
             Reward Annealing
                     │
                    GRPO
                     │
                     ▼
              Video-Coder-9B
```

实际上，Video-Coder 的模型训练算法并不复杂。

它没有提出一个全新的 RL 算法，也没有设计一个全新的 Backbone。

我认为这篇论文最有价值的地方，是**把原本没有现成监督信号的视频编程问题，构造成了一个可以收集数据、进行多轮交互、获得奖励、最终进行强化学习的问题。**

---

# 9. 这篇论文对我们有什么直接启发？

我觉得现在我们已经可以把 SDDC 和 Video-Coder 真正联系起来了。

## ① 我们可能不需要从零开始构建训练数据

Video-Coder 的数据理论上已经包含了：

- Scene-centric Prompt；
- Blender Python Code；
- Agentic Trajectory；
- Draft Video；
- Reference Video。

如果公开数据中确实保留了我们需要的完整代码和执行信息，我们就可以在它的基础上进一步处理。

```text
           Video-Coder SFT Dataset
                     │
           Extract Blender Code
                     │
           ┌─────────┴─────────┐
           ▼                   ▼
     Static Analysis      Dynamic Execution
           │                   │
     Code Dependency      Object Interaction
           │                   │
           └─────────┬─────────┘
                     ▼
               World Contract
```

然后构造我们自己的 Diffusion SFT 数据。

这可能是一个非常现实的技术起点。

---

## ② Video-Coder 的反馈是我们实现局部修复的基础

目前 Video-Coder 的交互方式是：

```text
Generate Code
      ↓
Execute
      ↓
Observe Feedback
      ↓
Revise Code
```

我们希望进一步变成：

```text
Generate World Program
          ↓
       Execute
          ↓
 Localize Error Objects
          ↓
  Selective Re-masking
          ↓
   Joint Re-denoising
```

但是需要注意，Video-Coder 当前的 Harness 主要提供报错、内容检查和渲染帧，并没有直接提供完整的 Object-level Error Localization。

我们可能需要进一步拓展它的运行状态检查能力。

---

## ③ 它的 Video Reward 可能非常昂贵

这一点正好和你之前研究的 RL 训练效率方向产生了联系。

作者在论文 Section 4.1 中提到：

| 资源 | 配置 |
|---|---|
| Coding Agent 训练 | 8 × H100 |
| MiniMax-H3 Rollout | 16 × H100 |
| Group Size | 8 |
| 最大交互轮数 | 100 |
| 最大上下文长度 | 120K |
| 整体训练时间 | 约 3 天 |

也就是说，单单为了支持下游视频生成的 Rollout，作者就额外部署了 16 张 H100。

这让我们可以思考一个问题：

**既然我们已经拥有一个可执行的三维世界，为什么一定要每一次都生成最终的高质量视频，才能判断这个世界是否正确？**

例如：

- 物体数量可以直接检查 Blender 的场景状态。
- 物体位置可以直接读取坐标。
- 物体运动可以直接读取轨迹。
- 物体碰撞可以通过模拟器检查。
- 摄像机轨迹也可以直接读取。

那么是否可以设计更加廉价的：

- Object-level Reward；
- Geometry Reward；
- Physics Reward；
- Interaction Reward；

只对部分有必要的样本调用昂贵的视频生成模型？

这样不仅可以降低 RL 成本，还可能提供更加细粒度的 Credit Assignment。

当然，这些结构化 Reward 无法完全替代最终视频的视觉评价，但它们是否能够承担大部分训练阶段的监督，是一个值得研究的问题。

---

**读到这里，我认为我们已经获得了第二篇论文最重要的东西。**

SDDC 告诉我们，如何将一个程序分解并通过扩散模型并行生成。

Video-Coder 告诉我们，如何获得动态世界的程序数据，以及如何训练一个能够执行、观察和修改这些程序的 Agent。

这两篇结合起来，我们的研究已经不仅仅是一个直觉了，而是开始具备一条潜在的可实现技术路线。