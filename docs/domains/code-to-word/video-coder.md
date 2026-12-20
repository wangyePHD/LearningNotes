---
type: paper
tags: ['Agent', 'LLM', 'RL']
status: reading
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