---
type: paper
tags: ['Agent', 'LLM', 'Diffusion', 'Planning']
status: done
summary: '代码负责世界的逻辑与演化，视频生成模型负责世界的视觉呈现。'
---

记住了。减少不必要的学习，缩短理解路径，提高知识迁移率。

我们现在进入第一层核心论文的最后一篇。这篇论文最值得关注的地方，是它把我们之前学习的**代码生成、世界构建和视频生成**真正串联了起来。

# 04 · CoDeR：Code Plans, Diffusion Renders

**Open-Ended Generative World Modeling**

- [论文原文](https://arxiv.org/abs/2609.26458)
- [项目主页与视频 Demo](https://becauseimbatman0.github.io/CoDeR/)
- **团队**：中国科学技术大学（USTC）、阿里通义实验室
- **时间**：2026.09

首先注意，标题里面的 Diffusion 指的是视频扩散模型，并不是 dLLM。

我们先看动机。

---

## 1. Motivation：当你看不到这个世界的时候，世界还在继续运行吗？

作者在 Introduction 中举了一个非常好的例子。

> Water placed in a functioning freezer continues to cool and eventually freezes.

假设你把一杯水放进冰箱的冷冻室，然后关上冰箱门，两个小时之后再打开。

你认为应该看到什么？

当然应该看到水已经逐渐结冰了。

但是在这两个小时里面，你并没有观察这杯水。

**水是否结冰，取决于它所处的物理环境，而不应该取决于你有没有看它。**

这就是作者对世界模型最核心的一个要求：

> A coherent world should evolve according to well-defined rules, even when it is not being observed.

一个合理的世界，即使没有被观察，也应该按照自身的规则持续演化。

我们直接看论文 Figure 5。

![CoDeR 世界演化实验](./assets/coder/fig-5.png)

作者设计了一个实验：

- 水龙头正在向玻璃杯中注水。
- 摄像机转向其他地方。
- 经过一段时间之后，摄像机重新转回来。

这时候杯子里的水位应该比之前更高。

```text
Time 0              Time 1              Time 2

  水龙头             摄像机移开           摄像机转回
    ↓                                       ↓
  ┌─────┐                                 ┌─────┐
  │     │                                 │~~~~~│
  │     │             看不见杯子           │~~~~~│
  │~~~~~│                                 │~~~~~│
  └─────┘                                 └─────┘

  水位 20%                                水位 80%
```

这里的水位数字是示意。

作者展示的现有方法中，有的水流保持静止，有的产生明显的视觉错误，而 CoDeR 能够让杯子在离开视野之后继续更新水位。

---

## 2. 为什么传统 Video World Model 很难解决这个问题？

因为很多现有世界模型实际上是在根据过去的视觉观测，预测未来的视觉观测。

```text
Past Video Frames + Action
             ↓
     Video World Model
             ↓
     Future Video Frames
```

世界的信息主要隐式地存储在视觉历史和模型的内部表示中。

但是一个世界中，有大量信息根本无法直接从视频中观察到。

例如：

| 世界状态 | 能否直接从当前画面中得知？ |
|---|---|
| 桌子上有一个杯子 | 可以 |
| 杯子的颜色 | 可以 |
| 杯子中水的温度 | 未必 |
| 杯子的质量 | 未必 |
| 房间外面的人正在做什么 | 不可以 |
| 一辆汽车还剩多少燃料 | 未必 |
| 某个物体属于哪个人 | 未必 |

这些无法直接观察到的信息，却可能决定世界下一步会发生什么。

所以作者认为，**World State 和 Visual Observation 应该被区分开来。**

- World State：世界真实处于什么状态。
- Visual Observation：观察者当前能够看到什么。

视频只是世界的一种观测，而不是世界本身。

---

## 3. 核心 Insight：用代码维护世界，用 Diffusion 呈现世界

既然视觉历史并不能完整地表示一个世界，那为什么不直接构建一个可执行的世界呢？

仍然以水龙头注水为例。

我们可以通过非常简单的代码表示这个世界的演化规则。

```python
class Cup:
    water_volume = 100
    capacity = 500

class Faucet:
    flow_rate = 10
    is_open = True

def update(dt):
    if faucet.is_open:
        cup.water_volume += faucet.flow_rate * dt

    cup.water_volume = min(
        cup.water_volume,
        cup.capacity
    )
```

这是用于解释的伪代码。

只要程序持续运行，水位就会持续变化。

摄像机有没有对着杯子，完全不影响这个过程。

当用户重新观察杯子时，再根据当前的世界状态生成对应的视频。

```text
                 Executable World
                        │
               State t → State t+1
                   │          │
                   ▼          ▼
              Observation  Observation
                   │          │
                   ▼          ▼
                Diffusion Renderer
                   │          │
                   ▼          ▼
                 Video      Video
```

这就是论文标题的含义：

**Code Plans，Diffusion Renders。**

代码负责世界的逻辑与演化，视频生成模型负责世界的视觉呈现。

---

## 4. 那它和上一篇 Video-Coder 到底有什么区别？

这两篇工作的框架表面上非常相似。

都使用代码生成一个白模世界，然后通过视频扩散模型进行视觉细化。

但它们的核心区别在于：**代码是在描述一段已经安排好的视频，还是在维护一个可以持续运行的世界？**

### Video-Coder

```text
Text Prompt
     ↓
Blender Program
     ↓
Draft Video
     ↓
Final Video
```

用户要求生成什么视频，模型就编写对应的场景程序。

### CoDeR

```text
                 Executable World
                         ▲
                         │
              Action → Update State
                         │
                         ▼
                 Current Observation
                         │
                         ▼
                   Video Diffusion
```

世界构建完成之后，用户还可以继续进入、观察、交互，改变这个世界的状态。

| | Video-Coder | CoDeR |
|---|---|---|
| 核心目标 | 生成视频 | 构建可持续演化的世界 |
| 底层环境 | Blender | Three.js |
| 代码的主要作用 | 提供结构与运动引导 | 维护世界规则与状态 |
| 时间范围 | 特定视频片段 | 持续演化 |
| 用户交互 | 非核心目标 | 核心目标 |
| 多智能体共同活动 | 非核心目标 | 支持 |

---

## 5. 但是，构建一个完整世界，又会遇到什么问题？

假设我们现在希望生成一座可以正常运行的城市。

这个世界可能包含：

```text
City World
│
├── Traffic System
│   ├── Vehicles
│   ├── Roads
│   └── Traffic Rules
│
├── Construction System
│   ├── Buildings
│   └── Infrastructure
│
├── Resource System
│   ├── Electricity
│   └── Water
│
└── Social System
    ├── Humans
    └── Relationships
```

显然，让一个 Coding Agent 一次性写出整个世界的代码，是一件非常困难的事情。

更重要的是，这些系统之间还有大量相互依赖关系。

**因此，作者提出将整个世界分解成多个 Logical Spaces，并通过 Interface Contract 约定各个模块之间的输入、输出和构建约束，再交给多个 Coding Agent 并行实现。**

你看到这里应该已经意识到了。

这和我们最初提出的 Idea 非常接近。

```text
                    World Blueprint
                           │
                  Interface Contracts
                           │
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
      Executor A      Executor B      Executor C
           │               │               │
      Traffic Code   Building Code   Resource Code
           │               │               │
           └───────────────┼───────────────┘
                           ▼
                    Executable World
```

这也意味着，**世界分解、Contract 和并行程序生成的组合，已经有非常直接的相关工作了。**

区别在于 CoDeR 使用多个 Coding Agent 并发构建模块，而我们希望研究 dLLM 内部的结构化并行生成与联合去噪。

---

## 6. 有一个地方，我觉得你一定要看

我提前翻了一下这篇论文的 Limitation，发现作者直接展示了我们昨天感兴趣的问题。

![CoDeR Figure 11 手物交互失败案例](./assets/coder/fig-11.png)

作者原文：

> Our current whitebox world may exhibit failure cases in complex hand-object interactions and 3D geometry, including severely distorted hand poses and object interpenetration.

他们目前生成的白模世界，在复杂的手物交互和三维几何方面仍然存在失败案例，包括严重的手部姿态扭曲以及物体之间的穿模。

作者在后文中还指出，未来可以通过更加精确的几何建模、关节物体建模以及物理交互模拟来改善这些问题。

这恰好是我们昨天独立讨论出来的方向。

而且这篇工作的 Human-related Scene 已经使用了 **SMPL-H** 进行人体运动和手物交互建模，仍然没有完全解决这个问题。

---

# 7. 目前对我们最重要的研究判断

现在四篇论文的关系已经越来越清晰了。

| 工作 | 已经解决了什么 |
|---|---|
| SDDC | Contract 引导的 Diffusion 并行程序生成 |
| Video-Coder | 视频 Coding Agent 的数据、训练与强化学习 |
| SimWorlds | 动态世界的结构化构建与物理机制验证 |
| CoDeR | 世界模块分解、并行构建、持续演化与开放交互 |

我现在更加认同你昨天提出的判断：

**没必要再做一个特别泛的通用世界生成系统。**

因为很多我们最初认为有创新性的系统设计，实际上已经被这些工作覆盖了。

反而是一个非常具体的问题，值得我们认真研究：

> 如何生成一段具有正确接触关系、物理约束和交互逻辑的可执行程序，使人和物体之间能够发生真正合理的交互？

这不仅是我们自己想到的问题，也是 CoDeR 明确承认尚未解决的问题。

当然，**dLLM 为什么特别适合解决它**，仍然需要我们后续寻找证据。

接下来读 CoDeR 的 Method，我建议只重点看两个地方：

1. **Logical Spaces & Interface Contract**：它是如何分解世界并协调多个 Coding Agent 并行生成的？
2. **Human-Object Interaction**：它究竟如何表示人体与物体的交互，为什么仍然出现严重的穿模和姿态错误？

其他常规的 Agent Workflow，我们可以快速跳过。

---

# CoDeR：Method

[论文原文 · Section 3](https://arxiv.org/html/2609.26458v1#S3)

CoDeR 的整个方法其实很好理解：

**先让大语言模型设计一个世界，再让多个 Coding Agent 分工构建这个世界，最后让视频生成模型负责将世界呈现出来。**

与普通视频生成不同的是，用户可以进入这个世界进行交互，而世界本身也可以持续运行。

先看论文的整体框架图。

![CoDeR Figure 2](./assets/coder/fig-2.png)

作者给不同的模块起了五个非常有意思的名字。

| 角色 | 实际是什么 | 负责什么 |
|---|---|---|
| God of Concepts | 用户 | 提出想要构建的世界 |
| Creator | LLM | 设计世界规则和整体蓝图 |
| Executors | Coding Agents | 编写代码，构建可执行世界 |
| Artists | Video Diffusion Model | 将白模世界转化为真实视觉画面 |
| Travelers | 用户或其他 Agent | 在世界中观察、行动和交互 |

其中，作者使用 Three.js 构建三维世界，使用 SMPL-H 表示人体，使用 MiniMax-H3 作为视频生成模型。

我们重点看三个设计。

---

# 1. Logical Spaces：如何将一个复杂世界拆开？

假设现在用户输入：

> Create a city block.

创建一个城市街区。

如果直接让一个 Coding Agent 完成整个任务，它需要同时考虑：

- 道路如何布局；
- 建筑如何排列；
- 汽车如何运动；
- 红绿灯如何控制；
- 汽车如何遵守交通规则；
- 用户如何进入汽车驾驶。

显然，这个任务非常复杂。

所以作者提出了一个概念，叫作 **Logical Spaces（逻辑空间）**。

它的核心思想是，**按照功能将整个世界分解成多个相对独立的子系统。**

例如：

```text
                     City World
                         │
       ┌───────────┬─────┴─────┬───────────┐
       ▼           ▼           ▼           ▼
    Road System  Vehicle    Traffic     Building
                  System     System      System
       │           │           │           │
    Executor 1  Executor 2  Executor 3  Executor 4
```

每个 Executor 负责一个子系统。

这里注意，Logical Space 并不一定是空间上相互独立的区域。

一辆汽车的几何模型、碰撞模型和驾驶系统，也可以分别属于不同的 Logical Space。

---

## 1.1 Interface Contract：不同 Agent 如何协调？

这里就出现了我们非常熟悉的 Contract。

作者将整个世界表示为一个图：

$$
\mathcal G=(\mathcal V,\mathcal E)
$$

- $\mathcal V$：不同的 Logical Spaces。
- $\mathcal E$：不同 Logical Spaces 之间的依赖关系。

每个 Logical Space 包含两个东西：

$$
(g_i,\mathcal K_i)
$$

| 符号 | 含义 |
|---|---|
| $g_i$ | 当前模块需要完成的目标 |
| $\mathcal K_i$ | 当前模块需要遵守的接口契约 |

我们直接看论文中汽车的例子。

假设我们让两个 Coding Agent 分别构建：

- Agent A：汽车的视觉几何模型。
- Agent B：汽车的碰撞几何模型。

如果两个 Agent 完全独立工作，可能出现什么情况？

```text
Agent A:

汽车长度 = 4.5 m
汽车宽度 = 1.8 m

Agent B:

碰撞体长度 = 3.0 m
碰撞体宽度 = 1.5 m
```

那么实际运行的时候，可能汽车的车头已经撞进墙里面了，碰撞检测才开始生效。

所以，在两个 Agent 开始生成代码之前，应该提前约定一些共同的信息。

例如，下面是我根据论文机制构造的一个示意 Contract：

```json
{
  "object": "vehicle_01",
  "length": 4.5,
  "width": 1.8,
  "height": 1.5,
  "coordinate_system": "vehicle_local",
  "shared_state": "vehicle_pose"
}
```

然后两个 Agent 就可以在这份 Contract 的基础上并行工作。

```text
                Interface Contract
                        │
            ┌───────────┴───────────┐
            ▼                       ▼
        Executor A              Executor B
            │                       │
      Visual Geometry        Collision Geometry
            │                       │
            └───────────┬───────────┘
                        ▼
                 Vehicle State
```

最终，两个模块共同绑定到同一个汽车状态上。

汽车移动时，视觉模型和碰撞模型一起移动。

---

## 1.2 这和 SDDC 有什么区别？

我觉得这里是我们读 CoDeR 最值得关注的地方。

我们把两篇论文放在一起看。

| | SDDC | CoDeR |
|---|---|---|
| 生成目标 | 完整程序 | 可执行世界 |
| 分解单元 | Function / Method | Logical Space |
| 中间表示 | Program Contract | Interface Contract |
| 依赖关系 | 函数调用、变量引用 | 空间、状态、事件 |
| 并行方式 | 多个 Canvas 联合去噪 | 多个 Coding Agent 并发构建 |
| 最终组装 | Program Assembly | World Composition |

**两篇论文实际上采用了非常相似的思想，只是一个发生在模型内部，一个发生在 Agent 系统层面。**

### SDDC：Model-level Parallelism

```text
                     Contract
                         │
                         ▼
              ┌─────────────────────┐
              │       dLLM          │
              │                     │
              │ Canvas A ◄─► Canvas B│
              │     ▲           ▲   │
              │     └─► Canvas C ◄┘ │
              └─────────────────────┘
```

### CoDeR：Agent-level Parallelism

```text
                     Contract
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
       Agent A        Agent B        Agent C
          │              │              │
       Module A       Module B       Module C
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                     Assembly
```

这也回答了我们最初讨论的一个 Reviewer 可能提出的问题：

> 为什么不能直接让多个 AR Agent 并行生成不同物体？

CoDeR 已经在系统层面做了类似的事情。

所以，我们未来一定需要将这种方式作为重要 Baseline。

---

# 2. Observation as World Registration：如何保持世界的视觉一致性？

这个部分虽然不是我们当前的研究重点，但是作者的设计比较有意思，值得快速理解一下。

我们知道，CoDeR 使用代码维护一个白模世界。

但是白模里面通常没有完整的视觉细节。

假设用户第一次进入一个房间。

```text
Whitebox Room
      ↓
Video Diffusion
      ↓
红色沙发 + 木质地板 + 白色墙壁
```

用户离开房间，过了一段时间之后又回来。

如果重新调用视频生成模型，可能生成：

```text
Whitebox Room
      ↓
Video Diffusion
      ↓
蓝色沙发 + 大理石地板 + 黄色墙壁
```

虽然底层的三维几何结构没有变化，但是视觉外观发生了改变。

这就是一个长期视觉记忆问题。

## 作者如何解决？

第一次生成视频之后，作者利用对应的深度信息，将部分已经生成的 RGB 像素反投影回三维世界。

```text
         Generated RGB Video
                   +
              Depth Map
                   │
                   ▼
             Back Projection
                   │
                   ▼
           Registered 3D World
```

下一次观察同一个区域时，就可以从三维世界中重新获得之前生成的部分视觉信息，作为视频扩散模型的生成条件。

你可以理解为：

**第一次看到这个世界时，模型给它上色，并将部分已经画好的颜色记录回三维世界。下一次再看到它时，就不需要完全重新想象。**

这里实际上存在两种不同的 Memory。

| Memory | 存储内容 | 实现方式 |
|---|---|---|
| State Memory | 世界中的物体、属性、规则和状态 | Executable Code |
| Visual Memory | 世界之前呈现出来的视觉外观 | RGB-D Registration |

前者保证世界逻辑的持续性，后者帮助维持视觉一致性。

---

# 3. Human-Object Interaction：它到底做到什么程度了？

这是我们现在最关心的部分。

作者使用的是 **SMPL-H**。

## 3.1 SMPL-H 是什么？

你可以简单理解为一个参数化的人体模型，在 SMPL 人体模型的基础上增加了更加精细的手部姿态表示。

```text
                   SMPL-H
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
        Body                    Hands
          │                       │
     Body Shape              Finger Pose
     Body Pose               Joint Rotation
     Joint Rotation          Hand Geometry
```

通过调整人体和手指的关节参数，就可以生成不同的人体姿态。

CoDeR 使用它来表示：

- 人体运动；
- 手与物体之间的交互；
- 人体与观察视角之间的绑定。

但是，我仔细看了论文的方法部分，发现一个非常重要的事情：

**作者对于 Hand-Object Interaction 的具体实现几乎没有展开。**

论文 Section 4.1 仅仅说明使用 SMPL-H 作为底层人体表示，没有详细交代：

- 如何生成手指关节的运动轨迹；
- 如何确定手指与物体之间的接触点；
- 如何约束手指穿模；
- 是否进行抓握力和摩擦力计算；
- 如何判断一次抓握是否真正成功。

因此，我们不能直接认为 CoDeR 已经解决了物理层面的手物交互。

而 SMPL-H 本身也只是人体几何和姿态表示，并不是一个物理求解器。

---

## 3.2 作者自己展示的失败案例

![CoDeR Figure 11](./assets/coder/fig-11.png)

这张图来自论文 Appendix 中的 Limitation。

### 第一排：Complex Hand-Object Interaction

在手部与物体发生复杂交互时，手部姿态出现严重的几何扭曲。

### 第二排：3D Interpenetration

不同三维物体之间发生了不合理的穿透。

这里有一个非常关键的观察：

**这些错误发生在 Whitebox World 阶段，而不是最终的视频扩散生成阶段。**

```text
Text Prompt
     ↓
Generated World Code
     ↓
Whitebox World       ← 这里已经出错了
     ↓
Video Diffusion
     ↓
Final Video
```

这意味着，如果底层生成的物理世界本身就是错误的，那么后续即使使用非常强大的视频生成模型，也无法保证最终结果正确。

这对我们来说是一个非常明确的研究切入点。

---

# 4. 实验：CoDeR 的性能怎么样？

我们只看最重要的主实验。

作者在 WorldScore 上进行了比较，原文 Table 1。

| Method | Camera Control | Object Control | 3D Consistency | Motion Accuracy | Overall |
|---|---:|---:|---:|---:|---:|
| ABot-World | 92.47 | 84.23 | 80.60 | 50.33 | 69.24 |
| Matrix-Game 3.0 | 96.72 | 84.61 | 81.10 | 60.79 | 74.20 |
| LingBot-World | 90.50 | 87.73 | 86.28 | 59.48 | 74.79 |
| **CoDeR** | **98.91** | **92.25** | **88.65** | **82.76** | **87.88** |

这里展示了部分指标，Overall 是论文报告的全部十项指标平均值。

**结论：** 通过可执行代码维护世界状态和运动规则，CoDeR 在运动准确性、物体控制和世界一致性方面表现出了明显优势。

但是，需要注意，论文的主实验并没有直接证明它具备精确的接触建模、抓握动力学或物理干预能力。

---

# 5. 读完这四篇论文，我觉得我们应该重新审视自己的 Idea 了

现在第一层论文已经基本读完了。

我们最开始提出的 Idea 是：

> Diffusion World Coder: Parallel Generation of Executable Worlds via Diffusion Language Models

经过这四篇论文的学习，我们可以重新审视已有工作的覆盖范围。

| 我们最初设想的技术 | 已有工作 |
|---|---|
| 使用 Diffusion 生成代码 | DiffuCoder |
| 使用 Contract 并行生成多个程序模块 | SDDC |
| 训练视频 Coding Agent | Video-Coder |
| 使用 Blender 构建动态世界 | SimWorlds |
| 显式表示物体之间的物理依赖 | SimWorlds |
| 通过程序内部状态验证世界 | SimWorlds |
| 将世界分解成多个模块 | CoDeR |
| 通过多个 Agent 并行构建世界 | CoDeR |
| 使用代码维护持续演化的世界 | CoDeR |

你会发现，我们最开始想到的很多技术，在不同论文里面都已经出现过了。

这其实是件好事。

因为我们现在可以更加准确地判断，哪些事情没有必要再重复去做。

---

# 6. 下一阶段，我建议我们开始围绕具体的物理交互问题进行调研

我认为没有必要立即按照之前的 Reading List，继续读大量通用 Code2Video 论文。

我们已经获得了足够的领域认知，可以开始收缩研究范围。

尤其是围绕你昨天提出的手拿杯子的例子。

我建议下一阶段重点调查四件事情：

| 专题 | 核心研究问题 |
|---|---|
| **Hand-Object Interaction Generation** | 现有方法如何联合生成人体、手部和物体的运动？ |
| **Physics-based Interaction** | 如何保证接触、摩擦、受力和运动符合物理规律？ |
| **Executable Interaction Program** | 有没有人通过生成可执行代码来描述和控制物理交互？ |
| **Diffusion-based Interaction Modeling** | 已有连续扩散模型解决了什么，dLLM 还有什么独特价值？ |

尤其是第四个问题，必须认真回答。

因为如果现有连续 Diffusion Model 已经能够很好地联合生成手部和物体的运动，那么我们就不能仅仅因为喜欢 dLLM，而强行把运动参数转换成代码。

我们需要找到一个**代码表示具有不可替代价值的交互任务**。

比如：

> 当杯子的质量、形状、摩擦系数或者初始位置发生变化时，模型生成的交互程序能否根据环境反馈，自主调整抓握策略，而不是重新生成一整段运动？

这可能是我们下一阶段最值得探索的研究问题。