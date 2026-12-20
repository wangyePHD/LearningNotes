---
title: Code to Word · Overview
---

我理解你的意思。

我们现在不是要泛泛地调研 Code2Video，也不是要把 dLLM、Coding Agent、World Model 三个领域分别读一遍，然后再考虑怎么组合。

而是**已经有了一个初步的 Research Idea，以这个 Idea 为中心，带着明确的研究问题向外逐层阅读文献。**

每读一篇论文，都应该帮助我们完善这个 Idea，或者推翻其中某个不合理的假设。

# 一、以 Idea 为中心构建阅读地图

我们的核心是：

> **Diffusion World Coder: Parallel Generation of Executable Worlds via Diffusion Language Models**

围绕它向外扩散，我建议分成五层。

```text
┌──────────────────────────────────────────────────────┐
│ Layer 5：研究边界 —— Executable World Model           │
│                                                      │
│  ┌────────────────────────────────────────────────┐  │
│  │ Layer 4：训练方法 —— Coding Agent & RL         │  │
│  │                                                │  │
│  │  ┌──────────────────────────────────────────┐  │  │
│  │  │ Layer 3：技术基础 —— dLLM Code Generation │  │  │
│  │  │                                          │  │  │
│  │  │  ┌────────────────────────────────────┐  │  │  │
│  │  │  │ Layer 2：任务 —— Dynamic Scene     │  │  │  │
│  │  │  │                                    │  │  │  │
│  │  │  │  ┌──────────────────────────────┐  │  │  │  │
│  │  │  │  │ Layer 1：最直接的相关工作    │  │  │  │  │
│  │  │  │  │                              │  │  │  │  │
│  │  │  │  │     Diffusion World Coder    │  │  │  │  │
│  │  │  │  │                              │  │  │  │  │
│  │  │  │  │     Object-Centric           │  │  │  │  │
│  │  │  │  │     Dependency-Aware         │  │  │  │  │
│  │  │  │  │     Execution-Guided         │  │  │  │  │
│  │  │  │  └──────────────────────────────┘  │  │  │  │
│  │  │  └────────────────────────────────────┘  │  │  │
│  │  └──────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
```

不是从基础知识开始由浅入深，而是**从距离我们 Idea 最近的工作开始，由内向外。**

---

# 二、第一层：最直接的相关工作

**目标：确定我们的 Novelty 到底在哪里。**

这一层最重要，优先精读。甚至在读完这一层之前，我都不建议过早确定具体的 Method。

## 01. Self-Decomposing Diffusion for Code Generation

[Paper](https://arxiv.org/abs/2610.27600) · 2026.10

**对应：Object-Centric + Dependency-Aware**

这是我认为必须第一篇读的工作。

因为它最有可能直接挑战我们当前 Idea 的创新性。

带着以下问题去读：

- 它是如何将一个程序分解成多个模块的？
- Program Contract 是如何表示的？
- 模块之间的依赖关系如何建模？
- 并行生成发生在 Token、Block 还是 Function 层面？
- 多个模块是否共享 Attention？
- 如何处理不同模块的可变长度？
- 需要重新训练模型还是只需要改变 Decoding？
- 加速究竟来自哪里？

读完之后，我们需要回答一个关键问题：

> **为什么不能直接将 SDDC 应用在 Code2Video 上？如果可以，我们还有什么新的问题需要解决？**

这是我们整个课题的第一道关。

---

## 02. Video-Coder: Reinforcing Agentic Coding for Video Generation

[Paper](https://arxiv.org/abs/2611.09894) · 2026.11

**对应：Code2Video + Execution-Guided**

第二篇读它，是为了了解我们最直接的 AR 竞争对手。

重点关注：

- 输入输出究竟是什么？
- 生成的 Blender Code 长什么样？
- 如何组织多个 Object 的代码？
- Agent 可以调用哪些工具？
- 如何构建 SFT 和 RL 数据？
- 如何进行多轮交互训练？
- Execution Reward 和 Video Reward 如何设计？
- 推理过程中时间主要消耗在哪里？

核心问题：

> **如果将 Video-Coder 的 AR Backbone 换成 dLLM，哪些地方可以直接复用，哪些地方必须重新设计？**

---

## 03. SimWorlds: A Multi-Agent System for Dynamic 3D Scene Creation

[Paper](https://arxiv.org/abs/2607.01766) · 2026.07

**对应：Object-Centric + Dependency-Aware + Execution-Guided**

这篇主要帮助我们理解世界程序本身的结构。

重点关注：

- 一个复杂动态场景可以分解成哪些部分？
- 哪些构建阶段可以并行？
- 哪些构建阶段必须串行？
- Object 之间存在什么样的依赖？
- 如何通过程序内部状态判断生成是否正确？
- 如何检查物理机制是否真正生效？

核心问题：

> **世界程序中真实存在的并行性到底有多少？**

这一点不能只凭我们的直觉来判断。

---

## 04. Code Plans, Diffusion Renders (CoDeR)

[Paper](https://arxiv.org/abs/2609.26458) · 2026.09

**对应：Executable World Representation**

前三篇分别解决了代码生成、Agent 训练和动态场景构建问题。

第四篇则帮助我们明确究竟要生成什么东西。

- World 如何通过代码表示？
- Object、State、Action 如何组织？
- 世界规则与物体行为是否分离？
- 如何处理多个实体之间的交互？
- 如何维护长期一致性？
- Code 和视频生成模型的接口是什么？

核心问题：

> **我们的模型最终应该生成一段 Video Script，还是生成一个可以持续运行的 World Program？**

这两者对应的研究问题和方法设计其实有很大的区别。

---

### 第一层读完之后的阶段性产出

我们应该能够填写下面这张表，而不是仅仅获得四篇论文笔记。

| 研究问题 | 主要参考工作 | 我们需要明确的内容 |
|---|---|---|
| 如何并行生成代码？ | SDDC | Parallel Generation Mechanism |
| 如何训练视频 Coding Agent？ | Video-Coder | Training Pipeline |
| 如何分解动态世界？ | SimWorlds | Scene Decomposition |
| 如何表示一个世界？ | CoDeR | World Representation |
| 我们的创新性在哪里？ | 四篇联合分析 | Research Gap |

**读完这四篇，我们应该形成第一版 Research Proposal。**

---

# 三、第二层：理解任务、数据和评测

**目标：找到一个能够验证我们核心假设的实验场景。**

这层不是为了继续寻找 Method，而是为了明确问题定义。

| 顺序 | 论文 | 核心阅读问题 |
|---|---|---|
| 05 | [4DCodeArena](https://arxiv.org/abs/2612.22564) | 如何验证一个世界的构建和状态转移是否正确？ |
| 06 | [Code2Video-Compass](https://arxiv.org/abs/2610.28416) | 如何定义场景复杂度、动画复杂度与状态依赖复杂度？ |
| 07 | [CodeReel](https://arxiv.org/abs/2611.22967) | Code2Video 的真实效率瓶颈是否在代码生成？ |
| 08 | [Code2Video](https://arxiv.org/abs/2510.01174) | 传统 AR Agent 如何完成完整的视频生成流程？ |
| 09 | [SceneCraft](https://arxiv.org/abs/2403.01248) | Scene Graph 如何转换成可执行的 Blender 程序？ |

这里我尤其重视 **4DCodeArena 和 CodeReel**。

前者决定我们怎么证明生成质量，后者决定我们的效率 Motivation 是否站得住脚。

### 这一层需要解决的问题

我们到底应该选择哪个实验载体？

| 载体 | 优势 | 潜在问题 |
|---|---|---|
| Manim | 简单、容易执行和验证 | 世界交互能力有限 |
| HTML / Canvas | 生成成本低、适合多物体动画 | 物理关系相对弱 |
| Blender | 真实 3D 场景和物理机制 | 渲染和执行成本高 |
| Physics Simulator | 状态明确、容易验证交互 | 视觉表现需要额外处理 |
| 自定义 Scene DSL | 高度结构化，适合并行生成 | 需要证明泛化能力 |

暂时不要提前绑定 Blender。

因为如果 Blender 的执行成本远高于代码生成成本，它可能反而不适合作为我们第一阶段验证效率的环境。

---

# 四、第三层：深入 dLLM 的技术基础

**目标：找到真正适合我们任务的 Diffusion Mechanism。**

到了这一层，我们再回过头去系统地读 dLLM。

原因是此时我们已经知道需要什么能力，不会漫无目的地读大量 diffusion 加速论文。

## 3.1 代码生成能力

| 顺序 | 论文 | 核心阅读问题 |
|---|---|---|
| 10 | [DiffuCoder](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1a5b00e59818e4be1c89855a8b921903-Abstract-Conference.html) | Diffusion 是按照什么顺序生成代码的？ |
| 11 | [Beyond Autoregression](https://arxiv.org/abs/2509.11252) | dLLM 在哪些类型的代码生成问题上具有优势？ |
| 12 | [DLLM Agent](https://arxiv.org/abs/2602.07451) | 如何让 dLLM 成为一个能够使用工具的 Agent？ |

## 3.2 Dependency-Aware Parallel Decoding

| 顺序 | 论文 | 核心阅读问题 |
|---|---|---|
| 13 | [DAWN](https://arxiv.org/abs/2602.06953) | 如何识别 Token 之间的依赖并决定并行程度？ |
| 14 | [Locally Coherent Parallel Decoding](https://arxiv.org/abs/2603.20216) | 如何兼顾局部代码连贯性与全局并行性？ |
| 15 | [Constrained Decoding for Diffusion LLMs](https://arxiv.org/abs/2508.10111) | 如何进行受约束生成和多区域填充？ |

这一层还需要根据前面论文的引用关系继续扩展，不急着一次性确定全部必读文献。

我特别希望在这一层搞清楚三个技术问题：

### Q1. 并行生成的最小单元是什么？

```text
Token-level
    ↓
Block-level
    ↓
Function-level
    ↓
Object-level
    ↓
Interaction-level
```

### Q2. 哪些区域可以同时去噪？

```text
Independent Objects   → Parallel
Dependent Objects     → Coordinated
Conflicting Objects   → Joint Re-denoising
```

### Q3. 如何处理不同长度的 Object Program？

这是一个非常实际的问题。

例如：

```text
Object A: Tree       30 tokens
Object B: Car       300 tokens
Object C: Human     800 tokens
```

如果 dLLM 使用固定长度的 Mask 区域，可能产生大量无效计算。

这个问题究竟已有方法能否解决，还是能够成为我们自己的创新点，需要通过阅读来确定。

---

# 五、第四层：Coding Agent 训练与执行反馈

**目标：解决模型怎么训，以及如何利用执行结果进行学习。**

| 顺序 | 论文 | 核心阅读问题 |
|---|---|---|
| 16 | [ManimTrainer](https://arxiv.org/abs/2604.18364) | Code Reward 与 Visual Reward 如何结合？ |
| 17 | [ManimCode](https://arxiv.org/abs/2611.08294) | 如何通过视觉反馈训练模型自我修正？ |
| 18 | [VideoCoCo](https://arxiv.org/abs/2607.27380) | 可执行物理模拟如何辅助视频生成？ |

这一层之后还需要专项扩展三个领域：

- **RL for Diffusion Language Models**
- **Execution-Guided Program Synthesis**
- **Fine-grained Credit Assignment**

尤其是最后一个。

我们当前提出的 Object-Centric Representation 有一个潜在优势，就是能够将执行反馈定位到对应的程序区域。

```text
Scene Execution
      │
      ▼
Error Localization
      │
      ├── Object A ✓
      ├── Object B ✗
      ├── Object C ✓
      └── Object D ✗
              │
              ▼
      Selective Re-masking
              │
              ▼
       Joint Re-denoising
```

这里需要研究的不仅仅是如何设计 Reward，还包括：

- 如何定位出错的 Object？
- 如何定位对应的代码 Token？
- 如何选择重新 Mask 的区域？
- 如何训练模型学习修改而不是重新生成？
- 如何避免修改正确的代码？

这一层将直接决定我们的第三个贡献 **Execution-Guided** 能不能真正成立。

---

# 六、第五层：向 World Model 扩展

**目标：明确这项工作的长期研究价值。**

| 顺序 | 论文 | 核心阅读问题 |
|---|---|---|
| 19 | [Programmable World Model](https://arxiv.org/abs/2609.10540) | 如何分离世界逻辑与视觉呈现？ |
| 20 | [Mundo](https://arxiv.org/abs/2611.37932) | 如何生成物理属性明确、可编辑的世界？ |
| 21 | [WorldCoder-Bench](https://arxiv.org/abs/2606.01869) | 如何评价世界的物理可执行性？ |

这一层可以继续向外扩展：

- Object-Centric World Models；
- Compositional World Models；
- Neural-Symbolic World Models；
- Interactive World Generation；
- Programmatic Simulation。

但我认为现在没有必要一开始就陷入整个 World Model 的庞大文献体系。

我们首先要解决的是**如何生成一个世界的程序**，而不是解决所有世界模型的问题。

---

# 七、将阅读任务映射到三个核心贡献

后续每读一篇论文，我们都应该知道它是在为哪个贡献服务。

| 论文 | Object-Centric | Dependency-Aware | Execution-Guided |
|---|:---:|:---:|:---:|
| SDDC | ● | ● | |
| Video-Coder | ◐ | | ● |
| SimWorlds | ● | ● | ● |
| CoDeR | ● | ● | ◐ |
| 4DCodeArena | ● | ● | ● |
| Code2Video-Compass | ◐ | ● | ◐ |
| CodeReel | | ◐ | ● |
| SceneCraft | ● | ● | ◐ |
| DiffuCoder | ◐ | ● | ◐ |
| DLLM Agent | | ◐ | ● |
| DAWN | | ● | |
| CoDiLA | | ● | |
| Constrained Decoding | ● | ◐ | ● |
| ManimTrainer | | | ● |
| ManimCode | ◐ | | ● |
| Mundo | ● | ● | ◐ |

● 重点相关，◐ 部分相关。这里表示预期阅读价值，不代表论文已经实现了我们设想的贡献。

---

# 八、我们的阅读过程应该是动态的

我不希望把上面 21 篇论文变成一个必须机械完成的 Reading List。

每读完一篇，都要重新审视我们的 Idea。

```text
                 Research Idea v0
                        │
                    阅读 SDDC
                        │
              确认并行生成的已有边界
                        │
                 Research Idea v1
                        │
                 阅读 Video-Coder
                        │
              明确数据、任务与训练方式
                        │
                 Research Idea v2
                        │
                  阅读 SimWorlds
                        │
              明确真实世界的依赖结构
                        │
                 Research Idea v3
                        │
                    阅读 CoDeR
                        │
              确定最终的世界表示方式
                        │
                Research Proposal v1
```

如果某篇论文已经解决了我们认为具有创新性的部分，就及时调整方向。

如果某篇论文暴露出了新的关键问题，就沿着它的 Related Work 继续向外扩展。

**论文是为 Idea 服务的，而不是 Idea 为阅读清单服务。**

---

# 九、我们现在就从这四篇开始

| 阅读顺序 | 论文 | 要解决的核心问题 |
|---|---|---|
| **01** | [SDDC](https://arxiv.org/abs/2610.27600) | 代码并行生成已经做到什么程度了？ |
| **02** | [Video-Coder](https://arxiv.org/abs/2611.09894) | AR-based Video Coding Agent 是怎么训的？ |
| **03** | [SimWorlds](https://arxiv.org/abs/2607.01766) | 动态世界究竟应该如何分解？ |
| **04** | [CoDeR](https://arxiv.org/abs/2609.26458) | 一个可执行世界应该如何表示？ |

我的建议是，**先精读 SDDC，甚至暂时不读 Code2Video 那篇原始论文。**

因为现在我们最需要确认的事情，不是 Code2Video 能不能做，而是：

> **当已有工作已经能够通过 Diffusion 并行生成具有依赖关系的程序时，物理世界和动态场景究竟带来了哪些通用程序生成没有解决的新问题？**

这个问题的答案，很可能就是我们这篇工作的核心创新点。