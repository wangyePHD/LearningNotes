---
type: survey
tags: ['LLM', 'Diffusion', 'Benchmark']
status: reading
group: 'Coding dLLM 专题'
summary: '与同规模 AR Coder 相比，质量和速度差距有多大？'
models: ['DiffuCoder', 'Dream-Coder', 'Stable-DiffCoder', 'SC-dLLM', 'SDDC']
related: ['/domains/llm/dllm/coding-00-map', '/domains/llm/dllm/coding-02-pretraining', '/domains/llm/dllm/survey']
---

# 01. Landscape：Coding dLLM 领域全景

[← 研究地图](./coding-00-map.md) · [核心论文池](./coding-00-map.md#papers) · [下一章：预训练 →](./coding-02-pretraining.md)

**代码一定要按文件里的顺序生成吗？** 写训练程序时，我们可能先列出四个函数，再决定先实现哪一个：

```python
def load_data(): ...
def build_model(): ...
def train(): ...
def evaluate(): ...
```

如果接口已经确定，`load_data` 和 `build_model` 的实现可以分开写。但 `train` 必须知道前两者返回什么。于是，想让模型并行写程序，首先要分清**哪些信息必须先确定，哪些细节可以同时补**。

普通自回归模型（AR）一次解码从左到右输出 Token，也能借助分轮规划、编辑或多个 Agent 先写框架。扩散语言模型（dLLM）的不同之处是，在同一次迭代生成过程中，就可以先确定相隔很远的位置，再填中间的空。

| 本章要回答的问题 | 先记住的判断 |
| --- | --- |
| [1.1 代码怎样生成？](#evolution) | 生成顺序会随任务变化。允许非顺序生成，不意味着每道题都适合并行。 |
| [1.2 有哪些代表模型？](#models) | 看代码训练方法，先对照 DiffuCoder、Dream-Coder 和 Stable-DiffCoder。 |
| [1.3 哪些工作能复现？](#resources) | 开放权重、提供训练脚本、公布训练数据是三件不同的事。 |
| [1.4 质量和速度怎么样？](#comparison) | 先看比较基线。相对原始扩散解码的加速，不能直接当作相对 AR 的加速。 |

## 1.1 Coding Model Evolution：为什么研究代码的生成顺序？ {#evolution}

### 先看 Dream-Coder 实际写代码的顺序

假设要实现 `add(a, b)`。下面是一种「先写框架，再补实现」的示意，`[M]` 代表尚未确定的内容，不对应实际分词长度。

```text:no-line-numbers
第 1 轮   def [M]([M], [M]):     第 2 轮   def add(a, b):     第 3 轮   def add(a, b):
             return [M]                      return [M]                  return a + b
```

真实模型也会这么写吗？先看 Dream-Coder 的三个例子。**颜色越浅，位置越早确定；颜色越深，位置越晚确定。**

![Dream-Coder 论文图 3：左侧为先搭框架，右上为从左到右，右下为交错推理](./assets/dream-coder-fig3.png)

*来源：Xie 等，[Dream-Coder 7B，Figure 3，PDF 第 8 页](https://arxiv.org/pdf/2509.01142#page=8)。*

- **左侧 (a) · LiveCodeBench**：先看几个 `def` 和函数体中的深浅分布。不同位置可以先搭出程序框架，再补实现细节（Sketch-first）。
- **右上 (b) · BigCodeBench**：颜色大致从上往下加深。即使允许非顺序生成，模型也可能选择接近从左到右的续写方式。
- **右下 (c) · CRUXEval**：推理内容交错出现。作者观察到模型可以先确定关键逻辑，再补充中间解释。

这三种顺序是作者观察到的行为，不是给模型预先指定的三套规则。它们说明生成顺序可以变化；是否更快、更准，还要看实验。

### 哪些编程任务值得比较？

| 任务 | 给模型什么？ | 关注什么能力？ |
| --- | --- | --- |
| Code Generation | 需求描述 | 能否先搭框架，再补齐实现？ |
| Code Completion | 已有前缀 | 一次能可靠地推进多少个 Token？ |
| Code Infilling | 缺口左右两侧的代码 | 能否同时满足前后文约束？ |
| Code Editing | 已有代码与修改要求 | 能否在多个位置做相互一致的修改？ |
| Code Repair | 含错误的程序 | 能否只重写错误区域，保留其他部分？ |

### 按研究问题看技术演进

下面是对研究重点的归纳，不是严格的论文继承关系。日期优先采用 arXiv 首次提交日；没有采用论文日期的项目单独标注发布口径。

| 阶段 | 主要问题 | 代表工作 |
| --- | --- | --- |
| 2024 下半年 | 能否继承 AR 权重，改变解码方式？ | [DiffuLLaMA](https://arxiv.org/abs/2410.17891) |
| 2025 年 | 扩散模型能否写好代码？不同任务中，先写哪里？ | [Mercury Coder](https://www.inceptionlabs.ai/blog/introducing-mercury)、[DiffuCoder](https://arxiv.org/abs/2506.20639)、[Dream-Coder](https://arxiv.org/abs/2509.01142) |
| 2026 上半年 | 怎样稳定地训练、转换并部署模型？ | [Stable-DiffCoder](https://arxiv.org/abs/2601.15892)、[Nemotron-Labs-Diffusion](https://github.com/NVlabs/Nemotron-Labs-Diffusion)、[DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it)（6 月开放权重） |
| 2026 下半年 | 如何利用代码结构、语义和执行反馈改善并行生成？ | [SDDC](https://arxiv.org/abs/2610.27600)、[SemMask](https://arxiv.org/abs/2611.19560)、[ReMaRL](https://arxiv.org/abs/2611.22576)、[cd1](https://arxiv.org/abs/2612.11346) |

## 1.2 Representative Models：三类模型分别看什么？ {#models}

以下按研究定位分组。同一个模型可以同时具备编程、推理和工具调用能力，因此不把三组放在一起排总榜。

### 专用 Coding dLLM：重点比较训练方案

| 论文首发 | 工作与团队 | 规模 | 最值得看的问题 |
| --- | --- | --- | --- |
| 2025.06.25 | [DiffuCoder](https://arxiv.org/abs/2506.20639) · Apple | 7B | 如何分析去噪顺序，并用 Coupled-GRPO 改进代码生成？ |
| 2025.09.01 | [Dream-Coder](https://arxiv.org/abs/2509.01142) · 香港大学、华为诺亚 | 7B | 模型何时先写框架？怎样从 AR 适配到代码 SFT 和 RLVR？ |
| 2026.01.22 | [Stable-DiffCoder](https://arxiv.org/abs/2601.15892) · ByteDance Seed、华中科技大学 | 8B | 怎样在与 AR 基线可比的设置下，稳定训练分块扩散模型？ |

**三篇论文各自提供了不同的观察角度：**

- **DiffuCoder 看后训练。** 使用 130B 有效代码 Token，训练数据包括 OpenCoder。对照 Base、Instruct 和 Coupled-GRPO 三个检查点，可以追踪后训练前后的变化。互补掩码怎样给代码打分，见[通用综述 §5.2.2](./survey.md#log-probability-estimation)。
- **Dream-Coder 看生成行为。** 从已有 AR 权重出发，经过扩散适配、SFT 和可验证奖励强化学习（RLVR）。注意区分：[官方仓库](https://github.com/DreamLM/Dream-Coder)记录 2025.07.15 发布检查点，表中 09.01 是论文首次提交日期。
- **Stable-DiffCoder 看预训练。** 从 Seed-Coder 退火前的检查点出发，以块长 4、上下文 8192 继续预训练 1.3T Token，再做 SFT。它没有额外引入 RL，适合先研究训练方式本身带来的变化。

### 通用 dLLM：重点看能否迁移到代码任务

| 时间 | 工作与团队 | 规模 | 值得借鉴的设计 |
| --- | --- | --- | --- |
| 2026.05.19（开放模型） | [Nemotron-Labs-Diffusion](https://github.com/NVlabs/Nemotron-Labs-Diffusion) · NVIDIA | 3B / 8B / 14B | AR、扩散、自推测三种解码方式，共享主干。 |
| 2026.07.31（论文） | [DiffusionGemma](https://arxiv.org/abs/2608.00146) · Google DeepMind | 26B-A4B | 多模态输入、Uniform Diffusion，适合考察图像条件下的代码生成。 |
| 2026.10.02（论文） | [Nemotron-Labs-Sigma](https://arxiv.org/abs/2610.02665) · NVIDIA 等 | 3B / 8B | 连续语言扩散与少步蒸馏。 |
| 2026.12.10（论文） | [SC-dLLM](https://arxiv.org/abs/2612.16310) · NUS | 1.5B / 7B | 半连续扩散。作者报告，7B 版本从 Qwen2.5-7B-Instruct 转换时额外使用约 1.1B 个非填充 Token。 |

SC-dLLM 的 1.1B 指**基于已有指令模型进行转换**的额外训练量，Stable-DiffCoder 的 1.3T 指**代码继续预训练**的规模。两者的起点和训练目标不同，不能直接用 Token 数之比推算哪种方案更高效。

### Agentic Coding：从写函数到完成仓库任务

```text:no-line-numbers
需求 → 阅读仓库 → 规划修改 → 生成代码 → 执行 → 根据错误反馈修正
```

| 时间 | 模型与团队 | 关注点 |
| --- | --- | --- |
| 2026.07（发布） | [LLaDA 2.2 Flash](https://huggingface.co/inclusionAI/LLaDA2.2-flash) · 蚂蚁 | 动态插入、删除与多轮工具调用。 |
| 2026.11.18（论文） | [Clover](https://arxiv.org/abs/2611.24636) · DiffuSpace | 35B-A3B MoE 与编程智能体评测。 |
| 2026.12.10（发布） | [ZAYA1.5-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) · Zyphra | 仓库级代码训练与自推测解码。其 RL 在 AR 模式下进行。 |
| 2026.12.16（权重仓库） | [MetaDlm](https://huggingface.co/metask-ai/MetaDlm-35B-A3B) · Metask Lab | 在冻结的 AR 主干上引入多模态分块扩散。 |

这类工作的任务更接近 [Code2Video](/research-map/code2video) 中的「写代码 → 渲染 → 看结果 → 再修改」。只看函数能否通过单元测试，还不能评价整条链路。

## 1.3 Open-source Resources：能下载，能推理，还是能重训？ {#resources}

阅读表格时要分清三个目标：**跑模型**需要权重与推理实现，**改算法**需要训练脚本，**复现论文**还要检查数据、处理流程和训练配置。下表只列本次核对到的公开入口。「未核实」不等于作者没有公开。

| 模型 | 权重与推理入口 | 训练实现 | 数据线索 |
| --- | --- | --- | --- |
| DiffuCoder | [Base](https://huggingface.co/apple/DiffuCoder-7B-Base) / [Instruct](https://huggingface.co/apple/DiffuCoder-7B-Instruct) / [cpGRPO](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO) | [Apple 仓库](https://github.com/apple/ml-diffucoder)，含 RL 实现 | OpenCoder 等；不能据此断定全部训练数据已打包发布。 |
| Dream-Coder | [模型合集](https://huggingface.co/collections/Dream-org/dream-coder-7b-68761cfa0e218f0776a84ee7) / [代码](https://github.com/DreamLM/Dream-Coder) | [Instruct 训练与评测脚本](https://github.com/DreamLM/Dream-Coder/tree/main/instruct) | 使用公开数据，提供处理脚本。 |
| Stable-DiffCoder | [Base](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Base) / [Instruct 与推理示例](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct) | [官方仓库](https://github.com/ByteDance-Seed/Stable-DiffCoder)未见完整训练实现 | 论文描述了 Seed-Coder 数据复用方式，未见完整复现数据。 |
| DiffusionGemma | [模型卡与推理示例](https://huggingface.co/google/diffusiongemma-26B-A4B-it) | 未见完整训练实现 | 未见完整训练数据。 |
| SC-dLLM | [权重](https://huggingface.co/xyangzhou/SC-dLLM) / [代码](https://github.com/xyangzhou/SC-dLLM) | [训练脚本](https://github.com/xyangzhou/SC-dLLM/blob/master/sc_dllm/train.py) | [SC-dLLM-Train 数据集](https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train) |
| Clover | [权重与使用说明](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | 未核实完整训练代码 | 未见完整训练数据。 |

**按目标选入口**：研究低成本 AR 转换先看 SC-dLLM；研究代码指令数据处理先看 Dream-Coder；研究 Coding RL 先看 DiffuCoder。研究训练方案时，Stable-DiffCoder 的受控对照很有参考价值，但公开材料的完整度和实验结论是两个问题。

## 1.4 Performance Comparison：生成得快，还是更快生成正确的代码？ {#comparison}

以下是三篇论文各自报告的实验，不是统一环境下的排行榜。先看对照组，再读数值。

### 对照一：同规模 AR 与扩散代码模型，谁的正确率更高？

[Stable-DiffCoder，Tables 4–5，PDF 第 12–13 页](https://arxiv.org/pdf/2601.15892#page=12) 对比了两个 8B Instruct 模型。作者复用 Seed-Coder 的架构、数据和训练流程，尽量控制其他差异。表中分数越高越好，最后一列是扩散模型减去 AR 基线的百分点差。

| Benchmark | Seed-Coder 8B（AR） | Stable-DiffCoder 8B | 差异 |
| --- | ---: | ---: | ---: |
| HumanEval | 84.8 | **86.6** | +1.8 |
| HumanEval+ | 78.7 | **82.3** | +3.6 |
| MBPP | 85.2 | **85.7** | +0.5 |
| MBPP+ | 71.2 | **72.8** | +1.6 |
| MHPP | 36.2 | **42.4** | +6.2 |
| BigCodeBench Full | 53.3 | **54.8** | +1.5 |
| BigCodeBench Hard | 26.4 | **31.8** | +5.4 |
| LiveCodeBench v5 | **24.7** | 23.5 | −1.2 |

最值得对照的是最后两行：在 BigCodeBench Hard 上提升 5.4 个百分点，在 LiveCodeBench v5 上反而低 1.2 个百分点。**扩散模型在部分代码任务上可以超过同规模 AR，但结论随任务变化。** 这张表没有测速度。

### 对照二：同一张 GPU 上，正确率和吞吐量能否同时提高？

[SC-dLLM，§4.5 与附录 A.7](https://arxiv.org/pdf/2612.16310#page=12) 在单张 H200、BF16 下比较 SC-dLLM 7B 和 **Qwen2.5-7B-FT**。下表取 SC-dLLM 的置信度阈值 $\tau=0.9$，正确率按扩展 EvalPlus 测试的 pass@1 计算。

| 任务 | pass@1 相对 AR 的变化 | 生成吞吐量（AR = 1×） |
| --- | ---: | ---: |
| HumanEval+ | +10.78 个百分点 | 1.85× |
| MBPP+ | +6.79 个百分点 | 1.55× |

这个设置下，两项指标同时提高。但吞吐量数的是**每秒生成多少 Token**。如果两种方法输出的程序长度不同，吞吐量提高 1.85 倍不意味着完成一道题的等待时间也按同样比例缩短。

### 对照三：在同一个扩散主干上，按程序结构并行生成有什么收益？

[SDDC](https://arxiv.org/abs/2610.27600) 先确定不同函数之间的接口和引用，再并行生成相互依赖的程序组件。回到开头的例子，重点是先告诉 `train` 应该调用哪些函数，而不是让它猜另外几个函数最后会叫什么。

![SDDC 图 2：数独求解器先约定函数名与引用，再联合生成三个函数，最后组装程序](./assets/sddc-fig2.png)

*来源：Shao 等，[Self-Decomposing Diffusion for Code Generation，Figure 2](https://arxiv.org/pdf/2610.27600#page=2)。顺着图中 ①–④ 看：生成接口约定 → 为各组件分配位置 → 联合去噪 → 组装程序。*

[论文 Table 1](https://arxiv.org/pdf/2610.27600#page=7) 在 Dream-Coder 7B 上的结果如下。使用单张 RTX PRO 6000、batch size 1，按 pass@1 设置统计每题平均耗时，包含生成接口约定的时间。ClassEval 两行取**整个类通过所有测试**的比例，而不是单个测试通过率。

| 任务 | Vanilla → SDDC 每题耗时 | 加速比 | Vanilla → SDDC 通过率 |
| --- | ---: | ---: | ---: |
| KodCode（留出集） | 61.9 → 7.6 秒 | 8.2× | 12.5% → 24.2% |
| ClassEval | 61.3 → 7.9 秒 | 7.8× | 9.0% → 14.0% |
| ClassEval-Pro | 123.6 → 16.5 秒 | 7.5× | 3.3% → 3.7% |

::: tip 7.8× 到底是相对谁？
基线是同一扩散主干的 **512 步 Vanilla 解码**，不是 AR Coder。对照中训练和解码策略都发生了变化，不能把全部收益归因于并行拆分。ClassEval-Pro 快了 7.5 倍，但整类通过率仅从 3.3% 提升到 3.7%。速度和任务成功率必须一起看。
:::

## 从程序结构回到 SVG {#svg}

三组工作分别提出了后面要追的问题：同一份代码能构造多种填空任务，**哪些遮盖方式真正有助于学习**？模型能按不同顺序写程序，**哪些信息应该先确定**？多个组件可以一起写，**如何保证它们组合之后仍然正确**？

| 普通程序 | SVG 场景中对应的问题 |
| --- | --- |
| 函数、类 | 能否按对象和 `<g>` 分组生成？ |
| 接口与变量引用 | 哪些全局布局和共享定义需要先确定？ |
| 组件之间的依赖 | 哪些对象必须协调位置、比例与遮挡关系？ |
| 执行测试 | 代码可以渲染之后，画面是否满足要求？ |

这是从 Coding 迁移到 SVG 的研究假设。SDDC 的程序实验还不能证明 SVG 对象级并行一定更快或更准。

**下一步：[2.1 Dataset & Data Recipe](./coding-02-pretraining.md)**。先对照 DiffuCoder、Dream-Coder、Stable-DiffCoder 和 SC-dLLM 的数据来源、Token 规模、清洗与配比，再讨论训练方案。
