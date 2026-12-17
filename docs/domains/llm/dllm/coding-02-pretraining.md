---
type: survey
tags: ['LLM', 'Diffusion', 'Data-centric']
status: reading
group: 'Coding dLLM 专题'
summary: '代码具有语法结构、变量依赖和层次结构，是否应该采用与自然语言不同的扩散训练方式？'
---

# 02. Pre-training：代码扩散模型的预训练

[← 领域全景](./coding-01-landscape.md) · [研究地图](./coding-00-map.md) · [后训练 →](./coding-03-posttraining.md)

**如果自己训练一个 Coding dLLM，需要做哪些事情？** 对同一个研究问题，比较不同论文的设计选择与实验依据。

| 目录 | 需要搞清楚的问题 | 重点参考工作 |
| --- | --- | --- |
| [2.1 Dataset & Data Recipe](#dataset) | 使用哪些代码数据？规模多大？不同编程语言如何配比？如何清洗？ | DiffuCoder、Dream-Coder、Stable-DiffCoder、SC-dLLM |
| 2.2 Tokenizer & Representation | 是否需要针对代码设计特殊的 Tokenizer？ | Seed-Coder、Stable-DiffCoder |
| 2.3 Architecture | Full Diffusion 还是 Block Diffusion？怎样利用程序组件之间的依赖？ | Stable-DiffCoder、SDDC |
| 2.4 Initialization & AR-to-dLLM | 从零训练还是从 AR Coder 转换？如何继承已有编程能力？ | Dream-Coder、SC-dLLM、ReAnchor |
| 2.5 Mask Strategy | 随机 Mask 还是结构化 Mask？如何保留关键的上下文证据？ | SemMask、Stable-DiffCoder |
| 2.6 Training Objective | 如何设计适合代码生成的训练目标？ | DiffuCoder、SDDC |
| 2.7 Training Stability | 如何避免 AR 转换过程中的 Loss Spike 和训练崩溃？ | Stable-DiffCoder、ReAnchor |
| 2.8 Scaling & Efficiency | 训练成本与编程能力是什么关系？如何提高知识学习效率、降低转换成本？ | Stable-DiffCoder、SC-dLLM |

[按日期查看论文与团队](./coding-00-map.md#papers) · [通用综述：AR-to-Diffusion](./survey.md#ar-to-diffusion) · [Block Diffusion Training](./survey.md#block-diffusion-training)

## 2.1 Dataset & Data Recipe：代码模型到底读了多少代码？ {#dataset}

读 Apple 的 DiffuCoder 论文，会在不同地方看到 **400B、65B、16B、130B**。如果只想知道「我需要准备多少数据」，到底看哪个数？

把训练想成读书。书架上有多少书，和训练时读了多少页，是两件事。模型可以从一个大书库里只读一部分，也可以把一小批精选材料反复读好几遍。前者看**语料池规模**，后者看**累计训练 Token 数**。再往后的 SFT 和 RL，论文常改用「问答对数」或「题目数」计量。

### 先看四个模型的起点和数据口径

| 工作（论文首发） | 训练从哪里开始？ | 这一阶段读了什么？ | 数字的含义 |
| --- | --- | --- | --- |
| [DiffuCoder](#diffucoder-data) · Apple · 2025.06.25 | Qwen2.5-Coder 7B | 代码、网页文本、数学 → 精选代码 | Base 两阶段共 **130B**，含重复读取。 |
| [Dream-Coder](#dream-coder-data) · 港大、华为诺亚 · 2025.09.01 | Qwen2.5-Coder 7B | 代码、通用文本、数学 | 论文报告混合语料 **322B**，仓库另给采样权重。 |
| [Stable-DiffCoder](#stable-data) · 字节 Seed、华科 · 2026.01.22 | Seed-Coder 退火前检查点 | 从已有的多阶段继续预训练数据中抽样 | **1.3T** 是分块扩散继续预训练量，不是从零训练总量。 |
| [SC-dLLM](#sc-data) · NUS · 2026.12.10 | Qwen2.5-7B-Instruct | 数学、代码、科学、指令遵循等 | 7B 转换额外使用约 **1.1B** 非填充 Token，不含原模型预训练。 |

**哪两篇最适合放在一起看？** DiffuCoder 和 Dream-Coder 都从 Qwen2.5-Coder 7B 出发，可以先比较它们怎么选数据。Stable-DiffCoder 侧重已有代码模型的大规模继续训练，SC-dLLM 则研究已有指令模型能以多小的额外预算完成转换。不能直接用 1.3T 除以 1.1B 来判断方法优劣。

### 一、DiffuCoder：400B 的语料池，为什么最后只算 130B？ {#diffucoder-data}

```text:no-line-numbers
Qwen2.5-Coder 7B
        ↓
Stage 1  扩散适配预训练：约 400B 备选语料 → 取训练至 65B 的检查点
        ↓
Stage 2  Mid-training：约 16B 精选语料 → 约 4 轮，累计约 65B
        ↓
DiffuCoder Base：两阶段累计约 130B 训练 Token
```

**第一阶段：取哪些数据，按什么比例抽？** 作者通过 RefineCode 的索引从 The Stack v2 取回代码，再混入 FineWeb、DCLM 中的文本和数学材料。

![DiffuCoder 表 3：适配预训练中各数据源的 Token 数、采样权重与类别比例](./assets/diffucoder-table3.png)

*原表：[DiffuCoder，附录 B.1，Table 3，PDF 第 22 页](https://arxiv.org/pdf/2506.20639#page=22)。先看中间的语料规模和采样权重，再看最右边的混合比例。*

| 来源 | 语料池 Token | 采样权重 | 作者归类 |
| --- | ---: | ---: | --- |
| RefineCode / The Stack v2 | 330B | 1 | 代码，约 78% |
| FineWeb 代码相关网页 | 55B | 1 | 文本，与下一行合计约 20% |
| DCLM 子集 | 33B | 1 | 文本 |
| FineWeb 数学网页 | 3B | 3 | 数学，约 2% |

数学资料只有 3B，为什么配比却约为 2%？按表中的权重粗算，数学部分按 `3 × 3 = 9` 参与抽样，比例是 `9 / (330 + 55 + 33 + 9) ≈ 2.1%`。**采样权重改变的是被读到的机会，不会让原始语料多出两倍。**

**第二阶段：为什么换一批数据反复读？** 作者换用 OpenCoder 的退火语料，包括算法材料、合成的高质量代码片段和代码教材。约 16B 的语料读了约四轮，论文报告累计 65B。加上第一阶段的 65B，才得到摘要里的 130B。

**多读第一阶段的数据有没有用？** 论文给了几组中间检查点。下面只摘取 [Table 4，PDF 第 23 页](https://arxiv.org/pdf/2506.20639#page=23) 中两项代码评测，分数越高越好。

| 检查点 | HumanEval | MBPP |
| --- | ---: | ---: |
| Stage 1 训到 65B | 39.0 | 48.4 |
| Stage 1 训到 720B | 31.1 | 38.8 |
| 从 Stage 1 的 65B 检查点出发，Stage 2 再训 16B | 66.5 | 71.9 |
| 同一起点，Stage 2 再训 65B | 67.1 | 74.2 |

正文将较长的第一阶段实验概述为约 700B，表中标作 720B。作者最终选了 65B 的第一阶段检查点。这里值得记住的是：**在这套训练方案中，换到第二阶段精选数据后，结果比继续扩大第一阶段训练量好。** 两阶段的训练设置也有变化，不能据此断言所有代码模型都应该在 65B 停止，或把全部收益归因于数据质量。

### 二、Dream-Coder：代码、通用文本和数学怎么配？ {#dream-coder-data}

[论文 §3.2，PDF 第 3 页](https://arxiv.org/pdf/2509.01142#page=3) 给出混合语料总量 322B 和四个主要来源；[官方 Base README](https://github.com/DreamLM/Dream-Coder/blob/main/base/README.md#data) 给出具体权重。按「代码 / 通用文本 / 数学」重新排列，比例是 **70% / 20% / 10%**。

| 类别 | 公开配置中的数据源与权重 | 合计 |
| --- | --- | ---: |
| 代码 | `stack_v2_smol` 40% · `stack_edu_py` 15% · `open_coder_anneal` 15% | 70% |
| 通用文本 | `dclm_filtered` 17% · `wikibook` 2% · `tulu` 0.5% · `natural_reasoning` 0.5% | 20% |
| 数学 | `finemath` 5% · `openmathinstruct` 2.5% · `tinygsm` 2.5% | 10% |

**Python 到底占多少？** `stack_edu_py` 是一个专门抽取 Python 的来源，权重为 15%。其他代码来源也可能包含 Python，不能把 15% 当成整个训练集的 Python 占比。论文提到 Stack-Edu 覆盖 15 种编程语言，这也不代表训练时把它们均分。

**具体怎么清洗？** 看两个不同层次的例子：

- **上游代码筛选**：[Stack-Edu 数据卡](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) 说明，它从 The Stack v2 中筛选有教学价值的代码。通常采用 5 分制中的 3 分阈值，Java 使用 2 分。这是上游数据集的规则。
- **训练团队筛选通用文本**：Dream-Coder 的 [DCLM 过滤脚本](https://github.com/DreamLM/Dream-Coder/blob/main/base/data_filter.py#L31-L55) 默认丢弃不足 256 个字符的文档。质量分高于 0.5 的直接保留；在 `(0.09532, 0.5]` 之间的，按分数的平方随机保留；更低的丢弃。这里的 256 是字符数，不是 Token 数，这个规则也不是用来过滤 Python 文件的。

把它与 DiffuCoder 放在一起看：两者都混入了约 20% 的通用文本，但数学部分分别约为 10% 和 2%。这是两套公开配方的差异，不能仅凭比例判断哪一种更好。

### 三、Stable-DiffCoder：怎么从整个代码仓库得到可训练的样本？ {#stable-data}

[Stable-DiffCoder §4.1，PDF 第 9 页](https://arxiv.org/pdf/2601.15892#page=9) 明确写道：从 Seed-Coder 退火前的检查点开始，复用其训练流程，将多阶段继续预训练数据抽样到 1.3T Token，使用 8192 的上下文打包训练。要看 GitHub 源码具体如何清洗，需要回到上游的 Seed-Coder 报告。

![Seed-Coder 数据处理流程：GitHub 与网页数据经过去重和质量过滤后，按文件、仓库、提交、代码相关网页组织](./assets/seed-coder-fig2.png)

*原图：ByteDance Seed，[Seed-Coder，Figure 2，PDF 第 5 页](https://arxiv.org/pdf/2506.03524#page=5)。这是上游 AR 模型的数据管线，不是 Stable-DiffCoder 的 1.3T 采样比例表。*

从左到右看图。左侧是 GitHub 和网页两种来源，中间经过预处理与质量打分，右侧保留四种数据形态：单文件代码、仓库级代码、GitHub 提交记录、代码相关网页。

**为什么单文件和整个仓库都要保留？** 回到第一章的 `load_data` 和 `train`。只读一个文件，可以学会函数怎么写；如果两个函数分散在不同文件，保留仓库结构才有机会看到调用方如何使用返回值。

Seed-Coder 在仓库和文件两个层级用 SHA256 去掉完全重复的内容，用 MinHash 识别近重复，再用 Tree-sitter 等解析器排除语法错误。之后通过模型对代码质量打分。**去重、语法检查、质量筛选分别回答「是否重复」「能否解析」「是否值得学习」。**

上游 Seed-Coder 报告的 6T 是原 AR 模型的预训练消耗。Stable-DiffCoder 的 1.3T 是从中间检查点出发的后续扩散训练量；不能直接相加，也不能从上游语料分布推算出这 1.3T 中各编程语言的精确占比。

### 四、SC-dLLM：1.1B Token 为什么就能做转换？ {#sc-data}

先看起点：作者已经有一个能理解指令、能写代码的 Qwen2.5-7B-Instruct。这里的目标是把它适配成半连续扩散模型，不是用 1.1B Token 从头教会它编程。

[SC-dLLM 附录 A.1，Table 6，PDF 第 17 页](https://arxiv.org/pdf/2612.16310#page=17) 列出了转换使用的七个数据源。以下是 **Token 占比**，不是样本条数占比。

| 数据来源 | 占比 |
| --- | ---: |
| Nemotron SFT（数学与代码） | 46.51% |
| MegaScience | 17.54% |
| OpenMathInstruct-2 | 13.22% |
| OpenCodeInstruct | 12.29% |
| KodCode-V1-SFT-4o | 5.43% |
| Tulu-3 Personas Instruction Following | 3.38% |
| SmolTalk Constraints | 1.63% |

其中最大的来源把数学和代码合在了一起。只把 OpenCodeInstruct 和 KodCode 两行相加，会漏掉 Nemotron SFT 里的代码，不能据此给出全部代码的精确比例。

同一项工作有三个容易混淆的数字：

| 数字 | 它在数什么？ |
| --- | --- |
| **3.57B** | [公开数据卡](https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train)中 6,893,505 条已分词样本的总 Token 数。 |
| **约 1.5B** | 7B 转换实验中，打包后处理的 Token 位置，含填充。 |
| **约 1.1B** | 同一次实验中，扣除填充后的实际 Token 消耗。论文以此报告额外转换预算。 |

可以对照[数据加载代码](https://github.com/xyangzhou/SC-dLLM/blob/master/sc_dllm/data.py)中的 `input_ids`、`labels`、`segment_ids` 和 `nonpad`。**非填充 Token 也不等于直接计算损失的位置数**：论文说明，提示词和填充位置的标签不参与重建损失。

### 五、预训练结束后，SFT 和 RL 分别换成了什么数据？ {#posttraining-data}

预训练时主要读代码和文本；SFT 需要「要求与示范答案」；代码 RL 则可以给模型一道题，让它自己写程序，再用单元测试检查。下面只区分数据来源，具体训练方法留到[第三章](./coding-03-posttraining.md)。

| 工作 | SFT | RL |
| --- | --- | --- |
| DiffuCoder | OpenCoder 的 43.6 万条指令样本 | 筛出约 2.1 万道带可验证测试的困难题，关注低平均通过率和较高的通过率差异。 |
| Dream-Coder | [Ling-Coder-SFT](https://huggingface.co/datasets/inclusionAI/Ling-Coder-SFT) 中经规则筛选的 500 万条代码指令样本 | 从 KodCode-V1、DeepCoder-Preview 和 Guru-RL-92k 筛出约 1.7 万道题。 |
| Stable-DiffCoder | 复用原始 Seed-Coder SFT 数据 | 该版本未额外做 RL。 |

[Dream-Coder §4.2](https://arxiv.org/pdf/2509.01142#page=4) 的筛选过程很直观：先保留至少有 5 个单元测试的题，做语义去重，再让 Qwen2.5-Coder 7B Instruct 每题尝试 8 次，把 8 次全对的题去掉。三个步骤分别关心测试是否充分、题目是否重复、题目是否太简单。

注意一个复现细节：[DiffuCoder 论文](https://arxiv.org/pdf/2506.20639#page=24)写的是 `Acecoder-87K`，而 [Apple 公开处理脚本](https://github.com/apple-aiml-research/ml-diffucoder/blob/main/recipes/process_data.py)默认读取 `TIGER-Lab/AceCode-89K`。两个名字不同，不能假定直接运行默认脚本就能恢复论文中的同一批样本。

### 六、哪些数据能直接拿来用？ {#data-resources}

| 入口 | 最先要核对的事 |
| --- | --- |
| [RefineCode 元数据](https://huggingface.co/datasets/OpenCoder-LLM/RefineCode-code-corpus-meta) · [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | 索引不是源代码。DiffuCoder 另建了本地索引来取回原始文件。 |
| [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | 数据卡提供 Software Heritage 标识符和取回文件的示例，下载表格不等于已下载源码。 |
| [OpenCoder 退火语料](https://huggingface.co/datasets/OpenCoder-LLM/opc-annealing-corpus) · [代码网页](https://huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-code-corpus) · [数学网页](https://huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-math-corpus) | 分开看数据阶段与类别，代码相关网页在 DiffuCoder 的表里归为文本。 |
| [Dolmino](https://huggingface.co/datasets/allenai/dolmino-mix-1124) · [DCLM-Baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | 原始数据集不等于 Dream-Coder 过滤、混合后的训练集。 |
| [SC-dLLM-Train](https://huggingface.co/datasets/xyangzhou/SC-dLLM-Train) · [训练代码](https://github.com/xyangzhou/SC-dLLM) | 公开的是已分词样本，适合对照原模型的分词和打包流程。 |

**回到 SVG。** 如果已有能读图、能写 SVG 的 AR 模型，首先要区分：它还没学会几何、布局和引用关系，还是已经能画对，只需要改变生成顺序？前者更接近代码能力训练，后者更接近模型转换。四篇工作的预算不能直接回答 SVG 要准备多少数据，但能帮我们先选对要比较的训练阶段。

下一节 **2.2 Tokenizer & Representation**：一份程序怎样拆成 Token？这种拆法会怎样影响 SVG 序列的长度？
