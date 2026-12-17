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
| [2.2 Tokenizer & Representation](#tokenizer) | 代码怎么切成 Token？从 AR 转成扩散模型，要换分词器吗？ | Seed-Coder、Stable-DiffCoder、Qwen2.5-Coder |
| [2.3 Architecture](#architecture) | Full Diffusion 还是 Block Diffusion？怎样利用程序组件之间的依赖？ | Stable-DiffCoder、SDDC |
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

## 2.2 Tokenizer & Representation：模型读到的代码长什么样？ {#tokenizer}

先看一个很短的 Python 函数：

```python
def add(a, b):
    return a + b
```

人读这段代码，会认出函数名 `add`、参数 `a` 和 `b`，以及一条 `return` 语句。模型拿到的切分却不完全按这些语法边界来。比如，左括号和第一个参数 `a` 可以合成一个 Token，四个缩进空格也不一定归在一起。

### 一、同一段代码，为什么一个模型读到 12 个 Token，另一个只读到 11 个？

下面是用公开 `tokenizer.json` 对上面两行代码分词的结果。每对方括号表示一个 Token，`·` 代表一个普通空格，`↵` 代表换行。这些符号只是为了让空白可见。

```text:no-line-numbers
Stable-DiffCoder   [def][·add][(a][,][·b][):][↵]
                   [···][·return][·a][·+][·b]

Qwen2.5-Coder      [def][·add][(a][,][·b][):↵]
                   [···][·return][·a][·+][·b]
```

先看第一行末尾。Stable-DiffCoder 把 `):` 和换行分开，Qwen2.5-Coder 把它们合成了一个 Token。**两个模型相差的那一个位置，就在换行这里。** 再看第二行，前三个空格单独成一组，第四个空格和 `return` 在一起。缩进没有丢，只是边界和人读代码时不同。

| 公开分词器 | 这段函数的 Token 数 | 第一行末尾 | `def` 的 ID |
| --- | ---: | --- | ---: |
| [Seed-Coder-8B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct/blob/1c5af72afa21c22c9272a0b60a3a404195e88fcd/tokenizer.json) | 12 | `[):][↵]` | 3185 |
| [Stable-DiffCoder-8B-Instruct](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct/blob/10cdaf9b486f1cf0273ad968459dbe2d21a1482a/tokenizer.json) | 12 | `[):][↵]` | 3185 |
| [Qwen2.5-Coder-7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B/blob/0396a76181e127dfc13e5c5ec48a8cee09938b02/tokenizer.json) | 11 | `[):↵]` | 750 |

这是单个例子的分词结果，不是论文跑分。输入只含两行之间的一个换行、第二行开头的四个空格，末尾没有换行；不套聊天模板，不额外添加特殊 Token。仅凭这一个例子不能判断哪套分词器对整个代码库更省 Token。

### 二、先切片段，再查编号，最后取向量

把 Stable-DiffCoder 读入这段代码的过程拆开。为了看清每一步，只展示开头三个位置。

```text:no-line-numbers
源代码开头          def add(a
                      ↓ 分词
Token 片段         [def]    [·add]    [(a]
                      ↓ 查词表
Token ID            3185     1731     11827
                      ↓ 查 Embedding 表
输入向量           E[3185]  E[1731]  E[11827]
```

- **Tokenizer（分词器）**：决定怎样切分，并把片段编码成 ID。上面几套分词器使用 BPE：先按预切分规则划出范围，再在范围内按学到的合并顺序组合相邻片段。它不需要先把 Python 解析成语法树。
- **Vocabulary（词表）**：记录片段与 ID 的对应关系。`def` 在两套词表里可以分别是 `3185` 和 `750`，编号大小不表示词义或重要性。
- **Embedding（嵌入）**：用 ID 作为行号，从模型的参数表里取出一个向量。Transformer 处理的是这些向量，不是直接对整数编号做运算。

为什么要区分这三步？假如模型原来用第 3185 行表示 `def`，现在让它读另一套词表里的 `750`，直接沿用旧表就会查到错误的那一行。**复用预训练权重时，片段与编号的对应关系很重要。**

### 三、从 AR 转成 dLLM，需要重新训练 Tokenizer 吗？ {#tokenizer-reuse}

**通常不用。** 在这里核对的五个从 AR 模型转换而来的 dLLM 中，沿用原有的基础词表和切分规则是共同做法。这个判断针对已有 AR 权重的转换，不是说所有 dLLM 都必须这样设计。

**Tokenizer 决定代码被切成哪些片段，生成方式决定这些片段按什么顺序确定。** 同一份切分可以用于两种不同的学习任务：

```text:no-line-numbers
                 源代码
                   ↓
               Tokenizer
                   ↓
               Token IDs
                   │
        ┌──────────┴──────────┐
        ↓                     ↓
       AR               Masked dLLM
  读前缀，预测下一个词     遮住部分位置，恢复原词
```

仍然看上面函数的开头。假设要学习 `·add` 这个 Token：

```text:no-line-numbers
原始切分          [def] [·add]  [(a] [,] [·b] [):] [↵]

AR                [def] → 预测下一个 Token [·add]

Masked dLLM       [def] [MASK]  [(a] [,] [·b] [):] [↵]
                           ↑
                     恢复原来的 [·add]
```

这里遮掉的是整个 `·add`，包括前面的一个空格。`[MASK]` 是示意记号，实际传入的是模型定义的特殊 Token ID。它不是把源代码里某几个字符删掉，再对剩余文本重新分词。

**对照字节的两个公开检查点。** 上表中的 Seed-Coder 与 Stable-DiffCoder 不仅对这个函数切分相同，公开配置中的预切分规则和 BPE 合并表也相同。比较 `model.vocab`，两份词表都含 155,121 项，差异在 ID `5`：原先预留的占位符在扩散模型中改为 `<[MASK_TOKEN]>`。普通代码片段仍沿用原来的编号。

**五个模型分别沿用了什么？**

| dLLM | AR 起点 | 公开材料能确认的分词策略 |
| --- | --- | --- |
| [DiffuCoder 7B Base](https://huggingface.co/apple/DiffuCoder-7B-Base/tree/main) | Qwen2.5-Coder-7B | 基础词表和 BPE 合并规则一致，配置了 `<\|mask\|>`。 |
| [Dream-Coder 7B Base](https://huggingface.co/Dream-org/Dream-Coder-v0-Base-7B/tree/main) | Qwen2.5-Coder-7B | 同样沿用基础词表和 BPE 合并规则，配置了 `<\|mask\|>`。 |
| [Stable-DiffCoder](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct/tree/main) | Seed-Coder | 保留普通代码片段的编号和 BPE 规则，启用预留的 ID `5`。 |
| [SC-dLLM，附录 A.1](https://arxiv.org/pdf/2612.16310#page=17) | Qwen2.5-Instruct | 作者明确说明继承 AR 分词器，并注册专用的 Mask Token。 |
| [DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it/tree/cd40195554d3cfcb56f34b9adfb66efc790ed5b6) | [Gemma 4 26B-A4B-IT](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | 两个检查点的 `tokenizer.json` 文件相同，但 `tokenizer_config.json` 不同。它采用 [Uniform Diffusion](./survey.md#generative-paradigm)，从随机 Token 开始去噪。 |

**为什么优先复用？** 不妨再看 `def`。输入端，Embedding 按 ID 查向量；输出端，LM Head 按 ID 给每个候选片段打分。如果把 `def` 从 `3185` 改成 `750`，只换分词器而不调整模型，读入和输出时都可能对不上。沿用原编号，就能直接复用这两端已有的权重，降低转换成本，也少了一个比较 AR 与扩散训练时的干扰变量。

**常用不等于最优。** 复用分词器说明转换模型时可以不换词表。专门为并行去噪设计的分词器能否带来更好的效果，仍然是开放问题。

### 四、Token 边界和程序结构有什么关系？

回到开头的 `[(a]`。对分词器来说，这是一个位置；对 Python 来说，`(` 是标点，`a` 是参数名。如果我们想只遮住参数名，按 Token 直接遮盖，左括号也会一起消失。反过来，一个数值也可能占多个位置：上面三个分词器都会把单独的 `120` 切成 `[1][2][0]`。

所以要分清三个尺度：**Tokenizer 切出的片段、编程语言里的语法单元、扩散模型每轮处理的 Block**。换成扩散训练不必先换词表；但如果要按程序结构设计遮盖或并行生成，就要知道语法单元和 Token 位置怎样对应。

<details>
<summary>复现开头的分词结果：只读 tokenizer.json，不加载模型权重</summary>

下面用 Hugging Face `tokenizers` 0.21.4。`encode` 输出原始 Token 字符串和 ID；这些分词器用 `Ġ` 表示空格，用 `Ċ` 表示换行。替换显示符号只为方便阅读。

```python
from tokenizers import Tokenizer
from urllib.request import urlopen

models = {
    'ByteDance-Seed/Seed-Coder-8B-Instruct': '1c5af72afa21c22c9272a0b60a3a404195e88fcd',
    'ByteDance-Seed/Stable-DiffCoder-8B-Instruct': '10cdaf9b486f1cf0273ad968459dbe2d21a1482a',
    'Qwen/Qwen2.5-Coder-7B': '0396a76181e127dfc13e5c5ec48a8cee09938b02',
}
code = 'def add(a, b):\n    return a + b'
for repo, rev in models.items():
    url = f'https://huggingface.co/{repo}/resolve/{rev}/tokenizer.json'
    with urlopen(url) as response:
        tokenizer = Tokenizer.from_str(response.read().decode())
    result = tokenizer.encode(code, add_special_tokens=False)
    pieces = [s.replace('Ġ', '·').replace('Ċ', '↵') for s in result.tokens]
    print(repo, len(result.ids), pieces, result.ids)
```

</details>

## 2.3 Architecture：写函数时，能不能先写第二行？ {#architecture}

### 一、先试着填一个空

假设我把一段 Python 代码的函数名擦掉，只给你看第一行。你会填什么？

```python
def ___(a, b):
```

`add`？`subtract`？只知道它接收两个参数，确实不好猜。现在我把第二行也给你看：

```python
def ___(a, b):
    return a + b
```

这次大概会填 `add`。第一行一个字都没变，**多出来的线索是第二行的 `+`**。

现在换成让模型从头写这两行。它能不能像你刚才一样，先看到 `+`，再回来取函数名？

- **普通 AR 续写**：写到 `def` 就得接着写函数名。它可以根据用户需求取名，但不能参考自己还没写出的第二行。
- **全序列扩散**：两行一起打草稿。它可以先把第二行的 `+` 填出来，下一轮再借这个线索填 `add`。注意是「可以」，不是「一定会」。
- **分块扩散**：每次只改一小段。假如函数名在第一段，`+` 在第三段，那第一段交稿时第三段还没写，函数名就用不上这条线索。

![Block Diffusion 论文图 1：逐词追加、整段填空、逐块填空三种生成顺序](./assets/block-diffusion-fig1.png)

*原图：[Block Diffusion，Figure 1](https://arxiv.org/pdf/2503.09573#page=2)。先忽略图里的勾和叉，只看每组文字从上到下是怎样出现的：逐词写、整段填、分段填。*

<details>
<summary>技术对照：Attention 和采样顺序分别决定什么？</summary>

能否读取某个位置，由 Attention Mask 决定。那个位置是否已经填入有用的内容，取决于采样顺序。要让 `+` 帮助预测 `add`，两件事都要满足。

先假设任务是从左到右续写，或从噪声生成整段代码，没有另外提供完整的函数体。下面只看生成函数名时的可见范围。`[M]` 表示尚未填好的位置，省略了部分分词细节。

```text:no-line-numbers
逐词 AR       def → 预测下一个词

全序列扩散    def [M](a, b): return a + b
                 ↑                    ↑
              要填的词           右边已经确定的线索

分块扩散      def [M](a, | b): return | a + b
              └ 当前块 ┘  └── 后面的块还没生成 ──┘
```

| 方式 | 猜函数名时能参考什么？ | 后面的内容能否影响前面？ |
| --- | --- | --- |
| 标准 AR 续写 | 本例只有 `def` | 不能。生成下一词时，后缀还不存在。 |
| 全序列扩散（Full Diffusion） | 整段当前草稿，包括已填好的函数体 | 能，但要等右侧内容成为可用线索。 |
| 分块扩散（Block Diffusion） | 已完成的历史和当前块里的草稿 | 同一块内能，尚未生成的后续块不能。 |

这里比较的是**普通续写与去噪生成**。如果任务本来就给出了右侧代码，AR 模型也能通过重新组织输入做中间填充（Infilling）。不能把「因果注意力」理解为「AR 做不了代码填空」。

</details>

### 二、既然整段一起写更自由，为什么还要分块？

假设函数名已经写成了 `add`，现在只想改第二行。**第一行明明没改，模型还要重新算它吗？**

全序列扩散里，第一行也会读第二行。第二行从空白变成 `return a + b`，模型对第一行的理解就可能变了。虽然屏幕上的 `add` 没变，模型内部为它算出的结果却可能已经过时。

分块扩散做了一个取舍：**写完的部分只供后面参考，不再回头改。** 这样写第二段时，第一段算好的结果可以存下来反复用。这就是 [KV Cache](./survey.md#bidirectional-transformer) 在这里能省掉的计算。代价也很具体：如果后面写出了 `+`，却发现前面取的名字不合适，这一轮就不能回头改名了。

那「一段」有多长？字节的 Stable-DiffCoder 在继续预训练时用的是 **4 个 Token 一块，不是 4 行代码**。沿用 [2.2 的实际分词](#tokenizer)，假设 `def` 恰好是块的起点，切出来是这样：

```text:no-line-numbers
块 1   「def add(a,」
块 2   「 b):」以及换行和部分缩进
块 3   「 return a + b」
```

第一块甚至没写完参数列表就结束了。模型按数量切，不知道你觉得哪里才算「一句写完了」。

<details>
<summary>看准确的 12 个 Token、注意力矩阵和 Stable-DiffCoder 源码</summary>

`·` 表示空格，`↵` 表示换行。

```text:no-line-numbers
块 1    [def]      [·add]   [(a]    [,]
块 2    [·b]       [):]     [↵]     [···]
块 3    [·return]  [·a]     [·+]    [·b]
```

这次把空位移到 `return` 后面。在第三块中，假设模型已经填出了 `+ b`，要恢复 `a`：

```text:no-line-numbers
已经定稿，可以读缓存             正在去噪，内部双向可见
块 1          块 2              块 3
[def … ,]  |  [·b … ···]  |   [·return] [M] [·+] [·b]
```

这时它既能读前两块里的参数名，也能看到同一块右边的 `+ b`。回到第一块猜 `add` 时，却读不到第三块的 `+`。**固定长度的块按 Token 数划分，不保证刚好是一个函数、一条语句，甚至一行代码。**

[Stable-DiffCoder §4.1](https://arxiv.org/pdf/2601.15892#page=9) 报告继续预训练时块长为 4，且在空位本身预测原词（no logit shift）。[官方推理代码](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct/blob/10cdaf9b486f1cf0273ad968459dbe2d21a1482a/modeling_stable_diffcoder.py#L29-L44)则告诉我们它怎样限制每个块能看到的内容。

**Block-causal Attention 怎样实现这种分工？**

先把一个块缩成一个格子。行是「谁在读」，列是「读谁」。`1` 表示允许，`0` 表示禁止。

```text:no-line-numbers
                  读块 1   读块 2   读块 3
块 1 的位置          1        0        0
块 2 的位置          1        1        0
块 3 的位置          1        1        1
```

只读第二行：块 2 的四个位置都能看块 1 和块 2，都不能看块 3。再把每个 `1` 展开成一个全是 `1` 的小方阵，同一块里的位置就都能互相看了。

```python
# 简化自 Stable-DiffCoder 的 _make_block_causal_mask
blocks = torch.tril(torch.ones(3, 3))  # 先规定块与块之间谁能看谁
within = torch.ones(4, 4)             # 一个块里，四个位置互相可见
visible = torch.kron(blocks, within)   # 把每个格子展开为 4×4，得到 12×12
```

`kron` 在这里做的事很简单：把 `1` 换成一个全 1 的小方阵，把 `0` 换成一个全 0 的小方阵。上面是可见性表，实际加到 Attention 分数上时，被禁止的位置会设为负无穷。

**为什么这样就能缓存？** 块 3 无论改多少次，块 1 和块 2 都看不见它，所以前两块的 K、V 不用重算。相反，块 3 里面一个位置变了，就可能影响同块的其他位置。[推理循环](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Instruct/blob/10cdaf9b486f1cf0273ad968459dbe2d21a1482a/modeling_stable_diffcoder.py#L180-L219) 每轮调用 `past_key_values.crop(block_start)`，保留历史，截掉当前草稿的临时缓存。

这里解释的是单条序列的推理可见范围。训练时若想同时给多块出填空题，还要保证历史是干净的、当前块看不到答案。可回看 [BD3-LM 的双副本训练图](./survey.md#block-diffusion-training)，不要把那张训练掩码和这里的推理掩码混为一谈。

</details>

<details>
<summary>论文如何比较不同块长？为什么不能说块长 4 最好？</summary>

先区分两件事：**允许读取某个位置，不代表那里一定有有用的信息。** 全序列随机遮盖可能连关键变量的赋值也一起遮掉。小块扩散虽然限制了右侧视野，却能把前面已经写好的变量定义当成完整条件。

| 设计 | 获得什么？ | 付出什么代价？ |
| --- | --- | --- |
| 全序列双向去噪 | 不同区域可以相互提供线索，填空顺序更自由。 | 一处修改可能影响整段表示，难以精确复用旧 KV。 |
| 固定长度分块扩散 | 历史保持不变，可以缓存，当前块内部仍能并行预测。 | 后写的函数体不能反过来修正已提交的函数名，块与块之间仍有串行等待。 |

[Stable-DiffCoder §3.1，Figure 2](https://arxiv.org/pdf/2601.15892#page=6) 比较了几种训练路线，并在块长 1、2、32 下测试。作者观察到，先用 AR 学习新知识、再适配双向扩散，在这组实验中总体表现更好。但没有经过双向适配就直接用大块解码时，纯 AR 路线也会吃亏。

因此看论文时要分别记录**训练时见过哪些上下文**和**推理时用多大的块**。Stable-DiffCoder 最终选择块长 4，不表示所有任务都以 4 为最优，也不表示每次前向都能确定四个词。

</details>

### 三、能不能干脆按函数分工，让几个函数同时写？

假设两个人一起写数独求解器。你负责解题，我负责检查某个数字填进去是否合法。我们没商量名字就开始写，最后把代码放在一起：

```python
# 你写的求解函数里，调用了 is_valid
if is_valid(board, row, col, num):
    ...

# 我写的检查函数，却叫 check
def check(board, row, col, num):
    ...
```

检查逻辑即使完全正确，程序也找不到你要调用的 `is_valid`。问题出在**两个人对同一个函数用了不同的名字**。

我们不必等一个人写完，另一个人才开工。只要开工前先说好：「我写的检查函数叫 `is_valid`，你在 `solve` 里就用这个名字。」现在我们可以同时写了。

[SDDC](https://arxiv.org/abs/2610.27600) 把这份事先写好的约定叫作 **Contract**。它让模型先列出各函数定义和引用的名字，再同时补全函数体。生成过程中，各函数还可以参考彼此的草稿。

![SDDC 原论文图 2：先规划数独求解器的三个函数，再为每个单元分配生成区域，联合去噪，最后组装程序](./assets/sddc-fig2.png)

*原图：Shao 等，[SDDC，Figure 2](https://arxiv.org/pdf/2610.27600#page=2)。沿 ① → ② → ③ → ④ 的顺序看，重点注意右下方三个区域之间的双向箭头。*

图里的 ① 是先商量好分工，② 是给每个函数留出写代码的地方，③ 是同时写、互相看，④ 是把结果拼成一个程序。

<details>
<summary>展开论文细节：约定里写了什么？允许互相看有多大帮助？</summary>

| 步骤 | 数独例子里实际做了什么？ |
| --- | --- |
| ① Contract | 先写出各单元的编号、角色、长度预算、定义的名字和需要引用的名字。 |
| ② Canvas | 每个函数获得自己的生成区域，开头固定一段说明，提醒模型「这块负责写谁」。预算是容量，不要求全部写满。 |
| ③ Coupled Decoding | 各区域同时去噪，既能看共同约定，也能读其他区域正在形成的实现。 |
| ④ Assembly | 去掉说明和填充位置，按约定顺序组装程序。 |

**既然已经约定了函数名，为什么还要让它们互相看？** 名字只解决一部分依赖。原图里，两个辅助函数都被放进了 `sudoku_solver` 内部；这种嵌套关系并没有在最初的约定中完全写死，生成时仍要协调。

**论文怎么验证「分工明确」和「允许交流」各有多重要？**

[SDDC Table 3](https://arxiv.org/pdf/2610.27600#page=7) 在 KodCode 的一个留出子集上比较了两个开关。**绑定**指用固定头部和按长度分配的填充等机制明确各区域的职责；**联合注意力**指允许不同区域在生成过程中互相读取。下表的错位率指某个区域写出的第一个定义本应属于另一个区域。

| 生成区域绑定职责 | 跨区域联合注意力 | pass@1 ↑ | 定义错位率 ↓ |
| :---: | :---: | ---: | ---: |
| 否 | 否 | 4.2% | 32.3% |
| 否 | 是 | 11.2% | 11.0% |
| 是 | 否 | 13.3% | 0.1% |
| 是 | 是 | 14.2% | 0.0% |

先对比第一和第三行：都不允许跨区域交流，仅把各区职责绑定好，错位率就从 **32.3% 降到 0.1%**。再看第三和第四行：职责已明确时，允许互相读取，pass@1 又提高了 **0.9 个百分点**。这个实验说明，在这组任务上，先分清每块该写哪个函数，比单纯让各块互相看更能减少写错位置的问题。

</details>

**回到开头的问题：函数名和函数体，谁先写？** 普通 AR 续写按文件顺序来；全序列扩散可以先填函数体，再回来取名；固定分块只能在当前块里自由选择先后。SDDC 则换了一个分工尺度：几个函数如果要一起写，就先把它们之间必须一致的名字约定好。

下一节 **2.4 Initialization & AR-to-dLLM**：已有 AR Coder 习惯了从左往右读，怎样让它适应新的注意力范围和去噪任务？
