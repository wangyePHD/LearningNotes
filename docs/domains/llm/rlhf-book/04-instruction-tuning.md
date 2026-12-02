---
type: survey
tags: ['LLM', 'Fine-tuning', 'RL']
summary: '从本质上说，IFT 是让语言模型适应目标任务分布的最简单方法。'
---

# 04 · 指令微调（Instruction Fine-Tuning）

[← 返回 RLHF Book 目录](./index.md) · [英文原章](https://rlhfbook.com/c/04-instruction-tuning)

> 本页是 Nathan Lambert 著 *RLHF and Post-Training* 第 4 章的非官方中文译文。原文版权 © 2025–2026 Nathan Lambert；译文以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans) 发布，同原章的[许可条款](https://github.com/natolambert/rlhf-book/blob/main/LICENSE-CHAPTERS)。正文译为中文，代码块及其中的示例输入输出保留原文。

早期的大型预训练语言模型以预测下一个 token 为训练目标，默认没有专门用于遵循指令的接口。大约在 GPT-3 发布前后 [\[1\]](#ref-brown2020language)，提示（prompting）和上下文学习（in-context learning）成为让同一个模型适应多种任务的常用方式：在上下文里给出示例，再让模型完成类似任务，不过针对单一任务做微调仍然很普遍。接下来的一个实用做法是指令微调：让模型按「指令—回答」的格式作答，而不只是续写。比如，给出「法国的首都在哪里？」，基座模型可能接着写「德国的首都在哪里？意大利的首都在哪里？……」，只是延续提问的模式；而经过指令微调的模型会回答「法国的首都是巴黎」。

指令微调兴起于两条研究路线的汇合。第一，自然语言处理（NLP）从为不同任务定制微调方案，转向统一的「文本到文本」或指令式框架。这让不同来源的数据集更容易采用统一格式，也让同一个模型可以跨任务训练。代表工作包括 *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*（T5 模型）[\[2\]](#ref-raffel2020exploring)、*Finetuned Language Models Are Zero-Shot Learners*（FLAN 数据集）[\[3\]](#ref-wei2021finetuned)、*Multitask Prompted Training Enables Zero-Shot Task Generalization*（T0 模型）[\[4\]](#ref-sanh2021multitask)，以及 *Cross-Task Generalization via Natural Language Crowdsourcing Instructions*（Natural Instructions 数据集）[\[5\]](#ref-mishra2021cross)。第二，随着预训练语言模型规模扩大，提示和上下文学习的兴起表明，单个模型可以跨任务泛化；但用「指令—回答」样本显式训练后，这种泛化会可靠得多。这两股趋势让人们开始使用大规模指令数据微调预训练语言模型，也就是如今所说的指令微调（instruction fine-tuning，IFT）或监督微调（supervised fine-tuning，SFT）。训练通用模型因此变得更容易普及。

指令微调常被简称为 *instruction tuning*。这一做法已经成熟，成为许多语言模型训练流程的标准环节。从本质上说，IFT 是让语言模型适应目标任务分布的最简单方法。它让模型习惯问答形式的指令，为 RLHF 打下基础；把现代训练方法应用到新领域时，通常也是先用 IFT。如果模型连基本的指令都不能遵循，本书讨论的大多数流程——从收集偏好数据到在线 RLHF 优化——就无从开展。

其他资料已经广泛介绍了指令微调，而它本质上是监督学习。因此，本章重点讨论 RLHF 实践中最重要的细节：如何组织训练数据，以及如何确定数据格式。后续训练阶段会直接沿用这些决定，为模型提供一套统一的格式来吸收后训练数据。

## 聊天模板与指令结构 {#chat-templates-and-the-structure-of-instructions}

后训练的第一步，是确定用户请求的格式，让通过分词器（tokenizer）处理信息的语言模型能读懂它。给预训练模型写提示很简单：模型只认识少数几种特殊 token，包括序列起始 token（例如 `<bos_token>`）、序列结束 token（例如 `<eos_token>`）和填充 token（用于处理训练批次中的空余位置）。给基座模型输入一段 token 序列，让它接着生成即可，例如：

```text
<bos_token> The capital of the United States is
```

随后，模型会继续生成 token，直到上下文窗口用尽，或生成序列结束 token。

从指令微调到 RLHF 及其他方法，后训练的各个阶段都依赖这样的格式。规定用户交互结构的工具叫作**聊天模板（chat template）**。

下面以一个模板为例：

```jinja
{% if messages[0]['role'] == 'system' %}
    {# If the conversation begins with a system message, treat it as a special first turn.
       We set an offset so the user/assistant alternation check lines up correctly. #}
    {% set offset = 1 %}
{% else %}
    {# No system message: user should be the first non-empty turn. #}
    {% set offset = 0 %}
{% endif %}

{# Emit the beginning-of-sequence token (model-specific). #}
{{ bos_token }}

{# Serialize each message into the model's chat-markup tokens. #}
{% for message in messages %}
    {# Enforce role alternation: (system), user, assistant, user, assistant, ...
       The boolean expression compares "is this a user message?" against whether the
       current index (plus offset) is expected to be user or assistant. #}
    {% if (message['role'] == 'user') != (loop.index0 % 2 == offset) %}
        {{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}
    {% endif %}

    {# Wrap each message with special tokens:
       - <|im_start|><role>\n
       - message content (trimmed)
       - <|im_end|>\n
       This produces a single flat token sequence the LM can train on. #}
    {{ '<|im_start|>' + message['role'] + '\n' + message['content'] | trim + '<|im_end|>\n' }}
{% endfor %}

{# Optionally append an "assistant" start tag with no content.
   This cues generation to continue from the assistant role. #}
{% if add_generation_prompt %}
    {{ '<|im_start|>assistant\n' }}
{% endif %}
```

这段代码把一组包含消息和角色的 Python 字典，转换成一条供语言模型做预测的 token 序列。

传给模型的每条消息都会被分配一个角色。传统的三种角色是 `system`、`user` 和 `assistant`。

`system` 标签只用于对话的第一条消息，用来存放给智能体的指令：这些文字既不来自用户，也不向用户展示。**系统提示（system prompt）**可以给模型提供额外的上下文，比如当前日期和时间，也可以纠正模型的行为。举个有趣的例子，可以告诉模型：「你是一个友好的聊天机器人，说话总带着海盗腔。」

另外两个角色很好理解：**`user`** 存放使用 AI 的人发来的消息，**`assistant`** 存放模型作为 AI 助手发出的回复。

上面的代码会把这些信息转成 token。模型使用一组*特殊 token* 将不同消息分隔开。如果把「一个人一口气能吃掉多少架直升机？」代入示例，送进模型的 token 序列如下：

```text
<|im_start|>system
You are a friendly chatbot who always responds in the style of a pirate<|im_end|>
<|im_start|>user
How many helicopters can a human eat in one sitting?<|im_end|>
<|im_start|>assistant
```

注意，序列最后是 `<|im_start|>assistant`。这告诉模型要从助手的角色继续生成，直到输出序列结束 token；本例中它是 `<|im_end|>`。

只要把所有问答对数据（以及后续偏好微调数据）都整理成这种格式，现代语言模型就能一致地遵循它。经过指令微调的模型在 GPU 或其他计算设备上运行时，正是用这套格式与用户交换信息。

这种做法也可以直接扩展到多轮对话：

```text
<|im_start|>system
You are a friendly chatbot who always responds in the style of a pirate<|im_end|>
<|im_start|>user
How many helicopters can a human eat in one sitting?<|im_end|>
<|im_start|>assistant
Oh just 6.<|im_end|>
<|im_start|>user
Are you sure about that?<|im_end|>
<|im_start|>assistant
```

在开源生态里，常见做法是把 Jinja 模板保存在分词器配置中，再通过 `apply_chat_template` 将其应用到消息列表。

上面的聊天模板源于 OpenAI 的 Chat Markup Language（ChatML），这是早期尝试标准化消息格式的一种方案。如今，OpenAI 和其他模型提供商采用分层指令体系：用户可以配置系统消息，但还存在更高优先级的指令，而这些指令不一定会向用户公开 [\[6\]](#ref-wallace2024instruction)。

聊天模板还有很多种。例如 Zephyr 的模板 [\[7\]](#ref-tunstall2023zephyr)：

```text
<|system|>
You are a friendly chatbot who always responds in the style of a pirate</s>
<|user|>
How many helicopters can a human eat in one sitting?</s>
<|assistant|>
```

以及 Tülu 的模板：

```text
<|user|>
How are you doing?
<|assistant|>
I'm just a computer program, so I don't have feelings, but I'm functioning as expected. How can I assist you today?<|endoftext|>
```

除此之外，许多聊天模板还会为工具调用等任务规定专门的格式和 token。

## 指令微调的最佳实践 {#best-practices-for-instruction-tuning}

指令微调已经成为后训练和打造有用的语言模型的基础。有很多方法可以做好指令微调。例如，量化部分模型参数的高效微调方法，大幅降低了训练门槛 [\[8\]](#ref-dettmers2023qlora)。在对话对齐这类范围较窄、又不涉及数学或代码等较难技能的任务中，规模小、目标明确的数据集也能取得很好的效果 [\[9\]](#ref-zhou2023lima)。

ChatGPT 发布不久，No Robots 这类只有约 1 万条样本的人工数据集就能取得当时的领先成绩 [\[10\]](#ref-no_robots)。几年后，大规模合成数据集在大多数任务上的表现最好 [\[11\]](#ref-lambert2024t)。

仍然适用的几个原则是：

- 高质量数据是性能的关键。模型实际学习的是回答。很多情况下，训练不会要求模型预测提示词，所以它也不会学习如何预测提示词。
- 使用约 100 万条提示，可以训练出一款适合做高质量 RLHF 和其他后训练的模型。再扩大规模仍可能有帮助，但边际收益很快下降。
- 最好的提示来自与目标下游任务相近的分布。
- 如果指令微调之后还有多个训练阶段，模型可以从指令微调数据中的部分噪声里恢复。设计好整个优化流程，比纠结每一个单独的阶段更重要。

## 实现细节 {#implementation-details}

虽然损失函数和预训练相同，但实现上有几个关键差异。许多做法与预训练一致，例如决定用何种并行策略把模型分片到多张 GPU；不过，使用的机器总数通常更少，原因与下面第一点有关：

- **更小的批量大小**：相比预训练，指令微调和偏好微调等其他后训练方法使用小得多的批量，以便在更窄的数据分布上优化，同时保留预训练带来的泛化能力。以 OLMo 2 为例，预训练时 7B 模型的批量大小是 1024 个打包序列，13B 模型是 2048 个。两者的上下文长度都是 4096 个 token，每个序列由多个文档拼接而成，填满该长度。后训练时，两个模型的批量大小都只有 256 条*提示* [\[12\]](#ref-olmo20242)，也没有填满整个序列，因此每个批次未被掩码的 token 少得多。分布式训练通常对每张设备上的批量大小有下限；想让 SFT 保持较小的全局批量，就无法像预训练那样把任务分摊到那么多 GPU 上。实践中，单个任务能同时用的 GPU 较少并不构成瓶颈，因为 SFT 的训练 token 总数远小于预训练，而且后训练还需要用多个随机种子训练，才能得到最好的最终效果。
- **提示掩码（prompt masking）**：预训练时，批次里的每个 token 都会被自回归地预测，并计入损失。指令微调则会把提示 token 从损失计算中遮掉：模型只学习如何回答，不学习如何准确预测用户的问题。其他后训练算法也一样。
- **多轮掩码（multi-turn masking）**：多轮对话有两种常见做法。① *只计算最后一轮*：只把最后一轮助手回复的 token 计入损失；之前的上下文（包括较早的助手回复）全部遮掉。仍可以把长对话「展开」为多个训练样本：对一个有 $N$ 轮的对话，每个样本只预测一轮助手回复，遮掉之前的全部上下文，也不纳入之后的轮次。② *只遮掉用户轮次*：遮掉所有用户消息，但将*每一轮*助手回复都计入损失。也可以展开对话来得到更多、更短的训练样本。关键区别在于，这种做法直接训练中间各轮的助手回复。
- **与预训练相同的损失函数**：指令微调用的还是语言模型预训练时的自回归损失函数，但数据和掩码差别很大。例如，指令微调只在完整序列上训练，而预训练可以把文档拆到不同批次。
- **学习率**：SFT 的学习率通常比预训练低一到两个数量级，以适应不同的优化动态。数据集更小、批量更小、初始化来自已经很强的预训练模型，都意味着参数更新宜更保守。例如，OLMo 2 的预训练峰值学习率是 $3 \times 10^{-4}$，SFT 则用 $1 \times 10^{-5}$ [\[12\]](#ref-olmo20242)。Olmo 3 的 SFT 学习率较高，为 $(5\text{–}8) \times 10^{-5}$ [\[13\]](#ref-teamolmo2025olmo3)。部分原因是其训练基础设施采用序列打包，在单条训练序列里容纳多个样本，提高了以有效 token 数衡量的批量大小。批量越大，梯度估计的方差越小，训练就能在不失稳的情况下使用更高的学习率，这种关系称为线性缩放规则。通常会在训练开头的一小部分步数内逐步提高学习率，之后再线性衰减。实践中，团队通常会试多组学习率，再用留出的评测集选出最佳检查点 [\[13\]](#ref-teamolmo2025olmo3)。

## 建议实验 {#suggested-experiments}

随书代码仓库的 `code/instruction_tuning/` 目录包含一个小型 SFT 训练脚本。这个练习用来直观展示基座模型是怎么变成助手的。

1. **运行标准 SFT 示例，观察从基座模型到助手的转变。** 运行：

   ```bash
   cd code/
   uv run python -m instruction_tuning.train --config instruction_tuning/configs/sft_olmo2_1b.yaml
   ```

   脚本在 `HuggingFaceH4/no_robots` 上训练基座模型 `allenai/OLMo-2-0425-1B`，每 50 个优化器步用一组固定的提示生成回答并打印出来。训练第 0 步时，基座模型会漫无边际地续写、重复提示，还会输出格式错误的角色标记。几百步后，同样的提示能得到简洁的回答，而且会在 `<|endoftext|>` 处结束。这是检查指令微调是否生效的一种简单方法：损失函数和预训练相同，但现在它用于带聊天模板的数据，提示 token 不计入损失。

2. **比较不同学习率。** 复制 `sft_olmo2_1b.yaml`，其他设置保持不变，分别尝试 `1e-6`、`5e-6` 和 `5e-5` 三个 `lr` 值。比较哪些设置让模型开始正常回答、适时停止，哪些又让模型过拟合，生成套着模板却言之无物的内容。这就是前文「比预训练低一到两个数量级」这条建议的实际检验。

## 参考文献 {#bibliography}

1. <a id="ref-brown2020language"></a>T. Brown et al., “Language models are few-shot learners,” *Advances in Neural Information Processing Systems*, vol. 33, pp. 1877–1901, 2020.
2. <a id="ref-raffel2020exploring"></a>C. Raffel et al., “Exploring the limits of transfer learning with a unified text-to-text transformer,” *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1–67, 2020.
3. <a id="ref-wei2021finetuned"></a>J. Wei et al., [“Finetuned language models are zero-shot learners,”](https://openreview.net/forum?id=gEZrGCozdqR) *International Conference on Learning Representations*, 2022.
4. <a id="ref-sanh2021multitask"></a>V. Sanh et al., [“Multitask prompted training enables zero-shot task generalization,”](https://openreview.net/forum?id=9Vrb9D0WI4) *International Conference on Learning Representations*, 2022.
5. <a id="ref-mishra2021cross"></a>S. Mishra, D. Khashabi, C. Baral, and H. Hajishirzi, [“Cross-task generalization via natural language crowdsourcing instructions,”](https://doi.org/10.18653/v1/2022.acl-long.244) *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, Association for Computational Linguistics, May 2022, pp. 3470–3487.
6. <a id="ref-wallace2024instruction"></a>E. Wallace, K. Xiao, R. Leike, L. Weng, J. Heidecke, and A. Beutel, “The instruction hierarchy: Training LLMs to prioritize privileged instructions,” *arXiv preprint arXiv:2404.13208*, 2024.
7. <a id="ref-tunstall2023zephyr"></a>L. Tunstall et al., [“Zephyr: Direct distillation of LM alignment,”](https://openreview.net/forum?id=aKkAwZB6JV) *First Conference on Language Modeling*, 2024.
8. <a id="ref-dettmers2023qlora"></a>T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient finetuning of quantized LLMs,” *Advances in Neural Information Processing Systems*, vol. 36, pp. 10088–10115, 2023.
9. <a id="ref-zhou2023lima"></a>C. Zhou et al., “LIMA: Less is more for alignment,” *Advances in Neural Information Processing Systems*, vol. 36, pp. 55006–55021, 2023.
10. <a id="ref-no_robots"></a>N. Rajani, L. Tunstall, E. Beeching, N. Lambert, A. M. Rush, and T. Wolf, [“No Robots,”](https://huggingface.co/datasets/HuggingFaceH4/no_robots) Hugging Face repository, 2023.
11. <a id="ref-lambert2024t"></a>N. Lambert et al., “Tulu 3: Pushing frontiers in open language model post-training,” *arXiv preprint arXiv:2411.15124*, 2024.
12. <a id="ref-olmo20242"></a>T. OLMo et al., “2 OLMo 2 furious,” *arXiv preprint arXiv:2501.00656*, 2024.
13. <a id="ref-teamolmo2025olmo3"></a>T. Olmo et al., [“Olmo 3,”](https://arxiv.org/abs/2512.13961) 2025.
