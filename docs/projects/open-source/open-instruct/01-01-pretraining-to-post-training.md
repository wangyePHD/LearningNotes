---
type: project
tags: ['LLM', 'Fine-tuning', 'DPO', 'RL', 'GRPO']
status: reading
summary: '一个预训练好的 LLM，究竟是如何一步步变成我们日常使用的智能助手和推理模型的？'
models: ['TÜLU 3', 'TÜLU 3.1', 'OLMo 3']
---

# 1.1 为什么需要后训练？

[Open Instruct · Nathan Lambert](./) / [01 · 后训练全流程](./#overview)

**一道题采样 128 次能答对一次，和只给一次机会就能答对，是两种不同的要求。** 预训练让模型学习文本分布，但没有直接要求它在给定用户指令和生成预算下，稳定地给出符合要求的答案。后训练要改变的是条件分布 $\pi_\theta(y\mid x)$。至于改变之后模型能否解决原先不会的题，需要单独检验。

## 同一个模型，三种训练信号

| 阶段 | 一条训练数据提供什么 | 模型从什么信号学习 |
| --- | --- | --- |
| SFT | 指令 $x$ 和示范回答 $y^*$ | 提高示范回答中受监督 Token 的条件概率 |
| 离线 DPO | 同一指令下的偏好对 $(y_w,y_l)$ | 相对参考模型，扩大优选回答与落选回答的对数概率差 |
| 在线 RLVR | 问题和可验证的答案或约束 | 当前策略自己采样，验证器给分，用奖励更新策略 |

SFT 和离线 DPO 训练前已经有了回答。到了在线 RLVR，**模型当前能生成什么，决定了这一轮有哪些回答可供学习**。这也是为什么读 RL 配方时，第一件事是查它从哪个 checkpoint 开始。

## 顺着 `model_name_or_path` 读 TÜLU 3 8B

先看 [TÜLU 3 复现文档](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/tulu3.md)。把每个阶段的输入权重、数据和训练参数放在一起，就能看出上一阶段留下了什么，下一阶段又改变了什么。

| 阶段与原始命令 | 输入权重 → 产物 | 对应公开数据集规模 | 配方中值得注意的参数 |
| --- | --- | --- | --- |
| [SFT](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/tulu3.md#L8-L54) | Llama-3.1-8B → TÜLU 3 8B SFT | [939,343 条示范](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | 学习率 `5e-6`，2 epochs，序列上限 4096 |
| [DPO](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/tulu3.md#L126-L162) | SFT → TÜLU 3 8B DPO | [272,898 对偏好](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture) | 学习率 `5e-7`，1 epoch，序列上限 2048，`dpo_norm`，`β=5` |
| [RLVR · PPO](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/tulu3.md#L306-L347) | DPO → TÜLU 3 8B | [29,946 条可验证任务](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints) | 学习率 `3e-7`，回答上限 2048，温度 `1.0`，`total_episodes=10000000` |

### 为什么最后一阶段只有约 3 万条数据，却配置了 1,000 万个 episode？

表中前两行数的是已有的示范和偏好对，第三行数的是**可反复采样的问题**。同一道题可以生成多条回答，策略更新后又可以重新采样。因此，数据集行数、生成回答数和参数更新次数不能互换。`total_episodes` 是命令设置的预算，也不能直接当作已完成的训练量。

对照后来的 [TÜLU 3.1 8B 单机 GRPO Fast 脚本](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/tulu3/grpo_fast_8b_single_node.sh#L10-L39)，这个区别更直观：

```bash
--model_name_or_path allenai/Llama-3.1-Tulu-3-8B-DPO
--num_unique_prompts_rollout 64
--num_samples_per_prompt_rollout 16
--num_learners_per_node 6
--vllm_num_engines 2
--vllm_tensor_parallel_size 1
```

每轮选 **64 道题，每题生成 16 条回答，共 1,024 条候选**。八张卡里，6 张做策略训练，2 张做生成。这里的 1,024 是过滤前的候选数，不能直接读成一次梯度更新的有效样本数。

### 指定了 Reward Model，为什么仍然叫 RLVR？

TÜLU 3 的历史 PPO 命令里同时出现了三个参数：

```bash
--reward_model_path allenai/Llama-3.1-Tulu-3-8B-RM
--reward_model_multiplier 0.0
--apply_verifiable_reward true
```

只看第一行容易误判奖励来源。**这份配方把学习型奖励模型的分数乘以 0，同时打开可验证奖励。** 是否配置了模型路径，与它的分数是否参与策略优化，是两个问题。

同理，RLVR 说明奖励如何获得，PPO、GRPO 说明策略如何更新。原始 TÜLU 3 的 PPO 入口已经移除；仓库里的 TÜLU 3.1 单机脚本换用了 `grpo_fast.py`。两者都从 TÜLU 3 8B DPO 权重出发，并非先跑完 PPO 再接 GRPO。

### SFT 和 DPO 是必经阶段吗？

看 OLMo 3 的两个 RL 入口就能回答：[7B Think RL](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3/7b_think_rl.sh#L28-L37) 加载 `Olmo-3-7B-Think-DPO`，而 [7B RL-Zero Math](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3/7b_rlzero_math.sh#L8) 直接加载 `Olmo-3-1025-7B`。**路线可以跳过 SFT 和 DPO；这两个脚本本身不能证明跳过之后效果更好。**

## 后训练让模型更常答对，还是能解更多题？

下面是同一数学测试集上的**假设数据**，不是 TÜLU 3 的论文结果，也不是本地实验。Pass@1 看单次采样的成功率；Pass@128 看采样 128 次至少成功一次的概率。

| 模型 | Pass@1 | Pass@128 |
| --- | ---: | ---: |
| Base | 20% | 85% |
| SFT | 45% | 87% |
| RL | 70% | 86% |

**从 SFT 到 RL，单次成功率提高了 25 个百分点，128 次采样的覆盖率却从 87% 变成了 86%。** 如果用户只拿到一次回答，提升很明确。如果关心给足采样预算后能多解多少题，这两个总分没有显示出覆盖率提升，也不足以证明推理能力退化。

要区分**能力激发**与**能力获得**，下一步应在相同评测协议下逐题对照：

| 对照结果 | 能支持什么判断 |
| --- | --- |
| SFT 和 RL 都能答对，但 RL 的正确样本比例更高 | 支持模型更稳定地调用已有能力 |
| SFT 的 128 次全错，RL 能答对 | 在当前预算下新增了可解题目；有限采样不能证明 SFT 的成功概率为零 |
| SFT 能答对，RL 的 128 次全错 | 在当前预算下丢失了部分覆盖，需要检查哪些题受到影响 |

**两个模型的 Pass@128 接近，不意味着它们解出的是同一批题。** 新增和丢失的题目可能互相抵消。这是读阶段性评测表时，比总分涨跌更值得追问的地方。
