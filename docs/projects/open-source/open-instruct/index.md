# Open Instruct · Nathan Lambert

[开源项目学习](../) / **LLM 后训练** · [AI2 官方仓库](https://github.com/allenai/open-instruct) · [学习版本 `3aa5cf9`](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e)

通过 Open Instruct 掌握 LLM 的后训练技巧和流程。沿着 **Base → SFT → DPO → RLVR** 读源码，再对照 OLMo 3 的 Instruct、Think 和 RL-Zero 三条路线。

**配套阅读 · Nathan Lambert**　[RLHF Book 精读](/domains/llm/rlhf-book/) · [Cornell 讲义：开放语言模型的后训练](/domains/llm/nathan-lambert-cornell-post-training)

::: tip 从哪里开始？
第一轮先看 **01–04**：对照 TÜLU 3 和 OLMo 3 的配方，找到训练入口，了解评测基线，再比较 SFT、DPO、RLVR 的数据。下表链接指向对应版本的源码或文档，不代表已完成实验。
:::

## 01–03 · 后训练全局认知 {#overview}

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 01 · 后训练全流程 | [1.1 为什么需要后训练？](./01-01-pretraining-to-post-training.md) 模型更常答对，是否意味着它能解更多题？ | [TÜLU 3 配方](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/tulu3.md) · [OLMo 3 路线对照](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3/README.md) |
| 02 · 仓库架构 | 从启动脚本到训练入口，哪些参数给集群调度，哪些给训练程序？ | [scripts/train](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train) · [mason.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/mason.py) |
| 03 · 模型评测 | 如何建立 Base 基线，比较每个阶段的能力变化？ | [评测说明](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/README.md) · [OLMES](https://github.com/allenai/olmes) |

## 04–08 · 数据工程 {#data}

`原始样本 → Messages → Chat Template → Tokenization → Input IDs / Mask / Labels → Training Batch`

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 04 · 数据格式 | 同一个问题用于 SFT、DPO、RLVR 时，分别需要提供什么字段？ | [Dolci SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) · [DPO](https://huggingface.co/datasets/allenai/Dolci-Instruct-DPO) · [RL](https://huggingface.co/datasets/allenai/Dolci-Instruct-RL) |
| 05 · 数据配比 | 不同来源、不同能力的数据如何混合？ | [mix_data.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/mix_data.py) · [dataset_processor.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dataset_processor.py) |
| 06 · Chat Template | 多轮对话如何变成模型输入的字符串？ | [dataset_transformation.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dataset_transformation.py#L692) |
| 07 · Tokenization 与 Mask | 多轮回答中哪些 Token 计算 Loss？只训练最后一轮时有什么变化？ | [SFT Tokenization](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dataset_transformation.py#L1924-L1959) |
| 08 · 数据质量 | 如何过滤低质量样本，检查训练集和评测集的重叠？ | [过滤脚本](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/data/filtering_and_updates) · [去污染](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/decontamination) |

## 09–13 · 监督微调 {#sft}

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 09 · SFT 训练循环 | 从取出一个 Batch 到更新权重，依次发生了什么？ | [finetune.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/finetune.py) |
| 10 · Loss | 按样本平均与按有效 Token 平均有什么区别？ | [sft_loss_utils.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/sft_loss_utils.py#L187) |
| 11 · 分布式训练 | DDP、ZeRO、FSDP 如何分配参数、梯度和优化器状态？ | [DeepSpeed 配置](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/configs/ds_configs) · [OLMo-core 分片](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/algorithms/olmo_core_sharding.md) |
| 12 · 训练效率 | Packing、激活重计算和序列并行分别解决什么瓶颈？ | [padding_free_collator.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/padding_free_collator.py) · [olmo_core_finetune.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/olmo_core_finetune.py) |
| 13 · SFT 配方 | 从多机缩到单机八卡，Batch Size、梯度累积和序列长度怎么调？ | [OLMo 3 7B 单机脚本](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/debug/oc_sft_olmo3_7b_1node.sh) |

## 14–18 · 偏好学习 {#preference}

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 14 · 偏好数据 | Chosen 和 Rejected 如何构建？ | [preferences](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/data/preferences) |
| 15 · Reward Modeling | 如何用一对回答训练打分模型？ | [reward_modeling.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/reward_modeling.py) |
| 16 · DPO | 如何不单独训练奖励模型就进行偏好优化？参考模型的概率如何缓存？ | [dpo.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dpo.py) · [缓存与损失](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dpo_utils.py#L407) |
| 17 · DPO 变体 | DPO-Norm、SimPO、WPO 在长度归一化、参考模型和样本权重上有何不同？ | [compute_loss](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/dpo_utils.py#L647) |
| 18 · 拒绝采样 | 如何从模型生成的候选回答中筛选训练数据？ | [rejection_sampling](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/rejection_sampling) |

## 19–24 · 强化学习 {#rl}

`Prompt → Group Sampling → Reward → Advantage → Policy Loss → Backward → Weight Update`

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 19 · RLVR 流程 | 在线强化学习比离线监督学习多了哪些环节？ | [run_training](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/grpo_fast.py#L1792) |
| 20 · Rollout | 如何对同一个 Prompt 采样多条回答？ | [vllm_utils.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/vllm_utils.py) |
| 21 · Reward Design | 数学、代码和指令遵循任务分别如何验证答案？ | [ground_truth_utils.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/ground_truth_utils.py#L216) |
| 22 · Advantage | 组内奖励只减均值和再除以标准差，有什么区别？ | [compute_group_advantages](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/data_loader.py#L1189-L1200) |
| 23 · GRPO Loss | 新旧策略的概率比、裁剪和 KL 如何影响梯度？ | [grpo_utils.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/grpo_utils.py#L510-L573) |
| 24 · 策略损失变体 | DAPO 风格的损失与 CISPO 分别在哪里做裁剪？ | [compute_grpo_loss](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/grpo_utils.py#L539-L573) |

## 25–27 · RL 训练效率 {#efficiency}

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 25 · 采样效率 | 为什么一组回答全对或全错时可能没有相对学习信号？如何过滤和补采？ | [data_loader.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/data_loader.py#L817) |
| 26 · 异步 RL | 生成与训练如何并行？如何处理滞后的策略？ | [grpo_fast.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/grpo_fast.py#L1479) · [actor_manager.py](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/actor_manager.py) |
| 27 · 训推分配 | 八张卡按训练与生成分为 6+2、4+4、2+6，如何比较效率？ | [TÜLU 3.1 8B](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/tulu3/grpo_fast_8b_single_node.sh) · [Qwen2.5 3B](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/qwen/grpo_fast_3b_single_node.sh) |

[对照阅读：RL 训练效率专区](/domains/rl-aigc/efficiency/)

## 28–29 · 推理模型与 Agent {#advanced}

| 课次 | 带着问题读 | 入口 |
| --- | --- | --- |
| 28 · Reasoning 与 RL-Zero | 先做 Reasoning SFT 和从 Base 直接做 RL，训练起点与数据有何不同？ | [Think SFT](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3/7b_think_sft.sh) · [RL-Zero Math](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3/7b_rlzero_math.sh) |
| 29 · Agent RL | 工具返回值如何进入下一轮对话？如何汇总多步奖励？ | [Tool Training](https://github.com/allenai/open-instruct/blob/3aa5cf96060c54662434795138b8224d12b4c50e/docs/algorithms/tool_training.md) · [environments](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/open_instruct/environments) |

## 30 · 完整流程复现 {#practice}

在 **8 × H800** 上，以 Qwen3-0.6B 调试流程，Qwen3-4B-Base 做算法消融，OLMo 3 7B 做完整后训练。保留每一阶段的模型，用一致的评测协议对照 Base、SFT、DPO 和 RLVR 的结果。

[对照 OLMo 3 各阶段训练脚本与实验记录](https://github.com/allenai/open-instruct/tree/3aa5cf96060c54662434795138b8224d12b4c50e/scripts/train/olmo3)
