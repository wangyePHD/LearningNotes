---
type: survey
tags: ['LLM', 'RL', 'Reward Model']
status: reading
summary: '把标准 RL 里“环境给分”的那个模块抠出来，换成一个从人类偏好数据里学出来的神经网络 $r_\theta(x, y)$。'
pageClass: book
---

# 05 · Reward Modeling

[← 返回 RLHF Book 目录](./index.md) · [英文原章](https://rlhfbook.com/c/05-reward-models)

就按第 5 章 [Reward Modeling](https://rlhfbook.com/c/05-reward-models) 的左侧目录逐站精讲——全章拆成 **6 站**（`5.1` → `5.2` → `5.3` → `5.4` → `5.5` → `5.6–5.8`），这一轮先彻底吃透第一站：**开篇定位 + 5.1 Training Reward Models（含 5.1.1 架构 & 5.1.2 实现）**。

---

## 一、开篇定位：奖励模型到底在替换什么？（Figure 1）

在经典强化学习（如 Atari、机器人控制）里，智能体每做一步，**环境**会按写死的规则吐出一个精确分数。但语言模型没有这样的规则环境——你写不出一段 Python 代码来精确判定“这封道歉信够不够真诚”。

**Reward Model（RM）干的就是这一件事：把标准 RL 里“环境给分”的那个模块抠出来，换成一个从人类偏好数据里学出来的神经网络 $r_\theta(x, y)$。**

它的独特之处在于：它不再是写死的外部黑盒，而是**我们自己可控、可训练的代理裁判**。训好之后，它不仅给在线 RL（PPO / GRPO）提供优化信号，还常用于推理期的 **Best-of-N 选优**以及**离线合成数据过滤**。

<figure class="reward-figure">

![RLHF 回路中，奖励模型为策略生成的回复打分，奖励与 KL 惩罚共同用于更新策略](./assets/reward-models/rlhf-overview.png)

<figcaption><a href="https://rlhfbook.com/c/05-reward-models#fig:rm-role-in-rlhf">Figure 1 · 奖励模型在 RLHF 中的角色</a>（Nathan Lambert，<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>）</figcaption>
</figure>

---

## 二、5.1 数学推导：Bradley-Terry 损失是怎么一步步推出来的？

### 1. 为什么要做“两两对比”，而不是直接让人打 1–100 分？

如果让 10 个标注员给同一段回答打百分制分数，有人手松打 85、有人手紧打 62，标尺根本拉不齐；但如果把两条回答 $y_c$（chosen，胜者）和 $y_r$（rejected，败者）并排摆在面前，问“哪条更好”，人类的一致性会高得多。

### 2. 三步推导出标准损失公式

RLHF 借用了统计学里用于体育比赛排名（如国际象棋 Elo）的 **Bradley-Terry（BT）模型**。它假设每个选手有一个正的“实力值” $p_i > 0$，选手 $i$ 击败选手 $j$ 的概率为：

$$
P(i \succ j) = \frac{p_i}{p_i + p_j}
$$

放到语言模型里，我们想让神经网络给回答打分 $r_\theta(x, y) \in (-\infty, +\infty)$，但神经网络输出可能是负数，不能直接当 $p_i$。于是做三步转换：

1. **取指数保证正数**：令实力值 $p = e^{r_\theta(x, y)}$（保证严格大于 0）。
2. **代入 BT 并分子分母同除 $e^{r_c}$**：记 $r_c = r_\theta(y_c \mid x)$、$r_r = r_\theta(y_r \mid x)$，立刻化成 Sigmoid 函数：

   $$
   P(y_c \succ y_r \mid x) = \frac{e^{r_c}}{e^{r_c} + e^{r_r}} = \frac{1}{1 + e^{-(r_c - r_r)}} = \sigma(r_c - r_r)
   $$

3. **极大似然取负对数**：让模型在偏好数据集上最大化“判对胜负”的对数概率，等价于最小化负对数似然（书里给出了两种完全等价的常见写法）：

   $$
   \mathcal{L}(\theta) = -\log \sigma(r_c - r_r) = \log\big(1 + e^{r_r - r_c}\big)
   $$

### 3. 必须吃透的 3 个数学性质（后面踩坑全跟这三条有关）

* **性质 A：平移不变性（没有绝对零点！）**

  把所有回答的分数同时加上 `100`，差值 $(r_c + 100) - (r_r + 100) = r_c - r_r$ 纹丝不动，Loss 完全一样。
  * **直觉后果**：BT 奖励模型打出的 `+2.5` 或 `-1.3` **本身没有任何绝对好坏的含义**，它不像考试 60 分及格，只在“同一道题下两条回答做减法”时有意义。这也是为什么后面进 RL 阶段常要对奖励做均值归一化（Score Centering）。

* **性质 B：梯度随“判错程度”自动调节**

  对分差 $\Delta = r_c - r_r$ 求导，结果极其干净：

  $$
  \frac{\partial \mathcal{L}}{\partial \Delta} = -\big(1 - \sigma(\Delta)\big) = -\sigma(r_r - r_c)
  $$

  代入两个具体数字就能看出妙处：
  * **判错了**（比如 $r_c = -1, r_r = 2 \Rightarrow \Delta = -3$）：梯度幅值约 `0.95`，优化器会下重手拉高 $r_c$、猛压 $r_r$；
  * **判对了且拉开差距**（比如 $r_c = 5, r_r = 0 \Rightarrow \Delta = 5$）：梯度幅值缩到 `0.007`，基本收手不再折腾。

* **性质 C：Loss 永远大于 0，天然诱发过拟合**

  只要分差 $\Delta$ 还是有限值，$-\log \sigma(\Delta)$ 就严格大于 `0`。这意味着如果一直刷同一批偏好数据，哪怕训练集准确率早就到了 100%，优化器依然会拼命把分数往 $+\infty$ 和 $-\infty$ 推，把模型权重拉变形。

---

## 三、5.1.1 默认架构：怎么把一个 LLM 改造成 RM？（Figure 2）

<figure class="reward-figure">

![在 chosen 和 rejected 序列的末尾 EOS 位置分别打分，Bradley-Terry 损失只取决于分差](./assets/reward-models/pref_rm_training.png)

<figcaption><a href="https://rlhfbook.com/c/05-reward-models#fig:pref_rm_training">Figure 2 · 偏好奖励模型的成对打分与训练</a>（Nathan Lambert，<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>）</figcaption>
</figure>

标准 RM 不是另起炉灶设计新网络，而是直接拿 **SFT 后的语言模型**动一刀微创手术：

1. **为什么从 SFT 模型初始化，而不是预训练 Base 模型？**

   SFT 模型已经彻底理解了第 4 章的 Chat Template、对话角色边界和基本人类意图；让一个“已经会好好答题的学生”转型去“当阅卷老师”，收敛速度和泛化性都远好于从零教 Base 模型。
2. **结构只改最后一层（换头）**：
   * 原 SFT 语言模型：`Transformer 输出 [B, L, H]` → `lm_head (H -> vocab_size)`（每个词预测整个词表的概率）。
   * 标准奖励模型：**砍掉 `lm_head`**，接一个随机初始化的单输出线性层 **`score_head (H -> 1)`**，输出单个标量分数。
   * *(书里顺带提到另一条小众路线：直接从最后一层 embedding 接线性层，但主流开源工具链几乎统一用“去词表头 + 线性标量头”这套范式。)*
3. **为什么只取最后一个有效 Token（EOS）位置的输出？**

   因为因果语言模型是单向注意力（Causal Attention），序列中间的第 $t$ 个 Token 看不到后面的字——**只有整条序列末尾的 EOS 终止符，完整“读”完了整个 Prompt 和整段回复**。因此拿 EOS 位置的最终隐藏状态过 `score_head`，就能汇总整段问答的综合打分。

---

## 四、5.1.2 工程实现：为什么 Nathan 说难的不是 Loss？

从代码上看，BT Loss 本身只有 1 行；书里特意点明，**奖励模型（乃至整个后训练）80% 的工程复杂度藏在 DataLoader、Padding 索引和分布式训练里**。

下面这段极简 PyTorch 实现把 5.1.2 里最关键的 **4 个实操细节** 全标出来了：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PreferenceRewardModel(nn.Module):
    def __init__(self, sft_backbone):
        super().__init__()
        self.backbone = sft_backbone          # 去掉 lm_head 后的 SFT 底座
        hidden_size = sft_backbone.config.hidden_size
        self.score_head = nn.Linear(hidden_size, 1, bias=False)

    def get_reward(self, input_ids, attention_mask):
        # 1. 取出最后一层隐藏状态: [B, L, H]
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        # 2. 【核心避坑】不能直接取 hidden[:, -1, :]！
        #    在右填充 (right-padding) 下，每条样本真实结尾位置不同，
        #    必须按 attention_mask 算出每条序列最后一个有效 token (EOS) 的索引
        last_token_idx = attention_mask.sum(dim=1) - 1              # [B]
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        eos_hidden = hidden[batch_idx, last_token_idx]              # [B, H]

        return self.score_head(eos_hidden).squeeze(-1)              # [B]

def compute_rm_loss(model, chosen_ids, chosen_mask, rejected_ids, rejected_mask):
    # 3. 把 chosen 和 rejected 拼成一个 2B 批次一次前向，提升 GPU 利用率且对齐状态
    all_ids = torch.cat([chosen_ids, rejected_ids], dim=0)
    all_mask = torch.cat([chosen_mask, rejected_mask], dim=0)
    all_rewards = model.get_reward(all_ids, all_mask)

    r_chosen, r_rejected = all_rewards.chunk(2, dim=0)

    # 4. 标准 Bradley-Terry 损失（数值最稳定的 logsigmoid 写法）
    loss = -F.logsigmoid(r_chosen - r_rejected).mean()

    # 顺手记 3 个必看监控指标：准确率、平均分差、绝对分数漂移
    with torch.no_grad():
        acc = (r_chosen > r_rejected).float().mean()
        margin = (r_chosen - r_rejected).mean()
    return loss, acc, margin
```

### 落地上最容易踩的 4 个工程暗坑

1. **铁律：通常只训 1 个 Epoch**

   呼应上面性质 C，RM 极易过拟合（Llama 2、Tülu 3 均反复验证）。一般训满 **1 个 epoch** 就停，最多不超过 1–2 轮；如果你看到训练 Loss 还在狂降、验证准确率却掉头往下，就是典型过拟合信号。
2. **右填充误取 `<pad>` 向量**

   很多新手顺手写 `hidden[:, -1, :]`，结果因为 batch 里有 padding，实际拿了一堆无意义的 `<pad>` 隐藏状态去算分——Loss 甚至看起来还能降（模型硬凑位置特征），但推理时完全崩坏。
3. **超长截断把 EOS 切掉了**

   如果某条回复超过了 `max_length` 被硬截断，末尾就不再是真正的 EOS 终止符。常见处理方式是直接过滤超长样本，或在截断末尾强制保留/补回 EOS，否则 `score_head` 在训练和推理时看到的末尾状态语义不一致。
4. **成对样本必须配对进同一个 Batch，且关闭 Dropout**

   `chosen` 和 `rejected` 共享同一条 `prompt`，放在同一次前向里计算可以避免随机 Dropout 带来的人为分数抖动（RM 训练一般直接关掉 Dropout），也防止不同梯度步之间基线漂移。

---

**第一站（5.0 + 5.1 全节）到这里就彻底拆透了。** 你先消化一下，看看 BT 的“平移不变性 / 梯度自衰减”或者上面代码里的 `last_token_idx` 有没有卡壳的地方；没问题我们就立刻推进第二站 **5.2 Outcome Reward Models（ORM）**！

---

## 5.2 结果奖励模型（Outcome Reward Models, ORM）

> **一句话定位**：面向数学、代码等可验证任务的离线结果验证器（源自 GSM8K Verifier）。**无需成对偏好数据**，通过将最终对错标签广播到每个回复 Token，让模型在生成任意位置预测“顺着当前写下去最终能答对的概率”。

* **架构**：与标准偏好 RM 相同（SFT 底座去 `lm_head` + `Linear(H, 1)`），但**全序列每个回复 Token 都输出标量**，不再只取 EOS 位置。
* **训练机制（标签广播 + 逐 Token BCE）**：
  * 将整条回复的最终二值对错标签 $r \in \{0, 1\}$ 复制到该回复的每一个 Token 上（Prompt 照例 Mask），计算逐词二分类交叉熵：

    $$
    \mathcal{L}_{\text{ORM}}(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\Big[r\log p_\theta(s_t) + (1 - r)\log\big(1 - p_\theta(s_t)\big)\Big]
    $$

* **直觉原理**：单条样本虽存在“前半段对、后半段错却全标 0”的噪声，但在大样本交叉熵下，各位置输出会收敛到真实条件期望 $p_\theta(s_t) \to P(\text{最终正确} \mid x, y_{\le t})$，实现用廉价结果标签近似捕捉过程质量。
* **推理期分数聚合**：单条回复产出逐 Token 概率曲线 $(p_1, \dots, p_T)$，Best-of-N 选优时常用 **Mean（平均）**、**Min（控单步崩坏的尾部风险）** 或 **连乘 $\prod_t p_t$（对数概率和）** 聚合成总分。
* **核心概念辨析（常见误用避坑）**：很多论文把“用对错样本配对训的 BT 模型”也叫 ORM，二者本质不同：

| 维度 | 对错数据训 BT | 正统 ORM |
| --- | --- | --- |
| **数据与损失** | 需同题配正负对；对比损失 | 单条独立 `0/1`；逐词 BCE |
| **输出粒度** | 仅 EOS 吐 1 个相对标量 | 每词吐 `0~1` 绝对正确率 |

---

## 5.6 Generative Reward Modeling（LLM-as-a-Judge）

### 第一层：核心直觉（30 秒看懂）

5.1–5.5 讲的都是**标量奖励模型（Scalar RM）**——把语言模型的词表头砍掉，硬压出一个黑盒数字。

**[5.6 Generative Reward Modeling（LLM-as-a-Judge）](https://rlhfbook.com/c/05-reward-models)** 走了一条完全相反的路：**不砍头、不改架构，直接让语言模型像人类阅卷老师一样，先用自然语言写一段点评（Critique / CoT），最后再给出胜负结论或打分。**

| 维度 | 传统标量 RM（5.1） | 生成式 RM / LLM-as-a-Judge（5.6） |
| --- | --- | --- |
| **打分方式** | 单次前向，EOS 直接吐 1 个黑盒数 | 先生成文本分析，再吐出结论（如 `[[A]]` / `[[B]]` 或分数） |
| **灵活性** | 偏好标准训完即焊死 | 换一段 Prompt / 评分细则（Rubric）就能评新维度 |
| **核心代价** | 推理极快，但难解释、难审复杂逻辑 | 可解释、能吃推理期算力，但生成慢、易带系统偏置 |

---

### 第二层：补充细节（原书核心 + 2026 高频实战）

#### 1. 书里落地的两种形态

* **开箱即用型（Prompted LLM-as-a-Judge）**：最初是为了省掉极其昂贵的人工偏好标注（代表作是 Zheng et al. 的 MT-Bench / Chatbot Arena）。直接拿最强的现成大模型，套上裁判 System Prompt 让它判两段回答谁更好（输出 `[[A]]`、`[[B]]` 或平局 `[[C]]`），或做单点 1–10 分打分。
* **专门微调型（Trained Generative RM）**：用普通语言模型的下一词预测目标（SFT 甚至 RLVR），把“写推理评语 → 给最终判定”专门训进一个更小、更便宜的模型里。它既保留了 CoT 判别能力，又大幅压低了在线调用成本。

#### 2. 为什么它在 2025–2026 反过来成为高频主力？

1. **能把“思考算力”用在打分上**：标量 RM 只有一次前向传播，面对长代码、复杂逻辑或隐蔽事实错误很容易看走眼；生成式 RM 可以先一步步核对条件、抓出硬伤，再拍板。
2. **无缝衔接 Rubric（细则化评分）**：面对写作、开放调研、多模态美学这类写不出单元测试的任务，与其让裁判拍脑袋给“1–10 分”，2026 年的主流做法是**把任务拆成几条具体的二值检查项（Checklist / Rubric）**，让 Judge 逐条判“满足 / 不满足”再汇总——相当于把“不可验证任务”半自动改造成可稳定优化的信号。
3. **排错透明**：RL 训歪或出现 Reward Hacking 时，你能直接翻看 Judge 写的评语，一眼定位是生成模型钻了空子，还是评分规则本身没写严。

#### 3. 工程落地必须死防的 4 个经典坑（及解药）

原书 5.6 直接摘录了 MT-Bench 的经典裁判 Prompt，里面字字句句都在防前三条偏置；如果真拿它进在线 RL，还要多防第四条：

* **位置偏置（Position Bias）**：模型常莫名偏爱排在前面的回答 A（或排在后面的 B）。
  * **标准解药**：做 **Swap Test（位置互换重评）**——把 `(A, B)` 和 `(B, A)` 各评一次，两次胜者一致才采信，互相打架就判平局或丢弃。
* **长度与排版偏置（Verbosity Bias）**：天生偏爱写得更长、狂堆 Markdown 标题和列表的回复，即便里面全是废话。
  * **标准解药**：在 Prompt 里显式声明“不因长度加分”，或尽量用原子化 Rubric 检查项替代笼统的“哪条更全面”。
* **自我偏好（Self-Preference Bias）**：偏爱和自己同源、同句式风格的模型输出（拿 GPT 评 GPT、拿 Claude 评 Claude 往往天然占便宜）。
  * **标准解药**：裁判与被训模型尽量跨家族隔离，或在关键评测上用多裁判投票。
* **在线 RL 里的吞吐与对抗风险**：每条 Rollout 都要让 Judge 生成几百字 CoT 评语，在大规模异步 RL 里吞吐压力很大；而且策略模型训久了，容易学会往回复里塞“讨好裁判的话术”。
  * **标准解药**：要么把强 Judge 放在离线造偏好数据 / 蒸馏成轻量专用 GRM；如果必须上在线 Judge，尽量压缩成**极简二值 Rubric 判定**，少给模型钻语言空子的空间。

---

第 5 章的核心内容到这里就全部通关了（剩下的 `5.7 Further Reading` 主要是提了一句 **RewardBench** 等评测基准，`5.8` 是仓库运行命令）。

<style scoped>
.reward-figure { margin: 1.25rem 0 1.5rem; }
.reward-figure p { margin: 0; }
.reward-figure p > img {
  width: 100%;
  margin: 0;
  background: #fff;
}
.reward-figure figcaption {
  margin-top: .45rem;
  color: var(--vp-c-text-2);
  font-size: .8rem;
  line-height: 1.55;
}
</style>
