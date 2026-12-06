---
type: survey
tags: ['T2I', 'RL', 'Flow Matching', 'GRPO', 'DiffusionNFT']
status: reading
summary: '没有显式步级似然时，怎么把终局的奖励信号，低方差、不崩坏地变成速度场 $v_\theta(x_t, t)$ 的更新梯度？'
group: '阅读主线与总览'
related: ['/domains/rl-aigc/reward-hacking/forward-rl-anti-collapse-overview', '/domains/rl-aigc/t2i-post-training-reading-index']
---

# 主线 1：在线 RL 优化器演进线

[← 返回 T2I 后训练学习索引 · 学习笔记](./t2i-post-training-reading-index.md#study-notes)

既然你已经在跑 [DiffusionNFT](https://arxiv.org/html/2509.16117v1) 和 [DiffusionART](https://arxiv.org/html/2610.12572v1)，这一讲不堆基础概念，直接顺着“前一代卡在哪 → 下一代怎么破”的因果链，把反向 SDE、前向无似然、最优控制三条路线收进同一张大图里。

## 一、整条演进线的底层主矛盾

LLM 做 RL 很简单，因为每个 token 都有显式概率 $\pi_\theta(a_t\vert{}s_t)$，直接算重要性比率 $r_t = \pi_\theta / \pi_{\text{old}}$ 就完事了。
但**流匹配（Flow Matching）推理是确定性 ODE**，根本没有步级随机似然。整个 2025–2026 年的优化器演进，本质上都在回答同一个问题：

> **没有显式步级似然时，怎么把终局的奖励信号，低方差、不崩坏地变成速度场 $v_\theta(x_t, t)$ 的更新梯度？**

围绕这个问题，分化出了三条路线，最后在 2026 年意外“殊途同归”。

## 二、三条路线的因果演进

### 路线 A：反向 SDE 策略梯度派（强行把流模型掰成 LLM）

* **起点（Flow-GRPO）**：ODE 没随机性，那就把它转成边际分布等价的反向 SDE，硬造出每步高斯转移概率 $\pi_\theta(x_{t-1}\vert{}x_t)$，再照搬 GRPO。
* **立刻暴露的 3 个硬伤与补丁**：
  1. **噪声调度失真 → Flow-CPS**：Flow-GRPO/DanceGRPO 在不同时间步的 SDE 噪声系数不一致，引入残留噪点导致奖励打分失真，Flow-CPS 通过噪声一致的 SDE 采样修复。
  2. **策略比率左偏 → [GRPO-Guard](https://arxiv.org/abs/2510.22319)**：实测发现 SDE 的重要性比率整体**均值小于 1 且跨时间步方差不齐**，导致正优势样本根本撞不到 PPO 的上界 Clip，放任过自信正更新引发**隐式过优化**；解法是做比率归一化 + 按噪声步梯度重加权。
  3. **全步开 SDE 太慢 → MixGRPO**：只挑 1–2 个滑动时间窗开 SDE 探索，其余步走确定性 ODE，训练耗时直降 ~71%。
* **路线 A 的天花板**：补丁越打越厚，本质上还是在替“强行估计反向轨迹似然”擦屁股——绑定死采样器，且轨迹越长方差越大。

### 路线 B：前向无似然 / 速度场回归派（你的主场）

* **核心翻转（[DiffusionNFT](https://arxiv.org/html/2509.16117v1)）**：干脆不要反向 SDE 似然了。既然预训练靠“干净图 $x_0$ 前向加噪 + 回归速度场”能稳稳 Scale，那就用任意黑盒 ODE 采出干净图打分，直接在**前向加噪流匹配**里把正/负样本隐式组合成改进后的速度场目标。
* **顺着 NFT 的痛点分化出两个强迭代**：
  * **[DiffusionART](https://arxiv.org/html/2610.12572v1)**（黑盒奖励方向）：你手头在用的路线。它把同 Prompt 的组内奖励先聚合成一个共享改进方向（从构造上消掉一致性回拉力），再用信赖域掩码做二次漂移恢复——**不用调 EMA、不要求奖励可微、少样本也稳，还原生支持成对比较 RM**。
  * **[MEND](https://arxiv.org/abs/2610.05954)**（可微奖励方向，**极易和 NFT/ART 混淆**）：它瞄准的是“纯靠样本重加权太慢（NFT）、纯靠梯度反传又盲目乱推（ReFL）”的夹缝。做法是在组内给奖励设封顶（已经高分的图不动），低分图沿奖励梯度提议移动，**只有当奖励收益超过二次位移代价（近端约束）才接受目标**，再回归速度场——不需要 KL、参考模型和优势权重，100 步更新即可超越 ~4000 步 Flow-GRPO，但**前提是奖励模型必须可微**。

### 路线 C：随机最优控制 / 伴随匹配派（数学最严密的平行线）

* **起点（Adjoint Matching）**：把 KL 正则化奖励最大化写成连续时间随机最优控制（SOC），理论无近似，但早期需要反向解伴随 ODE 且依赖奖励梯度，工程上很难 Scale。
* **破局（[RAM, Microsoft](https://www.microsoft.com/en-us/research/publication/reinforce-adjoint-matching-scaling-rl-post-training-of-diffusion-and-flow-models/)）**：证明了一个非常漂亮的性质——在 KL 正则最优控制下，**最优过程只倾斜干净终点 $x_0$ 的分布，前向加噪规律完全不变**。把伴随匹配最优条件和 REINFORCE 恒等式一拼，推导出一个纯前向回归损失：**不要 SDE rollout、不要反向伴随扫描、不要奖励梯度**，采完干净图直接加噪，回归带奖励修正的闭式速度目标，SD3.5-M 上追平 Flow-GRPO 峰值 GenEval 的训练步数直降 ~50×。

## 三、总收口：5 种代表方案放在同一张表里看透

| 方案 | 采样器限制 | 奖励需可微？ | 防漂移 / 稳态机制 | 一句话定位 |
| --- | --- | --- | --- | --- |
| **Flow-GRPO + [GRPO-Guard](https://arxiv.org/abs/2510.22319)** | 必须 SDE | 否 | 比率归一化 + 截断 + KL | 反向轨迹似然派的工程完全体 |
| **[DiffusionNFT](https://arxiv.org/html/2509.16117v1)** | 任意 ODE/SDE | 否 | 隐式正负对比 + EMA 锚点 | 开启前向无似然回归的主线基座 |
| **[DiffusionART](https://arxiv.org/html/2610.12572v1)** | 任意 ODE | 否 | 聚合优先倾斜 + 信赖域恢复 | 免调 EMA、支持成对 RM 的黑盒强基线 |
| **[MEND](https://arxiv.org/abs/2610.05954)** | 任意 ODE | **是** | 组内封顶 + 二次位移近端约束 | 可微 RM 下的极致样本效率方案 |
| **[RAM](https://www.microsoft.com/en-us/research/publication/reinforce-adjoint-matching-scaling-rl-post-training-of-diffusion-and-flow-models/)** | 任意采样器 | 否 | SOC 推导的 KL 最优闭式目标 | 从最优控制严格导出前向回归的集大成者 |

最后再补两篇收口定调：

* **[Rethinking the Design Space](https://openreview.net/forum?id=TxWV9mKim9)**（ICML 2026）做完控制变量后点破了真相：**似然估计方式（用 ELBO 替代轨迹似然）+ ODE 采样，比在 PPO/GRPO Loss 上花式改公式重要得多**。
* **Designing RL for Diffusion Models**（2608.14430）则把 SDE 线与前向无似然线收进了统一的路径空间框架，指出更新步长的 **Scale-bounded** 才是稳不住的根因。

**主线 1 的核心内功一句话带走**：

> 2025 年大家在把扩散模型硬塞进 LLM 的策略梯度外壳；2026 年的共识是**保留预训练的“前向加噪 + 速度场回归”外壳，只用奖励去倾斜目标速度场**（你正在用的 NFT/ART，以及理论更严密的 RAM，本质上都站在这个正确的大方向上）。

下一步你怎么选：

1. **往深钻一步**：我把 **DiffusionNFT vs DiffusionART vs RAM** 的目标速度场公式并排拆开，看看它们在数学上究竟差在哪一项、对应到你实际训练曲线里是什么现象；
2. **顺着往下走**：直接进入 **主线 2：时空信用分配线**（解决“终局一个分，去噪 30 步里谁该背锅”的问题）。
