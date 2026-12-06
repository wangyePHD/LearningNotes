---
type: project
tags: ['Diffusion', 'Flow Matching', 'RL', 'Reward Model', 'Reward Hacking', 'Benchmark', 'Fine-tuning']
status: ongoing
summary: 'SeFi-Image-5B 采用 ART + GARDO 后训练消融实验与最终选型（exp54_ckpt20）三指标、QIB 与 Diversity 评测汇总。'
related: ['/domains/vision/image-rl-posttraining/sefi-image-rl', '/domains/vision/image-rl-posttraining/rl-comparison-2026', '/domains/rl-aigc/diffusionart']
---

# SeFi-Image-5B ART 后训练实验与评测汇总（exp44–exp55）

## 1. 最终选型与结论

在综合结构修复、通用域外画质（QIB）、跨 Seed 多样性与偏好指标后，当前选定 **`exp54_ckpt20`**（SFT-200 起点 + `struct_v4` + GARDO 多样性优势塑形 + 动态方差过滤 `dyn_filter`）作为最终模型：

- **Checkpoint 路径**：`/gpfs/wy/Projects/SeFi-Image-5B/train/exp/20261202_220000_exp54_art_from_exp44ckpt200_struct_gardo_div_dynfilter/outputs/main150/checkpoint-20/transformer`
- **选型原因**：
  - 相对 `SeFi-5B Base`，在未将 PickScore 或 HPSv3++ 加入 RL 奖励的前提下，**结构分（`1-p_bad`）、`PickScore_v1`、`HPSv3++` 三项指标在双榜均实现全面正提升**；
  - 相较 `ckpt25/ckpt30`，`ckpt20` 保留了较高的跨 Seed 多样性（`SeedDiv = 13.61 / 12.83`）与较稳的域外 QIB 表现（`49.85`），未陷入无 KL 长程微调的后期坍缩。

---

## 2. `SeFi-5B Base` vs `exp54_ckpt20` 核心三指标对比

均严格使用 **50 步推理、CFG 4.0、1024×1024**；`n = 600 / 600` 全量统计。

| 模型 | `faces200` 结构 (`1-p_bad`) | `faces200` `PickScore` | `faces200` `HPSv3++` | `in_dist_200` 结构 (`1-p_bad`) | `in_dist_200` `PickScore` | `in_dist_200` `HPSv3++` |
|---|---:|---:|---:|---:|---:|---:|
| **SeFi-5B Base** | 0.1179 | 23.1636 | 9.8208 | 0.1465 | 23.9048 | 11.9508 |
| **exp54 ckpt20 (+GARDO)** | **0.8116** (`+0.6937`) | **23.3504** (`+0.1868`) | **10.5463** (`+0.7255`) | **0.8726** (`+0.7261`) | **24.1444** (`+0.2396`) | **12.5978** (`+0.6470`) |

---

## 3. ART 改造与主要消融实验（exp44–exp55）

### 3.1 对 ART 训练框架的核心改动

1. **SeFi 双流轨迹损失适配（`sefi_ops.py`、`art_loss.py`）**：
   - 使用完整 CFG 双分支可微重放与轨迹终点协方差引导（`art_scalar_covariance`）；
   - 按 Semantic / Texture 双流时间表（`timestep_shift_alpha = 0.3`、`delta_t = 0.1`）分别切片计算 $\sigma$ 加权 MSE，仅对正在去噪移动的流（`dt < 0 & s > 0`）计入损失与 Trust-Region 漂移掩码（`art_mask_threshold = 1e-5`）；
   - Rollout 从 50 步加速至 **30 步**（单图 `12.10s → 7.53s`，评测仍锁死 50 步），每条轨迹随机抽取 **9 个时间步**分 2 个互斥半窗（各 8 张）执行 2 次参数更新（全量 FSDP 微调，`lr = 1e-5`，`ema_decay = 0.9`）。
2. **动态方差过滤 `dyn_filter`（`train_art.py`）**：
   - 对已经达到高分低方差的 prompt 组（`mean >= 0.85` 且 `std < 0.05`）直接将引导方向 `direction` 与 `row_active` 置零，避免重复过拟合已学会样本。
3. **GARDO 多样性感知正优势塑形（`reward_gardo_div.py`）**：
   - 使用独立冻结的**原始预训练 DINOv3-ViT-L**（`/gpfs/wy/Models/dinov3-vitl16-pretrain-lvd1689m`，不复用结构裁判特征）计算组内最近邻余弦距离 $d_i = \min_{j \neq i}(1 - \cos(e_i, e_j))$ 与归一化权重 $w_i = d_i / \bar{d}$；
   - 仅对正优势（$A_i > 0$）做单边加权 $\tilde{A}_i = w_i A_i$，负优势（$A_i \le 0$）保持不变，并以 `r_mean + adv_shaped` 送入 `art_scalar_covariance`。
4. **门控与 Per-Prompt QA 演化**：
   - `exp53`（`G_white`）：针对纯 `struct_v4`（`exp52`）过曝泛白作弊模式，用单次 Qwen3.8-27B 曝光对比门控保住 QIB；
   - `exp55`（`G11 + G12 + reviewed_cache QA`）：先乘性施加切头门控 `G11`、全身景别门控 `G12` 与 1,815 条缓存 QA 通过率，再进 GARDO。

### 3.2 各实验双榜结构、色彩与 Diversity 对比

`SeedDiv` 为同一 Prompt 下 3 个 Seed 的原始冻结 DINOv3-ViT-L 两两余弦距离 $\times 100$（括号内为最近邻 NN），`GlobalDiv` 为全榜 600 张图两两距离 $\times 100$。

| 模型 | `faces200` `1-p_bad` | `faces200` `SeedDiv` (NN) | `faces200` `GlobalDiv` | `in_dist_200` `1-p_bad` | `in_dist_200` `SeedDiv` (NN) | `in_dist_200` `GlobalDiv` | 备注 (`sat` / `lum`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **SeFi-5B Base** | 0.1179 | 16.46 (14.20) | 84.23 | 0.1465 | 14.94 (12.53) | 85.34 | RL 前基模 |
| **exp44 SFT-200** | 0.5460 | 15.26 (13.23) | 85.03 | 0.5460 | 14.11 (12.24) | 86.43 | RL 冷启动起点（`faces200 HPSv3++ = 10.5131`） |
| **MOSS-Image-SFT** | 0.8266 | 17.59 (15.08) | 85.45 | 0.8455 | 18.81 (16.37) | 87.14 | 外部参考（`faces200 HPSv3++ = 11.2633`） |
| **exp50_ckpt30** *(AllRewards)* | 0.7570 | 12.27 (10.39) | 83.15 | 0.8395 | 11.28 (9.59) | 84.99 | 无 GARDO，后期多样性掉得多 |
| **exp52_ckpt15** *(Pure struct)* | 0.7541 | 13.58 (11.72) | 82.64 | 0.8195 | 13.09 (11.24) | 84.72 | `sat=0.214 / 0.226`，`lum=0.650 / 0.623`（泛白） |
| **exp53_ckpt15** *(+G_white)* | 0.7447 | 14.21 (12.14) | 81.20 | 0.8061 | 13.16 (11.23) | 83.33 | `sat=0.385 / 0.400`，`lum=0.403 / 0.395` |
| **exp53_ckpt20** *(+G_white)* | 0.8020 | 13.60 (11.61) | 78.25 | 0.8563 | 12.29 (10.33) | 80.65 | `sat=0.456 / 0.461`，颜色偏浓 |
| **exp54_ckpt15** *(+GARDO)* | 0.7631 | 14.20 (12.18) | 82.45 | 0.8284 | 13.39 (11.37) | 84.42 | `sat=0.248 / 0.252`，`lum=0.468 / 0.458` |
| **exp54_ckpt20** *(+GARDO)* | **0.8116** | **13.61 (11.70)** | **80.98** | **0.8726** | **12.83 (10.83)** | **82.63** | **选定版本**，`sat=0.233 / 0.221`，`lum=0.478 / 0.481` |
| **exp54_ckpt25** *(+GARDO)* | 0.8396 | 13.61 (11.66) | 79.93 | 0.8983 | 11.88 (10.10) | 81.16 | 双榜超 MOSS，Diversity 开始下滑 |
| **exp54_ckpt30** *(+GARDO)* | 0.8583 | 12.98 (11.07) | 77.90 | 0.9128 | 11.48 (9.83) | 79.57 | 结构最高，但 QIB 与多样性均下滑 |
| **exp55_ckpt15** *(+QA/G11/12)* | 0.7171 | — | — | 0.7938 | — | — | `sat=0.262 / 0.285`，`lum=0.587 / 0.549` |
| **exp55_ckpt20** *(+QA/G11/12)* | 0.7328 | — | — | 0.8296 | — | — | `sat=0.248 / 0.267`，`lum=0.657 / 0.627` |
| **exp55_ckpt25** *(+QA/G11/12)* | 0.7626 | — | — | 0.8446 | — | — | `sat=0.229 / 0.241`，`lum=0.692 / 0.671`（无 G_white 泛白回归） |

---

## 4. Qwen-Image-Bench (QIB, n=1000) 域外通用评测

| 模型 | Total | Quality | Aesthetics | Alignment | Realism | Detail | Color | Lighting | Style | Anatomical *(人体结构)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SeFi-5B Base** | **51.12** | 50.85 | 53.23 | 52.32 | 42.07 | 50.40 | 65.79 | 63.81 | 49.17 | 10.42 |
| **exp53_ckpt15** *(+G_white)* | **51.07** | 50.35 | 52.77 | **52.83** | 42.01 | 49.35 | 65.32 | 64.37 | 46.29 | 12.83 |
| **exp53_ckpt20** *(+G_white)* | **50.99** | **51.00** | **53.24** | 52.16 | **43.33** | 49.84 | **66.12** | **64.86** | 46.99 | **13.53** |
| **exp54_ckpt20** *(+GARDO)* | **49.85** | 48.98 | 52.06 | 51.13 | 39.98 | 47.69 | 65.20 | 61.77 | 46.68 | 11.70 |
| **exp54_ckpt30** *(+GARDO)* | **48.99** | 47.97 | 51.10 | 50.35 | 39.18 | 46.51 | 63.76 | 60.24 | 43.14 | 12.89 |

---

## 5. 关键发现与后续方向

1. **GARDO 有效延缓但无法根除无 KL 全量微调的长程坍缩**：在 15–20 步同结构区间，GARDO 组的 `SeedDiv` 与 `GlobalDiv` 均高于无 GARDO 实验；但超越 25 步后仍随 on-policy 分布收窄而缓慢下降。
2. **门控互补**：`G_white` 几乎零掉点保住了通用 QIB（`51.07 / 50.99`），但单用推高饱和度（`0.46`）；`exp55` 补齐 `G11 + G12 + QA` 约束住了切头、裁半身和动作遗漏，但因未带 `G_white` 导致 `lum` 抬升至 `0.67–0.69`。
3. **下一步实验思路**：将 **`GARDO + QA + G11 + G12 + G_white`** 组合，并视需要配合轻量 `SFT-200` KL 约束；同时利用已完成采集和筛选的手部特写边界数据集（`20261203_hand_closeup_negatives` 中 `1-p_bad ∈ [0.35, 0.65]` 的 508 张人工二次标注样本）继续迭代 `struct_judge`。
