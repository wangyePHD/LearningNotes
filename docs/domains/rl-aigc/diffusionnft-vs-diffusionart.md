---
type: method
tags: ['Diffusion', 'Flow Matching', 'RL', 'DiffusionNFT', 'Reward Model', 'Efficiency']
summary: '砍掉 `u_t` 和 `model_ema` 后，没有随机噪声稀释梯度，也没有 EMA 策略滞后，单步有效更新量极大，非常适合快速验证 Reward 和拉升全局指标（美学、光影、真实感、结构良率）。'
models: ['DiffusionNFT', 'DiffusionART']
group: '前向无似然优化'
---

# DiffusionNFT 与 DiffusionART 对比

## DiffusionNFT 代码

```python
import copy
import torch

model = load_pretrained_dit()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

model_ema = copy.deepcopy(model)                        # 额外占一份显存
model_ema.requires_grad_(False)
beta, eta = 1.0, 0.9                                    # eta 对不同任务极其敏感

for step in range(total_steps):
    c = sample_prompt()

    # 1. 用滞后的 model_ema 采样（Off-policy）
    with torch.no_grad():
        x0 = sample_images(model_ema, c, K=8)           # [K, C, H, W]
        r = reward_model(x0, c)                         # [K]，归一化到 [0, 1]

    # 2. 加噪，构造含随机噪声的目标 u_t
    t = torch.rand(K, 1, 1, 1, device=x0.device)
    eps = torch.randn_like(x0)
    x_t = t * x0 + (1 - t) * eps
    u_t = x0 - eps                                      # 目标里混着巨大的随机噪声 eps

    # 3. 算滞后预测 v_old 与当前预测 v_theta
    with torch.no_grad():
        v_old = model_ema(x_t, t, c)
    v_theta = model(x_t, t, c)

    drift = v_theta - v_old
    v_pos = v_old + beta * drift
    v_neg = v_old - beta * drift

    # 4. 单步更新：逼着正负分支去拟合带噪的 u_t
    r_view = r.view(K, 1, 1, 1)
    loss = (
        r_view * (v_pos - u_t).pow(2) +
        (1.0 - r_view) * (v_neg - u_t).pow(2)
    ).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 5. 缓慢滑动更新 model_ema
    with torch.no_grad():
        for p_ema, p in zip(model_ema.parameters(), model.parameters()):
            p_ema.data.mul_(eta).add_(p.data, alpha=1.0 - eta)
```

## DiffusionART 代码

```python
import torch

model = load_pretrained_dit()                           # 只有一套权重，无 EMA
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
alpha, trust_threshold = 0.5, 1e-5

for step in range(total_steps):
    c = sample_prompt()

    # 1. 直接用当前 model 采样（纯 On-policy）
    with torch.no_grad():
        x0 = sample_images(model, c, K=8)               # [K, C, H, W]
        r = reward_model(x0, c)                         # [K]

    # 2. 聚合成全组共享的干净方向图 G
    w = (r - r.mean()) / (r.std() + 1e-8)
    G = (w.view(K, 1, 1, 1) * x0).mean(dim=0, keepdim=True)  # [1, C, H, W]

    # 3. 加噪（彻底扔掉 u_t = x0 - eps）
    t = torch.rand(K, 1, 1, 1, device=x0.device)
    eps = torch.randn_like(x0)
    x_t = t * x0 + (1 - t) * eps

    # 4. 更新前冻存当前预测 v_old，钉死固定目标 v_target
    with torch.no_grad():
        v_old = model(x_t, t, c)
    v_target = v_old + alpha * G                        # 广播成 [K, C, H, W]

    # 5. 内循环更新 2 次：第 1 步盲推，第 2 步 MSE 自动拉回 + 单向熔断
    for inner_step in range(2):
        v_theta = model(x_t, t, c)

        drift = (v_theta - v_old).detach()
        update_dir = (v_target - v_theta).detach()
        drift_norm = drift.pow(2).mean(dim=(1, 2, 3))               # 实际代码含调度器尺度缩放
        is_outward = (drift * update_dir).sum(dim=(1, 2, 3)) > 0    # 同向 = 继续往外冲

        # 只有“既超安全线，又继续往外冲”才熔断；正在往回拽的直接放行
        should_block = (drift_norm > trust_threshold) & is_outward
        mask = (~should_block).float().view(K, 1, 1, 1)

        loss = (mask * (v_theta - v_target).pow(2)).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## 核心机制对比

| 维度 | DiffusionNFT | DiffusionART |
| --- | --- | --- |
| **权重维护** | 双权重（`model` + `model_ema`），多占一份显存，Off-policy 采样 | 单权重（仅 `model`），省显存，纯 On-policy 采样 |
| **拟合目标** | 带噪真实速度 `u_t = x0 - eps`（含随机噪声方差） | 干净固定目标 `v_target = v_old + alpha * G`（无噪声干扰） |
| **防崩机制** | 靠 `model_ema` 滞后滑窗产生软刹车，对 `eta` 极其敏感 | 靠 **2 步内循环 MSE 自动纠偏** + **单向信任域熔断 `mask`** |
| **收敛与显存** | 梯度被去噪噪声稀释，收敛慢、吃大 Batch、调参脆 | 梯度几乎 100% 来自 Reward，信噪比拉满，起飞极快 |
| **目标上限** | 逐图对齐，保空间精度与多样性，自带数据流形锚定 | 全局平均 `G` 较粗暴，脱离 `u_t` 锚定，易触发 Reward Hacking |

---

## 一、DiffusionNFT 到底在干什么

1. **初始化与分家**：第 0 步把 `model` 深拷贝并冻结成 `model_ema`。第 1 步两者权重相同，`drift` 为 0 但 `v_theta` 带梯度，更新完 `model` 后按 `eta` 缓慢滑动更新 `model_ema`。从第 2 步起两者错开，`model_ema` 始终滞后于 `model`，提供反向拉扯的阻力。
2. **为什么目标质量高**：Loss 逼着正负分支去拟合每张图各自的 `u_t = x0 - eps`。它一边拉开高分图和低分图，一边用真实去噪目标把模型按在预训练数据流形上；每张图各算各的，不同构图互不干扰，空间精度和多样性保得好。
3. **为什么难训**：`u_t` 里混着巨大的随机噪声 `eps`，大部分梯度都在重复做去噪拟合，Reward 信号被严重稀释。同时 `eta` 极难调——太大导致采样滞后不涨分，太小导致刹车失效直接训崩。

---

## 二、DiffusionART 到底在干什么

### 1. 干净的全局方向图 `G`

把同 Prompt 采出的 $K$ 张图按归一化后的 Reward（零均值、有正有负）加权求和，压成一张 `[1, C, H, W]` 的整体修改方向图 `G`（高分图特征减去低分图特征）。利用 Flow Matching 中 `v = x0 - eps` 的线性性质，通过 PyTorch 广播机制直接把 `alpha * G` 叠到冻存的 `v_old` 上，得到固定目标 `v_target`。

### 2. 为什么必须更新 2 步（MSE 自动纠偏的本质）

更新前先用当前 `model` 无梯度冻存 `v_old`，钉死 `v_target` 在这 2 步内不变：

* **第 1 步（`inner_step = 0`）**：权重还没动，`v_theta` 严格等于 `v_old`。此时 `v_theta - v_old` 为 0，不该动的位置（`G == 0`）误差为 0 不产生梯度，模型只能按 `G` 盲推一脚。由于神经网络参数共享，这一步必然导致部分位置**推过头**，以及无关位置**被连带改歪**。
* **第 2 步（`inner_step = 1`）**：权重已改，模型吐出新的 `v_theta`，但 `v_target` 仍钉在原地。MSE 重新逐像素减 `v_target`：比目标大的调小、比目标小的调大——第 1 步推过头（差值变号）和被误伤（差值从 0 变非零）的位置都会自动产生反向梯度，把跑偏部分拉回来。如果只跑 1 步就重采样重置 `v_old`，这些副作用永远不会被发现，几十轮后画面直接崩坏。

### 3. 单向信任域熔断 `mask`

安全边界 `trust_threshold` 是围绕起点 `v_old` 划的（单轮允许偏离 `v_old` 的最大幅度，而非围绕 `v_target`）：

* `drift = v_theta - v_old`：当前已经偏出去的方向。
* `update_dir = v_target - v_theta`：下一步 MSE 准备推的方向。
* 两者逐样本算内积：内积大于 0 说明同向（继续往外冲），小于等于 0 说明反向（正在往回拉）。
* **熔断逻辑**：第 1 步 `drift_norm` 为 0，`mask` 全 1 放行；第 2 步时，只有**既超过安全线、又在继续往外冲**的样本才会被置 0 切断梯度；如果已经越界但 MSE 正在把它往回拽，则放行纠偏。

---

## 三、实验视角的核心结论与改进切入点

* **为什么 ART 又快又有用**：砍掉 `u_t` 和 `model_ema` 后，没有随机噪声稀释梯度，也没有 EMA 策略滞后，单步有效更新量极大，非常适合快速验证 Reward 和拉升全局指标（美学、光影、真实感、结构良率）。
* **ART 的两个原生硬伤（后续算法改进方向）**：
  1. **Reward Hacking 来得快（过饱和、塑料感）**：彻底丢掉了 `u_t` 的数据流形锚定，100% 纯度迎合 Reward Model，步数稍长就会导致速度场统计量漂移出预训练分布。
  2. **空间粗暴与模式坍塌（越训越像）**：把 $K$ 张构图不同的图硬压成一张共享 `G`，既会产生空间错位重影，又会逼着所有样本向同一平均态坍塌。
