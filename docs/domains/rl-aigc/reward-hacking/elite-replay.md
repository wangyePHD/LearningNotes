---
type: paper
tags: ['LLM', 'T2I', 'RL', 'Data-centric', 'Fine-tuning']
status: done
summary: 'EliteReplay 先在训练前用质量-多样性搜索（MAP-Elites）给每条题建一个“去重精英档案库（每种不同解只留 1 个高分精英）”，然后在 RL 全程持续混入档案库的监督回放损失，推理时单模型直出、零额外开销。'
group: '多样性与塌缩防御'
---

# EliteReplay: Preserving Diverse Solutions in RL Post-Training via Quality-Diversity Search

[← 返回 T2I 后训练多样性专题 · 学习笔记](./t2i-post-training-diversity-reading-list.md#study-notes) · [原论文（arXiv:2610.22290）](https://arxiv.org/html/2610.22290)

## 核心结论速查

* **一句话定位（超级升级版 DDRL）**：普通回放（类似 DDRL 混随机 IID 数据）里 80% 都是基座最爱画的热门套路，救不了冷门好构图；EliteReplay 先在训练前用质量-多样性搜索（MAP-Elites）给每条题建一个“去重精英档案库（每种不同解只留 1 个高分精英）”，然后在 RL 全程持续混入档案库的监督回放损失，推理时单模型直出、零额外开销。
* **实测效果极硬**：在 Text-to-SQL（BIRD / Spider）上拿到全场最高 `pass@128`，**互异正确策略数比最强基线多 77%**；在歧义题（AmbiQT）上同时覆盖两种合理解释的比例接近最强基线的 **2 倍**。
* **两条直接颠覆直觉的消融结论**：
  1. **只做“先 SFT 再 RL”没用**：训练前见过多种解法，后期 RL 照样会把冷门解法全部压死，**必须在整个 RL 过程中持续回放**；
  2. **精英去重池吊打随机 IID 池**：随机采样池被高频热门模式占满，只有“每种策略只留 1 个代表”的精英池才能把冷门好解法保下来。
* **白捡一个极好用的新指标 `U@k`**：`pass@k` 只管 $k$ 次里有没有 1 次对（哪怕 16 次全画同一张图也是 100%）；`U@k` 统计 $k$ 次采样里**覆盖了多少种互不相同的正确策略**，非常契合你测 T2I 的“高分且不撞脸”能力。
* **搬到全参 T2I（ART / NFT）零摩擦**：训练前用 SFT 基座（或配你的 **Prompt Rewrite**）给每条 Prompt 采一批图，按**构图 + 人脸**去重分格、每格只留 1 张高分图建成精英池，然后在 ART / NFT 训练全程直接混入精英池的 Flow Matching Loss。

## 1. 动机：为什么 `pass@k` 高不代表多样性好？

* 哪怕模型 `pass@k` 很高，也可能只是每次都用**同一种死套路**蒙对，把基座原本会的其他好解法全丢光了。
* 以前为了防遗忘，要么提前做一轮 SFT，要么在 RL 里混随机 IID 样本（类似 DDRL），但作者证明这两招都保不住冷门解法。

## 2. 极简两步做法

1. **步骤 1（训练前建精英档案库，MAP-Elites）**：拿冻结基座做质量-多样性搜索，把解空间按行为/策略切成若干格子（Behavior Cells），**每个格子里只保留 1 个通过验证的高分解**——强行把热门套路和冷门套路的权重拉成 1:1。
2. **步骤 2（RL 全程混合监督回放）**：档案库固定不变，训练时用固定权重 $\mu$ 把在线 RL 损失和档案库的监督回放损失（对数似然 / T2I 里就是 Flow Matching Loss）拼在一起：

   $$
   \mathcal{L}(\theta) = (1 - \mu)\,\mathcal{L}_{\text{RL}}(\theta) + \mu\,\mathcal{L}_{\text{replay}}(\theta)
   $$

   推理时直接单模型采样，完全不需要查档案库。

## 3. 落到你全参 ART / NFT 上的直接组合拳

把 **`EliteReplay` + 你刚才想的 `Prompt Rewrite` + `DDRL`** 拼在一起，你会发现它干净得可怕：

* **离线建池**：每条训练 Prompt 用构图/人像 Rewrite（或基座多 Seed）采出一批图 → 质量裁判过及格线 → 按 **DINO 构图 + ArcFace 人脸** 去重，每条 Prompt 留 4–8 张**高分且互不撞脸**的精英图；
* **在线训 ART / NFT**：全程按 $(1-\mu)\mathcal{L}_{\text{ART/NFT}} + \mu\mathcal{L}_{\text{FM}}(\text{精英池})$ 联合训练——**不改网络架构、不用双权重、不用加外部多样性 Loss，单个全参模型直接把“高分 + 多构图 + 多人脸”全焊进权重里！**
