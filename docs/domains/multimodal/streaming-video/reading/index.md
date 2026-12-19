---
outline: false
aside: false
pageClass: streaming-overview
---

<script setup>
import { withBase } from 'vitepress'
import StreamingPaperTimeline from '../../../../.vitepress/components/StreamingPaperTimeline.vue'
</script>

# 流式视频理解 · 论文精读 Overview

[返回专题概览](../) ｜ [LMMs-Lab · 四项工作路线图](../../lmms-lab/) ｜ [全链路时间轴](#pipeline) ｜ [已读论文脑图](#mindmap)

## 流式视频理解 · AR 与 dLLM 研究版图 {#ar-vs-dllm}

左侧对比 9 个研究维度的样本数，右侧逐行列出对应工作。蓝色代表 AR，绿色代表 dLLM，橙色突出强化学习与同策略蒸馏。

<a :href="withBase('/streaming-ar-dllm.png')" target="_blank" rel="noopener"><img :src="withBase('/streaming-ar-dllm.png')" alt="AR 与 dLLM 流式视频理解研究版图：本轮在自适应感知、视觉 Token 剪枝、强化学习和同策略蒸馏四个维度未检出对应的 dLLM 工作。点击查看高清图。" /></a>

<a :href="withBase('/streaming-ar-dllm.pdf')" target="_blank" rel="noopener">投屏版 PDF（点击论文名打开原文）</a> ｜ <a :href="withBase('/streaming-ar-dllm.png')" download>下载高清 PNG（3200 × 1800）</a>

**统计口径（2026.12.19）**：本轮调研收录 16 项 AR 工作和 2 篇使用 dLLM 生成答案的论文，不是全领域总数。同一工作可覆盖多个维度，**0 表示本轮未检出，不代表无人研究**。[StreamDLM](https://arxiv.org/abs/2611.38688) 面向通用流式视频理解；[CoDiCount](https://arxiv.org/abs/2611.34657) 的流式验证限于前缀计数；[STRIDE](https://arxiv.org/abs/2603.27593) 的扩散模块只预测何时发言，不计入 dLLM 回答生成。

<!-- 每次用户确认读完并要求归档时，同步更新本页：把新工作接到它回应的问题上，保留方法、与已读工作的区别、关键证据和适用边界。只收已读，不提前列待读论文。 -->

## 流式视频理解 · 全链路时间轴 {#pipeline}

<StreamingPaperTimeline />

## 已读论文 · 方法脑图 {#mindmap}

<div class="recall-map" role="group" aria-label="流式视频理解已读论文脑图">
  <div class="root"><small>视觉 Token 预算有限</small><strong>怎样少算重复背景，又不漏掉短暂动作？</strong></div>
  <div class="fork">
    <section class="branch">
      <a class="paper" href="../#grt"><b>GRT <small>2025.09 ↗</small></b><span>推理时跳过没变的块</span></a>
      <div class="twigs">
        <div><b>选块</b>同位置比较 SSIM<br>关键帧完整保留，后续帧只编码变化的 RGB 块。</div>
        <div><b>训练</b>不额外训练<br>复用原有权重和空间位置，再合并相似场景的关键帧 Token。</div>
        <div><b>证据</b><a href="https://arxiv.org/pdf/2509.14199#page=9">表 3 · 门控消融</a><br>只开门控，准确率 11.52% → 14.51%；再合并场景，回落到 12.62%。</div>
        <div><b>局限</b>保留位置 ≠ 语义无损<br>删掉背景后，剩余块能看到的上下文也变了。</div>
      </div>
    </section>
    <section class="branch">
      <a class="paper" href="../../lmms-lab/onevision-encoder.html"><b>OneVision-Encoder <small>2026.02 ↗</small></b><span>从预训练起就适应稀疏输入</span></a>
      <div class="twigs">
        <div><b>选块</b>运动矢量 + 残差<br>哪里在动？运动补偿后哪里仍预测不准？选出的仍是 RGB 块。</div>
        <div><b>训练</b>共享 ViT 混合预训练<br>3D-RoPE 保留时空位置，用聚类伪标签学习语义，再与 LLM 对齐。</div>
        <div><b>证据</b><a href="https://arxiv.org/pdf/2602.08683#page=12">表 4 · 同一编码器</a><br>同为 2,048 个 Patch，Diving48 提升 9.6 个百分点，Kinetics-400 只提升 0.1 个点。</div>
        <div><b>局限</b>表征更好 ≠ 端到端加速<br>省下的空间预算用在了更多时刻。</div>
        <div>
          <a class="paper" href="../../lmms-lab/llava-onevision-2.html"><strong>LLaVA-OneVision-2 <small>2026.05 ↗</small></strong><span>训练好的视觉塔怎么接入 Qwen3-8B？</span></a>
          <div class="twigs">
            <div><b>做法</b>用 MLP 接到 Qwen。按编码开销分段，选相邻 RGB 块拼成画布，保留原时空位置。</div>
            <div><b>训练</b>前三阶段普通抽帧，最后才对部分长视频引入 Codec。没有 RL。</div>
            <div><b>证据</b>128 帧预算下，跳绳周期定位 JumpScore +29.5，VideoMME-L-sub −0.1。</div>
            <div><b>个人判断</b>贡献偏工程整合，复杂度主要在视觉前端。仍依赖全视频统计，不能直接在线分配预算。</div>
          </div>
        </div>
      </div>
    </section>
  </div>
  <div class="bridge"><strong>从选 RGB 块到直接编码变化</strong>GRT 直接删块改变了输入分布。OneVision-Encoder 进一步问：能否让模型从训练时就适应这种输入？<br>两者最终都编码 RGB 块。既然已有运动矢量和残差，P 帧还需要回到 RGB 空间吗？</div>
  <section class="branch delta">
    <a class="paper" href="./cope-videolm.html"><b>CoPE-VideoLM <small>2026.02 ↗</small></b><span>关键帧用 196 个 RGB Token，后续每组变化用 4 个运动 Token + 4 个残差 Token。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>第一阶段解决「如何表达变化」</strong>
        <div class="twigs">
          <div><b>训练</b>冻结 SigLIP。用上一帧特征和 8 个 Δ-Token 预测当前帧特征，逐块计算 MSE。</div>
          <div><b>证据</b><a href="https://arxiv.org/pdf/2602.13191#page=18">表 H.2</a><br>先预训练再联合微调，PerceptionTest 从 63.45 升至 67.33。</div>
        </div>
      </div>
      <div class="branch">
        <strong>第二阶段解决「如何理解变化」</strong>
        <div class="twigs">
          <div><b>训练</b>丢弃两个辅助 Transformer。RGB 与 Δ-Token 交错输入，联合微调 Δ-Encoder 和 LLM。</div>
          <div><b>证据</b><a href="https://arxiv.org/pdf/2602.13191#page=18">表 H.3</a><br>推理时将 Δ-Token 置零，PerceptionTest 从 67.33 降至 64.41。</div>
        </div>
      </div>
    </div>
    <div class="twigs">
      <div><b>效率</b>OneVision-Encoder 在同预算下看更多时刻；CoPE 在同采样率下减少 Token。<a href="https://arxiv.org/pdf/2602.13191#page=12">图 4</a> 最紧凑配置首 Token 延迟 2.39s → 0.33s。</div>
      <div><b>局限</b>融合窗口和每组 8 个 Token 都固定。短促动作会不会被融合掉？</div>
    </div>
  </section>
  <div class="bridge"><strong>从「如何看」到「何时说」</strong>2.0 依赖全视频统计。改成持续观察后，每次判断是否开口，都需要调用完整的 LLM 吗？</div>
  <div class="fork">
    <section class="branch">
      <a class="paper" href="../../lmms-lab/llava-onevision-2-5.html"><b>LLaVA-OneVision-2.5 <small>2026.11 ↗</small></b><span>LLM 自己决定何时说、说什么</span></a>
      <div class="twigs">
        <div><b>在线感知</b>不等整段视频，每秒用一张 I 画布保留全景，一张 P 画布汇集变化。</div>
        <div><b>响应决策</b>预测下一个控制 Token：沉默、回答或解说。</div>
        <div><b>并行交互</b>回答时继续观察，回答完成后写回记忆。</div>
      </div>
    </section>
    <section class="branch">
      <a class="paper" href="./mage-vl.html"><b>Mage-VL <small>2026.07 ↗</small></b><span>Gate 决定何时说，LLM 决定说什么</span></a>
      <div class="twigs">
        <div><b>感知与回答</b>Gate 读累积感知记忆和历史决策；触发后，LLM 看最近 N 段画面和提示词。</div>
        <div><b>训练</b>Stage 5 仅训练 Gate。Caption 起点标 Speak，其余候选时刻标 Silent，用加权交叉熵。</div>
        <div><b>证据</b><a href="https://arxiv.org/pdf/2607.24904#page=21">表 6 · 足球解说</a><br>TriggerAcc 79.21%，F1 16.35%。沉默占多数，不能只看准确率。</div>
      </div>
    </section>
  </div>
  <div class="bridge"><strong>事件重要性不等于用户关心的重要性。</strong>Mage-VL 支持用户随时提问，但「自动解说进球」不等于「只在梅西进球时提醒我」。Gate 的训练公式没有显式引入用户指令。</div>
  <section class="branch delta">
    <a class="paper" href="../../lmms-lab/tilestream.html"><b>TileStream <small>2026.12 ↗</small></b><span>从「看哪里」到「看多仔细」，从「说不说」到「说多少」。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>输入端 · Tile Merging</strong>
        <div class="twigs">
          <div><b>固定规则</b>按 Bit-cost 合并低开销的相邻区域，再 Resize 到 32×32。保留完整视野，但会损失局部细节。</div>
          <div><b>篮球例子</b>背景 4 块合成 1 块，篮球保留 4 块。8 → 5 个视觉 Token。</div>
          <div><b>证据</b><a href="https://arxiv.org/pdf/2612.24502#page=7">表 3</a> 同为 256 帧，合并替代选块，StreamingBench 提升 5.12 个点。</div>
        </div>
      </div>
      <div class="branch">
        <strong>输出端 · Decision Token</strong>
        <div class="twigs">
          <div><b>模型学习</b>不像 Mage-VL 单设 Gate，LLM 每秒先预测沉默或速率档位，控制当前窗口的文本预算。</div>
          <div><b>时间线</b>第 k 秒收集画面、音频和提问；第 k+1 秒一边接收新输入，一边回答上一秒。</div>
          <div><b>局限</b>能控制输出量，不代表时机更准。OVO-Bench 主动响应比基座低 9.82 个点。</div>
        </div>
      </div>
    </div>
  </section>
  <div class="bridge"><strong>第三阶段 · 从减少输入冗余到复用计算</strong>先分开测 ViT 编码和 LLM Prefill 的耗时。即使复用了视觉特征，送给 LLM 的序列也未必变短。</div>
  <section class="branch delta">
    <a class="paper" href="./stc.html"><b>STC <small>2025.12 ↗</small></b><span>ViT 里少重算，LLM 前少输入。两步都不需要额外训练。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>Cacher · 哪些 Token 需要重算？</strong>
        <div class="twigs">
          <div><b>比较</b>当前帧与参考帧同位置的 Key，变化大的位置重算，静态位置复用缓存。</div>
          <div><b>例子</b>100 个位置只重算 25 个 Query，仍能看全部 100 个位置，输出仍有 100 个 Token。</div>
        </div>
      </div>
      <div class="branch">
        <strong>Pruner · 哪些 Token 值得送进 LLM？</strong>
        <div class="twigs">
          <div><b>比较</b>分别算到历史均值和当前帧均值的余弦距离，加权后取 Top-K。剪掉 70%，100 个只送 30 个。</div>
          <div><b>局限</b>偏离均值不等于刚刚出现。一直在场的人脸和刚举起的咖啡杯都可能得高分。</div>
        </div>
      </div>
    </div>
    <div class="twigs"><div><b>后续思考</b>能否用强化学习来选择 Token、做剪枝，而不只依赖手工距离规则？</div></div>
  </section>
  <div class="bridge"><strong>从单帧计算到长期记忆</strong>STC 研究一帧怎样少算、少传。CoTAC 再往前问「要不要采这帧」，往后问「已经传进来的内容怎么存」。</div>
  <section class="branch delta">
    <a class="paper" href="./cotac.html"><b>CoTAC <small>2026.12 ↗</small></b><span>动态地采样，分类地筛选，有区别地记忆。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>输入端 · 每秒流入多少？</strong>
        <div class="twigs">
          <div><b>选帧</b>Bit Pool 判断是否值得看，Token 余额决定能否采样。I 帧始终保留。</div>
          <div><b>剪枝</b>ViT 后分类筛选：老师的手在动，公式静止但重要，空白墙壁只留代表。</div>
        </div>
      </div>
      <div class="branch">
        <strong>记忆端 · 历史能存多少？</strong>
        <div class="twigs">
          <div><b>静态</b>同一位置的重复内容去重。</div>
          <div><b>动态</b>压缩动作序列，尽量保留起止和关键变化。实验中视觉 KV 预算为 6,000 个 Token。</div>
        </div>
      </div>
    </div>
  </section>
  <div class="bridge"><strong>第四阶段 · 视觉记忆按什么单位组织？</strong>STC 给 Token 打分，CoTAC 按内容类型管理。能否把同一个物体在不同时间的观测串起来？</div>
  <section class="branch delta">
    <a class="paper" href="./objectstream.html"><b>ObjectStream <small>2026.07 ↗</small></b><span>实体、变化、当下：以物体为中心保存视觉证据。</span></a>
    <div class="twigs">
      <div><b>空间 · LOAM</b>显著块按空间连通性聚成候选物体，跨帧匹配后，每条轨迹独立选代表 Token。</div>
      <div><b>时序 · OCTR</b>同一物体变化突然增大时，额外保留事件附近的原始 Token，记住杯子被拿起的瞬间。</div>
      <div><b>窗口 · RVGW</b>在线实验完整保留最近 8 帧，回答杯子现在在哪里。</div>
      <div><b>证据</b>相比 Qwen2.5-VL-7B，实时感知 +10.0 个点；相比 Patch Top-K，表 4 得分只高 0.5 个点，首 Token 延迟从 16.223 秒降到 6.697 秒。</div>
    </div>
  </section>
  <div class="bridge"><strong>历史特征用来复用，还是用来判断新颖性？</strong>STC-Cacher 用缓存补回静态位置。SVP 担心旧特征已经过时，用历史做比较，让冗余块退出后续计算。</div>
  <section class="branch delta">
    <a class="paper" href="./streamvit-prune.html"><b>StreamViT-Prune <small>2026.12 ↗</small></b><span>ViT 内渐进剪枝，Projector 后按空间位置聚合。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>视觉编码 · 谁继续计算？</strong>
        <div class="twigs">
          <div><b>看重要性</b>其他 Token 有多关注它？从第 13 层起，每隔 4 层剪一次。</div>
          <div><b>看新颖性</b>与近两帧保留的最相似 Token 比，而非 STC-Pruner 的历史均值。一直在场的人脸可以重要但不新颖。</div>
        </div>
      </div>
      <div class="branch">
        <strong>LLM 输入 · 怎样保留空间覆盖？</strong>
        <div class="twigs">
          <div><b>80 → 20</b>先给每个非空区域一个名额，剩余名额按重要性分配，区域内加权池化。</div>
          <div><b>与 TileStream 对照</b>TileStream 在 ViT 前合并 RGB 区域，SVP 在投影之后聚合幸存的特征。</div>
        </div>
      </div>
    </div>
    <div class="twigs"><div><b>证据</b>表 3 的 10% 保留设置下，相比 STC，流式平均分 52.6 → 56.6，四帧 ViT 延迟 29.8 → 28.0 ms，但 GFLOPs 更高。</div></div>
  </section>
  <div class="bridge"><strong>第五阶段 · 能不能让模型自己学习记忆策略？</strong>用户还没提问时，怎么知道哪一帧值得留？</div>
  <section class="branch delta">
    <a class="paper" href="./svmemagent.html"><b>SVMemAgent <small>2026.09 ↗</small></b><span>选帧时看不到问题，训练时用问答反馈学习记住什么。</span></a>
    <div class="fork">
      <div class="branch">
        <strong>一次决策 · 留不留，替换谁？</strong>
        <div class="twigs">
          <div><b>Policy</b>196M 帧选择器，语义分支看内容，时间分支看时间覆盖。</div>
          <div><b>Action</b>先决定是否丢弃新帧；若保留，再选一个历史槽位替换。</div>
        </div>
      </div>
      <div class="branch">
        <strong>一次 Rollout · 走完一条记忆更新轨迹</strong>
        <div class="twigs">
          <div><b>Reward</b>谁还记得放钥匙的那一帧？冻结 VLM 根据最终记忆和问题，给正确答案算平均对数概率。</div>
          <div><b>证据</b>表 4 中，在启发式冷启动基础上加 GRPO，两种下游模型综合平均分均提高 0.8 个点。</div>
        </div>
      </div>
    </div>
  </section>
  <div class="bridge"><strong>从记忆策略到响应策略</strong>SVMemAgent 的 Rollout 是一串记忆更新；下面两篇的 Rollout 是一串沉默和回答。一次答对、一次重复，该怎么学？</div>
  <div class="fork">
    <section class="branch">
      <a class="paper" href="./streampro.html"><b>StreamPro <small>2026.05 ↗</small></b><span>Reward：整段交互应该得几分？</span></a>
      <div class="twigs">
        <div><b>单次匹配</b>时机和语义取平均，多报、漏报都扣分。</div>
        <div><b>整段质量</b>看回答粒度、顺序和关键事件覆盖。多粒度评分最终汇成轨迹分数。</div>
        <div><b>证据</b>4B 模型在 StreamPro-Bench 上从 SFT 的 19.8 提升到 GRPO 的 32.8。</div>
      </div>
    </section>
    <section class="branch">
      <a class="paper" href="./turnwise.html"><b>TurnWise <small>2026.11 ↗</small></b><span>Advantage：应该把功劳分给哪一轮？</span></a>
      <div class="twigs">
        <div><b>问题</b>第 3 秒答对，第 4 秒重复。整条轨迹高于均分，重复提醒也可能被奖励。</div>
        <div><b>逐轮比较</b>总分 8，若从第 4 秒起沉默能得 10。用剩余收益 −2 做同轮组内比较。</div>
        <div><b>权重</b>先在轮内平均，再跨轮平均，避免长回答压过沉默决策。</div>
      </div>
    </section>
  </div>
  <div class="fork questions">
    <section class="branch">
      <a class="paper" href="../rl-post-training.html#codec-opsd"><b>变化大就值得看吗？ ↗</b><span>树叶晃动可能比交通灯变色更显眼，但对任务未必更重要。</span></a>
    </section>
    <section class="branch">
      <a class="paper" href="../#研究方向脑图"><b>没有未来帧，预算怎么分？ ↗</b><span>整段视频可以全局排 Top-K；直播时，模型不知道最重要的动作何时出现。</span></a>
    </section>
  </div>
</div>

::: details 用跳水视频回忆：同样 2,048 个 Token，8 帧和 64 帧差在哪？
要分辨空中翻转动作，**8 帧 × 256 块**和**64 帧 × 平均 32 块**都是 2,048 个 Token。前者看清少数时刻的整个泳池，后者把更多预算留给身体姿态的连续变化。这里的 32 是全片平均值，不是每帧固定配额。
:::

<style scoped>
:global(.streaming-overview .VPDoc .content-container) { --measure: 1080px; }
.recall-map { container-type: inline-size; margin: 28px 0; font-size: 14px; line-height: 1.6; --ink: var(--vp-c-brand-1); --wire: color-mix(in srgb, var(--ink) 52%, var(--vp-c-divider)); }
.root, .paper, .bridge { display: grid; gap: 3px; text-align: center; border-radius: 12px; padding: 12px; }
.root { width: fit-content; margin: auto; padding-inline: 20px; color: var(--vp-c-white); background: var(--vp-c-brand-3); font-size: 16px; }
.root small { font-size: 12px; opacity: .9; }
.fork { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); position: relative; padding-top: 36px; }
.fork::before, .fork::after, .branch::before, .twigs > div::before, .twigs > div::after { content: ''; position: absolute; pointer-events: none; }
.fork::before { left: 50%; top: 0; height: 18px; border-left: 2px solid var(--wire); }
.fork::after { left: 25%; right: 25%; top: 17px; height: 18px; border: 2px solid var(--wire); border-bottom: 0; border-radius: 14px 14px 0 0; }
.branch { margin: 0 3%; position: relative; --line: color-mix(in srgb, var(--ink) 54%, var(--vp-c-divider)); }
.branch:nth-child(2) { --ink: var(--vp-c-green-1); }
.recall-map .paper { color: var(--ink); background: color-mix(in srgb, var(--ink) 8%, var(--vp-c-bg)); border: 1px solid var(--line); text-decoration: none; font-size: 16px; }
.recall-map .paper:is(:hover, :focus-visible) { outline: 2px solid var(--ink); outline-offset: 2px; }
.paper small { font-size: 12px; font-weight: 400; white-space: nowrap; color: var(--vp-c-text-2); }
.paper span { font-size: 13px; color: var(--vp-c-text-1); }
.twigs > div { position: relative; margin-left: 12px; padding: 15px 0 0 22px; color: var(--vp-c-text-2); }
.twigs > div::before { left: 0; top: 0; bottom: 0; border-left: 2px solid var(--line); }
.twigs > div:last-child::before { bottom: auto; height: 17px; }
.twigs > div::after { top: 16px; left: 0; height: 10px; width: 15px; border: solid var(--line); border-width: 0 0 2px 2px; border-bottom-left-radius: 10px; }
.twigs b, .twigs a { color: var(--ink); }
.twigs b { margin-right: 9px; }
.bridge { margin: 24px auto 0; max-width: 490px; background: var(--vp-c-bg-soft); }
.delta { margin: 0; padding-top: 24px; --ink: var(--vp-c-purple-1); }
.delta::before { left: 50%; top: 0; height: 24px; border-left: 2px solid var(--wire); }
.delta .branch strong { display: block; text-align: center; color: var(--ink); }
.questions .paper { font-size: 14px; height: 100%; }
@container (max-width: 540px) {
  .fork { display: block; padding: 0 0 0 20px; }
  .fork::before, .fork::after { display: none; }
  .branch { margin: 0; padding-top: 20px; }
  .fork > .branch::before { top: 0; left: -14px; height: 48px; width: 14px; border: solid var(--line); border-width: 0 0 2px 2px; border-bottom-left-radius: 12px; }
  .fork > .branch:not(:last-child)::after { content: ''; position: absolute; top: 0; bottom: 0; left: -14px; border-left: 2px solid var(--line); }
  .root { width: 100%; }
}
</style>
