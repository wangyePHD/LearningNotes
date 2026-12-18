---
outline: false
---

# dLLM · 论文精读 Overview

[← dLLM 专区](../) ｜ [逐篇阅读清单](../coding-reading.md) ｜ [通用综述](../survey.md)

<!-- 按已读进度更新：把论文接到它回应的问题上，区分实验结果与解释；在读论文只呈现已讨论的内容。 -->

<div class="recall-map" role="group" aria-label="Coding dLLM 论文精读脑图">
  <div class="root"><small>01 · 起源与基础范式</small><strong>让 AR 模型改用扩散生成，原来会的还会吗？</strong></div>
  <section class="branch trunk">
    <a class="paper" href="../diffullama.html"><b>DiffuLLaMA <small>2024.10 ↗</small></b><span>从左到右续写，改成看上下文填空</span></a>
    <div class="fork">
      <div class="branch">
        <strong>怎么改？</strong>
        <div class="twigs">
          <div><b>视野</b><a href="../ar-to-diffusion.html#attention">双向 Attention</a><br>输入 A [M] [M] D E，能看右边的 D、E，但看不到答案 B、C。</div>
          <div><b>位置</b><a href="../ar-to-diffusion.html#shift-slices">保留 Shift</a><br>第 1、2 列分别预测 B、C。保留预测位置关系，不限定生成顺序。</div>
          <div><b>目标</b><a href="../ar-to-diffusion.html#training-step">掩码去噪</a><br>只对被遮住的原词计算加权交叉熵。</div>
        </div>
      </div>
      <div class="branch">
        <strong>能力保留了多少？</strong>
        <div class="twigs">
          <div><b>消融</b><a href="../diffullama.html#experiments">GPT2-M · 数学任务</a><br>保留 Shift，准确率从 34.5% 升到 49.7%。这不是 7B 的实测增益。</div>
          <div><b>代价</b><a href="../diffullama.html#ar-comparison">LLaMA 2 → DiffuLLaMA</a><br>TriviaQA 从 45.4 降到 18.5；数学微调后 GSM8K 从 58.6 升到 63.1。转换成功不等于全面超越。</div>
        </div>
      </div>
    </div>
  </section>
  <div class="bridge"><strong>换成代码模型，怎样用好任意顺序生成？</strong>下面两篇都从 Qwen2.5-Coder-7B 出发，是两条并行路线，彼此没有继承权重。</div>
  <div class="fork">
    <section class="branch">
      <a class="paper" href="../diffucoder.html"><b>DiffuCoder <small>2025.06 ↗</small></b><span>允许跳着写，模型真的会跳着写吗？</span></a>
      <div class="twigs">
        <div><b>训练</b><a href="../diffucoder.html#mid-training">两次 65B 的区别</a><br>HumanEval：扩散适配后 61.6 → 39.0；换精选代码做 Mid-training 后回到 67.1。</div>
        <div><b>顺序</b><a href="../diffucoder.html#ar-ness">Local / Global AR-ness</a><br>接着上一个词往右写，和优先填最左边的空，是两种不同的习惯。</div>
        <div><b>偏好</b><a href="../diffucoder.html#entropy-sink">Entropy Sink</a><br>紧挨 Prompt 的位置往往更有把握，按置信度填空也可能像 AR 一样从左往右写。</div>
        <div><b>探索</b><a href="../diffucoder.html#temperature-examples">同一段代码，两种温度</a><br>升温不仅改变选哪个词，还改变先填哪里。多试几次，有机会找到更多正确解。</div>
        <div><b>强化</b><a href="../diffucoder.html#policy-mask-alignment">Coupled-GRPO</a><br>生成完再评分。新旧策略共用全遮盖和一对互补掩码，评分条件对齐，但不重放原始轨迹。</div>
      </div>
    </section>
    <section class="branch">
      <a class="paper" href="../dream-coder.html"><b>Dream-Coder <small>2025.09 ↗</small></b><span>怎样把扩散代码模型训练好？</span></a>
      <div class="twigs">
        <div><b>预训练</b><a href="../dream-coder.html#cart-example">CART</a><br>同一句话里，有的空位左右都有线索，有的被一串空位包围。按附近可见词的距离分别加权。</div>
        <div><b>长度</b><a href="../dream-coder.html#padding">训练和推理分开处理</a><br>SFT 随机截断，减少无效填充；推理前期压低 PAD 分数，避免代码写到一半就结束。</div>
        <div><b>选题</b><a href="../dream-coder.html#difficulty-calibration">离线难度校准</a><br>Qwen 每题试答 8 次，8 次全对就删掉。经过质量过滤、去重和难度校准，留下 17K 道题。</div>
        <div><b>强化</b><a href="../dream-coder.html#informative-substitution">在线替换无效样本</a><br>根据当前 Rollout 的结果，用高 Advantage 样本的副本替换零 Advantage 样本。</div>
        <div><b>顺序</b><a href="../dream-coder.html#generation-patterns">三种生成轨迹</a><br>先搭框架、顺序补全、交错推理。样例展示了差异，还不能证明模型总能选到最优顺序。</div>
      </div>
    </section>
  </div>
  <div class="bridge"><strong>HumanEval 最后相差 9.7 个百分点，差距从哪一步拉开？</strong>看同一项指标，从 Base 一直跟到 RL。</div>
  <section class="branch trunk comparison">
    <a class="paper" href="../dream-coder.html#post-training-gap"><b>DiffuCoder 与 Dream-Coder <small>阶段对照 ↗</small></b><span>大部分差距在 SFT 后就已出现</span></a>
    <div class="fork">
      <div class="branch">
        <strong>DiffuCoder</strong>
        <div class="twigs">
          <div><b>Base</b>67.1</div>
          <div><b>SFT</b>72.0 · 436K 条样本</div>
          <div><b>RL</b>73.2 · 21K 道题</div>
        </div>
      </div>
      <div class="branch">
        <strong>Dream-Coder</strong>
        <div class="twigs">
          <div><b>Base</b>66.5</div>
          <div><b>SFT</b>约 79 · 5M 条样本</div>
          <div><b>RL</b>82.9 · 17K 道题</div>
        </div>
      </div>
    </div>
    <div class="twigs">
      <div><b>证据边界</b>约 79 来自 <a href="https://arxiv.org/pdf/2509.01142#page=5">Figure 2</a> 读图。数据量、训练方法和推理设置都不同，不能把 9.7 个点归给某一项技术。</div>
    </div>
  </section>
  <div class="bridge"><strong>02 · 预训练与模型架构</strong>如果固定数据和计算预算，扩散训练能比 AR 学到更多知识吗？</div>
  <section class="branch trunk">
    <a class="paper" href="../stable-diffcoder.html#motivation"><b>Stable-DiffCoder <small>2026.01 · 在读 ↗</small></b><span>同一道题换几种遮法，就一定能学得更好吗？</span></a>
    <div class="fork">
      <div class="branch"><strong>保留证据</strong><div class="twigs"><div><b>已知</b>a = 3，b = 4<br>预测 a + b 时，模型可以根据输入推出 7。</div></div></div>
      <div class="branch"><strong>遮掉证据</strong><div class="twigs"><div><b>已知</b>a = [M]，b = [M]<br>目标仍然是 7，但可见信息已不足以确定答案。</div></div></div>
    </div>
  </section>
</div>

<style scoped>
.recall-map {
  container-type: inline-size;
  margin: 28px 0;
  font-size: 14px;
  line-height: 1.6;
  --ink: var(--vp-c-brand-1);
  --wire: color-mix(in srgb, var(--ink) 52%, var(--vp-c-divider));
}
.root, .paper, .bridge { display: grid; gap: 3px; text-align: center; border-radius: 12px; padding: 12px; }
.root { width: fit-content; margin: auto; padding-inline: 20px; color: var(--vp-c-white); background: var(--vp-c-brand-3); font-size: 16px; }
.root small { font-size: 12px; opacity: .9; }
.branch { position: relative; margin: 0 3%; --line: color-mix(in srgb, var(--ink) 54%, var(--vp-c-divider)); }
.branch:nth-child(2) { --ink: var(--vp-c-green-1); }
.recall-map .paper { color: var(--ink); background: color-mix(in srgb, var(--ink) 8%, var(--vp-c-bg)); border: 1px solid var(--line); text-decoration: none; font-size: 16px; }
.recall-map .paper:is(:hover, :focus-visible) { outline: 2px solid var(--ink); outline-offset: 2px; }
.paper small { font-size: 12px; font-weight: 400; white-space: nowrap; color: var(--vp-c-text-2); }
.paper span { font-size: 13px; color: var(--vp-c-text-1); }
.trunk { margin: 0; padding-top: 24px; --ink: var(--vp-c-purple-1); }
.trunk .branch strong { display: block; text-align: center; color: var(--ink); }
.comparison .branch:first-child { --ink: var(--vp-c-brand-1); }
.fork { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); position: relative; padding-top: 36px; }
.fork::before, .fork::after, .branch::before, .twigs > div::before, .twigs > div::after { content: ''; position: absolute; pointer-events: none; }
.trunk::before { left: 50%; top: 0; height: 24px; border-left: 2px solid var(--wire); }
.fork::before { left: 50%; top: 0; height: 18px; border-left: 2px solid var(--wire); }
.fork::after { left: 25%; right: 25%; top: 17px; height: 18px; border: 2px solid var(--wire); border-bottom: 0; border-radius: 14px 14px 0 0; }
.twigs > div { position: relative; margin-left: 12px; padding: 15px 0 0 22px; color: var(--vp-c-text-2); }
.twigs > div::before { left: 0; top: 0; bottom: 0; border-left: 2px solid var(--line); }
.twigs > div:last-child::before { bottom: auto; height: 17px; }
.twigs > div::after { top: 16px; left: 0; height: 10px; width: 15px; border: solid var(--line); border-width: 0 0 2px 2px; border-bottom-left-radius: 10px; }
.twigs b, .twigs a { color: var(--ink); }
.twigs b { margin-right: 9px; }
.bridge { margin: 24px auto 0; max-width: 490px; background: var(--vp-c-bg-soft); }
@container (max-width: 540px) {
  .fork { display: block; padding: 0 0 0 20px; }
  .fork::before, .fork::after { display: none; }
  .fork > .branch { margin: 0; padding-top: 20px; }
  .fork > .branch::before { top: 0; left: -14px; height: 48px; width: 14px; border: solid var(--line); border-width: 0 0 2px 2px; border-bottom-left-radius: 12px; }
  .fork > .branch:not(:last-child)::after { content: ''; position: absolute; top: 0; bottom: 0; left: -14px; border-left: 2px solid var(--line); }
  .root { width: 100%; }
  .trunk .branch strong { text-align: left; }
}
</style>
