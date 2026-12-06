---
type: survey
tags: ['LLM', 'RL', 'Fine-tuning', 'DPO', 'GRPO', 'Distillation', 'Infra']
status: reading
summary: '先建全景 → 啃透算法防崩 → 吃透 2026 在线蒸馏 → 落地工程基建'
group: '后训练方法与评测'
related: ['/domains/llm/nathan-lambert-cornell-post-training', '/domains/llm/rlhf-book/03-training-overview', '/domains/llm/mercor-skyrl-agent-rl']
---

# 大语言模型工业界后训练技术方案

## 学习计划

<ul class="study-todos">
  <li><input type="checkbox" disabled aria-label="未完成"><span><strong>Day 1–2｜建立全景：</strong>Nathan Lambert 康奈尔 Slides → Baseten → Hugging Face；画一张后训练管线图。</span></li>
  <li><input type="checkbox" disabled aria-label="未完成"><span><strong>Day 3–6｜RL 防坍塌：</strong>DeepSeek-R1 / V4、DAPO、GSPO、CISPO、Dr. GRPO；对照 DiffusionART。</span></li>
  <li><input type="checkbox" disabled aria-label="未完成"><span><strong>Day 7–9｜在线蒸馏：</strong>VESSL AI、Thinking Machines Lab、MIT HAN Lab；读 OPD / OPSD / MOPD，对照视觉 Rubrics。</span></li>
  <li><input type="checkbox" disabled aria-label="未完成"><span><strong>Day 10–14｜工程基建：</strong>Microsoft AI、GLM-5 / Kimi、FP4 训练、veRL / OpenRLHF；看异步 Rollout、训推对齐和 Agentic RL。</span></li>
</ul>

## 阅读脑图

<ul class="reading-map" aria-label="阅读资料">
  <li><a href="./nathan-lambert-cornell-post-training.html">Pushing Frontiers in Open Language Model Post-Training</a></li>
  <li><a href="./mercor-skyrl-agent-rl.html">Training frontier knowledge work agents: A 397B RL training guide with SkyRL</a></li>
</ul>

<style scoped>
.study-todos, .reading-map {
  list-style: none;
  padding-left: 0;
}
.study-todos > li {
  display: flex;
  align-items: baseline;
  gap: .55rem;
}
.study-todos input { flex: none; }
.reading-map > li {
  position: relative;
  padding: .4rem 0 .4rem 1.6rem;
  margin: 0;
}
.reading-map > li::before {
  content: '';
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  border-left: 1px solid var(--vp-c-divider);
}
.reading-map > li:first-child::before { top: 50%; }
.reading-map > li:last-child::before { bottom: 50%; }
.reading-map > li::after {
  content: '';
  position: absolute;
  top: 50%;
  left: 0;
  width: 1.6rem;
  border-top: 1px solid var(--vp-c-divider);
}
.reading-map a {
  display: inline-block;
  padding: .5rem .8rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .65rem;
  background: var(--vp-c-bg-soft);
  text-underline-offset: .18em;
}
</style>
