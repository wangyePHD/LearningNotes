<script setup>
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../data/notes.data.ts'

const expanded = ref(false)
const recent = computed(() => notes.slice(0, expanded.value ? 8 : 4))

const linkRows = [
  {
    label: '研究领域',
    links: [
      { text: '视频模型', href: '/domains/video/' },
      { text: '图像与视觉', href: '/domains/vision/' },
      { text: '语言与推理', href: '/domains/llm/' },
      { text: '多模态', href: '/domains/multimodal/' },
      { text: 'AIGC 强化学习', href: '/domains/rl-aigc/' },
      { text: '智能体', href: '/domains/agent/' },
      { text: 'RSI', href: '/domains/rsi/' },
      { text: '蒸馏专题', href: '/domains/distillation/' }
    ]
  },
  {
    label: '外部',
    links: [
      { text: '个人学术主页', href: 'https://wangyephd.github.io/' },
      { text: 'GitHub', href: 'https://github.com/wangyephd' },
      { text: 'StyleX-Research', href: 'https://github.com/StyleX-Research' },
      { text: 'PaperABC', href: 'https://space.bilibili.com/1127990326' }
    ]
  }
]

const researchAreas = [
  { title: '视频模型 (Video Intelligence)', href: '/domains/video/', description: 'Spatio-Temporal Attention 时空复杂度推导、3D Causal VAE、Video DiT 架构演进与时空物理一致性。' },
  { title: '图像与视觉 (CV & Image)', href: '/domains/vision/', description: 'ControlNet 空间结构可控生成原理解析、Zero-Conv 数学稳定性证明、风格迁移与定制生成。' },
  { title: '语言模型与推理 (LLM)', href: '/domains/llm/', description: 'DeepSeek-R1 慢思考涌现机制、GRPO 组相对策略优化数学目标、强化学习自省与思维链。' },
  { title: '多模态与对齐 (Multimodal)', href: '/domains/multimodal/', description: 'CLIP 跨模态双塔对比学习、InfoNCE 对称损失推导、统一理解与生成表征对齐。' },
  { title: 'AIGC 强化学习后训练 (RL for AIGC)', href: '/domains/rl-aigc/', description: '扩散/流模型后训练全闭环：Reward 覆盖率与鲁棒性、Rubric checklist 自动生产、one-sided veto 反 hacking、LoRA soup 权重集成、Prompt 过滤与评测协议。' },
  { title: '智能体系统与工具编排 (Agent)', href: '/domains/agent/', description: 'Agent Loop 形式化为受控马尔可夫链、结构化输出 q^n 可靠性契约、AoT 依赖图拓扑调度与关键路径分析。' },
  { title: 'RSI：递归自我改进', href: '/domains/rsi/', description: 'RSI 论文笔记：通俗理解、方法模块与代码、实验结果和消融分析。' },
  { title: '蒸馏专题 (OPD / OPSD)', href: '/domains/distillation/', description: 'On-Policy Distillation 与 On-Policy Self-Distillation：跨范式 teacher（AR-VLM / 连续流）到离散扩散 student 的分布对齐、teacher-refined on-policy 目标、同权重不同 view 的 stop-grad 自蒸馏。' },
  { title: '通用理论基石 (Foundations)', href: '/foundations/', description: 'Transformer 点积注意力方差推导、Flow Matching 连续流生成动力学 ODE 求解。' },
  { title: '算力基建与系统 (Infra)', href: '/infra/', description: 'CUDA 显存层级带宽延迟分析、Roofline 瓶颈判定、vLLM PagedAttention 高并发吞吐优化。' },
  { title: '实战项目与复现 (Projects)', href: '/projects/', description: '开源视频生成模型（Wan2.1）8 卡集群本地复现报告、LLM 7B 模型 LoRA 微调显存与吞吐实测。' },
  { title: '标签穿透矩阵 (Tag Matrix)', href: '/tags/', description: '打破目录隔离，通过 #DiT、#Diffusion、#Attention 等多维技术标签穿透全库聚合联想。' },
  { title: '科研 Idea 灵感池 (Idea Sandbox)', href: '/ideas/', description: '专属脑洞自留地，记录关于跨模态生成、RL 视频时序平滑度、Flow Matching 速度场曲率等奇思妙想。' },
  { title: '研习复盘时光机 (Weekly Reviews)', href: '/reviews/', description: '由 AI Agent 自动提炼归纳的每周/阶段性学术综述，串联跨模态公式推导与实验深度复盘。' }
]

const tips = [
  { label: '快捷检索', text: '任意页面按 Cmd + K（Windows 下 Ctrl + K）呼出全文搜索，毫秒级模糊匹配公式变量、算法名与代码段。' },
  { label: 'AI 协同', text: '呼叫本地 Agent 精读论文时，直接说：「精读这篇论文，提取 LaTeX 公式并存入 docs/domains/video/」。' },
  { label: '双端同步', text: '本地 git push 后，GitHub Actions 在 30 秒内完成构建与上线，线上端只读防手滑。' },
  { label: '开放格式', text: '底层 100% 纯 Markdown 文本 + Git 版本控制，不绑定任何商业专有格式。' }
]

const isExternal = href => !href.startsWith('/')
</script>

<template>
  <main class="home-profile">
    <section class="profile">
      <img class="avatar" :src="withBase('/avatar.jpeg')" alt="Ye Wang (王冶)" width="485" height="550" />
      <header>
        <h1 class="name"><em>Ye Wang</em><span lang="zh">王冶</span></h1>
        <p class="role">在研 · Ph.D. Candidate<span> · </span>AI / 计算机视觉</p>
      </header>
      <p class="bio">
        聚焦<strong>可控视觉内容生成与编辑 (Controllable Visual Synthesis)</strong>、<strong>视频生成 (Video DiT)</strong>、<strong>统一理解与生成</strong>及<strong>大模型推理与算力优化</strong>。
      </p>
      <dl>
        <div v-for="row in linkRows" :key="row.label" class="link-row">
          <dt>{{ row.label }}</dt>
          <dd>
            <a v-for="link in row.links" :key="link.href"
              :href="withBase(link.href)"
              :target="isExternal(link.href) ? '_blank' : undefined"
              :rel="isExternal(link.href) ? 'noopener' : undefined"
            >{{ link.text }}</a>
          </dd>
        </div>
      </dl>
    </section>

    <section class="updates">
      <header>
        <h2>最近更新</h2>
        <button v-if="notes.length > 4" type="button" :aria-expanded="expanded" aria-controls="recent" @click="expanded = !expanded">
          {{ expanded ? '收起' : '更多更新' }}
        </button>
      </header>
      <ul id="recent" class="recent">
        <li v-for="n in recent" :key="n.url">
          <a :href="withBase(n.url)">{{ n.title }}</a>
          <time :datetime="n.date">{{ n.date }}</time>
          <p>{{ n.summary }}</p>
        </li>
      </ul>
    </section>

    <details>
      <summary>研究领域与板块</summary>
      <ul class="areas">
        <li v-for="area in researchAreas" :key="area.href">
          <a :href="withBase(area.href)">{{ area.title }}</a>
          <p>{{ area.description }}</p>
        </li>
      </ul>
    </details>

    <details>
      <summary>使用提示</summary>
      <ul class="tips">
        <li v-for="tip in tips" :key="tip.label">
          <strong>{{ tip.label }}</strong>
          <span>{{ tip.text }}</span>
        </li>
      </ul>
      <p class="more">
        <a :href="withBase('/guide/')">完整使用指南</a>
        <span aria-hidden="true"> · </span>
        <a :href="withBase('/dashboard/')">研习仪表盘</a>
      </p>
    </details>
  </main>
</template>

<style scoped>
.home-profile {
  width: min(var(--home-width), 100% - 40px);
  margin: 0 auto 64px;
  font-family: var(--editorial-sans);
}

.profile,
.updates,
details {
  background: var(--vp-c-bg);
  padding: 26px 32px;
  border-radius: 8px;
}

.profile {
  display: grid;
  grid-template-columns: min(28%, 248px) minmax(0, 1fr);
  gap: 12px 32px;
  padding: 24px;
  margin-bottom: 14px;
}

.avatar {
  grid-row: 1 / 4;
  align-self: center;
  width: 100%;
  height: auto;
  aspect-ratio: 1;
  border-radius: 10px;
  object-fit: cover;
  object-position: center 28%;
}

.profile header {
  align-self: end;
}

.name {
  margin: 0;
  color: var(--vp-c-brand-1);
  font: italic 800 clamp(2rem, 4vw, 2.6rem)/1.15 var(--editorial-sans);
  letter-spacing: -0.025em;
}

.name span {
  margin-left: 14px;
  color: var(--vp-c-text-1);
  font: 500 0.62em/1.3 var(--editorial-serif);
  white-space: nowrap;
}

.role {
  margin-top: 6px;
  color: var(--vp-c-text-2);
  font: 0.86rem/1.6 var(--editorial-sans);
  text-wrap: balance;
}

.bio {
  font-size: 1rem;
  line-height: 1.75;
  text-wrap: pretty;
}

dl {
  margin: 0;
}

.link-row {
  display: grid;
  grid-template-columns: 4em 1fr;
  gap: 16px;
  font-size: 0.9rem;
  line-height: 1.9;
}

.link-row + .link-row {
  margin-top: 4px;
}

dt {
  font-weight: 600;
}

dd {
  display: flex;
  flex-wrap: wrap;
  column-gap: 0.8em;
  margin: 0;
}

a, button {
  color: var(--vp-c-brand-1);
  text-underline-offset: 3px;
}

dd a {
  white-space: nowrap;
  text-decoration: underline;
  text-decoration-color: var(--vp-c-brand-soft);
}

a:hover, button:hover {
  text-decoration: underline;
  text-decoration-color: currentColor;
}

.updates {
  border-radius: 8px 8px 0 0;
}

.updates header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

h2, summary {
  font: 500 1.4rem/1.5 var(--editorial-serif);
}

button {
  padding: 6px 0 6px 12px;
  font-size: 0.86rem;
}

ul {
  display: grid;
  gap: 18px;
  margin: 16px 0 0;
  padding: 0;
  list-style: none;
}

.recent li {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: baseline;
  column-gap: 20px;
}

.recent a, .areas a {
  font: 600 1.06rem/1.5 var(--editorial-serif);
  text-wrap: pretty;
}

time {
  font: 0.75rem/1.6 var(--vp-font-family-mono);
  color: var(--vp-c-text-2);
}

li p, .tips li, .more {
  margin-top: 3px;
  color: var(--vp-c-text-2);
  font: 0.875rem/1.7 var(--editorial-sans);
}

.recent p {
  grid-column: 1 / -1;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
}

details {
  padding-block: 0;
  border-radius: 0;
}

details:last-child {
  padding-bottom: 10px;
  border-radius: 0 0 8px 8px;
}

summary {
  padding: 14px 0;
  cursor: pointer;
  border-top: 1px solid var(--vp-c-divider);
  font-size: 1.15rem;
}

summary::marker {
  color: var(--vp-c-text-2);
  font-size: 0.65em;
}

.areas {
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px 36px;
  margin: 6px 0 28px;
}

.tips {
  gap: 8px;
  margin: 0 0 16px;
}

.tips strong {
  margin-right: 10px;
  color: var(--vp-c-text-1);
}

.more {
  padding-bottom: 12px;
}

@media (max-width: 720px) {
  .home-profile {
    width: calc(100% - 24px);
  }

  .profile, .updates {
    padding: 20px;
  }

  .profile {
    grid-template-columns: 28% 1fr;
    grid-template-rows: auto;
    column-gap: 16px;
  }

  .avatar {
    grid-row: auto;
  }

  .profile header {
    align-self: center;
  }

  .name {
    font-size: clamp(1.32rem, 7vw, 2rem);
  }

  .name span {
    margin-left: 8px;
  }

  .role {
    font-size: 0.77rem;
  }

  .bio, dl {
    grid-column: 1 / -1;
  }

  .bio {
    text-wrap: balance;
  }

  .link-row {
    font-size: 0.84rem;
    gap: 10px;
  }

  .recent li, .areas {
    grid-template-columns: minmax(0, 1fr);
  }

  time {
    grid-row: 1;
    font-size: 0.71rem;
  }

  details {
    padding-inline: 20px;
  }
}

@media (max-width: 480px) {
  .role span {
    display: block;
    font-size: 0;
  }
}
</style>
