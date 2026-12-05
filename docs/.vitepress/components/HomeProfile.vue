<script setup>
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../data/notes.data.ts'

// 个人主页式首页。排版参考 natolambert.com：浅灰底 + 白色卡片、居中窄栏、
// 一段自我介绍、几行「标签 → 链接」、最近更新与入口清单。文字沿用原仪表盘的内容。

const recent = computed(() => notes.slice(0, 8))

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
    label: '基石与工程',
    links: [
      { text: '通用理论基石', href: '/foundations/' },
      { text: '算力与系统工程', href: '/infra/' },
      { text: '实战项目', href: '/projects/' }
    ]
  },
  {
    label: '日志',
    links: [
      { text: '每日 arXiv', href: '/daily-arxiv/' },
      { text: '研习复盘', href: '/reviews/' },
      { text: '研习白板', href: '/whiteboard/' }
    ]
  },
  {
    label: '工具',
    links: [
      { text: '标签矩阵', href: '/tags/' },
      { text: 'Idea 池', href: '/ideas/' },
      { text: '想学清单', href: '/want-to-learn/' },
      { text: '研习仪表盘', href: '/dashboard/' }
    ]
  },
  {
    label: '指南',
    links: [{ text: '系统使用与协作指南', href: '/guide/' }]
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

const resolveHref = href => (href.startsWith('/') ? withBase(href) : href)
const isExternal = href => !href.startsWith('/')
</script>

<template>
  <main class="home">
    <section class="card profile">
      <img class="avatar" :src="withBase('/avatar.jpeg')" alt="Ye Wang (王冶)" />
      <div class="profile-body">
        <h1 class="name"><em>Ye Wang</em><span class="name-cn">王冶</span></h1>
        <p class="role">在研 · Ph.D. Candidate · AI / 计算机视觉</p>
        <p class="bio">
          聚焦<strong>可控视觉内容生成与编辑 (Controllable Visual Synthesis)</strong>、<strong>视频生成 (Video DiT)</strong>、<strong>统一理解与生成</strong>及<strong>大模型推理与算力优化</strong>。
        </p>

        <dl class="link-rows">
          <div v-for="row in linkRows" :key="row.label" class="link-row">
            <dt>{{ row.label }}</dt>
            <dd>
              <template v-for="(link, i) in row.links" :key="link.href">
                <span v-if="i" class="sep" aria-hidden="true">·</span>
                <a
                  :href="resolveHref(link.href)"
                  :target="isExternal(link.href) ? '_blank' : undefined"
                  :rel="isExternal(link.href) ? 'noopener' : undefined"
                >{{ link.text }}</a>
              </template>
            </dd>
          </div>
        </dl>
      </div>
    </section>

    <section class="card">
      <h2>最近更新</h2>
      <ul class="recent">
        <li v-for="n in recent" :key="n.url">
          <span class="date">{{ n.date }}</span>
          <a :href="withBase(n.url)">{{ n.title }}</a>
          <span class="dash" aria-hidden="true">—</span>
          <span class="sum">{{ n.summary }}</span>
        </li>
      </ul>
    </section>

    <section class="card">
      <h2>研究领域与板块</h2>
      <ul class="areas">
        <li v-for="area in researchAreas" :key="area.href">
          <a :href="withBase(area.href)">{{ area.title }}</a>
          <p>{{ area.description }}</p>
        </li>
      </ul>
    </section>

    <section class="card">
      <h2>使用提示</h2>
      <ul class="tips">
        <li v-for="tip in tips" :key="tip.label">
          <strong>{{ tip.label }}</strong>
          <span>{{ tip.text }}</span>
        </li>
      </ul>
      <p class="more">
        <a :href="withBase('/guide/')">完整使用指南</a>
        <span class="sep" aria-hidden="true">·</span>
        <a :href="withBase('/dashboard/')">研习仪表盘</a>
      </p>
    </section>
  </main>
</template>

<style scoped>
.home {
  max-width: 780px;
  margin: 0 auto;
  padding: 40px 20px 72px;
  font-family: var(--editorial-sans);
}

.card {
  margin-bottom: 20px;
  padding: 30px 32px;
  border-radius: 10px;
  background: var(--vp-c-bg);
}

.card h2 {
  margin: 0 0 14px;
  color: var(--vp-c-text-1);
  font-family: var(--editorial-serif);
  font-size: 1.25rem;
  font-weight: 400;
  line-height: 1.4;
}

/* 个人卡片 */
.profile {
  display: flex;
  align-items: flex-start;
  gap: 28px;
}

.avatar {
  width: 136px;
  height: 136px;
  flex-shrink: 0;
  border-radius: 14px;
  object-fit: cover;
}

.profile-body {
  min-width: 0;
}

.name {
  margin: 0;
  color: var(--vp-c-brand-1);
  font-family: var(--editorial-sans);
  font-size: 1.75rem;
  font-weight: 800;
  letter-spacing: -0.01em;
  line-height: 1.2;
}

.name em {
  font-style: italic;
}

.name-cn {
  margin-left: 10px;
  color: var(--vp-c-text-1);
  font-size: 1.35rem;
  font-weight: 600;
}

.role {
  margin: 6px 0 12px;
  color: var(--vp-c-text-3);
  font-size: 0.76rem;
  letter-spacing: 0.04em;
}

.bio {
  margin: 0 0 16px;
  color: var(--vp-c-text-2);
  font-size: 0.92rem;
  line-height: 1.8;
}

.bio strong {
  color: var(--vp-c-text-1);
  font-weight: 600;
}

.link-rows {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px;
  margin: 0;
}

.link-row {
  display: flex;
  align-items: baseline;
  gap: 12px;
  font-size: 0.84rem;
  line-height: 1.75;
}

.link-row dt {
  width: 5.2em;
  flex-shrink: 0;
  color: var(--vp-c-text-1);
  font-weight: 650;
}

.link-row dd {
  margin: 0;
  color: var(--vp-c-text-3);
}

.link-row a {
  white-space: nowrap;
}

.link-row a,
.areas a,
.recent a,
.more a {
  color: var(--vp-c-brand-1);
  text-decoration: none;
}

.link-row a:hover,
.areas a:hover,
.recent a:hover,
.more a:hover {
  text-decoration: underline;
  text-underline-offset: 3px;
}

.sep {
  margin: 0 6px;
  color: var(--vp-c-text-3);
}

/* 最近更新 */
.recent,
.areas,
.tips {
  margin: 0;
  padding: 0;
  list-style: none;
}

.recent li {
  padding: 7px 0;
  font-size: 0.88rem;
  line-height: 1.7;
}

.recent .date {
  margin-right: 10px;
  color: var(--vp-c-text-3);
  font-family: var(--vp-font-family-mono);
  font-size: 0.72rem;
}

.recent .dash {
  margin: 0 6px;
  color: var(--vp-c-text-3);
}

.recent .sum {
  color: var(--vp-c-text-2);
}

/* 领域清单 */
.areas li {
  padding: 10px 0;
  border-top: 1px solid var(--vp-c-divider);
}

.areas li:first-child {
  border-top: 0;
}

.areas a {
  font-family: var(--editorial-serif);
  font-size: 1rem;
  font-weight: 600;
}

.areas p {
  margin: 3px 0 0;
  color: var(--vp-c-text-2);
  font-size: 0.84rem;
  line-height: 1.75;
}

/* 使用提示 */
.tips li {
  padding: 6px 0;
  color: var(--vp-c-text-2);
  font-size: 0.86rem;
  line-height: 1.8;
}

.tips strong {
  margin-right: 10px;
  color: var(--vp-c-text-1);
  font-weight: 650;
}

.more {
  margin: 14px 0 0;
  font-size: 0.82rem;
}

@media (max-width: 720px) {
  .home {
    padding: 20px 12px 48px;
  }

  .card {
    padding: 22px 20px;
  }

  .profile {
    flex-direction: column;
    gap: 18px;
  }

  .avatar {
    width: 96px;
    height: 96px;
  }

}
</style>
