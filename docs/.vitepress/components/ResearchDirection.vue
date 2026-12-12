<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData, withBase } from 'vitepress'
import { reportFile, researchAssets } from '../lib/research-direction.mjs'
import ResearchCsv from './ResearchCsv.vue'
import paperStyle from './research-paper.css?inline'

const { isDark } = useData()
const panels = [
  { id: 'reading', href: '#research-reading', label: '阅读笔记' },
  { id: 'report', href: '#research-report', label: '完整原报告' },
  { id: 'csv', href: '#research-csv', label: '7 张数据表' },
] as const
const reportAnchors = new Set(['top', 'decision', 'trend', 'companies', 'bridges', 'contrast', 'checks', 'users', 'open', 'files', 'read', 'method'])
const csvAnchors = new Set(['research-csv', 'csv-heading', 'csv-file', 'csv-hint'])
const active = ref<(typeof panels)[number]['id']>('reading')
const openedReport = ref(false)
const openedCsv = ref(false)
const frame = ref<HTMLIFrameElement>()
const frameReady = ref(false)
const reportUrl = withBase(`${researchAssets}${reportFile}`)
let detachFrame: (() => void) | undefined

function syncTheme() {
  const root = frame.value?.contentDocument?.documentElement
  if (root) root.dataset.researchTheme = isDark.value ? 'dark' : 'light'
}

watch(isDark, syncTheme)

function hashId() {
  const fragment = window.location.hash.slice(1)
  try { return decodeURIComponent(fragment) } catch { return fragment }
}

function jumpToAnchor() {
  const id = hashId()
  if (!id) return
  const element = document.getElementById(id)
  if (element) {
    element.scrollIntoView({ block: 'start', behavior: 'instant' })
    return
  }
  const iframe = frame.value
  if (active.value !== 'report' || !iframe || !frameReady.value) return
  const target = iframe.contentDocument?.getElementById(id)
  if (!target) return

  const header = document.querySelector('.VPNavBar')
  const topInset = header?.getBoundingClientRect().bottom ?? 0
  window.scrollTo({
    top: window.scrollY + iframe.getBoundingClientRect().top + target.getBoundingClientRect().top - Math.max(0, topInset) - 12,
    behavior: 'instant',
  })
}

function connectFrame() {
  const iframe = frame.value
  const doc = iframe?.contentDocument
  const article = doc?.querySelector('article')
  if (!iframe || !doc || !article) return
  detachFrame?.()

  // Do not reveal the iframe before the standalone report has its page-specific reading theme.
  if (!doc.getElementById('research-paper-style')) {
    const style = doc.createElement('style')
    style.id = 'research-paper-style'
    style.textContent = paperStyle
    doc.head.append(style)
  }
  syncTheme()
  frameReady.value = true

  // Measure the article rather than the viewport; opening details or resizing reflows the original.
  const resize = () => {
    const height = Math.ceil(article.getBoundingClientRect().height)
    if (height) iframe.style.height = `${height}px`
  }
  const observer = new ResizeObserver(resize)
  observer.observe(article)
  resize()
  if (active.value === 'report') jumpToAnchor()

  function followLink(event: MouseEvent) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    const link = (event.target as Element | null)?.closest<HTMLAnchorElement>('a[href]')
    const href = link?.getAttribute('href')
    if (!href) return
    if (href.startsWith('#') && doc?.getElementById(href.slice(1))) {
      event.preventDefault()
      openHash(href)
    } else if (/^https?:\/\//i.test(href)) {
      event.preventDefault()
      window.open(href, '_blank', 'noopener,noreferrer')
    }
  }

  doc.addEventListener('click', followLink)
  detachFrame = () => {
    observer.disconnect()
    doc.removeEventListener('click', followLink)
  }
}

let anchorFrame = 0
function syncHash() {
  const id = hashId()
  if (id === 'research-report' || reportAnchors.has(id) || /^c(?:0[1-9]|1\d|20)$/.test(id)) {
    active.value = 'report'
    openedReport.value = true
  } else if (csvAnchors.has(id)) {
    active.value = 'csv'
    openedCsv.value = true
  } else {
    active.value = 'reading'
  }
  cancelAnimationFrame(anchorFrame)
  // Wait for the panel to render and for VitePress to restore scroll on Back/Forward.
  anchorFrame = requestAnimationFrame(() => { anchorFrame = requestAnimationFrame(jumpToAnchor) })
}

function openHash(href: string) {
  if (window.location.hash !== href) {
    window.history.replaceState({ ...window.history.state, scrollPosition: window.scrollY }, '')
    window.history.pushState({}, '', href)
  }
  const previous = active.value
  syncHash()
  if (active.value === previous) jumpToAnchor()
  else void nextTick(jumpToAnchor)
}

function followPanelLink(event: MouseEvent, href: string) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
  event.preventDefault()
  openHash(href)
}

onMounted(() => {
  window.addEventListener('hashchange', syncHash)
  syncHash()
})
onBeforeUnmount(() => {
  cancelAnimationFrame(anchorFrame)
  window.removeEventListener('hashchange', syncHash)
  detachFrame?.()
})
</script>

<template>
  <main class="research-page">
    <nav class="reader-nav reader-nav-start vp-raw" aria-label="研究方向调研">
      <a v-for="panel in panels" :key="panel.id" :href="panel.href"
        :aria-current="panel.id === active ? 'location' : undefined"
        @click="followPanelLink($event, panel.href)">{{ panel.label }}</a>
    </nav>
    <article v-show="active === 'reading'" id="research-reading" class="reader">
      <slot />
    </article>
    <section v-if="openedReport" v-show="active === 'report'" id="research-report" aria-label="完整原报告">
      <iframe
        ref="frame"
        class="report-frame"
        :class="{ 'report-frame-ready': frameReady }"
        :src="reportUrl"
        title="视频生成正在往哪里走？"
        sandbox="allow-same-origin allow-popups allow-popups-to-escape-sandbox"
        referrerpolicy="no-referrer"
        @load="connectFrame"
      ></iframe>
    </section>
    <div v-if="openedCsv" v-show="active === 'csv'">
      <ResearchCsv @initial-ready="active === 'csv' && syncHash()" />
    </div>
    <nav class="reader-nav reader-nav-end vp-raw" aria-label="文末导航">
      <a v-for="panel in panels" :key="panel.id" :href="panel.href"
        :aria-current="panel.id === active ? 'location' : undefined"
        @click="followPanelLink($event, panel.href)">{{ panel.label }}</a>
    </nav>
  </main>
</template>

<style scoped>
:global(.Layout:has(.research-page)) {
  color-scheme: light;
  --vp-c-bg: #fff;
  --vp-c-bg-alt: #fafafa;
  --vp-c-bg-soft: #f3f3f3;
  --vp-c-divider: #d9d9d9;
  --vp-c-text-1: #202020;
  --vp-c-text-2: #5c5c5c;
  --vp-c-brand-1: var(--vp-c-text-1);
  --vp-c-brand-2: var(--vp-c-text-2);
  --vp-nav-bg-color: var(--vp-c-bg);
  --vp-nav-screen-bg-color: var(--vp-c-bg);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
:global(.dark .Layout:has(.research-page)) {
  color-scheme: dark;
  --vp-c-bg: #191919;
  --vp-c-bg-alt: #202020;
  --vp-c-bg-soft: #242424;
  --vp-c-divider: #404040;
  --vp-c-text-1: #ededed;
  --vp-c-text-2: #b7b7b7;
}
:global(.Layout:has(.research-page) .VPNavBar) {
  background: var(--vp-c-bg);
  backdrop-filter: none;
}
:global(.Layout:has(.research-page) ::selection) { background: #80808040; }
.research-page { max-width: 1080px; margin: 0 auto; padding: 24px clamp(16px, 3vw, 28px) 56px; }
.reader, .reader-nav { max-width: 43rem; margin-inline: auto; }
.reader {
  width: min(100%, 41ic);
  font: 17px/1.95 var(--editorial-serif, serif);
  letter-spacing: .018em;
  overflow-wrap: break-word;
}
.reader :deep(h1) { font-size: clamp(28px, 4.3vw, 42px); font-weight: 700; line-height: 1.34; letter-spacing: 0; margin: 29px 0 20px; }
.reader :deep(h2) { font-size: clamp(21px, 2.6vw, 25px); font-weight: 650; line-height: 1.45; letter-spacing: 0; margin: 46px 0 14px; }
.reader :deep(p) { margin: 0 0 18px; }
.reader :deep(a:not(.header-anchor)), .reader-nav a { color: var(--vp-c-text-1); text-decoration: underline; text-underline-offset: .18em; }
.reader :deep(a:not(.header-anchor):hover), .reader-nav a:hover { text-decoration-thickness: 2px; }
.reader, .reader :deep(h1), .reader :deep(h2), #research-report { scroll-margin-top: calc(var(--vp-nav-height) + 14px); }
.reader-nav { display: flex; flex-wrap: wrap; gap: 4px 22px; padding-block: 7px; font-size: 14px; }
.reader-nav-start { border-bottom: 1px solid var(--vp-c-divider); }
.reader-nav-end { margin-top: 36px; border-top: 1px solid var(--vp-c-divider); }
.reader-nav a[aria-current='location'] { font-weight: 650; text-decoration: none; }
@media (max-width: 600px) {
  .reader { font-size: 16px; }
  .reader :deep(h1) { margin-top: 22px; }
}
.report-frame { display: block; width: 100%; height: 65vh; border: 0; visibility: hidden; background: var(--vp-c-bg); }
.report-frame-ready { visibility: visible; }
</style>
