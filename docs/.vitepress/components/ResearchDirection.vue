<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData, withBase } from 'vitepress'
import { reportFile, researchAssets } from '../lib/research-direction.mjs'
import ResearchCsv from './ResearchCsv.vue'
import paperStyle from './research-paper.css?inline'

const { isDark } = useData()
const frame = ref<HTMLIFrameElement>()
const frameReady = ref(false)
const reportUrl = withBase(`${researchAssets}${reportFile}`)
let detachFrame: (() => void) | undefined

function syncTheme() {
  const root = frame.value?.contentDocument?.documentElement
  if (root) root.dataset.researchTheme = isDark.value ? 'dark' : 'light'
}

watch(isDark, syncTheme)

function jumpToAnchor() {
  const iframe = frame.value
  const hash = window.location.hash
  if (hash === '#research-csv') {
    document.getElementById('research-csv')?.scrollIntoView({ block: 'start', behavior: 'instant' })
    return
  }
  if (!iframe || !hash) return
  const target = iframe.contentDocument?.getElementById(hash.slice(1))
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
  const resize = () => { iframe.style.height = `${Math.ceil(article.getBoundingClientRect().height)}px` }
  const observer = new ResizeObserver(resize)
  observer.observe(article)
  resize()
  syncHash()

  function followLink(event: MouseEvent) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    const link = (event.target as Element | null)?.closest<HTMLAnchorElement>('a[href]')
    const href = link?.getAttribute('href')
    if (!href) return
    if (href.startsWith('#') && doc?.getElementById(href.slice(1))) {
      event.preventDefault()
      if (window.location.hash !== href) {
        window.history.pushState(window.history.state, '', href)
      }
      jumpToAnchor()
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
  cancelAnimationFrame(anchorFrame)
  // Let VitePress restore the outer route's scroll position first when going back or forward.
  anchorFrame = requestAnimationFrame(() => { anchorFrame = requestAnimationFrame(jumpToAnchor) })
}

onMounted(() => {
  window.addEventListener('hashchange', syncHash)
  // The static iframe may already be loaded before VitePress hydrates the page.
  connectFrame()
})
onBeforeUnmount(() => {
  cancelAnimationFrame(anchorFrame)
  window.removeEventListener('hashchange', syncHash)
  detachFrame?.()
})
</script>

<template>
  <main class="research-page">
    <div class="research-bar">
      <span id="research-report">研究方向调研</span>
      <a href="#research-csv">查看配套 CSV ↓</a>
    </div>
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
    <ResearchCsv @initial-ready="syncHash" />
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
.research-page { max-width: 1080px; margin: 0 auto; padding: 24px clamp(12px, 3vw, 28px) 56px; }
.research-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px 16px; margin-bottom: 12px; }
.research-bar span { font-size: 14px; font-weight: 600; color: var(--vp-c-text-2); scroll-margin-top: calc(var(--vp-nav-height) + 16px); }
.research-bar a { font-size: 14px; color: var(--vp-c-text-1); text-decoration: underline; text-underline-offset: 3px; }
.report-frame { display: block; width: 100%; height: 65vh; border: 0; visibility: hidden; background: var(--vp-c-bg); }
.report-frame-ready { visibility: visible; }
</style>
