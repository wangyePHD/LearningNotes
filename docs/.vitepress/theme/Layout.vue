<script setup lang="ts">
import { computed, nextTick, reactive, ref, watch } from 'vue'
import { inBrowser, useData } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import NoteMeta from '../components/NoteMeta.vue'
import RelatedNotes from '../components/RelatedNotes.vue'

const { frontmatter } = useData()
// 翻页时分别沿用书籍和普通笔记的选择。索引、首页及工具页不参与切换。
const modes = reactive({ book: true, note: false })
const kind = computed(() => frontmatter.value.pageClass === 'book' ? 'book' : 'note')
const isNote = computed(() => Boolean(frontmatter.value.type))
const reading = computed(() => isNote.value && modes[kind.value])

// 阅读时下滑让出页面，往回滑即可退出专注或搜索，不必回到很长的文章开头。
const hideHeader = ref(false)
if (inBrowser) {
  watch(reading, (active, _, onCleanup) => {
    hideHeader.value = false
    if (!active) return
    let last = window.scrollY
    const onScroll = () => {
      const y = window.scrollY
      if (y > 60 && Math.abs(y - last) < 8) return
      hideHeader.value = y > 60 && y > last
      last = y
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    onCleanup(() => window.removeEventListener('scroll', onScroll))
  }, { immediate: true })
}

// 切换版心会改变前面所有段落的高度。用导航下方第一个可见的正文块定位，
// 不用滚动百分比，也不依赖鼠标恰好落在文字上。
function readingAnchor() {
  if (!window.scrollY) return
  const blocks = document.querySelectorAll('.vp-doc :is(h1, h2, h3, p, li, tr, pre, figure, mjx-container[display])')
  for (const block of blocks) {
    const rect = block.getBoundingClientRect()
    if (rect.top >= window.innerHeight) break
    if (!rect.height || block.closest('.reading-contents')) continue
    if (rect.top >= 120 || rect.bottom >= window.innerHeight / 2) return { block, top: rect.top }
  }
}

async function toggleReading() {
  const anchor = readingAnchor()
  modes[kind.value] = !reading.value
  await nextTick()
  if (anchor) window.scrollBy(0, anchor.block.getBoundingClientRect().top - anchor.top)
}
</script>

<template>
  <DefaultTheme.Layout :class="{ 'is-reading': reading, 'hide-header': hideHeader }">
    <template #nav-bar-content-after>
      <button v-if="isNote" type="button" class="reading-toggle" @click="toggleReading">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true">
          <path d="M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1Zm0 0v14" />
        </svg>
        {{ reading ? '退出专注' : '专注阅读' }}
      </button>
    </template>
    <template #doc-before>
      <NoteMeta v-if="!reading" />
    </template>
    <template #doc-after>
      <NoteMeta v-if="reading" />
      <RelatedNotes />
    </template>
  </DefaultTheme.Layout>
</template>
