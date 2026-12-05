<script setup>
import { computed } from 'vue'
import { useData } from 'vitepress'
import { TYPE_LABEL, STATUS_LABEL } from '../lib/tags.mjs'

// 笔记页顶部的元信息（类型、状态、标签、日期），来自 frontmatter 与 git 历史。
// 没有 type 的页面（索引页等）不显示。排版参考 Interconnects 的作者行：一行小字，不做徽章。
const { frontmatter, page } = useData()
const meta = computed(() => frontmatter.value)

const updated = computed(() => {
  const ts = page.value.lastUpdated
  if (!ts) return ''
  const d = new Date(ts)
  const pad = n => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
})
</script>

<template>
  <p v-if="meta.type" class="note-meta">
    <span class="note-meta-type">{{ TYPE_LABEL[meta.type] ?? meta.type }}</span>
    <span v-if="meta.status" class="note-meta-item">{{ STATUS_LABEL[meta.status] }}</span>
    <span v-for="tag in meta.tags ?? []" :key="tag" class="note-meta-tag">#{{ tag }}</span>
    <span v-if="updated" class="note-meta-date">{{ updated }}</span>
  </p>
</template>

<style scoped>
.note-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 14px;
  margin: 0 0 28px;
  color: var(--vp-c-text-3);
  font-family: var(--editorial-sans);
  font-size: 12px;
  line-height: 1.6;
}

.note-meta-type {
  color: var(--vp-c-text-2);
  font-weight: 650;
  letter-spacing: 0.08em;
}

.note-meta-tag {
  color: var(--vp-c-brand-1);
}

.note-meta-date {
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  letter-spacing: 0.02em;
}
</style>
