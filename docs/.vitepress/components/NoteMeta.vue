<script setup>
import { computed } from 'vue'
import { useData } from 'vitepress'
import { TYPE_LABEL, STATUS_LABEL } from '../lib/tags.mjs'
import { useCurrentNote } from '../composables/currentNote'

// 笔记页顶部的元信息：所属板块 · 分组 · 类型 · 状态 · 标签 · 日期。
// 排版参考 Interconnects 的作者行：一行小字，不做徽章。索引页等没有 type 的页面不显示。
const { frontmatter } = useData()
const note = useCurrentNote()

const meta = computed(() => {
  if (note.value) return note.value
  const fm = frontmatter.value
  return fm.type ? { type: fm.type, status: fm.status ?? '', tags: fm.tags ?? [], date: '' } : null
})

const updated = computed(() => {
  const d = meta.value?.date
  if (!d) return ''
  const [y, m, day] = d.split('-')
  return `${y}-${m}-${day}`
})
</script>

<template>
  <p v-if="meta" class="note-meta">
    <span v-if="meta.domain" class="note-meta-place">{{ meta.domain }}<template v-if="meta.group"> · {{ meta.group }}</template></span>
    <span class="note-meta-type">{{ TYPE_LABEL[meta.type] ?? meta.type }}</span>
    <span v-if="meta.status" class="note-meta-item">{{ STATUS_LABEL[meta.status] }}</span>
    <span v-for="tag in meta.tags" :key="tag" class="note-meta-tag">#{{ tag }}</span>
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

.note-meta-place {
  color: var(--vp-c-text-2);
  font-weight: 650;
}

.note-meta-type {
  letter-spacing: 0.06em;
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
