<script setup>
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../data/notes.data.ts'
import { GROUP_ORDER, compareGroupNotes } from '../lib/groups.mjs'

// 列出某个目录下的笔记（只含直接子文件；子专题由各自的索引页列出）。
// 笔记有 group 字段时按主题分组，顺序取自 GROUP_ORDER；groups 属性可以显式覆盖。
// 排版参考 natolambert.com 的列表：链接 + 一句话 + 右侧日期，不做三列表格。
const props = defineProps({
  folder: { type: String, required: true },
  groups: { type: Array, default: () => [] }
})

const items = computed(() => notes.filter(n => n.dir === props.folder).sort(compareGroupNotes))

const sections = computed(() => {
  const order = props.groups.length
    ? props.groups
    : [...new Set([...(GROUP_ORDER[props.folder] ?? []), ...items.value.map(n => n.group).filter(Boolean)])]
  const ungrouped = items.value.filter(n => !n.group)
  const grouped = order
    .map(name => ({ name, items: items.value.filter(n => n.group === name) }))
    .filter(section => section.items.length)
  return [{ name: '', items: ungrouped }, ...grouped]
})
</script>

<template>
  <div class="note-list">
    <p v-if="!items.length" class="note-list-empty">暂无笔记。</p>
    <template v-for="section in sections" :key="section.name">
      <h3 v-if="section.name">{{ section.name }}</h3>
      <ul v-if="section.items.length" class="note-rows">
        <li v-for="n in section.items" :key="n.url">
          <div class="row-head">
            <a :href="withBase(n.url)" class="row-title">{{ n.title }}</a>
            <span class="row-date">{{ n.date }}</span>
          </div>
          <p class="row-summary">{{ n.summary }}</p>
          <p v-if="n.models.length || n.statusLabel" class="row-meta">
            <span v-if="n.models.length">{{ n.models.join(' · ') }}</span>
            <span v-if="n.statusLabel">{{ n.statusLabel }}</span>
          </p>
        </li>
      </ul>
    </template>
  </div>
</template>

<style scoped>
.note-list {
  margin-top: 1.5rem;
  font-family: var(--editorial-sans);
}

.note-list :deep(h3) {
  margin-top: 2.6rem;
  margin-bottom: 0.4rem;
  font-family: var(--editorial-serif);
  font-size: 1.1rem;
  font-weight: 600;
}

.note-rows {
  margin: 0;
  padding: 0;
  list-style: none;
}

.note-rows > li {
  padding: 14px 0;
  border-bottom: 1px solid var(--vp-c-divider);
}

.row-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
}

.row-title {
  color: var(--vp-c-text-1);
  font-family: var(--editorial-serif);
  font-size: 1.02rem;
  font-weight: 600;
  line-height: 1.5;
  text-decoration: none;
}

.row-title:hover {
  color: var(--vp-c-brand-1);
  text-decoration: underline;
  text-underline-offset: 3px;
}

.row-date {
  flex-shrink: 0;
  color: var(--vp-c-text-3);
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  letter-spacing: 0.02em;
}

.row-summary {
  margin: 4px 0 0;
  color: var(--vp-c-text-2);
  font-size: 0.86rem;
  line-height: 1.75;
}

.row-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin: 6px 0 0;
  color: var(--vp-c-text-3);
  font-size: 0.74rem;
}

.note-list-empty {
  color: var(--vp-c-text-3);
}

@media (max-width: 640px) {
  .row-head {
    flex-direction: column;
    gap: 2px;
  }
}
</style>
