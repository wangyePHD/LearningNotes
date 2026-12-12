<script setup>
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../data/notes.data.ts'
import { useCurrentNote } from '../composables/currentNote'

// 笔记页底部的「相关笔记」。不改动任何笔记正文：
// 1) frontmatter 的 related 优先，按写的顺序显示；
// 2) 不足 6 条时，用「同分组 + 共享标签」自动补齐。
const current = useCurrentNote()

const explicit = computed(() => {
  const cur = current.value
  if (!cur) return []
  return cur.related.map(url => notes.find(n => n.url === url)).filter(Boolean)
})

const auto = computed(() => {
  const cur = current.value
  if (!cur) return []
  const taken = new Set([cur.url, ...explicit.value.map(n => n.url)])
  return notes
    .filter(n => !taken.has(n.url))
    .map(n => {
      const shared = n.tags.filter(t => cur.tags.includes(t)).length
      const sameGroup = Boolean(n.group) && n.dir === cur.dir && n.group === cur.group
      const sameDir = n.dir === cur.dir
      return { n, score: shared + (sameGroup ? 3 : 0) + (sameDir ? 1 : 0) }
    })
    .filter(x => x.score >= 3)
    .sort((a, b) => b.score - a.score || b.n.date.localeCompare(a.n.date))
    .slice(0, Math.max(0, 6 - explicit.value.length))
    .map(x => x.n)
})

const items = computed(() => [...explicit.value, ...auto.value])
</script>

<template>
  <section v-if="items.length" class="related-notes">
    <h2>相关笔记</h2>
    <ul>
      <li v-for="n in items" :key="n.url">
        <div class="related-head">
          <a :href="withBase(n.url)">{{ n.title }}</a>
          <span class="related-place">{{ n.domain }}<template v-if="n.group"> · {{ n.group }}</template></span>
        </div>
        <p>{{ n.summary }}</p>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.related-notes {
  margin-top: 3.5rem;
  padding-top: 2rem;
  border-top: 1px solid var(--vp-c-divider);
  font-family: var(--editorial-sans);
}

.related-notes h2 {
  margin: 0 0 0.75rem;
  color: var(--vp-c-text-1);
  font-family: var(--editorial-serif);
  font-size: 1.25rem;
  font-weight: 400;
  line-height: 1.4;
}

.related-notes ul {
  margin: 0;
  padding: 0;
  list-style: none;
}

.related-notes li {
  padding: 12px 0;
  border-bottom: 1px solid var(--vp-c-divider);
}

.related-notes li:last-child {
  border-bottom: 0;
}

.related-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
}

.related-head a {
  color: var(--vp-c-brand-1);
  font-family: var(--editorial-serif);
  font-size: 1rem;
  font-weight: 600;
  line-height: 1.5;
  text-decoration: none;
}

.related-head a:hover {
  text-decoration: underline;
  text-underline-offset: 3px;
}

.related-place {
  flex-shrink: 0;
  color: var(--vp-c-text-3);
  font-size: 0.72rem;
}

.related-notes p {
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
  margin: 3px 0 0;
  color: var(--vp-c-text-2);
  font-size: 0.84rem;
  line-height: 1.75;
}

@media (max-width: 640px) {
  .related-head {
    flex-direction: column;
    gap: 2px;
  }
}
</style>
