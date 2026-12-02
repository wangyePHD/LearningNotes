<script setup>
import { data as items } from '../data/learning-shelf.data'
import LearningCard from './LearningCard.vue'

const active = items.filter(item => item.status !== 'archived')
const archived = items.filter(item => item.status === 'archived')
</script>

<template>
  <main class="learning-shelf">
    <header class="shelf-header">
      <p class="eyebrow">READING SHELF</p>
      <div class="title-row">
        <h1>想学清单</h1>
        <span v-if="active.length" class="card-count">{{ active.length }} 张</span>
      </div>
    </header>

    <div v-if="active.length" class="card-grid">
      <LearningCard v-for="item in active" :key="item.href" :item="item" />
    </div>
    <div v-else class="collection-empty">
      <svg viewBox="0 0 24 24" width="23" height="23" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 4h12v16l-6-4-6 4z" /></svg>
      <div>
        <p>这里还没有待学的卡片。</p>
        <p>看到想学的东西，发给 Agent：「把这个链接放进想学。」</p>
      </div>
    </div>

    <details v-if="archived.length" class="archive">
      <summary>已归档 <span class="card-count">{{ archived.length }} 张</span></summary>
      <div class="card-grid">
        <LearningCard v-for="item in archived" :key="item.href" :item="item" />
      </div>
    </details>
  </main>
</template>

<style scoped>
.learning-shelf {
  max-width: 1180px;
  margin: 0 auto;
  padding: clamp(2.5rem, 6vw, 4.75rem) clamp(1rem, 5vw, 2rem) 5rem;
}

.shelf-header { margin-bottom: clamp(1.4rem, 4vw, 2.25rem); }

.eyebrow {
  margin: 0 0 .75rem;
  color: var(--vp-c-brand-1);
  font: 600 .7rem/1.4 var(--vp-font-family-mono);
  letter-spacing: .14em;
}

.title-row {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: .4rem 1rem;
}

.shelf-header h1 {
  margin: 0;
  font-family: var(--editorial-font);
  font-size: clamp(2.4rem, 6vw, 4rem);
  font-weight: 600;
  letter-spacing: -.045em;
  line-height: 1.12;
}

.card-count {
  color: var(--vp-c-text-2);
  font-size: .75rem;
  font-weight: 400;
}

.card-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: .9rem;
}

.collection-empty {
  display: flex;
  align-items: flex-start;
  gap: .85rem;
  padding: 1.4rem;
  border: 1px dashed var(--vp-c-border);
  border-radius: var(--editorial-radius);
  color: var(--vp-c-brand-1);
}

.collection-empty svg { flex-shrink: 0; }
.collection-empty p { margin: 0; color: var(--vp-c-text-1); font-size: .92rem; }
.collection-empty p + p { margin-top: .25rem; color: var(--vp-c-text-2); font-size: .85rem; }

.archive { margin-top: 2.5rem; border-top: 1px solid var(--vp-c-divider); }
.archive summary { padding: .9rem 0; font-size: .95rem; font-weight: 600; cursor: pointer; }
.archive .card-count { margin-left: .5rem; }

@media (max-width: 900px) {
  .card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 600px) {
  .card-grid { grid-template-columns: minmax(0, 1fr); }
}
</style>
