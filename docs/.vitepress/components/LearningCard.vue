<script setup>
import { withBase } from 'vitepress'

defineProps({
  item: { type: Object, required: true },
})
</script>

<template>
  <a class="learning-card" :href="withBase(item.href)" :aria-label="`打开文档：${item.title}`">
    <div class="card-meta">
      <span v-if="item.kindLabel" class="card-kind">{{ item.kindLabel }}</span>
      <span class="card-status" :class="item.status">{{ item.statusLabel }}</span>
    </div>
    <h2>{{ item.title }}</h2>
    <p v-if="item.why" class="card-why">{{ item.why }}</p>
    <p v-if="item.firstStep" class="card-step"><strong>第一步</strong>{{ item.firstStep }}</p>
    <div class="card-footer">
      <time :datetime="item.added">{{ item.added }}</time>
      <span class="card-action" aria-hidden="true">打开文档 →</span>
    </div>
  </a>
</template>

<style scoped>
.learning-card {
  display: flex;
  min-width: 0;
  min-height: 14rem;
  flex-direction: column;
  padding: 1.4rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--editorial-radius);
  background: var(--vp-c-bg);
  overflow-wrap: anywhere;
}

.learning-card:hover, .learning-card:focus-visible {
  border-color: var(--vp-c-brand-1);
  box-shadow: var(--vp-shadow-2);
}

.card-meta, .card-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: .4rem .8rem;
}

.card-meta { margin-bottom: .85rem; }

.card-kind, .card-status {
  color: var(--vp-c-text-2);
  font-size: .75rem;
  line-height: 1.5;
}

.card-kind {
  padding: .15rem .55rem;
  border-radius: 999px;
  background: var(--vp-c-bg-mute);
}

.card-status::before {
  display: inline-block;
  width: .35rem;
  height: .35rem;
  margin-right: .35rem;
  border-radius: 50%;
  background: currentColor;
  vertical-align: .1em;
  content: '';
}

.card-status.learning { color: var(--vp-c-tip-1); }

h2 {
  margin: 0 0 .5rem;
  font-size: 1.125rem;
  font-weight: 650;
  line-height: 1.45;
}

.card-why, .card-step {
  margin: 0 0 .6rem;
  color: var(--vp-c-text-2);
  font-size: .88rem;
  line-height: 1.7;
}

.card-step strong {
  margin-right: .55rem;
  color: var(--vp-c-brand-1);
  font-size: .75rem;
  font-weight: 650;
}

.card-footer {
  justify-content: space-between;
  margin-top: auto;
  padding-top: .9rem;
  font-size: .75rem;
}

.card-footer time {
  color: var(--vp-c-text-2);
  font-family: var(--vp-font-family-mono);
}

.card-action { color: var(--vp-c-brand-1); }
.learning-card:hover .card-action { text-decoration: underline; text-underline-offset: .2em; }

@media (max-width: 600px) {
  .learning-card { min-height: 10.5rem; }
}
</style>
