<script setup>
import { computed, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { data as items } from '../data/learning-shelf.data'
import { pickWeeklyLearningItem } from '../lib/learning-shelf.mjs'
import LearningCard from './LearningCard.vue'

defineProps({ compact: Boolean })

const active = items.filter(item => item.status !== 'archived')
const archived = items.filter(item => item.status === 'archived')
const hasPending = active.some(item => item.status === 'pending')
const now = ref(null)
const featured = computed(() => now.value === null ? null : pickWeeklyLearningItem(items, now.value))
onMounted(() => { now.value = Date.now() })
</script>

<template>
  <component :is="compact ? 'section' : 'main'" class="learning-shelf" :class="{ compact }" :aria-label="compact ? '想学清单' : undefined">
    <header v-if="!compact" class="shelf-header">
      <p class="eyebrow">READING SHELF</p>
      <h1>想学清单</h1>
      <p class="shelf-intro">把一时的好奇留住，等有空再回来。</p>
    </header>

    <section class="weekly">
      <div class="weekly-copy">
        <div class="weekly-top">
          <h2>这周捡回来</h2>
          <a v-if="compact" class="shelf-link" :href="withBase('/want-to-learn/')">全部想学 <span aria-hidden="true">→</span></a>
          <span v-else class="weekly-label">每周一张</span>
        </div>
        <LearningCard v-if="featured" :item="featured" featured />
        <div v-else class="weekly-empty">
          <h3>{{ items.length ? '这周还没有旧卡' : '先存下一个想学的主题' }}</h3>
          <p>{{ hasPending ? '刚收藏的卡片先留在清单里，过段时间再回来。' : '每周从还没开始的旧卡里，翻出一张。' }}</p>
        </div>
      </div>
      <div class="weekly-art" aria-hidden="true">
        <svg viewBox="0 0 250 154" fill="none" focusable="false">
          <circle cx="125" cy="77" r="59" stroke="currentColor" stroke-opacity=".24" stroke-dasharray="2 5" />
          <circle cx="125" cy="77" r="73" stroke="currentColor" stroke-opacity=".14" />
          <path d="M125 0v154M12 77h226" stroke="currentColor" stroke-opacity=".12" />
          <rect x="83" y="33" width="85" height="103" rx="8" transform="rotate(-12 83 33)" class="art-back" />
          <rect x="92" y="22" width="85" height="103" rx="8" transform="rotate(9 92 22)" class="art-front" />
          <path d="M114 57h23m-23 10h39m-39 10h29m-29 20h10" transform="rotate(9 92 22)" stroke="currentColor" stroke-opacity=".55" stroke-linecap="round" />
          <path d="M140 23v25l6-4 6 4V23" transform="rotate(9 92 22)" class="art-ribbon" />
          <path d="M193 41v12m-6-6h12M56 105v12m-6-6h12" stroke="currentColor" stroke-opacity=".55" stroke-linecap="round" />
        </svg>
      </div>
    </section>

    <template v-if="!compact">
      <section class="collection">
        <div class="section-heading">
          <h2>想学的卡片</h2>
          <span v-if="active.length">{{ active.length }} 张</span>
        </div>
        <div v-if="active.length" class="card-grid">
          <LearningCard v-for="item in active" :key="item.key" :item="item" />
        </div>
        <div v-else class="collection-empty">
          <svg viewBox="0 0 24 24" width="23" height="23" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 4h12v16l-6-4-6 4z" /></svg>
          <div>
            <p>这里还没有待学的卡片。</p>
            <p>看到想学的东西，发给 Agent：「把这个链接放进想学。」</p>
          </div>
        </div>
      </section>

      <details v-if="archived.length" class="archive">
        <summary>已归档 <span>{{ archived.length }} 张</span></summary>
        <div class="card-grid">
          <LearningCard v-for="item in archived" :key="item.key" :item="item" />
        </div>
      </details>
    </template>
  </component>
</template>

<style scoped>
.learning-shelf:not(.compact) {
  max-width: 1180px;
  margin: 0 auto;
  padding: clamp(2.5rem, 6vw, 4.75rem) clamp(1rem, 5vw, 2rem) 5rem;
}

.shelf-header { margin-bottom: 1.75rem; }

.eyebrow {
  margin: 0 0 .75rem;
  color: var(--vp-c-brand-1);
  font: 600 .7rem/1.4 var(--vp-font-family-mono);
  letter-spacing: .14em;
}

.shelf-header h1 {
  margin: 0;
  font-family: var(--editorial-font);
  font-size: clamp(2.4rem, 6vw, 4rem);
  font-weight: 600;
  letter-spacing: -.045em;
  line-height: 1.12;
}

.shelf-intro {
  margin: .85rem 0 0;
  color: var(--vp-c-text-2);
  font-size: .98rem;
}

.weekly {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(9rem, 30%);
  align-items: center;
  gap: clamp(1rem, 5vw, 3.5rem);
  padding: clamp(1.35rem, 4vw, 2.5rem);
  overflow: hidden;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--editorial-radius-lg);
  background: linear-gradient(118deg, var(--vp-c-bg) 15%, var(--vp-c-note-soft));
}

.compact .weekly {
  grid-template-columns: minmax(0, 1fr) minmax(8rem, 23%);
  padding: clamp(1.1rem, 3vw, 1.6rem);
}

.weekly-top, .section-heading {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: .5rem 1rem;
}

.weekly-top h2, .section-heading h2 {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 650;
}

.weekly-label, .section-heading span, .archive summary span {
  color: var(--vp-c-text-2);
  font-size: .75rem;
  font-weight: 400;
}

.shelf-link {
  margin-left: auto;
  color: var(--vp-c-brand-1);
  font-size: .8rem;
}

.shelf-link:hover { text-decoration: underline; text-underline-offset: .2em; }

.weekly-empty { padding-top: 1.25rem; }

.weekly-empty h3 {
  margin: 0 0 .35rem;
  font-family: var(--editorial-font);
  font-size: clamp(1.35rem, 2.5vw, 1.85rem);
  font-weight: 600;
  line-height: 1.4;
}

.weekly-empty p {
  margin: 0;
  color: var(--vp-c-text-2);
  font-size: .88rem;
  line-height: 1.65;
}

.weekly-art { color: var(--vp-c-brand-1); }
.weekly-art svg { display: block; width: 100%; max-height: 9.65rem; }
.compact .weekly-art svg { max-height: 6.8rem; }
.art-back { fill: var(--vp-c-note-soft); stroke: currentColor; stroke-opacity: .32; }
.art-front { fill: var(--vp-c-bg); stroke: currentColor; stroke-opacity: .52; }
.art-ribbon { fill: currentColor; fill-opacity: .68; }

.collection { margin-top: 2.8rem; }
.section-heading { margin-bottom: 1rem; }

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
.archive summary span { margin-left: .5rem; }

@media (max-width: 900px) {
  .card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 600px) {
  .weekly, .compact .weekly, .card-grid { grid-template-columns: minmax(0, 1fr); }
  .weekly-art { display: none; }
  .collection { margin-top: 2rem; }
}
</style>
