<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps<{
  center: string
  caption: string
  target: string
  branches: { title: string; hint: string; href: string; highlight?: boolean }[]
}>()

const link = (href: string) => href.startsWith('#') ? href : withBase(href)
const limbs = computed(() => {
  const mid = Math.floor(props.branches.length / 2)
  return [props.branches.slice(0, mid), props.branches.slice(mid)]
})
</script>

<template>
  <nav class="mind" :aria-label="`${center}脑图`">
    <a class="core" :href="link(target)">
      <small>{{ caption }}</small>{{ center }}
    </a>
    <div v-for="(nodes, side) in limbs"
      :key="side" class="limb" :class="side ? 'right' : 'left'" :style="{ '--count': nodes.length }">
      <a v-for="node in nodes" :key="node.href"
        class="leaf" :class="{ featured: node.highlight }" :href="link(node.href)">
        <strong>{{ node.title }}</strong>
        <small>{{ node.hint }} <span aria-hidden="true">→</span></small>
      </a>
    </div>
  </nav>
</template>

<style scoped>
.mind {
  --wire: color-mix(in srgb, var(--vp-c-brand-1) 45%, var(--vp-c-divider));
  --arm: clamp(12px, 2vw, 26px);
  display: grid;
  grid-template-columns: 1fr 23% 1fr;
  align-items: center;
  background: radial-gradient(var(--vp-c-divider) .7px, transparent .9px) 0 0 / 16px 16px var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 18px;
  margin: 24px 0;
  scroll-margin-top: 110px;
  padding: 32px 2%;
}
.mind a {
  position: relative;
  display: grid;
  align-content: center;
  gap: 4px;
  border-radius: 12px;
  line-height: 1.45;
  text-decoration: none;
  text-align: center;
  font-size: 15px;
  color: var(--vp-c-text-1);
}
.mind a:is(:hover, :focus-visible) { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.mind .core {
  grid-area: 1 / 2;
  background: var(--vp-c-brand-3);
  color: var(--vp-c-white);
  padding: 20px 8px;
  font-weight: 650;
  font-size: 17px;
}
.mind small { font-size: 12px; font-weight: 500; }
.core small { letter-spacing: .08em; }
.limb { display: grid; grid-auto-rows: 1fr; gap: 20px; padding-inline: calc(2 * var(--arm)); position: relative; }
.left { grid-area: 1 / 1; padding-left: 0; }
.right { grid-area: 1 / 3; padding-right: 0; }
.leaf { background: var(--vp-c-bg); border: 1px solid var(--vp-c-divider); padding: 13px 5px; }
.leaf small { color: var(--vp-c-text-2); }
.mind .featured { border-color: var(--vp-c-brand-1); color: var(--vp-c-brand-1); box-shadow: 0 0 0 4px var(--vp-c-brand-soft); }
.limb::before, .leaf::before {
  content: ''; position: absolute; width: var(--arm); border-top: 2px solid var(--wire); top: calc(50% - 1px);
}
.left::before { right: 0; }
.right::before { left: 0; }
.left .leaf::before { left: 100%; }
.right .leaf::before { right: 100%; }
.limb::after {
  content: ''; position: absolute; width: 2px; background: var(--wire);
  inset-block: calc((100% - (var(--count) - 1) * 20px) / var(--count) / 2);
}
.left::after { right: var(--arm); }
.right::after { left: var(--arm); }
@media (max-width: 680px) {
  .mind { display: block; padding: 16px; }
  .limb { padding: 14px 0 0 24px; gap: 14px; }
  .limb::before { display: none; }
  .limb::after { left: 10px; inset-block: 0; }
  .right::after { bottom: calc((100% / var(--count) - 14px) / 2); }
  .mind .leaf::before { left: -15px; width: 15px; }
  .mind .leaf { text-align: left; padding: 10px 14px; }
}
</style>
