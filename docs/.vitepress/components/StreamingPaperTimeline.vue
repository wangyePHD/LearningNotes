<script setup lang="ts">
import { ref } from 'vue'
import { withBase } from 'vitepress'

const stages = {
  sampling: ['时间采样', '何时看？'],
  patches: ['ViT 前选块', '看哪里？'],
  vision: ['视觉编码', '怎么算？'],
  pruning: ['LLM 前剪枝', '传哪些？'],
  memory: ['历史记忆', '留什么？'],
  response: ['响应决策', '何时说？'],
}

type Paper = {
  name: string
  month: string
  path: string
  reading?: boolean
  steps: Partial<Record<keyof typeof stages, string>>
}

// 每篇只登记一次，按发布年月填写；同月按发布先后追加。只标主要贡献。
const papers: Paper[] = [
  { name: 'GRT', month: '2025.09', path: 'streaming-video/#grt', steps: {
    patches: 'SSIM 筛变化块', pruning: '合并相似场景',
  } },
  { name: 'STC', month: '2025.12', path: 'streaming-video/reading/stc.html', steps: {
    vision: '复用静态特征', pruning: '双锚点选 Token',
  } },
  { name: 'OneVision-Encoder', month: '2026.02', path: 'lmms-lab/onevision-encoder.html', steps: {
    patches: '运动与残差选块', vision: '稀疏与整帧混训',
  } },
  { name: 'CoPE-VideoLM', month: '2026.02', path: 'streaming-video/reading/cope-videolm.html', steps: {
    sampling: '融合连续 P 帧', vision: '编码为 Δ-Token',
  } },
  { name: 'StreamPro', month: '2026.05', path: 'streaming-video/reading/streampro.html', steps: {
    response: '单次匹配＋序列评分',
  } },
  { name: 'LLaVA-OV-2', month: '2026.05', path: 'lmms-lab/llava-onevision-2.html', steps: {
    sampling: '按比特开销分段', patches: '相邻块拼画布',
  } },
  { name: 'Mage-VL', month: '2026.07', path: 'streaming-video/reading/mage-vl.html', steps: {
    patches: '保留动态块', vision: 'Mage-ViT', memory: '累积感知记忆', response: '独立 Gate 触发',
  } },
  { name: 'ObjectStream', month: '2026.07', path: 'streaming-video/reading/objectstream.html', steps: {
    memory: '实体、变化、当下',
  } },
  { name: 'SVMemAgent', month: '2026.09', path: 'streaming-video/reading/svmemagent.html', steps: {
    memory: 'GRPO 学习帧替换',
  } },
  { name: 'TurnWise', month: '2026.11', path: 'streaming-video/reading/turnwise.html', steps: {
    response: '逐轮分配信用',
  } },
  { name: 'LLaVA-OV-2.5', month: '2026.11', path: 'lmms-lab/llava-onevision-2-5.html', steps: {
    sampling: '每秒局部窗口', patches: 'I / P 画布', memory: '问答记忆回写', response: 'LLM 预测控制词',
  } },
  { name: 'CoTAC', month: '2026.12', path: 'streaming-video/reading/cotac.html', steps: {
    sampling: '按比特开销采样', pruning: '三类 Token 分选', memory: '分类压缩 KV',
  } },
  { name: 'StreamViT-Prune', month: '2026.12', path: 'streaming-video/reading/streamvit-prune.html', steps: {
    vision: 'ViT 内渐进剪枝', pruning: '空间感知加权池化',
  } },
  { name: 'TileStream', month: '2026.12', path: 'lmms-lab/tilestream.html', steps: {
    patches: '合并再缩放', response: '沉默或速率档位',
  } },
]

const newestFirst = papers.slice().reverse().sort((a, b) => b.month.localeCompare(a.month))
const active = ref('')
</script>

<template>
  <div class="pipeline">
    <div class="guide">
      <span>横向看处理环节 →　纵向看发布年月 ↑</span>
      <span><template v-if="papers.some(p => p.reading)">虚线为在读 · </template>点击节点查看笔记</span>
    </div>
    <div class="hint">左右滑动查看完整链路 →</div>
    <div class="scroll" tabindex="0" role="region" aria-label="流式视频理解各环节的论文时间轴，按发布月份从下向上排列">
      <div class="plot" :class="{ tracking: active }">
        <div class="date heading">年月 ↑</div>
        <div v-for="([label, question], key) in stages" :key="key" class="stage" :class="key">
          <b>{{ label }}</b><span>{{ question }}</span>
        </div>
        <template v-for="(paper, index) in newestFirst" :key="paper.path">
          <div class="date" :class="{ current: active === paper.name }">{{ paper.month }}</div>
          <div v-for="(_, key) in stages" :key="key" class="lane" :class="[key, { latest: index === 0 }]">
            <a v-if="paper.steps[key]" :href="withBase('/domains/multimodal/' + paper.path)"
              class="node" :class="{ reading: paper.reading, active: active === paper.name }"
              :aria-label="`${paper.name} ${paper.month}，${paper.steps[key]}${paper.reading ? '，在读' : ''}`"
              @mouseenter="active = paper.name" @mouseleave="active = ''" @focus="active = paper.name" @blur="active = ''">
              <b>{{ paper.name }}</b><span>{{ paper.steps[key] }}</span>
            </a>
          </div>
        </template>
      </div>
    </div>
    <div class="foot">同一篇可出现在多根轴上，悬停可联动高亮。只标主要贡献，月份间距不代表实际时长。</div>
  </div>
</template>

<style scoped>
.pipeline { container-type: inline-size; margin: 16px 0 28px; font-size: 13px; line-height: 1.5; }
.guide { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px; margin-bottom: 10px; }
.guide span:last-child, .foot, .hint { font-size: 12px; color: var(--vp-c-text-2); }
.foot { margin-top: 10px; }
.hint { display: none; margin-bottom: 6px; }
@container (max-width: 860px) { .hint { display: block; } }
.scroll { overflow-x: auto; border: 1px solid var(--vp-c-divider); border-radius: 12px; }
.plot { display: grid; grid-template-columns: 68px repeat(6, minmax(0, 1fr)); min-width: 860px; text-align: center; }
.stage, .lane { position: relative; --ink: var(--vp-c-brand-1); --line: color-mix(in srgb, var(--ink) 43%, var(--vp-c-bg)); }
.vision, .pruning { --ink: var(--vp-c-green-1); }
.memory, .response { --ink: var(--vp-c-purple-1); }
.date, .lane { border-top: 1px dashed var(--vp-c-divider); }
.date { display: grid; align-items: center; position: sticky; left: 0; z-index: 2; background: var(--vp-c-bg); color: var(--vp-c-text-2); font: 12px var(--vp-font-family-mono); border-right: 1px solid var(--vp-c-divider); }
.heading, .stage { padding-block: 12px; background: var(--vp-c-bg-soft); border-top: 0; }
.stage b { display: block; color: var(--ink); font-size: 14px; }
.stage span { color: var(--vp-c-text-2); font-size: 12px; }
.date.current { color: var(--vp-c-brand-1); font-weight: bold; }
.stage:not(.response)::after { content: '→'; position: absolute; top: 22px; right: -7px; z-index: 1; color: var(--vp-c-text-3); }
.lane { display: grid; align-items: center; padding: 5px; }
.lane::before { content: ''; position: absolute; inset: -1px 0 0; width: 2px; margin: auto; background: var(--line); }
.latest { padding-top: 23px; }
.latest::after { content: ''; position: absolute; top: 6px; left: calc(50% - 5px); width: 10px; height: 10px; border: solid var(--ink); border-width: 2px 2px 0 0; transform: rotate(-45deg); }
.latest::before { top: 7px; }
.pipeline a.node { position: relative; display: grid; align-content: center; min-height: 49px; border: 1px solid var(--line); border-radius: 8px; padding: 5px 2px; color: var(--ink); text-decoration: none; background: color-mix(in srgb, var(--ink) 7%, var(--vp-c-bg)); font: 12px/1.5 var(--vp-font-family-base); }
.node span { color: var(--vp-c-text-2); }
.pipeline a.reading { border-style: dashed; border-color: var(--ink); }
.tracking a.node:not(.active) { color: var(--vp-c-text-2); background: var(--vp-c-bg-soft); border-color: var(--vp-c-divider); }
.pipeline a.node:is(.active,:focus-visible) { outline: 2px solid var(--ink); outline-offset: 1px; }
</style>
