<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { withBase } from 'vitepress'
import { parseCsv } from '../lib/parse-csv.mjs'
import { archiveFile, csvFiles, researchAssets } from '../lib/research-direction.mjs'

const emit = defineEmits<{ 'initial-ready': [] }>()
const assetUrl = (file: string) => withBase(`${researchAssets}${file}`)
const selected = ref(csvFiles[0])
const records = shallowRef<string[][]>([])
const ready = ref(false)
const error = ref('')
const page = ref(1)
const pageSize = 25
const tableScroll = ref<HTMLElement>()
const cache = new Map<string, string[][]>()
const columns = computed(() => records.value[0] ?? [])
const total = computed(() => Math.max(0, records.value.length - 1))
const pageCount = computed(() => Math.max(1, Math.ceil(total.value / pageSize)))
const offset = computed(() => (page.value - 1) * pageSize)
const pageRows = computed(() => records.value.slice(offset.value + 1, offset.value + 1 + pageSize))

function showPage(target: number) {
  page.value = Math.max(1, Math.min(pageCount.value, target))
  if (tableScroll.value) tableScroll.value.scrollTop = 0
}

let initial = true
let stopWatching: (() => void) | undefined
onMounted(() => {
  stopWatching = watch(selected, async (file, _, onCleanup) => {
    const controller = new AbortController()
    onCleanup(() => controller.abort())
    ready.value = false
    error.value = ''
    records.value = []
    page.value = 1

    try {
      let parsed = cache.get(file)
      if (!parsed) {
        const response = await fetch(assetUrl(file), { signal: controller.signal })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        // Keep BOM handling in the parser and reject decoding errors rather than replacing bytes.
        const text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await response.arrayBuffer())
        parsed = parseCsv(text)
        if (!parsed.length || parsed.some(row => row.length !== parsed[0].length)) {
          throw new Error('表头与记录的字段数不一致')
        }
        cache.set(file, parsed)
      }
      if (controller.signal.aborted) return
      records.value = parsed
      ready.value = true
      await nextTick()
      if (tableScroll.value) tableScroll.value.scrollLeft = 0
      if (initial) {
        initial = false
        emit('initial-ready')
      }
    } catch (cause) {
      if (!controller.signal.aborted) error.value = cause instanceof Error ? cause.message : String(cause)
    }
  }, { immediate: true })
})
onUnmounted(() => stopWatching?.())

// Make source URLs clickable without reformatting the stored text, including the original separators.
const fieldParts = (field: string) => field.split(/(https?:\/\/[^\s|]+)/g)
</script>

<template>
  <section id="research-csv" class="csv-viewer" aria-labelledby="csv-heading">
    <header class="csv-heading-row">
      <h2 id="csv-heading">配套 CSV 数据</h2>
      <a href="#research-report">回到报告 ↑</a>
    </header>
    <div class="csv-tools">
      <label for="csv-file">选择 CSV</label>
      <select id="csv-file" v-model="selected">
        <option v-for="file in csvFiles" :key="file" :value="file">{{ file }}</option>
      </select>
      <span class="csv-sources">
        <a :href="assetUrl(selected)" target="_blank" rel="noopener noreferrer">本表原始 CSV</a>
        <a :href="assetUrl(archiveFile)" download>完整原始 ZIP（可选核验）</a>
      </span>
    </div>
    <p v-if="error" role="alert">无法读取 {{ selected }}：{{ error }}</p>
    <p v-else-if="!ready" role="status">正在读取 CSV…</p>
    <template v-else>
      <div class="csv-pager">
        <p role="status">共 {{ total }} 条记录（不含表头）<span v-if="total"> · 第 {{ offset + 1 }}–{{ offset + pageRows.length }} 条</span></p>
        <div v-if="pageCount > 1" class="page-buttons" aria-label="CSV 分页" role="group">
          <button type="button" :disabled="page === 1" @click="showPage(1)">首页</button>
          <button type="button" :disabled="page === 1" @click="showPage(page - 1)">上一页</button>
          <span aria-current="page">{{ page }} / {{ pageCount }}</span>
          <button type="button" :disabled="page === pageCount" @click="showPage(page + 1)">下一页</button>
          <button type="button" :disabled="page === pageCount" @click="showPage(pageCount)">末页</button>
        </div>
      </div>
      <p class="csv-hint" id="csv-hint">表格可横向和纵向滚动，字段完整显示。</p>
      <div ref="tableScroll" class="csv-scroll" role="region" :aria-label="selected" aria-describedby="csv-hint" tabindex="0">
        <table :aria-label="selected">
          <thead><tr>
            <th scope="col" class="record-number">行号</th>
            <th v-for="(column, index) in columns" :key="index" scope="col">{{ column }}</th>
          </tr></thead>
          <tbody>
            <tr v-for="(record, index) in pageRows" :key="offset + index">
              <th scope="row" class="record-number">{{ offset + index + 1 }}</th>
              <td v-for="(field, column) in record" :key="column"><template v-for="(part, token) in fieldParts(field)" :key="token"><a v-if="token % 2 === 1" :href="part" target="_blank" rel="noopener noreferrer">{{ part }}</a><template v-else>{{ part }}</template></template></td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </section>
</template>

<style scoped>
.csv-viewer { margin-top: 24px; padding: 20px 0 0; border-top: 1px solid var(--vp-c-divider); scroll-margin-top: calc(var(--vp-nav-height) + 16px); }
.csv-heading-row, .csv-tools, .csv-sources, .csv-pager, .page-buttons { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
.csv-heading-row, .csv-pager { justify-content: space-between; }
.csv-heading-row h2 { font-size: 22px; font-weight: 600; }
.csv-tools, .csv-pager, .csv-viewer [role='alert'], .csv-viewer > [role='status'] { margin-top: 12px; }
.csv-viewer a { color: var(--vp-c-text-1); text-decoration: underline; text-underline-offset: 2px; }
.csv-viewer a, .csv-scroll td, .csv-scroll th { overflow-wrap: anywhere; }
.csv-tools select, .page-buttons button { padding: 4px 8px; border: 1px solid var(--vp-c-divider); border-radius: 3px; background: var(--vp-c-bg); }
.csv-tools select { appearance: auto; max-width: 100%; }
.page-buttons { gap: 6px; }
.page-buttons button:not(:disabled):hover { background: var(--vp-c-bg-soft); }
.page-buttons button:disabled { opacity: 0.5; cursor: default; }
.csv-hint, .csv-pager [role='status'] { color: var(--vp-c-text-2); font-size: 13px; }
.csv-hint { margin: 8px 0; }
.csv-scroll { max-height: min(68vh, 44rem); overflow: auto; border: 1px solid var(--vp-c-divider); }
.csv-viewer :focus-visible { outline: 2px solid var(--vp-c-text-1); outline-offset: 2px; }
.csv-scroll table { min-width: 100%; width: max-content; border-collapse: separate; border-spacing: 0; text-align: left; font-size: 13px; line-height: 1.6; }
.csv-scroll th, .csv-scroll td { border-bottom: 1px solid var(--vp-c-divider); padding: 6px 10px; max-width: clamp(160px, 45vw, 480px); white-space: pre-wrap; vertical-align: top; }
.csv-scroll thead th { position: sticky; top: 0; z-index: 1; background: var(--vp-c-bg-soft); font-weight: 600; }
.record-number { color: var(--vp-c-text-2); font-variant-numeric: tabular-nums; }
.csv-scroll tbody tr:last-child > * { border-bottom: 0; }
</style>
