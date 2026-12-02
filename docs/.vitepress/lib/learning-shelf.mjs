import { firstHeading, splitFrontmatter } from './notes.mjs'

const kinds = new Map([
  ['paper', '论文'], ['course', '课程'], ['tool', '工具'], ['article', '文章'], ['video', '视频'],
])
const statuses = new Map([
  ['pending', '还没开始'], ['learning', '在学'], ['archived', '已归档'],
])

export function normalizeLearningItems(entries) {
  return entries.map(({ src = '', frontmatter, url }) => {
    const fail = field => { throw new Error(`想学文档 ${url}：${field} 无效`) }
    const text = field => {
      const value = frontmatter[field]
      if (value === undefined) return ''
      if (typeof value !== 'string') fail(field)
      return value.trim()
    }

    const source = src.replace(/\r\n/g, '\n')
    const title = firstHeading(splitFrontmatter(source)?.body ?? source)
    if (!title) fail('正文标题')

    const added = text('added')
    const addedAt = Date.parse(`${added}T00:00:00Z`)
    if (!/^\d{4}-\d{2}-\d{2}$/.test(added) || !Number.isFinite(addedAt) ||
        new Date(addedAt).toISOString().slice(0, 10) !== added) fail("added（用引号包住 YYYY-MM-DD）")

    const kind = text('kind')
    const status = text('status') || 'pending'
    if (kind && !kinds.has(kind)) fail('kind')
    if (!statuses.has(status)) fail('status')

    return {
      href: url, title, added, kindLabel: kinds.get(kind) ?? '',
      status, statusLabel: statuses.get(status), why: text('why'), firstStep: text('firstStep'),
    }
  }).sort((a, b) => b.added.localeCompare(a.added) || a.title.localeCompare(b.title, 'zh-CN') || a.href.localeCompare(b.href))
}
