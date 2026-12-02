const kinds = new Map([
  ['paper', '论文'], ['course', '课程'], ['tool', '工具'], ['article', '文章'], ['video', '视频'],
])
const statuses = new Map([
  ['pending', '还没开始'], ['learning', '在学'], ['archived', '已归档'],
])

export function normalizeLearningItems(entries) {
  if (!Array.isArray(entries)) throw new Error('想学清单 items.json 必须是一个数组')
  return entries.map((entry, index) => {
    const fail = field => { throw new Error(`想学清单第 ${index + 1} 张卡片：${field} 无效`) }
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) fail('条目')
    const text = field => {
      if (entry[field] === undefined) return ''
      if (typeof entry[field] !== 'string') fail(field)
      return entry[field].trim()
    }

    const url = text('url')
    let source = null
    if (url) {
      try { source = new URL(url) } catch { fail('url') }
      if (!['http:', 'https:'].includes(source.protocol)) fail('url')
    }
    const title = text('title') || (source && `${source.hostname}${source.pathname.replace(/\/$/, '')}`)
    if (!title) fail('title / url')

    const added = text('added')
    const addedAt = Date.parse(`${added}T00:00:00Z`)
    if (!/^\d{4}-\d{2}-\d{2}$/.test(added) || !Number.isFinite(addedAt) ||
        new Date(addedAt).toISOString().slice(0, 10) !== added) fail('added')

    const kind = text('kind')
    const status = text('status') || 'pending'
    if (kind && !kinds.has(kind)) fail('kind')
    if (!statuses.has(status)) fail('status')

    const note = text('note')
    if (note && !/^\/(?![\s/\\])[^\s\\]*$/.test(note)) fail('note')

    return {
      key: index, title, url, added, kindLabel: kinds.get(kind) ?? '',
      status, statusLabel: statuses.get(status), why: text('why'), firstStep: text('firstStep'), note,
    }
  }).sort((a, b) => b.added.localeCompare(a.added) || b.key - a.key)
}
