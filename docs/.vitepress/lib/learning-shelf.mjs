const DAY = 24 * 60 * 60 * 1000
const WEEK = 7 * DAY
const MONDAY = Date.UTC(1970, 0, 5)
const SHANGHAI_OFFSET = 8 * 60 * 60 * 1000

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
      key: index, title, url, added, addedAt, kindLabel: kinds.get(kind) ?? '',
      status, statusLabel: statuses.get(status), why: text('why'), firstStep: text('firstStep'), note,
    }
  }).sort((a, b) => b.addedAt - a.addedAt || b.key - a.key)
}

export function pickWeeklyLearningItem(items, now = Date.now()) {
  // 以北京时间周一为界；新卡至少存满一周才进轮换。候选不变时，同一周只显示一张。
  const week = Math.floor((now + SHANGHAI_OFFSET - MONDAY) / WEEK)
  const cutoff = MONDAY + (week - 1) * WEEK
  const candidates = items.filter(item => item.status === 'pending' && item.addedAt <= cutoff)
    .sort((a, b) => a.addedAt - b.addedAt || a.key - b.key)
  if (!candidates.length) return null
  const index = ((week % candidates.length) + candidates.length) % candidates.length
  return candidates[index]
}
