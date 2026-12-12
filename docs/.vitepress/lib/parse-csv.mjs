// Parse records without changing field contents (including embedded line breaks).
export function parseCsv(source) {
  const text = source.replace(/^\uFEFF/, '')
  const records = []
  let record = []
  let field = ''
  let state = 'start'

  function finishField() {
    record.push(field)
    field = ''
    state = 'start'
  }

  function finishRecord() {
    finishField()
    records.push(record)
    record = []
  }

  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (state === 'quoted') {
      if (c !== '"') field += c
      else if (text[i + 1] === '"') {
        field += '"'
        i++
      } else state = 'closed'
    } else if (c === ',') {
      finishField()
    } else if (c === '\r' || c === '\n') {
      finishRecord()
      if (c === '\r' && text[i + 1] === '\n') i++
    } else if (c === '"' && state === 'start') {
      state = 'quoted'
    } else {
      if (c === '"' || state === 'closed') throw new Error(`第 ${records.length + 1} 行的 CSV 引号格式无效`)
      field += c
      state = 'plain'
    }
  }

  if (state === 'quoted') throw new Error(`第 ${records.length + 1} 行的 CSV 引号未闭合`)
  if (record.length || state !== 'start') finishRecord()
  return records
}
