import { deepStrictEqual, throws } from 'node:assert/strict'
import { test } from 'node:test'
import { parseCsv } from '../docs/.vitepress/lib/parse-csv.mjs'

test('parses headers, UTF-8 BOM, punctuation and embedded line endings', () => {
  deepStrictEqual(parseCsv('\uFEFF标题,数据,备注\r\n"中文, 视频","有""引号""","上\r\n下"\r\n'), [
    ['标题', '数据', '备注'], ['中文, 视频', '有"引号"', '上\r\n下'],
  ])
})

test('keeps empty fields, whitespace and blank records without a phantom final row', () => {
  deepStrictEqual(parseCsv('a,b,\r\n ,"",\n\n1,2,'), [
    ['a', 'b', ''], [' ', '', ''], [''], ['1', '2', ''],
  ])
  deepStrictEqual(parseCsv('""'), [['']])
  deepStrictEqual(parseCsv(''), [])
})

test('rejects malformed quoting instead of silently dropping data', () => {
  throws(() => parseCsv('a,"b'), /引号未闭合/)
  throws(() => parseCsv('a,"b"c'), /引号格式无效/)
  throws(() => parseCsv('a,b"c'), /引号格式无效/)
})
