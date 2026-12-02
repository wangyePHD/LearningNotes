import { readFileSync } from 'node:fs'
import { normalizeLearningItems } from '../lib/learning-shelf.mjs'

declare const data: ReturnType<typeof normalizeLearningItems>
export { data }

export default {
  watch: ['../../want-to-learn/items.json'],
  load(files: string[]) {
    return normalizeLearningItems(JSON.parse(readFileSync(files[0], 'utf8')))
  },
}
