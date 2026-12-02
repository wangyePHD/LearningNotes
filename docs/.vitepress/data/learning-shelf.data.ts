import { createContentLoader } from 'vitepress'
import { normalizeLearningItems } from '../lib/learning-shelf.mjs'
import { LEARNING_CARDS_DIR } from '../lib/notes.mjs'

declare const data: ReturnType<typeof normalizeLearningItems>
export { data }

export default createContentLoader(`${LEARNING_CARDS_DIR}/*.md`, {
  includeSrc: true,
  transform: normalizeLearningItems,
})
