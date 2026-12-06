import DefaultTheme from 'vitepress/theme'
import { h } from 'vue'
import './custom.css'
import NoteList from '../components/NoteList.vue'
import NoteMeta from '../components/NoteMeta.vue'
import RelatedNotes from '../components/RelatedNotes.vue'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      // 笔记页顶部显示分类信息（来自 frontmatter）
      'doc-before': () => h(NoteMeta),
      // 笔记页底部显示相关笔记（frontmatter 的 related + 标签自动补齐）
      'doc-after': () => h(RelatedNotes)
    })
  },
  enhanceApp({ app }) {
    app.component('NoteList', NoteList)
  }
}
