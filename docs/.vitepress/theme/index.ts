import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import './custom.css'
import NoteList from '../components/NoteList.vue'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('NoteList', NoteList)
  }
}
