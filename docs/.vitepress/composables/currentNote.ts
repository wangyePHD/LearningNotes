import { computed } from 'vue'
import { useData } from 'vitepress'
import { data as notes } from '../data/notes.data.ts'

// 当前页面在笔记数据里的那一条。索引页、指南页等没有 frontmatter 的页面返回 null。
export function useCurrentNote() {
  const { page } = useData()
  return computed(() => notes.find(n => n.file === page.value.relativePath) ?? null)
}
