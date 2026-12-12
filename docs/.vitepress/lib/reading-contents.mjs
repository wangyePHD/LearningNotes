// 在 Markdown 渲染时插入原生 [[toc]]，沿用 VitePress 的标题、层级和锚点。
// 目录随首屏输出，打开带锚点的长文时，不会因客户端补插目录而跳位。
export function readingContents(md) {
  md.core.ruler.push('reading-contents', ({ tokens, env }) => {
    const fm = env.frontmatter
    if (env.searchIndex || !fm?.type || fm.outline === false || tokens.some(t => t.type === 'toc_open')) return

    let count = 0
    for (const [i, token] of tokens.entries()) {
      if (token.type !== 'heading_open' || !['h2', 'h3'].includes(token.tag)) continue
      count++
      // [[toc]] 忽略 math_inline。锚点生成后再把公式渲染成可被目录复用的内联 HTML。
      for (const part of tokens[i + 1].children ?? []) {
        if (part.type !== 'math_inline') continue
        part.content = md.renderer.renderInline([part], md.options, env)
        part.type = 'html_inline'
      }
    }
    if (!count) return

    const book = fm.pageClass === 'book'
    // 没有一级标题的短笔记，目录放在文首。
    let at = tokens.findIndex(t => t.type === 'heading_close' && t.tag === 'h1') + 1
    // 书籍页保留标题下原有的「返回目录 · 英文原章」。
    if (book && tokens[at]?.type === 'paragraph_open' && tokens[at + 1]?.children?.[0]?.type === 'link_open') {
      at += 3
    }
    const open = book && count <= 10 ? ' open' : ''
    const label = book ? '本章目录' : '本文目录'
    const toc = []
    md.block.parse(`<details class="reading-contents"${open}>
<summary>${label}</summary>

[[toc]]

</details>\n`, md, env, toc)
    tokens.splice(at, 0, ...toc)
  })
}
