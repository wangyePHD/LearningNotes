---
name: roadmap-timeline
description: '在 AlgoNotes 中把已有分阶段的 Markdown 笔记排成纵向时间线：左侧圆圈编号和点线，右侧粗体阶段标题、斜体阅读提示、缩进资料列表。用户要求「用路线图样式」「像后训练演进图谱那样排版」或「用圆圈编号加左侧虚线」时使用。只改排版，不改写内容。'
---

# 纵向时间线排版

参考仓库里的 [`docs/want-to-learn/cards/modern-llm-post-training-roadmap.md`](../../../docs/want-to-learn/cards/modern-llm-post-training-roadmap.md)。先读这篇的 `<div class="roadmap-timeline">` 和末尾的 `<style scoped>`；它是已对照截图的样式来源，直接复用，不重新设计。

## 应用

1. 只处理用户指定的笔记和阶段。保留原文、顺序、链接、公式、frontmatter 和正文首个标题。不联网补内容，不凭空增加阶段、阅读提示或资料；总结等非阶段正文保留在时间线外。
2. 用 `<div class="roadmap-timeline">` 包住阶段正文。如果用户已有总纲引用，可用 Markdown `>` 放在有序列表前。用一个连续的 Markdown 有序列表组织所有阶段；每项第一段是**粗体阶段标题**，已有阅读提示另起一段并用斜体。资料列表缩进到对应阶段内，不能成为外层独立列表；保留原有的子列表层级。
3. 将参考页中 `.roadmap-timeline` 的样式完整复制到目标文档末尾的 `<style scoped>`（若已有，则合并）。保留自动编号圆圈、左侧点线、蓝色下划线链接、行内代码圆角和深色模式变量。不要改全站 CSS、导航或卡片墙。
4. 检查 VitePress 渲染后只有一个外层 `ol`，每阶段是它的直接 `li`，资料是阶段内部列表，圈号连续，移动端不横向溢出。能打开本地预览就核对桌面、手机和深色模式；按仓库规则，不主动运行全站构建。

## Markdown 骨架

保留包裹标签前后的空行，让 VitePress 正常解析 Markdown。`1.`、`2.` 等编号后的阶段内容按列表规则缩进三格。下面的占位文字只用于说明结构，不写进笔记。

```markdown
<div class="roadmap-timeline">

> 已有的总纲引用（可省略）

1. **已有的阶段一标题**

   *已有的阅读提示（可省略）*

   - 已有的资料或说明

2. **已有的阶段二标题**

   - 已有的资料或说明

</div>
```

## 调用示例

- `/skill:roadmap-timeline 把 docs/domains/llm/rlhf-book/02-related-works.md 的三个历史阶段排成纵向时间线，原文不改。`
- 自然语言：「把这篇笔记的几个阶段排成那种左侧虚线、圆圈编号的路线图。」
