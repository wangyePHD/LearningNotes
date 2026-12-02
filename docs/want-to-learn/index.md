---
layout: page
title: 想学清单
---

<script setup>
import LearningShelf from '../.vitepress/components/LearningShelf.vue'
</script>

<LearningShelf />

<!--
新增一张卡就新建一篇 cards/<slug>.md，卡片从这篇文档自动生成。这是公开站点，不要记录私有链接或令牌。
文档首个正文标题用作卡片标题；仅收到 URL 时用域名与路径作标题，不猜标题。
frontmatter 必填项：added，写成加引号的收藏日期（北京时间 'YYYY-MM-DD'）。
可选项：why（当时为什么想学）、firstStep、kind（paper / course / tool / article / video）。
status 默认为 pending，开始学改为 learning，归档改为 archived。
正文可写用户提供的内容、原文链接及关联笔记。页尾放 [← 返回想学清单](../index.md)。
-->
