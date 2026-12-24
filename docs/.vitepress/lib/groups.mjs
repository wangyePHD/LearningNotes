// 每个目录内主题分组的显示顺序。侧边栏与索引页共用这一份。
// 笔记在 frontmatter 里用 group 字段归入某一组；没写 group 的笔记排在所有分组之前。
export const GROUP_ORDER = {
  'domains/llm': ['推理与强化学习', '后训练方法与评测', '模型与架构', '智能体 RL'],
  'domains/llm/dllm': ['推理专区', 'Coding dLLM · 逐篇阅读', 'Coding dLLM 专题'],
  'domains/vision': ['基模精读', '可控生成与训练方法', '训练配方与总览'],
  'domains/vision/image-rl-posttraining': ['算法篇', '模型 RL 篇'],
  'domains/rl-aigc': ['阅读主线与总览', '奖励体系与复合奖励', '前向无似然优化'],
  'domains/rl-aigc/efficiency': ['第一梯队 · 优先精读', '第二梯队 · 完善框架', '第三梯队 · 补充方法'],
  'domains/rl-aigc/reward-hacking': ['阅读主线与总览', '多样性与塌缩防御', '机理诊断'],
  'domains/rl-aigc/opd': ['综述与总览', '代码精读', '方法与变体'],
}

// 仅在专区内按标题编号阅读，避免补写精读笔记后打乱上一篇 / 下一篇。
export function compareGroupNotes(a, b) {
  if (a.dir === 'domains/llm/dllm' && b.dir === a.dir) {
    const groups = GROUP_ORDER[a.dir]
    const order = groups.indexOf(a.group) - groups.indexOf(b.group)
    if (order) return order
    if (groups.includes(a.group)) return a.title.localeCompare(b.title, 'zh-CN', { numeric: true })
  }
  if (a.dir === 'domains/rl-aigc/efficiency' && b.dir === a.dir) {
    return a.title.localeCompare(b.title, 'zh-CN', { numeric: true })
  }
  return b.date.localeCompare(a.date) || a.title.localeCompare(b.title, 'zh-CN')
}
