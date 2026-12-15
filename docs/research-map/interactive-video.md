---
type: survey
tags: ['Video Gen', 'Controllability', 'Efficiency']
status: reading
summary: '实时可交互视频生成'
sidebar: false
aside: false
prev: false
next: false
---

<script setup>
import ResearchMindMap from '../.vitepress/components/ResearchMindMap.vue'

const routes = [
  { title: '文本交互生成', hint: '中途换指令', href: '#text' },
  { title: '运动交互生成', hint: '拖动物体或镜头', href: '#motion' },
  { title: '可交互世界模型', hint: '探索并改变环境', href: '#world' },
  { title: '实时生成式渲染', hint: '重绘输入画面', href: '#render' },
  { title: '交互式数字人', hint: '驱动人物说话与倾听', href: '#avatar' },
  { title: '全双工视听生成', hint: '边感知边回应', href: '#duplex' },
]
</script>

# 实时可交互视频生成

[← 全局脑图](./)　/　[12 篇论文与 6 个创业产品](#radar)　/　[视频生成笔记](/domains/video/)

**视频正在播放，用户现在改变输入，下一段画面会怎样变化？** 点击分支看研究问题和代表工作，点击中心看六条路线共用的技术。

<ResearchMindMap id="map" center="流式视频生成" caption="共同技术" target="#streaming" :branches="routes" />

## 六条路线：近期论文与创业产品 {#radar}

检索截至 2026-12-15。每条路线选两篇本次检索到的近期工作，日期为 arXiv 首次提交月日（均为 2026 年）。产品按官方公开资料列出，供对照交互方式，不代表采用左侧论文的方法。运动控制优先选明确支持在线控制的工作，双工方向包含一篇评测。

| 路线 | 两篇近期论文 | 创业团队与产品 |
| --- | --- | --- |
| [文本交互](#text) | 11/30 [Semantic Forcing](https://arxiv.org/abs/2611.41909)：用语言模型规划连续指令之间的过渡。<br>11/24 [Residual Guidance](https://arxiv.org/abs/2611.32820)：换词后纠正模型沿用旧画面的倾向。 | [PixVerse R2](https://pixverse.ai/en/model/pixverse-r2) · 官方演示。生成不中断时，用文字改变正在发生的事件。 |
| [运动控制](#motion) | 08/26 [4DStreamCtrl](https://arxiv.org/abs/2608.25479)：在线控制物体和相机的三维运动。<br>08/12 [LiveAnimate](https://arxiv.org/abs/2608.11745)：用连续姿态驱动人物，姿势重现时找回历史外观。 | [Viggle LIVE](https://viggle.ai/viggle-live) · 直播工具。摄像头捕捉表情和身体动作，实时驱动角色，对应人体姿态分支。 |
| [可交互世界](#world) | 12/05 [TeleServe](https://arxiv.org/abs/2612.08979)：缩短用户操作到画面响应的等待。<br>12/03 [Reflex](https://arxiv.org/abs/2612.05223)：多会话下兼顾启动、卡顿和动作延迟。两篇均研究推理服务。 | [Overworld · Waypoint 2](https://over.world/) · PC 本地或串流。由文字或图片进入可探索环境，再用操作控制视角。 |
| [实时渲染](#render) | 12/08 [F²Edit](https://arxiv.org/abs/2612.13358)：用稀疏注意力加速流式编辑。<br>12/07 [EdenLive](https://arxiv.org/abs/2612.11880)：由外部程序维护状态，模型渲染参考画面。 | [Decart · Lucy 2.6](https://decart.ai/publications/introducing-lucy-2-6) · 实时视频编辑 API。用提示词或参考图替换直播中的服饰、人物和商品。 |
| [交互数字人](#avatar) | 12/11 [From Diffusion to Real Time](https://arxiv.org/abs/2612.18661)：将扩散模型生成的说话视频蒸馏到小型自回归模型。<br>11/19 [AURA](https://arxiv.org/abs/2611.26540)：用短音频片段持续驱动人物画面。 | [HeyGen · LiveAvatar](https://www.heygen.com/blog/liveavatar-by-heygen) · 开发平台。可自带语音与对话逻辑，由平台输出同步人物视频。 |
| [全双工视听](#duplex) | 12/07 [AV-DuplexBench](https://arxiv.org/abs/2612.11004)：评测说话或沉默时，哪些视听信号应该改变回应。<br>11/11 [Duo](https://arxiv.org/abs/2611.15131)：持续感知用户，分开建模意图决策和音视频生成。 | [Tavus · Griffin-Lite](https://www.tavus.io/griffin) · 限量研究预览。角色说话时仍观察用户，决定继续、暂停或让话，并生成声音与视频。 |

## 文本交互生成 {#text}

**指令变了，哪些内容应该变，哪些应该保留？** 用户说「下雨了」，画面要出现雨，但人物和街道不该换掉。

- [LongLive](https://arxiv.org/abs/2509.22622)：如何在持续生成时切换提示词？
- [Echo-Forcing](https://arxiv.org/abs/2605.16003)：如何回到先前出现过的场景？
- [Residual Guidance](https://arxiv.org/abs/2611.32820)：历史画面压过新指令时，如何减弱旧条件的影响？

[↑ 专题脑图](#map)

## 运动交互生成 {#motion}

**用户拖动一个物体，模型能否只改变目标区域的运动？** 与文字指令相比，轨迹还告诉模型在哪里动、朝哪个方向动。

[MotionStream](https://arxiv.org/abs/2511.01266) · [交互演示](https://joonghyuk.com/motionstream-web/index.html) 关注如何在视频生成时持续输入拖拽轨迹或镜头控制信号。

[↑ 专题脑图](#map)

## 可交互世界模型 {#world}

**走出房间再回来，看到的还是原来那个房间吗？** 相邻帧流畅，并不意味着模型记得视野之外的环境。

- [Genie](https://deepmind.google/models/genie/)：如何用键鼠探索环境，同时用语言改变场景？
- [WorldPlay](https://arxiv.org/abs/2512.14614)：如何保持长程空间一致性？
- [ShowNow](https://arxiv.org/abs/2611.34693)：能否预先生成几种可能的未来，缩短操作到显示的等待时间？

[↑ 专题脑图](#map)

## 实时生成式渲染 {#render}

**世界状态一定要由视频模型维护吗？** 可以由游戏引擎执行动作、维护位置和规则，再让视频模型把简化画面变成目标风格。

[EdenLive](https://arxiv.org/abs/2612.11880) 将模拟与渲染分开。另一类输入是真实视频流：[LiveEdit](https://arxiv.org/abs/2606.26740) 研究实时编辑时如何保留未修改区域。

[↑ 专题脑图](#map)

## 交互式数字人 {#avatar}

**人物不说话时，如何表现出正在倾听？** 除了口型同步，还要处理目光、表情和说话状态的转换。

[Beyond Monologue](https://arxiv.org/abs/2604.10367) 关注说话与倾听行为，[Omni-LiveAvatar](https://arxiv.org/abs/2608.13602) 关注长时间的视听同步和身份稳定。

[↑ 专题脑图](#map)

## 全双工视听生成 {#duplex}

**用户突然打断时，谁决定角色应该停下来、继续说，还是改变动作？** 这里不仅要生成画面，还要根据持续输入决定下一步行为。

- [Wan-Streamer v0.3](https://arxiv.org/abs/2607.15038)：将持续的世界背景与变化的事件流分开表达。
- [Duo](https://arxiv.org/abs/2611.15131) · [代码](https://github.com/inclusionAI/Duo)：将意图决策和视听生成分成两个模块。

[对照：MOSS-Live 为什么是全双工，却不生成视频？](./duplex) · [↑ 专题脑图](#map)

## 共同技术：流式视频生成 {#streaming}

| 研究问题 | 从哪里看起 |
| --- | --- |
| 推理时用自己生成的历史，如何减少误差累积？ | [Self Forcing](https://arxiv.org/abs/2506.08009) |
| 如何把双向视频扩散模型变成少步、因果、可控制的生成模型？ | [minWM 训练流程](https://github.com/shengshu-ai/minWM) |
| 如何同时缩短启动等待、减少卡顿和加快动作响应？ | [Reflex](https://arxiv.org/abs/2612.05223) |

比较不同路线时，分开看 **每秒生成多少帧、第一帧多久出现、操作后多久看见变化**。即使视频一直流畅播放，用户的新指令也可能还在队列里等待。

[↑ 专题脑图](#map) · [← 全局脑图](./)
