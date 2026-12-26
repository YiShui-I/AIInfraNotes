# Denry 的学习日志

> 记录 AI Infra 每天学了什么。纸感米白 + 墨绿的个人学习工作台，基于 Astro 构建，自动部署到 GitHub Pages。

- 在线地址：<https://YiShui-I.github.io/AIInfraNotes/>
- 仓库：<https://github.com/YiShui-I/AIInfraNotes>

## 站点结构

| 路由 | 说明 |
|---|---|
| `/` | 首页：今日状态、最近日志、学习热力图、模块进度、近 7 天投入 |
| `/journal/` | 日志时间线：按月分组、学习热力图、按模块筛选 |
| `/journal/2026-12-26/` | 单日日志：正文、时长、清单完成率、关联章节笔记、上一页/下一页 |
| `/notes/` | 笔记书架：4 个模块的完成度和每章状态 |
| `/notes/...` | 阅读页：保留目录 / KaTeX / Shiki / 搜索，底部有「学习轨迹」 |
| `/progress/` | 进度页：连续记录、累计投入、热力图、模块进度、正在学习 |

所有统计（连续天数、热力图、模块进度、清单完成率）都在构建时由 `docs/` 里的内容自动汇总，不需要手动填写数字。

## 每天写日志

```bash
# 1. 生成当天模板（北京时间）
python scripts/new-log.py

# 也可以带参数
python scripts/new-log.py --title "搞懂 KV Cache 两条路径" --minutes 90 --module nano-vllm
python scripts/new-log.py --chapter "模块四-nano-vllm源码解读/4.3-模型骨架与核心算子"

# 2. 编辑 docs/journal/YYYY-MM-DD.md，然后发布
git add -A && git commit -m "log: 2026-12-27" && git push
```

日志文件：`docs/journal/YYYY-MM-DD.md`

```yaml
---
date: 2026-12-27
title: "搞懂 KV Cache 两条路径"      # 必填
summary: "BlockManager 管分配，Prefix Caching 管复用"   # 卡片摘要，留空自动取正文首行
tags: ["KV Cache"]
module: nano-vllm        # 可选：prerequisites | cuda-optimization | inference-optimization | nano-vllm
minutes: 90              # 可选：学习时长（分钟）
chapter: "模块四-nano-vllm源码解读/4.3-模型骨架与核心算子"   # 可选：关联章节笔记
---
```

正文建议分四段：`今日清单`（用 `- [x]` / `- [ ]` 写，会自动算完成率）、`今天学了什么`、`卡住了`、`明天`。

## 维护笔记状态

`docs/guides/<模块>/<章节>.md` 的 frontmatter 里：

```yaml
status: done      # done 已学完 | learning 学习中 | todo 未开始
```

- 现有 19 篇笔记默认 `done`；之后重新整理可直接改这个字段。
- `learning` 的章节会出现在首页/进度页的「正在学习」里。
- 运行 `python scripts/convert-notes.py` 从 `../AIInfra` 的 ipynb + 图片库重建笔记时，**会保留已有的 status**；新笔记默认 `learning`。

## 目录结构

```
docs/journal/*.md         # 每日学习日志（自己写）
docs/guides/<模块>/*.md   # 章节笔记（convert-notes.py 生成，可手动改 status）
public/images/            # 笔记图片
scripts/new-log.py        # 生成当天日志模板
scripts/convert-notes.py  # 从 ../AIInfra 的 ipynb + 图片库重建 docs/guides 和图片
src/content/config.ts     # 两个内容集合：guides / journal
src/utils/site.ts         # 站点信息、日期与时长格式化
src/utils/stats.ts        # 统计聚合：连续天数、热力图、模块进度、清单完成率
src/pages/                # index / journal / notes / progress
```

## 本地开发

```bash
npm install
npm run dev        # http://localhost:4321/AIInfraNotes/
npm run build      # astro check + 构建 + pagefind 索引
npm run preview
```

## 部署

push 到 `main` 分支后由 `.github/workflows/deploy.yml` 自动构建并部署到 GitHub Pages。
首次上线时已在仓库上开启 Pages（Source = GitHub Actions），之后无需再操作。

## 模板来源

最初视觉模板参考了开源项目 [caomaolufei/AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide)，现已改写为个人学习日志的信息架构与纸感视觉。
