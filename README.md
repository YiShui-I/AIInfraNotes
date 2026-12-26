# AIInfra Notes

> 从零开始搭建大模型 —— AI Infra 学习笔记

基于 [Astro](https://astro.build) 构建的静态文档站，支持：

- Markdown 笔记（`docs/guides/`）
- 代码高亮（Shiki，明暗双主题）
- 数学公式（KaTeX，`$...$` / `$$...$$`）
- 全文搜索（Pagefind，发布到 Pages 后生效）
- 侧边栏模块分组、页内目录、上一篇/下一篇

## 本地开发

```bash
npm install
npm run dev        # http://localhost:4321/AIInfraNotes/
```

## 目录结构

```
docs/guides/<模块>/<文章>.md   # 笔记正文（frontmatter 见下）
public/images/                # 图片（笔记中写 /images/xxx.png，自动拼 base）
scripts/convert-notes.py      # 从 ../AIInfra 的 ipynb + 图片库 重新生成笔记
src/pages/guides/[...slug].astro
src/components/               # 侧边栏、目录、搜索、复制按钮等
astro.config.mjs              # site / base 配置
```

## 文章 frontmatter

```yaml
---
title: "4.3 模型骨架与核心算子"
description: "一句话摘要"
pubDate: 2026-12-25
category: "nano-vllm"        # prerequisites | cuda-optimization | inference-optimization | nano-vllm
order: 30
tags: ["nano-vllm", "源码解读"]
---
```

## 从 notebook 重新生成

改了 `../AIInfra` 里的 `.ipynb` 或 `图片库/` 后，在站点根目录执行：

```bash
python scripts/convert-notes.py
```

脚本会重建 `docs/guides/` 并把图片库复制到 `public/images/`。

## 部署到 GitHub Pages

- 仓库：<https://github.com/YiShui-I/AIInfraNotes>
- 在线地址：<https://YiShui-I.github.io/AIInfraNotes/>
- 每次 `git push` 到 `main` 自动触发 `.github/workflows/deploy.yml` 构建部署（GitHub Actions 为 Pages 的 Source）。

本地改完笔记后同步：

```bash
python scripts/convert-notes.py   # 若改了 ../AIInfra 的 ipynb 或图片库
npm run build                     # 可选：本地验证构建
git add -A && git commit -m "update notes" && git push
```

## 模板来源

站点视觉模板来自开源项目 [caomaolufei/AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide)，已裁剪为仅保留笔记指南板块。
