#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""新建当天的学习日志模板：docs/journal/YYYY-MM-DD.md

用法:
    python scripts/new-log.py
    python scripts/new-log.py --title "搞懂 KV Cache 两条路径" --minutes 90 --module nano-vllm
    python scripts/new-log.py --date 2026-12-27 --chapter "模块四-nano-vllm源码解读/4.3-模型骨架与核心算子"
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SITE_ROOT = Path(__file__).resolve().parent.parent
JOURNAL_DIR = SITE_ROOT / 'docs' / 'journal'
MODULES = ['prerequisites', 'cuda-optimization', 'inference-optimization', 'nano-vllm']
WEEKDAYS = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']


def today_str() -> str:
    # 固定按北京时间取日期，和站点里「今天」的口径一致
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d')


def build_template(date_s: str, title: str, summary: str, module: str | None,
                   minutes: int | None, chapter: str | None, tags: list) -> str:
    fm = [
        '---',
        f'date: {date_s}',
        f'title: {title!r}'.replace("'", '"'),
    ]
    if summary:
        fm.append(f'summary: "{summary}"')
    else:
        fm.append('summary: ""')
    fm.append('tags: [' + ', '.join(f'"{t}"' for t in tags) + ']')
    if module:
        fm.append(f'module: {module}')
    else:
        fm.append('# module: nano-vllm        # 可选: prerequisites | cuda-optimization | inference-optimization | nano-vllm')
    if minutes is not None:
        fm.append(f'minutes: {minutes}')
    else:
        fm.append('# minutes: 60              # 可选: 本次学习时长（分钟）')
    if chapter:
        fm.append(f'chapter: "{chapter}"')
    else:
        fm.append('# chapter: "模块四-nano-vllm源码解读/4.3-模型骨架与核心算子"  # 可选: 关联章节笔记 id')
    fm.append('---')
    return '\n'.join(fm) + '''

## 今日清单

- [ ] 

## 今天学了什么

- 

## 卡住了

- 

## 明天

- 
'''


def main():
    ap = argparse.ArgumentParser(description='新建一篇学习日志')
    ap.add_argument('--date', default=today_str(), help='日期 YYYY-MM-DD，默认今天（北京时间）')
    ap.add_argument('--title', default=None, help='标题，默认「N月N日 学习记录」')
    ap.add_argument('--summary', default='', help='一句话摘要')
    ap.add_argument('--module', choices=MODULES, default=None, help='所属模块')
    ap.add_argument('--minutes', type=int, default=None, help='学习时长（分钟）')
    ap.add_argument('--chapter', default=None, help='关联笔记 id（docs/guides 下的相对路径，不带 .md）')
    ap.add_argument('--tags', default='', help='标签，逗号分隔')
    ap.add_argument('--force', action='store_true', help='覆盖已存在的日志')
    args = ap.parse_args()

    try:
        d = datetime.strptime(args.date, '%Y-%m-%d')
    except ValueError:
        sys.exit('日期格式应为 YYYY-MM-DD')

    out = JOURNAL_DIR / f'{args.date}.md'
    title = args.title or f'{d.month}月{d.day}日 学习记录'
    tags = [t.strip() for t in args.tags.split(',') if t.strip()]

    if out.exists() and not args.force:
        print(f'日志已存在，未覆盖: {out}')
        print('（如需覆盖请加 --force）')
        return

    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(build_template(args.date, title, args.summary, args.module,
                                  args.minutes, args.chapter, tags), encoding='utf-8')
    print(f'已创建日志: {out.relative_to(SITE_ROOT)}  ({WEEKDAYS[d.weekday()]})')
    print('写完后运行: npm run build 本地校验，然后 git add -A && git commit -m "log" && git push')


if __name__ == '__main__':
    main()
