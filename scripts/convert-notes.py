#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 AIInfra 目录下的 Jupyter 笔记(.ipynb) + 图片库 转成 Astro 内容(md + public/images)。

规则:
- 每个 notebook 的 markdown cell 按顺序拼接成一篇 md
- 图片库图片复制到 public/images/, md 中引用统一改成 /images/<url-encoded>
- cell 内嵌附件(attachment:xxx)导出成 public/images/<文件名>_attN.png
- 输出路径: docs/guides/<模块目录>/<清洗后的文件名>.md

可重复执行(每次重建 docs/guides)。
"""
import json
import re
import shutil
import sys
import urllib.parse
from datetime import datetime
from pathlib import Path

SITE_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = (SITE_ROOT / '..' / 'AIInfra').resolve()
GUIDES_DIR = SITE_ROOT / 'docs' / 'guides'
IMAGES_DIR = SITE_ROOT / 'public' / 'images'

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp'}

# 模块目录名 -> (category, 站点内目录名, tags)
MODULES = {
    '1. 基础知识': ('prerequisites', '模块一-基础知识', ['基础知识']),
    '2. CUDA编程基础': ('cuda-optimization', '模块二-CUDA编程基础', ['CUDA']),
    '3. 推理部署': ('inference-optimization', '模块三-推理部署', ['推理部署']),
    '4. nano-vllm源码解读': ('nano-vllm', '模块四-nano-vllm源码解读', ['nano-vllm', '源码解读']),
}

IMG_MD_RE = re.compile(r'!\[([^\]]*)\]\(\s*<?(?:\.\./)*图片库/([^)>]+?)>?\s*\)')
ATT_MD_RE = re.compile(r'!\[([^\]]*)\]\(\s*attachment:([^)]+?)\s*\)')


def clean_name(s: str) -> str:
    """清洗成可用于文件名的字符串。"""
    s = s.replace('：', '-').replace('—', '-').replace('－', '-')
    s = re.sub(r'[\\/:*?"<>|]', '-', s)
    s = re.sub(r'\s+', '-', s.strip())
    s = re.sub(r'-{2,}', '-', s).strip('-')
    return s


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def image_url(filename: str) -> str:
    return '/images/' + urllib.parse.quote(filename)


def plain_text(md: str) -> str:
    """粗提取纯文本做 description。"""
    text = re.sub(r'```.*?```', ' ', md, flags=re.S)
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', ' ', text)
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'[#>*`_~|-]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def strip_title_line(md: str, title: str) -> str:
    """去掉正文开头与 title 重复的一级标题行。"""
    lines = md.lstrip('\n').split('\n')
    if lines and lines[0].startswith('# '):
        h = lines[0][2:].strip()
        if h == title or h.replace(' ', '') == title.replace(' ', ''):
            return '\n'.join(lines[1:]).lstrip('\n')
    return md


def convert_notebook(nb_path: Path, out_path: Path, category: str, order: int,
                     base_tags: list, img_dir: Path, status: str = 'learning'):
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    title = nb_path.stem
    parts = []

    for cell in nb.get('cells', []):
        if cell.get('cell_type') != 'markdown':
            continue
        src = ''.join(cell.get('source', []))

        # 1) 内嵌附件 -> public/images
        if cell.get('attachments'):
            for m in list(ATT_MD_RE.finditer(src)):
                name = m.group(2)
                att = cell['attachments'].get(name, {})
                for mime, b64 in att.items():
                    ext = mime.split('/')[-1].replace('jpeg', 'jpg')
                    fname = f'{clean_name(title)}_att{len(list(img_dir.glob(f"{clean_name(title)}_att*"))) + 1}.{ext}'
                    (img_dir / fname).write_bytes(__import__('base64').b64decode(b64))
                    alt = m.group(1) or Path(name).stem
                    src = src.replace(m.group(0), f'![{alt}]({image_url(fname)})')
                    break

        # 2) 图片库相对路径 -> /images/<url-encoded>
        def repl(m):
            alt, fname = m.group(1), m.group(2).strip()
            if fname not in lib_files:
                print(f'  [WARN] 图片库中找不到: {fname}  (引用自 {nb_path.name})')
            alt = alt or Path(fname).stem
            return f'![{alt}]({image_url(fname)})'

        src = IMG_MD_RE.sub(repl, src)
        parts.append(src.strip('\n'))

    body = '\n\n'.join(p for p in parts if p.strip())
    body = strip_title_line(body, title)

    desc = plain_text(body)[:80].strip()
    if len(plain_text(body)) > 80:
        desc = desc.rstrip('，。、；：') + '…'

    tags = list(base_tags)
    for kw in ['FlashAttention', 'GEMM', 'Softmax', 'PageAttention', 'Prefix Cache',
               'Chunked Prefill', 'ContinusBatcing', 'Attention', 'Qwen3', 'KV']:
        if kw.lower() in title.lower() and kw not in tags:
            tags.append(kw)

    mtime = datetime.fromtimestamp(nb_path.stat().st_mtime)
    fm = [
        '---',
        f'title: {json.dumps(title, ensure_ascii=False)}',
        f'description: {json.dumps(desc or title, ensure_ascii=False)}',
        f'pubDate: {mtime.strftime("%Y-%m-%d")}',
        f'category: {json.dumps(category)}',
        f'order: {order}',
        f'status: {status}',
        f'tags: {json.dumps(tags, ensure_ascii=False)}',
        '---',
        '',
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(fm) + body + '\n', encoding='utf-8')
    return title


def convert_plain_md(src: Path, out_path: Path, category: str, order: int, tags: list,
                     status: str = 'learning'):
    text = src.read_text(encoding='utf-8').strip()
    title = 'nano-vllm 可以自己改进的点'
    desc = plain_text(text)[:80] or title
    mtime = datetime.fromtimestamp(src.stat().st_mtime)
    fm = [
        '---',
        f'title: {json.dumps(title, ensure_ascii=False)}',
        f'description: {json.dumps(desc, ensure_ascii=False)}',
        f'pubDate: {mtime.strftime("%Y-%m-%d")}',
        f'category: {json.dumps(category)}',
        f'order: {order}',
        f'status: {status}',
        f'tags: {json.dumps(tags, ensure_ascii=False)}',
        '---',
        '',
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(fm) + text + '\n', encoding='utf-8')
    return title


def read_existing_statuses() -> dict:
    """重建 docs/guides 之前，先记住已有笔记里的 status 字段。"""
    statuses = {}
    if not GUIDES_DIR.exists():
        return statuses
    for p in GUIDES_DIR.rglob('*.md'):
        head = p.read_text(encoding='utf-8')[:1200]
        m = re.search(r'^status:\s*(todo|learning|done)\s*$', head, re.M)
        if m:
            statuses[p.relative_to(GUIDES_DIR).as_posix()] = m.group(1)
    return statuses


def main():
    global lib_files
    if not SRC_ROOT.exists():
        print(f'源目录不存在: {SRC_ROOT}')
        sys.exit(1)

    # 先保留已有笔记的 status（done/learning/todo），避免重建时丢失
    existing_statuses = read_existing_statuses()
    print(f'[status] 保留已有状态 {len(existing_statuses)} 条')

    # 不删除整个目录：直接按原路径覆盖写入（保留已有 status 与目录结构，避免触发安全删除）
    GUIDES_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 复制图片库
    lib_dir = SRC_ROOT / '图片库'
    lib_files = set()
    copied = 0
    for f in sorted(lib_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            shutil.copy2(f, IMAGES_DIR / f.name)
            lib_files.add(f.name)
            copied += 1
    print(f'[images] 复制 {copied} 张图片 -> public/images')

    total = 0
    for mod_dir, (category, out_dir, base_tags) in MODULES.items():
        src_dir = SRC_ROOT / mod_dir
        if not src_dir.exists():
            print(f'[WARN] 模块目录不存在: {src_dir}')
            continue
        nbs = sorted(src_dir.rglob('*.ipynb'), key=lambda p: natural_key(str(p.relative_to(src_dir))))
        mds = sorted(src_dir.rglob('*.md'), key=lambda p: natural_key(str(p.relative_to(src_dir))))
        order = 0
        for nb in nbs:
            order += 10
            out = GUIDES_DIR / out_dir / (clean_name(nb.stem) + '.md')
            rel = out.relative_to(GUIDES_DIR).as_posix()
            t = convert_notebook(nb, out, category, order, base_tags, IMAGES_DIR,
                                 status=existing_statuses.get(rel, 'learning'))
            total += 1
            print(f'  [{category}] {nb.relative_to(SRC_ROOT)} -> {out.relative_to(SITE_ROOT)}')
        for md in mds:
            order += 10
            out = GUIDES_DIR / out_dir / (clean_name(md.stem) + '.md')
            rel = out.relative_to(GUIDES_DIR).as_posix()
            t = convert_plain_md(md, out, category, order, base_tags,
                                 status=existing_statuses.get(rel, 'learning'))
            total += 1
            print(f'  [{category}] {md.relative_to(SRC_ROOT)} -> {out.relative_to(SITE_ROOT)}')

    print(f'[done] 共转换 {total} 篇笔记')


if __name__ == '__main__':
    main()
