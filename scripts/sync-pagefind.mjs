// 把构建产物 dist/pagefind 同步到 public/pagefind（本地 dev 预览搜索用）
// 逐文件覆盖复制，不删除目录，兼容 Windows / Linux
import { copyFileSync, existsSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const src = 'dist/pagefind';
const dest = 'public/pagefind';

if (!existsSync(src)) {
  console.log('[pagefind] dist/pagefind 不存在，跳过同步');
  process.exit(0);
}

let count = 0;
function walk(from, to) {
  mkdirSync(to, { recursive: true });
  for (const name of readdirSync(from)) {
    const s = join(from, name);
    const d = join(to, name);
    if (statSync(s).isDirectory()) {
      walk(s, d);
    } else {
      copyFileSync(s, d);
      count += 1;
    }
  }
}

walk(src, dest);
console.log(`[pagefind] synced ${count} files -> ${dest}`);
