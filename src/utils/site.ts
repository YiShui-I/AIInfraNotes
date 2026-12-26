/**
 * 全站共享的站点信息与日期工具（不依赖时区，日期统一用 YYYY-MM-DD 字符串）
 */
export const SITE = {
  title: 'Denry 的学习日志',
  author: 'Denry',
  subtitle: '从零开始搭建大模型 · AI Infra 学习记录',
  description: 'Denry 的 AI Infra 学习日志：记录每天学了什么，整理章节笔记，追踪学习进度。',
  github: 'https://github.com/YiShui-I/AIInfraNotes',
};

const RAW_BASE = import.meta.env.BASE_URL || '/';
const BASE = RAW_BASE.replace(/\/$/, '');

/** 站内路径加 base 前缀：'/journal/' -> '/AIInfraNotes/journal/' */
export function getPath(path: string): string {
  if (!BASE) return path;
  return `${BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

const WEEKDAYS = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
const WEEKDAYS_SHORT = ['日', '一', '二', '三', '四', '五', '六'];

export function isDateStr(s: string): boolean {
  return /^\d{4}-\d{2}-\d{2}$/.test(s);
}

export function parseYMD(s: string) {
  const [y, m, d] = s.split('-').map(Number);
  const dow = new Date(Date.UTC(y, m - 1, d)).getUTCDay();
  return { y, m, d, dow };
}

/** 日期加减天数，返回 YYYY-MM-DD */
export function addDays(s: string, n: number): string {
  const { y, m, d } = parseYMD(s);
  const dt = new Date(Date.UTC(y, m - 1, d + n));
  const mm = String(dt.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(dt.getUTCDate()).padStart(2, '0');
  return `${dt.getUTCFullYear()}-${mm}-${dd}`;
}

/** 周一为 0，周日为 6 */
export function weekdayIndexMon(s: string): number {
  return (parseYMD(s).dow + 6) % 7;
}

export function weekdayCN(s: string): string {
  return WEEKDAYS[parseYMD(s).dow];
}

export function weekdayShort(s: string): string {
  return WEEKDAYS_SHORT[parseYMD(s).dow];
}

/** 按北京时间取「今天」 */
export function todayStr(): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(new Date());
}

export function formatDateCN(s: string): string {
  const { y, m, d } = parseYMD(s);
  return `${y}年${m}月${d}日`;
}

export function formatDateShort(s: string): string {
  const { m, d } = parseYMD(s);
  return `${m}月${d}日`;
}

export function formatMonthCN(s: string): string {
  const { y, m } = parseYMD(s);
  return `${y}年${m}月`;
}

/** 分钟 -> 45 分钟 / 1.5 小时 */
export function formatMinutes(min: number): string {
  if (!min || min <= 0) return '0 分钟';
  if (min < 60) return `${Math.round(min)} 分钟`;
  const h = min / 60;
  return `${Number.isInteger(h) ? h : h.toFixed(1)} 小时`;
}

/** 取笔记在 URL 中使用的 slug（id 已是不带扩展名的相对路径） */
export function noteHref(id: string): string {
  return getPath(`/notes/${id}/`);
}

export function journalHref(date: string): string {
  return getPath(`/journal/${date}/`);
}
