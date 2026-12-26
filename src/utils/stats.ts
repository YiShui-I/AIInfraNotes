import { getCollection, type CollectionEntry } from 'astro:content';
import {
  GUIDE_CATEGORIES,
  CATEGORY_SLUGS,
  type CategorySlug,
  type NoteStatus,
} from './categories';
import {
  addDays,
  todayStr,
  weekdayIndexMon,
  weekdayShort,
  isDateStr,
} from './site';

export interface NoteMeta {
  entry: CollectionEntry<'guides'>;
  id: string;
  title: string;
  description: string;
  category: CategorySlug;
  order: number;
  status: NoteStatus;
  tags: string[];
  pubDate: Date;
}

export interface JournalMeta {
  entry: CollectionEntry<'journal'>;
  id: string;
  date: string;
  title: string;
  summary: string;
  module?: CategorySlug;
  chapter?: string;
  minutes: number;
  tags: string[];
  tasksDone: number;
  tasksTotal: number;
}

export interface DayCell {
  date: string;
  minutes: number;
  hasLog: boolean;
  level: 0 | 1 | 2 | 3 | 4;
  future: boolean;
}

export interface ModuleStats {
  slug: CategorySlug;
  label: string;
  shortLabel: string;
  description: string;
  order: number;
  color: string;
  total: number;
  done: number;
  learning: number;
  todo: number;
  percent: number;
  minutes: number;
  notes: NoteMeta[];
}

export interface WeekBar {
  date: string;
  label: string;
  minutes: number;
  hasLog: boolean;
  isToday: boolean;
}

export interface SiteStats {
  today: string;
  todayLog: JournalMeta | null;
  journals: JournalMeta[];
  notes: NoteMeta[];
  totalDays: number;
  totalMinutes: number;
  streak: number;
  longestStreak: number;
  weekDays: number;
  weekMinutes: number;
  weekBars: WeekBar[];
  heatmapDays: DayCell[];
  heatmapWeeks: number;
  modules: ModuleStats[];
  notesSummary: { total: number; done: number; learning: number; todo: number };
}

function excerptFromBody(body: string): string {
  const lines = body
    .split('\n')
    .map((l) => l.trim())
    .filter(
      (l) =>
        l &&
        !l.startsWith('#') &&
        !l.startsWith('- [') &&
        !l.startsWith('```') &&
        !l.startsWith('|') &&
        !l.startsWith('---')
    );
  const text = lines
    .join(' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[*_`>#]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  return text.length > 80 ? `${text.slice(0, 80).replace(/[，。、；：,.;:]+$/, '')}…` : text;
}

function parseTasks(body: string): { done: number; total: number } {
  const done = (body.match(/^\s*[-*]\s+\[[xX]\]/gm) || []).length;
  const todo = (body.match(/^\s*[-*]\s+\[ \]/gm) || []).length;
  return { done, total: done + todo };
}

function bodyOf(entry: { body?: string }): string {
  return entry.body ?? '';
}

export async function getNotes(): Promise<NoteMeta[]> {
  const entries = await getCollection('guides', ({ data }) => !data.draft);
  return entries
    .map((entry) => ({
      entry,
      id: entry.id,
      title: entry.data.title,
      description: entry.data.description,
      category: entry.data.category as CategorySlug,
      order: entry.data.order,
      status: entry.data.status as NoteStatus,
      tags: entry.data.tags ?? [],
      pubDate: entry.data.pubDate,
    }))
    .sort((a, b) => {
      const ca = GUIDE_CATEGORIES[a.category]?.order ?? 99;
      const cb = GUIDE_CATEGORIES[b.category]?.order ?? 99;
      return ca !== cb ? ca - cb : a.order - b.order;
    });
}

export async function getJournals(): Promise<JournalMeta[]> {
  const entries = await getCollection('journal', ({ data }) => !data.draft);
  return entries
    .map((entry) => {
      const body = bodyOf(entry as { body?: string });
      const { done, total } = parseTasks(body);
      const id = isDateStr(entry.id)
        ? entry.id
        : entry.data.date.toISOString().slice(0, 10);
      const summary = (entry.data.summary || '').trim() || excerptFromBody(body);
      return {
        entry,
        id,
        date: id,
        title: entry.data.title,
        summary,
        module: entry.data.module as CategorySlug | undefined,
        chapter: entry.data.chapter,
        minutes: entry.data.minutes ?? 0,
        tags: entry.data.tags ?? [],
        tasksDone: done,
        tasksTotal: total,
      };
    })
    .sort((a, b) => (a.id < b.id ? 1 : a.id > b.id ? -1 : 0));
}

export async function getSiteStats(opts: { weeks?: number } = {}): Promise<SiteStats> {
  const [journals, notes] = await Promise.all([getJournals(), getNotes()]);
  const weeks = opts.weeks ?? 26;
  const today = todayStr();
  const jmap = new Map(journals.map((j) => [j.id, j]));

  const totalDays = journals.length;
  const totalMinutes = journals.reduce((s, j) => s + (j.minutes || 0), 0);

  // 当前连续天数：今天已记录从今天起算，否则给一天宽限从昨天起算
  let streak = 0;
  let cursor = jmap.has(today) ? today : addDays(today, -1);
  while (jmap.has(cursor)) {
    streak += 1;
    cursor = addDays(cursor, -1);
  }

  // 历史最长连续天数
  let longestStreak = 0;
  let run = 0;
  let prev: string | null = null;
  for (const j of [...journals].sort((a, b) => (a.id < b.id ? -1 : 1))) {
    run = prev && addDays(prev, 1) === j.id ? run + 1 : 1;
    longestStreak = Math.max(longestStreak, run);
    prev = j.id;
  }

  // 本周（周一到周日）
  const monday = addDays(today, -weekdayIndexMon(today));
  const weekDates = Array.from({ length: 7 }, (_, i) => addDays(monday, i));
  const weekDays = weekDates.filter((d) => jmap.has(d)).length;
  const weekMinutes = weekDates.reduce((s, d) => s + (jmap.get(d)?.minutes || 0), 0);

  // 最近 7 天柱状数据
  const weekBars: WeekBar[] = Array.from({ length: 7 }, (_, i) => {
    const d = addDays(today, i - 6);
    const j = jmap.get(d);
    return {
      date: d,
      label: weekdayShort(d),
      minutes: j?.minutes || 0,
      hasLog: Boolean(j),
      isToday: d === today,
    };
  });

  // 热力图：按周列排列，起始为 weeks 周前的周一，结束为本周日
  const end = addDays(today, 6 - weekdayIndexMon(today));
  const start = addDays(end, -(weeks * 7 - 1));
  const heatmapDays: DayCell[] = [];
  for (let i = 0; i < weeks * 7; i += 1) {
    const d = addDays(start, i);
    const j = jmap.get(d);
    const min = j?.minutes || 0;
    let level: DayCell['level'] = 0;
    if (j) {
      level = min <= 30 ? 1 : min <= 60 ? 2 : min <= 120 ? 3 : 4;
      if (min > 0 && min <= 30) level = 1;
    }
    heatmapDays.push({ date: d, minutes: min, hasLog: Boolean(j), level, future: d > today });
  }

  const modules: ModuleStats[] = CATEGORY_SLUGS.map((slug) => {
    const meta = GUIDE_CATEGORIES[slug];
    const items = notes.filter((n) => n.category === slug);
    const done = items.filter((n) => n.status === 'done').length;
    const learning = items.filter((n) => n.status === 'learning').length;
    const todo = items.filter((n) => n.status === 'todo').length;
    const minutes = journals
      .filter((j) => j.module === slug)
      .reduce((s, j) => s + (j.minutes || 0), 0);
    return {
      slug,
      label: meta.label,
      shortLabel: meta.shortLabel,
      description: meta.description,
      order: meta.order,
      color: meta.color,
      total: items.length,
      done,
      learning,
      todo,
      percent: items.length ? Math.round((done / items.length) * 100) : 0,
      minutes,
      notes: items,
    };
  });

  return {
    today,
    todayLog: jmap.get(today) ?? null,
    journals,
    notes,
    totalDays,
    totalMinutes,
    streak,
    longestStreak,
    weekDays,
    weekMinutes,
    weekBars,
    heatmapDays,
    heatmapWeeks: weeks,
    modules,
    notesSummary: {
      total: notes.length,
      done: notes.filter((n) => n.status === 'done').length,
      learning: notes.filter((n) => n.status === 'learning').length,
      todo: notes.filter((n) => n.status === 'todo').length,
    },
  };
}
