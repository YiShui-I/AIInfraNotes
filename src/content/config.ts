import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const CATEGORIES = [
  'prerequisites',
  'cuda-optimization',
  'inference-optimization',
  'nano-vllm',
] as const;

/**
 * 章节笔记（docs/guides/<模块>/<章节>.md）
 * status 表示学习状态：todo 未开始 / learning 学习中 / done 已学完
 * 可在笔记页通过 frontmatter 手动调整，进度条自动汇总。
 */
const guides = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './docs/guides' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date().optional(),
    category: z.enum(CATEGORIES),
    order: z.number().default(0),
    chapter: z.number().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
    status: z.enum(['todo', 'learning', 'done']).default('learning'),
  }),
});

/**
 * 每日学习日志（docs/journal/YYYY-MM-DD.md）
 * 只有 date / title 必填，其余字段都可选；统计全部在构建时自动聚合。
 */
const journal = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './docs/journal' }),
  schema: z.object({
    date: z.coerce.date(),
    title: z.string().default('学习记录'),
    summary: z.string().default(''),
    module: z.enum(CATEGORIES).optional(),
    /** 关联的章节笔记 id，例如 "模块四-nano-vllm源码解读/4.3-模型骨架与核心算子" */
    chapter: z.string().optional(),
    /** 学习时长（分钟） */
    minutes: z.number().nonnegative().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
  }),
});

export const collections = { guides, journal };
