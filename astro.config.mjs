import { defineConfig } from 'astro/config';
import tailwind from '@astrojs/tailwind';
import sitemap from '@astrojs/sitemap';
import rehypeSlug from 'rehype-slug';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import rehypeExternalLinks from 'rehype-external-links';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeTableWrap from './src/utils/rehype-table-wrap.mjs';
import rehypeReferences from './src/utils/rehype-references.mjs';
import rehypeBaseImage from './src/utils/rehype-base-image.mjs';

// ===== 部署配置 =====
// BASE 与 GitHub 仓库名保持一致（仓库名 AIInfraNotes -> '/AIInfraNotes'）
// 改仓库名只需改这一行; md 里的图片统一写 /images/xxx, 由 rehypeBaseImage 自动加前缀
const BASE = '/AIInfraNotes';
const SITE = 'https://YiShui-I.github.io';

export default defineConfig({
  site: SITE,
  base: BASE,
  integrations: [tailwind(), sitemap()],
  experimental: {
    contentLayer: true,
  },
  markdown: {
    shikiConfig: {
      langAlias: { cuda: 'cpp' },
      themes: {
        light: 'github-light',
        dark: 'github-dark',
      },
      defaultColor: 'light',
      wrap: false,
    },
    remarkPlugins: [remarkMath],
    rehypePlugins: [
      rehypeSlug,
      [rehypeAutolinkHeadings, { behavior: 'wrap' }],
      [rehypeExternalLinks, { target: '_blank', rel: ['nofollow', 'noopener'] }],
      rehypeKatex,
      rehypeTableWrap,
      rehypeReferences,
      [rehypeBaseImage, { base: BASE }],
    ],
  },
});
