import defaultTheme from 'tailwindcss/defaultTheme';
import typography from '@tailwindcss/typography';

/** 语义化颜色：值来自 global.css 里的 CSS 变量（RGB 三通道） */
const c = (name) => `rgb(var(--c-${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{astro,html,js,jsx,md,mdx,svelte,ts,tsx,vue}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        paper: c('bg'),
        'paper-soft': c('bg-soft'),
        surface: c('surface'),
        ink: c('ink'),
        muted: c('muted'),
        line: c('line'),
        accent: c('accent'),
        'accent-soft': c('accent-soft'),
        warm: c('warm'),
      },
      fontFamily: {
        sans: [
          'Inter',
          '"PingFang SC"',
          '"Hiragino Sans GB"',
          '"Microsoft YaHei"',
          ...defaultTheme.fontFamily.sans,
        ],
        serif: [
          '"Noto Serif SC"',
          '"Source Han Serif SC"',
          '"Songti SC"',
          'STSong',
          '"SimSun"',
          'serif',
        ],
        mono: ['"JetBrains Mono"', ...defaultTheme.fontFamily.mono],
      },
      typography: () => ({
        DEFAULT: {
          css: {
            '--tw-prose-body': 'rgb(var(--c-ink) / 0.84)',
            '--tw-prose-headings': 'rgb(var(--c-ink))',
            '--tw-prose-lead': 'rgb(var(--c-muted))',
            '--tw-prose-links': 'rgb(var(--c-accent))',
            '--tw-prose-bold': 'rgb(var(--c-ink))',
            '--tw-prose-counters': 'rgb(var(--c-muted))',
            '--tw-prose-bullets': 'rgb(var(--c-muted))',
            '--tw-prose-hr': 'rgb(var(--c-line))',
            '--tw-prose-quotes': 'rgb(var(--c-ink) / 0.85)',
            '--tw-prose-quote-borders': 'rgb(var(--c-accent))',
            '--tw-prose-captions': 'rgb(var(--c-muted))',
            '--tw-prose-code': 'rgb(var(--c-accent))',
            '--tw-prose-pre-code': 'rgb(var(--c-ink))',
            '--tw-prose-pre-bg': 'rgb(var(--c-bg-soft))',
            '--tw-prose-th-borders': 'rgb(var(--c-line))',
            '--tw-prose-td-borders': 'rgb(var(--c-line))',
            maxWidth: 'none',
            color: 'rgb(var(--c-ink) / 0.84)',
            lineHeight: '1.8',
            code: {
              backgroundColor: 'rgb(var(--c-accent-soft) / 0.65)',
              borderRadius: '5px',
              padding: '2px 6px',
              fontWeight: '400',
            },
            'code::before': { content: 'none' },
            'code::after': { content: 'none' },
            img: { borderRadius: '10px' },
            pre: { borderRadius: '10px' },
            blockquote: {
              fontStyle: 'normal',
              borderRadius: '0 8px 8px 0',
              padding: '0.35em 1em',
              backgroundColor: 'rgb(var(--c-accent-soft) / 0.45)',
            },
            'blockquote p:first-of-type::before': { content: 'none' },
            'blockquote p:last-of-type::after': { content: 'none' },
          },
        },
      }),
    },
  },
  plugins: [typography],
};
