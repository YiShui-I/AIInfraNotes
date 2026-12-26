export const GUIDE_CATEGORIES = {
  'prerequisites': {
    label: '模块一：基础知识',
    shortLabel: '基础知识',
    description: '数学基础、GPU 硬件架构与并行通信',
    order: 1,
    color: '#5f8172',
  },
  'cuda-optimization': {
    label: '模块二：CUDA编程基础',
    shortLabel: 'CUDA 编程',
    description: 'CUDA 编程模型、性能优化与经典算子实现',
    order: 2,
    color: '#a8744c',
  },
  'inference-optimization': {
    label: '模块三：推理部署',
    shortLabel: '推理部署',
    description: '推理引擎核心技术：PageAttention、连续批处理、Prefix Cache',
    order: 3,
    color: '#2f5d50',
  },
  'nano-vllm': {
    label: '模块四：nano-vllm源码解读',
    shortLabel: 'nano-vllm',
    description: '逐层拆解 nano-vllm：架构、generate 流程与核心算子',
    order: 4,
    color: '#7c6a52',
  },
} as const;

export type CategorySlug = keyof typeof GUIDE_CATEGORIES;

export const CATEGORY_SLUGS = Object.keys(GUIDE_CATEGORIES) as CategorySlug[];

export type NoteStatus = 'todo' | 'learning' | 'done';

export const STATUS_META: Record<NoteStatus, { label: string; dot: string; pill: string }> = {
  done: {
    label: '已学完',
    dot: 'bg-accent',
    pill: 'bg-accent-soft text-accent',
  },
  learning: {
    label: '学习中',
    dot: 'bg-warm',
    pill: 'bg-warm/15 text-warm',
  },
  todo: {
    label: '未开始',
    dot: 'bg-line',
    pill: 'bg-ink/5 text-muted',
  },
};
