export const GUIDE_CATEGORIES = {
  'prerequisites': { label: '模块一：基础知识', icon: '📚', order: 1 },
  'cuda-optimization': { label: '模块二：CUDA编程基础', icon: '⚡', order: 2 },
  'inference-optimization': { label: '模块三：推理部署', icon: '🚀', order: 3 },
  'nano-vllm': { label: '模块四：nano-vllm源码解读', icon: '🔍', order: 4 },
} as const;

export type CategorySlug = keyof typeof GUIDE_CATEGORIES;
