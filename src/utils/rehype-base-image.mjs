/**
 * 给 markdown 里的 <img src="/images/..."> 自动加上站点 base 前缀。
 * 这样 md 中可以统一写 /images/xxx.png, base 只在 astro.config.mjs 里配置一次。
 */
export default function rehypeBaseImage(options = {}) {
  const base = (options.base || '/').replace(/\/$/, '');

  const walk = (node) => {
    if (
      node.type === 'element' &&
      node.tagName === 'img' &&
      typeof node.properties?.src === 'string'
    ) {
      const src = node.properties.src;
      if (base && src.startsWith('/images/')) {
        node.properties.src = base + src;
      }
    }
    if (node.children) node.children.forEach(walk);
  };

  return (tree) => walk(tree);
}
