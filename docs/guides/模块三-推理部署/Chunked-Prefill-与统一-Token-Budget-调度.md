---
title: "Chunked Prefill 与统一 Token Budget 调度"
description: "1. Prefill 是怎么拖慢 Decode Prefill 是 Compute Bound：一次要并行处理整段 Prompt 的所有 Token，Promp…"
pubDate: 2026-12-10
category: "inference-optimization"
order: 20
status: done
tags: ["推理部署", "Chunked Prefill"]
---
## 1. Prefill 是怎么拖慢 Decode
- Prefill 是 Compute Bound：一次要并行处理整段 Prompt 的所有 Token，Prompt 越长，这一步的矩阵运算量越大、耗时越久。
- Decode 是 Memory Bound：每步只处理 1 个 Token，本身很快，用户感受到的出字速度（TPOT）就靠它一步一步稳定推进。

问题出在：Continuous Batching 是每一步重新组批的。如果某一步里，调度器把一个 4000 Token 的长 Prompt 的 Prefill 和一批 Decode 请求塞进了同一个 step，那么这一步的耗时会被那个庞大的 Prefill 计算整体拉长——同批所有 Decode 请求的这个 Token 都得等 Prefill 算完才能一起出来.在用户端的表现就是：出字很流畅，然后突然卡顿一下，再恢复流畅——TPOT 出现尖刺（P99 抖动）。

也就是说,在Decode阶段,如果是一个Token的请求,执行的是矩阵乘向量,在Transformer的每一层计算是很快的;但是Continuous Batching拼接了一个长Prompt,执行的是矩阵乘矩阵,在Transformer的每一层计算是比较慢的.相当于Batch从1变大了.

长 Prompt 还会带来大量 Attention 计算。因此，长 Prefill 通常比小批量 Decode 的单步计算更重。

![alt text](/images/Prefill%E5%92%8CDecode%E8%AE%A1%E7%AE%97%E5%AF%B9%E6%AF%94.png)

因此，Prefill 拖慢 Decode 的根本原因不是 KV Cache 不够，也不是不同请求之间存在数学上的数据依赖，而是它们共享 GPU 计算资源和同一轮迭代的完成时间。

## 2. Chunked Prefill：把长 Prefill 切块
Chunked Prefill（分块预填充） 的思路非常直接：不要求一个长 Prompt 在一步里 Prefill 完，而是把它切成若干个 Chunk（块），分散到多个 step 里逐块处理。 SARATHI 论文按等长切块；vLLM 不预设块长，每块多大由当步剩余的 Token 预算决定.

比如一个 4000 Token 的 Prompt，按每块 512 Token 切，就是 7 个满块加 1 个 416 Token 的尾块，共 8 个 Chunk。每一步只处理其中一块，剩下的算力留给同批的 Decode 请求正常出字。这样：
- 每一步的计算量被控制在一个可预期的范围内，不会被超长 Prefill 突然撑爆。
- Decode 请求得以在长 Prefill 进行的同时持续、平稳地推进，TPOT 尖刺被抹平。

切分出现的问题:第二个 Chunk 中的 Token 需要关注第一个 Chunk 中的 Token，那么切开之后，Attention 还能正确计算吗？

答案是可以，因为我们已经有 KV Cache。在计算后续token时,只需要将前面的Chunk 的KV Cache读出,即可计算后面的token.此时根据最后一个 Prompt Token 对应的 logits 采样，得到第一个输出 Token.

Chunked Prefill 本质上是将一个完整的因果 Attention 矩阵沿 Query 维度拆成多个区域，分多次计算。

这也意味着，后续 Chunk 的 Attention 计算量可能比前面的 Chunk 更大，因为可关注的历史 Token 越来越多。

![alt text](/images/Chunked%20Prefill.png)

## 3. Token Budget：决定每一层chunk包含多少Prefill token
无论 Prefill 还是 Decode，对 GPU 来说本质都是”处理若干个 Token 的前向计算”。
- 一个做 Decode 的请求，这一步贡献 1 个 Token（生成下一个）。
- 一个做 Prefill 的请求（或它的一个 Chunk），这一步贡献 N 个 Token（这一块的长度）。
于是调度器给每一步设定一个总的 Token 预算上限（比如”这一步最多处理 2048 个 Token”），然后往里面装请求：先保证正在生成的 Decode 请求（每个占 1 个 Token 额度），剩下的预算再分给 Prefill 的 Chunk。预算用完，这一步就发车。该做法保证Decode请求的响应

历史 KV Cache 中已经计算过的 Token，即使需要被 Attention 读取，也不需要再次扣除相应的 Token Budget。

动态Chunk 切分:
```python
max_num_batched_tokens = 512  # 最大批量Token数
```
则Prefill 填充的token数为:

这次调度的token = min(Prefill剩余的token, Budget剩余的token)
$$
N_{\mathrm{scheduled}}=min(N_{need},B_{remaining})
$$
