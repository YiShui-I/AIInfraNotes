---
title: "Prefix Cache"
description: "1. Prefix Cache 的理论基础 Prefix Cache 成立的根本原因是 Transformer 的 Causal Attention（因果注意力…"
pubDate: 2026-12-10
category: "inference-optimization"
order: 50
status: done
tags: ["推理部署", "Prefix Cache"]
---
## 1. Prefix Cache 的理论基础
Prefix Cache 成立的根本原因是 Transformer 的 Causal Attention（因果注意力），即第$i$个 Token 的 KV 表示依赖它自身以及之前的 Token，而不依赖未来的 Token。

因此，在模型、位置和相关计算条件一致时，如果两个请求的前缀完全相同，那么对应的 KV Cache 在数学上也是相同的，可以直接复用。

Prefix Cache 最直接的收益是减少 Prefill 计算，从而降低 TTFT，并提高系统的处理能力。

## 2. vLLM 的 Prefix Cache 是如何实现的？
### 2.1 链式哈希（Chain Hash）
假设block_size = 4，每个请求的 Token 被划分为多个 Block，每个 Block 的哈希计算方式为：
$$
h_i=Hash(h_{i-1},Tokens_i,Extra_i)
$$
其中：
- $h_{i-1}$：前一个 Block 的哈希。
- $Tokens_i$：当前 Block 的 Token IDs(即分词器的输出)
- $Extra_i$：LoRA ID、缓存隔离标识等额外信息。

之所以加入父块哈希，是因为即使两个 Block 的 Token 完全相同，只要之前的上下文不同，它们对应的 KV Cache 就可能不同，即必须保证是一致的前缀.

### 2.2 缓存匹配与复用
新请求到来时，系统依次计算新请求的各个完整<font color = 'red'>Block </font>的哈希，并查询缓存表,具体来说:
#### 阶段一：算哈希（纯逻辑计算，不需要物理块）
假设新请求的 Prompt 是 "Hello world, how are you"（假设被分成了 4 个 token：[A, B, C, D]，block_size=2）。

vLLM 拿到这个请求的原始 Token IDs。

按照 block_size 在逻辑上把它切分成两块：Block 0 = [A, B]，Block 1 = [C, D]。

开始算哈希：

计算 Block 0：h0 = Hash(初始值, [A, B], Extra)。这里只用到了 Token IDs 和上一个块的哈希（这里是初始值）。

计算 Block 1：h1 = Hash(h0, [C, D], Extra)。这里用到了刚刚算出的 h0 和当前的 Token ID。

注意： 在这整个过程中，系统只是在 CPU 里对着几个整数做 SHA-256 运算，完全没有碰 GPU 显存，也不需要任何物理 Block。此时 h0 和 h1 就是新请求前缀的“数字指纹”。

#### 阶段二：查表（拿着指纹找缓存）
有了 h0 和 h1，系统就去全局的哈希表（字典，比如 cached_block_hash_to_block）里查询。

如果查到了 h0：说明以前有某个请求也发过同样的 [A, B]，并且它计算出的结果已经被缓存了。系统直接通过哈希表拿到那个已有物理块的引用。

如果查不到 h0：说明这是一个全新的前缀。

#### 阶段三：分配物理块（按需分配）
查完表之后，系统才决定要分配多少物理块：

对于命中的块：直接复用！将对应物理块的引用计数 +1，不需要去空闲队列里申请新块。

对于未命中的块（或者从第一个未命中的块开始）：系统才会去双向链表（FreeKVCacheBlockQueue）中弹出（Pop）空闲的物理块，分配给这个新请求。同时，系统会把这些新分配的物理块和刚刚计算出的哈希值绑定，存入哈希表，供未来请求使用。

### 2.3 为什么只复用完整的 Block
因为完整块不会再被追加写入，可以安全地进行只读共享。

## 3. Prefix Cache 的生命周期
1. 分配物理块
   
   新请求需要计算未命中的 Token，申请 KV Block。
2. 登记缓存
   
   KV 计算完成且 Block 写满后，建立哈希与物理块的映射。
3. 请求结束
   
   引用计数减小，归零后进入空闲队列，但保留缓存内容。
4. 缓存再次命中
   
   重新激活物理块，增加引用计数，避免重复计算。
5. 缓存淘汰
   
   空间不足或物理块被重新分配时，删除旧哈希映射并覆盖数据
## 4. SGLang 的 RadixAttention
RadixAttention 与 vLLM APC 的目标相同，只是采用了不同的缓存索引结构。RadixAttention 使用 Radix Tree（压缩前缀树）组织 Token 前缀。

## 5. 要点总结
### 补充 1：命中 Prefix Cache 后，是否还需要读取前缀？
虽然只需要对后面 200 个 Token 执行新的 Prefill 计算，但这些 Token 的 Query 仍然需要读取之前缓存的 K/V,即仍然要读取前缀进行注意力计算.

### 补充 2：Token 相同不等于 KV Cache 相同
例如:
```text
请求 A：[1, 2, 3, 4] | [5, 6, 7, 8]
请求 B：[9, 2, 3, 4] | [5, 6, 7, 8]
```
虽然第二个块的 Token IDs 完全一样，但之前的上下文不同，因此不能直接复用第二个块的 KV Cache。

这正是链式哈希需要包含父块哈希的根本原因。

另外，原文提到的$O(1)$指的是单次哈希表查询的平均复杂度，并不代表整个 Prompt 的缓存匹配都是$O(1)$。系统仍需要逐块计算或读取哈希并进行匹配，哈希碰撞也并非数学上不可能发生。

### 补充 3：Prefix Cache 主要优化 Prefill，而不是 Decode
当两个请求共享同一个前缀时，它们可以读取同一份 KV Cache，但普通 Decode 中各自的 Query 仍然需要与历史 K/V 进行 Attention 计算。
