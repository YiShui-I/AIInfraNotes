---
title: "PageAttention"
description: "PageAttention.ipynb 1. KV Cache KV Cache的产生 LLM的自回归推理包括两个阶段： 1. Prefill：预填充阶段；指将…"
pubDate: 2026-12-07
category: "inference-optimization"
order: 40
status: done
tags: ["推理部署", "PageAttention", "Attention"]
---
# PageAttention.ipynb
## 1. KV Cache
### KV Cache的产生
LLM的自回归推理包括两个阶段：
1. Prefill：预填充阶段；指将用户请求或系统提示词作为输入，生成模型对话的初始内容，并保存此时生成的K、V；
2. Decoder：解码阶段；为当前输入 Token 计算新的 Q、K、V，再利用缓存中的历史 K、V 进行 Attention。

![alt text](/images/LLM%E6%8E%A8%E7%90%86%E9%98%B6%E6%AE%B5%E4%BF%A1%E6%81%AF%E5%9B%BE%EF%BC%9APrefill%E4%B8%8EDecode.png)

两阶段Q、K、V的形状
| 场景 | Q 的形状 (单 Head) | K、V 的形状 |
| :--- | :--- | :--- |
| 普通 Attention / Prefill | $N \times d$ | $N \times d$ |
| 单步 Decode Attention | $1 \times d$ | $t \times d$ |

### KV Cache的显存计算
KV Cache的显存计算公式如下：
$$
M_{KV} = 2 \times L \times N \times H_{\text{KV}} \times d_h \times b
$$

| 参数 | 含义 |
| :--- | :--- |
| $2$ | 分别保存 Key 和 Value |
| $L$ | Transformer 层数 |
| $N$ | 已缓存的 Token 数量 |
| $H_{\text{KV}}$ | KV Head 数量 |
| $d_h$ | Head Dimension |
| $b$ | 每个元素占用的字节数 |

注意，对于 GQA（Grouped Query Attention）模型，需要使用 KV Head 数量，而不是 Query Head 数量。

### KV Cache产生的内存问题
在传统的连续预分配策略中：每个请求都要提前预留一段连续的 KV Cache 空间，并根据可能达到的最大长度确定其大小。例如：存在两个请求Request A、Request B，传统方式会提前为两个请求分别分配 2048 个 Token 的空间，而若Request A实际缓存长度为512，Request B为1024，则会分别产生1536、1024的内部碎片。若空间只有5120，Request C到来由于没有连续的2048个Token的空间，无法分配，从而产生外部碎片；

内存碎片
- 内部碎片：已经分配给请求，但是没有被实际使用的内存空间。
- 外部碎片：未分配的空闲内存分散在不同位置，无法满足一个需要连续空间的分配请求。

---

## 2. PagedAttention核心思想——借鉴操作系统的虚拟内存分页
### 核心思想
OS的虚拟内存分页：进程需要连续的内存地址空间，但物理内存被各种进程切得七零八落。操作系统的解法是虚拟内存分页——进程看到的是连续的”虚拟地址”，操作系统在背后通过页表（Page Table）把它们映射到任意分散的”物理页”上。进程感觉自己占着一整块连续内存，实际上物理上是东一块西一块拼起来的。

PagedAttention 把这套机制原样搬到了 KV Cache 上：
- 把 KV Cache 切成固定大小的 KV Block（块），每个块存固定数量 Token 的 Key 和 Value（这个数量由```block_size ```.决定，vLLM 中常见取值为 16）。
- 一个请求的 KV Cache 在逻辑上是连续的”逻辑块”序列，物理上却可以散落在显存的任意位置。
- 用一张 Block Table（块表） 记录”这个请求的第几个逻辑块，对应物理显存里的哪一个物理块”。

🔑 核心概念：PagedAttention = KV Cache 的虚拟内存分页。 Token 序列被切成块、按需分配、用块表映射，从此显存不再要求连续，也不再需要提前按最大长度预留。

区别点：操作系统的地址转换通常由 MMU 等硬件机制辅助完成，而 PagedAttention 的块表映射主要由推理引擎维护，并由支持分页布局的 Attention Kernel 使用。

### KV Block的大小
KV Block是KV Cache分配的基本单位，由参数```block_size```决定。block_size = 16表示一个 KV Block 可以保存 16 个 Token 的 Key 和 Value，每个Token对应一个槽位。

对于单个 Transformer Layer，一个 KV Block 的逻辑数据形状可以表示为：
$$
K_{\text{block}}\in
\mathbb R^{B_s\times H_{KV}\times D}
$$

$$
V_{\text{block}}\in
\mathbb R^{B_s\times H_{KV}\times D}
$$

![alt text](/images/KV%20Block%E9%80%BB%E8%BE%91%E7%BB%93%E6%9E%84.png)

所以一个Transformer的一个KV Block显存大小为：
$$
M_{KV} = Layer \times 2 \times B_s \times H_{KV} \times D \times b
$$

### KV Cache Pool和KV Cache Table
KV Cache Pool指推理引擎创建的多个物理 Block的集合，当Request A 需要三个块时，内存管理器可以为它分配三个物理Block。

Block Table指每个请求的 KV Cache 的映射关系，即每个请求的 KV Block 在 KV Cache Pool 中的位置。

Prefill阶段：

设block_size = 16 , 当Token数为65时，请求的block数为(65+15)/16=5，最后一个block空余15给Token的槽位

Decode阶段：

当后续 Token 参与模型计算并写入 KV Cache 时，推理引擎优先使用最后一个 Block 的空闲槽位。

不需要立即申请新的 Block。

直到最后一个 Block 被填满，下一个 Token 才需要申请新的物理块。

### 是否每次申请 Block 都要执行 cudaMalloc？
通常不需要。

推理引擎可以在初始化阶段，根据可用的显存预算，提前建立 KV Cache Pool。

运行时申请 Block，本质上是在这个已经分配好的 Pool 中进行资源管理，而不是每生成几个 Token 就调用一次 cudaMalloc。

## 3. Block Table——逻辑块到物理块的映射、物理块到具体K、V的映射
### 逻辑块到物理块的映射——间接寻址机制（Indirect Addressing）
在vLLM当中，Attention Kernel找到Token对应的K、V遵循以下链路：
$$
Token Position(Token的序号) \rightarrow Logical Block ID + Block Offset
\rightarrow Physical Block ID + Block Offset \rightarrow KV Cache Address
$$
我们假设
```python
block_size = 4
prompt_length = 9
```
一个请求在 Prefill 后缓存了 9 个 Token，需要三个逻辑块。假设从物理块池中分配的块编号分别为 7、2、5。
| Logical Block ID | Token Position | Physical Block ID | 使用情况 |
| :--- | :--- | :--- | :--- |
| 0 | 0~3 | 7 | 4/4 |
| 1 | 4~7 | 2 | 4/4 |
| 2 | 8 | 5 | 1/4 |

假设Block Table用一个整数数组表示逻辑块ID到物理块ID的映射，数组的下标为逻辑块的ID，数组的值为物理块ID，则有
```python
block_table = [7, 2, 5]

/* 
block_table[0]  # 7
block_table[1]  # 2
block_table[2]  # 5
*/
```
因此我们通过利用Token的序号，block_size就可以找到对应的逻辑块ID：
$$
Logical\ Block\ ID = \lfloor \frac{Token\ Position}{block_size} \rfloor
$$
再接着计算块内偏移：
$$
Block\ Offset = Token\ Position \mod block_size
$$
逻辑块号会发生转换，但是块内偏移保持不变。

又可以通过逻辑块ID读取物理块ID，再通过物理块ID和块内偏移找到对应的K、V：
$$
KV\ Cache\ Address = block_table[Logical\ Block\ ID] \times block_size + Block\ Offset
$$
注意，Block Table 中存储的是物理块编号，而不是 Token ID，也不是 KV 向量本身，更不是完整的显存指针。

### Token到具体物理位置的映射——物理槽位(Physical Slot)寻址
物理槽位：存储一个Token的空间就叫一个物理槽位

如果按照这些槽位按物理块编号展开成一维数组，那么槽位的索引公式为：
$$
Slot\ Index = Physical\ Block\ ID \times block_size + Block\ Offset
$$
也就是某个Token具体存储的物理槽位，不过需要注意，Physical Slot仍然是 Token 槽位索引，还不是 GPU 中某个 float 元素的地址。

### 物理块到具体K、V的映射
假设单个 Transformer Layer 的 Key Cache 使用如下简化布局：
```python
K_cache[num_blocks][block_size][num_kv_heads][head_dim]
```
则在访问具体的K、V的特征元素(float数)时，则按照以下步骤走：
1. 计算各维度的Stride
```python
int block_stride = block_size * num_kv_heads * head_dim; # 一个block占用的内存空间

int token_stride = num_kv_heads * head_dim;# 一个Token占用的内存空间

int head_stride = head_dim; # 一个head占用的内存空间
```
2. 计算一维内存索引
```python
int idx =
    physical_block_id * block_stride
    + block_offset * token_stride
    + kv_head_idx * head_stride
    + feature_idx;
```



实际 vLLM Kernel 可能使用不同的维度顺序、向量化布局和 Stride，因此不能直接将上述公式照搬进真实源码。这里的目的是理解寻址原理。

此外，所谓物理块编号是相对于 KV Cache Pool 而言的，并不是 GPU 硬件意义上的物理内存地址。

### Block Table在Decode阶段的更新
回到原文的9 个 Token 示例
```python
block_size = 4
block_table = [7, 2, 5]
num_cached_tokens = 9
```
现在最后一个 Block 中只写入了Token 8(编号从0开始)，还有三个空闲槽位。则新写入Token9 - 11时都不需要申请新的物理块，只有Token 12需要申请新的物理块。
```python
# 原来的 Block Table
block_table = [7, 2, 5]

# 从 Free Block Pool 中申请一个新块
new_block_id = 1

# 追加映射
block_table.append(new_block_id)

# 更新后的 Block Table
# [7, 2, 5, 1]
```
### Block Table 与 Slot Mapping 有什么区别？
Slot Mapping指Token到物理槽位的映射，Block Table 主要帮助读取历史 KV，Slot Mapping 主要帮助写入新 KV。

## 4、分页如何消灭碎片
### 消除内部碎片
不再按最大长度预留，而是每次只分配一个块，填满了再要下一个。浪费被限制在”最后一个块内没填满的部分”，最多不到一个块（比如 block_size=16 时最多浪费 15 个 Token 的空间），相比动辄浪费上千 Token 的旧方式，几乎可以忽略。

假设Block_size = 16，内部碎片可能为{0,1,....,15}，假设每种情况发生的概率假设都是：
$$
P(W=i)=\frac1{16}
$$
则数学期望为：
$$
\begin{aligned}
\mathbb E[W]
&=\frac{0+1+2+\cdots+15}{16}\\
&=\frac{120}{16}\\
&=7.5
\end{aligned}
$$
即期望基本为$\frac{block_size - 1}{2}$

### 消除外部碎片
消灭外部碎片：所有物理块大小完全相同，任何一个空闲块都能被任何请求使用。不存在”空间够但形状不对”的问题，空闲块池里的每一块都是等价、可复用的。

判断能否分配只需要判断空闲的块少于请求的块数即可，即判断```num_free_blocks < num_blocks_needed```

### block_size 的取值
block_size 的取值对性能影响较大，通常取值为 16、32、64。通过Block Size与块表长度、内存内部碎片的关系可以得到以下结论
1. block_size越小，内存内部碎片越少，但是块表长度越长，Block 分配与回收更加频繁，attention Kernel 需要处理更细粒度的间接寻址，可能增加地址计算开销，也可能不利于向量化访存与计算组织。
2. block_size越大，内存内部碎片越多，增加了尾块的浪费。
### 通过内存利用提高并发请求容量
假设一个500Token的请求，连续分配需要2048个Token的空间，block_size=16，则分页只需要32个块，对于相同的内存大小，分页的并发请求容量会提升4倍。

通过提高并发容量，输入Transformer的Batch_size可以大于1，从而提高权重数据的复用，即从矩阵向量乘法变成矩阵乘法

从算术强度的角度看：
假设一个 FP16 线性层权重为：
$$
W\in\mathbb R^{D\times D}
$$

权重的数据量为：
$$
Bytes_W=2D^2
$$

当 Batch Size 为 $B$时，矩阵乘法的计算量近似为：
$$
FLOPs=2BD^2
$$

如果暂时只考虑权重读取，假设同一个 Batch 内权重只需要从显存读取一次：
$$
AI=\frac{FLOPs}{Bytes_W}
$$

代入：
$$
AI=\frac{2BD^2}{2D^2}
$$


  
得到：
$$
\boxed{AI\approx B\text{ FLOPs/Byte}}
$$
---
## 5、Kernel 视角：分散的物理块怎么被读出来
### 整体视角的物理地址计算
这节的核心目的是：GPU 上的 Attention Kernel，究竟如何从一个逻辑连续的 Token 序列，读取物理上分散的 K、V 数据，并完成 Attention 计算？

在kernel视角里，由于我们采用的是PagedAttention，因此我们通过查找block table，可以找到逻辑块对应的物理块，以及Token在这个块中的位置，但是并没有得到GPU能够解引用的指针。

在我们得到了物理块号后，通过以下公式可以得到实际的物理地址
```C++
const scalar_t* k_cache; 

const scalar_t* k_ptr =
    k_cache  // 指向整个 K Cache 的第一个元素
    + physical_block_number * kv_block_stride // 定位具体的物理块
    + kv_head_idx * kv_head_stride // 定位具体的某一个KV Head
    + physical_block_offset * x; // 每个分组的长度为x，是为了进行向量化加载
/*
在vLLM当中，K的形状为
K_cache:
[num_blocks,\ num_kv_heads,HEAD_SIZE / x,\ BLOCK_SIZE, x]
*/
```
补充：K的存储是一个head优先的存储，即先Head 0 之内包含多个token的信息，即[head_size, block_size]，在这里拆分x，目的是为了进行向量化加载，也是一种并行计算多个token的多个特征的做法。

于是，对于一个固定的特征分组：
- Token 0 对应一段连续的 x 个元素。
- Token 1 对应下一段连续的 x 个元素。
- Token 2 再对应下一段连续的 x 个元素。

### Warp 与 Thread Group 的作用
GPU 通过多个线程并行完成 Attention 计算。
- Thread：GPU 基本执行线程。
- Warp：通常由 32 个线程组成。
- Thread Group：多个线程组成的小组，协作完成一个计算任务。

在历史 PagedAttention Kernel 中：
- 一个 Thread Group 负责一个 Key Token 的 QK 点积。
- 组内线程分担 Head Dimension。
- 不同 Thread Group 并行处理不同 Token。
- 多个 Warp 可以共同处理一个 KV Block 或多个 KV Block。

这样既能利用线程并行，又能提高计算资源利用率。

### 为什么 K 和 V 使用不同的内存布局？
Attention 包含两个主要计算：

QK：计算注意力分数
$$
QK^T
$$

需要计算 Query 与每个 Key 的点积，主要沿 Head Dimension 进行规约。

因此，K Cache 的内存布局需要配合 Thread Group 的特征维度分工。

PV：计算最终输出
$$O=PV$$
其中 P 是 Softmax 后的注意力权重。

计算时，需要沿 Token Dimension 对 Value 进行加权求和。

因此，V Cache 的内存布局需要配合 Token 维度的读取方式。

核心原因：K 和 V 的计算模式不同，因此需要不同的内存布局来提高访存效率。 

### QK 点积与线程规约

一个完整的 QK 点积：

[
qk_i=\sum_{d=0}^{D-1}Q_dK_{i,d}
]

由于一个 Thread Group 中有多个线程，每个线程只负责部分特征维度。

因此：

各线程分别计算局部点积。

将局部结果进行跨线程规约。

得到完整的 QK 分数。

历史 Kernel 使用 Warp Shuffle 实现组内数据交换和规约。

这样可以减少使用 Shared Memory 进行线程间数据交换的需要。

### Softmax 如何完成？

得到所有 Token 的 QK 分数后，需要进行 Softmax：

[
P_i=
\frac{e^{qk_i}}{\sum_j e^{qk_j}}
]

为了提高数值稳定性，采用减最大值的形式：

[
m=\max_i(qk_i)
]

[
e_i=e^{qk_i-m}
]

[
\ell=\sum_i e_i
]

[
P_i=\frac{e_i}{\ell}
]

当一个 Thread Block 包含多个 Warp 时，需要进行跨 Warp 规约。

基本流程：

各线程计算局部最大值。

Warp 内通过 Shuffle 完成规约。

不同 Warp 通过 Shared Memory 交换局部结果。

完成全局最大值计算。

计算指数和，并进行跨 Warp 求和。

完成 Softmax 归一化。

需要掌握的区别：

Warp 内数据交换：Shuffle。

Warp 间数据交换：Shared Memory。

跨 Warp 同步：__syncthreads()。

### 最终的 PV 计算

得到 Softmax 权重后，继续计算：

[
O=PV
]

其中：

P：Attention 权重。

V：Value Cache。

O：最终 Attention 输出。

Kernel 根据前面计算出的权重读取对应的 V 数据，进行加权求和，最终得到输出向量。

### PagedAttention 与 FlashAttention 的区别

两者解决的问题不同，但可以结合使用。

对比

PagedAttention

FlashAttention

核心目标

优化 KV Cache 显存管理

优化 Attention 计算的 IO 效率

主要方法

分页存储、Block Table

分块计算、减少数据读写

解决的问题

KV Cache 碎片与显存利用率

中间矩阵读写与显存带宽

核心技术

逻辑块与物理块映射

Tiling、Online Softmax

PagedAttention 本身不等于 FlashAttention，但两者可以协同工作。
### 内存共享与 Copy-on-Write
在推理过程中，会遇到一个新的问题：如果两个请求使用了完全相同的 Prompt，那么它们的 KV Cache 是否也必须分别存储一份？

而PagedAttention 除了减少显存碎片之外，带来的另一个重要能力：<font color='red'>内存共享，多个请求可以共享同一份物理 KV Block。</font>

### 内存共享
由于PagedAttention 已经将逻辑地址和物理地址分离。

请求不再需要独占一整块连续显存，因此多个请求的 Block Table 可以指向同一个物理块。即：
```python
Block Table A = [4, 7, 9]
Block Table B = [4, 8, 10]
# Block Table A 和 Block Table B 共享同一个物理块
```
典型场景：相同的 System Prompt

假设有两个用户向模型提问：
- 请求 A：请你作为一名数学老师，解释什么是微积分。
- 请求 B：请你作为一名数学老师，解释什么是线性代数。

它们使用了相同的 System Prompt：
```text
请你作为一名数学老师，解释什么是……
```
模型在 Prefill 阶段已经计算过这部分 Prompt 对应的 KV Cache。

那么请求 B 就不必再次计算并存储相同的 KV Cache，可以直接复用请求 A 已经计算好的前缀。

这种共享是只读的：
- 共同的前缀 KV Cache 可以被多个请求读取。
- 每个请求新增的 Token 存储在自己的物理块中。
- 不同请求之间不会互相修改对方的数据。

### 引用计数(ref_cnt)——操作系统的思想
既然多个请求可以共享一个物理块，就产生了一个管理问题：<font color='red'>如何知道一个物理块目前被多少个请求使用？系统如何知道一个物理块目前被多少个请求使用？</font>

因此需要增加一个引用计数——```ref_cnt```来表示当前有多少个引用正在使用这个物理块
例如：
| 物理块 | 使用请求 | ref_cnt |
| :--- | :--- | :--- |
| Block #4 | A、B | 2 |
| Block #7 | A | 1 |
| Block #8 | B | 1 |

当请求 A 结束时：
- Block #4 的引用计数从 2 变成 1。
- Block #7 的引用计数从 1 变成 0。
这时：
- Block #4 不能释放，因为 B 还在使用。
- Block #7 没有人使用，可以回到空闲块池。

注意：引用计数归零不一定意味着物理数据必须立即清空。后续 Prefix Cache 还可能复用其中的数据。

### Copy-on-Write（写时复制）
在读取时，可以共享物理块，但是当某个请求需要写入新Token时，则会产生数据不一致的问题。

因此Copy-on-Write策略的做法是：共享时不复制，真正需要修改共享数据时，才复制出一份独立的数据。

CoW 的执行步骤，可以归纳为四步：
1. 多个请求共享一个物理块。
2. 某个请求需要修改共享块时，系统检测到引用计数大于 1。
3. 分配一个新物理块，将原有数据复制过去。
4. 更新该请求的 Block Table，让它指向新块，再进行写入。

---

## 抢占与恢复（Preemption & Recovery）——显存不够时怎么办？
### 抢占
该章节主要针对——如果 GPU 显存已经被占满，新请求或者正在运行的请求需要更多 KV Block，系统应该怎么办？

在vLLM中的解决方法是抢占(Preemption)，可以理解为：当显存资源不足时，暂时暂停部分正在运行的请求，释放它们占用的 KV Cache，让其他请求继续执行。

注意：抢占并不是删除请求，而是暂时释放其 KV Cache 资源，之后还可以恢复执行。

### 恢复
回复主要有两种方法：
- Swapping：GPU 显存不够，就把暂时不用的 KV Cache 转移到 CPU 内存中保存。

流程：
1. 选择一个请求进行抢占。
2. 将该请求的 KV Cache 从 GPU 显存复制到 CPU 内存。
3. 释放 GPU 上对应的物理块。
4. 等 GPU 有资源时，将 KV Cache 从 CPU 内存复制回 GPU。
5. 请求继续执行，不需要重新计算之前的 KV Cache。

缺点：占用CPU内存，GPU和CPU传输之间有通信开销。

- Recomputation：不再保存被抢占请求的 KV Cache，等恢复时重新计算

流程：
1. 选择一个请求进行抢占。
2. 释放它占用的 GPU KV Block。
3. 保留请求已经生成的 Token 序列。
4. 等资源充足时，将已有 Token 作为新的 Prefill 输入。
5. 重新计算 KV Cache。
6. 继续 Decode。

缺点：需要重新执行 Prefill、产生额外的计算开销。

在vLLM中主要采用重计算策略，因为如果开启了 Prefix Caching，而且此前计算过的完整前缀块仍然保留在缓存中，那么恢复时可能重新命中这些块，不一定需要把所有 Token 对应的 KV Cache 全部重新计算。

## 工程实践：PagedAttention 在 vLLM 里怎么调
```python
from vllm import LLM

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    # vLLM 实例最多使用总显存的这个比例；扣掉权重和激活峰值后，
    # 剩下的全部划给 KV Cache 块池。v0.32.0 默认 0.92。
    gpu_memory_utilization=0.92,
    # 每个 KV Block 存多少个 token 的 KV。分页的基本粒度。
    block_size=16,
    # 开启前缀缓存，让相同前缀的请求复用物理块（见 2.3 节）。
    enable_prefix_caching=True,
    # 一个 batch 里最多同时处理多少条序列。
    max_num_seqs=256,
)

```
各参数与 PagedAttention 的关系：
- gpu_memory_utilization：v0.32.0 的默认值是 0.92（早期版本为 0.9），即 vLLM 实例最多使用 92% 的显存，权重和激活之外的部分拿来做 KV Cache 块池。调高能容纳更多并发、更少触发抢占，但留给激活值和其它开销的余量变小，太激进可能 OOM。
- block_size：分页粒度，就是前面反复提到的每块 Token 数。文档将其描述为”以 Token 数计的连续缓存块大小”。调它要在”块表长度/管理开销”和”尾块内部碎片”之间权衡。
- enable_prefix_caching：开启后，共享前缀（如统一 System Prompt）的请求直接复用已缓存的物理块，省掉重复 Prefill。它就是第 6 节内存共享能力的配置开关。
- max_num_seqs：单次迭代最多处理的序列数，配合下一节的 Continuous Batching 决定并发上限。

## 源码走读——vLLM V1 的 KV Cache 管理
在vLLM中，请求需要 KV Cache 时，Scheduler 不直接操作物理显存块，而是通过 KVCacheManager 和 BlockPool 完成资源管理。

### vLLM的核心类

#### KVCacheManager：管理请求
它关心的是：
- 某个请求已经使用了哪些 Block？
- 是否存在可以复用的前缀缓存？
- 当前请求需要多少新的 Block？
- 请求结束后应该释放哪些 Block？

#### BlockPool：管理物理块
它不关心请求具体在生成什么内容，只关心：
- 哪些物理块可以分配？
- 哪些物理块正在被使用？
- 哪些物理块虽然空闲，但仍有缓存价值？
- 哪些物理块应该优先被重新利用？

![alt text](/images/vLLM%E4%B8%ADKV%20Cache%E8%B5%84%E6%BA%90%E7%AE%A1%E7%90%86%E6%B5%81%E7%A8%8B%E5%9B%BE.png)

### 空闲块的管理
在vLLM中，用双向链表来管理空闲块。由于LLM V1 遇到了一个特殊需求：一个物理块即使已经没有请求使用，也可能仍然保存着有价值的前缀缓存(Prefix Cache)，在该前缀被后续请求命中，则需要把它从空闲队列中取出来，重新激活，这时普通队列不方便直接删除中间元素。因此，vLLM 使用双向链表管理空闲块。

在vLLM中，空闲块的管理策略是：
- 没有缓存价值的块释放后会挂在链表头部
- 带有有效缓存哈希的块挂在链表尾部

记忆：双向链表是为了同时满足快速分配和缓存命中时的任意位置删除。

### 物理块的释放
在vLLM中，```ref_cnt```=0 意味着没有请求正在使用这个物理块，但引用计数归零，不代表物理块中的缓存内容立即清空。
