---
title: "FlashAttention"
description: "1. 标准 Attention 的性能瓶颈 1.1 标准Attention计算流程 标准的Scaled Dot Product Attention计算如下： $…"
pubDate: 2026-11-20
category: "cuda-optimization"
order: 40
status: done
tags: ["CUDA", "FlashAttention", "Attention"]
---
## 1. 标准 Attention 的性能瓶颈
### 1.1 标准Attention计算流程
标准的Scaled Dot-Product Attention计算如下：
$$
S = \frac{QK^T}{\sqrt{d_k}}
$$
$$
P  = \text{softmax}(S)
$$
$$
O = PV
$$
其中Q表示Quary，K表示Key，V表示Value，且$Q,K，V∈ R^{N\times d}$，S表示Attention Score，P表示Probability，O表示Output,d表示特征维度。
### 1.2 显存瓶颈分析
标准实现的关键问题在于中间矩阵 $S$ 和 $P$ 的大小为 $N \times N$：

| 📊 指标 | 🔢 数值 | 💡 说明 |
| :--- | :--- | :--- |
| 中间矩阵大小 | $O(N^2)$ | S 和 P 各需 $N \times N$ 存储 |
| HBM 读写量 | $O(N^2)$ | 需要反复读写 $N \times N$ 矩阵 |
| 计算量 | $O(N^2d)$ | 两次矩阵乘法 |

当序列长度 $N = 4096$、$d = 128$ 时，单个 head 的 $S$ 矩阵就需要 $4096 \times 4096 \times 2 = 32\text{ MB}$ (FP16)。对于多 head 和 batch 的场景，显存开销极为可观,而如果是多层Transformer,带来的显存开销会更大,即
$batch \times Layers \times head \times N \times N \times types$

### 1.3 计算强度分析
标准Attention的算术强度为:
$$
AI = \frac{O(N^2d)}{O(N^2 + Nd)} ≈ O(d)
$$
序列长度N可能会很大,而d通常只有64 或 128，算术强度较低，运算瓶颈在于显存带宽而非算力。这意味着大量时间花在数据搬运上，GPU 的计算单元处于饥饿状态。

## 2. FlashAttention的核心思想
### 2.1 IO-Awareness：关注数据搬运
传统优化思路专注于减少 FLOPs（如稀疏 Attention），但 FlashAttention 另辟蹊径——通过精巧的分块计算策略，让数据尽可能留在 SRAM（Shared Memory）中完成计算，避免中间结果落地到 HBM，从而减少了访问HBM的次数。

![alt text](/images/%E6%A0%87%E5%87%86%E4%B8%8E%20FlashAttention%20%E6%A0%B8%E5%BF%83%E5%AF%B9%E6%AF%94%20infographics.png)

### 2.2 关键机制
1. Tiling(分块机制)：将Q、K、V切成小块，每次只记载一小块到SRAM中计算。
2. Online Softmax：在不知道全局最大值的情况下，边加载新块边修正 Softmax 与Output结果

这两个技术缺一不可：Tiling 解决了”如何不生成完整的 $N×N$矩阵”的问题，Online Softmax 解决了”分块计算时 Softmax 依赖全局信息”的问题。

### 3. Online Softmax算法
Online Softmax 的关键创新在于：维护一个可修正的局部统计量，随着新数据块的到来逐步更新。

假设我们正在处理第i个chunk，此时我们包含了前i-1个chunk的局部极大值$m_{i-1}$和局部指数和$l_{i-1}$，因此对第i个chunk，我们有

步骤1：更新局部极大值
$$
    m^{(i)} = max(m^{(i-1)} , \max(x_i))
$$
步骤2: 修正并更新局部指数和
$$
l^{(i)} = l_{(i-1)} \times e^{m_{i-1} - m_i} + \sum_{j=1}^{i} e^{x_j - m_{i}}
$$
步骤3：修正并更新已有输出$O$：
$$
O^{(i)} = \frac{l^{(i-1)} e^{m_{i-1} - m_i}}{l^{(i)}} \times O^{(i-1)} + \frac{ \sum_{i=1} e^{x_i - m_{i}} \times V_i}{l^{(i)}} 
$$
其中l的修正因子为$e^{m_{i-1} - m_i}$，O的修正因子为$\frac{l^{(i-1)} e^{m_{i-1} - m_i}}{l^{(i)}}$

$O^{(i)} $是已经处理前 i 个 K/V Tile 的部分 Attention 输出，形状与最终输出相同，但只有最后一轮才是完整结果。

## Tiling分块策略
前面我们已经弄清楚：FlashAttention 中间输出 $O^{(j)}$ 与最终输出形状相同，但只包含当前已经处理的 K/V 信息。
### 分块方案

![alt text](/images/FlashAttention%20Tiling%E5%88%86%E5%9D%97%E7%AD%96%E7%95%A5%E4%BF%A1%E6%81%AF%E5%9B%BE.png)
