---
title: "Nsight Computer性能分析"
description: "CUDA 算子优化笔记（一）：Nsight Compute 基础性能分析 实验硬件 实验平台： NVIDIA GeForce RTX 3060 Laptop G…"
pubDate: 2026-11-02
category: "cuda-optimization"
order: 60
status: done
tags: ["CUDA"]
---
# CUDA 算子优化笔记（一）：Nsight Compute 基础性能分析
## 实验硬件
实验平台： NVIDIA GeForce RTX 3060 Laptop GPU（Compute Capability 8.6，30 SM）

分析对象： GEMM V0（Naive GEMM）、GEMM V1（Shared Memory + Register Tiling）

核心原则：先通过执行时间判断优化是否有效，再通过硬件指标解释性能变化。
## 1. GPU Speed Of Light Throughput
### 1.1 基本概念
Speed Of Light（SOL）用于衡量 GPU 计算和内存子系统相对于各自持续峰值处理能力的利用程度。

基本思想：
$$
\text{Throughput Utilization}=
\frac{\text{Achieved Throughput}}{\text{Peak Sustained Throughput}}\times100%
$$

需要注意，Nsight Compute 的综合 Throughput 指标通常取多个底层组成指标中峰值利用率最高的值，并不一定直接等于实际 FLOPS / 理论 FLOPS。

### 1.2 常见指标
![image.png](/images/Nsight-Computer%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90_att3.png)

| 指标 | 定义 | 分析意义 |
| :--- | :--- | :--- |
| Compute (SM) Throughput | SM 计算相关资源的综合吞吐利用率 | 检查计算资源是否接近吞吐上限 |
| Memory Throughput | 内存相关资源的综合吞吐利用率 | 检查内存子系统的吞吐压力 |
| L1/TEX Throughput | L1/TEX 子系统的吞吐利用率 | 检查近 SM 的内存访问处理压力 |
| L2 Cache Throughput | L2 子系统的吞吐利用率 | 检查 L2 缓存路径 |
| DRAM Throughput | 显存子系统的吞吐利用率 | 检查外部显存带宽压力 |
| **Duration** | Kernel 执行时间 | 判断优化收益的核心指标 |
| Elapsed Cycles | 测量区间经历的硬件时钟周期 | 分析执行时间与周期数 |

### 1.3 关键理解
Throughput 越高不代表 Kernel 越快，只表示硬件的利用率高。

例如，减少了冗余内存访问后，Kernel 可能运行得更快，但内存子系统的吞吐利用率反而降低。

另外：
- Throughput 不等于 Cache Hit Rate。
- L1/TEX Throughput 高，不代表 DRAM Throughput 一定高。
- DRAM Throughput 低，也不能直接说明 Cache Hit Rate 高。
- Compute Throughput 低，不一定表示 CUDA Core 数量不足，可能存在指令延迟、依赖或并行度问题。

---  
## 2. Launch Statistics
Launch Statistics 记录 Kernel 的启动规模以及每个 Block 使用的硬件资源。

### 2.1 常见指标
![image-2.png](/images/Nsight-Computer%E6%80%A7%E8%83%BD%E5%88%86%E6%9E%90_att4.png)

#### Grid Size 与 Block Size
Grid Size：启动的 Thread Blocks 总数。

Block Size：每个 Block 中的 Threads 数量。

Threads：整个 Grid 的线程总数。

####  Registers Per Thread
表示编译器给每个线程分配的 32-bit 寄存器数量。

寄存器可能用于：

累加器与中间结果。

地址计算和循环变量。

从 Shared Memory 加载的临时数据。

寄存器需求越高，单个 SM 可以同时驻留的 Blocks 越可能减少。

#### Shared Memory
Static Shared Memory：编译时确定的共享内存申请量。

Dynamic Shared Memory：Kernel 启动时指定的动态共享内存申请量。

Driver Shared Memory：驱动使用的额外共享内存资源。

Shared Memory Configuration Size：共享内存配置容量，不等于每个 Block 的实际使用量。

#### Waves Per SM
Wave 表示 GPU 在当前资源限制下，可以同时容纳的一批 Blocks。
$$
\text{Waves Per SM}=
\frac{N_{\text{blocks}}}
{N_{\text{SM}}\times B_{\text{resident}}}
$$
其中，$B_{\text{resident}}$ 是每个 SM 最多驻留的 Blocks 数量。

分析意义：

Waves 数量很少：可能无法充分摊销尾部执行开销。

Waves 数量较多：通常更有利于持续提供工作，但不能直接代表高执行效率。

出现 Partial Wave：可能产生 Tail Effect，即部分 SM 已经空闲，其他 SM 仍有剩余任务。

注意 Wave 描述的是资源容量与任务规模，不代表 GPU 必须严格按照一批结束、下一批才开始的方式调度。

--- 

## 3. Occupancy
Occupancy 是 SM 中活跃 Warp 的数量占最大可驻留 Warp 数量的比例。
$$
\text{Occupancy}=
\frac{\text{Active Warps per SM}}
{\text{Maximum Warps per SM}}\times100%
$$
### Theoretical 与 Achieved Occupancy
Theoretical Occupancy：

由启动配置、寄存器、共享内存、线程和 Block 数量限制计算出的最大理论驻留比例。

Achieved Occupancy：

执行过程中测得的实际平均 Warp 驻留比例。

如果 Achieved 明显低于 Theoretical，需要进一步调查工作负载分布、Grid 规模和执行阶段等因素。

### Block Limit
每个 SM 可以同时驻留的 Blocks 数量取决于多个资源限制：
$$
B_{\text{resident}}=
\min(
B_{\text{reg}},
B_{\text{smem}},
B_{\text{warps}},
B_{\text{SM}}
)
$$
### Occupancy 与性能的关系
- Active Warp：已经驻留的 Warp。
- Eligible Warp：已经准备好发射下一条指令的 Warp。
- Issued Warp：实际被调度器选中发射指令的 Warp。

高 Occupancy 只能说明有更多 Warp 驻留，不代表这些 Warp 都在执行有效指令。

结论：Occupancy 是延迟隐藏能力的影响因素，不是性能优化的最终目标。

当现有 Warp 已足以隐藏延迟时，继续提高 Occupancy 可能没有收益，甚至会牺牲数据复用能力。

---

## 4. GPU and Memory Workload Distribution
该模块主要分析不同硬件单元的工作周期，以及 GPU 任务是否均衡分配。

### 4.1 Active Cycles 与 Elapsed Cycles
Elapsed Cycles： 硬件单元在测量区间内经历的时钟周期。

Active Cycles： 硬件单元处于活跃状态的周期。

对于 SM，存在驻留 Warp 时可以计入活跃周期，并不要求每个周期都有有效运算完成。

衡量SM在测量区间（指当前Kernel从开始到结束的执行窗口）内保持的活跃周期比例，即 SM Active Ratio。
$$
\text{SM Active Ratio}=
\frac{\text{Average SM Active Cycles}}
{\text{Average SM Elapsed Cycles}}
$$

$$
\text{Average SM Elapsed Cycles}=
\frac{\text{Total SM Elapsed Cycles}}{N_{\text{SM}}}
$$
注意：

SM Active Ratio 与 Achieved Occupancy 不是同一个指标。前者关注 SM 活跃时间，后者关注活跃周期中平均有多少 Warp 驻留。


### 4.2 Average 与 Total
- Average：硬件实例之间的平均值。
- Total：对相应硬件实例求和。

### 4.3 SMs Workload Imbalance
反映不同 SM 的活跃周期是否均衡。

例如某些 SM 工作时间明显长于其他 SM，意味着部分 SM 可能已经空闲，而其他 SM 仍在执行任务。

排查时重点看：
- 最大 Active Cycles 相对平均值的偏差。
- 最小 Active Cycles 相对平均值的偏差。
- Grid Size。
- Waves Per SM。
- 是否存在 Tail Effect。
