---
title: "第五章 GPU基础知识：从硬件架构到AI计算"
description: "5.1 CPU vs GPU：为什么深度学习选择 GPU 5.1.1 CPU与GPU的设计目标 CPU CPU(中央处理器)，能够处理运算指令，控制逻辑，擅长复…"
pubDate: 2026-08-18
category: "prerequisites"
order: 20
status: done
tags: ["基础知识"]
---
## 5.1 CPU vs GPU：为什么深度学习选择 GPU
### 5.1.1 CPU与GPU的设计目标
#### CPU
CPU(中央处理器)，能够处理运算指令，控制逻辑，擅长复杂分支、串行逻辑和通用任务，典型任务包括：操作系统，数据库，复杂业务逻辑，大量分支，更强调**低延迟（low lantency）**。
特点：
- 核心数量少
- 单核能力强
- Cache较大

#### GPU
GPU(图形处理单元)，专门用于图形处理，擅长并行计算，以**吞吐量（Throughput）**为导向，典型任务包括：图形渲染，视频处理，科学计算，机器学习，深度学习等。
特点：
- 并行计算核心数量多
- 单核能力弱
- 擅长对大量数据执行相同或相似的操作
- Cache较小

#### 为什么GPU适合深度学习
深度学习最主要的计算是矩阵乘法，通常具备大规模的数据量，且执行类似的运算，因此可并行度高，GPU的并行计算能力强，适合深度学习。

## 5.2 GPU 如何组织并执行并行计算
### 5.2.1 GPU 架构
GPU 芯片
├── GPC (Graphics Processing Cluster)  ← "事业部"
│   ├── TPC (Texture Processing Cluster)  ← "部门"
│   │   ├── SM (Streaming Multiprocessor)  ← "小组"，GPU 的基本调度单元
│   │   │   ├── CUDA Core × N  ← "组员"，执行 FP32/INT32 运算
│   │   │   ├── Tensor Core × M  ← "专家"，执行矩阵运算
│   │   │   ├── SFU (Special Function Unit)  ← 执行 sin/cos/exp 等
│   │   │   ├── Register File  ← 寄存器堆（速度最快的存储）
│   │   │   ├── Shared Memory  ← 共享内存（SM 内所有线程共享）
│   │   │   └── L1 Cache
│   │   └── SM ...
│   └── TPC ...
├── GPC ...
├── L2 Cache（全局共享）
└── Memory Controller → HBM（显存）

其中最核心的概念就是**SM**

### 5.2.2 SM(streaming Multiprocessor)
SM（Streaming Multiprocessor）是 GPU 中负责组织、调度并执行大量线程的核心计算单元。

SM 的架构如下：
```text
SM
│
├── Warp Scheduler
├── CUDA Core
├── Tensor Core
├── Load / Store Unit
├── Register
└── Shared Memory
```

SM 是**资源分配的最小粒度**。当你编写 CUDA Kernel 时，一个 Thread Block 会被调度到一个 SM 上执行。SM 内的寄存器、共享内存等资源由这个 SM 上的所有 Thread Block 共同分配。

### 5.2.3 Warp
Warp(线程束)是 NVIDIA GPU 硬件层面真正的执行单元，一个Warp通常包含**32**个并行的线程。这 32 个线程拥有相同的程序计数器（PC），意味着它们在同一时刻执行完全相同的指令，但处理的数据不同（比如处理数组下标 0~31）。

这种执行模式叫做**SIMT（Single Instruction Multiple Threads）**，即单指令被多个线程执行。

⚠️ 注意：如果 Warp 内的线程遇到分支（if-else），走不同分支的线程会被掩码（mask），导致部分线程空转。这就是所谓的**Warp Divergence**，是 GPU 编程中需要极力避免的性能杀手

```text
第一次执行 A
→ 一部分 Thread 有效

第二次执行 B
→ 另一部分 Thread 有效

↓
部分执行资源没有发挥有效计算作用
↓
吞吐下降
```
不是“GPU 不能写 if”，而是要避免 同一个 Warp 内出现严重的数据相关分支分化。

易错点：

<font color='red'>一个Thread ≠ 一个CUDA Core</font>

一个Thread的任务并**不会被分配到固定的Warp当中的计算核心上**，而是当前的Warp无法执行时，SM会调度其他Warp到计算核心上执行，这一步调度是零开销的，在CUDA程序编译时，编译器就确定了每个线程最多能使用多少个寄存器。当Thread Block被分配到SM时，硬件会立即把该Block内所有线程的寄存器资源一次性划拨完毕，即Warp 0 和 Warp 1 有各自物理上完全独立、互不侵占的寄存器文件，不需要进行寄存器数据的搬运和保存。

### 5.2.4 CUDA Core和Tensor Core
CUDA Core(计算核心)和Tensor Core(张量核心)是SM的最小执行单元，CUDA Core 执行 FP32/INT32 运算，Tensor Core 执行矩阵运算。

具体包括：
CUDA Core：通用算术执行资源，ADD/MUL/FMA（标量乘法+标量加法），典型任务是一般浮点运算
Tensor Core：矩阵运算执行资源，矩阵乘法（MMA），典型任务是深度学习中的卷积运算

#### 5.2.5 Register和Shared Memory
Register（寄存器）：**分配给单个线程（Thread），是线程私有的**。假设一个 Block 有 256 个线程，每个线程分到 40 个寄存器，那么这个 Block 总共会占用 256 × 40 = 10240 个寄存器。线程死后，寄存器立即释放给其他线程。

Shared Memory（共享内存）：**分配给整个线程块（Thread Block），是块内所有线程共有的**。同一个 Block 里的 256 个线程，看到的 Shared Memory 是同一块地址空间。Block 生命周期内有效，Block 结束后释放。

## 5.3 GPU 如何高效搬运和复用数据
在上一个章节当中，讲解了GPU当中是如何进行数据计算的，这一章负责讲解GPU当中是如何进行数据搬运和复用的。



### 5.3.1 GPU的存储层次结构
为了缓解计算与数据传输，提高数据复用，GPU采用以下的存储层次结构：
```text
        快
        ↑
        │
     Register
        │
 Shared Memory
        │
     L1 Cache
        │
     L2 Cache
        │
   HBM / GDDR
        │
        ↓
        慢

容量：
上面小
下面大
```

需要注意，“快/慢”不是简单只有延迟，还涉及带宽、访问方式、作用域、缓存命中等因素。GPU 每个 SM 有自己的寄存器文件以及片上 Shared Memory/L1 资源，而较大的 L2 Cache 由整块 GPU 的 SM 共享。

| 📊层级 | 容量 | 带宽/延迟 | 作用域 | 说明 |
|------|------|-----------|--------|------|
| Register（寄存器） | 每线程 ~255 个 | ~0 cycle | 单线程私有 | 最快，但容量极有限 |
| Shared Memory | 每SM ~228 KB | ~30 cycle | SM 内所有线程 | 程序员显式管理的"L1 级别"缓存 |
| L1 Cache | 与 Shared Memory 共享 | ~30 cycle | SM 内 | 硬件自动管理 |
| L2 Cache | 整卡 ~50 MB | ~200 cycle | 全局 | 所有 SM 共享 |
| HBM（显存） | 80 GB | ~600 cycle | 全局 | 主存储，带宽决定吞吐上限 |

### 5.3.2 第一层——Register(寄存器)
Register可以看作是线程手边的工作台，通常容量级小，属于**单线程私有**，带宽延迟约为**0 cycle**，位于SM内部，是专门为执行线程提供的片上存储，用于**保存线程的局部状态** ， 例如局部变量a,b,c。

NVIDIA 明确指出，一个 Block 所需的寄存器数量会影响它能否被调度到 SM，以及一个 SM 能同时驻留多少个线程块。如果一个block需要的寄存器超过了一个SM的寄存器数量，那么这个block就无法被调度到这个SM上执行，这便是**register pressure**，即寄存器压力。

### 5.3.3 第二层——Shared Memory(共享内存)
Shared Memory 是**线程块（Thread Block）**共享的存储空间，每个线程块（Thread Block）可以访问这个共享内存，每个线程块（Thread Block）的所有线程（Thread）都可以访问这个共享内存。

Shared Memory **物理上位于 SM 的片上存储资源中**，**带宽延迟为30 cycle**，但其编程可见范围主要是 Thread Block。NVIDIA 官方文档把它描述为**Block 内线程可以共同访问的、程序员显式管理**的高速 scratchpad。

Shared Memory的作用在于数据复用
```text
对于计算矩阵乘法 C = A@B ， 矩阵A的某些数据会被矩阵B多次使用，矩阵B也同理

如果没有Shared Memory，则每一次数据访问都需要
Thread 0 ->HBM 读取 A -> 计算 ->Thread 1 -> HBM 读取 A -> 计算 ->Thread 2 -> HBM 读取 A -> 计算
           HBM 读取 B                       HBM 读取 B                      HBM 读取 B

需要多次访问HBM，许多数据被反复搬运，而引入Shared Memory后，数据只需要被搬运一次，如下：
          HBM
           │
      搬一块数据(Tiling)
           ↓
    Shared Memory
      ┌────┼────┐
      ↓    ↓    ↓
 Thread0 Thread1 Thread2
      ↓    ↓    ↓
      重复利用这些数据                     
```

#### Tiling
Tiling（分块/平铺），在 CUDA 编程中，是指将海量的全局内存数据，切分成一个个刚好能塞进 SM（流式多处理器）片上“共享内存（Shared Memory）”的小块（Tile），让 Block 内的线程反复复用，从而极大减少对慢速显存的访问次数。

NVIDIA 的 CUDA Best Practices Guide 专门用矩阵乘法说明这一点：先把一个 Tile 从 Global Memory 搬到 Shared Memory，再由 Block 内多个线程重复使用，可以减少冗余的 Global Memory 传输。

例如有矩阵A，B都是4096*4096，Share Memory装不下整个矩阵，因此需要分块处理（Tiling）
```
巨大矩阵

┌────┬────┬────┬────┐
│Tile│Tile│Tile│Tile│
├────┼────┼────┼────┤
│Tile│Tile│Tile│Tile│
├────┼────┼────┼────┤
│Tile│Tile│Tile│Tile│
└────┴────┴────┴────┘

即：HBM -> 加载一个 Tile -> Shared Memory -> 大量计算 -> 再加载下一个 Tile

```
### 5.3.4 第三、四层——L1 Cache(L1 缓存)、L2 Cache(L2 缓存)
#### L1 Cache
L1 Cache也**位于SM内**，被SM内的warp共享，通常由**硬件自动管理**，带宽延迟为**30 cycle**，核心思想仍是:最近/附近使用的数据，很可能还会再次使用。

在现代 NVIDIA GPU 中，L1 Cache 和 Shared Memory 通常属于 SM 上的统一片上数据存储资源的一部分，具体组织会随架构变化。
#### L2 Cache
L2 Cache 是**整块 GPU 的共享存储**，**带宽延迟为200 cycle**，核心思想是：**全局/远距离使用的数据，可能在其他 SM 上也被使用**。

#### L1 VS L2
```text
L1 缓存：
SM0 → 自己的 L1
SM1 → 自己的 L1
SM2 → 自己的 L1
...

L2缓存：

```
SM 0 ─┐
SM 1 ─┤
SM 2 ─┼── L2 Cache
SM 3 ─┤
...  ─┘
#### 5.3.5 HBM/GDDR(显存)
HBM/GDDR对应GPU上的Global Memory，是GPU的**主存储**，**带宽延迟为600 cycle**，通常作为数据的存储主仓库。

传统 GDDR 显存就像一条单车道公路——传输速率有限。HBM（High Bandwidth Memory）则是把几千条车道堆叠在一起，通过硅中介层（Silicon Interposer）直接和 GPU 芯片互联，实现数倍的带宽提升。
| 显存类型 | 代表 GPU | 带宽 | 容量 |
|----------|----------|------|------|
| GDDR6X   | RTX 4090 | 1,008 GB/s | 24 GB |
| HBM2e    | A100     | 2,039 GB/s | 80 GB |
| HBM3     | H100     | 3,350 GB/s | 80 GB |
| HBM3e    | B200     | 8,000 GB/s | 192 GB |

BandWidth = 单位时间可以传输多少数据

#### Roofline模型
Roofline（屋顶线）模型，是高性能计算领域用来评估程序性能极限的可视化分析工具。它的核心作用是帮你一眼看出：你的 CUDA Kernel 到底是被**计算能力（Compuse-Bound）**卡住了，还是被**显存带宽（Memory-Bound）**卡住了。

```text
假设一个程序
取数据：100 ns
计算：1 ns
则大部分花在了取数据上，则属于Memory-Bound


反过来
取数据：1 ms
计算：100 ms
则增加Tensor Core 的数量，则可以提升计算能力，从而提升性能，则属于Compute-Bound
```

| 瓶颈            | 问题     | 优化方向                        |
| ------------- | ------ | --------------------------- |
| Compute-bound | 算得太慢   | Tensor Core、降低精度、减少 FLOPs   |
| Memory-bound  | 数据搬得太慢 | Data Reuse、Fusion、减少 HBM 访问 |

#### Arithmetic Intensity 和 ops:bytes比
算术强度（Arithmetic Intensity）是指程序中计算操作与内存访问操作的比例，通常用FLOPs/Byte表示。它是评估程序计算效率的重要指标，对于理解程序的性能瓶颈非常有帮助。
$$
算术强度 = \frac{浮点运算量(FLOPs)}{内存访问量(Bytes)}
$$

ops:bytes比指GPU 硬件本身能提供的“峰值算力”除以“峰值显存带宽”。
$$
硬件拐点 = 峰值算力（FLOPs/s） ÷ 峰值带宽（Bytes/s）
$$

通过计算算术强度和硬件拐点，可以判断程序的性能瓶颈在算力还是在带宽。
- 情况一（算法比率 < 硬件拐点）：比如你的算法只有 1 FLOPs/Byte，而 A100的硬件拐点是 10。说明你的程序处于“带宽受限”区域（Roofline 的斜线部分）。GPU 的算力在空等数据。解法：使用 Tiling、合并访问来增加算术强度，把比率往右推。
- 情况二（算法比率 > 硬件拐点）：比如矩阵乘达到了 50 FLOPs/Byte，远超 10。说明你的程序处于“计算受限”区域（Roofline 的平顶部分）。显存带宽已经够用，计算单元（ALU/Tensor Core）在满负荷运转。解法：优化寄存器使用、指令级并行，或者改用 TF32/FP16 抬升天花板。

## 5.4 GPU高效完成矩阵计算的核心——Tensor Core
CUDA Core 是通用计算核心，**一个时钟周期**执行一次 FMA（fused multiply-add）运算。而 Tensor Core 是专门为矩阵运算设计的加速单元——**一个时钟周期**可以完成一个小矩阵的乘累加运算MMA(Matrix Multiply Accumulate)。

随着深度学习中对矩阵乘累加运算的需求越来越高，现在CUDA中增加了Tensor Core负责高吞吐的**矩阵乘累加操作**,CUDA 的 Warp Matrix API 将核心形式描述为$ D=A×B+C$，具体支持的数据类型和执行形式会随 GPU 架构变化。

📌 关键点：要触发 Tensor Core 加速，矩阵的维度必须满足对齐要求（通常是 8 或 16 的倍数）。在实际工程中，如果模型的 hidden_size 不是 8 的倍数，Tensor Core 可能无法被充分利用。

### Tensor Core的具体计算过程
Tensor Core的具体计算过程，可以看作一个高度并行的、由指令驱动的硬件流水线。它并非CPU或CUDA Core那样一步步串行计算，而是以整个小矩阵为基本单元，在专用硬件上单周期内完成乘加运算。

```text
计算 C = A × B，其中：

A 是 4×4 矩阵

B 是 4×4 矩阵

C 是 4×4 结果矩阵

我们假设 Tensor Core 每次只能计算 2×2×2 的小矩阵乘加（即 M=2, N=2, K=2）。

第一步 分块（B，C同理）
A = | A00  A01 |    A00 = | a00  a01 |   A01 = | a02  a03 |
    | A10  A11 |          | a10  a11 |         | a12  a13 |
                          A10 = | a20  a21 |   A11 = | a22  a23 |
                                | a30  a31 |         | a32  a33 |

第二步 分块矩阵乘法
C00 = A00 × B00  +  A01 × B10
C01 = A00 × B01  +  A01 × B11
C10 = A10 × B00  +  A11 × B10
C11 = A10 × B01  +  A11 × B11

每个 Aij × Bjk 都是 2×2 矩阵 × 2×2 矩阵 = 2×2 结果，正好由一次 Tensor Core MMA 完成！

第三步 计算 C00 = A00×B00 + A01×B10，这是两次 MMA 的结果相加。
第一次 MMA：计算 A00 × B00，写回结果寄存器D = A00 × B00 + 0（初始累加器为 0）
第二次 MMA：计算 A01 × B10 并累加到之前的结果，D = A01 × B10 + D_old，其中 D_old 是上一次的结果

```

### Tensor Core与Warp的关系
一般一个Thread并不对应一个Tensor Core，而是Warp当中多个线程协同处理Matrix Tile操作。

```text
Warp = 32 Threads 
↓ 
多个 Thread 协同处理 Matrix Tile 
↓ 
每个 Thread 持有部分 Fragment (一个矩阵 Tile 分散保存在多个线程寄存器中的局部片段。)
↓ 
Warp-level MMA 
↓ 
Tensor Core 执行矩阵计算
```

### Tensor Core与混合精度计算
混合精度计算核心思想：根据不同操作的数值稳定性和计算特点，选择不同的精度

例如：
- GEMM、Linear、Conv：FP16，BF16
- Reduction、累加操作、部分Normalization：FP32

⚠️ 通常的混合精度计算中，采用低精度输入->Tensor Core 乘法 -> 更高精度的加法

在累加操作中，每一步都可能存在误差，如果进行大量雷泽，则会积累很多误差，因此加法常用高精度数据

### 采用BP16的收益
采用BP16而不是FP32可以带来以下收益：
- 减少显存占用
- 在固定的内存带宽下，可以传输更多的BF16元素
- GPU 为 BF16 等低精度矩阵计算提供了高吞吐 Tensor Core MMA 路径，提高计算速度


## 5.5 CUDA编程模型
CUDA 是 NVIDIA 提供的并行计算编程框架，是连接”软件算法”和”硬件执行”的桥梁。CUDA的存在，是为程序员提供了告诉 GPU：“创建很多线程，每个线程负责一部分数据”？的方法

### CUDA解决的问题
```C++
for (int i = 0; i < 1000000; i++) {
    C[i] = A[i] + B[i];
}
```
对于以上的C++程序来说，每个元素位置之间是没有依赖性的，因此可以通过CUDA，使用GPU来完成数据计算的并行，也就是通过大量并发的线程计算每个C[i]的值

```
Thread 0       → C[0]
Thread 1       → C[1]
Thread 2       → C[2]
...
Thread 999999  → C[999999]
```

### 5.5.1 Kernel
在CUDA中，运行在GPU上的函数通常称为Kernel，CUDA 程序以 Kernel 为单位在 GPU 上执行。

```C++
__global__ void vecAdd(
    float *A,
    float *B,
    float *C,
    int N
) {
    ...
}
```
在以上代码段当中的**__globle__**关键字就是在告诉CUDA，这是一个GPU Kernel，**同一个 Kernel 函数会被大量 CUDA Thread 并行执行**。

每个线程执行的是同一份 Kernel 代码，但由于**每个 Thread 拥有不同的索引**，因此处理不同的数据。CUDA 官方编程模型正是通过线程和 Block 的内置索引，让每个线程确定自己负责的数据。
```text
          vecAdd Kernel

Thread 0  ─→ 执行 vecAdd()
Thread 1  ─→ 执行 vecAdd()
Thread 2  ─→ 执行 vecAdd()
...
Thread N  ─→ 执行 vecAdd()
```

### 5.5.2 CUDA对于Thread的组织方式
图中的Host通常表示CPU侧，负责准备数据以及分配GPU Memory、传输数据到GPU，启动Kernel

Device通常表示GPU侧，负责执行Kernel，并返回结果给Host

![alt text](/images/CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B.png)

官方 CUDA Programming Guide按照 Thread → Thread Block → Grid 来定义执行层级；Grid 和 Block 都可以是一维、二维或三维。



#### 最基本的执行单位——Thread
Thread 是 CUDA 中最小的执行单元，<font color = 'red'>每个Thread负责运行同一份Kernel，但是每个Thread有自己不同的ThreadIdx</font>，ThreadIdx 是 Thread 在 **Block** 中的索引，从 0 开始，属于局部索引，.x/.y/.z 分别对应三个维度，例如
```C++ 
threadIdx.x
```

#### Block：线程块——是一组可以协作的Thread
在CUDA中，Block是一组线程的集合，**这些线程可以协同工作**。Block内部的线程共享相同的资源，如共享内存，但每个Block之间是独立的。Block通过 blockIdx 索引，属于全局索引，.x/.y/.z 分别对应三个维度，例如
```C++
blockIdx.x  //Block块的全局索引
threadIdx.x  //Block块内部的线程索引，每个block块内都是从0开始
blockDim.x  // Block块在x维度上的内部的线程数量
```

另外，Block 会被调度到 SM 上执行；一个 SM 在资源允许的情况下可以同时驻留多个 Block。应用不能指定“Block 3 一定去 SM 7”，具体分配由 GPU 调度器决定。

```text
软件                       硬件

Block 0 ──────┐
              ├──→ SM 0
Block 1 ──────┘

Block 2 ─────────→ SM 1

Block 3 ─────────→ SM 2
```

#### Grid：一次 Kernel 启动的所有 Block
Grid 是 CUDA 中最顶层的执行单元，它是**一次 Kernel 启动的所有 Block 的集合**。Grid 通过 gridDim 索引，属于全局索引，.x/.y/.z 分别对应三个维度，例如
```C++
gridDim.x  //Grid在x维度上的Block块的数量
blockIdx.x  //Grid内部的Block索引，每个Grid内都是从0开始
```
```text
Grid

├── Block 0
│    ├── Thread 0
│    ├── ...
│    └── Thread 255
│
├── Block 1
│    ├── Thread 0
│    └── ...
│
├── Block 2
│
└── Block ...
```
### 5.5.3 CUDA编程模型和Warp的关系
Warp 并不是启动 Kernel 时显式指定的层级，而是 GPU 执行时对 Block 中线程进行的硬件分组。可以说Warp是Block运行的具体的物理载体。

从软件视角看，只有：Grid -> Block -> Thread 三层

从硬件视角看：Block -> warp -> thread -> SM -> 具体的计算单元

❌对于Block来说，一个Block被分配到某个SM之后，上，它就会永久固定在该 SM 上，直到该 Block 内的所有线程全部执行完毕。它绝不会因为阻塞而被迁移到SM2，恢复后也绝不会换到另一个 SM。

CUDA 官方指出，一个 SM 能驻留多少 Block 取决于 Block 所需的线程、寄存器、Shared Memory 等资源以及 SM 可用资源。

完整的CUDA线程层次和GPU执行流程如下

![alt text](/images/5.5.3.png)

### 5.5.4 Thread索引的计算
Thread全局索引的计算公式如下：
$$
    idx = blockIdx.x \times blockDim.x + threadIdx.x \\
    idy = blockIdx.y \times blockDim.y + threadIdx.y \\
    idz = blockIdx.z \times blockDim.z + threadIdx.z
$$
- threadIdx.x 是线程在Block中的索引，从0开始
- blockIdx.x 是Block在Grid中的索引，从0开始
- blockDim.x 是Block在x维度上的线程数量
- gridDim.x 则是 Grid 维度

### 5.5.5 完整CUDA Kernel示例
```C++
__global__ void vecAdd(  //__global__ 关键字表示这是一个GPU Kernel
    float *A,
    float *B,
    float *C,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; //计算线程全局索引

    if (idx < N) {  // 防止线程越界访问其他元素，如果其他线程的idx >= N，则不执行
        C[idx] = A[idx] + B[idx];
    }
}

// 主机端启动 Kernel
int main() {
    int N = 1000000;
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // <<<Grid 维度, Block 维度>>>是 CUDA 编程模型中 Grid 和 Block 的调度参数，用于指定 Grid 和 Block 的数量。
    vecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N); //启动kernel
    return 0;
}

```

假设数据有N个 ， 一个blocksize = 256， 则block个数 = [N/256]**向上取整**，并且大于等于N的线程也会执行kernel函数，因为要用idx < N限制越界操作。

### 5.5.6 CUDA内存模型与对应存储位置
CUDA 编程中不同的变量声明对应不同的硬件存储：

| 📊 CUDA 内存类型 | 声明方式 | 硬件位置 | 作用域 | 生命周期 |
|------------------|----------|----------|--------|----------|
| Register（寄存器） | 局部变量 | SM 寄存器堆 | 单线程 | Kernel |
| Local Memory（局部内存） | 溢出的局部变量 | HBM（显存） | 单线程 | Kernel |
| Shared Memory（共享内存） | `__shared__` | SM 片上存储 | Block 内 | Kernel |
| Global Memory（全局内存） | `__device__` / `cudaMalloc` | HBM（显存） | 所有线程 | 应用 |
| Constant Memory（常量内存） | `__constant__` | HBM + 缓存 | 所有线程 | 应用 |

⚠️ 注意：Local Memory 虽然名字里有”Local”，但实际存储在 HBM 上，访问速度和 Global Memory 一样慢。当寄存器不够用时，编译器会自动将变量溢出到 Local Memory，这叫做 Register Spilling，是需要警惕的性能问题。

## 5.6：GPU 关键性能指标

### 5.6.1 GPU 性能指标总览
看一张 GPU 参数表时，重点关注三类指标：

1. Compute：算得有多快
   - Compute Capability
   - FP32 / BF16 / FP16 / FP8 TFLOPS

2. Memory：数据装多少、搬多快
   - Memory Capacity
   - Memory Bandwidth

3. Communication：GPU 与其他设备通信多快
   - PCIe Bandwidth
   - NVLink Bandwidth
---

### 5.6.2 Compute Capability

Compute Capability 表示 NVIDIA GPU 的 CUDA 硬件功能版本。

它决定 GPU 支持哪些：
- CUDA 硬件特性
- Tensor Core 数据类型
- 指令
- Shared Memory 等硬件能力

注意：

Compute Capability ≠ GPU 性能评分

例如：
Compute Capability = 9.0

表示该 GPU 属于 CUDA Compute Capability 9.0，
而不是“GPU 性能是 9 分”。

---

### 5.6.3 FLOPS / TFLOPS

```text
FLOPS：
Floating Point Operations Per Second

表示每秒能够完成多少次浮点运算。

1 TFLOPS = 10^12 FLOPS
```

```text
同一张 GPU 通常有多个 TFLOPS 指标：

FP32 TFLOPS
BF16 Tensor TFLOPS
FP16 Tensor TFLOPS
FP8 Tensor TFLOPS

原因：
不同 Precision 使用的执行路径和硬件吞吐不同。
```

```text
例如：

FP32：60 TFLOPS
BF16：1000 TFLOPS
FP8：2000 TFLOPS

不能理解成：

FP8 程序一定比 FP32 程序快 33 倍。
```

原因：

```text
实际程序性能还可能受到：

- Memory Bandwidth
- Tensor Core 利用率
- Kernel 实现
- Matrix Shape
- Occupancy
- Memory Access
- Dense / Sparse 条件

等因素限制。
```

因此：

```text
Peak TFLOPS
=
理论计算性能上限

Actual Performance
=
程序实际获得的性能

Peak TFLOPS ≠ Actual Performance
```

---

## 4. 看 TFLOPS 时必须同时看 Precision

```text
如果模型使用 BF16：

重点看：
BF16 Tensor TFLOPS

如果模型使用 FP8：

重点看：
FP8 Tensor TFLOPS

不能脱离数据精度单独比较 TFLOPS。
```

```text
对于 AI 矩阵计算：

FP16 / BF16 / FP8
        ↓
   Tensor Core
        ↓
       MMA
        ↓
高 Compute Throughput
```

---

## 5. Memory Capacity

```text
Memory Capacity 表示 GPU 显存容量。

例如：

Memory Capacity = 80 GB

可以理解成：

“仓库最多能装 80 GB 数据。”
```

主要决定：

```text
- 模型能不能装入 GPU
- Batch Size 能开多大
- Activation 能保存多少
- KV Cache 能保存多少
```

核心：

```text
Memory Capacity
→ Can it fit?
→ 数据装不装得下
```

注意：

```text
显存容量更大
≠
GPU 计算速度一定更快
```

---

## 6. Memory Bandwidth

```text
Memory Bandwidth 表示 GPU 显存系统单位时间能够传输多少数据。

例如：

Memory Bandwidth = 3 TB/s

可以理解成：

“仓库每秒最多可以运输 3 TB 数据。”
```

核心：

```text
Memory Capacity
→ 仓库有多大

Memory Bandwidth
→ 仓库运输速度有多快
```

---

## 7. Memory-bound 与 Compute-bound

```text
如果 Kernel 是 Compute-bound：

主要瓶颈：
计算单元算得不够快

重点关注：
对应 Precision 的 Tensor TFLOPS
```

```text
如果 Kernel 是 Memory-bound：

主要瓶颈：
数据搬运速度跟不上

重点关注：
Memory Bandwidth
```

总结：

```text
Compute-bound
→ 关注 TFLOPS

Memory-bound
→ 关注 Memory Bandwidth

模型装不下
→ 关注 Memory Capacity
```

---

## 8. Arithmetic Intensity 与 GPU 性能

```text
Arithmetic Intensity：

AI = FLOPs / Bytes

表示：
每搬运 1 Byte 数据，完成多少计算。
```

```text
Arithmetic Intensity 较低
        ↓
数据搬得多、计算少
        ↓
Memory-bound
        ↓
Memory Bandwidth 更重要
```

```text
Arithmetic Intensity 较高
        ↓
数据被大量重复计算
        ↓
更可能 Compute-bound
        ↓
TFLOPS / Tensor Core 更重要
```

---

## 9. 三种 Bandwidth 不要混淆

```text
1. HBM / Memory Bandwidth

GPU Compute System
        ↕
       HBM

描述：
GPU 与自己的显存之间的数据传输能力。
```

```text
2. PCIe Bandwidth

CPU / Host
    ↕
  PCIe
    ↕
   GPU

描述：
GPU 与 CPU 或其他 PCIe 设备之间的数据传输能力。
```

```text
3. NVLink Bandwidth

GPU 0
  ↕
NVLink
  ↕
GPU 1

描述：
支持 NVLink 的 GPU 之间高速通信能力。
```

总结：

```text
HBM Bandwidth
→ GPU ↔ 自己的显存

PCIe Bandwidth
→ CPU / 外部设备 ↔ GPU

NVLink Bandwidth
→ GPU ↔ GPU
```

---

## 10. GPU Utilization

```text
nvidia-smi 中：

GPU-Util = 100%

表示：
在采样时间窗口中，GPU 基本一直有 Kernel 在运行。
```

但是：

```text
GPU-Util = 100%

≠

Tensor Core 达到 100% 峰值性能
```

例如：

```text
一个 Memory-bound Kernel：

GPU-Util：100%

但可能：
HBM 很忙
Tensor Core 利用率很低
```

因此：

```text
GPU Utilization
≠
Compute Utilization

GPU Utilization
≠
Tensor Core Utilization
```

---

## 11. GPU 参数选择逻辑

```text
看到一张 GPU 参数表：

第一步：
看 Architecture / Compute Capability
→ 支持什么硬件功能？

第二步：
看实际使用的 Precision
→ BF16 / FP16 / FP8 Tensor TFLOPS

第三步：
看 Memory Capacity
→ 模型装得下吗？

第四步：
看 Memory Bandwidth
→ 数据供应够快吗？

第五步：
如果使用多 GPU
→ 看 PCIe / NVLink
```

---

## 5.7 GPU 显存管理与模型显存占用
对于LLM模型来说，训练和推理时的显存占用的是不同的

### 5.7.1 训练时的显存占用
训练时，模型显存占用主要由以下部分组成：
1. 模型参数：模型参数占用显存的大小与模型参数的**数量和数据类型**有关。
2. 梯度：待更新的参数的**梯度值**
3. 优化器状态：例如Adam算法中每个参数的**一阶矩$m_t$和二阶矩$v_t$**
4. 激活函数值：模型计算的中间结果，**在反向传播时，需要参与模型参数梯度值的计算**，例如激活函数的输出
5. 其他：例如额外的缓冲区、临时变量等

例如训练一个7B的模型，假设数据都是FP32，则显存占用为：
$$
    显存总占用 = 7B * (4 Bytes + 4 Bytes + 4 Bytes * 2 ) + 激活函数结果 * 4 Bytes ≈ 上百GB
$$

激活值的数量通常等于 = $B \times S \times H \times L$ ，即batch_size * seq_len * hidden_Dim * number_of_layers，因此提高Batch_size会导致激活值增加，从而增加显存

因此在LoRA微调时，由于只激活部分参数，因此激活值会，梯度，优化器状态会减少，从而减少显存占用，但模型参数本身仍然需要保存

---
### 5.7.2 推理时的显存占用
推理时，模型显存占用主要由以下部分组成：
1. 模型参数：模型参数占用显存的大小与模型参数的**数量和数据类型**有关。
2. KV Cache：保存过去 token 的 Key/Value，从而避免在后续自回归生成中重复计算。
3. 激活函数值：模型计算的中间结果
4. 其他：例如额外的缓冲区、临时变量等

在显存占用中，KV Cache是一个很重要的部分，KV Cache大小会随着generation step 动态增长。对于普通的Attention公式，KV 占用的存储大小为
$$
    M_{KV} = 2 \times B \times L \times S \times N_{KV_head} \times D_{head} \times Bytes
$$
- 2→ Key + Value
- B→ Batch Size / 并发请求数
- L→ Transformer Layer 数量
- S→ 当前 Sequence Length
- $N_{KV_head}$→ KV Head 数量
- D_{head}→ 每个 Head 的维度
- Bytes→ KV Cache dtype 每一个元素占用的字节数

假设一个类似传统 7B Transformer 的模型，Layers = 32, KV Heads = 32, Head Dim = 128, Sequence = 4096, Batch = 1, BF16 = 2 Bytes则推理时KV Cache占用的显存为：
$$
  M_{KV} = 2 \times 1 \times 32 \times 4096 \times 32 \times 128 \times 2 \approx 2GiB
$$
则1 个请求，4096 Token，就可能产生约 2 GiB KV Cache。

所以当batch_size增大，或更长的上下文，相对的KV Cache就更大

因此有很多模型使用GQA，MQA

---

### 5.7.3 常用显存优化策略
#### 混合精度训练

#### 梯度累计

#### 梯度检查点
正常的训练是：forward -> 保存大量中间激活函数值 -> backward -> 计算梯度 -> 更新参数

梯度检查点：forward -> 保存少量关键中间激活函数值（丢弃其他激活函数值） -> backward -> 需要时重新forward计算 -> 得到激活函数值 -> 计算梯度 -> 更新参数

本质是一种用计算时间换显存的策略

#### ZeRO 优化
传统的数据并行是，将完整的参数，梯度和优化器都复制到不同的GPU上，很多内容被重复保存；而ZeRO优化是将参数，梯度和优化器分片到不同的GPU上，每个GPU只保存自己的部分内容，从而减少显存占用

```text
ZeRO Stage 1
→ Shard Optimizer States

ZeRO Stage 2
→ + Shard Gradients

ZeRO Stage 3
→ + Shard Parameters
```


| 策略 | 原理 | 显存节省 | 代价 |
|---|---|---|---|
| 混合精度训练 | 用 FP16/BF16 做前向反向，FP32 做参数更新 | ~50% 参数显存 | 需要 loss scaling（FP16） |
| 梯度累积 | 用多个 micro-batch 累积梯度，等效大 batch | 减少激活值峰值 | 增加训练步数 |
| 梯度检查点 | 前向时只保留部分激活，反向时重新计算 | 激活显存降至 $O(\sqrt{N})$ | 增加约 33% 计算量 |
| ZeRO 优化 | 将优化器状态 / 梯度 / 参数分片到多卡 | 线性降低每卡显存 | 增加通信量 |
| Offloading | 将部分数据卸载到 CPU 内存或 NVMe | 突破单卡显存上限 | PCIe 带宽成为瓶颈 |

## 5.8 多GPU互联与通信
### 5.8.1 多GPU互联与通信问题
单GPU时，性能表现基本取决于**Compute + Memory**。当模型一张 GPU 放不下，或者希望使用多张 GPU 加速时，就要把**数据、参数或计算**拆到不同 GPU，例如：GPU0算Y0，GPU1算Y1....，则拆开以后，不同 GPU 手中只有部分信息，因此必须交换数据，因此在多GPU场景下，性能表现基本取决于**Compute + Memory + Communication**。

多卡运行时容易遇到以下三种性能瓶颈：
- GPU-GPU Communication（卡间通信），指多张显卡之间相互传递数据（梯度、参数、激活值）的过程。
- Synchronization（同步），指让所有 GPU 卡在某个执行节点上“等待彼此”，确保大家进度一致后再继续往下走。
- Load Imbalance（负载均衡），指分配给不同 GPU 的计算任务量不一样，或者不同 GPU 处理的数据复杂程度不一样。

---

### 5.8.2 GPU通信方式
GPU的通信方式主要可以分为以下几种：
- 单机内PCle通信：CPU ↔ GPU、GPU ↔ GPU、GPU ↔ NIC(网卡)
- 单机内NV Link通信：GPU0 ↔ NV Link ↔ GPU1
- 大规模单机内GPU通信：NVSwitch组织多个GPU进行NV Link通信
- 跨服务器之间的GPU通信：高速网络InfiniBand（一种专为高性能计算（HPC）和AI集群设计的、抛弃传统TCP/IP瓶颈的高速网络互联标准）

---

### 5.8.3 通信中最重要的三种通信操作

#### 1. AllReduce
操作：先做规约(计算，如求和、求平均)，然后将结果广播（Broadcast）给所有卡。

输出：每张卡都拿到完全相同的完整结果。

特点：逻辑上等价于 ReduceScatter + AllGather（先分片汇总，再互相传阅完整版）。

```text
GPU0 → [1,2]
GPU1 → [3,4]
GPU2 → [5,6]
GPU3 → [7,8]

Sum Reduce：[1+3+5+7, 2+4+6+8] = [16,20]
```

#### 2. AllGather
操作：不做任何数学计算（如求和、平均），只是单纯地将所有卡上的数据在维度上进行拼接（Concatenate）。

输出：每张卡都获得包含所有卡数据的完整副本。

特点：数据总量膨胀为原来的 N 倍（N为卡数），通信量最大。

#### 3. ReduceScatter
操作：先做规约（Reduce）（比如求和/求平均），然后将规约后的结果按卡数切分（Scatter），每张卡只保留属于自己的那一片。

输出：每张卡只拿到最终结果的 1/N（即分片）。

特点：每张卡存的数据变少了，适合做显存优化。

---

### 5.8.4 不同的并行策略
#### 1. Data Parallel（DP）
核心原理：将训练数据切分成 N 份，每张 GPU 拥有模型的完整副本，各自处理自己的数据。

显存特点：不节省单卡显存（每张卡都存了一份完整模型）。FSDP（全分片数据并行）是其升级版，能把参数也切碎，从而节省显存。

通信方式：前向反向独立计算，反向结束时调用 AllReduce 同步梯度。

痛点：单卡显存必须装得下完整模型（否则直接 OOM）。
#### 2. Tensor Parallel（TP）
核心原理：将每一层的权重矩阵按行或按列切开，分别放在不同的 GPU 上。比如一个 [4096, 11008] 的矩阵，切成两块 [4096, 5504] 放到 2 张卡上。

显存特点：线性降低单卡显存，因为每张卡只存了半个层。

通信方式：极度频繁。因为每一层的前向和反向计算都依赖“切开的矩阵”，必须在单层内多次通信（AllReduce）。

关键限制：必须依赖超高速互联（如 NVLink/NVSwitch）。如果走 PCIe 或网卡（NIC），通信延迟会直接把训练拖死。这也是为什么 TP 通常只用于单机多卡，很少跨机。
#### 3. Pipeline Parallel（PP）
核心原理：将模型按层（Layer）切分成几段（Stage）。GPU 0 负责 1~10 层，GPU 1 负责 11~20 层，以此类推。

显存特点：线性降低单卡显存，每张卡只存了部分层。

通信方式：频率低。只需在前向传输完当前阶段的输出（激活值）时，传一张卡给下一张卡；反向时传回梯度。通信量远小于 TP。

关键难题：产生“气泡”（Bubble）。GPU 0 算完第一批数据的前向，传给 GPU 1 后，GPU 0 必须空等 GPU 1 算完，利用率极低。解决方法是将数据切分成更小的 micro-batch 流水线执行（如 1F1B 策略），尽可能填满气泡。
