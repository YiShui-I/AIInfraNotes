---
title: "GEMM"
description: "GEMM（通用矩阵乘法优化） 0 CUDA算子设计流程 步骤 核心问题 GEMM 示例 : : : 1. 确定输出 输出张量的形状和数学定义是什么？ $C \\i…"
pubDate: 2026-11-01
category: "cuda-optimization"
order: 50
status: done
tags: ["CUDA", "GEMM"]
---
# GEMM（通用矩阵乘法优化）
## 0 CUDA算子设计流程
| 步骤 | 核心问题 | GEMM 示例 |
| :--- | :--- | :--- |
| 1. 确定输出 | 输出张量的形状和数学定义是什么？ | $C \in \mathbb{R}^{M \times N}$ |
| 2. 确定 Block Tile | 每个 Block 负责多大区域？ | 128×128 |
| 3. 确定 Thread Tile | 每个 Thread 负责多少元素？ | 8×8 |
| 4. 设计线程排布 | Warp 间和 Lane 间如何组织？ | Warp 4×2, Lane 4×8 |
| 5. 推导多级坐标 | Block、Warp、Lane、Thread 对应哪些局部和全局坐标？ | Block → Warp → Lane → Thread Tile |
| 6. 设计数据加载 | 如何将全局输入加载到 Shared Memory 或寄存器？ | A/B 协作加载 |
| 7. 验证与性能分析 | 输出是否正确？资源和访存是否高效？ | CUDA Event + Nsight Compute |
## 1. 问题定义与背景
### 1.1 问题定义
GEMM（General Matrix Multiply）计算的是：
$$
C = AB , C_{m,n} = \sum_{k=1}^{K}A_{m,k} \times B_{k,n}
$$
其中，$A$的维度是$M \times K$，$B$的维度是$K \times N$，$C$的维度是$M \times N$。总共的浮点运算量为$2\times M\times N\times K $ FLOPs。

![image](/images/GEMM_att2.png)

### 1.2 背景
GEMM是深度学习中最常用的计算，也是最基础的计算。GEMM的计算量非常大，因此需要进行优化。
- **全连接层**：$Y = WX + b$
- **卷积层**：通过im2col转换为GEMM
- **注意力机制**：$QK^T$和$Attention \dot V$都是矩阵乘法
- **Batched GEMM**：多头注意力中的批量矩阵乘法
### 1.3 性能指标
衡量 GEMM kernel 性能的核心指标是**有效算力（TFLOPS）**：
$$
TFLOPS = \frac{2\times M\times N\times K}{kernel执行时间 \ times 10^{12}}
$$

## 2. GEMM的朴素实现
### 2.1 设计思想
矩阵乘法定义为：
$$
C_{M\times N}=A_{M\times K}B_{K\times N}
$$

其中：
$$
C_{i,j}=\sum_{k=0}^{K-1}A_{i,k}B_{k,j}
$$

朴素 GEMM 采用最直观的并行方式：每个 CUDA 线程计算一个输出元素$C_{i,j}$。
### 2.2 实现代码
```C++
__global__ void sgemm_naive(const float* A, const float* B, float* C,
                            int M, int N, int K) {
        int row = blockDim.y * blockIdx.y + threadIdx.y;
        int col = blockDim.x * blockIdx.x + threadIdx.x;
        if(row < M && col < N){
            float sum = 0.0f;
            for(int k=0;k<K;k++){
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }

```
### 2.3 线程映射
每个线程负责一个 C 元素，沿 K 维度循环累加，计算结束后写回 Global Memory。对于$128\times128$的输出矩阵，总共需要 16,384 个线程工作项，但可以分布在多个 Thread Block 中执行。

### 2.4 存在的问题
V0 的主要问题是没有显式进行跨线程数据复用。
例如，同一行的不同 C 元素需要反复访问 A 的相同元素；同一列的不同 C 元素需要反复访问 B 的相同元素。
虽然 GPU 的 L1/L2 Cache 可能缓存这些数据，但 Kernel 本身没有通过 Shared Memory 主动组织复用。

优化方向：使用 Block Tiling，让多个线程协作加载并复用 A、B 的数据。

## 3. V1：Block Tiling + 交错式寄存器累加
### 3.1 设计思路
引入Shared Memory，将矩阵拆成多个**Tile**，每个Block负责计算一个$BM \times BN$的输出Tile。

Tile主要参数
- BM：输出Tile的行数
- BN：输出Tile的列数
- BK：每轮沿 K 维度处理的长度
- BLOCK_SIZE:每个Block的线程数

以 BM=128, BN=128, BK=8, BLOCK_SIZE=256 为例：
- 每轮加载 A 的 $128\times8$ 个元素。
- 每轮加载 B 的 $8\times128$ 个元素。
- 256 个线程协作完成加载。
- 每个线程负责 64 个输出元素。

### 3.2 具体设计
1. 双层分块（Tiling）：缓解内存带宽瓶颈
- 问题：GPU 计算单元（SM）的算力很高，但全局内存（HBM）的带宽和延迟相对受限。如果直接读取全局内存进行乘加运算，计算单元会长时间处于等待状态。
- 设计：代码在 Grid 级别划分了 BM × BN 的 Block，在 Block 内部沿着 K 维度切分出 BK 的切片（存入 As[BM][BK] 和 Bs[BK][BN]）。
- 作用：通过将全局数据加载到由片上共享内存（Shared Memory）管理的 Tile 中，显著提高了数据的复用率。这提升了程序的算术强度（Arithmetic Intensity），将频繁的全局内存访问转化为高效的局部内存访问。

2. 差异化线程重排：权衡合并访存（Coalesced Access）
- 问题：矩阵 A 和 B 在内存中的物理布局和形状不同。如果所有线程用同一套阵型读取，必然有一方无法达到最佳的内存访问效率。
- 设计：代码针对不同的 Tile 调整了线程的二维排布：
- - 加载 A（长条形）时，线程排布为 8列 × 32行。
- - 加载 B（宽扁形）时，线程排布为 32列 × 8行。
- - 计算 C 时，排布为 16 × 16。
- 作用：这是一种工程上的权衡。虽然加载 A 时由于行宽为 8，会将 32 个线程的读取操作切分为 4 个较小的内存事务；但加载 B 时，32 个连续线程可以一次性读取 128 字节，实现了完美的合并访存。整体上，通过逻辑坐标的重排，兼顾了不同方向的访存效率。

3. 寄存器级分块（Register Tiling）：减少共享内存压力
- 问题：如果一个线程只计算一个输出元素，每次乘加都需要重新读取 Shared Memory，会造成严重的访存压力。
- 设计：float Ct[8][8] = {0.0f}; 为每个线程在寄存器中分配了一个 8×8 的结果数组。
- 作用：利用寄存器（GPU 中最快的存储单元）来累积中间结果。每个线程负责计算 64 个输出元素，大大减少了对于 Shared Memory 的读取频率。这种 Thread-level Tiling 是提升计算访存比的关键步骤。

4. 外积（Outer Product）循环重构：提高数据复用率
- 问题：常规的内层累加循环会导致共享内存中的变量被重复加载。
- 设计：代码将 p（K 维度）循环放在最外层，并在内部循环中提取变量：float a = As[row][p];。
- 作用：优化了寄存器的数据复用。在固定的 p 层，As[row][p] 被暂存在寄存器变量 a 中，这使其在内层的 8 次循环中被反复复用；同时，Bs[p][col] 在外层循环中也被复用了 8 次。这种循环重组有效掩盖了 Shared Memory 的访问延迟。

5. 边界判断外提：避免线程束发散（Warp Divergence）
- 问题：当矩阵尺寸无法被 Block 大小整除时，需要在边缘进行处理。如果在内层计算循环中加入 if 判断，会导致 Warp 内的线程执行路径不同（Warp Divergence），严重降低并行效率。
- 设计：代码在加载阶段使用三元运算符进行越界检查，(r < M && c < K) ? A[r*K + c] : 0.0f;，将越界数据填充为 0。
- 作用：将控制流判断移出了最耗时的计算核心区。由于 0 乘以任何数都是 0，这些填充数据参与计算不会影响最终结果，从而保证了内层计算循环没有分支判断，利于指令流水线的高效执行。

6. 跨步读取与同步屏障
- 问题：Shared Memory 被划分为 32 个 Bank。如果同时访问同一 Bank 的不同地址，会发生 Bank Conflict；此外，多线程读写共享内存容易产生数据竞态。
- 设计：计算阶段采用步长跳跃访问：**row = c_thread_y + i * C_BLOCK_Y**;在加载和计算之间插入 **__syncthreads()**;。
- 作用：跨步读取机制使得同一 Warp 内的线程错开访问 Bank，降低了冲突概率。而 __syncthreads() 则确保了数据的一致性：第一次同步保证了所有数据加载完毕后才开始计算；第二次同步保证了计算全部完成后，才会进行下一轮 K 维度的数据覆盖。

### 3.3 实现代码
```C++
template <int BM , int BN , int BK , int BLOCK_SIZE>
__global__ void gemm_V1(
    const float *A , const float *B , float *C,
    int M , int N , int K
){  
    /*
    每个block读取A：BM * K个元素，但是用256个线程来处理
    M / BM = block的总个数
    假设A=(1024,512)，则block i可能处理128-255行,512列
    */ 

    int tid = threadIdx.x;
    int r0 = blockIdx.y * BM; //每一个block的全局起始行坐标
    int c0 = blockIdx.x * BN; //每一个block的全局起始列坐标


    // 存储A、B Tile
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    //Tile A = (32,8) 处理(128,8)，X对应列，Y对应行
    constexpr int A_BLOCK_X = BK; // A Tile 的宽度
    constexpr int A_BLOCK_Y = BLOCK_SIZE / BK;// A Tile 的高度
    int a_thread_x = tid % A_BLOCK_X; // A Tile 的局部线程ID
    int a_thread_y = tid / A_BLOCK_X; 

    //Tile B = (8,32) 处理(8,128)
    constexpr int B_BLOCK_X = 32;
    constexpr int B_BLOCK_Y = BLOCK_SIZE / B_BLOCK_X;
    int b_thread_x = tid % B_BLOCK_X;
    int b_thread_y = tid / B_BLOCK_X;

    //Tile C = (16,16) 处理(128,128)
    constexpr int C_BLOCK_X = 16;
    constexpr int C_BLOCK_Y = BLOCK_SIZE / C_BLOCK_X;
    int c_thread_x = tid % C_BLOCK_X; 
    int c_thread_y = tid / C_BLOCK_X;

    //每个线程负责Tm×Tn 个输出元素
    constexpr int Tm = BM / C_BLOCK_Y; // 8
    constexpr int Tn = BN / C_BLOCK_X;
    float Ct[Tm][Tn] = {0.0f}; // 寄存器变量

    // K-Loop
    for(int k = 0 ; k < K ; k+= BK){
        // 协作加载 tileA（使用跨步循环覆盖 BM 行）
        #pragma unroll
        for(int i = a_thread_y; i < BM ; i += A_BLOCK_Y){
            /*
            r(全局行坐标) = r0(block起始行坐标) + i(block内行坐标)
            c(全局列坐标) = k(列元素的起始坐标) + a_thread_x(block内列坐标)

            tile A是每次block处理(128,8)个元素，要处理K / BK次，即阅读完整的列元素
            */
            int r = r0 + i , c = k + a_thread_x;
            As[i][a_thread_x] = (r < M && c < K) ? A[r*K + c] : 0.0f;
        }

        // 协作加载 tileB（使用跨步循环覆盖 BN 列）
        #pragma unroll
        for(int j = b_thread_x ; j < BN ; j += B_BLOCK_X){
            /*
            r(全局行坐标) = k(行元素的起始坐标) + b_thread_y(block内行坐标)
            c(全局列坐标) = c0(block起始列坐标) + j(block内列坐标)

            tile B是每次block处理(8,128)个元素，要处理K / BK次，即阅读完整的行元素
            */
            int r = k + b_thread_y  , c = c0 + j;
            Bs[b_thread_y][j] = (r < K && c < N) ? B[r*N + c] : 0.0f;
        }

        __syncthreads();

        // 外积方式计算 As × Bs
        // C[i][j] = As[i][0-BK] *  Bs[0-BK][j]
        // 因此，每次计算都是C[i][j]的一个子结果
        // 之所以将p作为最外层循环，是因为可以提高数据复用
        // C[i][j+1] = As[i][0-BK] *  Bs[0-BK][j+1]，即As[i][0-BK]得到复用
        #pragma unroll
        for(int p = 0; p < BK ; p++){
            for (int i = 0;i < Tm; i++){
                int row = c_thread_y + i * C_BLOCK_Y;
                float a = As[row][p]; // 复用As[i][p]
                for(int j = 0 ; j < Tn; j++){
                    int col = c_thread_x + j * C_BLOCK_X;
                    Ct[i][j] += a * Bs[p][col]; 
                }
            }       
        }

        __syncthreads();
    }

    for (int i = 0; i < Tm; i++)
    {
        int row = r0 + c_thread_y + i * C_BLOCK_Y;
        for(int j = 0 ;j < Tn ;j++){
            int col = c0 + c_thread_x + j * C_BLOCK_X;
            if(row < M && col < N)
                C[row* N + col] = Ct[i][j];
        }
    }
}
```

### 3.5 V1的代价与局限
V1 增加了 Shared Memory 和寄存器使用量，并需要每轮 K Tile 的两次线程同步。

## 4. V2：Thread Tiling + 显式寄存器外积
### 4.1 设计动机
V1 已经实现了每线程多个输出元素，但 A、B 的寄存器复用没有完全显式化。即As[i][0-BK] 和 Bs[0-BK][j] 没有显式地复用。

V2 将每个线程负责的输出元素组织成一个连续的$TM\times TN$ 子块，并分别将 A、B 的当前片段加载到寄存器中。

计算访存比为：每轮 K 迭代中，从 Shared Memory 读取$TM + TN$个float($TM+TN\times 4$Byte),完成$TM \times TN$次FMA，即$2 \times TM \times TN$次运算
$$
    算术强度 = \frac{2 \times TM \times TN}{4 \times (TM + TN) } = \frac{1}{2 \times (\frac{1}{TM} + \frac{1}{TN})}
$$
由均值不等式可知：在$TM+TN$（寄存器占用近似项）固定时，$TM=TN$时计算访存比最大。
### 4.2 线程映射
```C++
/*
(BM / TM) - 线程分成多少行
(BN / TN) - 线程分成多少列
*/
constexpr int THREADS = (BM / TM) * (BN / TN); // 

/*
(tid / (BN / TN)) * TM; —— tid 对应的要处理的行坐标，大小是TM，例如tid 0 ，处理0-7行
(tid % (BN / TN)) * TN; —— tid 对应的要处理的列坐标，大小是TN，例如tid 0 ，处理0-7列
*/
int thread_row = (tid / (BN / TN)) * TM;
int thread_col = (tid % (BN / TN)) * TN;
```

### 4.3 实现代码
```C++
template <int BM, int BN, int BK , int TM, int TN>
__global__ void gemm_V2(
    const float *A, const float *B , float *C,
    int M , int N , int K
){
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // 每个线程在C中负责TM*TN的连续子块
    const int thread_num = (BM / TM) * (BN / TN); // 计算一个block需要多少线程
    int tid = threadIdx.x;
    int thread_row = tid / (BN / TN) * TM ;// 获得线程映射的行索引
    int thread_col = tid % (BN / TN) * TN ; // 获得线程映射的列索引

    // 寄存器存储
    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN]={};

    int by = blockIdx.y , bx = blockIdx.x;
    // 协作加载A、B到Shared Memory
    for(int bk = 0 ; bk < K ; bk += BK){
        for(int idx = tid ; idx < BM * BK ; idx += thread_num){
            int local_row = idx / BK ;// 8
            int local_col = idx % BK ;// 32

            int global_row = by * BM + local_row;
            int global_col = bk + local_col;

            As[local_row][local_col] = 
            (global_row < M && global_col < K) ? A[global_row * K + global_col]:0.0f;
        }
        for(int idx = tid ; idx < BK * BN ; idx += thread_num){
            int local_row = idx / BN ;// 2
            int local_col = idx % BN ;// 128

            int global_row = bk + local_row;
            int global_col = bx * BN + local_col;

            Bs[local_row][local_col] = 
            (global_row < K && global_col < N)? B[global_row * N + global_col]:0.0f;
        }

        __syncthreads(); //产生了数据依赖，执行线程同步

        for(int k = 0; k < BK ; k++){
            for(int i = 0; i < TM ; i++)
                a_frag[i] = As[thread_row + i][k];
            for(int j = 0; j < TN ; j++)
                b_frag[j] = Bs[k][thread_col + j];
            
                // 寄存器上做外积
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++)
                    c_frag[i][j] += a_frag[i] * b_frag[j];
        }

        __syncthreads();
    }
    for(int i = 0 ; i < TM ;i++)
        for(int j = 0; j < TN ; j++){
            int row = by * BM + thread_row + i;
            int col = bx * BN + thread_col + j;

            // 修正3：输出边界检查
            if (row < M && col < N) {
                C[row * N + col] = c_frag[i][j];
        }
    }
}
```

### 4.2 V2 的潜在问题
连续 Thread Tile 使单个线程的输出位置连续，但也使相邻 Lane 在固定的标量 Store 指令中可能访问相隔较远的地址。

这可能导致 Global Memory Store 合并效率下降。

另外，V2 的 Shared Memory 访问映射可能产生 Bank Conflict，显式寄存器片段也可能增加寄存器压力。
