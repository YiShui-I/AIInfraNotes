---
title: "经典算子实现—Softmax与算子融合"
description: "经典算子实现——Softmax与算子融合 1. Softmax数学基础 对于一个输入向量$x$，Softmax定义为： $$ softmax(x) = \\fra…"
pubDate: 2026-11-12
category: "cuda-optimization"
order: 70
status: done
tags: ["CUDA", "Softmax"]
---
# 经典算子实现——Softmax与算子融合
## 1. Softmax数学基础
对于一个输入向量$x$，Softmax定义为：
$$
softmax(x) = \frac{e^{x_i}}{\sum_{j=1}^{n}e^{x_j}} \\
$$
输出满足：
- 所有元素非负。
- 所有元素之和等于 1。
- 输入值越大，通常对应越大的输出权重。

对于二维输入 X[M][N]，通常沿最后一个维度进行行Softmax，即每行独立执行。
$$
softmax(X) = softmax([x_1, x_2, ..., x_n])
$$

但是在计算机当中，由于浮点数的位数限制，计算$e^{x_i}$时可能会发生上溢或者下溢。例如在FP32中，$e^{1000}$会发生上溢，$e^{-1000}$会发生下溢。

## 2. Safe Softmax
Safe softmax的解决方法是：减去整行的最大值，即做一个平移。
$$
m = \max(x_i)
$$
$$
softmax(x) = \frac{e^{x_i-m}}{\sum_{j=1}^{n}e^{x_j-m}}
$$

这种方法的优点：
- 减去最大值后，指数的自变量均不大于 0，避免指数上溢
- 保证了最大概率的值softmax后为1
- 但是原先的最小值会有更大概率出现下溢，但对于softmax表示的概率来说，将小概率近似为0是合理的

## 3. Safe Softmax 的优化过程
### 3.1 V0：单线程处理一行
#### 整体思路：
线程映射：
```c++
int row = blockIdx.x * blockDim.x + threadIdx.x;
```
一个线程负责 X[row][0:N] 的全部计算。
执行流程：
1. 遍历整行求最大值 m。
2. 再次遍历求指数和 d。
3. 第三次遍历进行归一化。

主要问题：
- 同一行内部没有线程级并行。
- 同一 Warp 的线程处理不同行，访存地址相距 N 个 float，合并访存效率差。
- 在求最大值m和求指数和d时,没有做数据复用，导致重复读取。
- 当 Grid 中 Block 较少时，SM 也可能无法充分利用。
#### 代码实现
```C++
// V0: 朴素实现，一个线程处理一行
__global__ void softmax_v0(float* input, float* output, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float* x = input  + row * N;
    float* y = output + row * N;

    // Pass 1: 求最大值
    float max_val = -INFINITY;
    for (int i = 0; i < N; i++) {
        max_val = fmaxf(max_val, x[i]);
    }

    // Pass 2: 指数求和
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += expf(x[i] - max_val);
    }

    // Pass 3: 归一化
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < N; i++) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

```
### 3.2 V1:一个block处理一行
#### 整体思路：
线程映射：
```c++
int row = blockIdx.x;
int tid = threadIdx.x;

for (int col = tid; col < N; col += blockDim.x) {
    // 处理该行的部分元素
}
```
以 N=4096、Block Size=256 为例，每个线程处理 16 个元素。

不同线程先计算自己的**local_max**，再通过**Shared Memory**树形归约求出全局最大值。

Sum Reduction 使用相同方法。

**核心优化**：
- 将一行计算分配给多个线程。
- 同一 Warp 的相邻 Lane 访问连续元素，实现合并访存。
- 用并行归约替代长时间的串行循环。

**新增代价**： Shared Memory 操作和多次 __syncthreads()。
#### 代码实现
```C++
// V1: 一个 Block 处理一行，Block 内并行规约
__global__ void softmax_v1(float* input, float* output, int M, int N) {
    extern __shared__ float smem[];  // 用于规约

    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    // Pass 1: 并行求最大值
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, x[i]);
    }
    smem[tid] = max_val;
    __syncthreads();

    // Shared Memory 规约求全局最大值
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    max_val = smem[0];
    __syncthreads();

    // Pass 2: 并行求指数和
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += expf(x[i] - max_val);
    }
    smem[tid] = sum;
    __syncthreads();

    // Shared Memory 规约求总和
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    sum = smem[0];
    __syncthreads();

    // Pass 3: 归一化写出
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

```
### 3.3 V2：Warp Shuffle 两级归约
#### 整体思路：
传统 Block Reduction 需要多个 Shared Memory 读写与同步阶段。

V2 将归约拆为：
1. Warp 内：使用 __shfl_down_sync() 归约。
2. Warp 间：各 Warp 的 Lane 0 将结果写入 Shared Memory。
3. Warp 0：读取各 Warp 的结果，作为最终规约的执行warp，完成最终归约。

将最终值广播给整个 Block。

Warp 内典型归约：

for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}

主要收益： 减少 Warp 内归约对 Shared Memory 和 Block 屏障的依赖。
#### 代码实现
```C++
// V2: Warp Shuffle 两级归约
// Warp 内规约：Max
__device__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp 内规约：Sum
__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 两级规约：Block 内 Max
__device__ float blockReduceMaxShuffle(float val) {
    __shared__ float warp_max[32];

    int lane = threadIdx.x % 32;
    int wid  = threadIdx.x / 32;

    val = warpReduceMax(val);

    if (lane == 0) warp_max[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (lane < num_warps) ? warp_max[lane] : -INFINITY;
    if (wid == 0) val = warpReduceMax(val);

    // 广播结果给所有线程
    __shared__ float block_result;
    if (threadIdx.x == 0) block_result = val;
    __syncthreads();
    return block_result;
}

// 两级规约：Block 内 Sum
__device__ float blockReduceSumShuffle(float val) {
    __shared__ float warp_sum[32];

    int lane = threadIdx.x % 32;
    int wid  = threadIdx.x / 32;

    val = warpReduceSum(val);

    if (lane == 0) warp_sum[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (lane < num_warps) ? warp_sum[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);

    __shared__ float block_result;
    if (threadIdx.x == 0) block_result = val;
    __syncthreads();
    return block_result;
}

// V2: Warp Shuffle 两级规约
__global__ void softmax_v2(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    // Pass 1: 求行最大值
    float local_max = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    float max_val = blockReduceMaxShuffle(local_max);

    // Pass 2: 求指数和
    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        local_sum += expf(x[i] - max_val);
    }
    float sum = blockReduceSumShuffle(local_sum);

    // Pass 3: 归一化
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

```

### 与V2的对比
| 对比维度 | Shared Memory 规约 | Warp Shuffle 规约 |
| :--- | :--- | :--- |
| 数据路径 | 寄存器 → SMEM → 寄存器 | 寄存器 → 寄存器 |
| Bank Conflict | 可能存在 | 不存在 |
| 同步开销 | 每轮需要 `__syncthreads()` | Warp 内天然同步 |
| 延迟 | ~20 - 30 cycles | ~5 cycles |

### V3：float4 向量化访存
#### 整体思路：
将一行数据分成 4 份，每个线程处理 4 个元素。
原始标量读取：
```C++
float x = input[i];
```
改成向量加载：
```C++
float4 v = reinterpret_cast<const float4*>(input)[i];
```
一次读取 4 个连续的 float，即 16 Bytes。

它优化的是**每线程每条访存指令的数据宽度**，而 Coalesced Access 优化的是**同一个 Warp 内各线程的地址组合**。

使用时需要保证：
- float4 地址满足 16 Bytes 对齐。
- 访问的四个元素全部有效。
- 行起始地址满足对齐要求。
- 对不满足条件的尾部元素使用安全的标量路径。

float4 不会自动减少算法需要的数据量，主要减少加载指令和循环管理开销，**对于数据尾部不满足4 个连续的 float，要进行额外的处理。**
#### 代码实现
```C++
// V3: float4 向量化加载
__global__ void softmax_v3(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    // 向量化指针
    float4* x4 = reinterpret_cast<float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    int N4 = N / 4;  // float4 元素数

    // Pass 1: 向量化求最大值
    float local_max = -INFINITY;
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(data.x, data.y),
                                            fmaxf(data.z, data.w)));
    }
    // 处理尾部元素（N 不是 4 的倍数时）
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    float max_val = blockReduceMaxShuffle(local_max);

    // Pass 2: 向量化求指数和
    float local_sum = 0.0f;
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        local_sum += expf(data.x - max_val) + expf(data.y - max_val)
                   + expf(data.z - max_val) + expf(data.w - max_val);
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        local_sum += expf(x[i] - max_val);
    }
    float sum = blockReduceSumShuffle(local_sum);

    // Pass 3: 向量化归一化
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        float4 result;
        result.x = expf(data.x - max_val) * inv_sum;
        result.y = expf(data.y - max_val) * inv_sum;
        result.z = expf(data.z - max_val) * inv_sum;
        result.w = expf(data.w - max_val) * inv_sum;
        y4[i] = result;
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

```
#### 与V2的性能对比
每个线程的循环次数从 $N/blockDim$ 降到$ N/(4×blockDim)$，减少了 4 倍的循环迭代开销和指令调度次数。同时 float4 加载能更好地隐藏内存延迟。

### V4：两遍扫描与中间结果缓存
#### 整体思路
Safe Softmax 原本需要三次输入读取：
```text
Max → Exp Sum → Normalize
```
该版本在已知最大值后，将第二遍计算出的指数值$e^(x_i - max)$暂存到 Shared Memory，再进行 Sum Reduction 和归一化写回。

这样避免第三次从 Global Memory 读取原始输入。

主要代价：
- 需要 O(N) 的 Shared Memory 缓存空间。
- N 增大时，Shared Memory 容量和 Occupancy 可能成为限制。

注意：Safe Softmax V4 使用 Shared Memory 保存指数中间值；它与 Online Softmax 的在线递推算法不是同一种优化。

#### 代码实现
```C++
// V4: 两遍 Kernel（Pass 1 求 max，Pass 2 融合 exp-sum + normalize）
// 需要额外 Shared Memory 暂存 exp 值
__global__ void softmax_v4(float* input, float* output, int M, int N) {
    extern __shared__ float smem[];  // 大小 = N（暂存 exp 值）

    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    float4* x4 = reinterpret_cast<float4*>(x);
    int N4 = N / 4;

    // Pass 1: 求行最大值（向量化 + Warp Shuffle）
    float local_max = -INFINITY;
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(data.x, data.y),
                                            fmaxf(data.z, data.w)));
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    float max_val = blockReduceMaxShuffle(local_max);

    // Pass 2: 计算 exp 并暂存，同时累加求 sum
    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float exp_val = expf(x[i] - max_val);
        smem[i] = exp_val;  // 暂存到 Shared Memory
        local_sum += exp_val;
    }
    float sum = blockReduceSumShuffle(local_sum);

    // 直接从 Shared Memory 读取 exp 值并归一化写出
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = smem[i] * inv_sum;
    }
}
```

## 4. Online Softmax
### 朴素Softmax的缺陷
在朴素Softmax的计算过程中，需要进行三次内存访问：
1. 计算最大值：$m = max(x_j)$
2. 计算指数和:d = $\sum_j e^{x_j - m}$
3. 归一化:$y_j = \frac{e^{x_j - m}}{d}$

这三遍各读一次输入数据，总内存读取量为3N。对于 Memory-Bound 的操作来说，减少一遍扫描就相当于性能提升 33%。问题是：第 2 遍（求 sum）必须知道第 1 遍的结果（max），看似没法合并。

Online Softmax发现：max和sum可以在一遍扫描中维护，只需要在出现新max值时，对sum的结果进行修正。即$e^(x_i - m_{old})$变成$e^{x_i - m_{new}}$，总和只需要乘上一个$\frac{m_{old}}{m_{new}}$的因子。

### Online Softmax
#### 递推关系推导
设已经处理了前$k$个元素，当前维护的状态为：
- $m_k = {x_0,x_1,x_2,...,x_{k-1}$（前k个元素的最大值）
- $d_k = \sum{k-1}{j=0}e^{x_j - m_k}$（的指数和）

当处理第$k + 1$个元素$x_k$时：

步骤1：更新最大值
$$
m_{k+1} = max(m_k,x_k)
$$
步骤2：修正指数和并加入新元素
$$
d_{k+1} = d_k \times e^{m_k - m_{k+1}} + e^{x_k - m_{k+1}}
$$
从三遍降到两遍：第 1 遍同时得到 m 和 d，第 2 遍完成归一化。内存读取次数从 3N 降到 2N，理论性能提升 33%。

#### 数值稳定性保证
Online Softmax 的数值稳定性和 Safe Softmax 完全一致：
- m始终是元素的最大值，所有指数参数$x_j - m <=0$，不会溢出
- 修正因子$e^{m_k - m_{k+1} ≤ 1}$，不会上溢
- 最终d和Safe Softmax的三遍结果在数学上等价

### V0：单线程 Online Softmax
####

#### 代码实现
```C++
// V0: 单线程 Online Softmax（一个线程处理一行）
__global__ void online_softmax_v0(float* input, float* output, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float* x = input  + row * N;
    float* y = output + row * N;

    // 第 1 遍：Online 同时计算 max 和 sum
    float m = -INFINITY;
    float d = 0.0f;

    for (int i = 0; i < N; i++) {
        float xi = x[i];
        float m_new = fmaxf(m, xi);
        d = d * expf(m - m_new) + expf(xi - m_new);
        m = m_new;
    }

    // 第 2 遍：归一化
    float inv_d = 1.0f / d;
    for (int i = 0; i < N; i++) {
        y[i] = expf(x[i] - m) * inv_d;
    }
}

```
### V1:Block 级并行 + Warp Shuffle 合并规约
#### 整体思路
Online Softmax 的递推是串行的——每一步的(m,d) 依赖上一步。如何并行化？

局部和的关键洞察：**可以先让每个线程独立处理一部分元素，各自维护局部的$(m_{local} , d_{local})$，最后再将这些局部结果合并。**

两个局部结果的$(m_1 , d_1)$和$(m_2 , d_2)$的合并公式：
$$
    m_{merged} = max(m_1 , m_2)\\
    d = d_1 \times e^(m_1 - m_{merged}) + d_2 \times e^(m_2 - m_{merged})
$$
这个合并操作满足**结合律（可以用树形规约）**，因此可以高效并行化。

##### 用 Warp Shuffle 实现合并规约
参考上一篇 Safe Softmax 的优化经验，规约最好直接做在寄存器层面：Warp Shuffle 延迟低、无 Bank Conflict、Warp 内天然同步，比 Shared Memory 规约更高效。

与普通 Reduce 的区别在于：Online Softmax 的规约不是简单的 max 或 sum，而是同时合并 (m, d) 两个值。好在 __shfl_down_sync 可以分别传输这两个值，每轮结束后用上面的合并公式更新即可。整体结构沿用”Warp 内 Shuffle + Warp 间 Shared Memory”的两级规约。

#### 代码实现
```C++
__device__ __forceinline__
void mergeOnline(float& m, float& d, float m2, float d2) {

    // 第二个状态为空
    if (d2 == 0.0f) return;

    // 第一个状态为空
    if (d == 0.0f) {
        m = m2;
        d = d2;
        return;
    }

    // 两个状态都非空
    float m_new = fmaxf(m, m2);

    d = d * expf(m - m_new)
      + d2 * expf(m2 - m_new);

    m = m_new;
}

// 固定使用完整的 32-lane Warp 规约
__device__ __forceinline__
void warpReduceOnlineSafe(float& m, float& d) {

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {

        float m2 = __shfl_down_sync(0xffffffffu, m, offset);
        float d2 = __shfl_down_sync(0xffffffffu, d, offset);

        mergeOnline(m, d, m2, d2);
    }
}

// 一个 Block 处理一行
// 要求：N > 0，blockDim.x 为 32 的整数倍
// 支持有限输入与 -INFINITY 掩码
__global__ void online_softmax_v1_fixed(
    const float* input,
    float* output,
    int M,
    int N
) {
    constexpr int WARP_SIZE = 32;

    int row  = blockIdx.x;
    int tid  = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int wid  = tid / WARP_SIZE;

    if (row >= M) return;

    int num_warps = blockDim.x / WARP_SIZE;

    const float* x = input + row * N;
    float* y = output + row * N;

    // 1. 每线程计算局部 Online 状态
    float local_m = -INFINITY;
    float local_d = 0.0f;

    for (int i = tid; i < N; i += blockDim.x) {
        float xi = x[i];

        // -INFINITY 不贡献概率质量
        if (xi == -INFINITY) continue;

        mergeOnline(local_m, local_d, xi, 1.0f);
    }

    // 2. 第一级：Warp 内规约
    warpReduceOnlineSafe(local_m, local_d);

    // 3. 每个 Warp 的 Lane 0 写入 Shared Memory
    __shared__ float warp_m[32];
    __shared__ float warp_d[32];

    if (lane == 0) {
        warp_m[wid] = local_m;
        warp_d[wid] = local_d;
    }

    __syncthreads();

    // 4. 第二级：Warp 0 合并所有 Warp
    if (wid == 0) {

        // 不存在的 Warp 初始化为空状态
        local_m = (lane < num_warps)
                ? warp_m[lane] : -INFINITY;

        local_d = (lane < num_warps)
                ? warp_d[lane] : 0.0f;

        // 始终用 32 Lane 规约
        warpReduceOnlineSafe(local_m, local_d);
    }

    // 5. 广播最终结果
    __shared__ float final_m;
    __shared__ float final_d;

    if (tid == 0) {
        final_m = local_m;
        final_d = local_d;
    }

    __syncthreads();

    // 整行都是 -INFINITY：Softmax 未定义
    if (final_d == 0.0f) {
        for (int i = tid; i < N; i += blockDim.x) {
            y[i] = NAN;
        }
        return;
    }

    // 6. 第二遍：归一化
    float inv_sum = 1.0f / final_d;

    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - final_m) * inv_sum;
    }
}

```
代码实现中，增加了在第二级 Warp 规约中控制 offset 的边界值，当 lane > num_warps 时 local_m = -INFINITY，假设 num_warps = 8，当 offset = 16 时，thread 9 获取到 thread 25 的 m2 = -INFINITY，此时 thread 9 中的 m = -INFINITY，故而有 m_new = -INFINITY，m - m_new = -INFINITY - (-INFINITY) = NaN，expf(NaN) = NaN，最终导致 sum 变成 Nan，使得最终计算的结果为 NaN。因此需要在规约时加安全处理空状态，但是不保证性能。



### V2:向量化加载float 4
#### 整体思路
和 Safe Softmax 的优化路径一致，使用 float4 向量化加载减少指令数。Online 递推阶段，每次加载 4 个元素，逐个更新 (m,d) 状态。

#### 代码实现
```C++
// V2: float4 向量化加载 + Online Softmax
__global__ void online_softmax_v2(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    float* x = input  + row * N;
    float* y = output + row * N;

    float4* x4 = reinterpret_cast<float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    int N4 = N / 4;

    // 第 1 遍：向量化 Online 递推
    float local_m = -INFINITY;
    float local_d = 0.0f;

    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];

        // 对 4 个元素依次更新 (m, d)
        float vals[4] = {data.x, data.y, data.z, data.w};
        for (int k = 0; k < 4; k++) {
            float m_new = fmaxf(local_m, vals[k]);
            local_d = local_d * expf(local_m - m_new) + expf(vals[k] - m_new);
            local_m = m_new;
        }
    }
    // 尾部处理
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        float xi = x[i];
        float m_new = fmaxf(local_m, xi);
        local_d = local_d * expf(local_m - m_new) + expf(xi - m_new);
        local_m = m_new;
    }

    // 两级 Warp Shuffle 合并（与 V1 相同）
    warpReduceOnline(local_m, local_d);

    __shared__ float warp_m[32];
    __shared__ float warp_d[32];
    if (lane == 0) {
        warp_m[wid] = local_m;
        warp_d[wid] = local_d;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        local_m = (lane < num_warps) ? warp_m[lane] : -INFINITY;
        local_d = (lane < num_warps) ? warp_d[lane] : 0.0f;
        warpReduceOnline(local_m, local_d);
    }

    __shared__ float final_m, final_d;
    if (tid == 0) {
        final_m = local_m;
        final_d = local_d;
    }
    __syncthreads();

    float row_max = final_m;
    float inv_sum = 1.0f / final_d;

    // 第 2 遍：向量化归一化
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        float4 result;
        result.x = expf(data.x - row_max) * inv_sum;
        result.y = expf(data.y - row_max) * inv_sum;
        result.z = expf(data.z - row_max) * inv_sum;
        result.w = expf(data.w - row_max) * inv_sum;
        y4[i] = result;
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - row_max) * inv_sum;
    }
}
```

### V3：寄存器缓存消除第二遍读取
#### 基本思想
由于Online Softmax进行了二次的扫描，每次扫描仍然都需要进行访问共享内存；如果说每行元素不多，每个线程需要处理的元素数量有限，可以将第 1 遍读入的数据暂存在寄存器中，第 2 遍直接从寄存器取值做归一化，避免第二次全局内存读取。

这就是真正的一遍（One-Pass）Softmax——全局内存只读一次、写一次。

#### 代码实现
```C++
// V3: 寄存器缓存实现 One-Pass Softmax
// 适用于 N / blockDim.x 较小的场景（每线程处理元素数不超过 MAX_ELEMS）
#define MAX_ELEMS_PER_THREAD 32

__global__ void online_softmax_v3(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    float* x = input  + row * N;
    float* y = output + row * N;

    // 寄存器数组缓存输入数据
    float reg_cache[MAX_ELEMS_PER_THREAD];

    // 第 1 遍（也是唯一一遍全局读取）：读数据 + Online 递推
    float local_m = -INFINITY;
    float local_d = 0.0f;
    int count = 0;

    for (int i = tid; i < N; i += blockDim.x) {
        float xi = x[i];
        reg_cache[count] = xi;  // 缓存到寄存器
        count++;

        float m_new = fmaxf(local_m, xi);
        local_d = local_d * expf(local_m - m_new) + expf(xi - m_new);
        local_m = m_new;
    }

    // 两级 Warp Shuffle 合并
    warpReduceOnline(local_m, local_d);

    __shared__ float warp_m[32];
    __shared__ float warp_d[32];
    if (lane == 0) {
        warp_m[wid] = local_m;
        warp_d[wid] = local_d;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        local_m = (lane < num_warps) ? warp_m[lane] : -INFINITY;
        local_d = (lane < num_warps) ? warp_d[lane] : 0.0f;
        warpReduceOnline(local_m, local_d);
    }

    __shared__ float final_m, final_d;
    if (tid == 0) {
        final_m = local_m;
        final_d = local_d;
    }
    __syncthreads();

    float row_max = final_m;
    float inv_sum = 1.0f / final_d;

    // 从寄存器缓存中读取数据并写出（无需再读全局内存）
    int idx = 0;
    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = expf(reg_cache[idx] - row_max) * inv_sum;
        idx++;
    }
}
```
#### 潜在缺陷
这个方案的核心限制是寄存器容量。每个线程使用`MAX_ELEMS_PER_THREAD`个float寄存器来缓存数据。

A100 每个 SM 有 65536 个 32 位寄存器，每线程 255 个寄存器上限。当 MAX_ELEMS_PER_THREAD 过大时，寄存器溢出到 Local Memory（本质是全局内存），反而变慢。

### V4：多行并行 + Grid Stride
#### 基本思想
之前的版本中，用每一个block处理一行，在$M$特别大的情况下，会启动同等数量的block，从而带来Grid调度开销线性增加，且每个 Block 只跑一行就退出，Block 内的 Shared Memory 缓冲、寄存器状态都无法跨行复用。

解决方案是用 Grid Stride 让固定数量的 Block（通常按 SM 数的若干倍设置）循环覆盖所有行，并继续叠加前面的所有优化（向量化加载 + Warp Shuffle 合并规约）。V4 在算法层面与 V2 完全相同（两遍扫描），区别只在于 Block 与行的映射关系——V2 是 1:1，V4 是 1:多。

#### 代码实现
```C++
// V4: Grid Stride 多行处理 + 所有优化集成
__global__ void online_softmax_v4(float* input, float* output, int M, int N) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    // Grid Stride 遍历所有行
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        float* x = input  + row * N;
        float* y = output + row * N;

        float4* x4 = reinterpret_cast<float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        int N4 = N / 4;

        // 第 1 遍：向量化 Online 递推
        float local_m = -INFINITY;
        float local_d = 0.0f;

        for (int i = tid; i < N4; i += blockDim.x) {
            float4 data = x4[i];
            float vals[4] = {data.x, data.y, data.z, data.w};
            for (int k = 0; k < 4; k++) {
                float m_new = fmaxf(local_m, vals[k]);
                local_d = local_d * expf(local_m - m_new) + expf(vals[k] - m_new);
                local_m = m_new;
            }
        }
        for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
            float xi = x[i];
            float m_new = fmaxf(local_m, xi);
            local_d = local_d * expf(local_m - m_new) + expf(xi - m_new);
            local_m = m_new;
        }

        // 两级 Warp Shuffle 合并
        warpReduceOnline(local_m, local_d);

        __shared__ float warp_m[32];
        __shared__ float warp_d[32];
        if (lane == 0) {
            warp_m[wid] = local_m;
            warp_d[wid] = local_d;
        }
        __syncthreads();

        int num_warps = blockDim.x / 32;
        if (wid == 0) {
            local_m = (lane < num_warps) ? warp_m[lane] : -INFINITY;
            local_d = (lane < num_warps) ? warp_d[lane] : 0.0f;
            warpReduceOnline(local_m, local_d);
        }

        __shared__ float final_m, final_d;
        if (tid == 0) {
            final_m = local_m;
            final_d = local_d;
        }
        __syncthreads();

        float row_max = final_m;
        float inv_sum = 1.0f / final_d;

        // 第 2 遍：向量化归一化
        for (int i = tid; i < N4; i += blockDim.x) {
            float4 data = x4[i];
            float4 result;
            result.x = expf(data.x - row_max) * inv_sum;
            result.y = expf(data.y - row_max) * inv_sum;
            result.z = expf(data.z - row_max) * inv_sum;
            result.w = expf(data.w - row_max) * inv_sum;
            y4[i] = result;
        }
        for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
            y[i] = expf(x[i] - row_max) * inv_sum;
        }

        __syncthreads();  // 确保 Shared Memory 在下一行之前被重置
    }
}
```
#### 方法优势
当$M$很大时,Grid Stride 让 Block 循环处理多行，好处是：
- 固定Grid大小，避免过大的 Grid 调度开销
- Grid-Stride 允许同一个 Block 连续处理多个任务，使线程、寄存器和 Shared Memory 存储空间在 Block 生命周期内被反复使用，可能减少 Block 调度开销。
