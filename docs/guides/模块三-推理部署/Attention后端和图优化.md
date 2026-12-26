---
title: "Attention后端和图优化"
description: "1. CPU 拖了 GPU 的后腿 在我们利用CPU启动Kernel时，它向 GPU 提交一个 Kernel 执行任务都会产生一定的开销： 包括： Python…"
pubDate: 2026-12-18
category: "inference-optimization"
order: 10
status: done
tags: ["推理部署", "Attention"]
---
## 1. CPU 拖了 GPU 的后腿
在我们利用CPU启动Kernel时，它向 GPU 提交一个 Kernel 执行任务都会产生一定的开销：

包括：
- Python、PyTorch 等框架层面的算子分发。
- Kernel 参数和执行配置的准备。
- CUDA Runtime 与 Driver 的调用及任务提交。

这些开销在Prefill阶段可以忽略不计，因为Prefill阶段，GPU的执行速度远慢于CPU提交kernel请求的速度，CPU 的提交开销大部分被 GPU 的计算过程覆盖了。

![alt text](/images/Prefill%E9%98%B6%E6%AE%B5%EF%BC%9ACPU%E5%BC%80%E9%94%80%E4%B8%8EGPU%E5%BC%80%E9%94%80%E5%AF%B9%E6%AF%94.png)

但是在Decode阶段，CPU 提交任务的速度反而可能跟不上 GPU 执行任务的速度。

假设现在进入小批量 Decode：
- CPU 提交一个 Kernel 仍然需要 5 μs。
- GPU 执行一个短 Kernel 只需要 2 μs。

![alt text](/images/Decode%E9%98%B6%E6%AE%B5%EF%BC%9ACPU%E4%B8%8EGPU%E7%9A%84%E8%AE%A1%E7%AE%97%E5%BC%80%E9%94%80%E5%AF%B9%E6%AF%94.png)

## 2. CUDA Graph 优化
CUDA Graph 是一种将一系列 GPU 操作（如内核启动、内存拷贝）及其依赖关系预先“录制”成一个整体，然后可以一次性、低开销地重复提交给 GPU 执行的技术。

| 瓶颈 | GPU 在做什么 | 典型优化方式 |
| :--- | :--- | :--- |
| Compute Bound | 受计算吞吐能力限制 | Tensor Core、高效 GEMM |
| Memory Bound | 受数据搬运能力限制 | Batching、量化、访存优化 |
| CPU Launch Bound | 等待 CPU 提交任务 | CUDA Graph、算子融合、编译优化 |

## 3. Attention后端
Attention 是 Transformer 里最重、最讲究的算子，它的 Kernel 实现直接决定推理速度。vLLM 的设计哲学是不绑死一种实现，而是提供可插拔的 Attention 后端，根据硬件、模型结构和场景自动或手动选择最优的那一个。

| 🏷️ 后端 | 特点 | 典型适用 |
| :--- | :--- | :--- |
| **FlashAttention** | IO 感知的经典高性能实现，vLLM 按架构选用 FA2（Ampere）、FA3（Hopper）或 FA4（Blackwell） | Ampere、Hopper 上的默认后端 |
| **FlashInfer** | 面向推理优化，KV Cache 处理灵活，支持多种数据类型 | Blackwell 上的默认后端；高吞吐服务、需要灵活 KV 布局 |
| **FlashMLA 等 MLA 后端** | 针对 MLA（Multi-head Latent Attention）优化 | DeepSeek 等采用 MLA 结构的模型 |
| **Triton** | 用 Triton 语言实现，可移植性好 | 非 NVIDIA 硬件或需自定义时的兜底 |

### Attention 后端如何处理混合批次
