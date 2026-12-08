# vLLM 架构与推理技术全面分析

> 代码基线：vLLM 0.32.x 源码树（与 [vLLM KVCache 与 PagedAttention 源码剖析](./vLLM_KVCache与PagedAttention源码剖析.md) 同一基线）。文中 `path:line` 的行号对应那一版本；本仓库 `examples/vllm_kv_cache/upstream/` 捆绑的是 vLLM v0.11.0，行号会不同，按符号名搜索即可。

## 目录
1. [系统架构概览](#系统架构概览)
2. [核心组件详解](#核心组件详解)
3. [推理技术深度解析](#推理技术深度解析)
4. [数据流与执行流程](#数据流与执行流程)
5. [性能优化技术](#性能优化技术)

---

## 系统架构概览

### 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        客户端层 (Client Layer)                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  OpenAI API  │  │  HTTP Client │  │  Python SDK  │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
└─────────┼─────────────────┼─────────────────┼─────────────────┘
           │                 │                 │
           └─────────────────┼─────────────────┘
                             │
┌────────────────────────────┼────────────────────────────────────┐
│                    API 服务层 (API Server Layer)                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │         AsyncLLMEngine / LLMEngine                        │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  InputProcessor  │  OutputProcessor                │  │  │
│  │  │  - Tokenization  │  - Detokenization                │  │  │
│  │  │  - Batching      │  - Streaming                     │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────┬───────────────────────────────┘  │
└─────────────────────────────┼───────────────────────────────────┘
                              │
┌─────────────────────────────┼───────────────────────────────────┐
│                   引擎核心层 (Engine Core Layer)                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    EngineCore                             │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  Scheduler (调度器)                                 │  │  │
│  │  │  - FCFS / Priority Policy                           │  │  │
│  │  │  - Continuous Batching                              │  │  │
│  │  │  - Chunked Prefill                                  │  │  │
│  │  │  - Preemption (抢占)                                │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  KVCacheManager (KV缓存管理器)                      │  │  │
│  │  │  - PagedAttention                                  │  │  │
│  │  │  - Prefix Caching                                  │  │  │
│  │  │  - Block Allocation/Eviction                       │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  ModelExecutor (模型执行器)                           │  │  │
│  │  │  - GPUModelRunner                                  │  │  │
│  │  │  - InputBatch Preparation                          │  │  │
│  │  │  - CUDA Graph Capture                              │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────┬───────────────────────────────┘  │
└─────────────────────────────┼───────────────────────────────────┘
                              │
┌─────────────────────────────┼───────────────────────────────────┐
│                   工作节点层 (Worker Layer)                      │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Worker (每个GPU一个进程)                                  │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  ModelRunner                                       │  │  │
│  │  │  ┌──────────────────────────────────────────────┐ │  │  │
│  │  │  │  Model (torch.nn.Module)                     │ │  │  │
│  │  │  │  - Transformer Layers                        │ │  │  │
│  │  │  │  - Attention Layers                          │ │  │  │
│  │  │  │  - Quantized Weights                         │ │  │  │
│  │  │  └──────────────────────────────────────────────┘ │  │  │
│  │  │  ┌──────────────────────────────────────────────┐ │  │  │
│  │  │  │  Attention Backend                           │ │  │  │
│  │  │  │  - FlashAttention                            │ │  │  │
│  │  │  │  - PagedAttention Kernel                     │ │  │  │
│  │  │  │  - FlashInfer                                │ │  │  │
│  │  │  └──────────────────────────────────────────────┘ │  │  │
│  │  │  ┌──────────────────────────────────────────────┐ │  │  │
│  │  │  │  Sampler (采样器)                             │ │  │  │
│  │  │  │  - Top-k/Top-p                               │ │  │  │
│  │  │  │  - Temperature Sampling                      │ │  │  │
│  │  │  │  - Speculative Decoding                      │ │  │  │
│  │  │  └──────────────────────────────────────────────┘ │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────┼───────────────────────────────────┐
│                   存储层 (Storage Layer)                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  GPU Memory                                               │  │
│  │  - Model Weights (量化/分片)                              │  │
│  │  - KV Cache Blocks (分页管理)                             │  │
│  │  - Activation Buffers                                    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 分布式架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    分布式执行架构                                 │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Node 1      │  │  Node 2      │  │  Node N      │          │
│  │              │  │              │  │              │          │
│  │ ┌──────────┐ │  │ ┌──────────┐ │  │ ┌──────────┐ │          │
│  │ │Worker 0-3│ │  │ │Worker 4-7│ │  │ │Worker N  │ │          │
│  │ │TP=4      │ │  │ │TP=4      │ │  │ │TP=4      │ │          │
│  │ └──────────┘ │  │ └──────────┘ │  │ └──────────┘ │          │
│  │              │  │              │  │              │          │
│  │ Pipeline     │  │ Pipeline     │  │ Pipeline     │          │
│  │ Stage 0      │  │ Stage 1      │  │ Stage N      │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                  │
│         └─────────────────┼─────────────────┘                  │
│                           │                                     │
│                    NCCL / Ray Communication                     │
└─────────────────────────────────────────────────────────────────┘

并行策略:
- Tensor Parallelism (TP): 模型权重在GPU间分片
- Pipeline Parallelism (PP): 模型层在节点间分片
- Data Parallelism (DP): 不同请求在不同GPU组处理
- Expert Parallelism (EP): MoE模型的专家分片
```

---

## 核心组件详解

### 1. LLMEngine / AsyncLLMEngine

**职责：**
- 接收客户端请求
- 协调输入处理、调度、模型执行、输出处理
- 管理请求生命周期

**关键特性：**
- **LLMEngine**: 同步接口，用于离线推理
- **AsyncLLMEngine**: 异步接口，用于在线服务，支持流式输出

**代码位置：**
- `vllm/engine/llm_engine.py`
- `vllm/engine/async_llm_engine.py`
- `vllm/v1/engine/llm_engine.py`

### 2. EngineCore

**职责：**
- 核心执行循环
- 协调调度器和模型执行器
- 管理请求状态转换

**执行流程：**
```
1. Scheduler.schedule() → 选择要处理的请求
2. ModelExecutor.execute_model() → 执行模型前向传播
3. Scheduler.update_from_output() → 更新请求状态
4. 返回输出给上层
```

**代码位置：**
- `vllm/v1/engine/core.py`

### 3. Scheduler (调度器)

**职责：**
- 决定每个迭代步骤处理哪些请求
- 管理请求队列（等待、运行、完成）
- 实现连续批处理（Continuous Batching）

**调度策略：**
- **FCFS (First Come First Served)**: 先来先服务
- **Priority**: 基于优先级的调度

**关键算法：**
```python
# 伪代码：调度算法
def schedule():
    token_budget = max_num_batched_tokens
    
    # 1. 优先调度运行中的请求（decode阶段）
    for request in running_requests:
        if token_budget > 0:
            schedule_tokens = min(1, token_budget)  # decode每次1个token
            token_budget -= schedule_tokens
    
    # 2. 调度新的请求（prefill阶段）
    for request in waiting_requests:
        if token_budget > 0:
            # 如果prefill太长，进行chunked prefill
            if request.prompt_len > token_budget:
                chunk_size = token_budget
            else:
                chunk_size = request.prompt_len
            token_budget -= chunk_size
    
    # 3. 如果内存不足，进行抢占（preemption）
    if need_memory:
        preempt_low_priority_requests()
```

**代码位置：**
- `vllm/v1/core/sched/scheduler.py`

### 4. KVCacheManager (KV缓存管理器)

**职责：**
- 管理KV缓存的分配和释放
- 实现PagedAttention的内存管理
- 支持前缀缓存（Prefix Caching）

**核心数据结构：**
```python
# Block: KV缓存的基本单位
class KVCacheBlock:
    block_id: int           # 块ID
    block_size: int         # 块大小（通常16个token）
    ref_count: int          # 引用计数
    hash_value: int         # 用于前缀缓存的哈希值
    tokens: List[int]       # 存储的token IDs
```

**内存布局：**
```
KV Cache Memory Pool:
┌─────────────────────────────────────────┐
│ Block 0 │ Block 1 │ Block 2 │ ...      │
│ 16 tok  │ 16 tok  │ 16 tok  │          │
└─────────────────────────────────────────┘

每个请求的Block Table:
Request A: [Block 0, Block 1, Block 3]
Request B: [Block 2, Block 4, Block 5]
```

**代码位置：**
- `vllm/v1/core/kv_cache_manager.py`

### 5. ModelRunner (模型运行器)

**职责：**
- 准备输入批次（InputBatch）
- 执行模型前向传播
- 处理采样和输出生成
- 管理CUDA Graph

**关键步骤：**
```python
def execute_model(scheduler_output):
    # 1. 准备输入批次
    input_batch = prepare_input_batch(scheduler_output)
    
    # 2. 构建注意力元数据
    attn_metadata = build_attention_metadata(input_batch)
    
    # 3. 执行模型
    with set_forward_context(attn_metadata):
        hidden_states = model(input_batch.token_ids)
        logits = model.lm_head(hidden_states)
    
    # 4. 采样
    sampled_tokens = sampler(logits, sampling_params)
    
    return ModelRunnerOutput(sampled_tokens, logits)
```

**代码位置：**
- `vllm/v1/worker/gpu/model_runner.py`

---

## 推理技术深度解析

### 1. PagedAttention (分页注意力)

**问题：**
传统KV缓存管理方式导致内存碎片化，无法高效处理变长序列。

**解决方案：**
将KV缓存分成固定大小的块（blocks），每个块存储固定数量的token（通常16个）。通过块表（block table）将逻辑序列映射到物理块。

**优势：**
- **零内存碎片**：块可以动态分配和释放
- **高效批处理**：不同长度的序列可以高效批处理
- **更好的内存利用率**：相比传统方法，内存利用率提升2-4倍

**实现细节：**
```cuda
// CUDA Kernel: paged_attention_v1
__global__ void paged_attention_kernel(
    float* output,              // [num_seqs, num_heads, head_size]
    const float* query,         // [num_seqs, num_heads, head_size]
    const float* key_cache,     // [num_blocks, num_heads, head_size/x, block_size, x]
    const float* value_cache,   // [num_blocks, num_heads, head_size, block_size]
    const int* block_tables,    // [num_seqs, max_num_blocks_per_seq]
    const int* seq_lens,        // [num_seqs]
    int block_size,
    float scale
) {
    // 每个线程处理一个query
    int seq_idx = blockIdx.y;
    int head_idx = blockIdx.x;
    
    // 从block_table获取该序列的块列表
    int* blocks = block_tables + seq_idx * max_num_blocks;
    
    // 遍历所有块，计算attention
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        int block_id = blocks[block_idx];
        // 从key_cache和value_cache读取数据
        // 计算attention scores
    }
}
```

**代码位置：**
- `csrc/attention/paged_attention_v1.cu`
- `csrc/attention/paged_attention_v2.cu`
- `vllm/attention/ops/paged_attn.py`

### 2. Continuous Batching (连续批处理)

**问题：**
静态批处理需要等待所有请求完成才能处理新请求，导致GPU利用率低。

**解决方案：**
在每个迭代步骤中，动态添加新请求到批次，移除完成的请求，实现连续批处理。

**工作流程：**
```
迭代 1:
Batch: [Req1(prefill), Req2(prefill)]
       ↓
迭代 2:
Batch: [Req1(decode), Req2(decode), Req3(prefill)]  # Req1,2进入decode，Req3加入
       ↓
迭代 3:
Batch: [Req1(decode), Req2(decode), Req3(decode), Req4(prefill)]  # Req3完成prefill
       ↓
迭代 4:
Batch: [Req2(decode), Req3(decode), Req4(decode)]  # Req1完成，移除
```

**优势：**
- **高吞吐量**：GPU持续工作，无空闲时间
- **低延迟**：新请求可以立即加入批次
- **动态负载均衡**：自动适应不同长度的请求

**代码位置：**
- `vllm/v1/core/sched/scheduler.py`

### 3. Chunked Prefill (分块预填充)

**问题：**
长prompt的prefill阶段计算量大，会阻塞decode请求，影响延迟。

**解决方案：**
将长prompt分成多个chunk，每个chunk与decode请求一起批处理。

**示例：**
```
原始方式:
Step 1: [Long Prefill (1000 tokens)]  # 阻塞，耗时100ms
Step 2: [Decode Req1, Decode Req2]   # 等待

Chunked Prefill:
Step 1: [Decode Req1, Decode Req2, Prefill Chunk1 (256 tokens)]  # 10ms
Step 2: [Decode Req1, Decode Req2, Prefill Chunk2 (256 tokens)]  # 10ms
Step 3: [Decode Req1, Decode Req2, Prefill Chunk3 (256 tokens)]  # 10ms
Step 4: [Decode Req1, Decode Req2, Prefill Chunk4 (232 tokens)]  # 10ms
```

**优势：**
- **更好的延迟**：decode请求不会被长prefill阻塞
- **更高的吞吐量**：prefill和decode可以并行处理
- **更好的GPU利用率**：混合计算密集型（prefill）和内存密集型（decode）操作

**代码位置：**
- `vllm/v1/attention/backends/utils.py` (split_prefill_chunks)
- `vllm/v1/core/sched/scheduler.py`

### 4. Prefix Caching (前缀缓存)

**问题：**
多个请求可能共享相同的前缀（如系统提示词、文档内容），重复计算浪费资源。

**解决方案：**
使用哈希表缓存KV cache块，新请求如果前缀匹配，直接复用缓存的KV cache。

**哈希策略：**
```python
# 块的哈希值计算
block_hash = hash(
    parent_block_hash,    # 父块的哈希值
    block_tokens,         # 块内的token IDs
    lora_ids,            # LoRA IDs（如果使用LoRA）
    image_hashes,         # 多模态输入的哈希值
    cache_salt           # 缓存盐值（用于多租户隔离）
)
```

**工作流程：**
```
Request 1: "System: You are helpful. User: What is AI?"
          ↓
          [计算KV cache并缓存]
          Block 0: hash("System: You are helpful.")
          Block 1: hash("User: What is AI?")

Request 2: "System: You are helpful. User: What is ML?"
          ↓
          [检查缓存]
          Block 0: ✅ 缓存命中，复用
          Block 1: ❌ 缓存未命中，重新计算
```

**优势：**
- **显著减少计算**：共享前缀只需计算一次
- **提高吞吐量**：特别是在多轮对话和长文档查询场景
- **零精度损失**：完全不影响模型输出

**代码位置：**
- `vllm/v1/core/kv_cache_manager.py`
- `docs/design/prefix_caching.md`

### 5. Speculative Decoding (推测解码)

**问题：**
自回归生成每次只能生成一个token，速度受内存带宽限制。

**解决方案：**
使用一个小的draft模型（或n-gram模型）快速生成多个候选token，然后用主模型并行验证这些token。

**工作流程：**
```
1. Draft Model生成: [token1, token2, token3, token4, token5]
2. Target Model并行验证这5个token
3. 接受匹配的token，拒绝不匹配的token
4. 如果全部接受，可以生成更多token；否则从拒绝点重新开始
```

**方法类型：**
- **Draft Model**: 使用较小的模型作为draft模型
- **N-gram**: 基于n-gram统计的简单方法
- **Suffix Decoding**: 基于后缀匹配的改进方法
- **MLP Speculator**: 使用MLP网络预测下一个token

**优势：**
- **降低延迟**：在内存受限场景下可以加速2-3倍
- **保持质量**：通过验证确保输出质量不变

**代码位置：**
- `vllm/v1/spec_decode/`
- `docs/features/spec_decode.md`

### 6. Quantization (量化)

**支持的量化方法：**

#### 6.1 权重量化
- **AWQ (Activation-aware Weight Quantization)**: 4-bit权重量化
- **GPTQ (GPT Quantization)**: 后训练量化
- **Marlin**: 高效的4-bit量化kernel
- **INT8/INT4**: 整数量化
- **FP8**: 8位浮点量化（Hopper/Ada架构）

#### 6.2 KV Cache量化
- **FP8 KV Cache**: 将KV cache量化为FP8，减少内存占用
- **优势**：内存占用减半，可以存储更多token或处理更多并发请求

**量化效果：**
```
原始模型 (FP16):
- 权重: 70B * 2 bytes = 140 GB
- KV Cache: 1000 tokens * 2 bytes = 2 GB

量化模型 (INT4):
- 权重: 70B * 0.5 bytes = 35 GB  (4x减少)
- KV Cache (FP8): 1000 tokens * 1 byte = 1 GB (2x减少)
```

**代码位置：**
- `vllm/model_executor/layers/quantization/`
- `docs/features/quantization/`

### 7. 分布式推理

#### 7.1 Tensor Parallelism (张量并行)
**原理：** 将模型权重在多个GPU间分片，每个GPU处理部分计算。

```
原始权重矩阵 W [4096, 4096]:
GPU 0: W[0:2048, :]     GPU 1: W[2048:4096, :]

前向传播:
Input [batch, 4096]
  ↓
GPU 0: Input @ W[0:2048, :] → Output[0:2048]
GPU 1: Input @ W[2048:4096, :] → Output[2048:4096]
  ↓
AllReduce → 合并输出
```

#### 7.2 Pipeline Parallelism (流水线并行)
**原理：** 将模型层分配到不同GPU，形成流水线。

```
GPU 0: Layers 0-10   →  GPU 1: Layers 11-20  →  GPU 2: Layers 21-30
  ↓                      ↓                      ↓
[Micro-batch 1]        [Micro-batch 1]        [Micro-batch 1]
[Micro-batch 2]        [Micro-batch 2]        [Micro-batch 2]
[Micro-batch 3]        [Micro-batch 3]        [Micro-batch 3]
```

#### 7.3 Data Parallelism (数据并行)
**原理：** 不同请求在不同GPU组处理，用于MoE模型。

#### 7.4 Expert Parallelism (专家并行)
**原理：** MoE模型的专家在不同GPU间分片。

**代码位置：**
- `vllm/v1/executor/`
- `docs/serving/parallelism_scaling.md`

### 8. CUDA Graph优化

**问题：**
每次前向传播都有Python-CUDA的调用开销。

**解决方案：**
使用CUDA Graph捕获和重放执行序列，消除调用开销。

**工作流程：**
```python
# 1. 预热运行
for _ in range(warmup_steps):
    model(input_ids)

# 2. 捕获CUDA Graph
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = model(input_ids)

# 3. 重放（零开销）
for _ in range(inference_steps):
    graph.replay()  # 直接重放，无Python调用
```

**优势：**
- **降低延迟**：消除Python调用开销
- **提高吞吐量**：特别是在小batch size场景

**代码位置：**
- `vllm/v1/worker/gpu/cudagraph_utils.py`

### 9. FlashAttention集成

**原理：**
使用分块计算和在线softmax，避免存储完整的attention矩阵。

**优势：**
- **内存效率**：O(N)而不是O(N²)内存
- **计算效率**：减少内存访问，提高速度

**代码位置：**
- `vllm/attention/backends/flash_attn.py`

### 10. Disaggregated Prefilling (PD分离)

**问题：**
- Prefill和Decode阶段有不同的计算特征和SLO要求
- 长prefill会阻塞decode请求，影响延迟
- 难以独立优化TTFT（Time to First Token）和ITL（Inter-Token Latency）

**解决方案：**
将Prefill和Decode阶段运行在不同的vLLM实例中，通过Connector传输KV cache。

**架构：**
```
┌─────────────────────────────────────────────────────────┐
│              PD分离架构 (Disaggregated Prefill)          │
│                                                          │
│  ┌──────────────────┐         ┌──────────────────┐    │
│  │  Prefill Instance │         │  Decode Instance │    │
│  │  (KV Producer)   │         │  (KV Consumer)    │    │
│  │                  │         │                  │    │
│  │  - 处理新请求     │         │  - 处理decode请求 │    │
│  │  - 计算KV cache   │────────▶│  - 接收KV cache  │    │
│  │  - 发送KV cache   │ Connector│  - 继续生成token │    │
│  └──────────────────┘         └──────────────────┘    │
│                                                          │
│  工作流程:                                                │
│  1. 客户端请求 → Proxy → Prefill Instance              │
│  2. Prefill Instance 计算KV cache                       │
│  3. 通过Connector传输KV cache到Decode Instance          │
│  4. Decode Instance 接收KV cache并继续生成              │
└─────────────────────────────────────────────────────────┘
```

**支持的Connector类型：**
1. **ExampleConnector**: 基础示例实现
2. **NixlConnector**: 支持完全异步send/recv，推荐用于生产环境
3. **P2pNcclConnector**: 基于NCCL的点对点通信
4. **LMCacheConnectorV1**: 使用NIXL作为底层传输
5. **MultiConnector**: 组合多个connector
6. **OffloadingConnector**: 支持将KV数据offload到CPU内存

**配置示例：**
```bash
# Prefill Instance (KV Producer)
vllm serve model \
    --kv-transfer-config '{
        "kv_connector":"NixlConnector",
        "kv_role":"kv_producer",
        "kv_rank":0,
        "kv_parallel_size":2
    }'

# Decode Instance (KV Consumer)
vllm serve model \
    --kv-transfer-config '{
        "kv_connector":"NixlConnector",
        "kv_role":"kv_consumer",
        "kv_rank":1,
        "kv_parallel_size":2
    }'
```

**优势：**
- **独立优化TTFT和ITL**: 可以为prefill和decode使用不同的并行策略
- **控制尾部延迟**: 避免prefill任务插入decode阶段，保证稳定的ITL
- **资源隔离**: Prefill和Decode可以独立扩展和配置

**注意事项：**
- ⚠️ 这是实验性功能，API可能变化
- ⚠️ **不会提高吞吐量**，主要用于优化延迟和资源利用
- 需要Proxy服务器来协调请求路由

**代码位置：**
- `vllm/distributed/kv_transfer/`
- `docs/features/disagg_prefill.md`
- `examples/online_serving/disaggregated_prefill.sh`

### 11. 其他优化技术

#### 11.1 Preemption (抢占)
- 当内存不足时，暂停低优先级请求
- 支持SWAP（交换到CPU）和RECOMPUTE（重新计算）两种模式

#### 11.2 LoRA支持
- 支持多个LoRA适配器
- 动态加载和卸载LoRA权重

#### 11.3 结构化输出
- 支持JSON模式、正则表达式约束
- 使用语法约束确保输出格式

#### 11.4 多模态支持
- 支持图像、视频等多模态输入
- 集成视觉编码器

---

## 数据流与执行流程

### 完整请求处理流程

```
1. 客户端请求
   ↓
2. API Server接收
   ↓
3. InputProcessor处理
   - Tokenization
   - 创建EngineCoreRequest
   ↓
4. EngineCore.add_request()
   - 添加到Scheduler的等待队列
   ↓
5. EngineCore.step()循环
   ├─ Scheduler.schedule()
   │  - 选择要处理的请求
   │  - 分配KV cache blocks
   │  - 返回SchedulerOutput
   │
   ├─ ModelExecutor.execute_model()
   │  ├─ 准备InputBatch
   │  ├─ 构建AttentionMetadata
   │  ├─ 执行模型前向传播
   │  │  ├─ Embedding
   │  │  ├─ Transformer Layers
   │  │  │  ├─ Attention (PagedAttention)
   │  │  │  └─ MLP
   │  │  └─ LM Head
   │  └─ Sampler采样
   │
   └─ Scheduler.update_from_output()
      - 更新请求状态
      - 释放完成的请求的KV cache
      ↓
6. OutputProcessor处理
   - Detokenization
   - 流式输出
   ↓
7. 返回给客户端
```

### 注意力计算流程（PagedAttention）

```
1. 准备Query
   Query: [batch_size, num_heads, head_size]
   ↓
2. 从Block Table获取块列表
   Block Table: [seq_idx, block_ids]
   ↓
3. 遍历每个块
   For each block:
     a. 从Key Cache读取Key
     b. 从Value Cache读取Value
     c. 计算Attention Scores
   ↓
4. 聚合所有块的结果
   Output = sum(Attention(Query, Key_i, Value_i) for i in blocks)
   ↓
5. 写回新的KV到Cache
   reshape_and_cache(new_k, new_v, slot_mapping)
```

---

## 性能优化技术总结

### 内存优化
1. **PagedAttention**: 零碎片内存管理
2. **KV Cache量化**: FP8量化减少50%内存
3. **权重量化**: INT4/AWQ/GPTQ减少75%权重内存
4. **Prefix Caching**: 共享前缀减少重复计算

### 计算优化
1. **Continuous Batching**: 提高GPU利用率
2. **Chunked Prefill**: 减少长prompt的阻塞
3. **Speculative Decoding**: 加速生成过程
4. **CUDA Graph**: 消除调用开销
5. **FlashAttention**: 优化attention计算

### 延迟优化
1. **Chunked Prefill**: 优先处理decode请求
2. **Async Scheduling**: 重叠计算和通信
3. **Streaming**: 流式输出，降低TTFT

### 吞吐量优化
1. **Continuous Batching**: 动态批处理
2. **分布式推理**: TP/PP/DP扩展
3. **量化**: 支持更大batch size
4. **Prefix Caching**: 减少prefill计算

---

## 技术栈总结

### 核心推理技术
- ✅ PagedAttention (分页注意力)
- ✅ Continuous Batching (连续批处理)
- ✅ Chunked Prefill (分块预填充)
- ✅ Prefix Caching (前缀缓存)
- ✅ Speculative Decoding (推测解码)
- ✅ Quantization (量化: AWQ/GPTQ/INT8/FP8)
- ✅ CUDA Graph优化
- ✅ FlashAttention集成
- ✅ Disaggregated Prefilling (PD分离) - 实验性功能

### 分布式技术
- ✅ Tensor Parallelism (张量并行)
- ✅ Pipeline Parallelism (流水线并行)
- ✅ Data Parallelism (数据并行)
- ✅ Expert Parallelism (专家并行)
- ✅ Context Parallelism (上下文并行)

### 高级特性
- ✅ LoRA支持
- ✅ 多模态支持
- ✅ 结构化输出
- ✅ 流式输出
- ✅ 优先级调度
- ✅ 请求抢占
- ✅ PD分离 (Prefill-Decode分离) - 实验性

---

## 性能指标

### 典型性能提升
- **内存利用率**: 相比传统方法提升2-4倍（PagedAttention）
- **吞吐量**: 连续批处理提升10-23倍
- **延迟**: Chunked Prefill降低50-70%的TTFT
- **量化加速**: INT4量化提升2-3倍速度，减少75%内存

### 适用场景
- **高吞吐量服务**: 连续批处理 + 量化
- **低延迟服务**: Chunked Prefill + 优先级调度
- **长上下文**: Prefix Caching + Chunked Prefill
- **多租户**: Prefix Caching + 缓存隔离
- **大模型**: 分布式推理 + 量化

---

## 总结

vLLM通过创新的PagedAttention技术解决了KV缓存内存碎片化问题，结合连续批处理、分块预填充、前缀缓存等多项优化技术，实现了高性能的LLM推理服务。其模块化设计支持多种量化方法、分布式策略和高级特性，使其成为生产环境LLM服务的优秀选择。

**核心优势：**
1. **高内存效率**: PagedAttention实现零碎片内存管理
2. **高吞吐量**: Continuous Batching最大化GPU利用率
3. **低延迟**: Chunked Prefill和优先级调度优化响应时间
4. **可扩展性**: 支持多种分布式策略，可扩展到数百GPU
5. **灵活性**: 支持多种模型、量化方法和部署场景

