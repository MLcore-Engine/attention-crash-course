# vLLM 推理技术全面分析

> 基于对 vLLM 代码库的深入分析，本文档全面梳理了 vLLM 中涉及的所有推理优化技术、原理及实现位置。
>
> 代码基线：vLLM 0.32.x 源码树（与 [vLLM KVCache 与 PagedAttention 源码剖析](./vLLM_KVCache与PagedAttention源码剖析.md) 同一基线）。文中 `path:line` 的行号对应那一版本；本仓库 `examples/vllm_kv_cache/upstream/` 捆绑的是 vLLM v0.11.0，行号会不同，按符号名搜索即可。

---

## 目录

1. [PagedAttention 与 KV Cache 管理](#1-pagedattention-与-kv-cache-管理)
2. [连续批处理 (Continuous Batching)](#2-连续批处理-continuous-batching)
3. [Chunked Prefill (分块预填充)](#3-chunked-prefill-分块预填充)
4. [前缀缓存 (Prefix Caching)](#4-前缀缓存-prefix-caching)
5. [投机解码 (Speculative Decoding)](#5-投机解码-speculative-decoding)
6. [注意力机制与后端](#6-注意力机制与后端)
7. [采样与解码策略](#7-采样与解码策略)
8. [结构化输出 / 引导解码](#8-结构化输出--引导解码)
9. [模型并行与分布式推理](#9-模型并行与分布式推理)
10. [Prefill-Decode 分离 (PD Disaggregation)](#10-prefill-decode-分离-pd-disaggregation)
11. [量化技术](#11-量化技术)
12. [KV Cache 量化](#12-kv-cache-量化)
13. [自定义 CUDA 内核](#13-自定义-cuda-内核)
14. [融合算子 (Fused Operations)](#14-融合算子-fused-operations)
15. [位置编码 (RoPE 等)](#15-位置编码-rope-等)
16. [Multi-Latent Attention (MLA)](#16-multi-latent-attention-mla)
17. [MoE 专家并行与负载均衡](#17-moe-专家并行与负载均衡)
18. [LoRA 支持](#18-lora-支持)
19. [多模态模型支持](#19-多模态模型支持)
20. [CUDA Graph 优化](#20-cuda-graph-优化)
21. [引擎架构 (V1 Engine)](#21-引擎架构-v1-engine)

---

## 1. PagedAttention 与 KV Cache 管理

### 原理
PagedAttention 借鉴操作系统虚拟内存的分页管理思想，将 KV Cache 分成固定大小的"块"(Block)，通过块表(Block Table)将逻辑连续的 token 映射到物理不连续的内存块上。这避免了传统实现中必须为每个序列预分配连续内存的浪费，显著提升了 GPU 显存利用率。

### 实现位置

#### CUDA 内核
| 文件 | 说明 |
|------|------|
| `csrc/attention/paged_attention_v1.cu` | PagedAttention v1 — 单阶段内核，每个线程组处理一个 KV block |
| `csrc/attention/paged_attention_v2.cu` | PagedAttention v2 — 两阶段内核，Stage1 并行计算分区注意力，Stage2 归约 |
| `csrc/attention/attention_kernels.cuh` | 核心注意力计算模板 (28KB)，包含 warp 级别 softmax 归约 |

#### KV Cache 内存管理
| 文件 | 核心类/函数 | 说明 |
|------|-------------|------|
| `vllm/v1/core/block_pool.py:129` | `BlockPool` | 块池管理：分配、释放、驱逐、缓存，使用双向链表维护空闲块 |
| `vllm/v1/core/block_pool.py:33` | `BlockHashToBlockMap` | 块哈希到块的映射，用于前缀缓存查找 |
| `vllm/v1/core/kv_cache_manager.py:106` | `KVCacheManager` | 高层 KV Cache 管理接口，协调分配、释放和前缀缓存 |
| `vllm/v1/core/kv_cache_coordinator.py:28` | `KVCacheCoordinator` | 协调多种注意力类型的 KV Cache 组 |
| `vllm/v1/core/single_type_kv_cache_manager.py:28` | `SingleTypeKVCacheManager` | 单一注意力类型的缓存管理基类 |
| `vllm/v1/core/kv_cache_utils.py:110` | `KVCacheBlock` | 块元数据：block_id, ref_cnt, hash |
| `vllm/v1/core/kv_cache_utils.py:158` | `FreeKVCacheBlockQueue` | 空闲块双向链表队列 |
| `vllm/v1/attention/ops/paged_attn.py:15` | `PagedAttention` | Python 端 PagedAttention 包装 |

#### KV Cache 规格定义
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/v1/kv_cache_interface.py:69` | `KVCacheSpec` | 抽象基类 |
| `vllm/v1/kv_cache_interface.py:148` | `FullAttentionSpec` | 全注意力 |
| `vllm/v1/kv_cache_interface.py:249` | `MLAAttentionSpec` | Multi-Latent Attention |
| `vllm/v1/kv_cache_interface.py:307` | `SlidingWindowSpec` | 滑动窗口注意力 |
| `vllm/v1/kv_cache_interface.py:333` | `MambaSpec` | Mamba 状态空间模型 |
| `vllm/v1/kv_cache_interface.py:383` | `SinkFullAttentionSpec` | Sink Token 注意力 |
| `vllm/config/cache.py:37` | `CacheConfig` | 用户端缓存配置 (block_size, cache_dtype 等) |

#### 关键方法
- `BlockPool.get_new_blocks()` — 从空闲池分配新块
- `BlockPool.free_blocks()` — 释放块回池
- `BlockPool.get_cached_block()` — 从前缀缓存获取已有块
- `BlockPool.evict_blocks()` — 驱逐缓存块
- `KVCacheManager.allocate_slots()` (line 257) — 为请求分配 cache slot
- `KVCacheManager.get_computed_blocks()` (line 176) — 查找最长前缀缓存命中

---

## 2. 连续批处理 (Continuous Batching)

### 原理
传统静态批处理需等待所有序列完成，连续批处理允许动态加入/移除请求：已完成的序列立即让出资源给等待中的新请求，大幅提升吞吐量。vLLM 通过 token 预算机制控制每次迭代处理的总 token 数。

### 实现位置
| 文件 | 核心类/函数 | 行号 |
|------|-------------|------|
| `vllm/v1/core/sched/scheduler.py` | `Scheduler` | line 67 |
| `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule()` | line 348 |
| `vllm/config/scheduler.py` | `SchedulerConfig` | line 26 |

### 调度算法 (`schedule()` 方法)
1. 初始化 `token_budget = max_num_scheduled_tokens` (line 367)
2. **调度 RUNNING 请求** (line 385)：遍历运行中请求，计算需要的新 token 数，分配 KV Cache
3. 如果分配失败，**抢占最低优先级请求** (line 474-503)
4. **调度 WAITING 请求** (line 563)：从等待队列取出，检查约束，分配 KV Cache
5. 返回 `SchedulerOutput` 包含所有调度决策

### 关键配置
- `max_num_scheduled_tokens`: 每次迭代最大 token 数
- `max_num_seqs`: 最大并发请求数
- `max_num_batched_tokens`: 最大批量 token 数

---

## 3. Chunked Prefill (分块预填充)

### 原理
长 prompt 的 prefill 阶段一次性处理会阻塞 decode 请求。Chunked Prefill 将长 prompt 拆分为多个小块，在多次迭代中逐步完成，允许 decode 请求在 prefill 的间隙中执行，降低延迟抖动。

### 实现位置
| 文件 | 配置/函数 | 行号 |
|------|-----------|------|
| `vllm/config/scheduler.py` | `enable_chunked_prefill` | line 83 |
| `vllm/config/scheduler.py` | `long_prefill_token_threshold` | line 79 |
| `vllm/config/scheduler.py` | `max_num_partial_prefills` | line 69 |
| `vllm/config/scheduler.py` | `max_long_partial_prefills` | line 73 |
| `vllm/v1/core/sched/scheduler.py` | 分块逻辑 | lines 409-410, 666-678 |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | `kernel_paged_attention_2d()` | Triton 内核 |

### 核心逻辑
```
当 num_new_tokens > long_prefill_token_threshold 时:
    num_new_tokens = long_prefill_token_threshold  # 截断到阈值
    request.is_prefill_chunk = True  # 标记为分块 prefill
```

---

## 4. 前缀缓存 (Prefix Caching)

### 原理
多个请求可能共享相同的前缀（如系统提示）。前缀缓存对已填充完成的 KV Cache 块计算哈希值并缓存。新请求到来时查找匹配的前缀块，命中则直接复用，避免重复计算。

### 实现位置
| 文件 | 核心函数 | 说明 |
|------|----------|------|
| `vllm/v1/core/kv_cache_utils.py:535` | `hash_block_tokens()` | 对 block 内 token 计算哈希 |
| `vllm/v1/core/kv_cache_utils.py:91` | `init_none_hash()` | 初始化哈希种子 |
| `vllm/v1/core/block_pool.py:61` | `BlockHashToBlockMap.get_one_block()` | 按哈希查找缓存块 |
| `vllm/v1/core/block_pool.py:210` | `BlockPool.cache_full_blocks()` | 缓存已填满的块 |
| `vllm/v1/core/block_pool.py:392` | `BlockPool.touch()` | 共享块引用计数 +1 |
| `vllm/v1/core/block_pool.py:444` | `BlockPool.reset_prefix_cache()` | 重置前缀缓存 |
| `vllm/v1/core/kv_cache_manager.py:164` | `make_prefix_cache_stats()` | 前缀缓存统计 |

### 支持的哈希算法 (`config/cache.py`)
- `sha256`: 安全哈希 (默认)
- `sha256_cbor`: CBOR + SHA256 (可跨语言复现)
- `xxhash`: 快速非加密哈希 (128-bit)
- `xxhash_cbor`: CBOR + xxHash

---

## 5. 投机解码 (Speculative Decoding)

### 原理
使用轻量"草稿模型"快速生成 k 个候选 token，然后用目标大模型一次性并行验证。验证通过的 token 直接接受，否则回退到目标模型的分布重新采样。这样可以一次 forward 生成多个 token，在不损失质量的前提下加速解码。

### 实现位置

#### 拒绝采样器
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/v1/sample/rejection_sampler.py:30` | `RejectionSampler` | 实现 arXiv:2211.17192 的拒绝采样算法 |

术语定义：
- **Accepted tokens**: 基于 draft vs target 概率接受的 token
- **Recovered tokens**: 从调整后分布采样的 token
- **Bonus tokens**: 所有 draft 被接受时额外的 target 采样 token
- **Output = Accepted + Recovered + Bonus**

#### 投机解码方法

| 方法 | 文件 | 核心类 | 原理 |
|------|------|--------|------|
| **Draft Model** | `vllm/v1/spec_decode/draft_model.py:17` | `DraftModelProposer` | 独立小模型生成候选 |
| **Eagle/Eagle3** | `vllm/v1/spec_decode/eagle.py` | `SpecDecodeBaseProposer` | 附加在目标模型层上的辅助头，从隐藏状态预测 |
| **Medusa** | `vllm/v1/spec_decode/medusa.py:18` | `MedusaProposer` | 多个独立头并行预测，树搜索 |
| **N-Gram** | `vllm/v1/spec_decode/ngram_proposer.py:12` | `NgramProposer` | 匹配 prompt 中的 n-gram 模式 |
| **DFlash** | `vllm/v1/spec_decode/dflash.py:20` | `DFlashProposer` | 交叉注意力机制，draft 直接 attend target 隐藏状态 |
| **Suffix Decoding** | `vllm/v1/spec_decode/suffix_decoding.py:9` | `SuffixDecodingProposer` | 后缀树模式匹配 (Arctic Inference) |

#### Eagle GPU Worker
- `vllm/v1/worker/gpu/spec_decode/eagle/speculator.py`
- `vllm/v1/worker/gpu/spec_decode/eagle/utils.py`
- `vllm/v1/worker/gpu/spec_decode/eagle/cudagraph.py`
- `vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py`

#### 树注意力后端
- `vllm/v1/attention/backends/tree_attn.py:32` — `TreeAttentionBackend`，用于树结构解码

---

## 6. 注意力机制与后端

### 6.1 注意力后端总览

| 后端 | 文件 | 说明 |
|------|------|------|
| **FlashAttention** | `vllm/v1/attention/backends/flash_attn.py` | IO-aware 优化注意力，减少显存读写 |
| **FlashInfer** | `vllm/v1/attention/backends/flashinfer.py` | 高性能 LLM 推理注意力库 |
| **Triton** | `vllm/v1/attention/backends/triton_attn.py` | Python 编写的 CUDA 内核 |
| **FlexAttention** | `vllm/v1/attention/backends/flex_attention.py` | PyTorch 2.5+ 原生注意力 |
| **ROCm** | `vllm/v1/attention/backends/rocm_attn.py` | AMD GPU 优化 |
| **ROCm Aiter FA** | `vllm/v1/attention/backends/rocm_aiter_fa.py` | AMD FlashAttention |
| **CPU** | `vllm/v1/attention/backends/cpu_attn.py` | CPU 回退实现 |
| **Tree** | `vllm/v1/attention/backends/tree_attn.py` | 投机解码树注意力 |

### 6.2 注意力变体

| 变体 | 文件 | 原理 |
|------|------|------|
| **MHA/MQA/GQA** | 所有后端 (通过 `num_kv_heads` 参数) | 多头/多查询/分组查询注意力 |
| **滑动窗口** | `vllm/v1/kv_cache_interface.py:307` | 只关注最近 W 个 token |
| **Cross Attention** | `vllm/model_executor/layers/attention/cross_attention.py` | Encoder-Decoder 交叉注意力 |
| **Encoder-Only** | `vllm/model_executor/layers/attention/encoder_only_attention.py` | 非因果注意力 (BERT 等) |
| **Chunked Local** | `vllm/model_executor/layers/attention/chunked_local_attention.py` | 分块局部注意力 |
| **Static Sink** | `vllm/model_executor/layers/attention/static_sink_attention.py` | 保留初始 sink token |
| **Linear** | `vllm/v1/attention/backends/linear_attn.py` | 线性复杂度注意力 |

### 6.3 状态空间模型 (Mamba/SSM)
| 后端 | 文件 | 说明 |
|------|------|------|
| **Mamba v1** | `vllm/v1/attention/backends/mamba1_attn.py` | 简单扫描 |
| **Mamba v2** | `vllm/v1/attention/backends/mamba2_attn.py` | 选择性扫描 |
| **GDN** | `vllm/v1/attention/backends/gdn_attn.py` | Gated Delta Net |
| **Short Conv** | `vllm/v1/attention/backends/short_conv_attn.py` | 短卷积注意力 |

### 6.4 Triton 注意力内核
| 文件 | 说明 |
|------|------|
| `vllm/v1/attention/ops/triton_unified_attention.py` | 统一 prefill+decode 注意力 |
| `vllm/v1/attention/ops/triton_prefill_attention.py` | Prefill 专用注意力 |
| `vllm/v1/attention/ops/triton_decode_attention.py` | Decode 专用两阶段注意力 |
| `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` | KV Cache 写入内核 |
| `vllm/v1/attention/ops/triton_merge_attn_states.py` | 注意力状态合并 |
| `vllm/v1/attention/ops/prefix_prefill.py` | 前缀感知预填充 |

---

## 7. 采样与解码策略

### 原理
vLLM 支持多种采样策略来控制生成的多样性和质量。采样流程: logits → 温度缩放 → 惩罚 → Top-K/Top-P 过滤 → 采样。

### 实现位置

#### V1 采样器
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/v1/sample/sampler.py:21` | `Sampler` | 主采样器：温度、Top-K/P、惩罚、采样 |
| `vllm/v1/sample/metadata.py:11` | `SamplingMetadata` | 采样元数据 |
| `vllm/v1/sample/ops/topk_topp_sampler.py:22` | `TopKTopPSampler` | Top-K 和 Top-P 过滤+采样 |
| `vllm/v1/sample/ops/topk_topp_triton.py` | Triton 内核 | GPU 加速的 Top-K/Top-P |
| `vllm/v1/sample/ops/penalties.py:11` | `apply_all_penalties()` | 重复/频率/存在惩罚 |
| `vllm/v1/sample/ops/bad_words.py` | — | 禁止词过滤 |
| `vllm/v1/sample/ops/logprobs.py` | — | Log 概率计算 |

#### GPU Worker 采样器
| 文件 | 核心类/函数 | 说明 |
|------|-------------|------|
| `vllm/v1/worker/gpu/sample/sampler.py:22` | `Sampler` | GPU 端采样管理 |
| `vllm/v1/worker/gpu/sample/gumbel.py:134` | `gumbel_sample()` | Gumbel-Max 技巧采样 |
| `vllm/v1/worker/gpu/sample/min_p.py` | — | Min-P 过滤 |
| `vllm/v1/worker/gpu/sample/logit_bias.py` | — | Logit 偏置 |

#### Logits 处理器
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/v1/sample/logits_processor/interface.py:60` | `LogitsProcessor` | 抽象基类 |
| `vllm/v1/sample/logits_processor/builtin.py:22` | `MinPLogitsProcessor` | Min-P 过滤处理器 |
| `vllm/v1/sample/logits_processor/builtin.py:118` | `LogitBiasLogitsProcessor` | Logit 偏置处理器 |

#### 采样参数 (`vllm/sampling_params.py:156`)
- `temperature`: 温度参数 (0=贪心)
- `top_p`: 核采样阈值
- `top_k`: Top-K 过滤
- `min_p`: 最小概率阈值
- `presence_penalty`, `frequency_penalty`, `repetition_penalty`: 惩罚参数
- `seed`: 随机种子
- `stop`, `stop_token_ids`: 停止条件
- `beam_width` (BeamSearchParams): 束搜索宽度

---

## 8. 结构化输出 / 引导解码

### 原理
通过构建语法/正则约束的 token 掩码，确保生成的输出严格符合指定的 JSON Schema、正则表达式或 EBNF 语法。每步只允许生成合法的后续 token。

### 实现位置
| 后端 | 文件 | 说明 |
|------|------|------|
| **XGrammar** | `vllm/v1/structured_output/backend_xgrammar.py` | 语法编译器，支持 JSON Schema/正则/EBNF |
| **Guidance** | `vllm/v1/structured_output/backend_guidance.py` | llguidance 库集成 |
| **Outlines** | `vllm/v1/structured_output/backend_outlines.py` | Outlines 库集成 |
| **LM Format Enforcer** | `vllm/v1/structured_output/backend_lm_format_enforcer.py` | LM Format Enforcer 集成 |
| **类型定义** | `vllm/v1/structured_output/backend_types.py` | 后端类型定义 |
| **请求处理** | `vllm/v1/structured_output/request.py` | 结构化输出请求 |

---

## 9. 模型并行与分布式推理

### 9.1 张量并行 (Tensor Parallelism)

**原理**: 将模型的每一层的权重沿特定维度切分到多个 GPU 上，每个 GPU 计算部分结果后通过 AllReduce/AllGather 同步。

| 文件 | 核心类/函数 | 说明 |
|------|-------------|------|
| `vllm/distributed/parallel_state.py` | `GroupCoordinator` | 进程组协调器，管理 TP/PP/DP 组 |
| `vllm/distributed/parallel_state.py` | `get_tp_group()` | 获取 TP 组 |
| `vllm/model_executor/layers/linear.py` | `ColumnParallelLinear`, `RowParallelLinear` | 列/行并行线性层 |
| `vllm/model_executor/layers/vocab_parallel_embedding.py` | `VocabParallelEmbedding` | 词表并行嵌入 |

### 9.2 流水线并行 (Pipeline Parallelism)

**原理**: 将模型的不同层分配到不同 GPU 上，通过微批次流水线重叠计算。

| 文件 | 说明 |
|------|------|
| `vllm/distributed/parallel_state.py` | PP 组管理 |
| `vllm/sequence.py:18` | `IntermediateTensors` — 跨 PP 阶段传输隐藏状态 |

### 9.3 数据并行 (Data Parallelism)

| 文件 | 说明 |
|------|------|
| `vllm/distributed/parallel_state.py` | DP 组管理 |
| `vllm/v1/executor/` | 多种执行器支持 DP |

### 9.4 专家并行 (Expert Parallelism)

**原理**: MoE 模型中将不同专家分布到不同 GPU，通过 AllToAll 通信路由 token。

| 文件 | 说明 |
|------|------|
| `vllm/distributed/parallel_state.py` | `get_ep_group()` — EP 组管理 |
| `vllm/model_executor/layers/fused_moe/` | 融合 MoE 实现 |

### 9.5 通信后端

| 文件 | 说明 |
|------|------|
| `vllm/distributed/device_communicators/pynccl.py` | PyNCCL 通信 |
| `vllm/distributed/device_communicators/cuda_communicator.py` | CUDA 通信 |
| `vllm/distributed/device_communicators/cpu_communicator.py` | CPU 通信 |
| `vllm/distributed/device_communicators/ray_communicator.py` | Ray 分布式通信 |
| `vllm/distributed/device_communicators/all2all.py` | AllToAll 通信 |
| `vllm/distributed/device_communicators/symm_mem.py` | 对称内存通信 |
| `csrc/custom_all_reduce.cu` | 自定义 AllReduce CUDA 内核 |
| `csrc/quickreduce/` | Quick Reduce 通信优化 |

### 9.6 Ray 分布式执行器

| 文件 | 说明 |
|------|------|
| `vllm/v1/executor/ray_executor.py` | Ray 执行器 v1 |
| `vllm/v1/executor/ray_executor_v2.py` | Ray 执行器 v2 |

---

## 10. Prefill-Decode 分离 (PD Disaggregation)

### 原理
将 Prefill (计算密集) 和 Decode (访存密集) 分离到不同的 GPU/节点上。Prefill 节点优化吞吐，Decode 节点优化延迟。KV Cache 通过网络在节点间传输。

### 实现位置

#### KV 传输框架
| 文件 | 说明 |
|------|------|
| `vllm/distributed/kv_transfer/` | KV 传输根目录 |
| `vllm/distributed/kv_transfer/kv_transfer_state.py` | 传输状态管理 |
| `vllm/distributed/kv_transfer/README.md` | 设计文档 |

#### KV 连接器实现
| 连接器 | 文件 | 说明 |
|--------|------|------|
| **LMCache** | `kv_connector/v1/lmcache_connector.py` | LMCache 外部存储 |
| **Offloading** | `kv_connector/v1/offloading_connector.py` | CPU 离线卸载 |
| **Mooncake** | `kv_connector/v1/mooncake/mooncake_connector.py` | Mooncake 分布式系统 |
| **MoRIIO** | `kv_connector/v1/moriio/moriio_connector.py` | MoRIIO 分布式系统 |
| **FlexKV** | `kv_connector/v1/flexkv_connector.py` | 灵活 KV 缓存 |
| **Simple CPU Offload** | `kv_connector/v1/simple_cpu_offload_connector.py` | 简单 CPU 卸载 |

#### 调度器集成 (`vllm/v1/core/sched/scheduler.py`)
- `self.connector` (line 120): KV 连接器实例
- `connector.get_num_new_matched_tokens()` (line 619): 获取匹配 token 数
- `connector.build_connector_meta()` (line 937): 构建传输元数据
- 支持异步 KV 加载 (line 656)
- `kv_load_failure_policy`: 传输失败策略 (重算/丢弃)

---

## 11. 量化技术

### 原理
通过将模型权重和/或激活从高精度 (FP16/BF16) 量化到低精度 (INT8/INT4/FP8/FP4)，减少显存占用和计算量。

### 量化方法总览

| 方法 | 文件 | 精度 | 说明 |
|------|------|------|------|
| **GPTQ** | `quantization/gptq.py:44` | 2/3/4/8-bit | 基于 Hessian 的后训练量化 |
| **AWQ** | `quantization/awq.py:34` | 4-bit | 激活感知权重量化 |
| **GPTQ-Marlin** | `quantization/gptq_marlin.py:94` | 4/8-bit | GPTQ + Marlin 内核加速 |
| **AWQ-Marlin** | `quantization/awq_marlin.py` | 4-bit | AWQ + Marlin 内核加速 |
| **FP8** | `quantization/fp8.py:98` | 8-bit FP | E4M3 格式，支持静态/动态缩放 |
| **FBGEMM FP8** | `quantization/fbgemm_fp8.py:44` | 8-bit FP | FBGEMM 后端 |
| **MXFP4** | `quantization/mxfp4.py:40` | 4-bit FP | 微缩放浮点 (block-32 共享指数) |
| **MXFP8** | `quantization/mxfp8.py:49` | 8-bit FP | 微缩放浮点 |
| **GGUF** | `quantization/gguf.py:52` | 多种 | GGML 格式兼容 (llama.cpp) |
| **BitsAndBytes** | `quantization/bitsandbytes.py:49` | 4/8-bit | 动态量化无需预量化 checkpoint |
| **Compressed Tensors** | `quantization/compressed_tensors/` | 2-8 bit | 灵活的压缩张量框架 |
| **ModelOpt** | `quantization/modelopt.py:131` | FP8/FP4/MXFP8 | NVIDIA ModelOpt 框架 |
| **Quark** | `quantization/quark/quark.py:53` | INT8/FP8/MXFP4 | 综合量化框架 |
| **Online** | `quantization/online/base.py:38` | FP8 | 加载时量化 (无需预量化) |
| **Torchao** | `quantization/torchao.py` | 多种 | PyTorch Torchao 库 |
| **INC** | `quantization/inc.py:36` | 2/3/4/8-bit | Intel Neural Compressor |

### Marlin 内核
| 文件 | 说明 |
|------|------|
| `csrc/quantization/marlin/marlin.cu` | 核心 Marlin GEMM 内核 |
| `quantization/utils/marlin_utils.py` | Marlin 工具函数 |
| `quantization/utils/marlin_utils_fp4.py` | FP4 Marlin 工具 |
| `quantization/utils/marlin_utils_fp8.py` | FP8 Marlin 工具 |

### CUTLASS 集成
| 文件 | 说明 |
|------|------|
| `csrc/libtorch_stable/quantization/w8a8/cutlass/c3x/` | SM90/SM100/SM120 优化内核 |
| `csrc/quantization/cutlass_w4a8/` | W4A8 矩阵乘法 |

---

## 12. KV Cache 量化

### 原理
将 KV Cache 从 FP16/BF16 量化到 FP8/INT8，可将 KV Cache 显存减少 50%，从而支持更长序列或更大批量。

### 实现位置
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/model_executor/layers/quantization/kv_cache.py:18` | `BaseKVCacheMethod` | KV Cache 量化基类 |
| `vllm/v1/kv_cache_interface.py:30` | `KVQuantMode` | 量化模式枚举 |

### 支持的量化模式
- `NONE`: 无量化
- `FP8_PER_TENSOR`: 静态 FP8 (per-tensor scale)
- `INT8_PER_TOKEN_HEAD`: 动态 INT8 (per-token-head scale)
- `FP8_PER_TOKEN_HEAD`: 动态 FP8 (per-token-head scale)

### 支持的 Cache 数据类型 (`config/cache.py`)
```
auto, float16, bfloat16, fp8, fp8_e4m3, fp8_e5m2,
int8_per_token_head, fp8_per_token_head, fp8_ds_mla
```

---

## 13. 自定义 CUDA 内核

### 内核分类总览

#### 注意力内核 (`csrc/attention/`)
| 文件 | 说明 |
|------|------|
| `paged_attention_v1.cu` | 单阶段分页注意力 |
| `paged_attention_v2.cu` | 两阶段分页注意力 |
| `merge_attn_states.cu` | 合并分割注意力结果 |
| `vertical_slash_index.cu` | 稀疏注意力索引转换 |
| `mla/sm100_cutlass_mla_kernel.cu` | SM100 CUTLASS MLA 内核 |

#### 激活内核 (`csrc/activation_kernels.cu`)
- `silu_and_mul`, `gelu_and_mul`, `gelu_tanh_and_mul`
- `fatrelu_and_mul`, `swigluoai_and_mul`
- `gelu_new`, `gelu_fast`, `gelu_quick`
- 支持向量化计算和融合门控操作

#### LayerNorm 内核 (`csrc/layernorm_kernels.cu`)
- `rms_norm_kernel`: RMSNorm，支持 2D/3D/4D 张量
- 变体: 融合量化 (FP8 static/dynamic, INT8, per-block)

#### Cache 管理内核 (`csrc/cache_kernels.cu`, 65KB)
- `reshape_and_cache_kernel`: 重塑并写入 paged cache
- `swap_blocks`: 块交换 (GPU↔CPU)
- `gather_and_maybe_dequant_cache`: 收集并可选反量化
- `concat_and_cache`: 连接并缓存 MLA Q/K/V

#### MoE 内核 (`csrc/moe/`)
- `topk_softmax_kernels.cu`: TopK 选择和 Softmax 门控
- `moe_align_sum_kernels.cu`: 对齐和求和
- `moe_permute_unpermute_kernels/`: 排列和逆排列
- `moe_wna16.cu`: 融合 MoE GEMM
- `mxfp8_moe/`: MXFP8 量化 MoE

#### 量化内核 (`csrc/quantization/`)
- `marlin/marlin.cu`: Marlin GEMM (INT4/INT8)
- `awq/gemm_kernels.cu`: AWQ GEMM
- `gptq/q_gemm.cu`: GPTQ GEMM
- `w8a8/fp8/common.cu`: FP8 量化
- `w8a8/int8/scaled_quant.cu`: INT8 量化
- `machete/machete_pytorch.cu`: CUTLASS 量化 GEMM
- `gguf/gguf_kernel.cu`: GGML 格式内核
- `hadamard/hadamard_transform_cuda.cu`: Hadamard 变换

#### 采样内核 (`csrc/sampler.cu`)
- `apply_repetition_penalties_kernel`: 重复惩罚
- `topKPerRowPrefill/Decode`: 行级 TopK

#### AllReduce 内核 (`csrc/custom_all_reduce.cu`)
- 自定义 AllReduce (环形拓扑)
- Quick Reduce (`csrc/quickreduce/`)

### 算子注册
所有 CUDA 算子通过以下文件注册到 PyTorch:
- `csrc/torch_bindings.cpp` (27KB) — C++ 端绑定
- `vllm/_custom_ops.py` (3493 行) — Python 端包装

---

## 14. 融合算子 (Fused Operations)

### 原理
将多个独立的算子融合为单个 CUDA 内核，减少 kernel launch 开销和显存读写，提升性能。

### 实现位置
| 文件 | 融合操作 | 说明 |
|------|----------|------|
| `csrc/fused_qknorm_rope_kernel.cu` | Q/K Norm + RoPE | 省去中间存储 |
| `csrc/cache_kernels_fused.cu` | Concat + Cache + MLA + RoPE | 一次写入完成多步操作 |
| `csrc/activation_kernels.cu` | 激活 + 门控乘法 (SiLU*mul) | 单内核完成 |
| `csrc/layernorm_kernels.cu` | RMSNorm + 量化 | 避免额外的量化 pass |
| `csrc/quantization/fused_kernels/` | LayerNorm + 量化, SiLU + 量化 | 融合量化操作 |
| `docs/design/fusions.md` | 融合设计文档 | 架构说明 |

---

## 15. 位置编码 (RoPE 等)

### 原理
RoPE (Rotary Position Embedding) 通过在复数空间旋转 Q/K 向量来编码位置信息，使注意力分数天然携带相对位置信息。

### 实现位置

#### 基础实现
| 文件 | 说明 |
|------|------|
| `vllm/model_executor/layers/rotary_embedding/base.py` | `RotaryEmbedding` 基类 |
| `vllm/model_executor/layers/rotary_embedding/common.py` | 公共工具 |
| `csrc/pos_encoding_kernels.cu` | CUDA 内核：`apply_rotary_embedding` |
| `vllm/v1/worker/gpu/mm/rope.py` | Triton RoPE 实现 |

#### RoPE 变体 (14 种)
| 变体 | 文件 | 说明 |
|------|------|------|
| Linear Scaling | `linear_scaling_rope.py` | 线性插值 |
| NTK Scaling | `ntk_scaling_rope.py` | NTK 频率缩放 |
| Dynamic NTK | `dynamic_ntk_scaling_rope.py` | 动态 NTK |
| YaRN | `yarn_scaling_rope.py` | Yet Another RoPE |
| DeepSeek | `deepseek_scaling_rope.py` | DeepSeek 专用 |
| LLaMA-3 | `llama3_rope.py` | LLaMA-3 专用 |
| Phi-3 Long RoPE | `phi3_long_rope_scaled_rope.py` | Phi-3 长上下文 |
| M-RoPE | `mrope.py`, `mrope_interleaved.py` | 多维度旋转位置编码 |
| XD-RoPE | `xdrope.py` | 扩展维度 RoPE |
| FoPE | `fope.py` | 频率位置编码 |
| Dual Chunk | `dual_chunk_rope.py` | 双块 RoPE |
| Gemma-4 | `gemma4_rope.py` | Gemma-4 专用 |
| LLaMA-4 Vision | `llama4_vision_rope.py` | 视觉 RoPE |
| TeleChat-3 | `telechat3_scaling_rope.py` | TeleChat-3 专用 |

---

## 16. Multi-Latent Attention (MLA)

### 原理
MLA (来自 DeepSeek-V2/V3) 使用压缩的潜在表示存储 KV Cache，大幅减少 KV Cache 大小。Prefill 阶段使用 MHA 模式，Decode 阶段使用类 MQA 模式以优化内存带宽。

### 实现位置
| 文件 | 说明 |
|------|------|
| `vllm/model_executor/layers/attention/mla_attention.py` | MLA 注意力层 |
| `vllm/v1/attention/backends/mla/` | **14 个后端实现** |

### MLA 后端
| 后端 | 文件 | 说明 |
|------|------|------|
| FlashMLA | `flashmla.py` | FlashMLA 库 |
| FlashMLA Sparse | `flashmla_sparse.py` | 稀疏 FlashMLA |
| Triton MLA | `triton_mla.py` | Triton 实现 |
| CUTLASS MLA | `cutlass_mla.py` | CUTLASS 实现 |
| FlashInfer MLA | `flashinfer_mla.py` | FlashInfer MLA |
| FlashAttn MLA | `flashattn_mla.py` | FlashAttention MLA |
| ROCm Aiter MLA | `rocm_aiter_mla.py` | AMD MLA |

---

## 17. MoE 专家并行与负载均衡

### 原理
MoE (Mixture of Experts) 模型只激活部分专家处理每个 token，降低计算量。EPLB (Expert Parallelism Load Balancing) 通过动态复制热门专家到多个 GPU 实现负载均衡。

### 实现位置

#### 融合 MoE
| 文件 | 说明 |
|------|------|
| `vllm/model_executor/layers/fused_moe/` | 融合 MoE 层实现 |
| `csrc/moe/topk_softmax_kernels.cu` | TopK 路由内核 |
| `csrc/moe/moe_align_sum_kernels.cu` | 对齐和求和内核 |

#### EPLB (专家负载均衡)
| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/distributed/eplb/eplb_state.py:62` | `EplbStats` | 负载统计 |
| `vllm/distributed/eplb/eplb_state.py:91` | `EplbModelState` | 物理↔逻辑专家映射 |
| `vllm/distributed/eplb/rebalance_execute.py` | `rearrange_expert_weights_inplace()` | 重新排列专家权重 |
| `vllm/distributed/eplb/policy.py` | `DefaultEplbPolicy` | 负载均衡策略 |

#### Elastic EP
| 文件 | 说明 |
|------|------|
| `vllm/distributed/elastic_ep/elastic_execute.py` | 弹性专家并行 |

---

## 18. LoRA 支持

### 原理
LoRA (Low-Rank Adaptation) 在冻结基础模型权重的同时添加低秩可训练矩阵 (A·B)，实现参数高效微调。推理时可动态加载/卸载多个 LoRA 适配器。

### 实现位置
| 文件 | 说明 |
|------|------|
| `vllm/lora/` | LoRA 根目录 |
| `vllm/config/lora.py` | `LoRAConfig` 配置 |
| `vllm/lora/layers.py` | LoRA 线性层实现 |
| `vllm/lora/models.py` | LoRA 模型管理 |
| `vllm/lora/worker_manager.py` | Worker 端 LoRA 管理 |

---

## 19. 多模态模型支持

### 原理
支持视觉-语言模型 (VLM)：图像/视频输入经过视觉编码器生成 embedding，与文本 token 拼接后送入 LLM。encoder 输出可被缓存和复用。

### 实现位置
| 文件 | 说明 |
|------|------|
| `vllm/multimodal/` | 多模态处理根目录 |
| `vllm/config/multimodal.py` | 多模态配置 |
| `vllm/v1/core/encoder_cache_manager.py:17` | `EncoderCacheManager` — 编码器输出缓存管理 |
| `vllm/v1/attention/ops/vit_attn_wrappers.py` | ViT 注意力包装 |

#### 编码器缓存关键方法
- `check_and_update_cache()` (line 91): 检查编码器输出是否已缓存
- `can_allocate()`: 检查缓存容量
- `allocate()`: 分配缓存空间
- `free()`: 释放编码器缓存

---

## 20. CUDA Graph 优化

### 原理
CUDA Graph 将一系列 CUDA 操作录制为图，后续执行时一次性 launch 整个图，消除逐个 kernel launch 的 CPU 开销，特别适合 decode 阶段（每次只处理一个 token）。

### 实现位置
| 文件 | 说明 |
|------|------|
| `vllm/config/compilation.py` | `CompilationConfig`, `CUDAGraphMode` |
| `vllm/compilation/cuda_graph.py` | CUDA Graph 管理 |
| `vllm/v1/worker/gpu/spec_decode/eagle/cudagraph.py` | Eagle 投机解码 CUDA Graph |
| `docs/design/cuda_graphs_multimodal.md` | 多模态 CUDA Graph 设计文档 |

---

## 21. 引擎架构 (V1 Engine)

### 架构总览

vLLM V1 引擎采用分层架构:

```
用户请求 → API Server → AsyncLLMEngine → EngineCore → Scheduler → Worker → GPU ModelRunner
```

### 核心组件

| 组件 | 文件 | 说明 |
|------|------|------|
| **API Server** | `vllm/entrypoints/openai/api_server.py` | OpenAI 兼容 API |
| **AsyncLLMEngine** | `vllm/v1/engine/async_llm.py` | 异步引擎入口 |
| **LLMEngine** | `vllm/v1/engine/llm_engine.py` | 同步引擎入口 |
| **EngineCore** | `vllm/v1/engine/core.py` | 引擎核心循环 |
| **Scheduler** | `vllm/v1/core/sched/scheduler.py` | 请求调度器 |
| **GPU Worker** | `vllm/v1/worker/gpu/worker.py` | GPU 工作进程 |
| **GPU ModelRunner** | `vllm/v1/worker/gpu/model_runner.py` | 模型执行器 |
| **InputBatch** | `vllm/v1/worker/gpu/input_batch.py` | 输入批次管理 |

### 请求生命周期

| 文件 | 核心类 | 说明 |
|------|--------|------|
| `vllm/v1/request.py:58` | `Request` | 请求对象 |
| `vllm/v1/request.py:295` | `RequestStatus` | 状态枚举: WAITING → RUNNING → FINISHED |
| `vllm/v1/core/sched/request_queue.py:75` | `FCFSRequestQueue` | FIFO 队列 |
| `vllm/v1/core/sched/request_queue.py:131` | `PriorityRequestQueue` | 优先级队列 |
| `vllm/v1/core/sched/output.py:179` | `SchedulerOutput` | 调度输出 |
| `vllm/v1/outputs.py:26` | `LogprobsLists`, `LogprobsTensors` | 输出数据结构 |

### 抢占策略 (`scheduler.py:956`)
```python
def _preempt_request(self, request, timestamp):
    self.kv_cache_manager.free(request)      # 释放 KV Cache
    request.status = RequestStatus.PREEMPTED  # 标记抢占
    request.num_computed_tokens = 0           # 重置 (Recompute 策略)
    self.waiting.prepend_request(request)     # 返回等待队列头部
```

### 配置体系

| 配置 | 文件 | 说明 |
|------|------|------|
| `VllmConfig` | `vllm/config/vllm.py` | 顶层配置聚合 |
| `ModelConfig` | `vllm/config/model.py` | 模型配置 |
| `CacheConfig` | `vllm/config/cache.py` | 缓存配置 |
| `SchedulerConfig` | `vllm/config/scheduler.py` | 调度配置 |
| `ParallelConfig` | `vllm/config/parallel.py` | 并行配置 |
| `SpeculativeConfig` | `vllm/config/speculative.py` | 投机解码配置 |
| `KVTransferConfig` | `vllm/config/kv_transfer.py` | KV 传输配置 |
| `CompilationConfig` | `vllm/config/compilation.py` | 编译优化配置 |

---

## 技术总览表

| 技术领域 | 关键技术 | 核心文件 |
|----------|----------|----------|
| **内存管理** | PagedAttention, Block 管理 | `csrc/attention/`, `v1/core/block_pool.py` |
| **批处理** | Continuous Batching, Chunked Prefill | `v1/core/sched/scheduler.py` |
| **缓存** | Prefix Caching, KV Cache 量化 | `v1/core/kv_cache_*.py`, `config/cache.py` |
| **投机解码** | Eagle, Medusa, N-Gram, Draft Model, Suffix Decoding | `v1/spec_decode/` |
| **注意力** | Flash/FlashInfer/Triton/MLA/Tree/Flex | `v1/attention/backends/` |
| **采样** | Top-K/P, Temperature, Penalties, Gumbel | `v1/sample/`, `v1/worker/gpu/sample/` |
| **结构化输出** | XGrammar, Guidance, Outlines | `v1/structured_output/` |
| **并行** | TP, PP, DP, EP | `distributed/` |
| **PD 分离** | KV Transfer, Offloading | `distributed/kv_transfer/` |
| **量化** | GPTQ, AWQ, FP8, INT8, MXFP4, Marlin | `model_executor/layers/quantization/` |
| **CUDA 内核** | 注意力、激活、LayerNorm、MoE、量化 | `csrc/` |
| **融合算子** | QK-Norm-RoPE, Activation+Quant | `csrc/fused_*.cu` |
| **位置编码** | RoPE (14 变体), ALiBi | `model_executor/layers/rotary_embedding/` |
| **MoE** | 专家并行, EPLB 负载均衡 | `distributed/eplb/`, `csrc/moe/` |
| **LoRA** | 低秩适配 | `lora/` |
| **多模态** | VLM 支持, 编码器缓存 | `multimodal/`, `v1/core/encoder_cache_manager.py` |
| **编译优化** | CUDA Graph, torch.compile | `compilation/`, `config/compilation.py` |
