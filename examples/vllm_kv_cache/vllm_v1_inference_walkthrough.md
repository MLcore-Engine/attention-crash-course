# vLLM 一次推理里的 KV Cache 全流程

> 源码版本：vLLM **v0.11.0**。主线限定为 **V1 engine + 普通 decoder-only Llama + FlashAttention backend + full attention**，不展开 Prefix Caching、Speculative Decoding、DCP、跨卡通信和其他模型变体。注意力 backend 可配置；这里选择一条真实、连贯的调用路径，不代表所有运行都走同一 kernel。
>
> 本地源码快照在 [`upstream/`](upstream/)，各文件保留上游许可证头。CPU 地址映射示例见 [`kv_cache_demo.py`](kv_cache_demo.py)。

## 先看全链路

```text
引擎初始化
  KVCacheConfig
    -> 按 backend 计算 cache shape / stride
    -> 分配空 KV cache 内存
    -> 把每层 cache 绑定到 Attention layer

每个调度 step
  Scheduler.schedule()
    -> 给请求安排本轮要算的 token 数
    -> KVCacheManager.allocate_slots() 分配 block
    -> 输出 block table / request 元数据
  GPUModelRunner._prepare_inputs()
    -> 组装 input_ids、positions、seq_lens、block_table
    -> 计算 slot_mapping
  model(input_ids, positions)
    -> Llama 每层算 Q/K/V，给 Q/K 加 RoPE
    -> Attention.forward()
       -> FlashAttentionImpl.forward()
          -> reshape_and_cache_flash: 把当前 K/V 写入对应 slot
          -> flash_attn_varlen_func: 用 block_table 读取历史和当前 K/V，算 attention
    -> attention output projection、MLP，完成所有层
  compute_logits() -> sampler -> 得到新 token
  Scheduler.update_from_output() -> 把新 token 记入请求
  下一 step 再把新 token 当输入；它的 K/V 此时才会写进 cache
```

最重要的区分：**引擎启动时分配 KV cache 的空内存；请求运行时，模型逐层产生 K/V 并把它写进空槽。** `allocate_slots()` 只安排地址，不负责计算 K/V。

## 0. 引擎启动：先分配空 cache

V1 runner 的 `initialize_kv_cache()` 会建立 attention backend，然后调用 `initialize_kv_cache_tensors()`：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L3974)。后者大致做三件事：

1. `_allocate_kv_cache_tensors()` 按配置申请原始 buffer，源码里用 `torch.zeros(..., dtype=torch.int8)`：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L3758)。这是底层分配方式，不表示模型的 KV 一定以 int8 精度存储。
2. `_reshape_kv_cache_tensors()` 询问 backend 的 `get_kv_cache_shape()`，把 buffer 解释成 backend 需要的 shape、dtype 和 strides：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L3797)。
3. `bind_kv_cache()` 把 per-layer 的 cache tensor 绑定给模型里的 attention layer：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L3914)。

在此处选定的 FlashAttention backend 中，shape 定义为：

```text
逻辑 view: [2, num_blocks, block_size, num_kv_heads, head_size]
索引 0:    0 = K cache, 1 = V cache
```

该 backend 还要求 `block_size` 是 16 的倍数；本目录的 CPU demo 为了手算使用 `block_size=4`，它模拟的是另一条 custom paged layout，不能把 demo 参数当成上述 FlashAttention backend 的配置示例。

见 [flash_attn.py](upstream/vllm/v1/attention/backends/flash_attn.py#L78)。`kv_cache.unbind(0)` 后得到 key cache 和 value cache 两个 view。NHD/HND 会改变实际 strides；HND 不是把整份数据每次运行时 transpose，而是创建符合目标 strides 的 view。K/V cache 是每层一份，block table 里的物理 block 编号供各层对应 cache 使用。

此时 cache 里还没有 prompt 的 K/V。它只是预留好的空页池。

## 1. Scheduler：决定本轮算多少 token，并分配 block

V1 scheduler 没有硬编码“现在是 prefill 阶段”或“现在是 decode 阶段”。它根据请求已有 token 数、已计算 token 数和本轮 token budget 决定调度量：[scheduler.py](upstream/vllm/v1/core/sched/scheduler.py#L179)。

对普通请求，每轮大意是：

```text
本轮待算 token 数 = 请求中尚未计算的 token 数
```

prefill 时可能一次安排很多 prompt token，也可能因 token budget 被切成多轮；稳定 decode 时通常每个请求安排 1 个 token。scheduler 接着调用 [`KVCacheManager.allocate_slots()`](upstream/vllm/v1/core/kv_cache_manager.py#L193)，需要 block 不够时可能暂不调度请求或触发 preemption。block 的实际分配由 KV cache coordinator / block pool 完成。

这里得到的是“这条请求逻辑上可以写哪些 cache block”，还没有算出 K/V 数值。

## 2. GPUModelRunner：把逻辑 token 映射成物理 slot

[`GPUModelRunner._prepare_inputs()`](upstream/vllm/v1/worker/gpu_model_runner.py#L923) 将调度结果变为模型输入和 attention metadata。主要动作：

- 根据每个请求已计算的位置和本轮安排的 token 数，形成 `positions`。
- 取出本轮 `input_ids`。普通 decode 时，新输入通常是上一步采样出的 token。
- 计算 `seq_lens`、`query_start_loc`。后者是 packed batch 中每个请求 query 的起止偏移。
- 从 request block table 计算 `slot_mapping`，并把这些 metadata 传给 backend。

映射逻辑在 [`block_table.py`](upstream/block_table.py#L76)：

```text
logical_block = position // block_size
block_offset  = position % block_size
physical_block = block_table[request, logical_block]
slot = physical_block * block_size + block_offset
```

例如 `block_size=16`，某请求的 block table 是 `[5, 1]`，逻辑位置 `17` 位于逻辑 block `1`、块内偏移 `1`，所以落到物理 block `1` 的 slot `17`。slot 是逻辑线性编号，不是显存字节地址。

runner 在这里调用 `compute_slot_mapping()` 并提交到 GPU：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L1033)。随后把 `slot_mapping`、`block_table`、`seq_lens` 等组装成 `CommonAttentionMetadata`：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L1189)。

## 3. 模型层：K/V 是怎么“生成”的

以 Llama 的一个 decoder layer 为例：[llama.py](upstream/vllm/model_executor/models/llama.py#L103)。

```text
hidden_states
  -> QKVParallelLinear 一次投影
  -> split 成 Q、K、V
  -> RoPE 作用于 Q 和 K
  -> Attention(Q, K, V)
```

对应代码在 [`LlamaAttention.forward()`](upstream/vllm/model_executor/models/llama.py#L210)：

```python
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
```

所以进 cache 的 K 是**已经施加 RoPE 的 K**；V 不做 RoPE。GQA/MQA 时 `num_kv_heads` 可以小于 Q head 数，cache 保存的是 KV heads，而不是每个 Q head 一份 K/V。

模型会对所有 scheduled tokens 做这一步。Prefill 一轮有 $P$ 个 token，就会在每层生成最多 $P$ 份新 K/V；普通 decode 一轮通常只生成当前输入 token 的一份 K/V。

## 4. Attention wrapper：找到该层 cache 和 backend

Llama 调用的 `Attention` wrapper 持有该层的 KV cache、backend 实例和 scale。它从 forward context 取得本轮 metadata 和已绑定的 per-layer cache，再调用 backend 实现；某些编译路径会通过 `unified_attention` custom op 进入同一实现：[layer.py](upstream/vllm/attention/layer.py#L263)、[layer.py](upstream/vllm/attention/layer.py#L319)。

backend 是按平台、dtype、block size 和配置选择的，不是 `Attention` 类自己固定写死。以下继续追踪 V1 的 [`FlashAttentionImpl.forward()`](upstream/vllm/v1/attention/backends/flash_attn.py#L422)。

## 5. 写 cache：只写本轮新 K/V，不重排整份 cache

FlashAttention backend 先把联合 cache 拆成 `key_cache` / `value_cache`，再调用 `reshape_and_cache_flash()`：[flash_attn.py](upstream/vllm/v1/attention/backends/flash_attn.py#L483)。

调用链是：

```text
FlashAttentionImpl.forward
  -> reshape_and_cache_flash (fa_utils.py)
  -> vllm._custom_ops.reshape_and_cache_flash
  -> torch.ops._C_cache_ops.reshape_and_cache_flash
  -> C++ 注册入口
  -> cache_kernels.cu 中的 CUDA kernel
```

对应本地文件：[`fa_utils.py`](upstream/vllm/attention/utils/fa_utils.py#L9)、[`_custom_ops.py`](upstream/vllm/_custom_ops.py#L1605)、[`torch_bindings.cpp`](upstream/torch_bindings.cpp#L676)、[`cache_kernels.cu`](upstream/cache_kernels.cu#L634)。

CUDA kernel 的关键步骤在 [`reshape_and_cache_flash_kernel`](upstream/cache_kernels.cu#L282)：

```text
slot_idx < 0 时跳过（padding）
block_idx    = slot_idx / block_size
block_offset = slot_idx % block_size
key_dst      = key_cache + block_idx * block_stride + block_offset * page_stride
value_dst    = value_cache + block_idx * block_stride + block_offset * page_stride
```

之后根据 stride 判断 layout：

- **NHD**：`[num_blocks, block_size, num_kv_heads, head_size]`，当前 token 的 K/V 在 cache 中是一段连续的 heads/head-dim 数据，可以向量化复制。
- **HND**：`[num_blocks, num_kv_heads, block_size, head_size]`，kernel 按 head 分配 warp，再把每个 head 的 `head_size` 段复制到对应页槽。

代码检查 `head_stride == head_size` 来识别 NHD，并分别执行向量写入或按 head 写入：[cache_kernels.cu](upstream/cache_kernels.cu#L312)。如果 KV cache dtype 是 FP8，写入时还会应用 K/V scale 并转换到 cache dtype；这不是普通 BF16 copy 的同一条数据转换路径。

**此处的 reshape 是“按 slot 和 strides 写到 cache 布局”**。没有对整个历史 cache 做 `reshape()`、transpose 或搬家；每轮只写新 token 对应的 K/V 槽。

## 6. 读 cache 并计算 attention

写入后，同一个 backend 调用 `flash_attn_varlen_func()`，传入：

- 本轮 `query`；
- 整个分层的 `key_cache`、`value_cache`；
- `block_table`，把请求逻辑 block 映射到物理 block；
- `seq_lens`、`query_start_loc`，描述各请求长度和 packed query 边界；
- causal、scale、window 等 attention 参数。

调用点在 [`flash_attn.py`](upstream/vllm/v1/attention/backends/flash_attn.py#L526)。逻辑计算仍是：

$$
S = \frac{QK^\top}{\sqrt{d}},\qquad
O = \operatorname{softmax}(S)V.
$$

FlashAttention kernel 根据 block table 直接从分页 cache 读取需要的 K/V，不必先把所有物理页 gather 成一块连续的 `[batch, heads, sequence, dim]` 张量。Prefill 时 causal mask 让位置 $i$ 不读取未来位置；decode 时 query 通常只有 1 个位置，但要读取此前上下文以及本轮刚写入的 K/V。

一个重要边界：vLLM 这里调用的 `flash_attn_varlen_func` 来自 `vllm_flash_attn` 扩展依赖。vLLM v0.11.0 的 [`vllm_flash_attn.cmake`](upstream/cmake/external_projects/vllm_flash_attn.cmake#L38) 将其固定到 `vllm-project/flash-attention` commit `ee4d25bd84e0cbc7e0b9b9685085fd5db2dcb62a`。vLLM 源码展示了 dispatch、metadata 和 cache 接口；FlashAttention 具体 CUDA 实现不在这个 vLLM tag 的 Python 文件里（仓库该目录只有占位文件）。因此不能把这个调用点说成 kernel 实现本身。

## 7. 所有层结束：logits、sample，再进入下一轮

Attention output 会经过 `o_proj`；decoder layer 接着做 residual、norm 和 MLP：[llama.py](upstream/vllm/model_executor/models/llama.py#L309)。`LlamaModel.forward()` 遍历本 rank 上的所有层：[llama.py](upstream/vllm/model_executor/models/llama.py#L381)。

runner 选出每个请求用于采样的 hidden state，调用 `compute_logits()`，再通过 sampler 得到新 token：[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L2330)、[gpu_model_runner.py](upstream/vllm/v1/worker/gpu_model_runner.py#L2054)。scheduler 的 `update_from_output()` 把采样 token 追加到 request：[scheduler.py](upstream/vllm/v1/core/sched/scheduler.py#L861)。

下一轮时：

1. 新生成的 token 成为模型输入，位置是当前已计算上下文的下一个位置。
2. 每层用该 token 的 hidden state 计算 Q/K/V，给 Q/K 做 RoPE。
3. 新 K/V 写进下一个 paged slot。
4. 当前 Q 通过 block table 读取历史 K/V 和当前 K/V，算出下一 token 的 logits。

因此，普通生成中刚采样出的 token 通常**不会在采样当下立刻写入 KV cache**；它等到下一次作为模型输入被处理时才产生 K/V。若它是结束请求的最后一个输出 token，系统可能不再需要为它计算和缓存 K/V。

## 8. Prefill 与 Decode 对照

| 环节 | 首轮 Prefill | 后续 Decode（普通非 speculative） |
|---|---|---|
| 模型输入 | prompt 的全部或一个 chunk | 上一轮采样的 1 个 token |
| 本轮新 K/V | 每层对所有本轮 prompt tokens 生成 | 每层对当前输入 token 生成 1 份 |
| Cache 更新 | 多个 slot scatter 写入 | 通常只写一个 slot |
| Query 数 | 多个 query positions | 通常 1 个 query position |
| K/V 读取 | causal 地读取各自位置之前的上下文 | 读取该请求完整已缓存上下文 |
| 输出 | 通常从 prompt 最后位置的 logits 采样首个输出 token | 从当前 decode query 的 logits 采样下一个 token |

调度器可以 chunk prefill，并把 prefill/decode 请求混在同一个 step。因此这张表是单请求常见行为，不是调度器保证的 batch 形态。

## 9. 你之前看到的 `paged_attention_kernel` 属于哪条路

本地的 [`attention_kernels.cuh`](upstream/attention_kernels.cuh#L85) 和 [`paged_attention_v1.cu`](upstream/paged_attention_v1.cu) / [`paged_attention_v2.cu`](upstream/paged_attention_v2.cu) 展示了 vLLM 自己的 paged-attention kernel 路径。它的配套 writer 是 `cache_kernels.cu` 中的 `reshape_and_cache_kernel`（不是带 `_flash` 的那个）；K/V 使用为该 kernel 优化的不同布局：

```text
K: [blocks, kv_heads, head_size/x, block_size, x]
V: [blocks, kv_heads, head_size,   block_size]
```

它的 reader 在 `attention_kernels.cuh` 中通过 `block_table[logical_block]` 找物理块，然后加载 K 算 $QK^\top$，再加载 V 做加权和。这是**另一套匹配的 writer + reader**，不能拿它的 K/V strides 去解释 FlashAttention backend 的 NHD/HND cache。源码中相邻的两类实现不是一条连续调用链。

## 本地源码索引

| 阶段 | 文件 | 重点符号 |
|---|---|---|
| block 分配/请求调度 | [`scheduler.py`](upstream/vllm/v1/core/sched/scheduler.py#L179)、[`kv_cache_manager.py`](upstream/vllm/v1/core/kv_cache_manager.py#L193) | `schedule`, `allocate_slots` |
| slot 映射 | [`block_table.py`](upstream/block_table.py#L76)、[`gpu_model_runner.py`](upstream/vllm/v1/worker/gpu_model_runner.py#L923) | `compute_slot_mapping`, `_prepare_inputs` |
| cache 创建/绑定 | [`gpu_model_runner.py`](upstream/vllm/v1/worker/gpu_model_runner.py#L3758) | `_allocate_kv_cache_tensors`, `_reshape_kv_cache_tensors`, `initialize_kv_cache_tensors` |
| QKV 和 RoPE | [`llama.py`](upstream/vllm/model_executor/models/llama.py#L210) | `LlamaAttention.forward` |
| attention wrapper | [`layer.py`](upstream/vllm/attention/layer.py#L263) | `Attention.forward` |
| backend / cache API | [`flash_attn.py`](upstream/vllm/v1/attention/backends/flash_attn.py#L422)、[`fa_utils.py`](upstream/vllm/attention/utils/fa_utils.py#L9)、[`_custom_ops.py`](upstream/vllm/_custom_ops.py#L1605) | `FlashAttentionImpl.forward`, `reshape_and_cache_flash` |
| CUDA cache 写入 | [`torch_bindings.cpp`](upstream/torch_bindings.cpp#L676)、[`cache_kernels.cu`](upstream/cache_kernels.cu#L282) | operator registration, `reshape_and_cache_flash_kernel` |
| FlashAttention 调用 / 外部 kernel pin | [`flash_attn.py`](upstream/vllm/v1/attention/backends/flash_attn.py#L526)、[`vllm_flash_attn.cmake`](upstream/cmake/external_projects/vllm_flash_attn.cmake#L38) | `flash_attn_varlen_func` 的调用接口和依赖 commit |
| 采样与回环 | [`gpu_model_runner.py`](upstream/vllm/v1/worker/gpu_model_runner.py#L2231)、[`scheduler.py`](upstream/vllm/v1/core/sched/scheduler.py#L861) | `execute_model`, `update_from_output` |

## 推荐阅读顺序

1. 先运行 [`kv_cache_demo.py`](kv_cache_demo.py)，看 `slot_mapping=[20,21,22,23,4]` 如何产生分页写入地址。
2. 对照 [`block_table.py`](upstream/block_table.py#L76) 看逻辑位置到物理 slot 的映射。
3. 读 [`llama.py`](upstream/vllm/model_executor/models/llama.py#L210)，确认 K/V 在 attention 前生成、K 在 cache 前已做 RoPE。
4. 读 [`flash_attn.py`](upstream/vllm/v1/attention/backends/flash_attn.py#L483)，先看写 cache，再看调用 attention。
5. 最后分别看 [`cache_kernels.cu`](upstream/cache_kernels.cu#L282) 的 FlashAttention cache writer，以及 [`attention_kernels.cuh`](upstream/attention_kernels.cuh#L85) 的另一条 custom paged reader；对照它们不同的 cache layout。
