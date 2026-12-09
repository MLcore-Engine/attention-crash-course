# PagedAttention 内核源码深读

## 先把实现边界钉住

本文固定看 vLLM v0.11.0 的 custom PagedAttention V1/V2 CUDA/HIP 算子。它消费分页 K/V、`block_tables` 和 `seq_lens`，并在 kernel 内完成 attention。

它**不是**第 3 课 V1 + FlashAttention 主路线里的 reader。那条路线调用 `flash_attn_varlen_func`，实际读取由所固定的 FlashAttention fork 实现；本篇的 `paged_attention_v1_kernel` 是另一个 backend/kernel 实现。两者共享分页 KV 的抽象，但 cache layout、调用位置和 CUDA 实现不能混接。

在这个源码版本里，`PagedAttention.forward_decode` 的 Python 分派见 [`paged_attn.py`](../upstream/source/vllm/attention/ops/paged_attn.py#L96)，V1/V2 算子也由上游 [`test_paged_attention`](../upstream/source/tests/kernels/attention/test_attention.py#L133) 直接测试。V1/V2 native op 定义仍注册为 CUDA dispatch；但不能据此推断标准 V1 + FlashAttention 模型执行会调用它们。

## 1. 先看输入数据长什么样

逻辑上，每个请求有一条 token 序列；物理上，它的 K/V 分散在若干 block 中。`block_tables[request, logical_block]` 给出该逻辑块对应的物理块号。注意力 kernel 遍历逻辑块时查表，不必先把所有页复制、拼成连续序列。

这套 custom kernel 使用的 cache layout 是：

```text
K: [num_blocks, num_kv_heads, head_size/x, block_size, x]
V: [num_blocks, num_kv_heads, head_size,   block_size]
x = 16 / sizeof(cache element)
```

例如 BF16 元素为 2 bytes，`x=8`。K 把 head dimension 按 `x` 分组，便于 16-byte 向量访问；V 的 token offset 对固定 head dimension 连续排列，适合按注意力权重对 tokens 做加权累加。这和 FlashAttention 的 NHD/HND view 不同。

Python 的 [`split_kv_cache`](../upstream/source/vllm/attention/ops/paged_attn.py#L57) 把统一 cache 拆成 K/V view，并建立上述形状。配套 writer 是 `reshape_and_cache`，而不是 `reshape_and_cache_flash`；writer/reader 必须使用匹配 layout。

## 2. 从 Python 参数走到 CUDA kernel

调用链分为“算法选择”和“native dispatch”两段：

| 阶段 | 源码位置 | 做什么 |
|---|---|---|
| Python 选择 V1/V2 | [`PagedAttention.forward_decode`](../upstream/source/vllm/attention/ops/paged_attn.py#L96) | 根据 `max_seq_len`、partition 数、batch/head 并行度选择一个 kernel。 |
| Python operator wrapper | [`_custom_ops.paged_attention_v1/v2`](../upstream/source/vllm/_custom_ops.py#L39) | 转发参数到 `torch.ops._C.paged_attention_v1/v2`。 |
| Torch 注册 | [`torch_bindings.cpp`](../upstream/source/csrc/torch_bindings.cpp#L49) | `.def` 声明 schema，`.impl(..., torch::kCUDA, ...)` 把 CUDA dispatch 绑定到 native 函数。 |
| host launcher | [`paged_attention_v1.cu`](../upstream/source/csrc/attention/paged_attention_v1.cu#L46)、`paged_attention_v2.cu` | 从 tensor 取得 pointer/stride，选择 dtype、block size、head size 模板实例并设定 launch grid。 |
| device kernel | [`attention_kernels.cuh`](../upstream/source/csrc/attention/attention_kernels.cuh#L85) | 通过 block table 读取 K/V，算 QK、softmax 和 softmax(V)。 |
| GPU 数值测试 | [`test_attention.py`](../upstream/source/tests/kernels/attention/test_attention.py#L133) | 直接调用 V1/V2，再与逐 token 解页的 reference output 比较。 |

### Python 为什么会选 V1 或 V2

`max_num_partitions` 是 `ceil(max_seq_len / _PARTITION_SIZE)`。本版本的 `_PARTITION_SIZE` 为 512。以下原文只负责做 heuristic，不会进入 attention 数学：

<!-- source: upstream/source/vllm/attention/ops/paged_attn.py:123-136 -->
```python
        output = torch.empty_like(query)
        block_size = value_cache.shape[3]
        num_seqs, num_heads, head_size = query.shape
        max_num_partitions = ((max_seq_len + _PARTITION_SIZE - 1) //
                              _PARTITION_SIZE)
        # NOTE(woosuk): We use a simple heuristic to decide whether to use
        # PagedAttention V1 or V2. If the number of partitions is 1, we use
        # V1 to avoid the overhead of reduction. Also, if the number of
        # sequences or heads is large, we use V1 since there is enough work
        # to parallelize.
        # TODO(woosuk): Tune this heuristic.
        # For context len > 8192, use V2 kernel to avoid shared memory shortage.
        use_v1 = (max_seq_len <= 8192
                  and (max_num_partitions == 1 or num_seqs * num_heads > 512))
```

V1 让每个 sequence/head 的 CTA 处理整段上下文，不需要跨 partition 合并，但 logits 工作区随序列长度增长。V2 把长序列切成 partitions 并行算，额外分配 `tmp_output`、`exp_sums`、`max_logits`，最后再归并。上面的阈值是本版本的启发式，不是 PagedAttention 的数学定义。

## 3. Native operator 如何接上线

Python wrapper 的实质是把参数按 schema 顺序交给 PyTorch dispatcher。`out` 是输出 tensor，输入包括 query、两份 cache、KV head 数、scale、块表和序列长度；V2 另外传入 partial-output 与 softmax 统计工作区。以下是上游 V1 wrapper 的完整函数原文：

<!-- source: upstream/source/vllm/_custom_ops.py:39-65 -->
```python
def paged_attention_v1(
    out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_seq_len: int,
    alibi_slopes: Optional[torch.Tensor],
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    tp_rank: int = 0,
    blocksparse_local_blocks: int = 0,
    blocksparse_vert_stride: int = 0,
    blocksparse_block_size: int = 64,
    blocksparse_head_sliding_step: int = 0,
) -> None:
    torch.ops._C.paged_attention_v1(
        out, query, key_cache, value_cache, num_kv_heads, scale, block_tables,
        seq_lens, block_size, max_seq_len, alibi_slopes, kv_cache_dtype,
        k_scale, v_scale, tp_rank, blocksparse_local_blocks,
        blocksparse_vert_stride, blocksparse_block_size,
        blocksparse_head_sliding_step)
```

注意这里没有做 tensor 运算：它只重排/透传参数并调用注册的 op。注册处把 schema 与实现配对：

<!-- source: upstream/source/csrc/torch_bindings.cpp:49-62 -->
```cpp
  // Attention ops
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  ops.def(
      "paged_attention_v1("
      "    Tensor! out, Tensor query, Tensor key_cache,"
      "    Tensor value_cache, int num_kv_heads, float scale,"
      "    Tensor block_tables, Tensor seq_lens, int block_size,"
      "    int max_seq_len, Tensor? alibi_slopes,"
      "    str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
      "    int tp_rank, int blocksparse_local_blocks,"
      "    int blocksparse_vert_stride, int blocksparse_block_size,"
      "    int blocksparse_head_sliding_step) -> ()");
  ops.impl("paged_attention_v1", torch::kCUDA, &paged_attention_v1);
```

`ops.def` 声明可从 Python 调用的 operator schema；`ops.impl` 注册 CUDA 实现。PyTorch dispatcher 随后进入 host 函数 `paged_attention_v1`。它接收与 schema 对应的 tensor 和标量，并根据 query dtype、KV cache dtype 与 block size 分派模板：

<!-- source: upstream/source/csrc/attention/paged_attention_v1.cu:160-182 -->
```cpp
void paged_attention_v1(
    torch::Tensor& out,    // [num_seqs, num_heads, head_size]
    torch::Tensor& query,  // [num_seqs, num_heads, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor&
        value_cache,       // [num_blocks, num_heads, head_size, block_size]
    int64_t num_kv_heads,  // [num_heads]
    double scale,
    torch::Tensor& block_tables,  // [num_seqs, max_num_blocks_per_seq]
    torch::Tensor& seq_lens,      // [num_seqs]
    int64_t block_size, int64_t max_seq_len,
    const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride, const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step) {
  const bool is_block_sparse = (blocksparse_vert_stride > 1);

  DISPATCH_BY_KV_CACHE_DTYPE(query.dtype(), kv_cache_dtype,
                             CALL_V1_LAUNCHER_BLOCK_SIZE)
}
```

其中宏展开后会选择编译好的 head size / block size 模板版本，并调用 launcher。launcher 从 tensor 取得 stride 和 data pointer；以下代码说明它从 query 与 block table 读取工作维度和首维 stride：

<!-- source: upstream/source/csrc/attention/paged_attention_v1.cu:54-60 -->
```cpp
  int num_seqs = query.size(0);
  int num_heads = query.size(1);
  int head_size = query.size(2);
  int max_num_blocks_per_seq = block_tables.size(1);
  int q_stride = query.stride(0);
  int kv_block_stride = key_cache.stride(0);
  int kv_head_stride = key_cache.stride(1);
```

再将每个 CTA 分配给一个 query head 和一个 sequence：

<!-- source: upstream/source/csrc/attention/paged_attention_v1.cu:77-87 -->
```cpp
  const int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  int padded_max_seq_len =
      DIVIDE_ROUND_UP(max_seq_len, BLOCK_SIZE) * BLOCK_SIZE;
  int logits_size = padded_max_seq_len * sizeof(float);
  int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
  // Python-side check in vllm.worker.worker._check_if_can_support_max_seq_len
  // Keep that in sync with the logic here!
  int shared_mem_size = std::max(logits_size, outputs_size);

  dim3 grid(num_heads, num_seqs, 1);
  dim3 block(NUM_THREADS);
```

`<<<grid, block, shared_mem_size, stream>>>` 是 CUDA kernel launch 语法：grid 中的 CTA 负责不同 head/sequence，block 中的线程合作处理一个 head/query，shared memory 用来暂存 logits 与归约数据，stream 指定异步执行队列。

## 4. 先读 kernel 的工作单位与索引

主计算模板是 `paged_attention_kernel`。它既被 V1 global kernel 调用，也被 V2 global kernel 调用；V1 把 partition 参数设为 0，V2 传入 partition size。kernel 的核心输入形状在参数注释中：

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:85-97 -->
```cpp
__device__ void paged_attention_kernel(
    float* __restrict__ exp_sums,  // [num_seqs, num_heads, max_num_partitions]
    float* __restrict__ max_logits,  // [num_seqs, num_heads,
                                     // max_num_partitions]
    scalar_t* __restrict__ out,  // [num_seqs, num_heads, max_num_partitions,
                                 // head_size]
    const scalar_t* __restrict__ q,       // [num_seqs, num_heads, head_size]
    const cache_t* __restrict__ k_cache,  // [num_blocks, num_kv_heads,
                                          // head_size/x, block_size, x]
    const cache_t* __restrict__ v_cache,  // [num_blocks, num_kv_heads,
                                          // head_size, block_size]
    const int num_kv_heads,               // [num_heads]
    const float scale,
```

注释里的 `scalar_t` 是 query/output 运算类型，`cache_t` 是 cache 存储类型；两者可以因 FP8 cache 而不同。`block_tables` 后面提供逻辑块到物理块映射；`seq_lens` 限定有效 token 范围。`__restrict__` 是编译器的别名提示，不改变张量布局。

kernel 的 grid 以 x 维分 head、y 维分 sequence、z 维分 partition。GQA 时多个 query heads 对应一个 KV head：

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:145-150 -->
```cpp
  const int head_idx = blockIdx.x;
  const int num_heads = gridDim.x;
  const int num_queries_per_kv = num_heads / num_kv_heads;
  const int kv_head_idx = head_idx / num_queries_per_kv;
  const float alibi_slope =
      alibi_slopes == nullptr ? 0.f : alibi_slopes[head_idx];
```

例如 4 个 query heads、2 个 KV heads 时，每个 KV head 服务 2 个 query heads；query head 3 映射到 KV head `3 // 2 = 1`。`seq_idx` 和 `partition_idx` 分别来自 `blockIdx.y` 与 `blockIdx.z`。

每个 CTA 根据 sequence length 算逻辑块数。V1 的一个 partition 覆盖整条序列；V2 则由 `partition_idx` 算出这一 CTA 的 `[start_block_idx,end_block_idx)`。因此 kernel 的 `block_idx` 是**请求内部的逻辑块序号**，不是 GPU 上的物理块号。

## 5. block table 怎样进入 K 的地址

先按逻辑块序号查请求的 block table：

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:252-253 -->
```cpp
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);
```

A 若有块表 `[1,2]`，逻辑块 1 就查出物理块 2。再结合物理块、KV head、块内 token offset 和 K 的分组维度定位数据：

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:268-273 -->
```cpp
        const cache_t* k_ptr =
            k_cache + physical_block_number * kv_block_stride +
            kv_head_idx * kv_head_stride + physical_block_offset * x;
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;
```

`kv_block_stride` 和 `kv_head_stride` 来自真实 tensor strides，而非硬编码的 shape 乘积。`physical_block_offset` 选择 block 内 token；`offset1/offset2` 把 head dimension 拆到 `[head_size/x, x]`。随后 `k_ptr + offset1 * BLOCK_SIZE * x + offset2` 取当前线程负责的向量。FP8 分支会在加载时按 `k_scale` 转回运算类型。

这正是分页的关键：`block_idx` 连续增长，但 `physical_block_number` 可以跳到显存中不同页；kernel 直接用物理页地址取数据，不先 gather 成连续 KV。

## 6. 从 QK 到 softmax，再到 V 加权和

每个 query head 与对应 KV head 的 K 做点积，乘 attention scale，并可加入 ALiBi bias。有效 token 的 logits 写入共享工作区；最后一个不满页中超出 `seq_len` 的 token 不参与最大值归约：

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:287-301 -->
```cpp
      // Compute dot product.
      // This includes a reduction across the threads in the same thread group.
      float qk = scale * Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(
                             q_vecs[thread_group_offset], k_vecs);
      // Add the ALiBi bias if slopes are given.
      qk += (alibi_slope != 0) ? alibi_slope * (token_idx - seq_len + 1) : 0;

      if (thread_group_offset == 0) {
        // Store the partial reductions to shared memory.
        // NOTE(woosuk): It is required to zero out the masked logits.
        const bool mask = token_idx >= seq_len;
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
        // Update the max value.
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
```

softmax 使用 FP32：先减去当前区间最大 logit，再求 exponentials 与分母，最后把每个权重归一化。减最大值是数值稳定处理；不是改变 softmax 结果。

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:328-341 -->
```cpp
  float exp_sum = 0.f;
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    float val = __expf(logits[i] - qk_max);
    logits[i] = val;
    exp_sum += val;
  }
  exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum);

  // Compute softmax.
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    logits[i] *= inv_sum;
  }
  __syncthreads();
```

接下来重新按逻辑块查 V。V layout 让同一 head dimension 的 token 维度相邻；线程把 logits 权重与 V 向量相乘累加。最后一页可能带有未使用槽，代码显式将这些值置零，避免无效槽里的 NaN 污染结果。

<!-- source: upstream/source/csrc/attention/attention_kernels.cuh:389-404 -->
```cpp
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
    L_vec logits_vec;
    from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx -
                                                           start_token_idx));

    const cache_t* v_ptr = v_cache + physical_block_number * kv_block_stride +
                           kv_head_idx * kv_head_stride;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE) {
        const int offset = row_idx * BLOCK_SIZE + physical_block_offset;
        V_vec v_vec;
```

把整段连起来，数学上仍是：

$$
\text{scores}_t = \frac{Q \cdot K_t}{\sqrt{d}} + \text{bias}_t,\qquad
\text{out} = \sum_t \operatorname{softmax}(\text{scores})_t V_t.
$$

分页改变的是 `K_t/V_t` 的地址查找方式，不改变 attention 的数学定义。

## 7. V1 与 V2 的差别

V1 global kernel 对每个 sequence/head 调一次共享的计算模板，模板覆盖该 sequence 的全部有效 block。V2 用 z 维给不同 partition 分配 CTA；每个 partition 运行同一主体，只处理自己那段 token，并保存三个量：局部归一化输出 `o_i`、局部最大 logit `m_i`、局部指数和 `l_i = Σ exp(score - m_i)`。

V2 不能简单平均各 partition 的输出。它先求 `m = max_i m_i`，将各分母缩放到共同基准：`w_i = l_i exp(m_i - m)`，再按 `w_i` 加权合并局部输出：

$$
\text{out} = \frac{\sum_i w_i o_i}{\sum_i w_i}.
$$

上游 reduce kernel 对应的源码是 [`paged_attention_v2_reduce_kernel`](../upstream/source/csrc/attention/attention_kernels.cuh#L562)。其中 `max_logits` 用来得到共同最大值，`exp_sums` 用 `exp(local_max - global_max)` 重缩放，`tmp_out` 按重缩放后的分母权重累加。这保持和对整条序列直接做 softmax 相同的数学结果，只是拆成并行局部计算与稳定归并。

## 8. 怎样验证你读懂了

### CPU 上的地址检查

从仓库根目录运行：

```bash
python3 examples/vllm_kv_cache/lifecycle_demo.py
```

它能检查 block table、position/slot、分页地址与数值读写的关系，但 CUDA kernel 是模拟，不要把通过结果当作 kernel 已运行。

### CUDA 上游 kernel 数值测试

在 Linux/CUDA 机器上，先确保当前 vLLM v0.11.0 checkout 已按上游方式安装/构建，且 Python 导入的是这份 `upstream/source` 对应的扩展。进入 `examples/vllm_kv_cache/upstream/source` 后先列出参数化用例：

```bash
pytest --collect-only -q tests/kernels/attention/test_attention.py::test_paged_attention
```

然后选择收集结果中一个 `v1`、head size `32`、block size `16`、dtype `bfloat16`、cache dtype `auto` 的 node id 运行：

```bash
pytest -q 'tests/kernels/attention/test_attention.py::test_paged_attention[把上一步列出的完整用例名粘贴到这里]'
```

该 test 会实际调用 native kernel，随后由 `ref_single_query_cached_kv_attention` 按 `block_tables[i][j // block_size]` 逐 token 解页，并与标准 attention reference 比较。`v2` 可用相同方法另选一个长序列 case。远端 A800 已通过 `rkc` 完成 CUDA 预检，并通过[小规模真实算子测试](../remote/test_cuda_kv_cache.py)的 10 项检查，包括 513 token 的 V2 两分区归并；复跑命令与误差见[远程 A800 使用说明](../remote/README.md#已通过的-cuda-算子测试)。实际执行的是容器内的 vLLM 0.24.0，不能当作本课 v0.11.0 对应的扩展；固定版本的上游 kernel 测试仍需匹配环境验证。
