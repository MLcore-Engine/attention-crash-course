# Chunked Prefill 原理详解

> 代码基线：vLLM 0.32.x 源码树（与 [vLLM KVCache 与 PagedAttention 源码剖析](./vLLM_KVCache与PagedAttention源码剖析.md) 同一基线）。文中 `path:line` 的行号对应那一版本；本仓库 `examples/vllm_kv_cache/upstream/` 捆绑的是 vLLM v0.11.0，行号会不同，按符号名搜索即可。

## 一、核心思想

### 1.1 问题背景

在传统的 LLM 推理中，prefill 阶段（处理 prompt）和 decode 阶段（生成 tokens）有不同的计算特征：
- **Prefill**: 计算密集型，需要处理所有 prompt tokens 的注意力计算
- **Decode**: 内存密集型，每次只处理一个 token

当遇到长 prompt 时，prefill 会占用大量 GPU 资源，阻塞 decode 请求，导致：
- 高延迟：decode 请求需要等待长 prefill 完成
- 低吞吐量：GPU 利用率不均衡

### 1.2 解决方案

**Chunked Prefill** 将长 prompt 分成多个较小的 chunk，每个 chunk 可以与 decode 请求混合批处理：

```
传统方式:
Step 1: [Long Prefill (1000 tokens)]  # 阻塞，耗时100ms
Step 2: [Decode Req1, Decode Req2]   # 等待

Chunked Prefill:
Step 1: [Decode Req1, Decode Req2, Prefill Chunk1 (256 tokens)]  # 10ms
Step 2: [Decode Req1, Decode Req2, Prefill Chunk2 (256 tokens)]  # 10ms
Step 3: [Decode Req1, Decode Req2, Prefill Chunk3 (256 tokens)]  # 10ms
Step 4: [Decode Req1, Decode Req2, Prefill Chunk4 (232 tokens)]  # 10ms
```

## 二、调度器层面的实现

### 2.1 调度策略

在 `vllm/v1/core/sched/scheduler.py` 中，调度器采用以下策略：

**关键代码位置**：`vllm/v1/core/sched/scheduler.py:227-550`

#### 2.1.1 核心调度逻辑（带详细注释）

```python
# vllm/v1/core/sched/scheduler.py:532-553

# ============================================================
# Chunked Prefill 核心调度逻辑
# ============================================================
else:
    # 计算需要调度的新 tokens 数量
    # 注意：使用 request.num_tokens 而不是 num_prompt_tokens，
    # 因为可能包含已恢复请求的输出 tokens
    num_new_tokens = request.num_tokens - num_computed_tokens
    
    # 如果设置了长 prefill 阈值，限制单次调度的 tokens
    # 这可以防止单个请求占用过多资源
    threshold = self.scheduler_config.long_prefill_token_threshold
    if 0 < threshold < num_new_tokens:
        num_new_tokens = threshold

    # ============================================================
    # 关键判断：是否允许 chunked prefill
    # ============================================================
    # 如果 chunked_prefill 被禁用，且请求需要的 tokens 超过预算，
    # 则无法调度该请求，停止处理（break）
    # 
    # 如果 chunked_prefill 被启用，即使 num_new_tokens > token_budget，
    # 也可以部分调度（只调度 token_budget 个 tokens），
    # 剩余的 tokens 会在后续调度步骤中继续处理
    if (
        not self.scheduler_config.enable_chunked_prefill
        and num_new_tokens > token_budget
    ):
        # Chunked prefill 被禁用，且请求太大无法放入当前批次
        # 停止调度，等待 token_budget 增加或请求变小
        break

    # 限制调度的 tokens 数量不超过当前可用的 token_budget
    # 这是 chunked prefill 的关键：允许部分调度
    # 例如：请求需要 2000 tokens，但 token_budget 只有 1024
    # 则本次只调度 1024 个 tokens，剩余的 976 个在下次调度
    num_new_tokens = min(num_new_tokens, token_budget)
    assert num_new_tokens > 0  # 确保至少调度 1 个 token
```

**代码解释**：
1. **计算新 tokens**：`num_new_tokens = request.num_tokens - num_computed_tokens`
   - `request.num_tokens`：请求的总 tokens（prompt + 已生成的 output）
   - `num_computed_tokens`：已经计算完成的 tokens
   - 差值就是还需要调度的 tokens

2. **阈值限制**：如果设置了 `long_prefill_token_threshold`，会限制单次调度的 tokens
   - 防止单个请求占用过多资源

3. **Chunked Prefill 判断**：
   - **禁用时**：如果 `num_new_tokens > token_budget`，无法调度，直接 `break`
   - **启用时**：即使 `num_new_tokens > token_budget`，也可以部分调度

4. **部分调度**：`num_new_tokens = min(num_new_tokens, token_budget)`
   - 这是 chunked prefill 的核心：允许只调度部分 tokens
   - 剩余的 tokens 会在后续调度步骤中继续处理

```256:387:vllm/v1/core/sched/scheduler.py
        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens[
                                preempted_req.request_id
                            ]
                            req_to_new_blocks.pop(preempted_req.request_id)
                            num_scheduled_tokens.pop(preempted_req.request_id)
                            scheduled_spec_decode_tokens.pop(
                                preempted_req.request_id, None
                            )
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req.request_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            req_to_new_blocks[request.request_id] = new_blocks
            num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1
```

**关键点**：调度器优先处理 RUNNING 请求（decode），然后处理 WAITING 请求（prefill）。

对于 WAITING 请求，关键的分块逻辑在：

```532:553:vllm/v1/core/sched/scheduler.py
                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0
```

**关键逻辑**：
- 如果 `enable_chunked_prefill=False` 且 `num_new_tokens > token_budget`，则停止调度（无法处理大请求）
- 如果 `enable_chunked_prefill=True`，即使 `num_new_tokens > token_budget`，也会调度 `min(num_new_tokens, token_budget)` 个 tokens
- 剩余的 tokens 会在后续调度步骤中继续处理

**关键点**：
- `token_budget` = `max_num_batched_tokens`，限制每个 batch 的总 token 数
- 如果 `enable_chunked_prefill=True`，即使 `num_new_tokens > token_budget`，也会调度 `token_budget` 个 tokens
- 剩余的 tokens 会在后续的调度步骤中处理

### 2.2 状态跟踪

每个请求维护以下状态：
- `num_computed_tokens`: 已经计算完成的 tokens 数量
- `num_tokens`: 总 tokens 数量（prompt + output）
- `num_tokens_with_spec`: 包括 speculative decoding 的 tokens

调度器通过比较这些值来决定还需要调度多少 tokens：

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

如果 `num_new_tokens > 0`，说明还有未处理的 tokens，需要继续调度。

## 三、分块逻辑实现

### 3.1 请求级别的分块

在调度器中，如果 prefill 请求太大，会被分成多个调度步骤：

```python
# vllm/v1/core/sched/scheduler.py:537-552
num_new_tokens = request.num_tokens - num_computed_tokens
threshold = self.scheduler_config.long_prefill_token_threshold
if 0 < threshold < num_new_tokens:
    num_new_tokens = threshold  # 限制单次调度的 tokens

# 如果启用 chunked prefill，允许部分调度
if (
    not self.scheduler_config.enable_chunked_prefill
    and num_new_tokens > token_budget
):
    break  # 禁用时，如果太大则停止

num_new_tokens = min(num_new_tokens, token_budget)  # 限制在预算内
```

**示例**：
- 请求有 2000 个 prompt tokens
- `max_num_batched_tokens = 1024`
- `enable_chunked_prefill = True`

调度过程：
1. 第一次：调度 1024 个 tokens，`num_computed_tokens = 1024`
2. 第二次：调度 976 个 tokens，`num_computed_tokens = 2000`（完成）

### 3.2 Batch 级别的分块

在注意力计算层面，还需要将多个 prefill 请求进一步分块，以适应 workspace 大小。

**关键代码位置**：`vllm/v1/attention/backends/utils.py:966-990`

#### 3.2.1 分块函数实现（带详细注释）

```python
# vllm/v1/attention/backends/utils.py:966-990

def split_prefill_chunks(
    seq_lens_cpu: torch.Tensor,  # 每个 prefill 请求的序列长度（CPU tensor）
                                  # 例如：[500, 300, 400] 表示 3 个请求
    workspace_size: int,          # 每个 chunk 的最大 workspace 大小（tokens）
                                  # 例如：600 表示每个 chunk 最多处理 600 个 tokens
    request_offset: int = 0       # 添加到请求索引的偏移量
) -> list[tuple[int, int]]:
    """
    将 prefill 请求分成多个 chunks，使得每个 chunk 的总序列长度不超过 workspace_size。
    
    这个函数用于 batch 级别的分块：当有多个 prefill 请求时，需要将它们分组，
    使得每组的总 tokens 不超过 workspace 大小，以便在 GPU 上高效处理。
    
    返回：
        一个列表，包含每个 chunk 的边界 (reqs_start, reqs_end)
        例如：[(0, 1), (1, 3)] 表示：
            - Chunk 0: 包含请求 0（索引 0 到 1，不包含 1）
            - Chunk 1: 包含请求 1 和 2（索引 1 到 3，不包含 3）
    """
    chunk_bounds = []  # 存储每个 chunk 的边界
    i, n = 0, len(seq_lens_cpu)  # i: 当前处理的请求索引, n: 总请求数
    
    # 断言：每个请求的序列长度都不能超过 workspace_size
    # 如果超过，说明单个请求太大，无法放入 workspace
    assert torch.all(seq_lens_cpu <= workspace_size).item()

    # 贪心算法：尽可能多地将请求放入每个 chunk
    while i < n:
        start = i  # 当前 chunk 的起始请求索引
        chunk_total = 0  # 当前 chunk 的总 tokens 数
        
        # 尝试将尽可能多的请求添加到当前 chunk
        # 条件：1) 还有未处理的请求 (i < n)
        #       2) 添加下一个请求后，总 tokens 不超过 workspace_size
        while i < n and (chunk_total + (s := seq_lens_cpu[i].item())) <= workspace_size:
            chunk_total += s  # 累加 tokens
            i += 1  # 移动到下一个请求
        
        # 记录当前 chunk 的边界
        # 注意：使用 request_offset 来支持已分块的请求
        chunk_bounds.append((start + request_offset, i + request_offset))
    
    return chunk_bounds
```

**代码解释**：
1. **输入参数**：
   - `seq_lens_cpu`：每个 prefill 请求的序列长度，例如 `[500, 300, 400]`
   - `workspace_size`：每个 chunk 的最大 tokens 数，例如 `600`
   - `request_offset`：请求索引偏移量（用于处理已分块的请求）

2. **贪心算法**：
   - 从第一个请求开始，尽可能多地将请求放入当前 chunk
   - 只要添加下一个请求后总 tokens 不超过 `workspace_size`，就继续添加
   - 当无法添加更多请求时，创建一个新的 chunk

3. **示例**：
   - 输入：`seq_lens_cpu = [500, 300, 400]`, `workspace_size = 600`
   - 过程：
     - Chunk 0: 请求 0 (500 tokens) ≤ 600，可以放入
     - Chunk 1: 请求 1 (300 tokens) + 请求 2 的一部分 (300 tokens) = 600 tokens
     - Chunk 2: 请求 2 的剩余部分 (100 tokens)
   - 输出：`[(0, 1), (1, 3)]`

```966:990:vllm/v1/attention/backends/utils.py
def split_prefill_chunks(
    seq_lens_cpu: torch.Tensor, workspace_size: int, request_offset: int = 0
) -> list[tuple[int, int]]:
    """
    Split the prefill requests into chunks such that the total sequence length
    of each chunk is less than or equal to the workspace size.

    Args:
        seq_lens_cpu: The sequence lengths of the prefill requests on CPU.
        workspace_size: The maximum workspace size (in tokens) per chunk.
        request_offset: The offset to add to the request indices.
    Returns:
        A list of tuples of (reqs_start, reqs_end) representing chunk boundaries.
    """
    chunk_bounds = []
    i, n = 0, len(seq_lens_cpu)
    assert torch.all(seq_lens_cpu <= workspace_size).item()

    while i < n:
        start, chunk_total = i, 0
        while i < n and (chunk_total + (s := seq_lens_cpu[i].item())) <= workspace_size:
            chunk_total += s
            i += 1
        chunk_bounds.append((start + request_offset, i + request_offset))
    return chunk_bounds
```

**算法说明**：
- 使用贪心算法，尽可能多地将请求放入每个 chunk
- 确保每个 chunk 的总 tokens 不超过 `workspace_size`
- 返回每个 chunk 的边界 `(start_idx, end_idx)`

**示例**：
- 3 个 prefill 请求：`[500, 300, 400]` tokens
- `workspace_size = 600`

分块结果：
- Chunk 1: 请求 0 (500 tokens)
- Chunk 2: 请求 1 (300 tokens) + 请求 2 的一部分 (300 tokens)
- Chunk 3: 请求 2 的剩余部分 (100 tokens)

## 四、注意力计算的分块处理

### 4.1 Context Chunking

对于有已计算 context 的 prefill 请求（chunked prefill 的后续 chunk），需要分块处理 context：

```python
# vllm/v1/attention/backends/mla/common.py:806-966
if max_context_len_cpu > 0:
    # 计算每个 chunk 的最大 context 大小
    max_context_chunk = (
        self.chunked_prefill_workspace_size // num_prefills_with_context_cpu
    )
    
    # 计算需要多少个 chunks
    num_chunks = cdiv(max_context_len_cpu, max_context_chunk)
    
    # 为每个 chunk 创建边界
    # 例如：max_context_chunk=256, num_chunks=3, num_prefills=4
    # chunk_starts = [[0,0,0,0], [256,256,256,256], [512,512,512,512]]
    chunk_starts = (
        torch.arange(num_chunks, dtype=torch.int32)
        .unsqueeze(1)
        .expand(-1, num_prefills)
        * max_context_chunk
    )
    chunk_ends = torch.min(
        context_lens_cpu.unsqueeze(0), 
        chunk_starts + max_context_chunk
    )
```

### 4.2 分块注意力计算

在 MLA (Multi-head Latent Attention) 中，分块计算注意力的过程：

**关键代码位置**：`vllm/v1/attention/backends/mla/common.py:1684-1747`

#### 4.2.1 分块注意力计算实现（带详细注释）

```python
# vllm/v1/attention/backends/mla/common.py:1684-1747

def _compute_prefill_context(
    self,
    q: torch.Tensor,                    # 当前 query tokens（新调度的 tokens）
    kv_c_and_k_pe_cache: torch.Tensor,  # 已缓存的 KV（之前 chunks 的 KV cache）
    attn_metadata: MLACommonMetadata,   # 注意力元数据
    k_scale: torch.Tensor,               # K 的缩放因子（用于量化）
):
    """
    计算 prefill 请求的 context 注意力。
    
    对于 chunked prefill，这个方法会：
    1. 将已缓存的 context 分成多个 chunks
    2. 对每个 chunk 计算注意力
    3. 使用 online softmax 合并所有 chunks 的结果
    """
    assert attn_metadata.prefill is not None
    prefill_metadata = attn_metadata.prefill
    assert prefill_metadata.chunked_context is not None

    output = None  # 最终的注意力输出
    iters = len(prefill_metadata.chunked_context.seq_tot)  # chunk 的数量
    workspace = prefill_metadata.chunked_context.workspace  # 临时工作空间
    
    # 遍历每个 context chunk
    for i in range(iters):
        toks = prefill_metadata.chunked_context.seq_tot[i]  # 当前 chunk 的 tokens 数
        
        # ============================================================
        # 步骤 1: 从 KV cache 中 gather 当前 chunk 的 KV
        # ============================================================
        # 从分页的 KV cache 中收集当前 chunk 需要的 KV 到 workspace
        # 这是必要的，因为 KV cache 是分页存储的，需要 gather 才能使用
        ops.gather_and_maybe_dequant_cache(
            src_cache=kv_c_and_k_pe_cache,  # 源：分页的 KV cache
            dst=workspace,                  # 目标：临时工作空间
            block_table=prefill_metadata.block_table,  # 块表（用于定位 KV cache 块）
            cu_seq_lens=prefill_metadata.chunked_context.cu_seq_lens[i],  # 累积序列长度
            token_to_seq=prefill_metadata.chunked_context.token_to_seq[i],  # token 到序列的映射
            num_tokens=prefill_metadata.chunked_context.chunk_total_token[i],  # chunk 的总 tokens
            kv_cache_dtype=self.kv_cache_dtype,  # KV cache 的数据类型
            scale=k_scale,                 # 量化缩放因子
            seq_starts=prefill_metadata.chunked_context.starts[i],  # 每个序列在 chunk 中的起始位置
        )

        # ============================================================
        # 步骤 2: 处理 gather 的 KV
        # ============================================================
        # 从 workspace 中提取 KV 数据
        # workspace 的前半部分是 kv_c_normed（归一化的 KV），
        # 后半部分是 k_pe（位置编码的 K）
        kv_c_normed = workspace[:toks][..., : self.kv_lora_rank]
        k_pe = workspace[:toks][..., self.kv_lora_rank :].unsqueeze(1)

        # 通过投影层生成 K 和 V
        kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # 合并 k_nope 和 k_pe 得到完整的 K
        k = self._concat_k_nope_k_pe(k_nope, k_pe)

        # ============================================================
        # 步骤 3: 计算当前 chunk 的注意力
        # ============================================================
        # 对当前 chunk 计算注意力，得到输出和 softmax 的 log-sum-exp (LSE)
        # LSE 用于后续的 online softmax 合并
        attn_output, attn_softmax_lse = self._run_prefill_context_chunk(
            prefill=prefill_metadata,
            chunk_idx=i,
            q=q,
            k=k,
            v=v,
        )

        # ============================================================
        # 步骤 4: 合并结果（使用 online softmax）
        # ============================================================
        if output is None:
            # 第一个 chunk：直接使用结果
            output = attn_output
            output_lse = attn_softmax_lse
        else:
            # 后续 chunks：需要与之前的结果合并
            # 使用 online softmax 算法正确合并多个 chunks 的注意力结果
            output_tmp = torch.empty_like(output)
            output_lse_tmp = torch.empty_like(output_lse)
            merge_attn_states(
                output=output_tmp,        # 输出：合并后的注意力输出
                output_lse=output_lse_tmp,  # 输出：合并后的 LSE
                prefix_output=output,     # 输入：之前 chunks 的累积结果
                prefix_lse=output_lse,
                suffix_output=attn_output,  # 输入：当前 chunk 的结果
                suffix_lse=attn_softmax_lse,
            )
            output = output_tmp
            output_lse = output_lse_tmp

    return output, output_lse
```

**代码解释**：
1. **Gather KV Cache**：
   - 从分页的 KV cache 中收集当前 chunk 需要的 KV
   - 使用 `block_table` 定位 KV cache 块
   - 将收集的 KV 存储到 `workspace` 中

2. **处理 KV**：
   - 从 workspace 中提取归一化的 KV 和位置编码的 K
   - 通过投影层生成完整的 K 和 V

3. **计算注意力**：
   - 对当前 chunk 计算注意力
   - 返回注意力输出和 softmax 的 LSE（用于合并）

4. **合并结果**：
   - 第一个 chunk：直接使用结果
   - 后续 chunks：使用 `merge_attn_states` 合并
   - `merge_attn_states` 使用 online softmax 算法，确保数学上的正确性

```1684:1747:vllm/v1/attention/backends/mla/common.py
    def _compute_prefill_context(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        k_scale: torch.Tensor,
    ):
        assert attn_metadata.prefill is not None
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata.chunked_context is not None

        output = None
        iters = len(prefill_metadata.chunked_context.seq_tot)
        workspace = prefill_metadata.chunked_context.workspace
        for i in range(iters):
            toks = prefill_metadata.chunked_context.seq_tot[i]
            ops.gather_and_maybe_dequant_cache(
                src_cache=kv_c_and_k_pe_cache,
                dst=workspace,
                block_table=prefill_metadata.block_table,
                cu_seq_lens=prefill_metadata.chunked_context.cu_seq_lens[i],
                token_to_seq=prefill_metadata.chunked_context.token_to_seq[i],
                num_tokens=prefill_metadata.chunked_context.chunk_total_token[i],
                kv_cache_dtype=self.kv_cache_dtype,
                scale=k_scale,
                seq_starts=prefill_metadata.chunked_context.starts[i],
            )

            kv_c_normed = workspace[:toks][..., : self.kv_lora_rank]
            k_pe = workspace[:toks][..., self.kv_lora_rank :].unsqueeze(1)

            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
                -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

            k = self._concat_k_nope_k_pe(k_nope, k_pe)

            attn_output, attn_softmax_lse = self._run_prefill_context_chunk(
                prefill=prefill_metadata,
                chunk_idx=i,
                q=q,
                k=k,
                v=v,
            )

            if output is None:
                output = attn_output
                output_lse = attn_softmax_lse
            else:
                output_tmp = torch.empty_like(output)
                output_lse_tmp = torch.empty_like(output_lse)
                merge_attn_states(
                    output=output_tmp,
                    output_lse=output_lse_tmp,
                    prefix_output=output,
                    prefix_lse=output_lse,
                    suffix_output=attn_output,
                    suffix_lse=attn_softmax_lse,
                )
                output = output_tmp
                output_lse = output_lse_tmp

        return output, output_lse
```

**执行流程**：
1. **Gather KV Cache**：从分页的 KV cache 中 gather 当前 chunk 的 KV 到 workspace
2. **计算注意力**：对当前 chunk 计算注意力，得到 `attn_output` 和 `attn_softmax_lse`
3. **合并结果**：使用 `merge_attn_states` 将当前 chunk 的结果与之前 chunks 的结果合并

### 4.3 Online Softmax 合并

关键点：使用 **online softmax** 算法合并多个 chunk 的注意力结果。

对于标准的 softmax attention：
```
attn = softmax(Q @ K^T / sqrt(d)) @ V
```

当分块计算时，需要合并：
```
attn_chunk1 = softmax(Q @ K1^T / sqrt(d)) @ V1
attn_chunk2 = softmax(Q @ K2^T / sqrt(d)) @ V2
```

使用 online softmax 可以正确合并：
```
merged_attn = merge(attn_chunk1, attn_chunk2)
```

这保证了数学上的正确性，等价于一次性计算所有 context。

## 五、KV Cache 管理

### 5.1 分块 KV Cache 分配

在 chunked prefill 中，KV cache 的分配策略：

```python
# vllm/v1/kv_cache_interface.py:199-214
class ChunkedLocalAttentionSpec(AttentionSpec):
    attention_chunk_size: int
    
    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        # 在 chunked prefill 中，最多分配：
        # - attention_chunk_size 个已计算的 tokens
        # - max_num_batched_tokens 个新调度的 tokens
        num_tokens = min(
            self.attention_chunk_size + max_num_batched_tokens, 
            max_model_len
        )
        return cdiv(num_tokens, self.block_size) * self.page_size_bytes
```

### 5.2 状态跟踪

每个请求在 chunked prefill 过程中，需要跟踪：
- `num_computed_tokens`: 已计算的 tokens（包括之前 chunks）
- `num_scheduled_tokens`: 本次调度的新 tokens
- `seq_len`: 当前序列长度（已计算的 tokens）
- `prefill_len`: 总 prefill 长度

**关键代码位置**：`vllm/v1/worker/gpu/input_batch.py:360-383`

```360:383:vllm/v1/worker/gpu/input_batch.py
    num_rejected_ptr,
    seq_lens_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    is_chunked_prefilling = seq_len < prefill_len

    num_sampled = tl.load(num_sampled_ptr + batch_idx)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
    tl.store(num_sampled_ptr + batch_idx, num_sampled)

    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
    tl.store(num_rejected_ptr + batch_idx, num_rejected)
```

#### 5.2.1 状态跟踪实现（带详细注释）

```python
# vllm/v1/worker/gpu/input_batch.py:360-383
# 这是一个 Triton kernel，在 GPU 上并行执行

@triton.jit
def _get_num_sampled_and_rejected_kernel(
    num_sampled_ptr,      # 输入/输出：每个请求采样的 tokens 数
    num_rejected_ptr,     # 输入/输出：每个请求拒绝的 tokens 数
    seq_lens_ptr,         # 输入：每个请求的当前序列长度
    cu_num_logits_ptr,    # 输入：累积的 logits 数量
    idx_mapping_ptr,      # 输入：batch 索引到请求状态的映射
    prefill_len_ptr,      # 输入：每个请求的 prefill 长度
):
    """
    在 chunked prefill 过程中，判断是否还在 prefill 阶段，
    如果在 prefill 阶段，则不能采样 tokens。
    """
    batch_idx = tl.program_id(0)  # 当前处理的 batch 索引
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)  # 获取请求状态索引

    # 获取当前序列长度和 prefill 长度
    seq_len = tl.load(seq_lens_ptr + batch_idx)           # 当前已计算的 tokens
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)  # 总 prefill tokens
    
    # ============================================================
    # 关键判断：是否还在 chunked prefill 阶段
    # ============================================================
    # 如果 seq_len < prefill_len，说明还在 prefill 阶段
    # 例如：seq_len = 1024, prefill_len = 2000，说明还有 976 个 tokens 未处理
    is_chunked_prefilling = seq_len < prefill_len

    # ============================================================
    # 在 prefill 阶段，不能采样 tokens
    # ============================================================
    # 如果还在 prefill 阶段，将 num_sampled 设置为 0
    # 因为 prefill 阶段只是处理 prompt，不生成输出 tokens
    num_sampled = tl.load(num_sampled_ptr + batch_idx)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
    tl.store(num_sampled_ptr + batch_idx, num_sampled)

    # 同样，在 prefill 阶段，也没有被拒绝的 tokens
    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
    tl.store(num_rejected_ptr + batch_idx, num_rejected)
```

**代码解释**：
1. **状态判断**：
   - `seq_len`：当前已计算的 tokens 数（包括之前 chunks）
   - `prefill_len`：总 prefill tokens 数
   - `is_chunked_prefilling = seq_len < prefill_len`：判断是否还在 prefill 阶段

2. **采样控制**：
   - 在 prefill 阶段，`num_sampled = 0`（不能采样输出 tokens）
   - 只有当 `seq_len == prefill_len` 时，prefill 完成，可以开始 decode

3. **为什么需要这个判断**：
   - 在 chunked prefill 过程中，请求可能已经计算了部分 tokens
   - 但还没有完成整个 prefill，所以不能开始生成输出
   - 这个判断确保只有在 prefill 完成后才开始 decode

## 六、工作空间（Workspace）管理

### 6.1 Workspace 大小计算

```python
# vllm/v1/attention/backends/mla/common.py:499-527
def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
    chunked_prefill_workspace_size = min(
        # 尝试为 8 个完整长度的请求分配空间
        # 或至少每个请求 4 个 pages
        max(
            8 * model_config.max_model_len,
            4 * scheduler_config.max_num_seqs * cache_config.block_size,
        ),
        # 对于长上下文模型，限制为 64k tokens
        64 * 1024,
    )
    
    # 确保至少每个请求 1 个 page
    chunked_prefill_workspace_size = max(
        chunked_prefill_workspace_size,
        scheduler_config.max_num_seqs * cache_config.block_size,
    )
    
    return chunked_prefill_workspace_size
```

### 6.2 Workspace 使用

Workspace 用于临时存储从 KV cache 中 gather 的 context chunks：

```python
# 为每个 prefill 请求分配相等的 workspace
max_context_chunk = (
    self.chunked_prefill_workspace_size // num_prefills_with_context_cpu
)
```

这样可以确保：
- 内存使用可控
- 多个 prefill 请求可以并行处理

## 七、完整流程示例

### 7.1 场景设置

- 请求 A: 2000 tokens 的 prompt
- 请求 B: 正在 decode（已生成 10 tokens）
- `max_num_batched_tokens = 1024`

### 7.2 调度过程

**Step 1: 调度 decode 请求**
```
Batch: [Request B (decode, 1 token)]
token_budget: 1023
```

**Step 2: 调度 prefill 请求的第一部分**
```
Batch: [Request B (decode, 1 token), Request A (prefill, 1023 tokens)]
token_budget: 0
Request A: num_computed_tokens = 1023, num_tokens = 2000
```

**Step 3: 继续调度 prefill 请求**
```
Batch: [Request B (decode, 1 token), Request A (prefill, 977 tokens)]
token_budget: 0
Request A: num_computed_tokens = 2000, num_tokens = 2000 (完成)
```

**Step 4: Prefill 完成，开始 decode**
```
Batch: [Request B (decode, 1 token), Request A (decode, 1 token)]
```

### 7.3 注意力计算

对于 Request A 的 Step 2（处理 1023 个新 tokens，已有 0 个 context）：
- 直接计算：`attention(Q[1023], K[1023], V[1023])`

对于 Request A 的 Step 3（处理 977 个新 tokens，已有 1023 个 context）：
- Chunk 1: 计算新 tokens 与自己的注意力
- Chunk 2: 计算新 tokens 与 context[0:256] 的注意力
- Chunk 3: 计算新 tokens 与 context[256:512] 的注意力
- Chunk 4: 计算新 tokens 与 context[512:768] 的注意力
- Chunk 5: 计算新 tokens 与 context[768:1023] 的注意力
- 合并所有 chunk 的结果

## 八、关键优化点

### 8.1 优先级调度

调度器优先处理 decode 请求，确保低延迟：
```python
# 1. 先调度 RUNNING 请求（decode）
while req_index < len(self.running) and token_budget > 0:
    # ...

# 2. 再调度 WAITING 请求（prefill）
while self.waiting and token_budget > 0:
    # ...
```

### 8.2 动态分块

根据 `max_num_batched_tokens` 动态调整 chunk 大小：
- 较小的值：更好的 inter-token latency (ITL)
- 较大的值：更好的 time to first token (TTFT)

### 8.3 内存效率

通过 workspace 限制，避免一次性加载所有 context：
- 固定大小的 workspace
- 分块 gather 和计算
- 在线合并结果

## 九、完整流程图

### 9.1 调度流程

```
新请求到达 (2000 tokens prompt)
    ↓
调度器检查 token_budget (1024)
    ↓
启用 chunked_prefill?
    ├─ 否 → 等待 token_budget >= 2000
    └─ 是 → 调度 1024 tokens
    ↓
第一次调度：
  - num_computed_tokens = 0
  - num_scheduled_tokens = 1024
  - num_computed_tokens 更新为 1024
    ↓
第二次调度：
  - num_computed_tokens = 1024
  - num_scheduled_tokens = 976
  - num_computed_tokens 更新为 2000 (完成)
    ↓
Prefill 完成，开始 decode
```

### 9.2 注意力计算流程

```
处理第二个 chunk (976 新 tokens + 1024 context)
    ↓
分 context 为多个 chunks (每个最多 256 tokens)
    ↓
Chunk 1: 计算新 tokens 的自注意力
    ↓
Chunk 2: Gather context[0:256], 计算注意力, 合并结果
    ↓
Chunk 3: Gather context[256:512], 计算注意力, 合并结果
    ↓
Chunk 4: Gather context[512:768], 计算注意力, 合并结果
    ↓
Chunk 5: Gather context[768:1024], 计算注意力, 合并结果
    ↓
返回最终合并的注意力输出
```

## 十、所有涉及 Chunked Prefill 的代码位置

### 10.1 配置相关代码

#### 10.1.1 调度器配置

```python
# vllm/config/scheduler.py:78-84

enable_chunked_prefill: bool = True
"""如果为 True，prefill 请求可以根据剩余的 `max_num_batched_tokens` 进行分块。

默认值主要是为了方便测试。
在实际使用中，应该在 `EngineArgs.create_engine_config` 中设置。
"""
```

#### 10.1.2 模型支持检查

```python
# vllm/config/model.py:1689-1725

@property
def is_chunked_prefill_supported(self) -> bool:
    """
    检查模型是否支持 chunked prefill。
    
    支持情况：
    - 生成式模型（decoder）：支持
    - Encoder-decoder 模型：不支持
    - Pooling 模型：
      - encoder_only：不支持
      - decoder + mean/step/cls pooling：不支持
      - decoder + all/last pooling：支持
    """
    attn_type = self.attn_type
    if self.pooler_config is not None:
        # 对于 pooling 模型
        if attn_type == "encoder_only":
            # 双向注意力不支持 chunked prefill
            return False
        elif attn_type == "decoder":
            pooling_type = self.pooler_config.pooling_type.lower()
            if pooling_type in ["mean", "step", "cls"]:
                # 这些 pooling 类型不支持 chunked prefill
                return False
            elif pooling_type in ["all", "last"]:
                # 这些 pooling 类型支持 chunked prefill
                return True
    else:
        if attn_type == "encoder_decoder":
            # Encoder-decoder 模型不支持
            return False
        # 生成式模型支持
        return True
```

### 10.2 KV Cache 管理代码

#### 10.2.1 Chunked Local Attention Spec

```python
# vllm/v1/kv_cache_interface.py:199-214

@dataclass(frozen=True)
class ChunkedLocalAttentionSpec(AttentionSpec):
    """
    用于 chunked local attention 的 KV cache 规格。
    
    在 chunked prefill 中，KV cache 的分配策略是：
    - 最多分配 attention_chunk_size 个已计算的 tokens
    - 加上 max_num_batched_tokens 个新调度的 tokens
    - 但不超过 max_model_len
    """
    attention_chunk_size: int  # 注意力 chunk 大小

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens

        # 在 chunked prefill 中，最多分配：
        # - attention_chunk_size 个已计算的 tokens
        # - 加上 max_num_batched_tokens 个新调度的 tokens
        # - 但不超过 max_model_len
        num_tokens = min(
            self.attention_chunk_size + max_num_batched_tokens, 
            max_model_len
        )

        # 计算所需的内存（以字节为单位）
        return cdiv(num_tokens, self.block_size) * self.page_size_bytes
```

### 10.3 Workspace 管理代码

#### 10.3.1 Workspace 大小计算

```python
# vllm/v1/attention/backends/mla/common.py:499-527

@staticmethod
def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
    """
    确定 chunked prefill 的 workspace 大小。
    
    Workspace 用于临时存储从 KV cache 中 gather 的 context chunks。
    大小需要平衡：
    - 足够大以处理长 context
    - 不能太大以避免内存浪费
    """
    scheduler_config = vllm_config.scheduler_config
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config

    # 计算 workspace 大小
    chunked_prefill_workspace_size = min(
        # 尝试为 8 个完整长度的请求分配空间
        # 或至少每个请求 4 个 pages
        max(
            8 * model_config.max_model_len,
            4 * scheduler_config.max_num_seqs * cache_config.block_size,
        ),
        # 对于长上下文模型，限制为 64k tokens
        # 这样可以避免过度分配内存
        # 64k tokens 的 workspace 大约需要：
        # - KV cache: 2*(576)*(64*1024) = 144MB (假设 576 MLA head dim, fp16)
        # - 上投影的 context: 2*(192*128)*(64*1024) = 3GB (假设 192 QK head dim, 128 heads, fp16)
        64 * 1024,
    )

    # 确保至少每个请求 1 个 page
    chunked_prefill_workspace_size = max(
        chunked_prefill_workspace_size,
        scheduler_config.max_num_seqs * cache_config.block_size,
    )

    return chunked_prefill_workspace_size
```

### 10.4 Context 分块元数据构建

#### 10.4.1 Context Chunk 边界计算

```python
# vllm/v1/attention/backends/mla/common.py:806-966

# 只有当存在已计算的 context 时才需要分块
if max_context_len_cpu > 0:
    # ============================================================
    # 步骤 1: 计算每个 context chunk 的最大大小
    # ============================================================
    # 为每个 prefill 请求分配相等的 workspace
    # 例如：workspace_size = 1024, num_prefills = 4
    #      max_context_chunk = 1024 // 4 = 256
    max_context_chunk = (
        self.chunked_prefill_workspace_size // num_prefills_with_context_cpu
    )

    # 如果使用 AOT 调度，需要对齐到 page_size
    if self.aot_schedule:
        max_context_chunk = round_down(max_context_chunk, self.page_size)

    # 计算需要多少个 chunks
    num_chunks = cdiv(max_context_len_cpu, max_context_chunk)

    # ============================================================
    # 步骤 2: 为每个 chunk 和每个请求计算 context 边界
    # ============================================================
    # 创建 chunk_starts 张量
    # 例如：max_context_chunk = 256, num_chunks = 3, num_prefills = 4
    # chunk_starts = [[0,0,0,0], [256,256,256,256], [512,512,512,512]]
    chunk_starts = (
        torch.arange(num_chunks, dtype=torch.int32)
        .unsqueeze(1)
        .expand(-1, num_prefills)
        * max_context_chunk
    )
    
    # 计算每个 chunk 的结束位置
    chunk_ends = torch.min(
        context_lens_cpu.unsqueeze(0), 
        chunk_starts + max_context_chunk
    )
    
    # 计算每个 chunk 在每个请求中的实际长度
    chunk_seq_lens = (chunk_ends - chunk_starts).clamp(min=0)

    # ============================================================
    # 步骤 3: 计算累积序列长度
    # ============================================================
    cu_seq_lens_cpu = torch.zeros(
        num_chunks, num_prefills + 1, dtype=torch.int32, pin_memory=True
    )
    torch.cumsum(
        chunk_seq_lens, dim=1, out=cu_seq_lens_cpu[:, 1:], dtype=torch.int32
    )
    chunk_total_token = cu_seq_lens_cpu[:, -1]

    # ============================================================
    # 步骤 4: 创建 token 到序列的映射
    # ============================================================
    max_token_num_over_chunk = chunk_total_token.max().item()
    token_to_seq_tensor_cpu = torch.zeros(
        [num_chunks, max_token_num_over_chunk], dtype=torch.int32
    )
    range_idx = torch.arange(num_prefills, dtype=torch.int32)
    for i in range(num_chunks):
        chunk_token_to_seq_tensor = torch.repeat_interleave(
            range_idx, chunk_seq_lens[i]
        )
        chunk_len = chunk_token_to_seq_tensor.shape[0]
        token_to_seq_tensor_cpu[i, :chunk_len] = chunk_token_to_seq_tensor
```

### 10.5 关键代码文件索引

| 功能 | 文件路径 | 关键函数/类 | 行号 |
|------|---------|------------|------|
| 调度器 | `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule()` | 227-550 |
| 分块逻辑 | `vllm/v1/attention/backends/utils.py` | `split_prefill_chunks()` | 966-990 |
| Context 分块 | `vllm/v1/attention/backends/mla/common.py` | `MLACommonMetadataBuilder.build()` | 806-966 |
| 注意力计算 | `vllm/v1/attention/backends/mla/common.py` | `_compute_prefill_context()` | 1684-1747 |
| 状态跟踪 | `vllm/v1/worker/gpu/input_batch.py` | `_get_num_sampled_and_rejected_kernel()` | 360-383 |
| KV Cache | `vllm/v1/kv_cache_interface.py` | `ChunkedLocalAttentionSpec` | 199-214 |
| Workspace 计算 | `vllm/v1/attention/backends/mla/common.py` | `determine_chunked_prefill_workspace_size()` | 499-527 |
| 配置 | `vllm/config/scheduler.py` | `SchedulerConfig.enable_chunked_prefill` | 78-84 |
| 模型支持 | `vllm/config/model.py` | `ModelConfig.is_chunked_prefill_supported` | 1689-1725 |

## 十一、其他关键代码

### 11.1 Online Softmax 合并

#### 11.1.1 merge_attn_states 函数

```python
# vllm/attention/ops/merge_attn_states.py:9-47

def merge_attn_states(
    output: torch.Tensor,           # 输出：合并后的注意力输出 [num_tokens, num_heads, head_dim]
    prefix_output: torch.Tensor,    # 输入：prefix（之前 chunks）的注意力输出
    prefix_lse: torch.Tensor,       # 输入：prefix 的 log-sum-exp [num_heads, num_tokens]
    suffix_output: torch.Tensor,    # 输入：suffix（当前 chunk）的注意力输出
    suffix_lse: torch.Tensor,        # 输入：suffix 的 log-sum-exp
    output_lse: torch.Tensor | None = None,  # 输出：合并后的 log-sum-exp（可选）
) -> None:
    """
    使用 online softmax 算法合并两个注意力状态。
    
    这是 chunked prefill 的关键：当分块计算注意力时，需要正确合并结果。
    
    数学原理：
    对于标准的 softmax attention:
        attn = softmax(Q @ K^T / sqrt(d)) @ V
    
    当分块计算时：
        - prefix: attn_prefix = softmax(Q @ K_prefix^T / sqrt(d)) @ V_prefix
        - suffix: attn_suffix = softmax(Q @ K_suffix^T / sqrt(d)) @ V_suffix
    
    使用 online softmax 可以正确合并：
        merged_attn = merge(attn_prefix, attn_suffix)
    
    这保证了数学上的正确性，等价于一次性计算所有 context。
    
    实现细节：
    - 优先使用 CUDA kernel（如果支持）
    - 否则使用 Triton kernel
    - CUDA kernel 要求 headdim 是 4 或 8 的倍数（取决于数据类型）
    """
    # 检查数据类型是否支持 CUDA kernel
    def supported_dtypes(o: torch.Tensor) -> bool:
        return o.dtype in [torch.float32, torch.half, torch.bfloat16]

    # 检查 headdim 是否支持 CUDA kernel
    # CUDA kernel 要求 headdim 必须是 pack_size 的倍数
    # float32 -> 4, half/bfloat16 -> 8
    def supported_headdim(o: torch.Tensor) -> bool:
        headdim = o.shape[2]  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
        if o.dtype == torch.float32:
            return headdim % 4 == 0
        return headdim % 8 == 0

    # 优先使用 CUDA kernel（更快）
    if (
        current_platform.is_cuda()
        and supported_dtypes(output)
        and supported_headdim(output)
    ):
        from vllm._custom_ops import merge_attn_states
        return merge_attn_states(
            output, prefix_output, prefix_lse, suffix_output, suffix_lse, output_lse
        )
    else:
        # 回退到 Triton kernel（更通用）
        from vllm.attention.ops.triton_merge_attn_states import merge_attn_states
        return merge_attn_states(
            output, prefix_output, prefix_lse, suffix_output, suffix_lse, output_lse
        )
```

**为什么需要 merge_attn_states**：
1. **数学正确性**：
   - 在 chunked prefill 中，context 被分成多个 chunks
   - 每个 chunk 独立计算注意力，得到各自的 softmax 结果
   - 不能简单相加，因为 softmax 是非线性的
   - 需要使用 online softmax 算法正确合并

2. **Online Softmax 原理**：
   - 对于 softmax，我们需要合并两个分布：`softmax([x1, x2])`
   - 如果分别计算 `softmax([x1])` 和 `softmax([x2])`，不能直接合并
   - Online softmax 使用 log-sum-exp (LSE) 来正确合并：
     ```
     merged_lse = log(exp(lse1) + exp(lse2))
     merged_output = (exp(lse1) * output1 + exp(lse2) * output2) / exp(merged_lse)
     ```

3. **性能优化**：
   - 优先使用 CUDA kernel（更快）
   - 如果不支持，回退到 Triton kernel（更通用）

### 11.2 引擎层面的检查

#### 11.2.1 禁用 Chunked Prefill 的检查

```python
# vllm/v1/engine/core.py:124-129

if len(kv_cache_config.kv_cache_groups) == 0:
    # 没有 KV cache 的模型（如 encoder 模型）不支持 chunked prefill
    if vllm_config.scheduler_config.enable_chunked_prefill:
        logger.warning("Disabling chunked prefill for model without KVCache")
        vllm_config.scheduler_config.enable_chunked_prefill = False
```

**说明**：
- 如果模型没有 KV cache（如纯 encoder 模型），自动禁用 chunked prefill
- 因为 chunked prefill 依赖于 KV cache 来存储已计算的 context

### 11.3 平台特定处理

#### 11.3.1 CPU/TPU/XPU 平台

```python
# vllm/platforms/cpu.py:197-201, 348
# vllm/platforms/tpu.py:209
# vllm/platforms/xpu.py:200

# 在这些平台上，chunked prefill 被禁用
if scheduler_config.enable_chunked_prefill:
    logger.warning("Chunked prefill is not supported on CPU/TPU/XPU")
    vllm_config.scheduler_config.enable_chunked_prefill = False
```

**说明**：
- CPU、TPU、XPU 平台不支持 chunked prefill
- 这些平台的实现和优化策略不同

## 十二、总结

Chunked Prefill 的核心思想是**将长 prefill 分解为多个小步骤，与 decode 请求混合批处理**，从而：

1. **降低延迟**：decode 请求不会被长 prefill 阻塞
2. **提高吞吐量**：更好地利用 GPU 的计算和内存资源
3. **平衡负载**：混合计算密集型（prefill）和内存密集型（decode）操作

实现上涉及：
- **调度器**：部分调度和状态跟踪（`scheduler.py`）
- **分块逻辑**：请求级别和 batch 级别的分块（`utils.py`）
- **注意力计算**：分块计算和在线合并（`mla/common.py`）
- **KV Cache 管理**：分块分配和状态跟踪（`kv_cache_interface.py`）

这是一个复杂的系统级优化，需要多个组件的协调配合。通过精心设计的调度策略和分块算法，vLLM 实现了高效的 chunked prefill 功能，显著提升了长 prompt 场景下的性能。

