# vLLM KVCache 与 PagedAttention 源码剖析

> 代码基线：vLLM `v0.32.1rc0-466-ge4a5b55373`。
> 文中 `path:line` 对应这一版本源码。本仓库 [`examples/vllm_kv_cache/upstream/`](./examples/vllm_kv_cache/upstream) 是 vLLM **v0.11.0** 的裁剪快照，行号与部分实现不同（例如 `KVCacheBlock` 在 0.11.0 位于 `kv_cache_utils.py:170`），对照阅读时请以符号名搜索为准。

---

## 0. 一句话结论

**KV cache 不是按请求预留的。** 启动时按显存总量切出一个全局 block 池，请求来了才按 `ceil(当前token数 / block_size)` **增量**领块，用完按引用计数归还。
每请求真正"预留"的只有 **block table 的一行**（`int32 × ceil(max_model_len/block_size)`）和 slot_mapping 缓冲，量级是 MiB，不是 GiB。

---

## 1. 三个问题的直接回答

### 1.1 是预留的吗？

| 对象 | 是否预留 | 位置 |
|---|---|---|
| KV 页面（真正的大头） | **否**，全局池 + 按需增量分配 | `BlockPool.get_new_blocks` (`vllm/v1/core/block_pool.py:666`) |
| block table 行 | **是**，`max_num_reqs × max_num_blocks_per_req` 一次性开 | `BlockTable.__init__` (`vllm/v1/worker/block_table.py:49`) |
| slot_mapping | **是**，`max_num_batched_tokens` 个 int64 | 同上 (`block_table.py:85`) |

量化一下（`max_model_len=32768, block_size=16, max_num_reqs=256`）：

```
block table = 256 × 2048 × 4 B = 2 MiB
KV 池       = 50 GiB
metadata 占比 = 2 MiB / 50 GiB ≈ 0.004%
```

所以 vLLM 的"预留"已经缩到只剩元数据，KV 数据本身是纯按需。

### 1.2 和什么相关？

```
                    ┌ 可用显存 = gpu_memory_utilization × 总显存
                    │            − 权重
                    │            − 峰值激活（profile 实测）
                    │            − CUDA graph 预留
总块数 num_blocks = ┘ ─────────────────────────────────────────
                     block_size × H_kv × (d_k + d_v) × dtype_size × 注意力层数

每请求占块数 = ceil(该请求 token 数 / block_size)   ← 生成过程中单调增长
每请求上限   = ceil(max_model_len / block_size)      ← 只限制 block table 宽度
```

### 1.3 怎么做的？

三层：

```
物理层   一块 int8 大 buf，as_strided 成 [L, B, H, N, C]
   ↓
管理层   BlockPool：全局 KVCacheBlock 数组 + 双向链表空闲队列 + ref_cnt + 前缀 hash
   ↓
映射层   block_table[req][逻辑块号] = 物理块号   （GPU int32 张量）
         slot_mapping[token]        = 物理块号×block_size + 块内偏移
```

---

## 2. 启动期：显存 → num_blocks

### 2.1 可用显存

`vllm/v1/worker/gpu_worker.py:641` `determine_available_memory()` 做一次 dummy profile run，然后：

```python
# vllm/v1/worker/gpu_worker.py:747
self.available_kv_cache_memory_bytes = (
    self.requested_memory
    - profile_result.non_kv_cache_memory
    - cudagraph_memory_estimate_applied
)
```

`requested_memory = gpu_memory_utilization × 总显存`。`non_kv_cache_memory` 是权重 + 峰值激活的实测值。

### 2.2 每块多少字节

`vllm/v1/kv_cache_interface.py:582`：

```python
@property
def page_size_bytes(self) -> int:
    if self.page_size_padded is not None:
        ...
    return self.unpadded_page_size_bytes

@property
def unpadded_page_size_bytes(self) -> int:                     # :578
    return self.num_heads * self.num_states * self.state_content_size_bytes

@property
def state_content_size_bytes(self) -> int:                     # :571
    if self.state_content_bytes is not None:
        return self.state_content_bytes
    return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)
```

`num_states = block_size`（普通注意力），`num_heads = num_kv_heads`。展开：

$$
\text{page\_size} = \underbrace{b}_{\text{block\_size}} \times H_{kv} \times (d_k + d_v) \times \text{dtype}
$$

注意 **K 和 V 是打包在同一个 token 的连续字节里的**（`d_k + d_v`），不是两个独立张量。这是新布局 `[L,B,H,N,C]` 的 C 维。

每块（跨所有注意力层）的字节数由 `_get_kv_cache_bytes_per_block` (`vllm/v1/core/kv_cache_planning.py:574`) 取**最大 group** 的层求和：

```python
bytes_per_block = max(
    sum(spec.page_size_bytes for layer_name in group.layer_names)
    for group in kv_cache_groups
)
```

### 2.3 块数

```python
# vllm/v1/core/kv_cache_planning.py:681
num_blocks = available_memory // bytes_per_block
num_blocks = may_override_num_blocks(vllm_config, num_blocks)   # :682
size = bytes_per_block * num_blocks
```

两个手动旋钮可以直接改这里：`--kv-cache-memory-bytes`（跳过 profile）和 `--num-gpu-blocks-override`（`kv_cache_planning.py:242`）。

### 2.4 数值验证

**真实模型**（`block_size=16, H_kv=8, d=128, fp16, L=80`）：

```
每层每块 = 16 × 8 × (128+128) × 2 B = 65,536 B = 64 KiB
每块     = 64 KiB × 80 = 5 MiB
块数     = 50 GiB / 5 MiB = 10,240
token 容量 = 10,240 × 16 = 163,840
```

**TinyToy**（`block_size=4, H_kv=2, d=2, fp16, L=2`，见课程）：

```
每层每块 = 4 × 2 × (2+2) × 2 B = 64 B
每块     = 64 B × 2 = 128 B          ← 与课程「每 block 128 B」一致
块数     = 1024 B / 128 B = 8
```

同一个公式，两套数字都对上了。

---

## 3. 物理层：一块 int8，切 5 维视图

### 3.1 分配

`vllm/v1/worker/utils.py:564 allocate_kv_cache()`：

```python
sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
assert len(sizes) == 1, "KV cache tensors must share one backing allocation."
raw_size = sizes.pop()
buf = torch.zeros(buf_size, dtype=torch.int8, device=device)   # ← 唯一的真实分配
```

**整个模型的 KV cache 就是这一个 `int8` 平板。** 所有层、所有块、K/V 都是它的 strided view，不产生第二次分配。

### 3.2 视图

`vllm/v1/kv_cache_interface.py:403 create_kv_cache_views()` 用 `torch.as_strided` 把平板解释成逻辑 5 维：

```
逻辑 shape = [L, B, H, N, C]
             L = 层数
             B = num_blocks
             H = num_kv_heads
             N = block_size          （即 block 内 token 槽位数）
             C = (d_k + d_v) × dtype_size   （一个 token 的 K|V 字节）
```

```python
logical_shape = (num_layers, *shape_bytes)
strides = compute_layout_strides(spec, num_blocks, num_layers, layout, ...)
view_5d = torch.as_strided(raw, size=logical_shape, stride=strides, ...)
views = [view_5d[l].view(dtype) for l in range(num_layers)]
```

### 3.3 物理排列

`vllm/v1/kv_cache_layout.py:15` 定义了 6 种排列，值是 `[L,B,H,N,C]` 物理轴顺序：

```python
LBHNC = (0, 1, 2, 3, 4)  # [L, B, H, N, C] (identity)
LBNHC = (0, 1, 3, 2, 4)  # [L, B, N, H, C]   ← HND/ NHD 的传统写法
LHBNC = (0, 2, 1, 3, 4)
BLHNC = (1, 0, 2, 3, 4)
BLNHC = (1, 0, 3, 2, 4)
BHLNC = (1, 2, 0, 3, 4)
```

选哪个由后端上报、`resolve_kv_cache_layout` (`vllm/v1/attention/backends/utils.py:292`) 择优，对上层透明。**上层只认 `[L,B,H,N,C]` 逻辑轴 + stride**，所以本文后面的寻址不依赖具体排列。

关键推论：`N`（block 内 token）和 `H`（头）谁在前，决定了"写一个 token"是连续还是分片：

- `LBNHC`（N 在 H 前）：一个 token 的 `H×C` 字节连续 → 写入合并
- `LBHNC`（H 在 N 前）：一个 token 是 H 段碎片，每段 `C` 字节 → 读取按头归约时天然友好

---

## 4. 管理层：BlockPool

`vllm/v1/core/block_pool.py:136`：

```python
self.blocks: list[KVCacheBlock] = [
    KVCacheBlock(idx, pool=self) for idx in range(num_gpu_blocks)
]
self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)   # 双向链表
self.cached_block_hash_to_block = BlockHashToBlockMap()      # 前缀 -> 块
self.null_block = self.free_block_queue.popleft()            # 占位块 id=0
```

三种状态，全看 `ref_cnt` 和 `block_hash`：

| ref_cnt | block_hash | 含义 |
|---|---|---|
| >0 | 任意 | 正在被某请求持有 |
| 0 | 有 | 前缀缓存命中候选，在链表尾部（LRU 淘汰） |
| 0 | 无 | 纯空闲，在链表头部（LIFO 复用，缓存友好） |

分配 (`block_pool.py:666`)：

```python
def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
    if num_blocks > self.get_num_free_blocks():
        raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
    ret = self.free_block_queue.popleft_n(num_blocks)
    for block in ret:
        self._maybe_evict_cached_block(block)   # 清掉旧 hash
        block.ref_cnt += 1
    return ret
```

释放 (`block_pool.py:776`)：

```python
for block in ordered_blocks:
    block.ref_cnt -= 1
    if block.ref_cnt == 0:
        if block.block_hash is None or not self.enable_caching:
            blocks_to_evict_first.append(block)    # 无 hash → LIFO，插回队头
        else:
            blocks_to_evict_last.append(block)     # 有 hash → FIFO/LRU，插回队尾
```

共享一个块只做 `ref_cnt += 1`，零拷贝 —— 这就是前缀缓存的底层 (`block_pool.py:752 touch()`)。

---

## 5. 每请求分配：增量公式

调用链：`Scheduler` → `KVCacheManager.allocate_slots` (`kv_cache_manager.py:378`) → `SingleTypeKVCacheManager.get_num_blocks_to_allocate` (`single_type_kv_cache_manager.py:176`)。

核心三行：

```python
num_required_blocks = cdiv(num_tokens, self.block_size)          # :214
num_req_blocks      = len(self.req_to_blocks.get(request_id, ()))
...
return max(num_required_blocks - num_req_blocks, 0)              # :236 快速路径
                                                             # :246 通用路径同理
```

含义：**"这个请求一共需要 N 块" 减去 "它已经持有 M 块" = "这次只要新领 N-M 块"。**

所以一个请求从 0 长到 20 token（`block_size=16`）：

| 时刻 | token 数 | `cdiv(n,16)` | 已持有 | 本次新领 |
|---|---|---|---|---|
| prefill 完 | 16 | 1 | 0 | **1** |
| 生成第 17 个 | 17 | 2 | 1 | **1** |
| 生成到 20 | 20 | 2 | 2 | 0 |

**只有跨块边界那一步才真的向 `BlockPool` 要内存。** 其余 decode step 只写已有块的空槽。

---

## 6. 写入路径：先算 slot，再写

### 6.1 slot_mapping 的生成

`vllm/v1/worker/block_table.py:320` 的 Triton kernel：

```python
virtual_block_indices = pos // virtual_block_size
virtual_block_offsets = pos - virtual_block_indices * virtual_block_size
...
block_numbers = tl.load(block_table_ptr + row_offset + virtual_block_indices, ...)
slot_ids = block_numbers * KV_CACHE_BLOCK_SIZE + local_block_offsets
```

（`virtual_*` / `local_*` 是给 CP/DCP 分片用的；单机单卡时 `virtual == local`，退化成：）

```
slot = block_table[req][pos // block_size] * block_size + (pos % block_size)
```

这一步把**逻辑 token 位置**翻译成**全局 slot 号**，只在 CPU 侧调度时做一次。

### 6.2 写 KV

`vllm/v1/attention/ops/paged_attn.py:32`：

```python
@staticmethod
def write_to_paged_cache(key, value, key_cache, value_cache,
                         slot_mapping, kv_cache_dtype, k_scale, v_scale,
                         interleaved_v):
    ops.reshape_and_cache(key, value, key_cache, value_cache,
                          slot_mapping.flatten(), kv_cache_dtype,
                          k_scale, v_scale, interleaved_v)
```

`csrc/cache_kernels.cu:266 reshape_and_cache_kernel`：

```cuda
const int64_t slot_idx = slot_mapping[token_idx];
if (slot_idx < 0) return;                       // 填充位跳过
const int64_t block_idx    = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;

cache_t* key_dst =
    key_cache + block_idx  * num_heads * h_block_count * block_size * x
              + head_idx   * h_block_count * block_size * x
              + h_block    * block_size * x
              + block_offset * x;
```

**注意：store kernel 不读 block_table。** 它只做一次 `/` 和 `%`。block_table → slot 的那一跳在 6.1 已经算完了。这是 vLLM 把"间址"从 kernel 里挪出去的关键设计，代价是一次 `max_num_tokens` 大小的额外 kernel。

---

## 7. 读取路径：PagedAttention decode kernel

decode 要遍历**整个历史** KV，所以 kernel 里必须真的查 block_table。

`vllm/v1/attention/ops/chunked_prefill_paged_decode.py` 统一入口，按后端分发到 `ops.paged_attention_rocm(...)` / FlashAttention / Triton。以自定义 kernel 为例，`csrc/rocm/attention_kernels.cuh:464`：

```cuda
const int num_seq_blocks = DIVIDE_ROUND_UP(seq_len, BLOCK_SIZE);
const int last_seq_block = num_seq_blocks - 1;

const int* block_table_seq = block_tables + seq_idx * max_num_blocks_per_seq;

int kphysical_block_number[TLOOP];
for (int token_depth = 0; token_depth < TLOOP; token_depth++) {
    const int klocal_token_idx   = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
    const int kglobal_token_idx  = partition_start_token_idx + klocal_token_idx;
    const int kblock_idx         = (kglobal_token_idx < seq_len)
                                     ? kglobal_token_idx / BLOCK_SIZE
                                     : last_seq_block;
    kphysical_block_number[token_depth] = block_table_seq[kblock_idx];   // ← 间址
}

constexpr int KX = 16 / sizeof(cache_t);        // 16 B 的 K 元素个数
for (int token_depth = 0; token_depth < TLOOP; token_depth++) {
    const int64_t kblock_number = static_cast<int64_t>(kphysical_block_number[token_depth]);
    const cache_t* k_ptr2 = k_ptr + kblock_number * kv_block_stride;     // ← 跳到物理块
    const int kphysical_block_offset = klocal_token_idx % BLOCK_SIZE;
    const cache_t* k_ptr3 = k_ptr2 + kphysical_block_offset * KX;        // ← 块内偏移
    ...
}
```

整个 paged attention 的全部"魔法"就是这两行：

```
k_block  = block_table[seq][token_idx / BLOCK_SIZE]
k_offset = (token_idx % BLOCK_SIZE) * KX
ptr      = k_base + k_block * kv_block_stride + k_offset
```

其余都是标准的 QKᵀ → softmax → PV，与传统 attention 无异。区别只在 K/V 的地址是查表来的，而不是 `base + i*stride`。

### 7.1 `kv_block_stride` 从哪来

就是 §3 里 `[L,B,H,N,C]` 的 stride。对 `LBHNC` 排列、单层视图 `[B,H,N,C]`：

```
kv_block_stride = H × N × C              （一个块的字节数）
kv_head_stride  = N × C
token 内偏移     = token_slot × C
```

C 维按 `state_content_size_bytes` 打包：前 `d_k` 个元素是 K、后 `d_v` 个是 V（具体排布由后端约定，见 `state_content_bytes` / `num_head_slots`）。这就是为什么新布局只需要一份 `state_content_size_bytes` 就同时描述了 K 和 V。

---

## 8. 共享与 COW

前缀命中时 `BlockPool.get_cached_block` (`block_pool.py:198`) 直接返回**同一个** `KVCacheBlock`，调度器把它塞进新请求的 block_table：

```
A.block_table = [0, 1]
B.block_table = [0, 1, 5]     ← 前两块物理上就是 A 的那两块
```

写保护由 `is_block_writable` (`block_pool.py:772`) 判断：

```python
return not block.is_null and block.ref_cnt == 1 and block.block_hash is None
```

不满足就复制一块再写（copy-on-write），对应 `allocate_slots` 里的 `delay_cache_blocks` / 部分块逻辑。

---

## 9. 与 TinyToy 的对照

| 项 | TinyToy（课程） | vLLM 真实 | 是否同一公式 |
|---|---|---|---|
| 每块 token 数 | 4 | 16（`DEFAULT_BLOCK_SIZE`, `config/cache.py:182`） | — |
| 每块字节（单层） | 64 B | 64 KiB | `b × H_kv × (d_k+d_v) × dtype` ✅ |
| 每块字节（全层） | 128 B | 5 MiB | × L ✅ |
| 块数 | 1024/128 = 8 | 50 GiB/5 MiB = 10,240 | `avail // bytes_per_block` ✅ |
| token 容量 | 32 | 163,840 | `num_blocks × b` ✅ |
| 逻辑块号→物理块号 | `block_table[req][pos//b]` | 同 | ✅ |
| 块内偏移 | `pos % b` | 同 | ✅ |

**TinyToy 就是 vLLM 去掉工程细节后的最小复现。**

---

## 10. 代码索引

| 功能 | 位置 |
|---|---|
| 可用显存 profile | `vllm/v1/worker/gpu_worker.py:641` |
| 可用显存公式 | `vllm/v1/worker/gpu_worker.py:747` |
| 每块字节 | `vllm/v1/kv_cache_interface.py:578` `unpadded_page_size_bytes` |
| 每块字节（跨层 max） | `vllm/v1/core/kv_cache_planning.py:574` |
| 块数 | `vllm/v1/core/kv_cache_planning.py:681` |
| 块数覆盖 | `vllm/v1/core/kv_cache_planning.py:242` |
| 唯一一次分配 | `vllm/v1/worker/utils.py:564` |
| 5D 视图 | `vllm/v1/kv_cache_interface.py:403` |
| 布局枚举 | `vllm/v1/kv_cache_layout.py:15` |
| 布局解析 | `vllm/v1/attention/backends/utils.py:292` |
| 块池 | `vllm/v1/core/block_pool.py:136` |
| 领块 | `vllm/v1/core/block_pool.py:666` |
| 还块 / LRU | `vllm/v1/core/block_pool.py:776` |
| 引用计数 +1 | `vllm/v1/core/block_pool.py:752` |
| 增量块数 | `vllm/v1/core/single_type_kv_cache_manager.py:214` |
| 分配入口 | `vllm/v1/core/kv_cache_manager.py:378` |
| block table 缓冲 | `vllm/v1/worker/block_table.py:49` |
| slot_mapping kernel | `vllm/v1/worker/block_table.py:320` |
| KV 写入 op | `vllm/v1/attention/ops/paged_attn.py:32` |
| KV 写入 kernel | `csrc/cache_kernels.cu:266` |
| paged decode kernel | `csrc/rocm/attention_kernels.cuh:464` |
| 统一 dispatch | `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` |

---

## 11. 容易搞错的四点

1. **"预留"这个词在 vLLM 里只剩元数据。** KV 页面是全局池，请求结束 `ref_cnt--` 就回池；不像 HF 那样给每个请求开 `max_seq_len`。
2. **store 和 load 走两条路。** 写入用预计算的 `slot_mapping`（不查表）；读取用 `block_table`（必须查表）。别以为 attention kernel 每次都从 block_table 开始算。
3. **K 和 V 在 C 维里是相邻的。** `C = (d_k + d_v) × dtype`，不是两个 `[B,H,N,d]` 张量。老版本 `[2, num_blocks, ...]` 的写法现在只是后端兼容视图。
4. **`block_size` 同时是三个东西**：分配粒度、block table 的列含义、kernel 的 `BLOCK_SIZE` 模板参数。改它要同时满足 kernel 约束（`prepare_kernel_block_sizes`, `vllm/v1/worker/utils.py:630`）。
