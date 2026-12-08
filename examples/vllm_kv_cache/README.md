# vLLM KV Cache 源码逐行学习

先看[学习顺序、练习和运行架构总图](lessons/00-源码深读总路线.md#学习顺序与练习总图)：按图中的 ①～⑥ 读源码并完成对应练习。路线 A 从头追完 KV cache 生命周期，路线 B 单独深入 PagedAttention CUDA kernel。两条路线共享分页 KV 概念，但不是同一条 backend 调用链。

按下面两条路线读。路线 A 跟一个请求从显存规划一直走到写入、读取和释放；这里固定 vLLM v0.11.0、V1 + CUDA + BF16 + full attention。路线 B 深读 custom PagedAttention V1/V2 CUDA kernel。两条路线用到分页 KV 的共同概念，但 cache layout 和执行 kernel 不同，不能当成同一条调用链。

| 路线 | 顺序 | 要弄懂的问题 | 阅读 |
|---|---:|---|---|
| A：KV 生命周期 | 1 | GPU 上的缓存是什么、每块多少字节 | [显存里到底放了什么](lessons/01-显存里到底放了什么.md) |
| A：KV 生命周期 | 2 | 17 个 token 怎样领到块、何时再领块 | [请求怎样领到块](lessons/02-请求怎样领到块.md) |
| A：KV 生命周期 | 3 | position 怎样成为 slot、K/V 怎样写入和被 backend 读取 | [从位置算到显存地址](lessons/03-从位置算到显存地址.md) |
| A：KV 生命周期 | 4 | 前缀怎样共享、请求结束怎样归还和淘汰 | [前缀复用、释放与抢占](lessons/04-前缀复用释放与抢占.md) |
| A：扩展 | 5 | 其他 backend、混合缓存、MLA、量化、迁移及测试入口 | [源码全景与验证](lessons/05-源码全景与验证.md) |
| B：PagedAttention 内核 | 1 | Python wrapper 到 CUDA kernel、页表寻址、QK/softmax/V 和 V2 归并 | [PagedAttention 内核深读](lessons/06-PagedAttention内核深读.md) |
| 单函数热身 | - | 从快照加载并测试 `AttentionSpec.page_size_bytes` | [源码阅读与函数实跑](lessons/01a-AttentionSpec源码实跑.md) |

这一遍固定每块 16 个 token、8 个块号、两层、两个 KV 头、head_dim=32。A 的 17 个输入 token 先领到 1、2 号块，B 复用 A 的第一页、另领尾页，随后追到 A 增长、A/B 结束、C 命中和 D 淘汰。每一步都能在 CPU 运行时看到块表与引用计数。

```bash
python3 examples/vllm_kv_cache/verify_sources.py
python3 examples/vllm_kv_cache/lifecycle_demo.py
```

课程代码块中以 `# ▶` 开头的行是讲解注释，不属于上游源码；`verify_sources.py` 会先剔除这些行，再与固定版本逐字比对。

第二个命令直接从本地原始文件提取并执行上游的 CPU 块池、双向队列及 hash 函数。它用 Python 数组演示 GPU 地址与 K/V 数值，源投影和 CUDA kernel 由教学数据模型表示。本机验证覆盖 CPU 逻辑与地址断言。

两份完整源码快照在 [upstream/source](upstream/source) 和 [upstream/flash-attention](upstream/flash-attention)，共 4,024 个文件。版本、Git blob、SHA-256 和依赖提交记录在 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。本课程沿用现有教程的 v0.11.0，源码行号和行为以该提交为准。

## Step-3.7 模型加载源码

[upstream/step3p7-source](upstream/step3p7-source) 单独保存 vLLM 提交 `ca20f8686a2cc4af5f4362af18e4240cc59e1318` 的 50 个相关原始文件，涵盖模型构造、加载、张量并行头数分配和缓存配置。它是阅读用源码子集，不是可直接安装运行的完整 vLLM；原有 v0.11.0 快照及演示脚本仍使用旧版源码。每个文件的来源、Git blob 和 SHA-256 见[独立校验清单](upstream/step3p7-source/SOURCE_MANIFEST.json)，许可证见 [LICENSE](upstream/step3p7-source/LICENSE)。

| 阅读位置 | 要看的动作 |
|---|---|
| [Step-3.7 模型入口](upstream/step3p7-source/vllm/model_executor/models/step3p7.py#L67) | 按文本配置创建语言子模型 |
| [读取总 KV 头数](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L438) | 将 `config.num_attention_groups` 传给注意力层构造函数 |
| [计算当前 worker 的 KV 头数](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L197) | 读取实际 TP 路数，第 217 行执行 `max(1, 总头数 // TP路数)` |
| [创建 Attention 对象](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L260) | 传入换算后的 `self.num_kv_heads` |
| [收集每层缓存配置](upstream/step3p7-source/vllm/v1/worker/gpu/attn_utils.py#L137) | 新版收集入口 `get_kv_cache_layer_configs` |
| [Attention 生成缓存配置](upstream/step3p7-source/vllm/model_executor/layers/attention/attention.py#L658) | 使用本层头数等属性生成缓存需求 |

这个提交的缓存接口已经重构，不能把这里的调用位置、类型和旧版 `gpu_model_runner.py` 的 `get_kv_cache_spec` 混为同一版本。

## 远程 CUDA 测试入口

已从 `all-projects` 复制 [rkc](remote/rkc) 和[原始使用文档](remote/rkc使用文档.md)。已通过 A800 80GB 上的[真实 CUDA 算子测试](remote/test_cuda_kv_cache.py)：两组长度的 custom/NHD/HND 写入读回与 PagedAttention V1/V2 数值检查共 10 项通过。复跑命令、误差和测试范围见[远程 A800 使用说明](remote/README.md#已通过的-cuda-算子测试)。本次使用已安装的 vLLM 0.24.0；课程固定的 0.11.0 构建仍需匹配版本的独立环境验证。

## 既有的 custom-layout 地址例子

This study follows **vLLM v0.11.0** and contains two deliberately separate
views of paged KV cache. The Python demo models the custom paged-attention
layout; the end-to-end walkthrough follows V1 + FlashAttention. Their cache
layouts and matching readers differ. The `upstream/` directory contains the
corresponding vLLM files with their Apache-2.0 license notices. The Python demo
is an address-mapping model; it does not compile or execute CUDA.

For the full request lifecycle, start with
[`vllm_v1_inference_walkthrough.md`](vllm_v1_inference_walkthrough.md): it
covers cache allocation, scheduling, slot mapping, QKV/RoPE, cache writes,
attention reads, sampling, and the next decode step.

## Start Here

Run the CPU-only demonstration from the repository root:

```bash
python examples/vllm_kv_cache/kv_cache_demo.py
```

The example uses a block size of 4, a block table `[5, 1]`, and five tokens.
Thus logical positions 0-3 occupy physical block 5, and position 4 starts in
physical block 1. Its slot mapping is `[20, 21, 22, 23, 4]`.

## Follow the Source

1. [`upstream/block_table.py`](upstream/block_table.py), `compute_slot_mapping`
   (line 76) computes `slot = physical_block * block_size + offset`.
2. [`upstream/cache_kernels.cu`](upstream/cache_kernels.cu),
   `reshape_and_cache_kernel` (line 217) writes new K/V to the custom layout.
   `reshape_and_cache_flash_kernel` (line 282) writes to the NHD or HND layout.
3. [`upstream/attention_kernels.cuh`](upstream/attention_kernels.cuh),
   `paged_attention_kernel` (line 85) maps logical blocks through the block
   table and reads the K/V values for attention.

## What the Writer Does

The incoming tensors have logical shape:

```text
key, value: [num_tokens, num_kv_heads, head_size]
```

For each token, `slot_mapping` gives the destination slot. CUDA decodes it:

```text
block_idx    = slot_idx / block_size
block_offset = slot_idx % block_size
```

In the custom paged-attention path, the destination layouts are intentionally
different:

```text
K: [num_blocks, num_kv_heads, head_size/x, block_size, x]
V: [num_blocks, num_kv_heads, head_size,   block_size]
```

For a source element `key[token, head, dim]`, let
`x_idx = dim // x` and `x_offset = dim % x`. Its cache coordinates are:

```text
K: [block_idx, head, x_idx, block_offset, x_offset]
V: [block_idx, head, dim,   block_offset]
```

In the CUDA kernel these coordinates become flat addresses. The K index is
equivalent to:

```text
((((block_idx * num_kv_heads + head) * (head_size/x) + x_idx)
   * block_size + block_offset) * x + x_offset)
```

The value index is:

```text
(((block_idx * num_kv_heads + head) * head_size + dim)
  * block_size + block_offset)
```

For BF16, the kernel uses `x = 16 / sizeof(cache_t) = 8`. The K layout keeps
`x` adjacent elements together for vector loads, then places the block's token
offset in the next dimension. The V layout makes token offsets contiguous for
each value dimension, matching the weighted sum over tokens. So “reshape” here
means **scatter each element into a kernel-specific address layout**, not
calling a tensor `reshape()` and not repeatedly transposing the whole cache.

The demo models this exact custom layout with `HEAD_SIZE = X = 8`. It writes
through `slot_mapping`, then reads back by logical position and checks every
K/V element against the original input.

## How the Reader Finds K/V

`paged_attention_kernel` iterates over the request's logical blocks. For each
logical block index, it gets `physical_block_number = block_table[block_idx]`.
The token's offset inside that block plus the KV head selects the cached data.
The K pointer arithmetic in the source follows the layout above; V reads use
`row_idx * BLOCK_SIZE + physical_block_offset` for each output dimension.

The mathematical operation remains:

```text
scores = Q @ K.T / sqrt(head_size)
output = softmax(scores) @ V
```

Only the address translation changes. There is no need to concatenate paged
blocks into one contiguous sequence first. The demo also shows GQA mapping:
with 4 query heads and 2 KV heads, query head 3 reads KV head
`3 // (4 // 2) = 1`.

## Important: There Is More Than One Layout

Do not mix the writer and reader from different backends:

- The custom `reshape_and_cache_kernel` layout above matches
  `attention_kernels.cuh`'s `paged_attention_kernel`.
- `reshape_and_cache_flash_kernel` instead supports **NHD**
  `[blocks, block_size, heads, head_size]` and **HND**
  `[blocks, heads, block_size, head_size]`. The selected FlashAttention kernel
  consumes that backend's layout. It does not use the custom K/V layout above.

This is why “the vLLM KV cache shape” has no single universal answer: inspect
the selected attention backend and its matching cache writer/reader.

## Companion Source-Reading Notes

Four Chinese deep-dives live at the repository root. They are based on a
**vLLM 0.32.x** source tree, so their `path:line` references do not line up
with the **v0.11.0** snapshot in `upstream/`; search by symbol name instead.

- [`vLLM_KVCache与PagedAttention源码剖析.md`](../../vLLM_KVCache与PagedAttention源码剖析.md):
  `num_blocks` derivation, physical view, `BlockPool`, incremental allocation,
  slot writes, and attention reads.
- [`Chunked_Prefill_原理详解.md`](../../Chunked_Prefill_原理详解.md):
  scheduler-level and batch-level chunking, plus context chunking.
- [`vllm_architecture_analysis.md`](../../vllm_architecture_analysis.md):
  engine/components architecture and inference data flow.
- [`vllm_inference_technologies_analysis.md`](../../vllm_inference_technologies_analysis.md):
  per-technique implementation map.

## Source Provenance

The files in `upstream/` are from the `vllm-project/vllm` **v0.11.0** tag:

- `csrc/cache_kernels.cu`
- `csrc/attention/attention_kernels.cuh`
- `vllm/v1/worker/block_table.py`

Their original copyright and license notices are retained. See
[`upstream/LICENSE`](upstream/LICENSE) for the Apache-2.0 license.
