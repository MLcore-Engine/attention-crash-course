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

课程摘录的代码块中若出现以 `# ▶` 开头的行，那是讲解注释，不属于上游源码，`verify_sources.py` 比对摘录时会先剔除。`upstream/` 下的文件则必须与清单里的 SHA-256 和 Git blob 逐字节一致，不能直接加注释；要补充讲解就写进课程正文，或加 `# ▶` 行到 markdown 摘录里。

第二个命令直接从本地原始文件提取并执行上游的 CPU 块池、双向队列及 hash 函数。它用 Python 数组演示 GPU 地址与 K/V 数值，源投影和 CUDA kernel 由教学数据模型表示。本机验证覆盖 CPU 逻辑与地址断言。

两份完整源码快照在 [upstream/source](upstream/source) 和 [upstream/flash-attention](upstream/flash-attention)，共 4,024 个文件。版本、Git blob、SHA-256 和依赖提交记录在 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。本课程沿用现有教程的 v0.11.0，源码行号和行为以该提交为准。

## Step-3.7 模型加载源码

[upstream/step3p7-source](upstream/step3p7-source) 单独保存 vLLM 提交 `ca20f8686a2cc4af5f4362af18e4240cc59e1318` 的 52 个相关原始文件，涵盖模型构造、加载、张量并行头数分配、缓存配置和分组 builder。它是阅读用源码子集，不是可直接安装运行的完整 vLLM；原有 v0.11.0 快照及演示脚本仍使用旧版源码。每个文件的来源、Git blob 和 SHA-256 见[独立校验清单](upstream/step3p7-source/SOURCE_MANIFEST.json)，许可证见 [LICENSE](upstream/step3p7-source/LICENSE)。`verify_sources.py` 同时校验这份快照。

| 阅读位置 | 要看的动作 |
|---|---|
| [Step-3.7 模型入口](upstream/step3p7-source/vllm/model_executor/models/step3p7.py#L67) | 按文本配置创建语言子模型 |
| [读取总 KV 头数](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L438) | 将 `config.num_attention_groups` 传给注意力层构造函数 |
| [计算当前 worker 的 KV 头数](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L197) | 读取实际 TP 路数，第 217 行执行 `max(1, 总头数 // TP路数)` |
| [创建 Attention 对象](upstream/step3p7-source/vllm/model_executor/models/step3p5.py#L260) | 传入换算后的 `self.num_kv_heads` |
| [收集每层缓存配置](upstream/step3p7-source/vllm/v1/worker/gpu/attn_utils.py#L137) | 新版收集入口 `get_kv_cache_layer_configs` |
| [Attention 生成缓存配置](upstream/step3p7-source/vllm/model_executor/layers/attention/attention.py#L658) | 使用本层头数等属性生成缓存需求 |

这个提交的缓存接口已经重构，不能把这里的调用位置、类型和旧版 `gpu_model_runner.py` 的 `get_kv_cache_spec` 混为同一版本。

### 运行 Step-3.7 分组并跳进源码

在仓库根目录、已安装 PyTorch 的 Python 3.11+ 环境执行：

```bash
python3 examples/vllm_kv_cache/step3p7/group_walkthrough.py
```

也可在 VS Code 的“运行任务”里选择 `Step-3.7: show KV cache groups`。输入是[固定版本的官方完整配置](step3p7/config.json)，来自 [stepfun-ai/Step-3.7-Flash@5f6244077ac62e04eec3f320501ff8c2b293373a](https://huggingface.co/stepfun-ai/Step-3.7-Flash/blob/5f6244077ac62e04eec3f320501ff8c2b293373a/config.json)。演示固定 TP=PP=DCP=1、BF16、block_size=16、hybrid manager 开启，不启用 MTP。

[入口的 `main()`](step3p7/group_walkthrough.py#L28)用具名函数依次收集需求、执行分组。45 层的实际输出是：

| group | 类型 | 层号 | 层数 |
|---|---|---|---:|
| 0 | full | 0、4、8、…、44 | 12 |
| 1 | sliding | 1、5、9、…、41 | 11 |
| 2 | sliding | 2、6、10、…、42 | 11 |
| 3 | sliding | 3、7、11、…、43 | 11 |

按住 Command 点击入口调用的 `get_global_kv_cache_groups`，应进入固定快照的 `kv_cache_planning.py` 第 1530 行。真实分组调用顺序是 `get_global_kv_cache_groups` → `get_kv_cache_groups_from_builder` → `DefaultKVCacheConfigBuilder.get_kv_cache_groups` → `get_kv_cache_groups` → [`_get_kv_cache_groups_uniform_page_size`](upstream/step3p7-source/vllm/v1/core/kv_cache_planning.py#L296)。`builder` 是接口类型，从其方法调用跳转时可能先到接口定义；可直接打开同文件第 1594 行的默认实现继续跟读。

根目录 [pyrightconfig.json](../../pyrightconfig.json) 的 `executionEnvironments` 给演示目录和新版快照设置独立的 `extraPaths`，其余教程仍解析到 v0.11.0。需在 VS Code 打开本仓库根目录、启用 Pylance，避免仅打开子目录而漏读配置；配置方式依据 [Pyright 官方文档](https://github.com/microsoft/pyright/blob/main/docs/configuration.md#execution-environment-options)。

[CPU 加载器](step3p7/_source_loader.py)按 AST 提取原始方法并保留文件名、行号，因此运行和调试执行的是这些原始分组函数。层对象只保存配置字段，平台固定选择默认 builder，后端是支持 16-token 页的教学 BF16 后端；此入口不构造真实模型、不测 GPU 显存、不分配缓存、不选择或验证 CUDA backend。它对应真实引擎初始化中“收集配置 → 分组”这一段；完整引擎的调用位置是 [core.py 第 326 行](upstream/step3p7-source/vllm/v1/engine/core.py#L326)。

```bash
python3 -m unittest discover -s examples/vllm_kv_cache/step3p7 -p 'test_*.py'
```

## 远程 CUDA 测试入口

已从 `all-projects` 复制 [rkc](remote/rkc) 和[原始使用文档](remote/rkc使用文档.md)。已通过 A800 80GB 上的[真实 CUDA 算子测试](remote/test_cuda_kv_cache.py)：两组长度的 custom/NHD/HND 写入读回与 PagedAttention V1/V2 数值检查共 10 项通过。复跑命令、误差和测试范围见[远程 A800 使用说明](remote/README.md#已通过的-cuda-算子测试)。本次使用已安装的 vLLM 0.24.0；课程固定的 0.11.0 构建仍需匹配版本的独立环境验证。

## 既有的 custom-layout 地址例子

本课程固定 vLLM v0.11.0，并刻意保留两种互不相同的分页 KV 视角：Python demo 模拟 custom paged-attention 布局，端到端流程讲解走 V1 + FlashAttention。两者的 cache layout 与匹配的读写实现不同。[upstream/](upstream) 保存对应的上游文件及 Apache-2.0 许可证声明；Python demo 只是地址映射模型，不编译也不执行 CUDA。

要按一个完整请求走一遍，先读 [`vllm_v1_inference_walkthrough.md`](vllm_v1_inference_walkthrough.md)：覆盖缓存分配、调度、slot mapping、QKV/RoPE、缓存写入、attention 读取、采样和下一步 decode。

### 先跑 demo

```bash
python3 examples/vllm_kv_cache/kv_cache_demo.py
```

block_size 取 4、块表为 `[5, 1]`、共 5 个 token：逻辑位置 0–3 落在物理块 5，位置 4 落在物理块 1，slot mapping 是 `[20, 21, 22, 23, 4]`。

### 跟随源码

1. [`upstream/block_table.py`](upstream/block_table.py) 的 `compute_slot_mapping`（第 76 行）计算 `slot = physical_block * block_size + offset`。
2. [`upstream/cache_kernels.cu`](upstream/cache_kernels.cu)：`reshape_and_cache_kernel`（第 217 行）把新 K/V 写进 custom 布局；`reshape_and_cache_flash_kernel`（第 282 行）写进 NHD 或 HND 布局。
3. [`upstream/attention_kernels.cuh`](upstream/attention_kernels.cuh)：`paged_attention_kernel`（第 85 行）通过块表把逻辑块翻译成物理块，再读取 K/V 做 attention。

### 写入端在做什么

输入张量的逻辑形状：

```text
key, value: [num_tokens, num_kv_heads, head_size]
```

`slot_mapping` 给每个 token 的目标 slot，CUDA 侧解码为：

```text
block_idx    = slot_idx / block_size
block_offset = slot_idx % block_size
```

custom paged-attention 路径的目标布局与 FlashAttention 不同：

```text
K: [num_blocks, num_kv_heads, head_size/x, block_size, x]
V: [num_blocks, num_kv_heads, head_size,   block_size]
```

对源元素 `key[token, head, dim]`，令 `x_idx = dim // x`、`x_offset = dim % x`，缓存坐标是：

```text
K: [block_idx, head, x_idx, block_offset, x_offset]
V: [block_idx, head, dim,   block_offset]
```

kernel 里这些坐标会压成一维地址。K 的下标等价于：

```text
((((block_idx * num_kv_heads + head) * (head_size/x) + x_idx)
   * block_size + block_offset) * x + x_offset)
```

V 的下标是：

```text
(((block_idx * num_kv_heads + head) * head_size + dim)
  * block_size + block_offset)
```

BF16 下 kernel 取 `x = 16 / sizeof(cache_t) = 8`：K 布局把 `x` 个相邻元素绑在一起，方便向量化读取，块内 token 偏移放在下一维；V 布局让同一 value 维度上的 token 连续，正好匹配对 token 的加权求和。所以这里的 “reshape” 指**把每个元素散写到 kernel 专用地址布局**，既不是调用 `Tensor.reshape()`，也不是反复转置整个缓存。

demo 用 `HEAD_SIZE = X = 8` 精确复现这个 custom 布局：经 `slot_mapping` 写入，再按逻辑位置读回，逐元素与原始输入比对。

### 读取端怎样找到 K/V

`paged_attention_kernel` 遍历请求的逻辑块，对每个逻辑块取下 `physical_block_number = block_table[block_idx]`，再用块内偏移和 KV 头定位缓存数据。K 的指针运算沿用上面的布局；V 对每个输出维度用 `row_idx * BLOCK_SIZE + physical_block_offset` 读取。

数学运算始终是：

```text
scores = Q @ K.T / sqrt(head_size)
output = softmax(scores) @ V
```

变的只有地址翻译，不需要先把分页块拼成一段连续序列。demo 也演示 GQA 映射：4 个 Q 头、2 个 KV 头时，Q 头 3 读取 KV 头 `3 // (4 // 2) = 1`。

### 注意：布局不止一种

不要把不同 backend 的写入端和读取端混用：

- 上面 custom `reshape_and_cache_kernel` 的布局只匹配 `attention_kernels.cuh` 的 `paged_attention_kernel`。
- `reshape_and_cache_flash_kernel` 支持的是 **NHD** `[blocks, block_size, heads, head_size]` 和 **HND** `[blocks, heads, block_size, head_size]`，由所选 FlashAttention kernel 读取，不使用上面的 custom K/V 布局。

所以“vLLM 的 KV cache 形状”没有唯一答案：先看选中的 attention backend，再找与之匹配的写入和读取实现。

## 在 Colab GPU 上验证 CUDA kernel

[`colab_kv_cache_setup.ipynb`](colab_kv_cache_setup.ipynb) 在真实 GPU 上跑第 6 课的 CUDA kernel 数值测试，末尾两段代码实测 `allocated` 与 `reserved` 的差别，以及 profile 前为什么必须重置峰值。免费版 T4 即可，运行方式和版本差异说明见 notebook 开头。

## 配套源码笔记

仓库根目录另有四篇中文深读，基线是 **vLLM 0.32.x** 源码树，其 `path:line` 与 `upstream/` 里的 **v0.11.0** 快照并不对齐，对照时按符号名搜索：

- [`vLLM_KVCache与PagedAttention源码剖析.md`](../../vLLM_KVCache与PagedAttention源码剖析.md)：`num_blocks` 推导、物理视图、`BlockPool`、增量分配、slot 写入与 attention 读取。
- [`Chunked_Prefill_原理详解.md`](../../Chunked_Prefill_原理详解.md)：调度器级与 batch 级分块，以及 context chunking。
- [`vllm_architecture_analysis.md`](../../vllm_architecture_analysis.md)：引擎与组件分工、推理数据流。
- [`vllm_inference_technologies_analysis.md`](../../vllm_inference_technologies_analysis.md)：按技术列出实现位置。

## 源码来源

`upstream/` 里的文件取自 `vllm-project/vllm` **v0.11.0** 标签：

- `csrc/cache_kernels.cu`
- `csrc/attention/attention_kernels.cuh`
- `vllm/v1/worker/block_table.py`

原始版权与许可证声明一并保留，Apache-2.0 许可证见 [`upstream/LICENSE`](upstream/LICENSE)。
