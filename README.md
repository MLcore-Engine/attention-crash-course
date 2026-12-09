# attention-crash-course

用一个 **8 维隐藏层、4 个 Q 头、2 个 KV 头的玩具模型（TinyToy）**，把注意力机制和 LLM 推理效率的计算一笔一笔算清楚。

所有形状关系、字节账、FLOPs 公式都与真实模型（Llama-3、Qwen 等）完全一致，只是规模缩小到手算可核对的量级：

| 量 | TinyToy | Llama-3-70B |
|---|---|---|
| `hidden_size` | 8 | 8192 |
| `num_attention_heads` | 4 | 64 |
| `num_key_value_heads` | 2 | 8（GQA，group_size=8） |
| `head_dim` | 2 | 128 |
| `num_hidden_layers` | 2 | 80 |
| KV / token | 32 B | 320 KiB |

## 仓库内容

### [`多头注意力-8维手算到真实大模型.md`](./多头注意力-8维手算到真实大模型.md)

从「投影后 reshape 为什么会改变 attention」讲起，用同一组 8 维 Q/K/V 完整对比单头与四头的分数、softmax 权重和输出，再说明真实推理的 KV cache、MHA/GQA/MQA/MLA，以及 `step-5-preview`、`deepseek-v4.1-flash` 的公开架构资料。适合在主线文档之前阅读。

### [`cheatsheet-llm-inference-2026.md`](./cheatsheet-llm-inference-2026.md)

面向推理系统的中文速查表：覆盖 KV 容量估算、Paged KV 与 Prefix Caching、KV 压缩、Attention Kernel、调度、Speculative Decoding、量化及排障。更新基准为 2026-11-25，附论文和官方文档链接。

### [`examples/python_torch_tutorial/`](./examples/python_torch_tutorial/README.md)

面向已掌握基本 Python 的读者，用本仓库的 TinyToy、KV cache 和 EngineCore 代码讲解常见但难懂的 Python / PyTorch 写法：列表推导式、索引与切片、Tensor 形状与广播、NumPy 互操作、类型注解、继承与 property、闭包与装饰器、上下文管理器、Future 与队列、异常链与日志。附一份 CPU 可运行的[示例脚本](./examples/python_torch_tutorial/run_examples.py)：第 1–9 节各对应一个 `chapter_*` 函数，按章节打印输入、中间值和结果，并有测试保证章节标题与正文一致。

### [`examples/vllm_kv_cache/`](./examples/vllm_kv_cache/README.md)

vLLM v0.11.0 的 KV cache 源码逐行课程。从显存池创建、请求领块、`slot_mapping`、CUDA 写入和 FlashAttention 读取，一直追到前缀共享、引用计数、释放和抢占。附完整固定版本源码、逐行解释、数值例子和直接执行上游 CPU 块管理代码的演示。**建议先从目录中的第 1 课开始。**另外也有一份 [V1 + FlashAttention 端到端流程讲解](./examples/vllm_kv_cache/vllm_v1_inference_walkthrough.md)，以及 [CPU 地址映射 demo](./examples/vllm_kv_cache/kv_cache_demo.py)；课程和快照的版本说明见 [课程入口](./examples/vllm_kv_cache/README.md)。

### vLLM 源码剖析系列（v0.32.x 基线）

四篇源码阅读笔记，均以 vLLM **0.32.1rc0** 系列源码树为基线，行号与上面 `examples/` 里捆绑的 **v0.11.0** 快照不同；对照时按符号名搜索。

- [`vLLM_KVCache与PagedAttention源码剖析.md`](./vLLM_KVCache与PagedAttention源码剖析.md)：从 `num_blocks` 的显存推导，到物理层五维视图、`BlockPool` 管理、增量分配公式，再到 slot 写入与 attention 读取；核心结论是「KV cache 不按请求预留」。
- [`Chunked_Prefill_原理详解.md`](./Chunked_Prefill_原理详解.md)：调度器如何按 token budget 切分 prefill、batch 级分块、context chunking，以及和 decode 混排时的状态跟踪。
- [`vllm_architecture_analysis.md`](./vllm_architecture_analysis.md)：`LLMEngine` / `EngineCore` / `Scheduler` / `KVCacheManager` / `ModelRunner` 的组件分工，附整体架构图与执行数据流。
- [`vllm_inference_technologies_analysis.md`](./vllm_inference_technologies_analysis.md)：按技术逐项列出实现位置——PagedAttention、continuous batching、chunked prefill、prefix caching、speculative decoding、量化等。

### [`PagedAttention与PrefixCaching-原理与vLLM实现.md`](./PagedAttention与PrefixCaching-原理与vLLM实现.md)

分页原理深读：显存里放什么、三种分配策略、内外碎片、逻辑到物理的地址翻译、两种物理布局、attention 数学不变性，以及 vLLM 与 SGLang 的实现对照。原理部分不依赖具体版本，实现部分标注了源码基线。

### [`LLM推理全链路-从玩具模型到GPU水位.md`](./LLM推理全链路-从玩具模型到GPU水位.md)

主线文档。回答一个问题：**为什么 LLM 推理的瓶颈不在算力，而在带宽？**

| 章 | 主题 |
|---|---|
| 0 | 导读：为什么是这个顺序 |
| 1 | 注意力的头与维度：宽度守恒、多头为什么免费、GQA 分组、共享 K/V 为什么不塌缩 |
| 2 | 一个 token 的两张账单：`2N` FLOPs 与 KV 字节的五因子拆解 |
| 3 | KV cache 的物理存储：为什么存 K/V 不存 Q、PagedAttention、prefix caching |
| 4 | GPU 硬件与 Roofline：HBM / SM / Tensor Core、`AI ≈ 2M`、decode 的物理下界（**结论版**，机理见下方独立文档） |
| 5 | Prefill 与 Decode：两种负载的形状差异 |
| 6 | cached token 的真实成本：算力 5× / 并发 3× / 带宽 1× |
| 7 | vLLM 调度器与排队：五道准入闸门 |
| 8 | 水位：算力 / 带宽 / KV / 槽位四维取 max |
| 附录 | TinyToy 完整规格、Llama-3-70B 对照、公式速查卡、术语表、易错点清单 |

### [`GPU硬件与Roofline-从torch到CUDA到SM.md`](./GPU硬件与Roofline-从torch到CUDA到SM.md)

主线第 4 章的**机理版 / 硬件知识库**。主线那一章只给结论（412、206、decode 下界），这一份把 `y = x @ W` 一路拆到 HBM 的一个 burst：

| 部分 | 覆盖 |
|---|---|
| torch 层 | Tensor 六字段与 stride、`x @ W` 的五跳调用链、eager 三笔成本、caching allocator 三个数、stream/event、CUDA Graph、`torch.compile` 融合账、能实测的三个数、`GPU-Util` 误读 |
| CUDA 层 | grid/block/warp/lane、divergence、occupancy 四因子、延迟隐藏的在途请求算术、合并访存与 32 B sector、SMEM bank conflict/swizzle、寄存器 spill、`cp.async`/TMA/warp specialization、**GEMM 五级演进**、attention 融合的字节账、小 batch 并行度账 |
| 硬件层 | GPC/TPC/SM 平面、SM 微架构与指令延迟表、`mma`/`ldmatrix`/`wgmma`/`tcgen05` 的 fragment 布局、峰值算力推导、内存层级、**HBM 堆栈→pseudo-channel→bank→row**、sector 旅程、NVLink/PCIe 与 TP 通信账、功耗时钟 |
| 量化 | AI 的五个口径陷阱、拐点 412 与 `M* = P·b/(2·BW)` 的精度不变性、三种利用率与 MFU/MBU、算子 roofline 位置表、四个突破口、`ncu` 判据决策树、TinyToy 复算 |

附录含 **可直接运行的验证脚本**（纯 CPU 的常数/拐点/occupancy/TinyToy 断言，以及需要 GPU 的带宽与 GEMM 基准），以及与主线逐条对照的「增量清单 / 口径来源」。

### [`TinyToy_LLM推理全链路.ipynb`](./TinyToy_LLM推理全链路.ipynb)

把上面每个数字跑成代码，并逐项断言。**已完整执行过一遍，输出保存在 notebook 里**，可以直接读，也可以自己重跑。

覆盖内容：

- **第 1 章**：唯一的 8 维 `h` 手工投影出 `q/k/v` → 分成 4 个 Q head / 2 个 KV head → GQA 分组注意力 → prefill → 逐 token decode → KV cache 字节账
- **第 2 章**：用 `nn.Linear` 统计参数量，验证 `2N = 2304`
- **第 3 章**：真正按 block 分配的 `PagedKVCache`，验证并发 4 → 8、利用率 37.5% → 75%
- **第 4 章**：算术强度与 Roofline 拐点；本机 GEMM 的 M–吞吐趋势
- **第 5 章**：完整 TinyToy 前向，验证 **prefill 与 decode 数值等价**
- **第 6~8 章**：cached token 倍数、五道闸门、四维水位

## 运行

notebook 在 `torch 2.6.0` + Python 3.11 下验证通过：

```bash
conda create -n minimind python=3.11
conda activate minimind
pip install torch jupyter
jupyter lab TinyToy_LLM推理全链路.ipynb
```

CPU 就能跑完（玩具模型一次 forward 只有 2304 FLOPs）。除了 4.7 节那个 GEMM 基准，其余全是确定性数值，不需要 GPU。

> 文档约定：所有**绝对时间**都没有意义，只验证**公式与比例关系**。

## 推荐阅读顺序

先建立形状直觉，再跑可执行代码，最后进源码。每段都能独立停下；只关心推理结论的人读完第一段即可。

### 第一段：概念与手算（不需要源码）

1. [`多头注意力-8维手算到真实大模型.md`](./多头注意力-8维手算到真实大模型.md)：用同一组 8 维 Q/K/V 把单头、四头、GQA 的分数和输出算一遍。
2. [`LLM推理全链路-从玩具模型到GPU水位.md`](./LLM推理全链路-从玩具模型到GPU水位.md) 第 0–4 章，配合 [`TinyToy_LLM推理全链路.ipynb`](./TinyToy_LLM推理全链路.ipynb) 的 `## 1`–`## 4` 逐格跑，核对 `2N` FLOPs、KV 字节账和 Roofline 拐点。
3. 之后回主线第 5–8 章，落到 prefill/decode、cached token 成本、调度与四维水位。
4. [`cheatsheet-llm-inference-2026.md`](./cheatsheet-llm-inference-2026.md) 当查表用，不必通读。
5. 想弄清第 4 章的硬件机理（HBM、SM、Tensor Core、`AI ≈ 2M`），再读 [`GPU硬件与Roofline-从torch到CUDA到SM.md`](./GPU硬件与Roofline-从torch到CUDA到SM.md)。

### 第二段：语法补课（按需）

读源码卡在列表推导、Tensor 形状、装饰器、`Future` 这类写法时，按 [`examples/python_torch_tutorial/`](./examples/python_torch_tutorial/README.md) 的第 1–9 节顺序补，每节都有可运行示例。

### 第三段：vLLM KV cache 源码主线

详细路线、每一站的完成标准和练习在 [`lessons/00-源码深读总路线.md`](./examples/vllm_kv_cache/lessons/00-源码深读总路线.md)，这里只给入口顺序：

| 顺序 | 读什么 | 读完能回答 |
|---:|---|---|
| 1 | [第 1 课 显存里到底放了什么](./examples/vllm_kv_cache/lessons/01-显存里到底放了什么.md)，配 [01a 单函数实跑](./examples/vllm_kv_cache/lessons/01a-AttentionSpec源码实跑.md)（选读） | 每层每块多少字节，块数怎么算出来 |
| 2 | [第 2 课 请求怎样领到块](./examples/vllm_kv_cache/lessons/02-请求怎样领到块.md)，再读 [Step-3.7 分组](./examples/vllm_kv_cache/README.md#step-37-模型加载源码) | 块表和引用计数怎么建起来 |
| 3 | [第 3 课 从位置算到显存地址](./examples/vllm_kv_cache/lessons/03-从位置算到显存地址.md)，再读 [V1 + FlashAttention 端到端](./examples/vllm_kv_cache/vllm_v1_inference_walkthrough.md) | position → slot → 地址，读写怎样对上 |
| 4 | [第 4 课 前缀复用、释放与抢占](./examples/vllm_kv_cache/lessons/04-前缀复用释放与抢占.md) | 前缀为什么能共享，块何时才能真正复用 |
| 5 | [第 5 课 源码全景与验证](./examples/vllm_kv_cache/lessons/05-源码全景与验证.md) | 遇到具体问题时去哪儿查 |
| 6 | [第 6 课 PagedAttention 内核深读](./examples/vllm_kv_cache/lessons/06-PagedAttention内核深读.md)，配 [Colab GPU 验证](./examples/vllm_kv_cache/colab_kv_cache_setup.ipynb) | V1/V2 kernel 怎样查页表、分块归约 |

### 代码阅读顺序

按“数据模型 → 真实上游代码 → 端到端配置”推进，每一步都能单独运行：

| 顺序 | 代码 | 读什么 |
|---:|---|---|
| 1 | [`TinyToy_LLM推理全链路.ipynb`](./TinyToy_LLM推理全链路.ipynb) | 形状、字节账、Roofline 的可执行版本，带断言 |
| 2 | [`kv_cache_demo.py`](./examples/vllm_kv_cache/kv_cache_demo.py) | 纯 Python 的 slot mapping、custom 布局和 GQA 读取 |
| 3 | [`test_attention_spec.py`](./examples/vllm_kv_cache/test_attention_spec.py) + [`_attention_spec_loader.py`](./examples/vllm_kv_cache/_attention_spec_loader.py) | 从 pinned 源码 AST 提取并执行 `page_size_bytes` |
| 4 | [`lifecycle_demo.py`](./examples/vllm_kv_cache/lifecycle_demo.py) + [`upstream_cpu.py`](./examples/vllm_kv_cache/upstream_cpu.py) | 真实执行上游 `BlockPool`，A/B/C/D 的分配、共享与释放 |
| 5 | [`startup_walkthrough_cpu.py`](./examples/vllm_kv_cache/startup_walkthrough_cpu.py) | 第 1 课配套：启动阶段 1–9 站，默认打印实际执行到的源码行 |
| 6 | [`step3p7/group_walkthrough.py`](./examples/vllm_kv_cache/step3p7/group_walkthrough.py) + [`_source_loader.py`](./examples/vllm_kv_cache/step3p7/_source_loader.py) | Step-3.7 的 45 层怎样分成 4 个 KV cache group |
| 7 | [`python_torch_tutorial/run_examples.py`](./examples/python_torch_tutorial/run_examples.py) | 本仓库源码里常见但难懂的 Python/PyTorch 写法 |
| 8 | [`verify_sources.py`](./examples/vllm_kv_cache/verify_sources.py) | 最后核对：快照字节、课程摘录与行号是否仍然一致 |

### 第四段：进阶与扩展

- [`PagedAttention与PrefixCaching-原理与vLLM实现.md`](./PagedAttention与PrefixCaching-原理与vLLM实现.md)：分页原理、内外碎片、两种物理布局、数学不变性和 vLLM/SGLang 实现对照。
- `vLLM 源码剖析系列`（上方四篇，**v0.32.x** 基线）：行号与本仓库的 **v0.11.0** 快照不同，按符号名搜索。

## 本节要带走的三句话

1. **多头是免费的**：切头不改变 FLOPs，只改变「同时能看多少种关系」。
2. **GQA 省的是字节，不是计算**：它提高算术强度，让带宽瓶颈晚一点到来。
3. **decode 是带宽受限的**：每生成一个 token 都要把**全部权重**从 HBM 读一遍，这是物理下界，不是实现问题。
