# 跟着源码测试 `AttentionSpec.page_size_bytes`

这份练习只盯一个真实上游属性：给定一层 Attention 的 KV 参数，计算一个 KV block 占多少字节。运行时从仓库里的 vLLM v0.11.0 快照提取并执行原始 Python 定义，不把公式另抄一遍冒充源码。

## 1. 先看这个属性属于谁

上游父类定义位于 [`kv_cache_interface.py`](../upstream/source/vllm/v1/kv_cache_interface.py#L19)。它保存 block 的 token 容量：

<!-- source: upstream/source/vllm/v1/kv_cache_interface.py:19-26 -->
```python
@dataclass(frozen=True)
class KVCacheSpec:
    """
    A base class for specifying the KV cache format of one layer.
    """

    # number of tokens in a block
    block_size: int
```

`AttentionSpec` 继承 `KVCacheSpec`，并增加 KV 头数、头维度和 dtype。以下是 [`AttentionSpec`](../upstream/source/vllm/v1/kv_cache_interface.py#L58) 的上游原文（摘录取 57–66 行，含 `@dataclass` 装饰器）：

<!-- source: upstream/source/vllm/v1/kv_cache_interface.py:57-66 -->
```python
@dataclass(frozen=True)
class AttentionSpec(KVCacheSpec):
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype

    @property
    def page_size_bytes(self) -> int:
        return 2 * self.block_size * self.num_kv_heads * self.head_size \
                * get_dtype_size(self.dtype)
```

理解这段时，先注意 `AttentionSpec(KVCacheSpec)`：`block_size` 不是重复声明，而是从父类继承。因此创建 `AttentionSpec` 时需要提供父类的 block_size，以及子类声明的三个字段。

## 2. 逐段拆开公式

**`@dataclass(frozen=True)`**：让 Python 根据字段生成初始化等常用方法；`frozen=True` 表示初始化后不能重新赋值字段。它不计算缓存，也不分配 GPU 内存。

```python
@dataclass(frozen=True)
class AttentionSpec(KVCacheSpec):
```

**三个字段**：`num_kv_heads` 是每层 KV 头数，`head_size` 是每个 KV 头的元素数，`dtype` 决定每个元素占多少字节。`block_size` 来自父类，表示一页能容纳多少 token。

```python
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype
```

**`@property`**：让调用者像读取普通属性一样计算结果，即写 `spec.page_size_bytes`，而不是 `spec.page_size_bytes()`。

```python
    @property
    def page_size_bytes(self) -> int:
```

**计算式**：最前面的 `2` 分别计算 Key 和 Value；随后乘 block 中的 token 数、KV 头数、每头元素数和每元素字节数。结果是“单层、单块”的大小，不含模型层数，也不含块总数。

```python
        return 2 * self.block_size * self.num_kv_heads * self.head_size \
                * get_dtype_size(self.dtype)
```

其中 `get_dtype_size` 也是直接从快照执行的源码，定义在 [`utils/__init__.py`](../upstream/source/vllm/utils/__init__.py#L1226)：它创建指定 dtype 的空张量，再用 PyTorch 的 `element_size()` 取得一个元素的字节数。

<!-- source: upstream/source/vllm/utils/__init__.py:1226-1228 -->
```python
def get_dtype_size(dtype: torch.dtype) -> int:
    """Get the size of the data type in bytes."""
    return torch.tensor([], dtype=dtype).element_size()
```

## 3. 手算一遍

本章参数为 `block_size=16`、`num_kv_heads=2`、`head_size=32`、`dtype=torch.bfloat16`。BF16 每元素 2 字节，因此：

$$
2_{K,V} \times 16_{tokens} \times 2_{KV\ heads} \times 32_{elements/head} \times 2_{bytes/element} = 4096\ \text{bytes}
$$

这是**一层的一块**。两层共用相同编号的块时，每层仍有独立的 K/V 数据，所以同一块号跨两层对应 $2\times4096=8192$ 字节。

## 4. 运行上游方法的测试

从仓库根目录执行：

```bash
python3 examples/vllm_kv_cache/test_attention_spec.py
```

测试入口 [`test_attention_spec.py`](../test_attention_spec.py) 直接使用 `AttentionSpec(...)` 和 `spec.page_size_bytes`。在 VS Code 中按住 **⌘ 并点击**（或按 F12）：

1. 点击测试中的 `AttentionSpec`，进入快照中的原始类定义。
2. 点击该类继承的 `KVCacheSpec`，进入父类定义。
3. 点击测试中的 `page_size_bytes`，进入属性实现；再点击其中的 `get_dtype_size`，进入元素字节数查询函数。

工作区的 [`.vscode/settings.json`](../../../.vscode/settings.json) 将 `upstream/source` 加入 Pylance 的 `python.analysis.extraPaths`，使 `vllm.*` 导入指向这份固定快照。测试中的 `TYPE_CHECKING` 分支提供静态源码入口，仅供编辑器分析；实际运行时通过 [`_attention_spec_loader.py`](../_attention_spec_loader.py) 读取三个定义的 AST 并编译执行。加载细节集中在辅助文件中，阅读测试时可以直接跟随真实符号跳转。

四组断言分别检查 BF16、FP16、FP32 的元素大小变化，以及 block_size 加倍时页字节数加倍。不需要安装完整 vLLM；需要 PyTorch，但不需要 CUDA，因为被测方法只查询 dtype 元素字节数。

预期关键输出：BF16 / 16-token block 得到 `4096 B`，FP32 或 32-token BF16 block 得到 `8192 B`，最后显示 `All tests passed`。

## 5. 这个测试没有覆盖什么

`page_size_bytes` 只回答“每层每块需要多少字节”。它不决定 GPU 总预算、不创建 GPU 缓冲区，也不负责把请求分配到块。后续要接着读本章的 [`get_num_blocks`](../upstream/source/vllm/v1/core/kv_cache_utils.py#L813) 和 `GPUModelRunner` 的缓存分配逻辑。
