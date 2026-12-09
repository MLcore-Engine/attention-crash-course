# Python / PyTorch 语法与工程写法教程

这份教程面向**已经会写基本 Python，但读模型、推理引擎或数值代码时经常卡住**的读者。

它不讲完整的 Python 语法，也不讲完整的 Transformer。主线只有一句话：

> 先看清数据是什么形状，再看代码怎样变换它，最后看谁负责清理资源。

教程里的例子都能用 CPU 运行，主要来自这个仓库的 TinyToy、KV cache 演示和 vLLM 源码快照。读完一份语法教程，你未必能直接写 vLLM，但应该能读懂这些代码为什么这样写。

## 0. 先建立阅读地图

阅读这类代码时，通常有四层知识叠在一起：

| 层次 | 例子 | 先问什么 |
|---|---|---|
| Python 语言 | `list[int]`、海象表达式、推导式 | 这个表达式产生什么值？ |
| 数值 API | `torch.softmax(x, dim=-1)` | 输入输出是什么形状？ |
| 框架互操作 | `torch.from_numpy(array)` | 两份数据共享内存吗？ |
| 工程模式 | `Future`、`@contextmanager`、`ExitStack` | 谁阻塞？谁负责清理？ |

建议按顺序读：

1. **数据形状**：列表索引、Tensor 索引、切片、广播、归约。
2. **计算表达**：推导式、向量化、矩阵乘法、softmax。
3. **代码组织**：类型注解、类、继承、回调、装饰器。
4. **运行管理**：线程、进程、队列、异步流水线、资源生命周期。

每一章都是同一种节奏：**白话定义 → 最小代码 → 输入变成什么 → 源码落点 → 易错点**。

## 运行教程示例

在仓库根目录运行：

```bash
python3 examples/python_torch_tutorial/run_examples.py
```

只运行一章（`--chapter N` 对应下面第 N 节，1–9）：

```bash
python3 examples/python_torch_tutorial/run_examples.py --chapter 1
python3 examples/python_torch_tutorial/run_examples.py --chapter 9
```

需要：

- Python 3.10 或更新版本（示例使用 `X | None` 和 `zip(..., strict=True)`）。
- PyTorch 与 NumPy。

如果尚未安装，可在自己的虚拟环境中安装：

```bash
python3 -m pip install torch numpy
```

> 仓库捆绑的 vLLM v0.11.0 快照使用较旧的依赖组合；本教程只借用源码中的写法和教学数据，不要求安装或启动完整 vLLM。

示例实现位于 [run_examples.py](run_examples.py)。第 1–9 节各对应一个 `chapter_*` 函数，标题与本章小节标题一致，并带有断言；第 10 节往后是串讲、速查和练习，没有配套示例。

示例和本文的对应关系由测试保证：

```bash
python3 -m unittest discover -s examples/python_torch_tutorial -p 'test_*.py'
```

它会依次跑完 9 章，核对每章打印的标题与本文第 1–9 节是否一致；改标题时两侧必须同步。

---

## 1. 列表、推导式与地址映射

### 1.1 `list[int]` 是什么

`list[int]` 表示“一个列表，里面的元素是整数”。它是**类型注解**，不会在运行时把元素强制转换成整数。

```python
request_ids: list[str] = ["req-1", "req-2"]
vector: tuple[int, ...] = (1, 2, 3)
```

- `list[str]`：列表元素是字符串。
- `tuple[int, ...]`：元组元素是整数，长度不固定。
- `str | None`：既可以是字符串，也可以是 `None`。
- `Optional[str]`：`str | None` 的旧式等价写法，源码中很常见。

在 EngineCore 中可以看到：

```python
def abort_requests(self, request_ids: list[str]):
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L245)。

这里并不检查每个元素是不是字符串；它只是告诉读者和类型检查器“这里预期接收字符串列表”。

### 1.2 嵌套列表就是多维数组的草稿

没有 PyTorch 时，可以用嵌套列表表示张量：

```python
keys = [
    [[0.0, 1.0], [2.0, 3.0]],
    [[10.0, 11.0], [12.0, 13.0]],
]
```

它的逻辑形状是：

```text
K[token][kv_head][head_dim]
shape = [2, 2, 2]
```

因此：

```python
keys[1][0][1]  # 11.0
```

含义是：第 1 个 token、第 0 个 KV head、第 1 个 head 维度。

这与 PyTorch 的 `K[1, 0, 1]` 是同一个索引思路。真实项目只是把最内层的 Python 列表换成连续的 Tensor 存储。

### 1.3 推导式：按固定规则生成数据

下面两段代码等价：

```python
squares_loop = []
for value in range(4):
    squares_loop.append(value**2)

squares_comprehension = [value**2 for value in range(4)]
```

结果都是 `[0, 1, 4, 9]`。

读推导式时，按“**从左往右读结果，从右往左读来源**”最方便：

```python
[value**2 for value in range(4) if value % 2 == 0]
# 结果：每个值的平方
# 来源：range(4)
# 条件：只要偶数
```

嵌套推导式：

```python
matrix = [[row * 10 + col for col in range(2)] for row in range(2)]
# [[0, 1], [10, 11]]
```

外层先生成每一行，内层再生成行里的每个元素。

### 1.4 `zip`：把多个序列配成对

```python
tokens = ["我", "爱", "推理"]
token_ids = [10, 20, 30]

list(zip(tokens, token_ids))
# [('我', 10), ('爱', 20), ('推理', 30)]
```

`zip` 返回迭代器，不是列表，所以经常用 `list(...)` 查看全部结果。

`strict=True` 表示：如果两个序列长度不同，就报错。它能帮助发现数据没有对齐的问题。

源码中的 [kv_cache_demo.py](../vllm_kv_cache/kv_cache_demo.py#L105) 使用 `zip` 同时遍历位置和槽位，避免手动维护两个下标。

### 1.5 从逻辑位置到物理槽位

Paged KV cache 的核心地址公式是：

$$
\text{slot} = \text{physical\_block} \times \text{block\_size} + \text{offset}
$$

假设：

```python
block_size = 2
block_table = [5, 1]
positions = range(3)
```

推导一下：

| logical position | logical block | physical block | offset | slot |
|---:|---:|---:|---:|---:|
| 0 | 0 | 5 | 0 | 10 |
| 1 | 0 | 5 | 1 | 11 |
| 2 | 1 | 1 | 0 | 2 |

代码就是：

```python
slots = [
    block_table[pos // block_size] * block_size + pos % block_size
    for pos in positions
]
# [10, 11, 2]
```

这里有两个常用操作：

- `pos // block_size`：整除，得到逻辑块号。
- `pos % block_size`：取余，得到块内偏移。

也可以写成一个更明确的函数调用：

```python
block_idx, block_offset = divmod(slot, block_size)
```

`divmod(11, 2)` 返回 `(5, 1)`，也就是“商和余数一起给”。

### 1.6 切片：`start:stop:step`

```python
values = [0, 1, 2, 3, 4, 5]
values[1:4]   # [1, 2, 3]，不包含 4
values[-2:]   # [4, 5]
values[::2]   # [0, 2, 4]
```

最容易误解的是：**切片不包含结束位置**。

在 PyTorch 中，冒号的用途相同，但通常保留维度：

```python
x[:, 1]     # 选择所有第 0 维，固定第 1 维为 1
x[..., -1]  # 选择最后一个维度
```

`...` 表示“前面和后面省略的维度都保留”。

### 1.7 常见误解

- **类型注解不等于运行时检查。** `list[str]` 不会阻止你传入整数。
- **推导式不是循环的魔法版本。** 特别复杂时，普通 `for` 更容易调试。
- **`zip` 默认按最短序列截断。** 数据必须一一对应时，使用 `strict=True`。
- **逻辑位置不等于物理位置。** 在 Paged KV cache 中，必须通过块表转换。

---

## 2. Tensor、shape、stride 与广播

**Tensor（张量）**可以理解为“带类型、设备和形状的多维数组”。在 PyTorch 中，它还可以记录梯度、自动求导，并交给 GPU 执行。

### 2.1 一个 Tensor 至少要看四件事

```python
x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
```

- **shape**：`(2, 3, 4)`，每一维有多大。
- **dtype**：`torch.float32`，每个元素占多少位、如何解释。
- **device**：`cpu` 或 `cuda:0` 等，数据放在哪里。
- **stride**：`(12, 4, 1)`，沿每一维走一步，在存储中跨过多少个元素。

`stride` 解释了为什么 `transpose` 常常不需要复制数据：它只是改变“走路方式”，不改变底层存储。

### 2.2 索引和切片

```python
x[1, 2]     # 第 1 个二维块中的第 2 行 -> 长度 4 的向量
x[:, 1]     # shape [2, 4]
x[..., -1]  # shape [2, 3]
```

规则：

- 整数索引会**减少一个维度**。
- 切片通常**保留维度**。
- `-1` 表示最后一个元素。
- `:` 表示“这个维度全要”。

### 2.3 `view`、`reshape`、`transpose`

```python
y = x.view(2, 12)
```

`view` 只改变形状，不复制数据。因此它要求原张量是兼容的布局；不连续张量可能不能直接 `view`。

```python
z = x.transpose(0, 1)
# shape: (3, 2, 4)
# stride: (4, 12, 1)
```

`transpose` 交换维度，通常也只是修改 stride。

```python
c = z.contiguous()
```

`contiguous()` 保证内存按新的维度顺序连续存放。如果 `z` 本来就不连续，这一步通常会复制数据。

经验法则：

- 只想改形状，数据布局兼容：`view`。
- 不确定布局是否兼容：`reshape`。
- 想交换维度：`transpose`。
- 下游 kernel 要求连续内存：`contiguous()`。

### 2.4 广播：维度自动对齐

广播（broadcast）让不同形状的 Tensor 在不显式复制的情况下做逐元素运算。

```python
x = torch.ones(2, 3, 4)
bias = torch.tensor([10.0, 20.0, 30.0, 40.0])
result = x + bias
# shape: (2, 3, 4)
```

对齐时从右往左看：

```text
x:    2  3  4
bias:    1  4
       ↓  ↓  ↓
result: 2 3 4
```

维度大小必须相同，或者其中一维是 1。`1` 可以“扩展”成另一个维度的大小。

反例：

```python
torch.ones(2, 3) + torch.ones(4)
```

最后两维是 `3` 和 `4`，既不相同，也都不是 `1`，所以报 `RuntimeError`。

### 2.5 归约维度：`sum(dim=...)`

```python
scores = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

scores.sum()                    # 21
scores.sum(dim=1)               # [6, 15]
scores.sum(dim=1, keepdim=True) # [[6], [15]]
```

- `dim=None`：把所有元素归约成一个标量。
- `dim=1`：沿第 1 维求和，保留第 0 维。
- `keepdim=True`：保留被归约的维度，只是大小变成 1。

softmax 最常见的是：

```python
probabilities = torch.softmax(scores, dim=-1)
```

`dim=-1` 表示沿最后一维归一化。这样每一行的概率之和为 1。

**判断方法**：如果你希望“每一行各自归一化”，通常用 `dim=-1`；如果希望“每一列各自归一化”，才用 `dim=0`。

### 2.6 别忽略 dtype

常见 dtype：

| dtype | 用途 |
|---|---|
| `torch.float32` / `torch.float` | 默认浮点计算 |
| `torch.float16` | 半精度，节省带宽和显存 |
| `torch.bfloat16` | 推理和训练常用，指数范围更大 |
| `torch.int64` / `torch.long` | 索引、token id 常用 |
| `torch.int32` | 块号等紧凑整数 |
| `torch.bool` | mask |

`torch.tensor([1, 2])` 默认通常是整数类型，而 `torch.tensor([1.0, 2.0])` 是浮点类型。需要精确控制时显式写 `dtype=`。

---

## 3. NumPy 向量化与 PyTorch 互操作

**向量化（vectorization）**就是用数组运算一次处理一批数据，而不是用 Python 循环逐个处理。

### 3.1 `ravel()` 与高级索引

假设块表是二维数组：

```python
block_table_np = np.array([[5, 1], [3, 7]], dtype=np.int32)
```

`ravel()` 把它展平：

```python
block_table_np.ravel()
# [5, 1, 3, 7]
```

给定每个 token 的请求编号和位置：

```python
req_indices = np.array([0, 0, 0, 0, 1, 1])
positions = np.array([0, 1, 2, 3, 0, 1])
max_blocks_per_req = 2
block_size = 2
```

可以用一个表达式计算所有 token 的物理块号：

```python
block_table_indices = (
    req_indices * max_blocks_per_req + positions // block_size
)
block_numbers = block_table_np.ravel()[block_table_indices]
# block_table_indices: [0, 0, 1, 1, 2, 2]
# block_numbers:        [5, 5, 1, 1, 3, 3]
```

这不是在循环里逐个查表，而是把一组下标一次性交给 NumPy。

这段写法的直接来源是 [block_table.py](../vllm_kv_cache/upstream/block_table.py#L76) 的 `compute_slot_mapping`。

### 3.2 `out=`：把结果写进已有数组

```python
slot_mapping = np.empty_like(positions)

np.add(
    block_numbers * block_size,
    positions % block_size,
    out=slot_mapping,
)
```

`out=` 的意思是“不要创建并返回新的结果数组，直接把结果写进这个数组”。

它适合预分配缓冲区、减少临时分配，但可读性略差。第一次读时只要记住：

> `out=x` 就是“把计算结果存到 x 里”。

### 3.3 `torch.from_numpy`：共享 CPU 内存

```python
array = np.array([[5, 1]], dtype=np.int32)
tensor = torch.from_numpy(array)

tensor[0, 0] = 9
print(array[0, 0])  # 9
```

`from_numpy` 创建的 CPU Tensor 与原 NumPy 数组**共享内存**。修改一个，另一个也会变化。

这能避免一次数据复制，也意味着：

- 修改 NumPy 数组前，要确认没有其他代码仍在读取它。
- NumPy 数组释放或改变大小时，Tensor 的生命周期需要被正确管理。
- GPU 运算通常仍需要把数据复制或搬到 GPU。

真实例子是 [CpuGpuBuffer](../vllm_kv_cache/upstream/source/vllm/v1/utils.py#L105)：它同时保存 CPU Tensor、GPU Tensor 和 NumPy 视图，用于在 CPU 准备数据、GPU 消费数据。

---

## 4. 现代 Python 语法：把意图写出来

### 4.1 内置泛型

旧代码常见：

```python
from typing import List, Dict

def f(x: List[int]) -> Dict[str, int]:
    ...
```

新代码更常见：

```python
def f(x: list[int]) -> dict[str, int]:
    ...
```

两者表达的意思基本相同。内置泛型从 Python 3.9 开始可直接使用，阅读老项目时会同时遇到两种风格。

### 4.2 `Optional`、`Union` 与 `|`

下面三种写法表达同一类“可能为空”的值：

```python
Optional[str]
Union[str, None]
str | None
```

推荐新代码使用 `str | None`，但阅读旧项目时必须认识前两种。

EngineCore 里有大量这种参数：

```python
executor_fail_callback: Optional[Callable] = None
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L66)。

它表示：这个参数可以不传，也可以传一个可调用对象。

### 4.3 `Callable`、`TypeVar` 与 `type[...]`

`Callable` 描述“可以像函数一样调用的对象”：

```python
from collections.abc import Callable

def apply(fn: Callable[[int], int], value: int) -> int:
    return fn(value)
```

`Callable[[int], int]` 读作：“接收一个 int，返回一个 int”。

`TypeVar` 用于泛型函数：

```python
from typing import TypeVar

_T = TypeVar("_T")

def first(items: list[_T]) -> _T:
    return items[0]
```

它表示输入列表的元素类型是 `_T`，返回值也是同一个 `_T`。

`type[Executor]` 表示“Executor 类本身”，不是它的实例：

```python
executor_class: type[Executor]
```

### 4.4 海象表达式 `:=`

海象表达式把“赋值”和“使用值”合并成一个表达式：

```python
if count := len(request_ids):
    print(count)
```

等价于：

```python
count = len(request_ids)
if count:
    print(count)
```

源码例子：

```python
if pooling_params := request.pooling_params:
    ...
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L228)。

这里 `pooling_params` 先被赋值，再把赋值结果当作 `if` 的条件。空对象或 `None` 会走假值分支。

### 4.5 星号解包与多返回值

```python
first, *rest = ["req-1", "req-2", "req-3"]
# first == "req-1"
# rest == ["req-2", "req-3"]
```

`*rest` 收集剩余元素。

函数参数中的 `*args` 和 `**kwargs` 是同一类解包机制：

```python
def f(*args, **kwargs):
    ...

f(1, 2, key=3)
# args == (1, 2)
# kwargs == {"key": 3}
```

EngineCore 的 `run_engine_core(*args, dp_rank=0, ..., **kwargs)` 就用它把任意位置参数和命名参数继续传给构造函数。

### 4.6 生成器表达式与列表推导式

```python
sum(value**2 for value in range(4))
```

括号里没有额外的 `list(...)`，所以传入 `sum` 的是生成器。它逐个产生值，不会先生成完整的平方列表。

- 结果需要索引、反复使用或保存：用列表推导式。
- 结果马上要被 `sum`、`any`、`all` 等消费：用生成器表达式通常更省内存。

---

## 5. 类、继承、property 与 dataclass

### 5.1 `self` 与实例状态

```python
class Engine:
    def __init__(self, name: str):
        self.name = name

    def describe(self) -> str:
        return self.name
```

`self` 是“当前这个实例”。调用：

```python
engine = Engine("vllm")
engine.describe()
```

在方法内部，Python 实际把它理解为：

```python
Engine.describe(engine)
```

所以 `self` 不是关键字，只是约定俗成的参数名。

### 5.2 `super()`：调用父类实现

```python
class Base:
    def describe(self):
        return "base"

class Child(Base):
    def describe(self):
        return "child:" + super().describe()
```

`Child().describe()` 返回 `"child:base"`。

`super()` 不是“调用父类的同名方法并结束”，而是让你在子类实现中复用父类逻辑，然后继续添加自己的逻辑。

真实源码中，`DPEngineCoreProc.__init__` 调用：

```python
super().__init__(
    vllm_config, local_client, handshake_address,
    executor_class, log_stats, client_handshake_address, dp_rank
)
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L965)。

含义是：先完成 `EngineCoreProc` 的通用初始化，再做数据并行相关的设置。

### 5.3 `property`：像属性一样使用方法

```python
class Request:
    def __init__(self, tokens: list[int]):
        self._tokens = tokens

    @property
    def num_tokens(self) -> int:
        return len(self._tokens)
```

使用时：

```python
request.num_tokens
```

不是：

```python
request.num_tokens()
```

`@property` 把方法包装成“访问时自动计算的属性”。适合值由其他数据推导、调用者不应把它当普通函数调用的场景。

真实例子：[Request.num_tokens](../vllm_kv_cache/upstream/source/vllm/v1/request.py#L169)。

### 5.4 `staticmethod` 与 `classmethod`

```python
class Helper:
    @staticmethod
    def normalize(value: str) -> str:
        return value.strip().lower()

    @classmethod
    def create(cls, value: str) -> Helper:
        return cls(value)
```

- `staticmethod`：不接收 `self` 或 `cls`，只是把函数放在类里方便组织。
- `classmethod`：接收类本身 `cls`，常用于创建对象或调用类方法。

### 5.5 `dataclass`：自动生成样板代码

```python
from dataclasses import dataclass, field

@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    metadata: dict[str, str] = field(default_factory=dict)
```

`@dataclass` 会根据字段自动生成：

- `__init__`
- `__repr__`
- `__eq__`

`field(default_factory=dict)` 表示“每个实例创建一个新的空字典”。不要写：

```python
metadata: dict[str, str] = {}
```

这会让所有实例共享同一个默认字典。

---

## 6. 回调、闭包、装饰器与上下文管理器

这一章解释为什么代码会把函数当作参数传来传去。

### 6.1 函数是一等对象

在 Python 中，函数可以：

- 赋值给变量；
- 作为参数传递；
- 作为返回值；
- 放进列表或字典。

```python
def double(value: int) -> int:
    return value * 2

fn = double
fn(4)  # 8
```

`Callable` 类型注解就是为这种参数准备的。

### 6.2 `lambda`：只有一个表达式的小函数

```python
future = self.model_executor.execute_model(
    scheduler_output, non_block=True
)
...
model_output = self.execute_model_with_error_logging(
    lambda _: future.result(), scheduler_output
)
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L350)。

`lambda _: future.result()` 等价于：

```python
def get_result(_):
    return future.result()
```

这里 `_` 表示“这个参数我不关心”。外层函数负责调用一个接收 `scheduler_output` 的回调，而这个回调只关心已经保存的 `future`。

`lambda` 只适合很短的表达式。需要多行逻辑时，应该定义普通函数。

### 6.3 实例：`GiB = lambda b: b / GiB_bytes`

[`gpu_worker.py`](../vllm_kv_cache/upstream/source/vllm/v1/worker/gpu_worker.py#L234) 中的原文是：

```python
GiB = lambda b: b / GiB_bytes
```

其中 [`GiB_bytes`](../vllm_kv_cache/upstream/source/vllm/utils/__init__.py#L116) 定义为：

```python
GiB_bytes = 1 << 30
```

`1 << 30` 是 Python 的二进制左移，等于 $2^{30} = 1073741824$，也就是 1 GiB 有多少字节。因此，这行的意思是：

```python
def GiB(b):
    return b / GiB_bytes
```

它把“字节数”转换成“以 GiB 为单位的数值”。

**输入 → 动作 → 结果：**

```python
GiB_bytes = 1 << 30
GiB = lambda b: b / GiB_bytes

GiB(8 * 1024**3)  # 8.0
GiB(512 * 1024**2)  # 0.5
```

第一个输入是 8 GiB 对应的字节数；除以每 GiB 的字节数后，得到 `8.0`。第二个输入是 512 MiB；换算后得到 `0.5` GiB。

源码里的典型调用是：

```python
f"Initial free memory {GiB(self.init_snapshot.free_memory)} GiB"
```

这里 `free_memory` 的单位是字节，`GiB(...)` 负责换算，后面的字符串再补上 `GiB` 单位。

两个容易误解的点：

1. **`GiB` 虽然首字母大写，却是函数。** 它不是表示固定数值的常量。调用时必须有 `GiB(...)` 中的括号。
2. **`lambda` 不会立即执行除法。** 它先创建一个函数；只有调用 `GiB(...)` 时，才计算 `b / GiB_bytes`。

这行也可以写得更有类型信息：

```python
def GiB(b: int) -> float:
    return b / GiB_bytes
```

教程示例保留 `lambda`，是为了让读者认识这种紧凑写法；正式工程代码中，普通函数通常更便于调试、测试和类型检查。

### 6.4 闭包与 `nonlocal`

**闭包（closure）**是“记住外层函数局部变量的内部函数”。

```python
def make_counter():
    count = 0

    def increment():
        nonlocal count
        count += 1
        return count

    return increment
```

调用：

```python
counter = make_counter()
counter()  # 1
counter()  # 2
```

`nonlocal count` 表示：`count` 不是当前函数新建的局部变量，而是修改外层函数里的那个变量。

如果没有 `nonlocal`：

```python
count += 1
```

会被当成在 `increment` 内新建局部变量，然后因为尚未赋值而报 `UnboundLocalError`。

### 6.5 装饰器：在不改原函数的情况下包装它

```python
def logged(fn):
    def wrapper(value):
        print("before", value)
        result = fn(value)
        print("after", result)
        return result

    return wrapper

@logged
def double(value):
    return value * 2
```

`@logged` 等价于：

```python
double = logged(double)
```

调用 `double(4)` 时，实际执行的是 `wrapper`。

装饰器常见用途：

- 日志；
- 计时；
- 权限检查；
- 缓存；
- 注册处理器；
- 资源管理。

`@staticmethod`、`@classmethod`、`@property` 本质上也是 Python 提供的特殊装饰器。

### 6.6 `@contextmanager`：把“进入”和“退出”写成一个函数

上下文管理器通常配合 `with` 使用：

```python
with open("data.txt") as file:
    text = file.read()
```

它保证离开 `with` 时执行清理，即使中间发生异常。

自己写一个：

```python
from contextlib import contextmanager

@contextmanager
def managed_resource(name):
    print("enter", name)
    try:
        yield
    finally:
        print("exit", name)
```

关键是 `yield`：

- `yield` 之前：进入上下文时执行；
- `yield` 暂停，把控制权交给 `with` 内部；
- `with` 结束后：从 `yield` 后继续，执行清理。

`try/finally` 保证即使内部抛异常，清理代码也会运行。

### 6.7 `ExitStack`：动态管理多个资源

```python
from contextlib import ExitStack

with ExitStack() as stack:
    a = stack.enter_context(open("a.txt"))
    b = stack.enter_context(open("b.txt"))
```

适合资源数量在运行时才确定的场景，例如循环创建一组 ZMQ socket。

EngineCore 的输入线程就是这样做的：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L826)。

退出时按后进先出的顺序清理资源：先关闭 `b`，再关闭 `a`。

---

## 7. Future、队列与异步流水线

### 7.1 `Future` 是“以后会拿到的结果”

`Future` 表示一个可能已经完成、也可能还没完成的计算。

```python
from concurrent.futures import Future

future: Future[int] = Future()
future.set_result(42)

future.result()  # 42
```

如果结果还没设置，`result()` 会等待。真实执行器可能在另一个线程或进程中计算模型输出。

### 7.2 为什么 EngineCore 使用队列

`EngineCore.step()` 的同步路径很简单：

```text
schedule -> execute_model -> update_from_output
```

但在流水线并行等场景中，调度和模型执行需要重叠，于是引入 `step_with_batch_queue`：

```text
提交 batch 到队列 -> 立即返回，让调度继续
队列填满或没有新请求 -> 等待最老 batch 完成 -> 更新 scheduler
```

关键源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L300)。

队列里存的是：

```python
deque[tuple[Future[ModelRunnerOutput], SchedulerOutput]]
```

也就是“未来的模型输出 + 当时调度信息”。

### 7.3 队列模拟中的三个分支

教程示例把逻辑简化为：

```python
requests = [2, 0, 3]
queue_size = 2
```

每个数字是一次调度要执行的 token 数。规则是：

1. 提交一个 batch。
2. 如果 token 数为 0，说明没有真正执行模型，继续尝试调度。
3. 如果执行了模型，但队列还没满，立即返回，让上层继续推进。
4. 如果队列满了，或没有新请求可调度，就等待最老 batch 的结果。

`requests = [2, 0, 3]` 时，第 7 章的示例会依次走完全部分支：

```text
queue not full -> return early          # batch 1：执行了，队列还差一格
empty batch -> keep scheduling          # batch 2：token 数为 0，不执行模型
queue full -> wait oldest: batch-1:2 tokens   # batch 3：队列满，等最老的
drain remaining batch: batch-3:3 tokens # 收尾，取回最后一批
branches taken: ['early', 'empty', 'wait']
```

最后一行 `assert` 要求三条分支都出现过；如果改动逻辑只留下一条路径，示例会直接失败。

这对应源码中的核心判断：

```python
model_executed = scheduler_output.total_num_scheduled_tokens > 0
if model_executed and len(batch_queue) < self.batch_queue_size \
        and not batch_queue[-1][0].done():
    return None, True
```

不要把 `len(queue) < size` 理解成“永远只填一个”。实际行为还取决于队列是否已满、最老任务是否已经完成、是否还有请求可调度。

### 7.4 进程、线程与队列的区别

| 概念 | 主要作用 | 阅读代码时关注 |
|---|---|---|
| 进程 | 隔离内存和资源 | GPU、ZMQ、启动/退出 |
| 线程 | 在一个进程内并发执行 | GIL、阻塞、共享状态 |
| 队列 | 在线程或进程间传递数据 | 容量、阻塞、顺序 |
| `Future` | 保存异步计算结果 | 谁设置结果、谁等待结果 |

GIL 是 CPython 中保护解释器内部状态的机制。纯 Python 字节码通常不能真正多核并行，但许多 I/O 操作和 C/CUDA 扩展会释放 GIL，所以线程仍然有价值。

EngineCore 注释特别提到：ZMQ socket I/O 与模型执行重叠，是因为相关 I/O 会释放 GIL。

### 7.5 不要混淆“提交”与“完成”

```python
future = execute_model(..., non_block=True)
```

只表示“已经提交”。真正拿结果需要：

```python
future.result()
```

如果此时任务还没完成，调用线程就会阻塞。

这类代码里最重要的阅读习惯是：**每次看到 `submit`、`append`、`send`，都继续找哪里调用 `result`、`pop`、`recv`。** 那里才是控制流真正等待或继续的地方。

---

## 8. 异常、资源清理与日志

### 8.1 `try / except / finally`

```python
try:
    result = risky_operation()
except ValueError as error:
    print("bad value:", error)
finally:
    cleanup()
```

- `except`：处理特定异常。
- `finally`：无论成功还是失败都会执行。

EngineCore 在 `execute_model_with_error_logging` 中捕获普通异常，打印诊断信息后重新抛出：

```python
except Exception as err:
    dump_engine_exception(...)
    raise err
```

源码位置：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L262)。

它刻意没有捕获 `BaseException`，因为 `KeyboardInterrupt`、`SystemExit` 等控制流程异常不应该被当成普通模型错误吞掉。

### 8.2 `raise ... from ...`：异常链

```python
try:
    parse_config()
except ValueError as error:
    raise RuntimeError("invalid config") from error
```

`from error` 会保留原始异常，形成异常链。读 traceback 时通常能看到：

```text
RuntimeError: invalid config
The above exception was the direct cause...
ValueError: ...
```

EngineCore 设置 CUDA 可见设备时使用了这种写法：[core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L1199)。

### 8.3 日志不是 `print`

教程为了简单使用 `print`，真实项目使用 `logging`：

```python
logger.info("Initializing engine")
logger.warning("No KV connector found")
logger.exception("Fatal error")
```

`logger.exception` 会同时记录 traceback，通常放在 `except` 块中。

---

## 9. 综合例子：Toy Attention

下面把列表、矩阵乘法和 softmax 串起来。

假设：

```python
query = [0.1, 0.2, 0.3]
keys = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9],
]
values = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
]
```

### 9.1 Python 写法

```python
scores = [
    sum(q * k for q, k in zip(query, key, strict=True)) / (3**0.5)
    for key in keys
]
```

每个 key 与 query 做点积，再除以 $\sqrt{3}$：

```text
scores ≈ [0.080829, 0.184752, 0.288675]
```

然后做 softmax：

```python
maximum = max(scores)
weights = [
    torch.exp(torch.tensor(score - maximum))
    for score in scores
]
weights = [weight / sum(weights) for weight in weights]
```

减去 `maximum` 是数值稳定技巧：softmax 对同时加减同一个常数不敏感，但先减去最大值可以避免 `exp` 溢出。

得到：

```text
weights ≈ [0.299353, 0.332137, 0.368511]
```

最后对 value 加权求和：

```python
output = [
    sum(weights[t] * values[t][dim] for t in range(3))
    for dim in range(3)
]
```

结果约为：

```text
[4.207473, 5.207473, 6.207473]
```

### 9.2 PyTorch 写法

```python
q = torch.tensor(query)
k = torch.tensor(keys)
v = torch.tensor(values)

scores = (k @ q) / (q.numel() ** 0.5)
weights = torch.softmax(scores, dim=0)
output = weights @ v
```

两种写法得到相同结果，区别在于：

- Python 版本把循环、点积、softmax 都写出来，适合理解。
- PyTorch 版本把计算交给张量算子，更适合真实模型。
- `k @ q` 是矩阵乘法，`weights @ v` 也是矩阵乘法。

仓库中的纯 Python 地址与 attention 演示在 [kv_cache_demo.py](../vllm_kv_cache/kv_cache_demo.py#L108)。可以对照阅读。

---

## 10. 回到 EngineCore：把语法串成执行流程

现在再读 [core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py)，可以按下面的顺序看，而不是从第一行硬读到结尾。

### 第一遍：类与生命周期

```text
EngineCore
  __init__             创建 executor、scheduler、队列、缓存
  _initialize_kv_caches
  step / step_with_batch_queue
  shutdown
```

重点看：

- `__init__` 中每个对象由谁创建；
- `self.step_fn` 如何根据队列是否存在选择不同执行路径；
- `super().__init__` 在子类中做了什么。

### 第二遍：请求如何流动

```text
add_request
  -> scheduler.add_request
preprocess_add_request
  -> Request.from_engine_core_request
step
  -> scheduler.schedule
  -> executor.execute_model
  -> scheduler.update_from_output
```

重点看每个函数的输入和输出形状：请求对象、调度结果、模型输出、引擎输出分别是什么。

### 第三遍：进程和线程

```text
EngineCoreProc
  run_busy_loop
  _process_input_queue
  _process_engine_step
  process_input_sockets
  process_output_sockets
```

重点看：

- 哪个是主循环；
- 哪个是后台线程；
- `queue.get()` 在哪里可能阻塞；
- `ready_event` 为什么用于启动同步；
- `ExitStack` 和 `linger` 为什么与退出顺序有关。

### 第四遍：数据并行

```text
DPEngineCoreProc
  _init_data_parallel
  _handle_client_request
  run_busy_loop
  _has_global_unfinished_reqs
  reinitialize_distributed
```

重点看状态变量：

- `current_wave`；
- `step_counter`；
- `last_counts`；
- `engines_running`。

这一遍不必理解每个分布式细节，先弄清“每个变量在什么条件下改变”即可。

---

## 11. 易错点速查表

| 写法 | 容易误解为 | 正确理解 |
|---|---|---|
| `list[int]` | 运行时会检查元素类型 | 只是类型注解 |
| `str \| None` | 只能是字符串 | 字符串或 `None` |
| `x[:, 1]` | 选择所有元素 | 固定第 1 维，保留第 0 维 |
| `x[..., -1]` | 最后一个元素 | 最后一个维度的所有行各取最后一个元素 |
| `view()` | 复制并改形状 | 通常共享存储，只改视图 |
| `transpose()` | 重新排列内存 | 通常只修改 stride |
| `softmax(x, dim=-1)` | 所有元素一起归一化 | 每个最后一维切片分别归一化 |
| `torch.from_numpy()` | 复制数据 | CPU 上通常共享内存 |
| `out=x` | 返回值是 x | 结果写入 x，调用通常仍返回 x |
| `zip(a, b)` | 总是完整配对 | 默认按最短序列截断 |
| `x := expr` | 比较运算 | 赋值并返回表达式的值 |
| `@property` | 普通方法 | 通过属性访问，自动调用方法 |
| `nonlocal x` | 声明全局变量 | 修改外层函数的局部变量 |
| `Future.result()` | 查询状态，不等待 | 必要时阻塞直到结果就绪 |
| `with` | 只是缩进方便 | 进入/退出时执行资源管理逻辑 |
| `raise E from e` | 替换原异常 | 保留原异常作为原因 |

---

## 12. 练习

先自己预测结果，再运行示例或修改代码验证。

1. **地址映射**：把 `block_size` 改成 4，`block_table` 改成 `[2, 7, 1]`，写出位置 `0, 3, 4, 8` 对应的 slot。
2. **广播**：对于形状 `[2, 3, 4]`，哪些形状能直接相加？
   - `[4]`
   - `[1, 4]`
   - `[2, 1, 1]`
   - `[3]`
3. **切片**：`x` 的形状是 `[2, 3, 4]`，分别写出 `x[:, 1]`、`x[1]`、`x[..., 0]` 的形状。
4. **softmax 方向**：一个形状为 `[batch, vocab]` 的 logits，应该用哪个 `dim` 才能让每个请求的词表概率之和为 1？
5. **闭包**：去掉 `nonlocal count` 后，调用计数器会发生什么？为什么？
6. **队列**：`requests = [2, 0, 3]` 时，为什么不能看到 token 数为 0 的 batch 就立刻返回？
7. **异常清理**：在 `with managed_resource("cache")` 内抛一个异常，观察 `finally` 是否仍然执行。

练习答案不直接附在本教程末尾；示例输出和源码注释已经足够验证关键行为。

---

## 13. 下一步读什么

- 想理解 KV cache 的真实数据流：继续读 [vLLM KV Cache 源码课程](../vllm_kv_cache/README.md)。
- 想看一个 token 的完整计算账：读仓库根目录的 [TinyToy 主文档](../../README.md)。
- 想追 EngineCore 的类关系：从 [core.py](../vllm_kv_cache/upstream/source/vllm/v1/engine/core.py#L63) 开始，先读 `EngineCore`，再读 `EngineCoreProc` 和 `DPEngineCoreProc`。
- 想理解地址映射的上游实现：读 [block_table.py](../vllm_kv_cache/upstream/block_table.py#L76) 的 `compute_slot_mapping`。

这份教程只解释读懂这些代码所必需的语法和模式。遇到不认识的 API，先查三件事：**输入是什么形状、输出是什么形状、是否产生复制或阻塞。** 大多数“看不懂”的代码，答案都落在这三件事上。
