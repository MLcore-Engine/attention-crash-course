"""Small examples that mirror syntax used in this repository's vLLM lessons."""

from __future__ import annotations

import argparse
import logging
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import torch


_T = TypeVar("_T")


def chapter_lists() -> None:
    """Nested lists, comprehensions, zip, and physical slot mapping."""
    assert list(zip(["a", "b"], [1, 2], strict=True)) == [("a", 1), ("b", 2)]
    assert {value: value**2 for value in range(3)} == {0: 0, 1: 1, 2: 4}

    print("\n=== 1. 列表、推导式与地址映射 ===")
    tokens = ["我", "爱", "推理"]
    token_ids = [10, 20, 30]
    pairs = list(zip(tokens, token_ids, strict=True))
    print("zip(strict=True):", pairs)

    squares = {token: token_id**2 for token, token_id in pairs}
    print("dict comprehension:", squares)

    keys = [
        [[float(t * 10 + h * 2 + d) for d in range(2)] for h in range(2)]
        for t in range(3)
    ]
    print("nested list K[token][kv_head][head_dim]:", keys)
    assert keys[2][1][0] == 22.0
    print("K[2][1][0]:", keys[2][1][0])

    block_size = 2
    block_table = [5, 1]
    positions = range(3)
    slots = [
        block_table[pos // block_size] * block_size + pos % block_size
        for pos in positions
    ]
    print("logical positions:", list(positions))
    print("block_table:", block_table)
    print("physical slots:", slots)
    assert slots == [10, 11, 2]

    flattened = [dim for token in keys for head in token for dim in head]
    print("flattened K:", flattened)
    print("first row via slices:", flattened[:3])
    print("last row via negative slice:", flattened[-3:])
    print("every second item:", flattened[::2])


def chapter_tensors() -> None:
    """Shape, stride, views, broadcasting, and reduction axes."""
    print("\n=== 2. Tensor、shape、stride 与广播 ===")
    t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    print("source [2, 3, 4]:\n", t)
    print("shape:", tuple(t.shape), "stride:", t.stride())
    print("dtype:", t.dtype, "device:", t.device)
    assert t.dtype is torch.float32 and t.device.type == "cpu"
    print("t[1, 2]:", t[1, 2])
    print("t[:, 1]:\n", t[:, 1])
    print("t[..., -1]:", t[..., -1])

    view = t.view(2, 12)
    assert view.data_ptr() == t.data_ptr()
    print("view [2, 12] shares storage:", view.data_ptr() == t.data_ptr())
    changed = t.transpose(0, 1)
    print("transpose(0, 1): shape", tuple(changed.shape), "stride", changed.stride())
    contiguous = changed.contiguous()
    print("transpose is contiguous:", changed.is_contiguous())
    print("contiguous() makes a copy when needed:", contiguous.data_ptr() != t.data_ptr())

    bias = torch.tensor([10.0, 20.0, 30.0, 40.0])
    print("broadcast [2, 3, 4] + [4]:\n", t + bias)

    scores = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print("sum():", scores.sum())
    print("sum(dim=1):", scores.sum(dim=1))
    print("sum(dim=1, keepdim=True):", scores.sum(dim=1, keepdim=True))
    probabilities = torch.softmax(scores, dim=-1)
    assert probabilities.shape == scores.shape
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(2))
    print("softmax(dim=-1):\n", probabilities)

    try:
        incompatible = torch.ones(2, 3) + torch.ones(4)
    except RuntimeError as error:
        print("incompatible broadcast -> RuntimeError:", error)


def chapter_numpy() -> None:
    """Vectorization, views, and the out= keyword."""
    print("\n=== 3. NumPy 向量化与 PyTorch 互操作 ===")
    req_indices = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    positions = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    max_blocks_per_req = 2
    block_size = 2
    block_table_np = np.array([[5, 1], [3, 7]], dtype=np.int32)

    block_table_indices = (
        req_indices * max_blocks_per_req + positions // block_size
    )
    block_numbers = block_table_np.ravel()[block_table_indices]
    block_offsets = positions % block_size
    slot_mapping = np.empty_like(positions)
    np.add(
        block_numbers * block_size,
        block_offsets,
        out=slot_mapping,
    )
    print("req_indices:", req_indices.tolist())
    print("positions:", positions.tolist())
    print("flattened block table:", block_table_np.ravel().tolist())
    print("block_table_indices:", block_table_indices.tolist())
    print("block_numbers:", block_numbers.tolist())
    print("slot_mapping:", slot_mapping.tolist())
    assert slot_mapping.tolist() == [10, 11, 2, 3, 6, 7]

    cpu_tensor = torch.from_numpy(block_table_np)
    cpu_tensor[0, 0] = 9
    assert block_table_np[0, 0].item() == 9
    print("torch.from_numpy shares CPU storage:", block_table_np[0, 0].item() == 9)
    print("modified NumPy block table:\n", block_table_np)
    print("CPU/GPU device:", cpu_tensor.device)
    print("int32 dtype:", cpu_tensor.dtype)


def chapter_syntax() -> None:
    """Modern annotations, walrus, comprehensions, and unpacking."""
    print("\n=== 4. 现代 Python 语法：把意图写出来 ===")
    request_ids: list[str] = ["req-1", "req-2"]
    optional_path: str | None = None
    vector: tuple[int, ...] = (1, 2, 3)
    print("built-in generics:", request_ids, vector, optional_path)

    lengths = {request_id: len(request_id) for request_id in request_ids}
    print("dict comprehension:", lengths)

    if count := len(request_ids):
        print("walrus assignment in if:", count)

    first, *rest = request_ids
    print("extended unpacking:", first, rest)

    def total(values: Sequence[int]) -> int:
        return sum(values)

    print("sum(generator):", total(value**2 for value in range(4)))

    def apply(fn: Callable[[int], int], value: int) -> int:
        return fn(value)

    print("function as argument:", apply(lambda x: x + 1, 5))

    def first(items: list[_T]) -> _T:
        return items[0]

    first_number = first([10, 20])
    first_name = first(["kv", "cache"])
    assert first_number == 10 and first_name == "kv"
    print("TypeVar keeps element type:", first_number, first_name)

    class Executor:
        pass

    executor_class: type[Executor] = Executor
    assert executor_class is Executor
    print("type[...] is the class itself:", executor_class.__name__)


def chapter_objects() -> None:
    """Classes, inheritance, properties, and dataclasses."""
    print("\n=== 5. 类、继承、property 与 dataclass ===")

    class Base:
        def describe(self) -> str:
            return "base"

    class Child(Base):
        def __init__(self, name: str) -> None:
            self.name = name

        def describe(self) -> str:
            return f"child:{super().describe()}"

        @property
        def label(self) -> str:
            return self.name.upper()

        @staticmethod
        def normalize(value: str) -> str:
            return value.strip().lower()

        @classmethod
        def create(cls, name: str) -> Child:
            return cls(name)

    child = Child.create("  Alice ")
    print("super().describe():", child.describe())
    print("property access:", child.label)
    print("staticmethod:", Child.normalize("  HELLO "))
    print("classmethod creates:", type(child).__name__, child.name)

    @dataclass
    class Request:
        request_id: str
        prompt_token_ids: list[int]
        metadata: dict[str, Any] = field(default_factory=dict)

    first_request = Request("r1", [10, 20])
    second_request = Request("r2", [30])
    first_request.metadata["user"] = "demo"
    assert first_request.metadata == {"user": "demo"}
    assert second_request.metadata == {}
    print("dataclass:", first_request)
    print("default_factory keeps dicts independent:", second_request.metadata)


def chapter_callbacks() -> None:
    """Closures, nonlocal, decorators, and context managers."""
    print("\n=== 6. 回调、闭包、装饰器与上下文管理器 ===")

    def make_counter() -> Callable[[], int]:
        count = 0

        def increment() -> int:
            nonlocal count
            count += 1
            return count

        return increment

    counter = make_counter()
    first_count = counter()
    second_count = counter()
    assert (first_count, second_count) == (1, 2)
    print("closure calls:", first_count, second_count)

    trace: list[str] = []

    def logged(fn: Callable[[int], int]) -> Callable[[int], int]:
        def wrapper(value: int) -> int:
            trace.append(f"before:{value}")
            result = fn(value)
            trace.append(f"after:{result}")
            return result

        return wrapper

    @logged
    def double(value: int) -> int:
        return value * 2

    result = double(4)
    assert result == 8
    assert trace == ["before:4", "after:8"]
    print("decorated result:", result)
    print("decorator trace:", trace)

    GiB_bytes = 1 << 30
    GiB = lambda b: b / GiB_bytes
    assert GiB(8 * 1024**3) == 8.0
    assert GiB(512 * 1024**2) == 0.5
    print("GiB_bytes:", GiB_bytes)
    print("8 GiB in bytes ->", GiB(8 * 1024**3))
    print("512 MiB in bytes ->", GiB(512 * 1024**2))

    @contextmanager
    def managed_resource(name: str) -> Iterator[None]:
        print("enter:", name)
        try:
            yield
        finally:
            print("exit:", name)

    with managed_resource("cache"):
        print("inside context")

    with ExitStack() as stack:
        stack.enter_context(managed_resource("A"))
        stack.enter_context(managed_resource("B"))
        print("inside ExitStack")


def chapter_async() -> None:
    """A deterministic queue model for EngineCore's batch pipeline."""
    print("\n=== 7. Future、队列与异步流水线 ===")

    @dataclass
    class ScheduledBatch:
        batch_id: int
        token_count: int
        output: str = field(init=False)

        def __post_init__(self) -> None:
            self.output = f"batch-{self.batch_id}:{self.token_count} tokens"

    def execute(batch: ScheduledBatch, *, block: bool) -> Future[ScheduledBatch]:
        future: Future[ScheduledBatch] = Future()
        if block:
            future.set_result(batch)
        return future

    def process_batch(batch: ScheduledBatch) -> str:
        future = execute(batch, block=False)
        future.set_result(batch)
        return future.result()

    print("Future.result():", process_batch(ScheduledBatch(1, 3)).output)

    queue_size = 2
    batch_queue: deque[tuple[Future[ScheduledBatch], ScheduledBatch]] = deque()
    requests = [2, 0, 3]
    returned: list[tuple[bool, str | None]] = []

    for batch_id, token_count in enumerate(requests, start=1):
        batch = ScheduledBatch(batch_id, token_count)
        future = execute(batch, block=False)
        model_executed = token_count > 0
        if not model_executed:
            print("empty batch -> keep scheduling")
            returned.append((False, None))
            continue

        batch_queue.appendleft((future, batch))
        if len(batch_queue) < queue_size:
            print("queue not full -> return early")
            returned.append((True, None))
            continue

        oldest_future, oldest_batch = batch_queue.pop()
        oldest_future.set_result(oldest_batch)
        output = oldest_future.result().output
        print("queue full -> wait oldest:", output)
        returned.append((True, output))

    while batch_queue:
        future, batch = batch_queue.pop()
        future.set_result(batch)
        print("drain remaining batch:", future.result().output)

    print("queue empty after drain:", len(batch_queue) == 0)
    branch_labels: list[str] = []
    for executed, output in returned:
        if not executed:
            branch_labels.append("empty")
        elif output is None:
            branch_labels.append("early")
        else:
            branch_labels.append("wait")
    print("branches taken:", branch_labels)
    assert branch_labels == ["early", "empty", "wait"]
    assert len(batch_queue) == 0


class _RecordingHandler(logging.Handler):
    """Keep records so the chapter can assert on them."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def chapter_errors() -> None:
    """try/except/finally, exception chaining, and logging."""
    print("\n=== 8. 异常、资源清理与日志 ===")
    events: list[str] = []

    def risky_operation() -> None:
        raise ValueError("block table overflow")

    try:
        risky_operation()
    except ValueError as error:
        events.append(f"except: {error}")
    finally:
        events.append("finally")
    print("cleanup order:", events)
    assert events == ["except: block table overflow", "finally"]

    def returns_inside_try() -> str:
        try:
            return "cached"
        finally:
            events.append("finally after return")

    assert returns_inside_try() == "cached"
    print("finally still runs on return:", events[-1])
    assert events[-1] == "finally after return"

    try:
        try:
            raise ValueError("bad block_size")
        except ValueError as error:
            raise RuntimeError("invalid cache config") from error
    except RuntimeError as error:
        cause = error.__cause__
        print("chained cause:", repr(cause))
        assert isinstance(cause, ValueError)

    class Shutdown(BaseException):
        """Stands in for KeyboardInterrupt or SystemExit."""

    caught_by_exception = False
    try:
        try:
            raise Shutdown
        except Exception:
            caught_by_exception = True
    except Shutdown:
        pass
    print("except Exception catches BaseException:", caught_by_exception)
    assert not caught_by_exception

    logger = logging.getLogger("tutorial")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _RecordingHandler()
    logger.addHandler(handler)
    try:
        logger.info("Initializing engine")
        try:
            raise RuntimeError("model load failed")
        except RuntimeError:
            logger.exception("Fatal error")
    finally:
        logger.removeHandler(handler)
    print("log levels:", [record.levelname for record in handler.records])
    assert [record.levelname for record in handler.records] == ["INFO", "ERROR"]
    print("logger.exception keeps traceback:",
          handler.records[1].exc_info is not None)
    assert handler.records[1].exc_info is not None


def chapter_attention() -> None:
    """The same toy attention written with Python and PyTorch."""
    print("\n=== 9. 综合例子：Toy Attention ===")
    query = [0.1 * (dim + 1) for dim in range(3)]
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
    python_scores = [
        sum(q * k for q, k in zip(query, key, strict=True)) / (3**0.5)
        for key in keys
    ]
    maximum = max(python_scores)
    exponentials = [
        torch.exp(torch.tensor(score - maximum)) for score in python_scores
    ]
    denominator = sum(exponentials)
    python_weights = [weight / denominator for weight in exponentials]
    python_output = [
        sum(python_weights[t] * values[t][dim] for t in range(3))
        for dim in range(3)
    ]
    print("Python scores:", [round(score, 6) for score in python_scores])
    print("Python weights:", [round(float(weight), 6) for weight in python_weights])
    print("Python output:", [round(float(value), 6) for value in python_output])

    expected_output = torch.tensor([4.207473, 5.207473, 6.207473])
    assert torch.allclose(torch.tensor(python_output), expected_output, atol=1e-6)

    q = torch.tensor(query)
    k = torch.tensor(keys)
    v = torch.tensor(values)
    torch_scores = (k @ q) / (q.numel() ** 0.5)
    torch_weights = torch.softmax(torch_scores, dim=0)
    torch_output = torch_weights @ v
    assert torch.allclose(torch_output, torch.tensor(python_output))
    print("PyTorch scores:", [round(value, 6) for value in torch_scores.tolist()])
    print("PyTorch weights:", [round(value, 6) for value in torch_weights.tolist()])
    print("PyTorch output:", [round(value, 6) for value in torch_output.tolist()])
    print("outputs match:", torch.allclose(torch_output, torch.tensor(python_output)))


CHAPTERS: list[Callable[[], None]] = [
    chapter_lists,
    chapter_tensors,
    chapter_numpy,
    chapter_syntax,
    chapter_objects,
    chapter_callbacks,
    chapter_async,
    chapter_errors,
    chapter_attention,
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chapter",
        type=int,
        choices=range(1, len(CHAPTERS) + 1),
        help=f"run only one chapter (1-{len(CHAPTERS)}); default: run all",
    )
    args = parser.parse_args()
    selected = CHAPTERS if args.chapter is None else [CHAPTERS[args.chapter - 1]]
    for chapter in selected:
        chapter()
    print("\nAll selected examples completed.")


if __name__ == "__main__":
    main()
