"""本地 CPU 上真实执行 pinned vLLM v0.11.0 的 KV cache 启动代码（第 1~9 站）。

例子设定：2 层 Attention、每层 2 个 KV 头、head_size 32、BF16、每块 16 个 token，
profile 后留给 KV cache 的显存假设为 65536 B。

运行（在仓库根目录或本目录都可以）：
    python3 examples/vllm_kv_cache/startup_walkthrough_cpu.py \
        [--source executed|full|none] [--layout NHD|HND]

    --source executed  每站打印实际执行到的上游代码行（默认）
    --source full      每站打印被调用函数的完整源码
    --source none      只打印每站的输入输出
    --layout           KV cache 内存布局，NHD（默认）或 HND

需要 torch；仓库自带的 .venv 没有 torch，用系统 python3（3.13 + torch 2.10）。

真实执行的上游定义（逐字来自 pinned 源码，AST 抽取后 exec）：
    kv_cache_interface.py 的全部规格类
    kv_cache_utils.py 的分组 / 块数 / 配置函数
    block_pool.py 的 BlockPool
    gpu_model_runner.py 的 get_kv_cache_spec / initialize_kv_cache /
        initialize_kv_cache_tensors / _allocate_kv_cache_tensors /
        _reshape_kv_cache_tensors
    flash_attn.py 的 get_kv_cache_shape / get_kv_cache_stride_order
    worker/utils.py 的 bind_kv_cache
    gpu_worker.py 的 initialize_from_config

本地替身（只替换需要 CUDA / 进程间通信的部分）：
    第 3 站 determine_available_memory -> 只列源码，按例子假设返回 65536
    第 5 站 Worker / ModelRunner 对象 -> SimpleNamespace + 真实方法
    initialize_kv_cache 里的 may_reinitialize_input_batch /
        may_add_encoder_only_layers_to_kv_cache_config /
        maybe_add_kv_sharing_layers_to_kv_cache_groups / initialize_attn_backend
    get_kv_cache_layout -> 固定返回 NHD（或 --layout HND）
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import logging
import pickle
import re
import sys
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from math import prod
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Callable, NewType, Optional, Union

import torch

# ---------------------------------------------------------------- 路径与常量
ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "upstream" / "vllm"           # 干净 pinned 子集（行号与讲义一致）
FULL = ROOT / "upstream" / "source" / "vllm"  # 完整 pinned v0.11.0

NUM_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_SIZE = 32
BLOCK_SIZE = 16
DTYPE = torch.bfloat16
AVAILABLE_MEMORY = 65536  # 例子假设：profile 之后留给 KV cache 的字节数
MAX_MODEL_LEN = 32        # 只用于 check_enough_kv_cache_memory 的上限检查

NS: dict[str, Any] = {}
PINNED: set[str] = set()
LOGGER = logging.getLogger("pinned-vllm")
LOGGER.setLevel(logging.WARNING)


# ---------------------------------------------------------------- AST 抽取器
def _strip_decorators(node: ast.FunctionDef) -> ast.FunctionDef:
    node.decorator_list = []
    return node


def load(path: Path, names: Iterable[str] = (), methods: Iterable[tuple[str, str]] = (),
         all_classes: bool = False) -> None:
    """把 pinned 源码里的指定定义抽出来，在共享命名空间 NS 里执行。"""
    names = set(names)
    methods = list(methods)
    tree = ast.parse(path.read_text(), filename=str(path))
    picked: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and (all_classes or node.name in names):
            picked.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            picked.append(node)
    for cls_name, meth_name in methods:
        cls = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef) and n.name == cls_name)
        meth = next(m for m in cls.body
                    if isinstance(m, ast.FunctionDef) and m.name == meth_name)
        picked.append(_strip_decorators(meth))
    if not picked:
        raise ValueError(f"no definitions picked from {path}")
    future = ast.ImportFrom(module="__future__",
                            names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *picked], type_ignores=[])
    ast.fix_missing_locations(module)
    PINNED.add(str(path))
    exec(compile(module, str(path), "exec"), NS)


def load_all() -> None:
    NS.update(
        torch=torch, copy=copy, re=re, hashlib=hashlib, pickle=pickle,
        dataclass=dataclass, field=field, fields=fields, prod=prod,
        Optional=Optional, Union=Union, Any=Any, Callable=Callable,
        NewType=NewType, Iterable=Iterable, Sequence=Sequence,
        defaultdict=defaultdict, deque=deque, nullcontext=nullcontext,
        deepcopy=copy.deepcopy, logger=LOGGER, GiB_bytes=1 << 30,
        BlockHash=NewType("BlockHash", bytes),
        BlockHashWithGroupId=NewType("BlockHashWithGroupId", bytes),
        NONE_HASH=bytes(32),
        # 以下名字在真实环境里是 vLLM 的模块/类；这里只提供占位
        MambaBase=type("MambaBase", (), {}),
        DeepseekV32IndexerCache=type("DeepseekV32IndexerCache", (), {}),
        ChunkedLocalAttention=type("ChunkedLocalAttention", (), {}),
        has_kv_transfer_group=lambda: False,
    )
    load(FULL / "utils" / "__init__.py", names={"cdiv", "get_dtype_size", "sha256"})
    load(FULL / "v1" / "kv_cache_interface.py", all_classes=True)
    load(FULL / "v1" / "core" / "kv_cache_utils.py", names={
        "KVCacheBlock", "FreeKVCacheBlockQueue", "make_block_hash_with_group_id",
        "hash_block_tokens", "max_memory_usage_bytes",
        "check_enough_kv_cache_memory", "create_kv_cache_group_specs",
        "is_kv_cache_spec_uniform", "is_kv_cache_page_size_uniform",
        "is_kv_cache_type_attention_free", "_get_kv_cache_groups_uniform_spec",
        "_get_kv_cache_groups_uniform_type", "_get_kv_cache_groups_uniform_page_size",
        "get_kv_cache_config_from_groups", "get_max_concurrency_for_kv_cache_config",
        "unify_hybrid_kv_cache_specs", "get_kv_cache_groups", "get_kv_cache_configs",
        "may_override_num_blocks", "get_num_blocks", "get_uniform_page_size",
    })
    load(FULL / "v1" / "core" / "block_pool.py",
         names={"BlockHashToBlockMap", "BlockPool"})
    load(FULL / "config" / "__init__.py", names={"get_layers_from_vllm_config"})
    load(FULL / "attention" / "backends" / "abstract.py", names={"AttentionType"})
    load(FULL / "model_executor" / "models" / "utils.py", names={"extract_layer_index"})
    load(FULL / "v1" / "worker" / "utils.py", names={"bind_kv_cache"})
    load(CLEAN / "v1" / "worker" / "gpu_model_runner.py", methods=[
        ("GPUModelRunner", "get_kv_cache_spec"),
        ("GPUModelRunner", "_allocate_kv_cache_tensors"),
        ("GPUModelRunner", "_reshape_kv_cache_tensors"),
        ("GPUModelRunner", "_kv_cache_spec_attn_group_iterator"),
        ("GPUModelRunner", "initialize_kv_cache_tensors"),
        ("GPUModelRunner", "initialize_kv_cache"),
    ])
    load(FULL / "v1" / "attention" / "backends" / "flash_attn.py", methods=[
        ("FlashAttentionBackend", "get_kv_cache_shape"),
        ("FlashAttentionBackend", "get_kv_cache_stride_order"),
    ])
    load(FULL / "v1" / "worker" / "gpu_worker.py",
         methods=[("Worker", "initialize_from_config")])


# ---------------------------------------------------------------- 本地替身
class FakeAttention:
    """替身：真实环境是 vllm.attention.layer.Attention，这里只保留第 1 站读的属性。"""

    def __init__(self, num_kv_heads: int, head_size: int) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.attn_type = NS["AttentionType"].DECODER
        self.sliding_window = None
        self.kv_sharing_target_layer_name = None
        self.kv_cache: list[torch.Tensor] = []


def make_vllm_config(layout: str) -> SimpleNamespace:
    layers = {
        f"model.layers.{i}": FakeAttention(NUM_KV_HEADS, HEAD_SIZE)
        for i in range(NUM_LAYERS)
    }
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=BLOCK_SIZE, cache_dtype="auto",
            num_gpu_blocks_override=None, enable_prefix_caching=False,
            mamba_page_size_padded=None,
        ),
        model_config=SimpleNamespace(
            use_mla=False, max_model_len=MAX_MODEL_LEN, dtype=DTYPE,
            hf_config=SimpleNamespace(model_type="toy"), enable_sleep_mode=False,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        speculative_config=None,
    )


def make_flash_attn_backend() -> type:
    """替身：真实环境是 FlashAttentionBackend，这里只挂它的两个静态方法。"""

    class FakeFlashAttnBackend:
        get_kv_cache_shape = staticmethod(NS["get_kv_cache_shape"])
        get_kv_cache_stride_order = staticmethod(NS["get_kv_cache_stride_order"])

    return FakeFlashAttnBackend


def make_runner(vllm_config: SimpleNamespace) -> SimpleNamespace:
    runner = SimpleNamespace(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        kv_cache_dtype=DTYPE,
        shared_kv_cache_layers={},
        attention_chunk_size=None,
        runner_only_attn_layers=set(),
        cache_config=vllm_config.cache_config,
        model_config=vllm_config.model_config,
        compilation_config=vllm_config.compilation_config,
        speculative_config=None,
        dcp_world_size=1,
        kv_caches=[],
        attn_groups=[],
    )
    for name in ("get_kv_cache_spec", "_allocate_kv_cache_tensors",
                 "_reshape_kv_cache_tensors", "_kv_cache_spec_attn_group_iterator",
                 "initialize_kv_cache_tensors", "initialize_kv_cache"):
        setattr(runner, name, MethodType(NS[name], runner))

    # 以下 4 个在真实环境里依赖 CUDA / attention backend 注册，这里只做最小替身
    runner.may_reinitialize_input_batch = lambda kv_cache_config: None
    runner.may_add_encoder_only_layers_to_kv_cache_config = lambda: None
    runner.maybe_add_kv_sharing_layers_to_kv_cache_groups = lambda cfg: None

    backend = make_flash_attn_backend()

    def initialize_attn_backend(kv_cache_config) -> None:
        runner.attn_groups = [[
            SimpleNamespace(kv_cache_spec=group.kv_cache_spec,
                            backend=backend,
                            layer_names=group.layer_names)
            for group in kv_cache_config.kv_cache_groups
        ]]

    runner.initialize_attn_backend = initialize_attn_backend
    return runner


# ---------------------------------------------------------------- 打印与追踪
def station_header(n: int, title: str, call: str) -> None:
    print(f"\n{'=' * 78}\n第 {n} 站：{title}\n  调用：{call}\n{'-' * 78}")


def label(filename: str) -> str:
    path = Path(filename)
    try:
        return str(path.relative_to(ROOT / "upstream"))
    except ValueError:
        return path.name


def print_executed(executed: list[tuple[str, int, str, int]]) -> None:
    if not executed:
        print("  （本站在本地没有执行上游代码）")
        return
    print("  实际执行的上游代码（行号来自 pinned vLLM v0.11.0）：")
    groups: dict[tuple[str, str, int], list[int]] = {}
    order: list[tuple[str, str, int]] = []
    for filename, lineno, func_name, first in executed:
        key = (filename, func_name, first)
        if key not in groups:
            groups[key] = []
            order.append(key)
        if lineno not in groups[key]:
            groups[key].append(lineno)
    for filename, func_name, first in order:
        lines = Path(filename).read_text().splitlines()
        shown = "（推导式）" if func_name.startswith("<") else f"{func_name}()"
        print(f"  -- {label(filename)}  {shown}")
        for lineno in sorted(groups[(filename, func_name, first)]):
            print(f"    {lineno:>5}  {lines[lineno - 1].strip()}")


def print_full(names: list[str]) -> None:
    for name in names:
        obj = NS[name]
        src = inspect.getsource(obj)
        first = obj.__code__.co_firstlineno
        print(f"  -- {label(obj.__code__.co_filename)}:{first} {name}")
        for offset, line in enumerate(src.splitlines()):
            print(f"    {first + offset:>5}  {line}")


def func_range(name: str) -> tuple[str, int, int]:
    obj = NS[name]
    src, first = inspect.getsourcelines(obj)
    return obj.__code__.co_filename, first, first + len(src) - 1


def pick(executed: list[tuple[str, int, str, int]],
         names: list[str]) -> list[tuple[str, int, str, int]]:
    """只保留属于指定函数的执行行（按 pinned 源码的起止行过滤）；names 为空则全部保留。"""
    if not names:
        return executed
    ranges = [func_range(name) for name in names]
    return [item for item in executed
            if any(item[0] == rf and lo <= item[1] <= hi for rf, lo, hi in ranges)]


def traced(fn) -> tuple[Any, list[tuple[str, int, str, int]]]:
    executed: list[tuple[str, int, str, int]] = []

    def tracer(frame, event, arg):
        if event == "line" and frame.f_code.co_filename in PINNED:
            code = frame.f_code
            executed.append((code.co_filename, frame.f_lineno, code.co_name,
                             code.co_firstlineno))
        return tracer

    sys.settrace(tracer)
    try:
        result = fn()
    finally:
        sys.settrace(None)
    return result, executed


def report(executed: list[tuple[str, int, str, int]], source_mode: str,
           names: list[str]) -> None:
    if source_mode == "executed":
        print_executed(pick(executed, names))
    elif source_mode == "full":
        print_full(names)


def show(value: Any) -> str:
    return repr(value)


# ---------------------------------------------------------------- 9 站
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("executed", "full", "none"),
                        default="executed")
    parser.add_argument("--layout", choices=("NHD", "HND"), default="NHD")
    args = parser.parse_args()

    NS["get_kv_cache_layout"] = lambda: args.layout
    load_all()
    NS["Attention"] = FakeAttention  # get_kv_cache_spec 用 isinstance(..., Attention) 挑层

    vllm_config = make_vllm_config(args.layout)
    runner = make_runner(vllm_config)
    worker = SimpleNamespace(vllm_config=vllm_config, model_runner=runner)
    worker.initialize_from_config = MethodType(NS["initialize_from_config"], worker)

    # 第 1 站
    station_header(1, "每层 Attention 的规格卡", "GPUModelRunner.get_kv_cache_spec()")
    kv_cache_spec, executed = traced(runner.get_kv_cache_spec)
    report(executed, args.source, ["get_kv_cache_spec", "get_layers_from_vllm_config"])
    print("  输出：")
    for name, spec in kv_cache_spec.items():
        print(f"    {name}: {spec}")

    # 第 2 站
    station_header(2, "一页多少字节", "AttentionSpec.page_size_bytes")
    spec0 = kv_cache_spec["model.layers.0"]
    page_size, executed = traced(lambda: spec0.page_size_bytes)
    report(executed, args.source, [])
    print(f"  page_size_bytes = 2 * {spec0.block_size} * {spec0.num_kv_heads} * "
          f"{spec0.head_size} * {torch.tensor([], dtype=spec0.dtype).element_size()}"
          f" = {page_size}")

    # 第 3 站
    station_header(3, "GPU 能给 KV cache 多少字节", "Worker.determine_available_memory()")
    worker_lines = (FULL / "v1" / "worker" / "gpu_worker.py").read_text().splitlines()
    shown_range = range(221, 303) if args.source == "full" else range(221, 232)
    print("  真实实现要跑一次假 forward 并读 torch.cuda 显存峰值，本地无法执行，"
          "这里只列出 pinned 源码：")
    print("  -- source/vllm/v1/worker/gpu_worker.py  determine_available_memory()")
    for lineno in shown_range:
        print(f"    {lineno:>5}  {worker_lines[lineno - 1]}")
    if args.source != "full":
        print("    ...（221-302 行，共 82 行；--source full 可看全）")
    print("  本例按贴文假设：返回 65536")
    available_memory = AVAILABLE_MEMORY

    # 第 4 站
    station_header(4, "分组、算块数、写配置单",
                   "get_kv_cache_configs(vllm_config, [kv_cache_spec], [65536])")
    kv_cache_configs, executed = traced(
        lambda: NS["get_kv_cache_configs"](vllm_config, [kv_cache_spec],
                                           [available_memory]))
    report(executed, args.source, [])
    kv_cache_config = kv_cache_configs[0]
    print(f"  num_blocks = {kv_cache_config.num_blocks}")
    for group in kv_cache_config.kv_cache_groups:
        print(f"  group: layers={group.layer_names} spec={group.kv_cache_spec}")
    for tensor in kv_cache_config.kv_cache_tensors:
        print(f"  tensor: size={tensor.size} shared_by={tensor.shared_by}")

    # 第 5~8 站：一条真实调用链跑完，记录中间结果供后面几站展示
    raw: dict[str, torch.Tensor] = {}
    shaped: dict[str, torch.Tensor] = {}
    real_alloc = runner._allocate_kv_cache_tensors
    real_tensors = runner.initialize_kv_cache_tensors

    def spy_alloc(kv_cache_config):
        out = real_alloc(kv_cache_config)
        raw.update(out)
        return out

    def spy_tensors(kv_cache_config):
        out = real_tensors(kv_cache_config)
        shaped.update(out)
        return out

    runner._allocate_kv_cache_tensors = spy_alloc
    runner.initialize_kv_cache_tensors = spy_tensors

    station_header(5, "配置单下发到 worker",
                   "Worker.initialize_from_config(kv_cache_config)")
    _, executed = traced(lambda: worker.initialize_from_config(kv_cache_config))
    report(executed, args.source, [
        "initialize_from_config", "initialize_kv_cache",
        "initialize_kv_cache_tensors"])

    station_header(6, "真正分配显存",
                   "GPUModelRunner._allocate_kv_cache_tensors()（已在第 5 站的调用链里执行）")
    report(executed, args.source, ["_allocate_kv_cache_tensors"])
    for name, tensor in raw.items():
        print(f"    {name}: dtype={tensor.dtype} numel={tensor.numel()} "
              f"bytes={tensor.numel() * tensor.element_size()} device={tensor.device}")

    station_header(7, "把字节解释成 K/V",
                   "GPUModelRunner._reshape_kv_cache_tensors()（已在第 5 站的调用链里执行）")
    report(executed, args.source, [
        "_reshape_kv_cache_tensors", "get_kv_cache_shape",
        "get_kv_cache_stride_order"])
    for name, tensor in shaped.items():
        print(f"    {name}: shape={tuple(tensor.shape)} stride={tensor.stride()} "
              f"dtype={tensor.dtype}")
        print(f"      data_ptr 与原始 int8 缓冲区相同: "
              f"{tensor.data_ptr() == raw[name].data_ptr()}")
    kv0 = shaped["model.layers.0"]
    index = (0, 2, 0, 1, 5)
    kv0[index] = 3.0
    nonzero = torch.nonzero(raw["model.layers.0"]).flatten().tolist()
    print(f"    写入 kv0{list(index)} = 3.0 后，原始缓冲区非零字节: {nonzero}")
    element = sum(i * s for i, s in zip(index, kv0.stride()))
    terms = " + ".join(f"{i}*{s}" for i, s in zip(index, kv0.stride()))
    print(f"    按 stride 手算: {terms} = {element} 号元素，×2 字节 = {element * 2}")

    station_header(8, "把张量交给每一层",
                   "bind_kv_cache()（已在第 5 站的调用链里执行）")
    report(executed, args.source, ["bind_kv_cache", "extract_layer_index"])
    print(f"    runner.kv_caches = {[tuple(t.shape) for t in runner.kv_caches]}")
    for name, attn in vllm_config.compilation_config.static_forward_context.items():
        print(f"    {name}.kv_cache[0].shape = {tuple(attn.kv_cache[0].shape)}")

    # 第 9 站
    station_header(9, "CPU 上的登记本", "BlockPool(num_gpu_blocks=8, enable_caching=False)")
    pool, executed = traced(lambda: NS["BlockPool"](kv_cache_config.num_blocks, False))
    report(executed, args.source, [])
    print(f"    blocks = {[b.block_id for b in pool.blocks]}")
    print(f"    null_block = {pool.null_block.block_id} (is_null={pool.null_block.is_null})")
    free_before = pool.free_block_queue.num_free_blocks
    print(f"    num_free_blocks = {free_before}")
    new_blocks = pool.get_new_blocks(2)
    print(f"    get_new_blocks(2) -> {[b.block_id for b in new_blocks]} "
          f"(ref_cnt={[b.ref_cnt for b in new_blocks]})，"
          f"剩余空闲 {pool.free_block_queue.num_free_blocks}")

    print(f"\n{'=' * 78}\n小结")
    print(f"  第 1 站  {len(kv_cache_spec)} 张规格卡："
          f"{list(kv_cache_spec)}")
    print(f"  第 2 站  page_size_bytes = {page_size}")
    print(f"  第 3 站  available_memory = {available_memory}（按例子假设）")
    print(f"  第 4 站  num_blocks = {kv_cache_config.num_blocks}，"
          f"{len(kv_cache_config.kv_cache_tensors)} 个 tensor，"
          f"每个 {kv_cache_config.kv_cache_tensors[0].size} B")
    print(f"  第 6 站  torch.zeros({raw['model.layers.0'].numel()}, int8) × "
          f"{len(raw)}（CPU 代替 GPU）")
    print(f"  第 7 站  shape={tuple(kv0.shape)} stride={kv0.stride()}，"
          f"写入后非零字节 {nonzero}")
    print(f"  第 8 站  runner.kv_caches {len(runner.kv_caches)} 个张量，"
          f"每层 kv_cache 已绑定")
    print(f"  第 9 站  BlockPool {len(pool.blocks)} 块，null={pool.null_block.block_id}，"
          f"空闲 {free_before} 块，"
          f"get_new_blocks(2) -> {[b.block_id for b in new_blocks]}")
    print("\n除第 3 站和标注的替身外，以上都是 pinned vLLM v0.11.0 的真实代码。")


if __name__ == "__main__":
    main()
