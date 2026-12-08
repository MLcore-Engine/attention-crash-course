"""第 1 课走读：用一个双层小模型，按 1→9 站复现 vLLM v0.11.0 的 KV cache 初始化。

运行：python lesson01_walkthrough.py [--layout NHD|HND] [--device cpu|mps]

每一站都对应 01-显存里到底放了什么.md 中的一段源码，函数体是对上游逻辑的最小化复刻，
只保留本例会走到的分支。GPU 分配用 CPU/MPS 张量代替，字节布局完全相同。
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from typing import Optional

import torch

# ---------------------------------------------------------------- 例子参数
NUM_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_SIZE = 32
BLOCK_SIZE = 16
DTYPE = torch.bfloat16
AVAILABLE_MEMORY = 65536  # 假装 profile 后得到的 KV 预算


def station(n: int, title: str, src: str) -> None:
    print(f"\n{'=' * 70}\n第 {n} 站：{title}\n  源码：{src}\n{'-' * 70}")


# ---------------------------------------------------------------- 第 1、2 站：规格
@dataclass(frozen=True)
class FullAttentionSpec:  # kv_cache_interface.py:57-66（简化）
    block_size: int
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype

    @property
    def page_size_bytes(self) -> int:
        return 2 * self.block_size * self.num_kv_heads * self.head_size \
            * get_dtype_size(self.dtype)

    def merge(self, specs: list["FullAttentionSpec"]) -> "FullAttentionSpec":
        assert all(s == self for s in specs)
        return copy.deepcopy(self)


def get_dtype_size(dtype: torch.dtype) -> int:  # utils/__init__.py:1226-1228
    return torch.tensor([], dtype=dtype).element_size()


# ---------------------------------------------------------------- 第 4 站：配置
@dataclass
class KVCacheTensor:
    size: int
    shared_by: list[str]


@dataclass
class KVCacheGroupSpec:
    layer_names: list[str]
    kv_cache_spec: FullAttentionSpec


@dataclass
class KVCacheConfig:
    num_blocks: int
    kv_cache_tensors: list[KVCacheTensor]
    kv_cache_groups: list[KVCacheGroupSpec]


def get_kv_cache_config(specs: dict[str, FullAttentionSpec],
                        available_memory: int) -> KVCacheConfig:
    # 4a 分组：kv_cache_utils.py:744-752
    names = list(specs)
    layer_specs = [specs[n] for n in names]
    groups = [KVCacheGroupSpec(names, layer_specs[0].merge(layer_specs))]
    print(f"4a 分组：{len(groups)} 个 group，layer_names={groups[0].layer_names}")

    # 4b 块数：kv_cache_utils.py:1054-1059, 830-836, 813-827
    group_size = max(len(g.layer_names) for g in groups)
    page_sizes = {s.page_size_bytes for s in specs.values()}
    assert len(page_sizes) == 1
    page_size = page_sizes.pop()
    num_blocks = available_memory // page_size // group_size
    print(f"4b group_size={group_size}  page_size={page_size}")
    print(f"   num_blocks = {available_memory} // {page_size} // {group_size} = {num_blocks}")

    # 4c 张量配置：kv_cache_utils.py:1060-1074
    tensors = []
    for i in range(group_size):
        shared_by = [g.layer_names[i] for g in groups if i < len(g.layer_names)]
        tensors.append(KVCacheTensor(size=page_size * num_blocks, shared_by=shared_by))
    cfg = KVCacheConfig(num_blocks, tensors, groups)
    print("4c KVCacheConfig(")
    print(f"     num_blocks={cfg.num_blocks},")
    for t in cfg.kv_cache_tensors:
        print(f"     KVCacheTensor(size={t.size}, shared_by={t.shared_by}),")
    print("   )  ← 只是配置单，还没有任何张量")
    return cfg


# ---------------------------------------------------------------- 第 6~8 站：GPU 侧
def allocate(cfg: KVCacheConfig, device: str) -> dict[str, torch.Tensor]:
    # gpu_model_runner.py:3758-3786
    raw: dict[str, torch.Tensor] = {}
    for t in cfg.kv_cache_tensors:
        tensor = torch.zeros(t.size, dtype=torch.int8, device=device)
        for name in t.shared_by:
            raw[name] = tensor
    return raw


def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
    return (2, num_blocks, block_size, num_kv_heads, head_size)  # flash_attn.py:87


def get_kv_cache_stride_order(layout: str):
    return (0, 1, 2, 3, 4) if layout == "NHD" else (0, 1, 3, 2, 4)  # flash_attn.py:94-97


def reshape(cfg: KVCacheConfig, raw: dict[str, torch.Tensor],
            layout: str) -> dict[str, torch.Tensor]:
    # gpu_model_runner.py:3813-3856（只保留 attention 分支）
    kv_caches = {}
    for group in cfg.kv_cache_groups:
        spec = group.kv_cache_spec
        for name in group.layer_names:
            r = raw[name]
            assert r.numel() % spec.page_size_bytes == 0
            num_blocks = r.numel() // spec.page_size_bytes
            shape = get_kv_cache_shape(num_blocks, spec.block_size,
                                       spec.num_kv_heads, spec.head_size)
            order = get_kv_cache_stride_order(layout)
            phys_shape = tuple(shape[i] for i in order)
            inv_order = [order.index(i) for i in range(len(order))]
            kv_caches[name] = r.view(spec.dtype).view(phys_shape).permute(*inv_order)
            if name == group.layer_names[0]:
                print(f"{name}: 反推 num_blocks = {r.numel()} // {spec.page_size_bytes} = {num_blocks}")
                print(f"  逻辑 shape  {shape}")
                print(f"  stride_order {order} → 物理 shape {phys_shape}，inv_order {inv_order}")
    return kv_caches


class FakeAttention:
    def __init__(self, name: str) -> None:
        self.name = name
        self.kv_cache: list[torch.Tensor] = []


def bind_kv_cache(kv_caches, forward_context, runner_kv_caches) -> None:
    # worker/utils.py:265-319（单 attention / 每层一个名字的简化版）
    assert len(runner_kv_caches) == 0
    for name in sorted(kv_caches, key=lambda n: int(n.split(".")[-1])):
        runner_kv_caches.append(kv_caches[name])
    for name, kv in kv_caches.items():
        forward_context[name].kv_cache = [kv]


# ---------------------------------------------------------------- 第 9 站：CPU 侧
@dataclass(eq=False)
class KVCacheBlock:  # kv_cache_utils.py:169-186
    block_id: int
    ref_cnt: int = 0
    prev_free_block: Optional["KVCacheBlock"] = field(default=None, repr=False)
    next_free_block: Optional["KVCacheBlock"] = field(default=None, repr=False)
    is_null: bool = False


class FreeKVCacheBlockQueue:  # kv_cache_utils.py:238-299
    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.num_free_blocks = len(blocks)
        for i in range(len(blocks)):
            if i > 0:
                blocks[i].prev_free_block = blocks[i - 1]
            if i < len(blocks) - 1:
                blocks[i].next_free_block = blocks[i + 1]
        self.head = KVCacheBlock(-1)
        self.tail = KVCacheBlock(-1)
        self.head.next_free_block = blocks[0]
        blocks[0].prev_free_block = self.head
        self.tail.prev_free_block = blocks[-1]
        blocks[-1].next_free_block = self.tail

    def popleft(self) -> KVCacheBlock:
        first = self.head.next_free_block
        if first is self.tail or first is None:
            raise ValueError("No free blocks available")
        self.head.next_free_block = first.next_free_block
        first.next_free_block.prev_free_block = self.head
        first.prev_free_block = first.next_free_block = None
        self.num_free_blocks -= 1
        return first

    def ids(self) -> list[int]:
        out, cur = [], self.head.next_free_block
        while cur is not self.tail:
            out.append(cur.block_id)
            cur = cur.next_free_block
        return out


class BlockPool:  # block_pool.py:132-158
    def __init__(self, num_gpu_blocks: int) -> None:
        self.blocks = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
        print(f"建链表后空闲队列：{self.free_block_queue.ids()}")
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
        print(f"popleft → null_block = 块 {self.null_block.block_id}")
        print(f"最终空闲队列：{self.free_block_queue.ids()}  (num_free={self.free_block_queue.num_free_blocks})")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["NHD", "HND"], default="NHD")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    station(1, "问每层 Attention 长什么样", "gpu_model_runner.py:4047-4097")
    specs = {
        f"model.layers.{i}": FullAttentionSpec(BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE, DTYPE)
        for i in range(NUM_LAYERS)
    }
    for name, s in specs.items():
        print(f"{name}: {s}")

    station(2, "一个块（单层）多少字节", "kv_cache_interface.py:65 + utils/__init__.py:1228")
    s = specs["model.layers.0"]
    esz = get_dtype_size(DTYPE)
    print(f"get_dtype_size({DTYPE}) = {esz}")
    print(f"page_size_bytes = 2(K,V) × {s.block_size} × {s.num_kv_heads} × {s.head_size} × {esz}"
          f" = {s.page_size_bytes}")

    station(3, "KV 预算", "gpu_worker.py:221-302")
    print(f"真实流程：requested - (权重 + 激活峰值 + 非 torch)；本例直接取 {AVAILABLE_MEMORY} B")

    station(4, "生成 KVCacheConfig", "kv_cache_utils.py:744-752, 1004-1093")
    cfg = get_kv_cache_config(specs, AVAILABLE_MEMORY)
    sched_cfg = copy.deepcopy(cfg)  # generate_scheduler_kv_cache_config：深拷贝

    station(5, "配置送到 GPU 进程", "executor/abstract.py:67-75 → gpu_worker.py:307-318")
    print("Executor → collective_rpc → GPUWorker → GPUModelRunner.initialize_kv_cache（内容不变）")

    station(6, "真正分配显存", "gpu_model_runner.py:3772-3774")
    raw = allocate(cfg, args.device)
    for name, t in raw.items():
        print(f"{name}: torch.zeros({t.numel()}, dtype={t.dtype}, device={t.device})")
    print(f"总计 {sum(t.numel() for t in raw.values())} B")

    station(7, f"字节 → K/V 视图（{args.layout}）", "gpu_model_runner.py:3797-3887")
    kv = reshape(cfg, raw, args.layout)
    k0 = kv["model.layers.0"]
    print(f"结果 shape={tuple(k0.shape)} dtype={k0.dtype} stride={k0.stride()}")
    print(f"和原始 int8 共用同一块内存？{k0.data_ptr() == raw['model.layers.0'].data_ptr()}")

    blk_elems = k0.stride()[1]
    print("\n第 0 层 32768 B 的布局（按块）：")
    for kind, kname in ((0, "K"), (1, "V")):
        for b in (0, 1, 2, cfg.num_blocks - 1):
            if b == cfg.num_blocks - 1:
                print("   ...")
            start = (kind * k0.stride()[0] + b * blk_elems) * esz
            print(f"  [{start:5d}, {start + blk_elems * esz:5d})  {kname} 块{b}")

    # 预告：请求 A 第 16 个 token → 逻辑块 1 → 物理块 2，块内偏移 0
    kind, block, slot, head, dim = 0, 2, 0, 1, 5
    k0[kind, block, slot, head, dim] = 3.0
    nz = (raw["model.layers.0"] != 0).nonzero().flatten().tolist()
    s0 = k0.stride()
    expect = (kind * s0[0] + block * s0[1] + slot * s0[2] + head * s0[3] + dim * s0[4]) * esz
    print(f"\n写入 kv0[K, 块{block}, slot{slot}, 头{head}, 维{dim}] = 3.0")
    print(f"  原始 int8 里非零字节：{nz}，按 stride 手算：{expect}, {expect + 1}")
    k0.zero_()

    station(8, "绑定到每层 Attention", "worker/utils.py:265-319")
    forward_context = {n: FakeAttention(n) for n in specs}
    runner_kv_caches: list[torch.Tensor] = []
    bind_kv_cache(kv, forward_context, runner_kv_caches)
    for n, layer in forward_context.items():
        print(f"{n}.kv_cache[0] is kv['{n}'] → {layer.kv_cache[0] is kv[n]}")
    print(f"runner.kv_caches 长度 = {len(runner_kv_caches)}")

    station(9, "CPU 块台账 BlockPool", "block_pool.py:132-158, kv_cache_utils.py:238-299")
    pool = BlockPool(sched_cfg.num_blocks)

    print(f"\n{'=' * 70}\n预告第 2 课：请求 A（17 个 token）领块")
    need = -(-17 // BLOCK_SIZE)
    table = [pool.free_block_queue.popleft().block_id for _ in range(need)]
    print(f"ceil(17/16) = {need} 块 → 块表 {table}")
    for pos in (0, 15, 16):
        lb, off = divmod(pos, BLOCK_SIZE)
        print(f"  token {pos:2d} → 逻辑块 {lb} → 物理块 {table[lb]}，块内偏移 {off}"
              f" → 每层写 kv[层][0/1, {table[lb]}, {off}]")
    print(f"剩余空闲：{pool.free_block_queue.ids()}")


if __name__ == "__main__":
    main()
