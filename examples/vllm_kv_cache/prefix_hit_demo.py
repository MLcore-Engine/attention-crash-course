"""Trace request A filling KV cache, then request B hitting a 3-token prefix.

Runs the upstream v0.11.0 BlockPool / hash_block_tokens (loaded by
upstream_cpu.py). The hit lookup, allocate_slots order and slot mapping follow
the upstream logic; GPU K/V writes are only printed as slots.

Usage (from any directory):
    python examples/vllm_kv_cache/prefix_hit_demo.py
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

from upstream_cpu import load_upstream_cpu

U = load_upstream_cpu()

TOKENS_A = [11, 12, 13, 14, 15, 16, 17]
TOKENS_B = [11, 12, 13, 99, 98]  # 与 A 共享前 3 个 token


def make_request(name: str, tokens: list[int], block_size: int) -> SimpleNamespace:
    # 只有满块才有 hash，且 hash 链式依赖前一块 (kv_cache_utils.hash_block_tokens)
    parent, hashes = None, []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = U.hash_block_tokens(U.sha256, parent, tokens[start:start + block_size], None)
        hashes.append(parent)
    return SimpleNamespace(
        request_id=name, all_token_ids=tokens, block_hashes=hashes,
        lora_request=None, num_tokens=len(tokens),
    )


def schedule(pool, name: str, tokens: list[int], block_size: int) -> int:
    req = make_request(name, tokens, block_size)
    print(f"\n--- 请求 {name}: tokens={tokens}")
    print(f"[Request 创建] 满块 hash 数 = {len(req.block_hashes)}"
          f"  (每 {block_size} token 一个, 链式 parent_hash)")

    # KVCacheManager.get_computed_blocks -> FullAttentionManager.find_longest_cache_hit
    max_len = req.num_tokens - 1  # 至少重算最后一个 token 以得到 logits
    hit = []
    for block_hash in itertools.islice(req.block_hashes, max_len // block_size):
        cached = pool.get_cached_block(block_hash, [0])
        if cached is None:
            break
        hit.append(cached[0])
    num_computed = len(hit) * block_size
    print(f"[get_computed_blocks] max_cache_hit_length={max_len}, 最多查 {max_len // block_size} 块"
          f" → 命中块 {[b.block_id for b in hit]}, num_computed_tokens={num_computed}")

    # KVCacheManager.allocate_slots: touch 命中块 → 领新块 → cache_blocks
    pool.touch((hit,))
    new = pool.get_new_blocks(-(-len(tokens) // block_size) - len(hit))
    blocks = hit + new
    table = [b.block_id for b in blocks]
    print(f"[allocate_slots] touch 命中块; 新领 {[b.block_id for b in new]} → block_table={table}")
    num_full = len(tokens) // block_size
    pool.cache_full_blocks(req, blocks, len(hit), num_full, block_size, 0)
    print(f"[allocate_slots → cache_full_blocks] 满块 {table[:num_full]} 在索引中;"
          f" 尾块 {table[num_full:]} 未满不登记 (调度阶段完成, 早于 GPU 前向)")

    # Worker: BlockTable.compute_slot_mapping，只覆盖本轮要计算的 token
    print(f"[GPU 前向] {len(tokens) - num_computed} 个 token 过模型, 产生 K/V 并写入:")
    for pos in range(num_computed, len(tokens)):
        logical, offset = divmod(pos, block_size)
        slot = table[logical] * block_size + offset
        print(f"      pos{pos}(tok{tokens[pos]}) → blk{table[logical]}+{offset} = slot{slot}")
    if num_computed:
        print(f"[GPU attention 读] 历史 pos0..{num_computed - 1} 直接从命中块读 K/V, 不重算")
    print("[ref_cnt]", {b.block_id: b.ref_cnt for b in pool.blocks if b.ref_cnt},
          " 空闲队列", [b.block_id for b in pool.free_block_queue.get_all_free_blocks()])
    return num_computed


def run(block_size: int, num_blocks: int, title: str) -> int:
    print("=" * 70)
    print(f"{title} (block_size={block_size})")
    print("=" * 70)
    pool = U.BlockPool(num_blocks, enable_caching=True)
    schedule(pool, "A", TOKENS_A, block_size)
    return schedule(pool, "B", TOKENS_B, block_size)


def main() -> None:
    assert run(16, 8, "场景1: 真实配置, B 与 A 共享前 3 个 token") == 0
    assert run(1, 16, "场景2: 每块 1 token, 3 token 命中 3 块") == 3
    assert run(3, 8, "场景3: 教学配置(非合法 block_size), 3 token 命中 1 块") == 3
    print("\n断言通过: block_size=16 命中 0; block_size=1/3 命中 3 个 token。")


if __name__ == "__main__":
    main()
