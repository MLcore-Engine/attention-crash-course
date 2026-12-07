"""Check installed vLLM CUDA cache writers and PagedAttention V1/V2.

Send this standalone script to an existing CUDA environment through rkc stdin.
It tests the installed extension, not the course's pinned v0.11.0 build.
"""

from importlib.metadata import version
import json
from math import ceil

import torch
from vllm import _custom_ops as ops


BLOCK_SIZE = 16
HEAD_SIZE = 32
NUM_KV_HEADS = 2
NUM_QUERY_HEADS = 4
PARTITION_SIZE = 512
DTYPE = torch.bfloat16


def check_writer(
    label: str,
    actual_key: torch.Tensor,
    actual_value: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    torch.testing.assert_close(actual_key, key, atol=0, rtol=0)
    torch.testing.assert_close(actual_value, value, atol=0, rtol=0)
    torch.cuda.synchronize()
    print(f"PASS {label}: all {key.shape[0]} tokens match exactly", flush=True)


def run_case(seq_len: int) -> int:
    num_logical_blocks = ceil(seq_len / BLOCK_SIZE)
    num_blocks = num_logical_blocks + 4
    if seq_len == 17:
        physical_blocks = torch.tensor([5, 1], device="cuda", dtype=torch.long)
    else:
        physical_blocks = torch.randperm(num_blocks, device="cuda")[:num_logical_blocks]
    block_tables = physical_blocks.to(torch.int32).unsqueeze(0).contiguous()
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
    positions = torch.arange(seq_len, device="cuda")
    slot_mapping = (
        physical_blocks[positions // BLOCK_SIZE] * BLOCK_SIZE
        + positions % BLOCK_SIZE
    )
    key = torch.randn(seq_len, NUM_KV_HEADS, HEAD_SIZE, device="cuda", dtype=DTYPE) * 0.25
    value = torch.randn_like(key) * 0.25
    query = torch.randn(1, NUM_QUERY_HEADS, HEAD_SIZE, device="cuda", dtype=DTYPE) * 0.25
    scale_tensor = torch.ones((), device="cuda", dtype=torch.float32)
    scale = HEAD_SIZE ** -0.5
    x = 16 // key.element_size()

    print(
        f"\nseq_len={seq_len}, block_size={BLOCK_SIZE}, "
        f"physical_blocks={physical_blocks.tolist()}",
        flush=True,
    )
    # NaNs in unused slots exercise the reader's partial-page masking.
    key_cache = torch.full(
        (num_blocks, NUM_KV_HEADS, HEAD_SIZE // x, BLOCK_SIZE, x),
        float("nan"), device="cuda", dtype=DTYPE,
    )
    value_cache = torch.full(
        (num_blocks, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
        float("nan"), device="cuda", dtype=DTYPE,
    )
    ops.reshape_and_cache(
        key, value, key_cache, value_cache, slot_mapping,
        "auto", scale_tensor, scale_tensor,
    )
    gathered_key = key_cache[physical_blocks].permute(0, 3, 1, 2, 4).reshape(
        -1, NUM_KV_HEADS, HEAD_SIZE
    )[:seq_len]
    gathered_value = value_cache[physical_blocks].permute(0, 3, 1, 2).reshape(
        -1, NUM_KV_HEADS, HEAD_SIZE
    )[:seq_len]
    check_writer("custom cache writer", gathered_key, gathered_value, key, value)

    for layout in ("NHD", "HND"):
        shape = (
            (2, num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
            if layout == "NHD"
            else (2, num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE)
        )
        flash_cache = torch.full(shape, float("nan"), device="cuda", dtype=DTYPE)
        if layout == "HND":
            flash_cache = flash_cache.permute(0, 1, 3, 2, 4)
        flash_key, flash_value = flash_cache.unbind(0)
        ops.reshape_and_cache_flash(
            key, value, flash_key, flash_value, slot_mapping,
            "auto", scale_tensor, scale_tensor,
        )
        gathered_key = flash_key[physical_blocks].reshape(
            -1, NUM_KV_HEADS, HEAD_SIZE
        )[:seq_len]
        gathered_value = flash_value[physical_blocks].reshape(
            -1, NUM_KV_HEADS, HEAD_SIZE
        )[:seq_len]
        check_writer(f"FlashAttention {layout} writer", gathered_key, gathered_value, key, value)

    # The reference uses original contiguous K/V, independently of the page table.
    repeats = NUM_QUERY_HEADS // NUM_KV_HEADS
    reference_key = key.float().repeat_interleave(repeats, dim=1)
    reference_value = value.float().repeat_interleave(repeats, dim=1)
    scores = torch.einsum("hd,thd->ht", query[0].float(), reference_key) * scale
    probabilities = torch.softmax(scores, dim=-1)
    reference = torch.einsum("ht,thd->hd", probabilities, reference_value).unsqueeze(0)

    for kernel in ("v1", "v2"):
        output = torch.empty_like(query)
        if kernel == "v1":
            ops.paged_attention_v1(
                output, query, key_cache, value_cache, NUM_KV_HEADS, scale,
                block_tables, seq_lens, BLOCK_SIZE, seq_len, None,
                "auto", scale_tensor, scale_tensor,
            )
        else:
            num_partitions = ceil(seq_len / PARTITION_SIZE)
            temporary_output = torch.empty(
                (1, NUM_QUERY_HEADS, num_partitions, HEAD_SIZE),
                device="cuda", dtype=DTYPE,
            )
            exp_sums = torch.empty(
                (1, NUM_QUERY_HEADS, num_partitions),
                device="cuda", dtype=torch.float32,
            )
            max_logits = torch.empty_like(exp_sums)
            ops.paged_attention_v2(
                output, exp_sums, max_logits, temporary_output,
                query, key_cache, value_cache, NUM_KV_HEADS, scale,
                block_tables, seq_lens, BLOCK_SIZE, seq_len, None,
                "auto", scale_tensor, scale_tensor,
            )
        torch.cuda.synchronize()
        torch.testing.assert_close(output.float(), reference, atol=1e-3, rtol=1e-3)
        max_error = (output.float() - reference).abs().max().item()
        print(f"PASS PagedAttention {kernel}: max_abs_error={max_error:.8f}", flush=True)
    return 5


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This test requires CUDA and an installed vLLM extension")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "vllm": version("vllm"),
        "dtype": str(DTYPE),
    }), flush=True)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    checks = sum(run_case(seq_len) for seq_len in (17, 513))
    print(f"Peak PyTorch tensor allocation: {torch.cuda.max_memory_allocated()} B", flush=True)
    print(f"RKC_KV_CUDA_TESTS_PASSED checks={checks}", flush=True)


if __name__ == "__main__":
    main()
