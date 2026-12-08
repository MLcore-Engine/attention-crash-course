"""Execute and test the pinned upstream AttentionSpec.page_size_bytes property."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

# Pylance follows the upstream import; runtime uses the isolated source loader.
if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec
elif __package__:
    from ._attention_spec_loader import AttentionSpec
else:
    from _attention_spec_loader import AttentionSpec


def main() -> None:
    cases = (
        (16, 2, 32, torch.bfloat16, 4096),
        (16, 2, 32, torch.float16, 4096),
        (16, 2, 32, torch.float32, 8192),
        (32, 2, 32, torch.bfloat16, 8192),
    )

    for block_size, heads, head_size, dtype, expected in cases:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=heads,
            head_size=head_size,
            dtype=dtype,
        )
        actual = spec.page_size_bytes
        assert actual == expected, (
            f"{dtype=}, {block_size=}: expected {expected}, got {actual}"
        )
        print(
            f"PASS dtype={dtype}, block_size={block_size}, "
            f"heads={heads}, head_size={head_size} -> {actual} B"
        )

    print("All tests passed. Executed the property extracted from pinned vLLM source.")


if __name__ == "__main__":
    main()
