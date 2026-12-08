"""Step-3.7 grouping entry: run on CPU, then Command-click the named calls.

Inputs: pinned official text config, TP=PP=DCP=1, BF16, block_size=16,
hybrid manager enabled, no MTP. This runs real metadata/grouping functions
against metadata holders and an illustrative dense backend, without weights,
GPU profiling, cache allocation, or CUDA backend selection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Static imports point to Step-3.7; runtime executes the same source via AST.
if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups
    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs

if __package__:
    from ._source_loader import build_metadata_config
    if not TYPE_CHECKING:
        from ._source_loader import get_global_kv_cache_groups, get_kv_cache_layer_configs
else:
    from _source_loader import build_metadata_config
    if not TYPE_CHECKING:
        from _source_loader import get_global_kv_cache_groups, get_kv_cache_layer_configs


def main() -> None:
    vllm_config = build_metadata_config()

    # Mirrors EngineCore._initialize_kv_caches: collect layers, then group.
    layer_configs = get_kv_cache_layer_configs(vllm_config)
    groups = get_global_kv_cache_groups(vllm_config, [layer_configs])

    print("Step-3.7-Flash | TP=1 | BF16 | block_size=16 | MTP=off")
    print(f"{len(layer_configs)} layers -> {len(groups)} groups")
    for index, group in enumerate(groups):
        layer_numbers = [int(name.split(".layers.")[1].split(".")[0]) for name in group.layer_names]
        page_sizes = sorted({spec.page_size_bytes for spec in group.kv_cache_specs.values()})
        print(f"group {index}: {group.manager_cls.__name__}, {len(layer_numbers)} layers")
        print(f"  layers: {layer_numbers}")
        print(f"  page bytes per layer: {page_sizes}")

    print("\nCommand-click get_global_kv_cache_groups above to enter the real source:")
    code = get_global_kv_cache_groups.__code__
    print(f"{code.co_filename}:{code.co_firstlineno}")


if __name__ == "__main__":
    main()
