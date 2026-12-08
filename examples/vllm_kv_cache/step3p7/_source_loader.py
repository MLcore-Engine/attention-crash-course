"""Execute the pinned Step-3.7 metadata and grouping code without a GPU runtime.

Only configuration methods are retained on managers. The dense BF16 backend and
platform selection are explicit teaching inputs; no model weights are loaded.
Compiled functions keep their upstream filenames and line numbers for stepping.
"""

from __future__ import annotations

import ast
import builtins
import json
import logging
import math
import runpy
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum, unique
from fractions import Fraction
from functools import cached_property, reduce
from math import prod
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, NamedTuple, Self, cast

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "upstream" / "step3p7-source" / "vllm"
_MODULE_NAME = "_step3p7_metadata_source"
_MODULE = ModuleType(_MODULE_NAME)
sys.modules[_MODULE_NAME] = _MODULE
_NS = _MODULE.__dict__
_NS.update(globals().copy())
_NS.update(runpy.run_path(str(SOURCE / "v1/kv_cache_layout.py")))
_NS["__name__"] = _MODULE_NAME
_NS.update(
    cdiv=lambda a, b: -(a // -b),
    round_up=lambda a, b: -(a // -b) * b,
    get_dtype_size=lambda dtype: torch.empty((), dtype=dtype).element_size(),
    logger=logging.getLogger("step3p7-grouping"),
    # Needed only for the default of an unused Mamba spec class.
    MambaAttentionBackendEnum=SimpleNamespace(MAMBA2="mamba2"),
)

# These two imports occur inside upstream metadata methods. Keep their adapters
# local to the extracted code instead of replacing installed vllm modules.
_IMPORT_ADAPTERS = {
    "vllm.config.cache": SimpleNamespace(get_kv_cache_dtype_handler=lambda dtype: None),
    "vllm.v1.attention.backend": SimpleNamespace(),
}


def _source_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name in _IMPORT_ADAPTERS:
        return _IMPORT_ADAPTERS[name]
    return builtins.__import__(name, globals, locals, fromlist, level)


_NS["__builtins__"] = {**vars(builtins), "__import__": _source_import}


def _load(relative, names=None, methods=(), manager_metadata=False):
    path = SOURCE / relative
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            continue
        if names is not None and node.name not in names:
            continue
        if manager_metadata:
            keep_methods = {
                "config", "layer_config", "can_share_block_table",
                "prefix_cacheable", "prefix_replay_tokens", "sliding_window_reach",
                "max_admission_blocks", "max_allocated_blocks_per_request",
                "max_num_blocks_per_req",
            }
            node.body = [
                item for item in node.body
                if isinstance(item, (ast.Assign, ast.AnnAssign))
                or isinstance(item, ast.ClassDef) and item.name == "Params"
                or isinstance(item, ast.FunctionDef) and item.name in keep_methods
            ]
        selected.append(node)
    for class_name, method_name in methods:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        selected.append(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name))
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected,
    ], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), _NS)


_load("v1/attention/backend.py", names={"AttentionType", "MultipleOf"})
_IMPORT_ADAPTERS["vllm.v1.attention.backend"].MultipleOf = _NS["MultipleOf"]
_load("v1/kv_cache_interface.py")
_load("v1/core/single_type_kv_cache_manager.py", names={
    "SingleTypeKVCacheManager", "FullAttentionManager", "SlidingWindowManager",
    "MambaManager", "CircularBufferManager", "ChunkedLocalAttentionManager",
}, manager_metadata=True)
_load("v1/core/kv_cache_config_builder.py", names={"KVCacheConfigBuilder"})
_load("v1/core/kv_cache_planning.py")
_NS.update(
    get_kv_cache_config_builder=lambda config: _NS["DefaultKVCacheConfigBuilder"](),
    get_hisparse_kv_cache_groups=lambda config, layers: None,
)
_load("model_executor/models/step3p5.py", names={"_get_layer_type", "_get_num_attention_heads"})
_load("model_executor/layers/attention/attention.py", names={"_largest_kernel_block_within"},
      methods=[("Attention", "get_kv_cache_config")])
_load("v1/attention/backend.py", names=set(), methods=[("AttentionBackend", "customize_spec")])


class DenseBF16Backend:
    customize_spec = _NS["customize_spec"]

    @staticmethod
    def is_mla():
        return False

    @staticmethod
    def get_supported_kernel_block_sizes_for_layers(spec, layer_names):
        return [16]


class MetadataAttention(SimpleNamespace):
    get_kv_cache_config = _NS["get_kv_cache_config"]

    def get_attn_backend(self):
        return DenseBF16Backend


_NS.update(
    AttentionLayerBase=MetadataAttention,
    get_layers_from_vllm_config=lambda config, layer_type: config.compilation_config.static_forward_context,
    customize_layer_config=lambda backend, layer_config, layer_name: layer_config,
)
_load("v1/worker/gpu/attn_utils.py", names={"get_kv_cache_layer_configs"})
get_kv_cache_layer_configs = _NS["get_kv_cache_layer_configs"]
get_global_kv_cache_groups = _NS["get_global_kv_cache_groups"]


def build_metadata_config() -> Any:
    """Reconstruct only the fields consumed by the real metadata/grouping path."""
    text = SimpleNamespace(**json.loads((HERE / "config.json").read_text())["text_config"])
    config = SimpleNamespace(
        model_config=SimpleNamespace(supports_kv_cache_grouping=False),
        cache_config=SimpleNamespace(
            block_size=16, skip_page_size_padded=None,
            get_resolved_kv_cache_layout=lambda: _NS["KVCacheLayout"].LBNHC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        num_reprefillable_tokens=0,
    )
    layers = {}
    for index in range(text.num_hidden_layers):
        layer_type = _NS["_get_layer_type"](text, index)
        name = f"language_model.model.layers.{index}.self_attn.attn"
        layers[name] = MetadataAttention(
            num_heads=_NS["_get_num_attention_heads"](text, index, layer_type),
            num_kv_heads=text.num_attention_groups,
            head_size=text.head_dim, head_size_v=text.head_dim,
            attn_type=_NS["AttentionType"].DECODER,
            kv_cache_dtype="auto", kv_cache_torch_dtype=getattr(torch, text.torch_dtype),
            sliding_window=text.sliding_window if layer_type == "sliding_attention" else None,
            attn_backend=DenseBF16Backend,
            kv_sharing_target_layer_name=None, is_draft_layer=False, layer_name=name,
        )
    config.compilation_config = SimpleNamespace(static_forward_context=layers)
    return config
