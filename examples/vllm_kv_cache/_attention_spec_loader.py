"""Load the pinned AttentionSpec without importing the full vLLM runtime."""

from __future__ import annotations

import ast
import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream" / "source" / "vllm"


def load_upstream_attention_spec() -> type[AttentionSpec]:
    """Compile the exact upstream property and its small source dependencies."""
    selections = {
        UPSTREAM / "utils" / "__init__.py": {"get_dtype_size"},
        UPSTREAM / "v1" / "kv_cache_interface.py": {"KVCacheSpec", "AttentionSpec"},
    }
    definitions: dict[str, ast.FunctionDef | ast.ClassDef] = {}
    for path, names in selections.items():
        tree = ast.parse(path.read_text(), filename=str(path))
        found = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        }
        if found.keys() != names:
            raise ValueError(f"Missing upstream definitions in {path}: {names - found.keys()}")
        definitions.update(found)

    module = ModuleType("_vllm_kv_cache_attention_spec_test")
    sys.modules[module.__name__] = module
    module.__dict__.update(torch=torch, dataclass=dataclass, copy=copy)
    future_annotations = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    tree = ast.Module(
        body=[
            future_annotations,
            definitions["get_dtype_size"],
            definitions["KVCacheSpec"],
            definitions["AttentionSpec"],
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(tree)
    exec(compile(tree, "<pinned vLLM source>", "exec"), module.__dict__)
    return module.__dict__["AttentionSpec"]


if not TYPE_CHECKING:
    AttentionSpec = load_upstream_attention_spec()
