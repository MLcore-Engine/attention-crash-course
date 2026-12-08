"""Integration checks for the runnable Step-3.7 source-reading entry."""

import sys
import unittest
from pathlib import Path

from group_walkthrough import (
    build_metadata_config,
    get_global_kv_cache_groups,
    get_kv_cache_layer_configs,
)

SOURCE = Path(__file__).resolve().parents[1] / "upstream/step3p7-source/vllm"


class Step3p7GroupingTest(unittest.TestCase):
    def test_official_layers_are_partitioned_by_real_source(self):
        config = build_metadata_config()
        calls = []
        previous_profile = sys.getprofile()

        def record(frame, event, arg):
            if event == "call" and str(SOURCE) in frame.f_code.co_filename:
                calls.append((frame.f_code.co_name, frame.f_code.co_filename))

        sys.setprofile(record)
        try:
            layer_configs = get_kv_cache_layer_configs(config)
            groups = get_global_kv_cache_groups(config, [layer_configs])
        finally:
            sys.setprofile(previous_profile)

        layer_numbers = [
            [int(name.split(".layers.")[1].split(".")[0]) for name in group.layer_names]
            for group in groups
        ]
        self.assertEqual(layer_numbers, [list(range(offset, 45, 4)) for offset in range(4)])
        self.assertEqual(
            [group.manager_cls.__name__ for group in groups],
            ["FullAttentionManager", *["SlidingWindowManager"] * 3],
        )
        grouped_names = [name for group in groups for name in group.layer_names]
        self.assertCountEqual(grouped_names, layer_configs)
        self.assertEqual(len(set(grouped_names)), 45)
        self.assertEqual(
            {layer.spec.page_size_bytes for layer in layer_configs.values()}, {65536}
        )
        names = [name for name, _ in calls]
        for function in (
            "get_kv_cache_layer_configs", "get_kv_cache_config",
            "get_global_kv_cache_groups", "get_kv_cache_groups_from_builder",
            "get_kv_cache_groups", "_get_kv_cache_groups_uniform_page_size",
        ):
            self.assertIn(function, names)
        grouping_files = [filename for name, filename in calls if name == "get_kv_cache_groups"]
        self.assertEqual(len(grouping_files), 2)
        self.assertEqual(set(grouping_files), {str(SOURCE / "v1/core/kv_cache_planning.py")})

    def test_global_merge_rejects_inconsistent_workers(self):
        config = build_metadata_config()
        layer_configs = get_kv_cache_layer_configs(config)
        other_worker = dict(layer_configs)
        names = list(layer_configs)
        other_worker[names[0]] = layer_configs[names[1]]
        with self.assertRaisesRegex(AssertionError, "same layer are different"):
            get_global_kv_cache_groups(config, [layer_configs, other_worker])


if __name__ == "__main__":
    unittest.main()
