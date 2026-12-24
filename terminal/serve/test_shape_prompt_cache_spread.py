"""Regression tests for omitting --prompt-cache-spread on shape engines & component: expansion (#10921/#11095/#11110)."""
import unittest
from unittest.mock import patch

from serve import glimmer_kind, hy4_kind, inkling_kind, muse_kind
from serve.server_parts import engines


class ShapePromptCacheSpreadTests(unittest.TestCase):
    def test_shape_engine_args_strip_prompt_cache_spread(self):
        cfg = {"args": ["--ctx", "8192", "--prompt-cache-spread", "--port", "8080"], "arch": "muse-glimmer"}
        for mod in (muse_kind, glimmer_kind, hy4_kind, inkling_kind):
            args = mod.engine_args(cfg, [])
            self.assertNotIn("--prompt-cache-spread", args, f"{mod.__name__} kept --prompt-cache-spread")

    def test_engine_binary_expands_component_reference(self):
        with patch.object(engines.engine_component, "is_reference", return_value=True), \
             patch.object(engines.engine_component, "expand", return_value="/opt/strata/bin/strata-glimmer"):
            resolved = engines.engine_binary("component:strata-glimmer", {"exe": "component:strata-glimmer"})
        self.assertEqual(resolved, "/opt/strata/bin/strata-glimmer")


if __name__ == "__main__":
    unittest.main()
