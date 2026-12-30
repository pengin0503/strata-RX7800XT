"""S4 (v0.2.45 #11594 / #11655): per-effort reasoning budget and image_token_budget alias.
Offline unit tests only (no server bind, no GPU)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import Service, Vision, _parse_reasoning_budget_by_effort  # noqa: E402


class VisionImageTokenBudget(unittest.TestCase):
    def test_image_token_budget_wins_over_max_tokens_alias(self):
        self.assertEqual(Vision.token_limit({"image_token_budget": 2048, "max_tokens": 300}), 2048)
        self.assertEqual(Vision.token_limit({"max_tokens": 1024}), 1024)
        self.assertEqual(Vision.token_limit({}), 300)
        self.assertEqual(Vision.token_limit({"gpu": True}), 1024)
        # A bad dedicated key is not silently replaced by the compat alias; it uses the kind default.
        self.assertEqual(Vision.token_limit({"image_token_budget": "bad", "max_tokens": 512}), 300)
        self.assertEqual(Vision.token_limit({"image_token_budget": -4}), 0)

    def test_reader_args_uses_image_token_budget(self):
        cfg = {"exe": "/x/vision", "mmproj": "/x/mmproj.gguf", "model": "/x/model.gguf",
               "gpu": True, "image_token_budget": 2048, "max_tokens": 300}
        args = Vision.reader_args(cfg)
        self.assertEqual(args[args.index("--max-tokens") + 1], "2048")


class ReasoningBudgetByEffort(unittest.TestCase):
    @staticmethod
    def _svc(by_effort=None, default=0, configured=False):
        svc = Service.__new__(Service)
        svc.reasoning_budget_tokens = default
        svc.reasoning_budget_configured = configured
        svc.reasoning_budget_by_effort = by_effort or {}
        svc.inkling = False
        return svc

    def test_effort_specific_budget_and_explicit_request_wins(self):
        svc = self._svc({"low": 4096, "high": 0}, default=1024, configured=True)
        self.assertEqual(svc.reasoning_budget({"strata_effort": "low"}), 4096)
        self.assertIsNone(svc.reasoning_budget({"strata_effort": "high"}))
        self.assertEqual(svc.reasoning_budget({}), 1024)
        self.assertEqual(svc.reasoning_budget({"strata_effort": "medium"}), 1024)
        # An explicit request budget always wins, including 0 (turn off).
        self.assertEqual(svc.reasoning_budget({"strata_effort": "low", "reasoning_budget_tokens": 1024}), 1024)
        self.assertIsNone(svc.reasoning_budget({"strata_effort": "low", "reasoning_budget_tokens": 0}))
        # reasoning_effort alias and case/whitespace normalization.
        self.assertEqual(svc.reasoning_budget({"reasoning_effort": " LOW "}), 4096)

    def test_config_parser_filters_invalid_entries(self):
        self.assertEqual(_parse_reasoning_budget_by_effort({"reasoning_budget_by_effort": {"Low": 4096, "HIGH": 0}}),
                         {"low": 4096, "high": 0})
        self.assertEqual(_parse_reasoning_budget_by_effort({"reasoning_budget_by_effort": {
            "ok": 4096.0, "bool": True, "str": "100", "none": None, "frac": 1.5, "neg": -8,
        }}), {"ok": 4096, "neg": 0})
        self.assertEqual(_parse_reasoning_budget_by_effort({}), {})
        self.assertEqual(_parse_reasoning_budget_by_effort({"reasoning_budget_by_effort": "bad"}), {})


if __name__ == "__main__":
    unittest.main()
