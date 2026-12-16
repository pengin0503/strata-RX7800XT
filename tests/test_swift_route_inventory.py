import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tools import swift_route_inventory as inv


class SwiftRouteInventoryTest(unittest.TestCase):
    def test_target_and_controls_use_actual_runner_mapping(self):
        axes, controls, non_env = inv.registry()
        self.assertEqual(axes["STRATA_RDNA3_Q6K_HEAD_WIDE"],
                         {"q6-head-wide": ["0", "1"], "q6-head-wide-pair": ["0", "2"]})
        self.assertIn("qsa-page-wave", controls["STRATA_AB_DECODE_PROBE"])
        self.assertNotIn("STRATA_AB_DECODE_PROBE", axes)
        self.assertIn("compute-profile", non_env)
        self.assertIn("q4-head", non_env)

    def test_transitive_includes_and_direct_read_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            files = {
                "engine/src/run.cpp": '#include "strata/core/helper.hpp"\n// getenv("STRATA_IGNORED")\n',
                "engine/include/strata/core/helper.hpp": '#include "r20_wired.hpp"\n',
                "engine/include/strata/core/r20_wired.hpp": (
                    'auto opt = std::getenv("STRATA_QSA_WIRED");\n'
                    'auto descr = "STRATA_QSA_DESCR";\n'
                    'setenv("STRATA_QSA_SET_ONLY", "1", 1);\n'),
                "tests/model.cpp": '#include "strata/core/r21_mock.hpp"\n',
                "engine/include/strata/core/r21_mock.hpp": 'auto opt = getenv("STRATA_QSA_MOCK");\n',
                "engine/include/strata/core/r22_unused.hpp": '// no users\n',
            }
            for name, body in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body)
            with patch.object(inv, "registry", return_value=({}, {}, [])), patch.object(inv, "FLAG_CATALOG", ()):
                result = inv.build_report(root)
        coverage = result["standalone_registry_coverage"]
        self.assertEqual(coverage["q6-head-wide"], "short_and_long_untraced")
        self.assertEqual(coverage["mtp-attn-live-chunks"], "short_and_long_untraced")
        self.assertEqual(coverage["guard"], "short_and_long_with_trace")
        self.assertEqual(coverage["qsa-wide-masks"], "standalone_only")
        flags = {row["flag"]: row for row in result["flags"]}
        self.assertEqual(flags["STRATA_QSA_WIRED"]["status"], "source_read_no_swift_ab_axis")
        self.assertEqual(flags["STRATA_QSA_WIRED"]["direct_source_reads"], ["engine/include/strata/core/r20_wired.hpp:1"])
        for flag in ("STRATA_QSA_DESCR", "STRATA_QSA_SET_ONLY"):
            self.assertEqual(flags[flag]["status"], "source_literal_no_direct_read_proven")
            self.assertFalse(flags[flag]["route_or_measurement_certified"])
        self.assertEqual(flags["STRATA_QSA_MOCK"]["status"], "prototype_header_literal_only")
        self.assertFalse(flags["STRATA_QSA_MOCK"]["direct_source_reads"])
        self.assertEqual(flags["STRATA_QSA_MOCK"]["unwired_round_header_literals"],
                         ["engine/include/strata/core/r21_mock.hpp"])
        self.assertNotIn("STRATA_IGNORED", flags)
        self.assertEqual(result["round_headers_by_status"],
                         {"engine_include_seen": 1, "no_include_seen": 1, "test_include_seen_only": 1})


if __name__ == "__main__":
    unittest.main()
