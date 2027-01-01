"""Local documentation contracts (no network, history fetch or engine build)."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_links as cl
import doc_pages as dp


class DocHygiene(unittest.TestCase):
    def test_archive_classification_is_explicit_not_a_date_guess(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            docs = root / "docs"
            docs.mkdir()
            active = docs / "research-2026-12-01.md"
            historical = docs / "runbook.md"
            active.write_text("# Current guide\n\nAn example: `<!-- docs-status: historical -->`.\n")
            historical.write_text("# Archived runbook\n\n<!-- docs-status: historical -->\n\n## Original heading\n")
            self.assertFalse(dp.is_archived("docs/" + active.name, root))
            self.assertTrue(dp.is_archived("docs/" + historical.name, root))
            self.assertIn("original-heading", cl.anchors_text(historical.read_text()))
            self.assertEqual(dp.current_pages(str(root)), ["docs/" + active.name])

    def test_line_references_and_removed_heading_are_detected(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cl, "ROOT", d):
            root = Path(d)
            (root / "guide.md").write_text("[C++](source.cpp#L2-L3) [Section](old.md#old-heading)\n")
            (root / "source.cpp").write_text("one\ntwo\nthree\n")
            (root / "old.md").write_text("# Old heading\n")
            self.assertEqual(cl.check_page("guide.md", want_anchors=True), [])
            # Same process: stale anchor/line caches must not mask updated files.
            (root / "source.cpp").write_text("one\n")
            (root / "old.md").write_text("# New heading\n")
            failures = cl.check_page("guide.md", want_anchors=True)
            self.assertEqual({f[-1] for f in failures}, {"no such line range", "no such heading or anchor"})
            (root / "guide.md").write_text("[Bad](source.cpp#L0) [Escape](../)\n")
            self.assertEqual({f[-1] for f in cl.check_page("guide.md", True)},
                             {"no such line range", "outside repository"})

    def test_current_and_historical_routes_are_distinct(self):
        self.assertFalse(dp.is_archived("docs/README.md", str(ROOT)))
        self.assertFalse(dp.is_archived("docs/INSTALL.md", str(ROOT)))
        self.assertFalse(dp.is_archived("docs/NEXT_ACTION.md", str(ROOT)))
        self.assertTrue(dp.is_archived("docs/WIN11_ROCM_RX7800XT_RUNBOOK.md", str(ROOT)))
        self.assertTrue(dp.is_archived("docs/RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md", str(ROOT)))
        # Historical originals and their links remain accessible: don't use
        # classification as a shortcut around an already broken reference.
        for page in ("README.md", "docs/README.md", "docs/RX7800XT_MASTER_INDEX.md",
                     "docs/ARCHIVE_AGY_LEGACY_BRIEFS.md", "docs/ARCHIVE_RX7800XT_HISTORICAL_LOGS.md",
                     "docs/research/RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md",
                     "docs/SWIFT_Q4LITE_AB.md", "docs/research/qwen4-wave7-results.md",
                     "docs/research/swift_lora_depth_2026_12_14/README.md",
                     "docs/research/swift_ple_projection_refine_2026_12_15/README.md"):
            with self.subTest(page=page):
                self.assertEqual(cl.check_page(page, True), [])


if __name__ == "__main__":
    unittest.main()
