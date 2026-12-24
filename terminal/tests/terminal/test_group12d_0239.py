"""Fork-applicable tests for v0.2.39 launch/control fixes (#10591, #10274, #10788, #10699, #10736)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import settings as S
from strata_control import engine_component as ec
from strata_control import shape_engine


class CpuIsaPreDownloadCheckTest(unittest.TestCase):
    def test_linux_pre_avx2_cpu_warns(self):
        ivy = "processor\t: 0\nflags\t\t: fpu vme de sse4_2 avx f16c\n"
        bad, missing = S.cpu_missing_avx2(platform_name="linux", machine="x86_64", cpuinfo=ivy)
        self.assertTrue(bad)
        self.assertEqual(missing, ["avx2", "fma"])
        notices = S.check_cpu_isa(platform_name="linux", machine="x86_64", cpuinfo=ivy)
        self.assertEqual(len(notices), 1)
        self.assertIn("AVX2", notices[0].text)

    def test_linux_haswell_and_arm64_pass(self):
        haswell = "processor\t: 0\nflags\t\t: sse4_2 avx avx2 fma f16c\n"
        self.assertEqual(S.cpu_missing_avx2(platform_name="linux", machine="x86_64", cpuinfo=haswell), (False, []))
        self.assertEqual(S.cpu_missing_avx2(platform_name="linux", machine="aarch64", cpuinfo=""), (False, []))

    def test_install_doc_mentions_older_cpus(self):
        text = (REPO / "docs" / "INSTALL.md").read_text(encoding="utf-8")
        self.assertIn("## Older CPUs", text)
        self.assertIn("STRATA_ISA_FLOOR", text)


class ShapeEngineAutoUpdateOptOutTest(unittest.TestCase):
    def test_strata_no_auto_update_keeps_installed_engine_offline(self):
        fake_exe = Path("/tmp/fake-strata-glimmer")
        fake_pkg = mock.Mock(version="0.1.93", backend="hip", exe=fake_exe)
        with mock.patch.dict(os.environ, {"STRATA_NO_AUTO_UPDATE": "1"}), \
             mock.patch.object(shape_engine, "installed", return_value=[fake_pkg]), \
             mock.patch.object(shape_engine, "find", return_value=fake_pkg), \
             mock.patch("strata_control.updater.open_feed", side_effect=AssertionError("must not hit network")):
            got = shape_engine.ensure("glimmer", "Muse-Glimmer", automatic=True)
            self.assertEqual(got, fake_exe)

    def test_safety_doc_mentions_no_auto_update(self):
        text = (REPO / "docs" / "SAFETY.md").read_text(encoding="utf-8")
        self.assertIn("STRATA_NO_AUTO_UPDATE=1", text)


class ShapesOnlyEngineHintTest(unittest.TestCase):
    def test_engine_missing_hints_when_only_shapes_present(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "shapes" / "glimmer" / "engine" / "0.1.93-linux-x86_64-hip").mkdir(parents=True)
            with self.assertRaises(ec.EngineMissing) as cm:
                ec.resolve(base, component_id=ec.COMPONENT_ID)
            self.assertIn("shapes/", str(cm.exception))
            self.assertIn("strata update --want-engine", str(cm.exception))


class TrainedContextAndRetuneTest(unittest.TestCase):
    def test_trained_context_allows_1m_for_inkling_and_glimmer_without_rope_warning(self):
        for fam in ("inkling-2-mini", "muse-glimmer"):
            with self.subTest(family=fam):
                s = S.LaunchSettings(family=fam, context=1048576)
                self.assertEqual(S.trained_context(s), 1048576)
                notices = S.check_context(s)
                self.assertFalse(any("rope scaling" in (n.next or "") for n in notices))

    def test_cmd_forwards_retune(self):
        text = (ROOT / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        self.assertIn('retune=bool(getattr(a, "retune", False))', text)


if __name__ == "__main__":
    unittest.main()
