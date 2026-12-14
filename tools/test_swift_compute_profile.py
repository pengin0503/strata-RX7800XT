"""CPU-only checks for explicit, reversible Swift power-profile plans."""
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("RUN-WITH-GFX1101-COMPUTE-PROFILE.sh")


class SwiftComputeProfile(unittest.TestCase):
    def execute(self, fixture, *args):
        return subprocess.run(["bash", str(SCRIPT), "--gpu-profile-only", "--dry-run",
                               "--sysfs-fixture", str(fixture), *args],
                              text=True, capture_output=True, check=False)

    def device(self, root, profiles, performance="auto"):
        device = root / "class/drm/card2/device"
        device.mkdir(parents=True)
        (device / "vendor").write_text("0x1002\n")
        (device / "device").write_text("0x747e\n")
        (device / "power_dpm_force_performance_level").write_text(performance + "\n")
        (device / "pp_power_profile_mode").write_text(profiles)
        return device

    def test_uses_advertised_ids_and_restores_previous_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            table = " 0 BOOTUP_DEFAULT\n 3 VIDEO*\n 7 COMPUTE \n"
            device = self.device(root, table, "auto")
            result = self.execute(root, "--card", "card2", "--", "strata", "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GPU profile 3 -> 7 -> 3", result.stdout)
            self.assertIn("DPM auto -> manual -> auto", result.stdout)
            self.assertNotIn("taskset", result.stdout)
            self.assertNotIn("energy_performance_preference", result.stdout)
            self.assertEqual((device / "pp_power_profile_mode").read_text(), table)
            self.assertEqual((device / "power_dpm_force_performance_level").read_text(), "auto\n")

    def test_rejects_ambiguous_active_or_compute_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            device = self.device(root, " 0 BOOTUP_DEFAULT*\n 7 COMPUTE\n 9 COMPUTE\n")
            result = self.execute(root, "--card", "card2")
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("GPU profile", result.stdout)
            (device / "pp_power_profile_mode").write_text(" 0 BOOTUP_DEFAULT\n 7 COMPUTE\n")
            self.assertNotEqual(self.execute(root, "--card", "card2").returncode, 0)

    def test_rejects_the_raphael_igpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            device = self.device(root, " 0 BOOTUP_DEFAULT*\n 5 COMPUTE\n")
            (device / "device").write_text("0x164e\n")
            self.assertNotEqual(self.execute(root, "--card", "card2").returncode, 0)

    def test_requires_explicit_card_and_does_not_allow_live_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.device(root, " 0 BOOTUP_DEFAULT*\n 5 COMPUTE\n")
            self.assertNotEqual(self.execute(root).returncode, 0)
            result = subprocess.run(["bash", str(SCRIPT), "--gpu-profile-only", "--card", "card2",
                                     "--sysfs-fixture", tmp, "--", "true"], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_handles_uppercase_hex_and_whitespace_in_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            device = self.device(root, " 0 BOOTUP_DEFAULT*\n 5 COMPUTE\n", "auto  ")
            (device / "vendor").write_text(" 0x1002 \n")
            (device / "device").write_text(" 0x747E \n")
            result = self.execute(root, "--card", "card2", "--", "strata", "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GPU profile 0 -> 5 -> 0", result.stdout)
            self.assertIn("DPM auto -> manual -> auto", result.stdout)

    def test_matches_kernel_compute_asterisk_colon_format_and_signal_traps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Linux amdgpu smu_v13_0_0_ppt.c formats active COMPUTE row as " 5        COMPUTE*:"
            table = " 0 BOOTUP_DEFAULT:\n 5        COMPUTE*:\n"
            self.device(root, table, "manual")
            result = self.execute(root, "--card", "card2", "--", "strata", "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GPU profile 5 -> 5 -> 5", result.stdout)
            self.assertIn("DPM manual -> manual -> manual", result.stdout)

        script_text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("trap restore_state EXIT", script_text)
        self.assertIn("trap 'exit 130' INT", script_text)
        self.assertIn("trap 'exit 143' TERM", script_text)
        self.assertIn("STATE_MODIFIED_DPM", script_text)
        self.assertIn("STATE_MODIFIED_PROFILE", script_text)
