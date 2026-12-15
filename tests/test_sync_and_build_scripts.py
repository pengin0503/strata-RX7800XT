"""RX 7800 XT 同期・ビルド・Win11ランチャー/OSチューニングスクリプトの静的検証テスト。"""
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SYNC_PS1_PATH = TOOLS_DIR / "SYNC-UPSTREAM-RX7800XT.ps1"
BUILD_BAT_PATH = TOOLS_DIR / "BUILD-CUSTOM-APP.bat"

WIN11_PS1_SCRIPTS = (
    "strata_launch_rx7800xt.ps1",
    "strata_launch_qwen4_balanced.ps1",
    "strata_win11_os_tune.ps1",
    "tune_hipblaslt_safe.ps1",
)
DESKTOP_BAT = "launch-strata-desktop-qwen4.bat"

UNSET_INVARIANTS = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
    "STRATA_DRIVE_TEMP",
    "STRATA_MTP_COND_GRAPH",
    "STRATA_MTP_DUAL_STREAM",
    "STRATA_MTP_FAST_PROB_SAMPLE",
)

REQUIRED_ENV_VALUES = {
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_Q4_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
    "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
    "STRATA_PLE_RAM_NOPIN": "1",
    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS": "900000",
}

DEC7_MTP_SHA = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
DEC4_MTP_SHA = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"


class TestSyncAndBuildScripts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ps1_text = SYNC_PS1_PATH.read_text(encoding="utf-8") if SYNC_PS1_PATH.is_file() else None
        cls.bat_text = BUILD_BAT_PATH.read_text(encoding="utf-8")
        cls.win11_ps1 = {
            name: (TOOLS_DIR / name).read_text(encoding="utf-8")
            for name in WIN11_PS1_SCRIPTS if (TOOLS_DIR / name).is_file()
        }
        cls.desktop_bat_text = (TOOLS_DIR / DESKTOP_BAT).read_text(encoding="utf-8")

    def test_invariants_gpu_hw_queues_unset_and_hc_q8_hip_graph_zero(self) -> None:
        if self.ps1_text is not None:
            self.assertIsNone(re.search(r"\$env:GPU_MAX_HW_QUEUES\s*=\s*[^\s#]+", self.ps1_text, re.IGNORECASE))
            self.assertRegex(self.ps1_text, r"Remove-Item\s+Env:GPU_MAX_HW_QUEUES")
            self.assertRegex(self.ps1_text, r'\$env:STRATA_HC_Q8\s*=\s*"0"')
            self.assertRegex(self.ps1_text, r'\$env:STRATA_HIP_GRAPH\s*=\s*"0"')

        self.assertIsNone(re.search(r'^\s*set\s+"?GPU_MAX_HW_QUEUES=[^"\r\n\s]+', self.bat_text, re.IGNORECASE | re.MULTILINE))
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+GPU_MAX_HW_QUEUES=\s*$")
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+STRATA_HC_Q8=0\s*$")
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+STRATA_HIP_GRAPH=0\s*$")

    def test_sync_five_steps_and_build_commands(self) -> None:
        if self.ps1_text is not None:
            for marker in ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]", "backup/pre-sync-", "sync/upstream-", "audit-spills", "ci_phase0_invariants.ps1", "-AutoEnforceEnv"):
                self.assertIn(marker, self.ps1_text)
        for marker in ("node --version", "npm --version", "cargo --version", "rustc --version", "--dry-run", "--features rx7800xt-custom"):
            self.assertIn(marker, self.bat_text)

    def test_win11_scripts_enforce_v0229_unset_invariants(self) -> None:
        for name, text in self.win11_ps1.items():
            for var in UNSET_INVARIANTS:
                if name == "strata_win11_os_tune.ps1":
                    self.assertIn(var, text, f"{name} must audit {var} as UNSET")
                else:
                    self.assertRegex(
                        text,
                        rf"Remove-Item\s+Env:{re.escape(var)}\b",
                        f"{name} must unset {var}",
                    )

        for var in UNSET_INVARIANTS:
            self.assertRegex(
                self.desktop_bat_text,
                rf"(?im)^\s*set\s+{re.escape(var)}=\s*$",
                f"{DESKTOP_BAT} must unset {var}",
            )

    def test_win11_scripts_enforce_v0229_env_values(self) -> None:
        for name, text in self.win11_ps1.items():
            for var, val in REQUIRED_ENV_VALUES.items():
                if name == "strata_win11_os_tune.ps1":
                    self.assertRegex(
                        text,
                        rf'"{re.escape(var)}"\s*=\s*"{re.escape(val)}"',
                        f"{name} must check {var}={val}",
                    )
                elif name == "strata_launch_rx7800xt.ps1":
                    self.assertRegex(
                        text,
                        rf'"{re.escape(var)}"\s*=\s*"{re.escape(val)}"',
                        f"{name} must set {var}={val}",
                    )
                else:
                    self.assertRegex(
                        text,
                        rf'\$env:{re.escape(var)}\s*=\s*"{re.escape(val)}"',
                        f"{name} must set {var}={val}",
                    )

        for var, val in REQUIRED_ENV_VALUES.items():
            self.assertRegex(
                self.desktop_bat_text,
                rf"(?im)^\s*set\s+{re.escape(var)}={re.escape(val)}\s*$",
                f"{DESKTOP_BAT} must set {var}={val}",
            )

    def test_win11_launchers_enforce_zero_ssd_and_caps(self) -> None:
        for name in ("strata_launch_rx7800xt.ps1", "strata_launch_qwen4_balanced.ps1"):
            if name not in self.win11_ps1:
                continue
            text = self.win11_ps1[name]
            self.assertRegex(text, r'"--ple-io"\s*,\s*"ram"', f"{name} missing --ple-io ram")
            self.assertRegex(text, r'"--conversation-spill-mib"\s*,\s*"0"', f"{name} missing --conversation-spill-mib 0")
            self.assertRegex(text, r'"--conversation-cache-min-free-mib"\s*,\s*"6656"', f"{name} missing 25.50 GiB cap flag")

        for name in (*self.win11_ps1, DESKTOP_BAT):
            text = self.desktop_bat_text if name == DESKTOP_BAT else self.win11_ps1[name]
            self.assertIn("14.50 GiB", text, f"{name} missing 14.50 GiB VRAM cap reference")
            self.assertIn("25.50 GiB", text, f"{name} missing 25.50 GiB RAM cap reference")

    def test_win11_scripts_include_dec7_mtp_sidecar_check_and_dryrun_whatif(self) -> None:
        for name in ("strata_launch_rx7800xt.ps1", "strata_launch_qwen4_balanced.ps1", "strata_win11_os_tune.ps1"):
            if name not in self.win11_ps1:
                continue
            text = self.win11_ps1[name]
            self.assertIn(DEC7_MTP_SHA, text, f"{name} missing Dec-7 MTP sidecar SHA256")
            self.assertIn(DEC4_MTP_SHA, text, f"{name} missing Dec-4 MTP sidecar SHA256 warning")

        for name, text in self.win11_ps1.items():
            self.assertRegex(text, r"SupportsShouldProcess\s*=\s*\$true", f"{name} missing SupportsShouldProcess (-WhatIf)")
            self.assertRegex(text, r"\[switch\]\s*\$DryRun", f"{name} missing -DryRun switch")
            self.assertIn("ShouldProcess", text, f"{name} missing $PSCmdlet.ShouldProcess check")

        self.assertIn("%*", self.desktop_bat_text, f"{DESKTOP_BAT} must forward -DryRun/-WhatIf via %*")


if __name__ == "__main__":
    unittest.main()
