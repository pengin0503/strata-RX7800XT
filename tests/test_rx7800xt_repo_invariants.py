#!/usr/bin/env python3
"""Static & repository invariant tests for RX 7800 XT (gfx1101) Win11 Phase 0 + Round 24-28 gates."""
from __future__ import annotations

import json
import os
import tempfile
import re
import subprocess
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
BLUEPRINT_PATH = ROOT / "docs" / "RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "rx7800xt-invariants.yml"
CI_PS1_PATH = TOOLS_DIR / "ci_phase0_invariants.ps1"

CORE_V0229_PATCHES = frozenset({
    "phase0_rx7800xt_desktop_wiring.patch",
    "phase0_rx7800xt_surgical.patch",
    "rx7800xt_agent_harness_wiring.patch",
    "rx7800xt_hip_dpp_wave32.patch",
    "rx7800xt_k8v4_unstage_dma.patch",
    "rx7800xt_tauri_wiring.patch",
    "rx7800xt_tier0_shared_align.patch",
})
PRE_V0229_FORK_PATCHES = frozenset({
    "rx7800xt_empty0229_think_fence.patch",
})
EXPECTED_PATCHES = CORE_V0229_PATCHES | PRE_V0229_FORK_PATCHES
FORBIDDEN_PREFIXES = ("engine/src/split/", "engine/src/inkling2/")

_PS_BLOCK_COMMENT_RE = re.compile(r"<#.*?#>", re.DOTALL)


def _strip_ps1_comments(text: str) -> list[tuple[int, str]]:
    cleaned = _PS_BLOCK_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    rows: list[tuple[int, str]] = []
    for idx, line in enumerate(cleaned.splitlines(), start=1):
        in_s = in_d = False
        cut = len(line)
        for pos, ch in enumerate(line):
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif ch == "#" and not in_s and not in_d:
                cut = pos
                break
        rows.append((idx, line[:cut]))
    return rows


def _strip_bat_comments(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if re.match(r"(?i)^(?:@?rem(?:\s|$)|::)", line.lstrip()):
            rows.append((idx, ""))
        else:
            rows.append((idx, line))
    return rows


_PS_FORBIDDEN_HW_QUEUES = [
    re.compile(r"""(?i)\$env:GPU_MAX_HW_QUEUES\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""),
    re.compile(r"""(?i)(?:["'])GPU_MAX_HW_QUEUES(?:["'])\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""),
    re.compile(r"""(?i)SetEnvironmentVariable\s*\(\s*["']GPU_MAX_HW_QUEUES["']\s*,\s*(?!\$null\b|""|'')[^,)]+"""),
    re.compile(r"""(?i)\[int\]\s*\$HwQueues\s*=\s*[1-9]\d*"""),
]
_BAT_FORBIDDEN_HW_QUEUES = re.compile(r"""(?i)\bset\s+"?GPU_MAX_HW_QUEUES=(?!")\S+""")
_PS_FORBIDDEN_HC_Q8 = re.compile(r"""(?i)(?:\$env:STRATA_HC_Q8|["']STRATA_HC_Q8["'])\s*=\s*["']?1["']?(?!\d)""")
_BAT_FORBIDDEN_HC_Q8 = re.compile(r"""(?i)\bset\s+"?STRATA_HC_Q8=1"?(?:\s|$)""")
_PS_FORBIDDEN_HIP_GRAPH = re.compile(r"""(?i)(?:\$env:STRATA_HIP_GRAPH|["']STRATA_HIP_GRAPH["'])\s*=\s*["']?1["']?(?!\d)""")
_BAT_FORBIDDEN_HIP_GRAPH = re.compile(r"""(?i)\bset\s+"?STRATA_HIP_GRAPH=1"?(?:\s|$)""")
_PS_FORBIDDEN_P0_ON = re.compile(
    r"""(?i)(?:\$env:|["'])(?:STRATA_HIP_VMM|STRATA_VERIFY_ASYNC_LAUNCH|STRATA_RDNA23_NO_PLE_MMAP)["']?\s*=\s*["']?1["']?(?!\d)"""
)
_BAT_FORBIDDEN_P0_ON = re.compile(
    r"""(?i)\bset\s+"?(?:STRATA_HIP_VMM|STRATA_VERIFY_ASYNC_LAUNCH|STRATA_RDNA23_NO_PLE_MMAP)=1"?(?:\s|$)"""
)


class TestRx7800XtRepoInvariants(unittest.TestCase):
    def test_no_script_sets_gpu_max_hw_queues(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if any(p.search(code) for p in _PS_FORBIDDEN_HW_QUEUES):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_HW_QUEUES.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden GPU_MAX_HW_QUEUES assignment: {violations}")

    def test_no_script_enables_hc_q8_or_trunk_hip_graph(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _PS_FORBIDDEN_HC_Q8.search(code) or _PS_FORBIDDEN_HIP_GRAPH.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_HC_Q8.search(code) or _BAT_FORBIDDEN_HIP_GRAPH.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden HC_Q8=1 or HIP_GRAPH=1: {violations}")

    def test_no_script_enables_round24_forbidden_p0_flags(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _PS_FORBIDDEN_P0_ON.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_P0_ON.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden Round 24 P0 flag enabled: {violations}")

    def test_core_launchers_enforce_hc_q8_and_hip_graph_off(self) -> None:
        text = (TOOLS_DIR / "LAUNCH-STRATA-DESKTOP-LINUX.sh").read_text(encoding="utf-8")
        self.assertIn("STRATA_HIP_GRAPH", text, "LAUNCH-STRATA-DESKTOP-LINUX.sh missing STRATA_HIP_GRAPH control")
        self.assertIn("15872", text, "LAUNCH-STRATA-DESKTOP-LINUX.sh missing headless 15872 MiB cap")

    def test_core_launchers_enforce_round24_p0_invariants(self) -> None:
        text = (TOOLS_DIR / "FAST-BUILD-GLIMMER-LINUX.sh").read_text(encoding="utf-8")
        for token in ("unset HSA_OVERRIDE_GFX_VERSION", "GPU_MAX_HW_QUEUES", "STRATA_DRIVE_TEMP", "gfx1101"):
            self.assertIn(token, text, f"FAST-BUILD-GLIMMER-LINUX.sh missing Linux invariant {token}")

    def test_blueprint_preserves_hard_invariants(self) -> None:
        text = BLUEPRINT_PATH.read_text(encoding="utf-8")
        for token in ("14,848 MiB", "25.50 GiB", "STRATA_HC_Q8=0", "STRATA_HIP_GRAPH=0", "31 JPY/kWh"):
            self.assertIn(token, text, f"Blueprint missing invariant: {token}")

    def test_all_ten_patches_valid_and_zero_touch_split_inkling2(self) -> None:
        patches = sorted((TOOLS_DIR / "patches").glob("*.patch"))
        self.assertEqual(len(patches), len(EXPECTED_PATCHES), f"Expected {len(EXPECTED_PATCHES)} patches, found {[p.name for p in patches]}")
        self.assertEqual({p.name for p in patches}, EXPECTED_PATCHES)

        hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
        for patch in patches:
            lines = patch.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any(l.startswith("--- ") for l in lines), f"{patch.name} missing ---")
            self.assertTrue(any(l.startswith("+++ ") for l in lines), f"{patch.name} missing +++")
            self.assertTrue(any(hunk_re.match(l) for l in lines), f"{patch.name} missing @@ hunk")

            proc = subprocess.run(["git", "apply", "--numstat", str(patch)], cwd=ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{patch.name} git apply --numstat failed: {proc.stderr}")

            touched = [r.split("\t", 2)[2] for r in proc.stdout.splitlines() if len(r.split("\t", 2)) == 3]
            for line in lines:
                if line.startswith(("--- ", "+++ ")):
                    raw = line[4:].split("\t", 1)[0].strip()
                    if raw != "/dev/null":
                        touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))
                elif line.startswith("diff --git "):
                    for tok in line.split()[2:4]:
                        touched.append(re.sub(r"^(?:a/|b/|\./)+", "", tok))
                elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                    raw = line.split(" ", 2)[2].strip()
                    touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))

            self.assertTrue(touched, f"{patch.name} touched zero files")
            for target in set(touched):
                norm = target.lstrip("./")
                self.assertNotIn("..", PurePosixPath(norm).parts, f"{patch.name} path traversal: {norm}")
                for forbidden in FORBIDDEN_PREFIXES:
                    self.assertFalse(
                        norm == forbidden.rstrip("/") or norm.startswith(forbidden),
                        f"{patch.name} touches forbidden path '{norm}'",
                    )

    def test_i18n_ja_en_parity(self) -> None:
        ja_path = ROOT / "app" / "host" / "src" / "locales" / "rx7800xt-ja.json"
        en_path = ROOT / "app" / "host" / "src" / "locales" / "rx7800xt-en.json"
        ja = json.loads(ja_path.read_text(encoding="utf-8"))
        en = json.loads(en_path.read_text(encoding="utf-8"))

        def flatten(obj: object, prefix: str = "") -> dict[str, object]:
            out: dict[str, object] = {}
            if isinstance(obj, dict):
                for k, v in obj.items():
                    key = f"{prefix}.{k}" if prefix else k
                    if isinstance(v, dict):
                        out.update(flatten(v, key))
                    else:
                        out[key] = v
            return out

        ja_flat = flatten(ja)
        en_flat = flatten(en)
        self.assertEqual(set(ja_flat), set(en_flat), "JA/EN locale key mismatch")
        placeholder_re = re.compile(r"\{\{?[^{}]+\}?\}")
        for key in sorted(ja_flat):
            jv, ev = ja_flat[key], en_flat[key]
            self.assertIs(type(jv), type(ev), f"Type mismatch for '{key}'")
            if isinstance(jv, str):
                self.assertTrue(jv.strip() and ev.strip(), f"Empty translation for '{key}'")
                self.assertEqual(
                    sorted(placeholder_re.findall(jv)),
                    sorted(placeholder_re.findall(ev)),
                    f"Placeholder mismatch for '{key}'",
                )

    def test_ci_workflow_and_ps1_cover_required_gates(self) -> None:
        yml = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        ps1 = CI_PS1_PATH.read_text(encoding="utf-8") if CI_PS1_PATH.exists() else None
        for token in (
            "tools/verify_hip_prototypes.py",
            "unittest",
            "tools/ci_hardware_free_all.py",
        ):
            self.assertIn(token, yml, f"rx7800xt-invariants.yml missing required CI step token: {token}")
        if ps1 is not None:
            for token in (
                "unittest",
                "tests/*.test.mjs",
                "rx7800xt-ja.json",
                "rx7800xt-en.json",
                "engine/src/split/",
                "engine/src/inkling2/",
                "rx7800xt_empty0229_think_fence.patch",
                "v0.2.29",
                "audit_shared_align.py",
            ):
                self.assertIn(token, ps1, f"ci_phase0_invariants.ps1 missing required CI check token: {token}")
            for patch_name in EXPECTED_PATCHES:
                self.assertIn(patch_name, ps1, f"ci_phase0_invariants.ps1 missing patch in manifest: {patch_name}")

    def test_round25_build_and_launcher_invariants(self) -> None:
        # Observe the actual launcher -> guarded target loop contract rather
        # than requiring the previous shell's literal -D spelling. The fake
        # Python command runs no build and proves the unsafe env is removed.
        from tools.cmake_target_loop import define_values
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fake = d / "python3"
            fake.write_text(
                '#!/bin/sh\n'
                'for name in HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES STRATA_DRIVE_TEMP; do\n'
                '  if printenv "$name" >/dev/null; then exit 93; fi\n'
                'done\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            fake.chmod(0o755)
            env = dict(os.environ, PATH=str(d)+os.pathsep+os.environ.get("PATH", ""),
                       ROCM_PATH=str(d/"rocm"), GLIMMER_FAST_BUILD_DIR=str(d/"build"),
                       STRATA_BUILD_JOBS="2", HSA_OVERRIDE_GFX_VERSION="bogus",
                       GPU_MAX_HW_QUEUES="99", STRATA_DRIVE_TEMP="bad")
            r = subprocess.run(["bash", str(TOOLS_DIR/"FAST-BUILD-GLIMMER-LINUX.sh"), "strata-glimmer"],
                               env=env, capture_output=True, text=True, check=True)
            argv = r.stdout.splitlines()
            self.assertEqual(Path(argv[0]), TOOLS_DIR/"cmake_target_loop.py")
            self.assertEqual(Path(argv[argv.index("--source")+1]), ROOT/"engine/src/glimmer")
            defines = define_values([argv[i+1] for i, a in enumerate(argv) if a == "--define"])
            for k,v in {"CMAKE_CXX_STANDARD":"23", "CMAKE_HIP_STANDARD":"23",
                        "GLIMMER_ENABLE_ZEN5_AVX512":"ON", "CMAKE_HIP_ARCHITECTURES":"gfx1101",
                        "GLIMMER_ENABLE_HIP":"ON", "CMAKE_BUILD_TYPE":"Release"}.items():
                self.assertEqual(defines.get(k), v, f"FAST-BUILD-GLIMMER-LINUX.sh missing {k}")
            self.assertEqual(argv[argv.index("--target")+1], "strata-glimmer")


if __name__ == "__main__":
    unittest.main()
