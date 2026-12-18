"""Comprehensive hardware-free unittest suite for NemoChonk-Nano-95B-A7B
ROCm 10.2 setup, GGUF fetch & live bench automation, and Strata Desktop sidecar launcher scripts.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_SCRIPT = REPO_ROOT / "scripts" / "nemochonk_95b_rocm102_setup.sh"
LAUNCH_SCRIPT = REPO_ROOT / "scripts" / "nemochonk_95b_strata_desktop_launch.sh"
FETCH_BENCH_SCRIPT = REPO_ROOT / "scripts" / "nemochonk_95b_gguf_fetch_and_bench.sh"

EXPECTED_12_HIP_KERNELS = (
    "hip/nemochonk_gdp_householder3_gfx1101.hip",
    "hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip",
    "hip/nemochonk_moe_router_sqrelu_gfx1101.hip",
    "hip/nemochonk_hip_dispatch_gfx1101.hip",
    "hip/nemochonk_wide_residual_rope_gfx1101.hip",
    "hip/nemochonk_dequant_gemv_gfx1101.hip",
    "hip/nemochonk_gdp_bf16_gated_norm_gfx1101.hip",
    "hip/nemochonk_dsa_prefill_fused_gfx1101.hip",
    "hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip",
    "hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip",
    "hip/nemochonk_gdp_fused_gates_decode_gfx1101.hip",
    "hip/nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip",
)


def _run_bash(script: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=30,
    )


def _iter_executable_shell_lines(text: str) -> list[tuple[int, str]]:
    """Return (lineno, line) pairs excluding comments and single-quoted heredoc bodies."""
    out: list[tuple[int, str]] = []
    in_heredoc_delim: str | None = None
    for idx, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if in_heredoc_delim is not None:
            if stripped == in_heredoc_delim:
                in_heredoc_delim = None
            continue
        if not stripped or stripped.startswith("#"):
            continue
        m = re.search(r"<<-?\s*'([A-Za-z_][A-Za-z0-9_]*)'", raw)
        if m:
            in_heredoc_delim = m.group(1)
            continue
        out.append((idx, raw))
    return out


def _find_unquoted_var_expansions(line: str) -> list[str]:
    """Scan a bash line tracking single quotes, double quotes, and nested $(...)
    substitutions, returning any variable expansion ($VAR or ${VAR}) that occurs
    outside double quotes (excluding safe single-quoted literals).
    """
    unquoted: list[str] = []
    # Stack of active quoting contexts: 'dq' (double-quoted), 'cmd' (inside $(...))
    stack: list[str] = []
    in_sq = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_sq:
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'" and (not stack or stack[-1] == "cmd"):
            in_sq = True
            i += 1
            continue
        if ch == '"':
            if stack and stack[-1] == "dq":
                stack.pop()
            else:
                stack.append("dq")
            i += 1
            continue
        if ch == "$" and i + 1 < n and line[i + 1] == "(":
            stack.append("cmd")
            i += 2
            continue
        if ch == ")" and stack and stack[-1] == "cmd":
            stack.pop()
            i += 1
            continue
        if ch == "$":
            m = re.match(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[^}]+\})", line[i:])
            if m:
                in_dq = bool(stack and stack[-1] == "dq")
                if not in_dq:
                    unquoted.append(m.group(0))
                i += len(m.group(0))
                continue
        i += 1
    return unquoted


class TestNemochonkScripts(unittest.TestCase):
    def test_scripts_exist_and_executable(self) -> None:
        for script in (SETUP_SCRIPT, LAUNCH_SCRIPT, FETCH_BENCH_SCRIPT):
            self.assertTrue(script.is_file(), f"Missing script: {script}")
            self.assertTrue(os.access(script, os.X_OK), f"Script is not executable (chmod +x): {script}")

    def test_bash_syntax_valid(self) -> None:
        for script in (SETUP_SCRIPT, LAUNCH_SCRIPT, FETCH_BENCH_SCRIPT):
            res = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 0, f"bash -n failed for {script.name}: {res.stderr}")

    def test_setup_help(self) -> None:
        res = _run_bash(SETUP_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for token in (
            "--dry-run",
            "--cpu-only",
            "--hip",
            "--build-dir",
            "--help",
            "gfx1101",
            "amdrocm10.2-gfx1101",
            "12 gfx1101 HIP kernels",
        ):
            self.assertIn(token, res.stdout)

    def test_setup_dry_run_cpu_only(self) -> None:
        res = _run_bash(SETUP_SCRIPT, "--dry-run", "--cpu-only", "--build-dir", "/tmp/nc_test_cpu")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("-DNEMOCHONK_ENABLE_HIP=OFF", res.stdout)
        self.assertNotIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101", res.stdout)
        self.assertIn("/tmp/nc_test_cpu", res.stdout)
        self.assertIn("ctest --test-dir /tmp/nc_test_cpu --output-on-failure", res.stdout)
        self.assertIn("/tmp/nc_test_cpu/strata-nemochonk --self-test", res.stdout)

    def test_setup_dry_run_hip_gfx1101(self) -> None:
        res = _run_bash(SETUP_SCRIPT, "--dry-run", "--hip", "--build-dir", "/tmp/nc_test_hip", "--bench")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("-DNEMOCHONK_ENABLE_HIP=ON", res.stdout)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101", res.stdout)
        self.assertIn("ctest --test-dir /tmp/nc_test_hip --output-on-failure", res.stdout)
        self.assertIn("/tmp/nc_test_hip/strata-nemochonk --self-test", res.stdout)
        self.assertIn("nemochonk_rx7800xt_planner.py", res.stdout)

    def test_setup_dry_run_auto_graceful_without_hipcc(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k != "HSA_OVERRIDE_GFX_VERSION"}
        res = _run_bash(SETUP_SCRIPT, "--dry-run", env=clean_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("native gfx1101", res.stdout)
        self.assertIn("ctest", res.stdout)
        self.assertIn("--self-test", res.stdout)

    def test_setup_rejects_conflicting_and_invalid_flags(self) -> None:
        conflict = _run_bash(SETUP_SCRIPT, "--dry-run", "--cpu-only", "--hip")
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("mutually exclusive", conflict.stderr)

        unknown = _run_bash(SETUP_SCRIPT, "--not-a-real-flag")
        self.assertNotEqual(unknown.returncode, 0)

    def test_setup_exports_mistral5_13_env_vars(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "PYTORCH_HIP_ALLOC_CONF")
        }
        res = _run_bash(SETUP_SCRIPT, "--check-only", env=clean_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256", res.stdout)
        self.assertIn("PYTORCH_HIP_ALLOC_CONF=expandable_segments:True", res.stdout)
        self.assertIn("Mistral5#13", res.stdout)

        setup_text = SETUP_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256}"', setup_text)
        self.assertIn('export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"', setup_text)

    def test_launch_help(self) -> None:
        res = _run_bash(LAUNCH_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for token in ("--port", "--model", "--ctx", "--effort", "--threads", "--dry-run", "--help", "127.0.0.1"):
            self.assertIn(token, res.stdout)

    def test_launch_dry_run_defaults_and_preflight(self) -> None:
        res = _run_bash(LAUNCH_SCRIPT, "--dry-run")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("0-SSD FIT OK", res.stdout)
        self.assertIn("http://127.0.0.1:8080/v1", res.stdout)
        self.assertIn("--host 127.0.0.1", res.stdout)
        self.assertIn("--port 8080", res.stdout)
        self.assertIn("--ctx 131072", res.stdout)
        self.assertIn("--effort low", res.stdout)
        self.assertIn("OMP_NUM_THREADS=8", res.stdout)

    def test_launch_dry_run_custom_flags(self) -> None:
        res = _run_bash(
            LAUNCH_SCRIPT,
            "--dry-run",
            "--port",
            "18088",
            "--model",
            "/tmp/nemochonk_nano_95b.gguf",
            "--ctx",
            "262144",
            "--effort",
            "high",
            "--threads",
            "6",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("0-SSD FIT OK", res.stdout)
        self.assertIn("http://127.0.0.1:18088/v1", res.stdout)
        self.assertIn("--model /tmp/nemochonk_nano_95b.gguf", res.stdout)
        self.assertIn("--ctx 262144", res.stdout)
        self.assertIn("--effort high", res.stdout)
        self.assertIn("OMP_NUM_THREADS=6", res.stdout)

    def test_launch_rejects_zero_ssd_violation_and_bad_args(self) -> None:
        spill = _run_bash(
            LAUNCH_SCRIPT,
            "--dry-run",
            "--trunk-codec",
            "BF16",
            "--hot-codec",
            "BF16",
            "--cold-codec",
            "BF16",
        )
        self.assertNotEqual(spill.returncode, 0)
        self.assertIn("0-SSD VIOLATION", spill.stderr)

        for bad_args in (
            ("--port", "0"),
            ("--port", "70000"),
            ("--port", "abc"),
            ("--ctx", "0"),
            ("--ctx", "2000000"),
            ("--effort", "ultra"),
            ("--threads", "0"),
            ("--threads", "999"),
        ):
            r = _run_bash(LAUNCH_SCRIPT, "--dry-run", *bad_args)
            self.assertNotEqual(r.returncode, 0, f"Expected failure for {bad_args}")

    def test_security_hardening_and_quoting_hygiene(self) -> None:
        for script in (SETUP_SCRIPT, LAUNCH_SCRIPT, FETCH_BENCH_SCRIPT):
            content = script.read_text(encoding="utf-8")
            lines = content.splitlines()
            self.assertTrue(lines and lines[0] == "#!/usr/bin/env bash", f"Bad shebang in {script.name}")
            self.assertIn("set -euo pipefail", content, f"Missing strict mode in {script.name}")

            # Disallow eval, piped remote execution, and unquoted variable expansions
            for lineno, line in _iter_executable_shell_lines(content):
                self.assertIsNone(
                    re.search(r"\beval\b", line),
                    f"Forbidden 'eval' in {script.name}:{lineno}: {line}",
                )
                self.assertIsNone(
                    re.search(r"(curl|wget)\b.*\|\s*(ba)?sh\b", line),
                    f"Forbidden curl|sh pattern in {script.name}:{lineno}: {line}",
                )
                unquoted = _find_unquoted_var_expansions(line)
                self.assertEqual(
                    unquoted,
                    [],
                    f"Unquoted variable expansion {unquoted} in {script.name}:{lineno}: {line}",
                )

        # Launcher must default strictly to 127.0.0.1 loopback (never 0.0.0.0)
        launch_text = LAUNCH_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('HOST="127.0.0.1"', launch_text)
        self.assertNotIn('HOST="0.0.0.0"', launch_text)

        # Setup script must never unconditionally force HSA_OVERRIDE_GFX_VERSION
        setup_text = SETUP_SCRIPT.read_text(encoding="utf-8")
        for lineno, line in _iter_executable_shell_lines(setup_text):
            if re.match(r"^\s*(export\s+)?HSA_OVERRIDE_GFX_VERSION=", line):
                self.assertIn(
                    "${EXPLICIT_HSA_OVERRIDE}",
                    line,
                    f"HSA_OVERRIDE_GFX_VERSION must only be set when explicitly requested ({lineno}): {line}",
                )

    def test_setup_check_only_12_kernels_and_zero_ssd_advisories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            swap_high = Path(td) / "swappiness_high"
            swap_high.write_text("60\n", encoding="utf-8")
            meminfo_hi = Path(td) / "meminfo_hi"
            meminfo_hi.write_text("MemAvailable: 20000000 kB\nCached: 6291456 kB\n", encoding="utf-8")

            env_hi = dict(os.environ)
            env_hi.pop("HSA_OVERRIDE_GFX_VERSION", None)
            env_hi["NEMOCHONK_VM_SWAPPINESS_PATH"] = str(swap_high)
            env_hi["NEMOCHONK_MEMINFO_PATH"] = str(meminfo_hi)

            res = _run_bash(SETUP_SCRIPT, "--check-only", "--hip", env=env_hi)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--offload-arch=gfx1101", res.stdout)
            self.assertIn("12 kernels", res.stdout)
            combined = res.stdout + res.stderr
            for kernel_rel in EXPECTED_12_HIP_KERNELS:
                self.assertIn(kernel_rel, combined, f"Missing kernel in setup output: {kernel_rel}")
            self.assertIn("Check-only", res.stdout)
            self.assertNotIn("cmake -S", res.stdout)
            self.assertIn("vm.swappiness=60", res.stderr)
            self.assertIn("page cache holds > 4 GiB", res.stderr)

            swap_low = Path(td) / "swappiness_low"
            swap_low.write_text("1\n", encoding="utf-8")
            meminfo_ok = Path(td) / "meminfo_ok"
            meminfo_ok.write_text("MemAvailable: 24000000 kB\nCached: 1048576 kB\n", encoding="utf-8")

            env_ok = dict(os.environ)
            env_ok.pop("HSA_OVERRIDE_GFX_VERSION", None)
            env_ok["NEMOCHONK_VM_SWAPPINESS_PATH"] = str(swap_low)
            env_ok["NEMOCHONK_MEMINFO_PATH"] = str(meminfo_ok)

            res_ok = _run_bash(SETUP_SCRIPT, "--check-only", env=env_ok)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertIn("vm.swappiness=1 (OK <= 10", res_ok.stdout)
            self.assertIn("O_DIRECT / page-cache check:", res_ok.stdout)

    def test_setup_dry_run_hip_includes_offload_arch_and_12_kernels(self) -> None:
        res = _run_bash(SETUP_SCRIPT, "--dry-run", "--hip", "--build-dir", "/tmp/nc_test_hip_p7")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101", res.stdout)
        self.assertIn("-DCMAKE_HIP_FLAGS=--offload-arch=gfx1101", res.stdout)
        self.assertIn("12 kernels", res.stdout)
        combined = res.stdout + res.stderr
        self.assertIn("nemochonk_gdp_fused_gates_decode_gfx1101.hip", combined)
        self.assertIn("nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip", combined)

    def test_fetch_bench_help(self) -> None:
        res = _run_bash(FETCH_BENCH_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for token in (
            "--quant",
            "IQ3_XXS",
            "IQ2_S",
            "Q4_K",
            "--model-dir",
            "--hf-repo",
            "--sha256",
            "--port",
            "8095",
            "--dry-run",
            "--skip-download",
            "--skip-build",
            "--help",
        ):
            self.assertIn(token, res.stdout)

    def test_fetch_bench_dry_run_defaults(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "PYTORCH_HIP_ALLOC_CONF")
        }
        res = _run_bash(FETCH_BENCH_SCRIPT, "--dry-run", env=clean_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        for token in (
            "quant=IQ3_XXS",
            "port=8095",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256",
            "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True",
            "O_DIRECT alignment check:",
            "NemoChonk-Nano-95B-A7B-IQ3_XXS.gguf",
            "-DGPU_TARGETS=gfx1101",
            "strata-nemochonk --self-test",
            "--serve --warmup-tiles",
            "--port 8095",
            "nemochonk_day0_live_runner.py",
            "pswpin",
            "pswpout",
        ):
            self.assertIn(token, res.stdout)

    def test_fetch_bench_dry_run_custom_flags_and_skips(self) -> None:
        fake_sha = "a" * 64
        res = _run_bash(
            FETCH_BENCH_SCRIPT,
            "--dry-run",
            "--quant",
            "IQ2_S",
            "--model-dir",
            "/tmp/nc_models",
            "--hf-repo",
            "example-org/nemochonk-95b-gguf",
            "--sha256",
            fake_sha,
            "--port",
            "18095",
            "--skip-download",
            "--skip-build",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("quant=IQ2_S", res.stdout)
        self.assertIn("/tmp/nc_models/NemoChonk-Nano-95B-A7B-IQ2_S.gguf", res.stdout)
        self.assertIn("Skipping download (--skip-download)", res.stdout)
        self.assertIn(f"sha256sum /tmp/nc_models/NemoChonk-Nano-95B-A7B-IQ2_S.gguf (expect {fake_sha})", res.stdout)
        self.assertIn("Skipping build and --self-test (--skip-build)", res.stdout)
        self.assertIn("--port 18095", res.stdout)
        self.assertIn("http://127.0.0.1:18095", res.stdout)

        # Q4_K triggers 0-SSD headroom advisory
        res_q4 = _run_bash(FETCH_BENCH_SCRIPT, "--dry-run", "--quant", "Q4_K")
        self.assertEqual(res_q4.returncode, 0, res_q4.stderr)
        self.assertIn("NemoChonk-Nano-95B-A7B-Q4_K.gguf", res_q4.stdout)
        self.assertIn("Q4_K", res_q4.stderr)

    def test_fetch_bench_rejects_invalid_args(self) -> None:
        for bad_args in (
            ("--quant", "FP16"),
            ("--port", "0"),
            ("--port", "70000"),
            ("--port", "notaport"),
            ("--sha256", "not-a-valid-sha"),
            ("--model-dir", ""),
            ("--hf-repo", ""),
            ("--unknown-flag",),
        ):
            r = _run_bash(FETCH_BENCH_SCRIPT, "--dry-run", *bad_args)
            self.assertNotEqual(r.returncode, 0, f"Expected failure for {bad_args}")

    def test_launch_phase5_6_defaults_env_and_cli_overrides(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("NEMOCHONK_")
        }
        res_def = _run_bash(LAUNCH_SCRIPT, "--dry-run", env=clean_env)
        self.assertEqual(res_def.returncode, 0, res_def.stderr)
        for token in (
            "--prefix-caching-mode snapshot",
            "--draft-lm-head-quant mxfp4",
            "--hisparse-host-kv",
            "--mall-64mib",
            "--direct-file-io",
            "--sam-cascade",
            "NEMOCHONK_PREFIX_CACHING_MODE=snapshot",
            "NEMOCHONK_DRAFT_LM_HEAD_QUANT=mxfp4",
            "NEMOCHONK_HISPARSE_HOST_KV=1",
            "NEMOCHONK_MALL_64MIB=1",
            "NEMOCHONK_DIRECT_FILE_IO=1",
            "NEMOCHONK_SAM_CASCADE=1",
        ):
            self.assertIn(token, res_def.stdout)

        # Env-var overrides
        env_custom = dict(clean_env)
        env_custom.update(
            {
                "NEMOCHONK_PREFIX_CACHING_MODE": "block",
                "NEMOCHONK_DRAFT_LM_HEAD_QUANT": "fp8",
                "NEMOCHONK_HISPARSE_HOST_KV": "0",
                "NEMOCHONK_MALL_64MIB": "0",
                "NEMOCHONK_DIRECT_FILE_IO": "0",
                "NEMOCHONK_SAM_CASCADE": "0",
            }
        )
        res_env = _run_bash(LAUNCH_SCRIPT, "--dry-run", env=env_custom)
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        for token in (
            "--prefix-caching-mode block",
            "--draft-lm-head-quant fp8",
            "hisparse_host_kv=0",
            "mall_64mib=0",
            "direct_file_io=0",
            "sam_cascade=0",
        ):
            self.assertIn(token, res_env.stdout)

        # CLI overrides take precedence over env vars
        res_cli = _run_bash(
            LAUNCH_SCRIPT,
            "--dry-run",
            "--prefix-caching-mode",
            "snapshot",
            "--draft-lm-head-quant",
            "q4_0",
            "--hisparse-host-kv",
            "1",
            "--mall-64mib",
            "1",
            "--direct-file-io",
            "1",
            "--sam-cascade",
            "1",
            env=env_custom,
        )
        self.assertEqual(res_cli.returncode, 0, res_cli.stderr)
        for token in (
            "--prefix-caching-mode snapshot",
            "--draft-lm-head-quant q4_0",
            "--hisparse-host-kv",
            "--mall-64mib",
            "--direct-file-io",
            "--sam-cascade",
        ):
            self.assertIn(token, res_cli.stdout)

        # Invalid Phase 5/6 flags fail fast
        for bad_args in (
            ("--prefix-caching-mode", "invalid"),
            ("--draft-lm-head-quant", "int2"),
            ("--hisparse-host-kv", "2"),
            ("--mall-64mib", "yes"),
            ("--direct-file-io", "true"),
            ("--sam-cascade", "-1"),
        ):
            r = _run_bash(LAUNCH_SCRIPT, "--dry-run", *bad_args, env=clean_env)
            self.assertNotEqual(r.returncode, 0, f"Expected failure for {bad_args}")


if __name__ == "__main__":
    unittest.main()
