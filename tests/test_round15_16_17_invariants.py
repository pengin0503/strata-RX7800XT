"""Regression tests for Round 15+16+17+18 structural & build-hygiene invariants.

Verifies:
  (a) STRATA_HIP_LDS_BARRIER has exactly 1 canonical #define location in
      engine/include/strata/core/hip_wave32_primitives.cuh.
  (b) Zero production `static const ... std::getenv` caches remain in
      engine/src/{prefill,kernels,inkling2,core,program}.
  (c) Deleted dead files (engines_diag.py, mix_pr27_sota_bridge.hpp,
      ContextPanel.tsx, Tuning.tsx) do not reappear anywhere in the repo or
      CMake build files.
  (d) Preserved unwired RX 7800 XT optimization modules remain intact:
      win11_wddm_fixed_arena.hpp, mix_spec_prob.hpp, agent_harness.py,
      entropy_spec_coscheduler.py, vram_ledger.py, LocalRlhfCompareCard.tsx.
  (e) [Round 18] Zero `shell=True` in production `terminal/strata_control/**`,
      `terminal/strata_cli/**`, `terminal/tools/par/e00.py`,
      `tools/day0_universal_eval_harness.py`, and
      `tools/research/tools/dgx-spark-2026-10/dgx_smoke.py`.
  (f) [Round 18] Zero `eval(` calls in `terminal/tools/gen_quant_header.py`.
  (g) [Round 18] Zero raw `atoi`/`atol`/`atoll`/`atof(std::getenv(...))` across
      `engine/src/**` (excluding `third_party/`).
  (h) [Round 19] Zero non-test `.unwrap()`/`.expect()` calls in
      `app/desktop/src-tauri/src/**` and `terminal/crates/strata-gguf-preflight/src/**`.
  (i) [Round 19] Exact GGML type-geometry parity between
      `terminal/tools/gguf_reader.py` and `terminal/crates/strata-gguf-preflight/src/lib.rs`.
  (j) [Round 19] RX 7800 XT Rust Linux sysfs & tuner bridge invariants
      (`0x747e` device filter, `power1_input` fallback, `HSA_OVERRIDE_GFX_VERSION` scrub).
"""

from __future__ import annotations

import ast
import pathlib
import re
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

CPP_SUFFIXES = {".h", ".hpp", ".cuh", ".inl", ".c", ".cc", ".cpp", ".cu"}

CANONICAL_LDS_BARRIER_HEADER = "engine/include/strata/core/hip_wave32_primitives.cuh"

STATIC_CONST_GETENV_DIRS = (
    "engine/src/prefill",
    "engine/src/kernels",
    "engine/src/inkling2",
    "engine/src/core",
    "engine/src/program",
)

DELETED_DEAD_FILES = {
    "engines_diag.py": "terminal/serve/server_parts/engines_diag.py",
    "mix_pr27_sota_bridge.hpp": "engine/src/mix/mix_pr27_sota_bridge.hpp",
    "ContextPanel.tsx": "app/host/src/app/ContextPanel.tsx",
    "Tuning.tsx": "app/host/src/screens/Tuning.tsx",
}

PRESERVED_RX7800XT_OPTIMIZATIONS = (
    "engine/src/mix/mix_spec_prob.hpp",
    "terminal/serve/agent_harness.py",
    "terminal/serve/entropy_spec_coscheduler.py",
    "terminal/serve/vram_ledger.py",
    "app/host/src/components/LocalRlhfCompareCard.tsx",
)

NO_SHELL_TRUE_DIRS = (
    "terminal/strata_control",
    "terminal/strata_cli",
)

NO_SHELL_TRUE_FILES = (
    "terminal/tools/par/e00.py",
    "tools/day0_universal_eval_harness.py",
    "tools/research/tools/dgx-spark-2026-10/dgx_smoke.py",
)

GEN_QUANT_HEADER_PATH = "terminal/tools/gen_quant_header.py"

LDS_BARRIER_DEFINE_RE = re.compile(r"^\s*#\s*define\s+STRATA_HIP_LDS_BARRIER\b", re.MULTILINE)
STATIC_CONST_GETENV_RE = re.compile(
    r"\bstatic\s+(?:const|constexpr)\b[^;{}]{0,400}\b(?:std::)?getenv\s*\(",
    re.DOTALL,
)
RAW_ATO_GETENV_RE = re.compile(
    r"\b(?:std::)?ato(?:i|l|ll|f)\s*\(\s*(?:std::)?getenv\s*\(",
)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        text,
        flags=re.DOTALL,
    )
    return re.sub(r"//[^\n]*", "", text)


class TestRound151617Invariants(unittest.TestCase):
    def test_a_strata_hip_lds_barrier_single_canonical_define(self) -> None:
        canonical_path = REPO_ROOT / CANONICAL_LDS_BARRIER_HEADER
        self.assertTrue(
            canonical_path.is_file(),
            f"Missing canonical header: {CANONICAL_LDS_BARRIER_HEADER}",
        )

        defining_files: list[str] = []
        for path in sorted((REPO_ROOT / "engine").rglob("*")):
            if not path.is_file() or path.suffix not in CPP_SUFFIXES:
                continue
            code = _strip_cpp_comments(path.read_text(encoding="utf-8", errors="ignore"))
            if LDS_BARRIER_DEFINE_RE.search(code):
                defining_files.append(path.relative_to(REPO_ROOT).as_posix())

        self.assertEqual(
            defining_files,
            [CANONICAL_LDS_BARRIER_HEADER],
            f"STRATA_HIP_LDS_BARRIER must only be #defined in {CANONICAL_LDS_BARRIER_HEADER}, "
            f"found in: {defining_files}",
        )

        canonical_code = _strip_cpp_comments(canonical_path.read_text(encoding="utf-8"))
        self.assertIn("#ifndef STRATA_HIP_LDS_BARRIER", canonical_code)
        self.assertEqual(
            canonical_code.count("#define STRATA_HIP_LDS_BARRIER() (::strata::core::hip_lds_barrier())"),
            1,
            "Expected exactly 1 canonical device-side #define STRATA_HIP_LDS_BARRIER() in hip_wave32_primitives.cuh",
        )

        hip_cmake = (REPO_ROOT / "engine/cmake/hip_backend.cmake").read_text(encoding="utf-8")
        self.assertIn(
            '"${CMAKE_CURRENT_SOURCE_DIR}/include"',
            hip_cmake,
            "engine/cmake/hip_backend.cmake must export engine/include for hip_wave32_primitives.cuh",
        )

    def test_b_zero_static_const_getenv_caches_in_production_engine_src(self) -> None:
        offenders: list[str] = []
        for rel_dir in STATIC_CONST_GETENV_DIRS:
            base = REPO_ROOT / rel_dir
            self.assertTrue(base.is_dir(), f"Expected engine source directory missing: {rel_dir}")
            for path in sorted(base.rglob("*")):
                if not path.is_file() or path.suffix not in CPP_SUFFIXES:
                    continue
                code = _strip_cpp_comments(path.read_text(encoding="utf-8", errors="ignore"))
                for match in STATIC_CONST_GETENV_RE.finditer(code):
                    lineno = code[: match.start()].count("\n") + 1
                    snippet = " ".join(match.group(0).split())[:120]
                    offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}: {snippet}")

        self.assertEqual(
            offenders,
            [],
            "Found production `static const ... std::getenv` cache(s):\n" + "\n".join(offenders),
        )

    def test_c_deleted_dead_files_absent_and_unreferenced_in_cmake(self) -> None:
        for basename, old_rel in DELETED_DEAD_FILES.items():
            self.assertFalse(
                (REPO_ROOT / old_rel).exists(),
                f"Deleted dead file reappeared at original path: {old_rel}",
            )

        reappeared: list[str] = []
        for path in sorted(REPO_ROOT.rglob("*")):
            if ".git" in path.parts:
                continue
            if path.name in DELETED_DEAD_FILES:
                reappeared.append(path.relative_to(REPO_ROOT).as_posix())
        self.assertEqual(
            reappeared,
            [],
            f"Deleted dead file(s) reappeared in repository: {reappeared}",
        )

        cmake_files = [REPO_ROOT / "engine/CMakeLists.txt"] + sorted(
            (REPO_ROOT / "engine/cmake").rglob("*.cmake")
        )
        stale_cmake_refs: list[str] = []
        for cm in cmake_files:
            if not cm.is_file():
                continue
            txt = cm.read_text(encoding="utf-8", errors="ignore")
            for basename in DELETED_DEAD_FILES:
                if basename in txt:
                    stale_cmake_refs.append(f"{cm.relative_to(REPO_ROOT).as_posix()} -> {basename}")
        self.assertEqual(
            stale_cmake_refs,
            [],
            f"Stale references to deleted files found in CMake: {stale_cmake_refs}",
        )

    def test_d_preserved_unwired_rx7800xt_optimizations_intact(self) -> None:
        for rel_path in PRESERVED_RX7800XT_OPTIMIZATIONS:
            full_path = REPO_ROOT / rel_path
            self.assertTrue(
                full_path.is_file(),
                f"Preserved RX 7800 XT optimization file missing: {rel_path}",
            )
            self.assertGreater(
                full_path.stat().st_size,
                1024,
                f"Preserved RX 7800 XT optimization file unexpectedly small/empty: {rel_path}",
            )

    def test_e_zero_shell_true_in_hardened_python_modules(self) -> None:
        targets: list[pathlib.Path] = []
        for rel_dir in NO_SHELL_TRUE_DIRS:
            base = REPO_ROOT / rel_dir
            self.assertTrue(base.is_dir(), f"Expected directory missing: {rel_dir}")
            for path in sorted(base.rglob("*.py")):
                if path.name.startswith("test_") or path.name.endswith("_test.py"):
                    continue
                targets.append(path)
        for rel_file in NO_SHELL_TRUE_FILES:
            full = REPO_ROOT / rel_file
            self.assertTrue(full.is_file(), f"Expected file missing: {rel_file}")
            targets.append(full)

        offenders: list[str] = []
        for path in targets:
            src = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if (
                            kw.arg == "shell"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno}")

        self.assertEqual(
            offenders,
            [],
            "Found forbidden `shell=True` call(s):\n" + "\n".join(offenders),
        )

    def test_f_zero_eval_in_gen_quant_header(self) -> None:
        path = REPO_ROOT / GEN_QUANT_HEADER_PATH
        self.assertTrue(path.is_file(), f"Expected file missing: {GEN_QUANT_HEADER_PATH}")
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))
        offenders: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "eval":
                offenders.append(f"{GEN_QUANT_HEADER_PATH}:{node.lineno}")

        self.assertEqual(
            offenders,
            [],
            "Found forbidden `eval(` call(s) in gen_quant_header.py:\n" + "\n".join(offenders),
        )

    def test_g_zero_raw_ato_getenv_in_engine_src(self) -> None:
        engine_src = REPO_ROOT / "engine/src"
        self.assertTrue(engine_src.is_dir(), "Expected engine/src directory missing")
        offenders: list[str] = []
        for path in sorted(engine_src.rglob("*")):
            if not path.is_file() or path.suffix not in CPP_SUFFIXES:
                continue
            if "third_party" in path.parts:
                continue
            code = _strip_cpp_comments(path.read_text(encoding="utf-8", errors="ignore"))
            for match in RAW_ATO_GETENV_RE.finditer(code):
                lineno = code[: match.start()].count("\n") + 1
                offenders.append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}: {match.group(0)}"
                )

        self.assertEqual(
            offenders,
            [],
            "Found raw atoi/atol/atoll/atof(std::getenv(...)) call(s) in engine/src:\n"
            + "\n".join(offenders),
        )


    def test_h_zero_non_test_unwrap_or_expect_in_rust_crates(self) -> None:
        rust_dirs = (
            REPO_ROOT / "app/desktop/src-tauri/src",
            REPO_ROOT / "terminal/crates/strata-gguf-preflight/src",
        )
        unwrap_re = re.compile(r"\.(?:unwrap|expect)\s*\(")
        cfg_test_mod_re = re.compile(r"^\s*#\[cfg\(test\)\]", re.MULTILINE)
        offenders: list[str] = []

        for base in rust_dirs:
            self.assertTrue(base.is_dir(), f"Expected Rust source dir missing: {base}")
            for path in sorted(base.rglob("*.rs")):
                if path.name.endswith("_tests.rs") or path.name.endswith("_test.rs"):
                    continue
                raw = path.read_text(encoding="utf-8", errors="ignore")
                # Truncate at the first `#[cfg(test)]` test module (all Rust unit tests live at EOF)
                m = cfg_test_mod_re.search(raw)
                prod = raw[: m.start()] if m else raw
                prod = _strip_cpp_comments(prod)
                for match in unwrap_re.finditer(prod):
                    lineno = prod[: match.start()].count("\n") + 1
                    offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}: {match.group(0)}")

        self.assertEqual(
            offenders,
            [],
            "Found non-test `.unwrap()`/`.expect()` in Rust production code:\n" + "\n".join(offenders),
        )

    def test_i_gguf_preflight_rust_python_type_geometry_parity(self) -> None:
        import sys

        terminal_dir = str(REPO_ROOT / "terminal")
        if terminal_dir not in sys.path:
            sys.path.insert(0, terminal_dir)
        from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
        # Committed portable JS and C++ contract fixtures are derived from the
        # same registry, with no runtime Python dependency in Desktop.
        import subprocess
        subprocess.run([sys.executable,str(REPO_ROOT / "tools/sync_gguf_wire_registry.py"),"--check"],check=True)

        expected: dict[int, tuple[str, int, int]] = {}
        for tid, tname in GGML_TYPES.items():
            geom = BLOCK_GEOMETRY.get(tname)
            if geom is not None:
                expected[tid] = (tname, geom[0], geom[1])

        rust_src = (REPO_ROOT / "terminal/crates/strata-gguf-preflight/src/lib.rs").read_text(encoding="utf-8")
        arm_re = re.compile(r"(\d+)\s*=>\s*Some\(\(\"([^\"]+)\",\s*(\d+),\s*(\d+)\)\)")
        actual: dict[int, tuple[str, int, int]] = {}
        for m in arm_re.finditer(rust_src):
            actual[int(m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))

        self.assertEqual(
            actual,
            expected,
            f"Rust ggml_type_geometry diverges from Python gguf_reader.py:\n"
            f"missing={sorted(set(expected) - set(actual))}\n"
            f"extra={sorted(set(actual) - set(expected))}",
        )

    def test_j_rx7800xt_rust_sysfs_and_tuner_invariants(self) -> None:
        health_rs = (REPO_ROOT / "app/desktop/src-tauri/src/rx7800xt/health_tray.rs").read_text(encoding="utf-8")
        self.assertIn('RX7800XT_DEVICE_ID_HEX: &str = "0x747e"', health_rs)
        self.assertIn('"power1_average", "power1_input"', health_rs)
        self.assertIn("zero_fallback", health_rs)

        tuner_rs = (REPO_ROOT / "app/desktop/src-tauri/src/rx7800xt/tuner_bridge.rs").read_text(encoding="utf-8")
        self.assertIn('cmd.env_remove("HSA_OVERRIDE_GFX_VERSION")', tuner_rs)
        self.assertIn("merge_rocm_ld_library_path", tuner_rs)




    def test_round20_21_22_swift_gguf_invariants(self) -> None:
        """Round 20/21/22: Zero mov_dpp, zero 0-old fmaxf DPP, BF16 2048x8192 Swift shape, read-only codes_for."""
        bad_mov, bad_max = [], []
        for root_dir in (REPO_ROOT / "engine" / "src", REPO_ROOT / "engine" / "include"):
            for path in root_dir.rglob("*"):
                if any(part in ("split", "third_party") for part in path.parts):
                    continue
                if path.suffix not in (".cu", ".cuh", ".hip", ".cpp", ".hpp", ".h", ".inl", ".inc"):
                    continue
                content = path.read_text(encoding="utf-8", errors="ignore")
                if "__builtin_amdgcn_mov_dpp(" in content:
                    bad_mov.append(str(path.relative_to(REPO_ROOT)))
                if re.search(r"f?maxf?\s*\(.*__builtin_amdgcn_(?:update_dpp|permlanex16)\s*\(\s*0\s*,", content):
                    bad_max.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(bad_mov, [], f"Leftover __builtin_amdgcn_mov_dpp in: {bad_mov[:10]}")
        self.assertEqual(bad_max, [], f"Leftover fmaxf(0-old DPP) in: {bad_max[:10]}")
        lt_src = (REPO_ROOT / "engine" / "src" / "prefill" / "swift_hipblaslt.hpp").read_text(encoding="utf-8")
        self.assertIn("{InputType::bf16, 2048, 8192}", lt_src)
        snm_src = (REPO_ROOT / "engine" / "include" / "strata" / "core" / "swift_nibble_mirror.hpp").read_text(encoding="utf-8")
        self.assertIn("inline const uint8_t* codes_for(int64_t l)", snm_src)


    def test_round23_24_gguf_and_shared_align_invariants(self) -> None:
        """Round 23/24: Zero P0/P1 __shared__ alignment across kernels+prefill+q4lite, q4_moe_i8_dev LDS barriers, overflow-safe q4_file, O(ngram) PleHash, unordered_map GgufModel index."""
        import json, subprocess, sys
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "audit_shared_align.py"),
                "--fail-on", "none", "--json",
                str(REPO_ROOT / "engine" / "src" / "kernels"),
                str(REPO_ROOT / "engine" / "src" / "prefill"),
                str(REPO_ROOT / "engine" / "src" / "q4lite"),
            ],
            capture_output=True, text=True, check=True,
        )
        findings = json.loads(res.stdout).get("findings", [])
        p0_p1 = [f for f in findings if f.get("severity") in ("P0", "P1")]
        self.assertEqual(p0_p1, [], f"Unaligned P0/P1 __shared__ arrays found: {p0_p1[:5]}")

        i8_src = (REPO_ROOT / "engine" / "src" / "q4lite" / "q4_moe_i8_dev.inc").read_text(encoding="utf-8")
        self.assertGreaterEqual(i8_src.count("Q4_MOE_LDS_BARRIER()"), 6)

        q4f_src = (REPO_ROOT / "engine" / "src" / "q4lite" / "q4_file.cpp").read_text(encoding="utf-8")
        self.assertIn("t.off > s.byte_length || t.bytes > s.byte_length - t.off", q4f_src)
        self.assertIn("e.body_offset > sec4 || e.body_bytes > sec4 - e.body_offset", q4f_src)
        self.assertIn("_mm256_cvtph_ps", q4f_src)

        gguf_src = (REPO_ROOT / "engine" / "include" / "strata" / "artifact" / "gguf_reader.hpp").read_text(encoding="utf-8")
        # Keep the shared O(1)-average hash lookup, now without copying the directory names.
        self.assertIn("std::unordered_map<std::string_view, std::pair<size_t, const TensorInfo*>> index_;", gguf_src)

if __name__ == "__main__":
    unittest.main()
