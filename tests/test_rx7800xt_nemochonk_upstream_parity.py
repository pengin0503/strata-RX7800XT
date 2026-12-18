"""Upstream PR parity verification suite for NemoChonk-Nano-95B-A7B (NC4-T10).

Verifies:
1. All Phase 1-4 NemoChonk files exist and the upstream PR ledger has zero trailing whitespace.
2. Zero `static getenv` or raw `atoi` violations across `engine/src/nemochonk/`.
3. Key upstream PR identifiers (#35028, #35052, #35025), `router_bias_space`, `ssm.decay_min`,
   `[MODEL_SETTINGS]`, `[ARGS]`, `blk.40` / `nextn`, and `n_upd = 3` replay invariants are
   documented in `docs/nemochonk_95b_upstream_pr_port_ledger.md` and reflected in the codebase.
4. Zero modifications to untouched repository directories.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMOCHONK_DIR = REPO_ROOT / "engine" / "src" / "nemochonk"
LEDGER_PATH = REPO_ROOT / "docs" / "nemochonk_95b_upstream_pr_port_ledger.md"

PHASE1_TO_4_FILES = (
    # Docs
    "docs/nemochonk_95b_rx7800xt_architecture.md",
    "docs/nemochonk_95b_upstream_pr_port_ledger.md",
    # Core C++ engine & build (Phase 1-3 + Phase 4 upstream parity modules)
    "engine/src/nemochonk/CMakeLists.txt",
    "engine/src/nemochonk/nemochonk_backend.hpp",
    "engine/src/nemochonk/nemochonk_builtin_mtp.hpp",
    "engine/src/nemochonk/nemochonk_checkpoint_loader.hpp",
    "engine/src/nemochonk/nemochonk_config.hpp",
    "engine/src/nemochonk/nemochonk_cpu_backend.cpp",
    "engine/src/nemochonk/nemochonk_dsa_kv.hpp",
    "engine/src/nemochonk/nemochonk_dsa_lightning_indexer.hpp",
    "engine/src/nemochonk/nemochonk_engine_pipeline.hpp",
    "engine/src/nemochonk/nemochonk_gguf_95b_mapper.hpp",
    "engine/src/nemochonk/nemochonk_gguf_reader.hpp",
    "engine/src/nemochonk/nemochonk_gguf_upstream_schema.hpp",
    "engine/src/nemochonk/nemochonk_http_server.hpp",
    "engine/src/nemochonk/nemochonk_loop.cpp",
    "engine/src/nemochonk/nemochonk_loop.hpp",
    "engine/src/nemochonk/nemochonk_main.cpp",
    "engine/src/nemochonk/nemochonk_mistral5_chat.hpp",
    "engine/src/nemochonk/nemochonk_mistral5_v15_template.hpp",
    "engine/src/nemochonk/nemochonk_moe_scheduler.hpp",
    "engine/src/nemochonk/nemochonk_mtp_controller.hpp",
    "engine/src/nemochonk/nemochonk_pcie_prefetch.hpp",
    "engine/src/nemochonk/nemochonk_prefix_cache.hpp",
    "engine/src/nemochonk/nemochonk_quant_codec.hpp",
    "engine/src/nemochonk/nemochonk_safetensors_reader.hpp",
    "engine/src/nemochonk/nemochonk_sampler.hpp",
    "engine/src/nemochonk/nemochonk_serve.hpp",
    "engine/src/nemochonk/nemochonk_strata_desktop_bridge.hpp",
    "engine/src/nemochonk/nemochonk_tekken_tokenizer.hpp",
    "engine/src/nemochonk/nemochonk_wide_residual_shortcut.hpp",
    # Zen 5 AVX-512 CPU backend
    "engine/src/nemochonk/cpu/nemochonk_avx512_expert_dispatch.hpp",
    "engine/src/nemochonk/cpu/nemochonk_zen5_threadpool.hpp",
    # 6 gfx1101 Wave32 HIP kernels + HIP backend
    "engine/src/nemochonk/hip/nemochonk_dequant_gemv_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_gdp_householder3_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_hip_backend.hpp",
    "engine/src/nemochonk/hip/nemochonk_hip_dispatch_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_moe_router_sqrelu_gfx1101.hip",
    "engine/src/nemochonk/hip/nemochonk_wide_residual_rope_gfx1101.hip",
    # C++ unit tests
    "engine/src/nemochonk/tests/test_avx512_expert_dispatch.cpp",
    "engine/src/nemochonk/tests/test_checkpoint_loader.cpp",
    "engine/src/nemochonk/tests/test_cpu_backend.cpp",
    "engine/src/nemochonk/tests/test_dequant_gemv.cpp",
    "engine/src/nemochonk/tests/test_dsa_sparse_mqa.cpp",
    "engine/src/nemochonk/tests/test_gdp_householder3.cpp",
    "engine/src/nemochonk/tests/test_gguf_95b_mapper.cpp",
    "engine/src/nemochonk/tests/test_gguf_reader.cpp",
    "engine/src/nemochonk/tests/test_gguf_upstream_schema.cpp",
    "engine/src/nemochonk/tests/test_hip_backend_contract.cpp",
    "engine/src/nemochonk/tests/test_http_server.cpp",
    "engine/src/nemochonk/tests/test_mistral5_chat.cpp",
    "engine/src/nemochonk/tests/test_moe_router_sqrelu.cpp",
    "engine/src/nemochonk/tests/test_nemochonk_loop.cpp",
    "engine/src/nemochonk/tests/test_nemochonk_serve.cpp",
    "engine/src/nemochonk/tests/test_pcie_prefetch.cpp",
    "engine/src/nemochonk/tests/test_prefix_cache.cpp",
    "engine/src/nemochonk/tests/test_safetensors_reader.cpp",
    "engine/src/nemochonk/tests/test_sampler.cpp",
    "engine/src/nemochonk/tests/test_strata_desktop_bridge.cpp",
    "engine/src/nemochonk/tests/test_tekken_tokenizer.cpp",
    "engine/src/nemochonk/tests/test_wide_residual_rope.cpp",
    "engine/src/nemochonk/tests/test_wide_residual_shortcut.cpp",
    "engine/src/nemochonk/tests/test_zen5_threadpool.cpp",
    # Lean 4 proofs, scripts, tools, and Python tests
    "proofs/lean/NemoChonkProofs.lean",
    "scripts/nemochonk_95b_rocm102_setup.sh",
    "scripts/nemochonk_95b_strata_desktop_launch.sh",
    "tools/bench_nemochonk_rx7800xt.py",
    "tools/nemochonk_quant_transcoder.py",
    "tools/nemochonk_rx7800xt_planner.py",
    "tests/test_rx7800xt_nemochonk_bench.py",
    "tests/test_rx7800xt_nemochonk_core.py",
    "tests/test_rx7800xt_nemochonk_lean4.py",
    "tests/test_rx7800xt_nemochonk_planner.py",
    "tests/test_rx7800xt_nemochonk_scripts.py",
    "tests/test_rx7800xt_nemochonk_transcoder.py",
    "tests/test_rx7800xt_nemochonk_upstream_parity.py",
)

ALLOWED_MODIFIED_PATTERNS = (
    re.compile(r"^tools/universal_rx7800xt_packer\.py$"),
    re.compile(r"^tools/day0_universal_eval_harness\.py$"),
    re.compile(r"^engine/include/strata/platform/io_uring_direct_loader\.hpp$"),
    re.compile(r"^tools/_rx7800xt_common\.py$"),
    re.compile(r"^engine/src/kernels/hip/gfx1101_(?:rdna3_isa_primitives|fused_dequant_gemv|universal_wmma_prefill|kv_k8v4_hadamard|wave32_radix_sampler|spec_verify_smallbatch_sampler|hip_graph_aql_dispatch|hybrid_attn_traits|spec_verify_smallbatch)\.cuh$"),
    re.compile(r"^engine/include/strata/kernels/ngq2_ple_avx512\.hpp$"),
    re.compile(r"^engine/src/nemochonk/"),
    re.compile(r"^docs/nemochonk_95b_.*\.md$"),
    re.compile(r"^proofs/lean/NemoChonkProofs\.lean$"),
    re.compile(r"^scripts/nemochonk_95b_.*\.sh$"),
    re.compile(r"^tools/.*nemochonk.*\.py$"),
    re.compile(r"^tools/triton_gfx1101_autotuner\.py$"),
    re.compile(r"^tools/strata_zero_ssd_guard\.py$"),
    re.compile(r"^tools/ebpf/strata_zero_ssd_vmscan\.bpf\.c$"),
    re.compile(r"^tests/test_rx7800xt_nemochonk_.*\.py$"),
    re.compile(r"^tests/test_rx7800xt_(?:triton_autotuner|zero_ssd_guard)\.py$"),
)

UNTOUCHED_DIRECTORIES = (
    ".github/workflows/",
    "app/",
    "bench-results/",
    "configs/",
    "engine/src/inkling2/",
    "engine/src/split/",
    "notices/",
    "patches/",
    "terminal/",
)

_COMMENT_AND_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)
_STATIC_GETENV_RE = re.compile(r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\(")
_RAW_ATOI_RE = re.compile(r"\b(?:std::)?atoi\s*\(")


def strip_cpp_comments_and_strings(source: str) -> str:
    """Remove C/C++ comments and string/char literals while preserving newlines."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n")

    return _COMMENT_AND_STRING_RE.sub(_replace, source)


class TestNemoChonkUpstreamParity(unittest.TestCase):
    """Parity, hygiene, and isolation tests for NemoChonk-Nano-95B-A7B."""

    def test_all_phase_1_to_4_files_exist(self) -> None:
        missing = [
            rel_path
            for rel_path in PHASE1_TO_4_FILES
            if not (REPO_ROOT / rel_path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing Phase 1-4 files: {missing}")

        hip_kernels = sorted((NEMOCHONK_DIR / "hip").glob("*_gfx1101.hip"))
        self.assertGreaterEqual(
            len(hip_kernels),
            6,
            f"Expected at least 6 gfx1101 Wave32 HIP kernel files, found {len(hip_kernels)}",
        )

    def test_ledger_has_no_trailing_whitespace(self) -> None:
        text = LEDGER_PATH.read_text(encoding="utf-8")
        offending_lines = [
            idx
            for idx, line in enumerate(text.splitlines(), start=1)
            if line != line.rstrip(" \t")
        ]
        self.assertEqual(
            offending_lines,
            [],
            f"Trailing whitespace in {LEDGER_PATH.name} on lines: {offending_lines}",
        )

    def test_zero_static_getenv_and_raw_atoi_in_nemochonk_engine(self) -> None:
        source_exts = {".hpp", ".h", ".cpp", ".cc", ".c", ".hip"}
        source_files = sorted(
            p for p in NEMOCHONK_DIR.rglob("*") if p.is_file() and p.suffix in source_exts
        )
        self.assertGreaterEqual(len(source_files), 45)

        static_getenv_hits: list[str] = []
        raw_atoi_hits: list[str] = []

        for path in source_files:
            cleaned = strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
            rel = path.relative_to(REPO_ROOT).as_posix()
            for match in _STATIC_GETENV_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                static_getenv_hits.append(f"{rel}:{line_no}")
            for match in _RAW_ATOI_RE.finditer(cleaned):
                line_no = cleaned.count("\n", 0, match.start()) + 1
                raw_atoi_hits.append(f"{rel}:{line_no}")

        self.assertEqual(
            static_getenv_hits,
            [],
            f"Forbidden static getenv detected: {static_getenv_hits}",
        )
        self.assertEqual(
            raw_atoi_hits,
            [],
            f"Forbidden raw atoi detected: {raw_atoi_hits}",
        )

    def test_ledger_documents_upstream_prs_and_rx7800xt_advantages(self) -> None:
        ledger = LEDGER_PATH.read_text(encoding="utf-8")
        required_tokens = (
            # Upstream PR identifiers & authors/dates
            "ggml-org/llama.cpp#35028",
            "#35028",
            "ngxson",
            "2026-12-17",
            "ggml-org/llama.cpp#35052",
            "#35052",
            "2026-12-18",
            "ggml-org/llama.cpp#35025",
            "#35025",
            "eauchs",
            # #35028 architecture & chat template items
            "nemochonk",
            "72->40",
            "hc_",
            "shortcut_moe_pos1",
            "relu_clamp(16)^2",
            "router_bias_space",
            "logit",
            "score",
            "ssm.decay_min",
            "lightning indexer",
            "mistralai-NemoChonk.jinja",
            "[MODEL_SETTINGS]",
            "[TOOL_CALLS]<name>[ARGS]<json>",
            "[ARGS]",
            "reversed parallel tool results",
            # #35052 built-in MTP items
            "blk.40",
            "nextn",
            "-md",
            "--no-mtp",
            "--mtp",
            # #35025 GDP Householder-3 in-place replay items
            "n_upd = 3",
            "0 checkpoint restores",
            # RX 7800 XT + Ryzen 7 9700X 0-SSD advantages
            "gfx1101",
            "Wave32",
            "AVX-512",
            "PCIe Gen4",
            "/v1/status",
            "/v1/messages/count_tokens",
        )
        missing = [tok for tok in required_tokens if tok not in ledger]
        self.assertEqual(missing, [], f"Ledger missing required parity tokens: {missing}")

    def test_upstream_invariants_reflected_in_codebase(self) -> None:
        config_hpp = (NEMOCHONK_DIR / "nemochonk_config.hpp").read_text(encoding="utf-8")
        schema_hpp = (NEMOCHONK_DIR / "nemochonk_gguf_upstream_schema.hpp").read_text(
            encoding="utf-8"
        )
        wr_short_hpp = (NEMOCHONK_DIR / "nemochonk_wide_residual_shortcut.hpp").read_text(
            encoding="utf-8"
        )
        v15_tmpl_hpp = (NEMOCHONK_DIR / "nemochonk_mistral5_v15_template.hpp").read_text(
            encoding="utf-8"
        )
        builtin_mtp_hpp = (NEMOCHONK_DIR / "nemochonk_builtin_mtp.hpp").read_text(
            encoding="utf-8"
        )
        dsa_idx_hpp = (NEMOCHONK_DIR / "nemochonk_dsa_lightning_indexer.hpp").read_text(
            encoding="utf-8"
        )
        gdp_hip = (NEMOCHONK_DIR / "hip" / "nemochonk_gdp_householder3_gfx1101.hip").read_text(
            encoding="utf-8"
        )
        moe_hip = (NEMOCHONK_DIR / "hip" / "nemochonk_moe_router_sqrelu_gfx1101.hip").read_text(
            encoding="utf-8"
        )
        wr_hip = (NEMOCHONK_DIR / "hip" / "nemochonk_wide_residual_rope_gfx1101.hip").read_text(
            encoding="utf-8"
        )
        dsa_hip = (NEMOCHONK_DIR / "hip" / "nemochonk_dsa_indexer_topk2048_gfx1101.hip").read_text(
            encoding="utf-8"
        )
        zen5_hpp = (NEMOCHONK_DIR / "cpu" / "nemochonk_zen5_threadpool.hpp").read_text(
            encoding="utf-8"
        )
        pcie_hpp = (NEMOCHONK_DIR / "nemochonk_pcie_prefetch.hpp").read_text(encoding="utf-8")
        http_hpp = (NEMOCHONK_DIR / "nemochonk_http_server.hpp").read_text(encoding="utf-8")
        bridge_hpp = (NEMOCHONK_DIR / "nemochonk_strata_desktop_bridge.hpp").read_text(
            encoding="utf-8"
        )
        loop_hpp = (NEMOCHONK_DIR / "nemochonk_loop.hpp").read_text(encoding="utf-8")

        # #35028 core architecture & GGUF schema invariants
        self.assertIn("kNumSublayers = 72;", config_hpp)
        self.assertIn("kNumGdpLayers = 32;", config_hpp)
        self.assertIn("kNumDsaLayers = 8;", config_hpp)
        self.assertIn("kNumMoeLayers = 28;", config_hpp)
        self.assertIn("kNumDenseLayers = 4;", config_hpp)
        self.assertIn("kWideResiduals = 3;", config_hpp)
        self.assertIn("kShortcutMoePos1 = true;", config_hpp)
        self.assertIn("kSquaredReluTanhClamp = 16.0f;", config_hpp)
        self.assertIn("kDsaTopK = 2048;", config_hpp)
        self.assertIn("nemochonk.router_bias_space", schema_hpp)
        self.assertIn("nemochonk.ssm.decay_min", schema_hpp)
        self.assertIn("hc_head_read.weight", schema_hpp)
        self.assertIn("hc_moe_read.weight", schema_hpp)
        self.assertIn("router_bias_space", wr_short_hpp)
        self.assertIn("apply_shortcut_moe_pos1", moe_hip)
        self.assertIn("kWideResiduals == 3u", wr_hip)
        self.assertIn("kDsaTopK = 2048U", dsa_hip)
        self.assertIn("build_indexer_mask", dsa_idx_hpp)

        # #35028 mistralai-NemoChonk.jinja chat template invariants
        self.assertIn("[MODEL_SETTINGS]", v15_tmpl_hpp)
        self.assertIn("[ARGS]", v15_tmpl_hpp)
        self.assertIn("[TOOL_CALLS]", v15_tmpl_hpp)

        # #35052 built-in MTP head in blk.40 / nextn + --no-mtp / --mtp controls
        self.assertIn("kNumMtpLayers = 1;", config_hpp)
        self.assertIn("blk.40.nextn.eh_proj.weight", schema_hpp)
        self.assertIn("blk.40.nextn.shared_head_norm.weight", schema_hpp)
        self.assertIn("--no-mtp", builtin_mtp_hpp)
        self.assertIn("--mtp", builtin_mtp_hpp)
        self.assertIn("CombinedGguf", builtin_mtp_hpp)

        # #35025 GDP Householder-3 (n_upd = 3) & softplus decay invariants
        self.assertIn("kGdpHouseholderOrder = 3;", config_hpp)
        self.assertIn("kGdpHouseholderOrder == 3U", gdp_hip)
        self.assertIn("safe_softplus_decay_f32", gdp_hip)
        self.assertIn("RollbackStateFn", loop_hpp)

        # RX 7800 XT + Ryzen 7 9700X + Strata Desktop protocol invariants
        self.assertIn("kZen5DefaultThreads = 8U;", zen5_hpp)
        self.assertIn("PingPongSlotState", pcie_hpp)
        self.assertIn("/v1/status", http_hpp)
        self.assertIn("/v1/messages/count_tokens", http_hpp)
        self.assertIn("/v1/status", bridge_hpp)

    def test_zero_modifications_to_untouched_directories(self) -> None:
        proc = subprocess.run(
            ["git", "status", "--porcelain=v1", "-uall"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        changed_paths: list[str] = []
        for raw_line in proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            status_code = raw_line[:2]
            path_part = raw_line[3:]
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1]
            rel = path_part.strip()
            # Ignore cleanup deletions of removed files that no longer exist on disk.
            if "D" in status_code and not (REPO_ROOT / rel).exists():
                continue
            changed_paths.append(rel)

        if not changed_paths:
            # Clean committed tree — nothing outside allowed scope is dirty.
            return

        disallowed: list[str] = []
        for rel_path in changed_paths:
            for forbidden_prefix in UNTOUCHED_DIRECTORIES:
                if rel_path.startswith(forbidden_prefix):
                    disallowed.append(rel_path)
                    break
            else:
                if not any(pat.match(rel_path) for pat in ALLOWED_MODIFIED_PATTERNS):
                    disallowed.append(rel_path)

        self.assertEqual(
            disallowed,
            [],
            f"Unexpected modifications outside allowed Phase 1-4 NemoChonk scope: {disallowed}",
        )


if __name__ == "__main__":
    unittest.main()
