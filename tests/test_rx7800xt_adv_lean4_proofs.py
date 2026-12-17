import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOFS_FILE = REPO_ROOT / "proofs" / "lean" / "StrataOptProofs.lean"

REQUIRED_NEW_THEOREMS = [
    "i8_to_h_fp16_bitvec_exact",
    "qsa_pair_dispatch_split_exact",
    "qsa_pair_lds_window_single_cell_safe",
    "qsa_pair_sep_no_i32_overflow",
    "bf16_bk64_tile_partition_general",
    "gr_upmix_v2_lds_dual_residency",
    "qsa_pair_chunk_dispatch_safe",
    "verify_record_cap_overflow_free",
    "mib_shift_u64_no_overflow",
    "grouped_grid_i32_and_hcdown_safe",
    "q4_file_manifest_bounds_no_wrap",
    "q4_spec_refresh_ids_clamp_and_stride",
    "q4_vision_sve_dim_guard",
    "posix_kill_pid_guard_safe",
    "needle_256k_gate_strict_all_pass",
    "lpt_shard_append_preserves_total",
    "lpt_shard_flatten_preserves_total",
    "ctx_512k_byte_offset_u64_no_overflow",
    "kv_page_index_bijection_and_rollback_safe",
    "spec_multistep_token_conservation",
    "wave32_butterfly_xor_in_bounds_and_involution",
    "zero_ssd_vram_ram_residency_conservation",
    "radix_prefix_cache_eviction_invariant",
    "checked_mul_overflow_guard_exact",
    "checked_mul3_overflow_guard_exact",
]


def _find_lean_binary() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "lean4" / "bin" / "lean",
        Path.home() / ".elan" / "bin" / "lean",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _strip_lean_comments(text: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    out = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


class TestAdvT11Lean4Proofs(unittest.TestCase):
    def test_zero_sorry_zero_axiom_zero_imports(self) -> None:
        self.assertTrue(PROOFS_FILE.is_file(), f"Missing {PROOFS_FILE}")
        code = _strip_lean_comments(PROOFS_FILE.read_text(encoding="utf-8"))
        for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\badmit\b", r"^\s*import\b"):
            self.assertIsNone(
                re.search(forbidden, code, flags=re.MULTILINE),
                f"Forbidden Lean 4 construct {forbidden!r} found in {PROOFS_FILE}",
            )

    def test_required_adversarial_theorems_present(self) -> None:
        code = _strip_lean_comments(PROOFS_FILE.read_text(encoding="utf-8"))
        for name in REQUIRED_NEW_THEOREMS:
            self.assertRegex(
                code,
                rf"\btheorem\s+{re.escape(name)}\b",
                f"Missing Lean 4 theorem {name}",
            )

    def test_lean4_typecheck_if_installed(self) -> None:
        lean_bin = _find_lean_binary()
        if lean_bin is None:
            self.skipTest("lean binary not installed in this environment")
        proc = subprocess.run(
            [lean_bin, str(PROOFS_FILE)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Lean 4 typecheck failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertEqual(
            proc.stderr,
            "",
            f"Lean 4 typecheck emitted unexpected stderr:\n{proc.stderr}",
        )
        self.assertNotIn(
            "warning:",
            proc.stdout.lower(),
            f"Lean 4 typecheck emitted warnings:\n{proc.stdout}",
        )


if __name__ == "__main__":
    unittest.main()
