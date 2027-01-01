"""Unit tests for tools/audit_shared_align.py (ROCm/TheRock#10272)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import audit_shared_align as ASA  # noqa: E402


class TestAuditSharedAlign(unittest.TestCase):
    def test_shipping_gpu_sources_have_no_shared_alignment_findings(self) -> None:
        # One live CLI scan; the round-specific suites exercise their own wiring.
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "tools/audit_shared_align.py", "--fail-on", "P2",
             "engine/src/kernels", "engine/src/prefill", "engine/src/q4lite"],
            cwd=root, text=True, capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("P0=0 P1=0 P2=0", result.stdout)

    def test_p0_p1_p2_and_aligned_clean(self) -> None:
        src_p0 = """
        __global__ void k() {
            __shared__ float smem[256];
            extern __shared__ uint32_t dyn[];
            float4 v = reinterpret_cast<float4*>(smem)[0];
        }
        """
        f0 = ASA.audit_source_text(src_p0, filename="rdna_mmvq.cu")
        self.assertEqual(len(f0), 2)
        self.assertEqual(f0[0].severity, "P0")
        self.assertIn("__align__(16)", f0[0].suggestion)
        self.assertTrue(f0[1].suggestion.startswith("extern __shared__ __align__(16)"))

        src_clean = """
        __global__ void k() {
            __shared__ __align__(16) float smem[256];
            alignas(16) __shared__ int idx[64];
            __shared__ int s_x[16][8] __attribute__((aligned(16)));
            __shared__ STRATA_SHARED_ALIGN16 half s_h[64];
            STRATA_SHARED_ALIGN16 __shared__ uint8_t s_u[128];
            __shared__ float4 s_vec[32];
            float4 v = reinterpret_cast<float4*>(smem)[0];
        }
        """
        self.assertEqual(ASA.audit_source_text(src_clean, filename="hip_unsloth_wmma.cu"), [])

        src_p1 = """
        __global__ void k() {
            __shared__ half buf[128];
            half2 h = reinterpret_cast<half2*>(buf)[0];
        }
        """
        f1 = ASA.audit_source_text(src_p1, filename="other.cu")
        self.assertEqual(f1[0].severity, "P1")

        src_p2 = "__shared__ int counts[32];\n"
        f2 = ASA.audit_source_text(src_p2, filename="other.cu")
        self.assertEqual(f2[0].severity, "P2")

    def test_underaligned_comments_and_static_linkage(self) -> None:
        src = """
        // __shared__ float commented_out[16];
        /*
         * __shared__ float block_commented[32];
         */
        __global__ void k() {
            __shared__ __align__(8) float too_small[64];
            static __shared__ int s_static[16];
            float4 x = make_float4(0, 0, 0, 0);
        }
        """
        findings = ASA.audit_source_text(src, filename="qsa_select.cu")
        self.assertEqual([f.symbol for f in findings], ["too_small", "s_static"])
        self.assertEqual([f.line for f in findings], [7, 8])
        self.assertTrue(findings[1].suggestion.startswith("static __shared__ __align__(16)"))

    def test_tier0_filter_and_cli_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "rdna_mmvq.cu").write_text("__shared__ float a[64];\nfloat4 x;\n", encoding="utf-8")
            (root / "unrelated.cu").write_text("__shared__ float b[64];\nfloat4 y;\n", encoding="utf-8")

            rep_t0 = ASA.audit_paths([root], tier0_only=True)
            self.assertEqual(rep_t0["files_scanned"], 1)
            self.assertEqual(rep_t0["counts"]["P0"], 1)

            self.assertEqual(ASA.main([str(root), "--tier0", "--fail-on", "P0", "--json"]), 1)
            self.assertEqual(ASA.main([str(root), "--tier0", "--fail-on", "none", "--json"]), 0)

            (root / "p2_only.cu").write_text("__shared__ int c[16];\n", encoding="utf-8")
            self.assertEqual(ASA.main([str(root / "p2_only.cu"), "--fail-on", "P1", "--json"]), 0)
            self.assertEqual(ASA.main([str(root / "p2_only.cu"), "--fail-on", "P2", "--json"]), 1)


if __name__ == "__main__":
    unittest.main()
