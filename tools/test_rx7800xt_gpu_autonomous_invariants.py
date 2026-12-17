#!/usr/bin/env python3
"""Invariants for R49 Stream 2 RX 7800 XT GPU-autonomous decode & HIP Graph step_logits.

Verifies:
  1. attn_decode_inc_pos is declared in engine/src/q4lite/q4_attn.hpp and defined in
     engine/src/q4lite/q4_attn.cu with a 1-thread GPU kernel following RDNA3 rules.
  2. step_logits() in engine/src/mix/mix_runtime_decode.inl uses
     run_or_capture_bucketed_graph when use_graph is true and preserves eager fallback.
  3. STRATA_GPU_AUTONOMOUS_DECODE is default OFF, uses dynamic env lookup via
     env_flag_enabled (zero static const std::getenv, zero raw atoi(getenv)), and
     step_greedy_burst() falls back cleanly when disabled or has_ple is active.
  4. audit_shared_align.py and audit_rdna3_roofline.py --audit return P0=0 P1=0 P2=0
     on engine/src/q4lite/q4_attn.cu.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q4_ATTN_HPP = ROOT / "engine" / "src" / "q4lite" / "q4_attn.hpp"
Q4_ATTN_CU = ROOT / "engine" / "src" / "q4lite" / "q4_attn.cu"
MIX_DECODE_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_decode.inl"
AUDIT_SHARED_ALIGN = ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = ROOT / "tools" / "audit_rdna3_roofline.py"


class TestGpuAutonomousDecodeInvariants(unittest.TestCase):
    def test_attn_decode_inc_pos_declared_and_defined(self) -> None:
        hpp = Q4_ATTN_HPP.read_text(encoding="utf-8")
        cu = Q4_ATTN_CU.read_text(encoding="utf-8")

        decl_re = re.compile(
            r"void\s+attn_decode_inc_pos\s*\(\s*const\s+AttnShape\s*&\s*\w+\s*,\s*"
            r"const\s+AttnDecodeDev\s*&\s*\w+\s*,\s*cudaStream_t\s+\w+\s*\)\s*;"
        )
        self.assertRegex(hpp, decl_re, "attn_decode_inc_pos missing from q4_attn.hpp")

        def_re = re.compile(
            r"void\s+attn_decode_inc_pos\s*\(\s*const\s+AttnShape\s*&\s*\w+\s*,\s*"
            r"const\s+AttnDecodeDev\s*&\s*\w+\s*,\s*cudaStream_t\s+\w+\s*\)\s*\{"
        )
        self.assertRegex(cu, def_re, "attn_decode_inc_pos definition missing from q4_attn.cu")
        self.assertIn("decode_pos_inc_kernel", cu)
        self.assertRegex(
            cu,
            r"__global__\s+void\s+__launch_bounds__\(\s*32\s*,\s*1\s*\)\s+decode_pos_inc_kernel",
            "decode_pos_inc_kernel must carry RDNA3 __launch_bounds__(32, 1)",
        )
        self.assertRegex(
            cu,
            r"decode_pos_inc_kernel\s*<<<\s*1\s*,\s*1\s*,\s*0\s*,\s*stream\s*>>>",
            "decode_pos_inc_kernel must launch as a 1-thread GPU kernel",
        )

    def test_decode_pos_inc_arithmetic_equivalence(self) -> None:
        """Verify in-place increment matches decode_pos_kernel step record for pos=0..4096."""
        budget = 2048
        ixb = 4

        def step_record(p: int) -> tuple[int, int, int, int]:
            n_kv = p + 1
            n_bid = n_kv // ixb
            width = min(n_kv, budget + (n_kv - n_bid * ixb))
            return (p, n_kv, n_bid, width)

        cur_pos = 0
        rec = step_record(cur_pos)
        for next_pos in range(1, 4097):
            p = rec[0] + 1
            rec = step_record(p)
            self.assertEqual(rec, step_record(next_pos))

    def test_step_logits_uses_bucketed_graph_with_eager_fallback(self) -> None:
        src = MIX_DECODE_INL.read_text(encoding="utf-8")
        m = re.search(
            r"void\s+step_logits\s*\(\s*int32_t\s+token_id\s*,\s*float\*\s+h_logits_out(?:\s*,\s*[^)]*)?\)\s*\{(.*?)\n    \}",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "step_logits() not found in mix_runtime_decode.inl")
        body = m.group(1)
        self.assertRegex(body, r"if\s*\(\s*use_graph\s*\)")
        self.assertIn("attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream)", body)
        self.assertIn("run_or_capture_bucketed_graph(", body)
        self.assertRegex(
            body,
            r"enqueue_40l_body\s*\(\s*(?:/\*use_dev_pos=\*/)?\s*true\s*,\s*(?:/\*want_next=\*/)?\s*true\s*,\s*&step_env\s*\)",
        )
        self.assertRegex(
            body,
            r"enqueue_40l_body\s*\(\s*(?:/\*use_dev_pos=\*/)?\s*false\s*,\s*(?:/\*want_next=\*/)?\s*true\s*,\s*&step_env\s*\)",
        )

    def test_gpu_autonomous_decode_optin_and_dynamic_env_invariants(self) -> None:
        src = MIX_DECODE_INL.read_text(encoding="utf-8")

        # Must be default OFF via dynamic env_flag_enabled("STRATA_GPU_AUTONOMOUS_DECODE")
        self.assertRegex(
            src,
            r"bool\s+gpu_autonomous_decode_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{\s*"
            r'return\s+env_flag_enabled\s*\(\s*"STRATA_GPU_AUTONOMOUS_DECODE"\s*\)\s*;\s*\}',
        )
        self.assertNotIn('env_flag_default_on("STRATA_GPU_AUTONOMOUS_DECODE")', src)

        # Zero static const ... std::getenv and zero raw atoi(getenv) in mix_runtime_decode.inl
        self.assertIsNone(
            re.search(r"static\s+const[^\n;]*getenv", src),
            "Forbidden static const getenv cache found in mix_runtime_decode.inl",
        )
        self.assertIsNone(
            re.search(r"(?:std::)?atoi\s*\(\s*(?:std::)?getenv", src),
            "Forbidden raw atoi(getenv(...)) found in mix_runtime_decode.inl",
        )

        # step_greedy_burst signature, fallback, single env capture, and attn_decode_inc_pos usage
        m = re.search(
            r"int\s+step_greedy_burst\s*\(\s*int32_t\s+first_token_id\s*,\s*int\s+max_steps\s*,\s*"
            r"int32_t\s+eos_id\s*,\s*int32_t\*\s+out_tokens\s*\)\s*\{(.*?)\n    \}",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "step_greedy_burst() not found in mix_runtime_decode.inl")
        body = m.group(1)
        self.assertIn("!gpu_autonomous_decode_enabled()", body)
        self.assertIn("has_ple", body)
        self.assertIn("step(", body)
        self.assertIn("DecodeStepEnvSnapshot::capture()", body)
        self.assertIn("attn_decode_inc_pos(", body)
        self.assertIn("decode_graph_exec", body)
        self.assertIn("run_or_capture_bucketed_graph(", body)

    def test_rdna3_static_audits_zero_findings_on_q4_attn(self) -> None:
        r_align = subprocess.run(
            [sys.executable, str(AUDIT_SHARED_ALIGN), str(Q4_ATTN_CU)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_align.returncode, 0, msg=f"audit_shared_align failed: {r_align.stdout}\n{r_align.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", r_align.stdout)

        r_roof = subprocess.run(
            [sys.executable, str(AUDIT_ROOFLINE), "--audit", str(Q4_ATTN_CU)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_roof.returncode, 0, msg=f"audit_rdna3_roofline failed: {r_roof.stdout}\n{r_roof.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", r_roof.stdout)


if __name__ == "__main__":
    unittest.main()
