"""Round 33: Default-ON MI_N & SH_FWHT, hoisted STRATA_Q4_FUSED/Q4_FUSED_BLK, fused N==1 PLE conv+hist, and Astra 98dd98b merge invariants."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestRound33SwiftQ4LiteAndAstraMerge(unittest.TestCase):
    def test_r33_default_on_sh_fwht_and_mi_n(self):
        spec = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        self.assertIn('env_default_on("STRATA_Q4_D_SH_FWHT")', spec)
        self.assertIn('env_default_on("STRATA_Q4_D_MI_N")', spec)

    def test_r33_hoisted_q4_fused_env_and_blk(self):
        spec = (ROOT / "engine/src/q4lite/q4_engine_spec.inl").read_text(encoding="utf-8")
        eng = (ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        moe_hpp = (ROOT / "engine/src/q4lite/q4_moe.hpp").read_text(encoding="utf-8")
        moe_cu = (ROOT / "engine/src/q4lite/q4_moe.cu").read_text(encoding="utf-8")
        self.assertIn("q4_fused_env", spec)
        self.assertIn("q4_fused_blk", spec)
        self.assertIn("q4_fused_on", eng)
        self.assertIn("int fused_blk", moe_hpp)
        self.assertIn("int fused_blk", moe_cu)

    def test_r33_fused_n1_ple_conv_hist_and_wave64_guard(self):
        glue = (ROOT / "engine/src/q4lite/q4_glue.cu").read_text(encoding="utf-8")
        self.assertIn("ple_conv_hist_n1_w32_kernel", glue)
        self.assertIn("spec_wave32_enabled()", glue)

    def test_astra_98dd98b_merge_invariants(self):
        ne = (ROOT / "engine/src/kernels/cpu/native_expert.cpp").read_text(encoding="utf-8")
        self.assertIn("NativeExpertCfg(Part part, int type, int nt)", ne)
        self.assertIn("native_env_batch_begin", ne)
        self.assertIn("native_batch_cfg_ptr()", ne)
        self.assertIn("NativeExpertCfg(NativeExpertCfg::Part::GateUp", ne)
        self.assertIn("NativeExpertCfg(NativeExpertCfg::Part::Down", ne)

        vr = (ROOT / "engine/src/core/verify_runtime.inl").read_text(encoding="utf-8")
        self.assertIn("detail::write_logprob_rows(", vr)

        nt = (ROOT / "app/host/src/lib/native.ts").read_text(encoding="utf-8")
        # The React adapter delegates ordering + duplicate suppression to
        # the shared state store (also used by the SSE listener).
        self.assertIn("createNativeStateStore()", nt)
        self.assertIn("store.put(value, revision)", nt)
        native_store = (ROOT / "app/host/src/lib/native-state-store.ts").read_text(encoding="utf-8")
        self.assertIn("revision < accepted", native_store)
        self.assertIn("lastStateJson", native_store)

    def test_shared_align_audit_zero_findings(self):
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/audit_shared_align.py"),
                str(ROOT / "engine/src/kernels"),
                str(ROOT / "engine/src/prefill"),
                str(ROOT / "engine/src/q4lite"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
        self.assertIn("P0=0 P1=0 P2=0", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
