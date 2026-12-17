import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

R37_FILES = [
    "engine/src/q4lite/q4_elastic.cu",
    "engine/src/q4lite/q4_tier.cu",
    "engine/src/q4lite/q4_engine.cu",
    "engine/src/q4lite/q4_serve.hpp",
    "engine/src/q4lite/q4_main.cpp",
    "engine/src/core/pinned.cu",
    "engine/src/core/pinned_impl.inl",
    "engine/src/core/expert_source_pin_complement.inl",
    "engine/src/core/expert_source_adapter.inl",
    "engine/src/core/verify_init.inl",
    "engine/src/core/session.cpp",
    "engine/src/core/conversation_disk.cpp",
    "engine/src/prefill/prefill_init.inl",
    "engine/src/prefill/prefill_staging.inl",
    "engine/src/prefill/prefill_plan.inl",
    "engine/src/prefill/prefill_peer_share.inl",
    "engine/src/kernels/cpu/pool.cpp",
    "engine/src/kernels/cpu/pool_topology.inl",
    "engine/src/kernels/cuda/kv_q8.cu",
    "engine/src/kernels/cuda/kv_stream.cu",
    "engine/src/kernels/cuda/iq_kernels_stream_ws.cuh",
    "engine/src/kernels/cuda/vhead_bitplane.cu",
    "engine/src/qwen35/q36_engine_placement.cuh",
    "engine/src/qwen35/q36_engine_state.cuh",
    "engine/src/qwen35/q36_engine_serve.cuh",
    "engine/include/strata/qwen35/context_fit.hpp",
    "engine/include/strata/qwen35/hybrid_fit.hpp",
]


class TestQwen435BSwiftGgufR37(unittest.TestCase):
    def test_lane1_q4lite_elastic_and_tier_efficiency(self):
        el = (ROOT / "engine/src/q4lite/q4_elastic.cu").read_text(encoding="utf-8")
        ti = (ROOT / "engine/src/q4lite/q4_tier.cu").read_text(encoding="utf-8")
        self.assertIn("const int e = ridx[i];", el)
        self.assertNotIn("__builtin_nontemporal_load", el)
        self.assertIn("elastic_safe_cap_mib", el)
        self.assertIn("tier_hip_safe_cap_mib", ti)
        self.assertIn("h_tab_pinned_", ti)

    def test_lane2_q4lite_engine_serve_main_efficiency(self):
        eng = (ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        srv = (ROOT / "engine/src/q4lite/q4_serve.hpp").read_text(encoding="utf-8")
        mn = (ROOT / "engine/src/q4lite/q4_main.cpp").read_text(encoding="utf-8")
        self.assertIn("rot_owned", eng)
        self.assertIn("has_lines", srv)
        self.assertIn("eo.logits_rows", mn)

    def test_lane3_core_pinned_efficiency(self):
        pc = (ROOT / "engine/src/core/pinned.cu").read_text(encoding="utf-8")
        pi = (ROOT / "engine/src/core/pinned_impl.inl").read_text(encoding="utf-8")
        self.assertIn("forget_registered_ranges", pc)
        self.assertIn("env_arena_pin_gib_state", pi)

    def test_lane4_expert_source_pin_complement_and_adapter(self):
        ad = (ROOT / "engine/src/core/expert_source_adapter.inl").read_text(encoding="utf-8")
        pc = (ROOT / "engine/src/core/expert_source_pin_complement.inl").read_text(encoding="utf-8")
        self.assertIn('d.env.host_zero_hits = adapter_env_nonzero("STRATA_HOST_ZERO_HITS")', ad)
        self.assertNotIn("std::stable_sort", ad)
        self.assertIn("parse_env_long(v, parsed)", pc)

    def test_lane5_verify_init_session_and_conversation_disk(self):
        vi = (ROOT / "engine/src/core/verify_init.inl").read_text(encoding="utf-8")
        se = (ROOT / "engine/src/core/session.cpp").read_text(encoding="utf-8")
        cd = (ROOT / "engine/src/core/conversation_disk.cpp").read_text(encoding="utf-8")
        self.assertIn("verify_init_parse_long", vi)
        self.assertIn("qsa_step_fill", se)
        self.assertIn("read_direct", cd)

    def test_lane6_prefill_workspace_and_staging_efficiency(self):
        ps = (ROOT / "engine/src/prefill/prefill_staging.inl").read_text(encoding="utf-8")
        pi = (ROOT / "engine/src/prefill/prefill_init.inl").read_text(encoding="utf-8")
        pp = (ROOT / "engine/src/prefill/prefill_peer_share.inl").read_text(encoding="utf-8")
        self.assertIn("ensure_init()", ps)
        self.assertIn("has_unpinned", pi)
        self.assertIn("pf_env::parse_", pp)

    def test_lane7_cpu_pool_power_and_topology_cache(self):
        pl = (ROOT / "engine/src/kernels/cpu/pool.cpp").read_text(encoding="utf-8")
        pt = (ROOT / "engine/src/kernels/cpu/pool_topology.inl").read_text(encoding="utf-8")
        self.assertIn("PoolEnvCache", pl)
        self.assertIn("pool_backoff_pause", pl)
        self.assertIn("LinuxSysfsTopoCache", pt)

    def test_lane8_kv_cache_and_iq_stream_ws(self):
        kq = (ROOT / "engine/src/kernels/cuda/kv_q8.cu").read_text(encoding="utf-8")
        ks = (ROOT / "engine/src/kernels/cuda/kv_stream.cu").read_text(encoding="utf-8")
        iw = (ROOT / "engine/src/kernels/cuda/iq_kernels_stream_ws.cuh").read_text(encoding="utf-8")
        self.assertIn("kv_append_q8_x4_kernel", kq)
        self.assertIn("kv_gather_q8_x16_kernel", kq)
        self.assertIn("kvs_load_u4(", ks)
        self.assertIn("fill_i32_vec4", ks)
        self.assertIn("std::strtol", iw)

    def test_lane9_vhead_bitplane_mall_and_slabs(self):
        vh = (ROOT / "engine/src/kernels/cuda/vhead_bitplane.cu").read_text(encoding="utf-8")
        self.assertIn("vhead_ld", vh)
        self.assertIn("planes_buf", vh)
        self.assertIn("scratch_buf", vh)
        self.assertIn("wave32_", vh)

    def test_lane10_qwen35_fit_state_placement_serve(self):
        cf = (ROOT / "engine/include/strata/qwen35/context_fit.hpp").read_text(encoding="utf-8")
        hf = (ROOT / "engine/include/strata/qwen35/hybrid_fit.hpp").read_text(encoding="utf-8")
        st = (ROOT / "engine/src/qwen35/q36_engine_state.cuh").read_text(encoding="utf-8")
        pl = (ROOT / "engine/src/qwen35/q36_engine_placement.cuh").read_text(encoding="utf-8")
        sv = (ROOT / "engine/src/qwen35/q36_engine_serve.cuh").read_text(encoding="utf-8")
        self.assertIn("one_session_headroom_bytes", cf)
        self.assertIn("outputs_streamed", hf)
        self.assertIn("mixer_buf", st)
        self.assertIn("MemAvailable", pl)
        self.assertIn("has_lines", sv)

    def test_r37_static_invariants_and_shared_align(self):
        for rel in R37_FILES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"static\s+const\b.*getenv\s*\(", text),
                f"static const getenv found in {rel}",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?(?:atoi|atoll|atol)\s*\(\s*(?:std::)?getenv\s*\(", text),
                f"raw atoi(getenv) found in {rel}",
            )
            self.assertIsNone(
                re.search(r"__builtin_amdgcn_mov_dpp\s*\([^)]*,\s*0\s*,\s*false\s*\)", text),
                f"unsafe DPP bound_ctrl=false in {rel}",
            )
        res = subprocess.run(
            [
                "python3",
                str(ROOT / "tools/audit_shared_align.py"),
                str(ROOT / "engine/src/kernels"),
                str(ROOT / "engine/src/prefill"),
                str(ROOT / "engine/src/q4lite"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("P0=0 P1=0 P2=0", res.stdout)


if __name__ == "__main__":
    unittest.main()
