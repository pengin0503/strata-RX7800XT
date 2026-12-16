"""Host-side contract for per-verifier fused router plan scratch."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "engine"


class SwiftRouterPlanOwner(unittest.TestCase):
    def test_multi_wgp_arrivals_use_the_callers_plan_workspace(self):
        kernel = (ROOT / "src/kernels/cuda/router_top10.cu").read_text()
        record = (ROOT / "src/core/verify_record_ffn.inl").read_text()
        init = (ROOT / "src/core/verify_init.inl").read_text()
        self.assertNotIn("g_rp_done_ctr", kernel)
        self.assertIn("__hip_atomic_fetch_add(arrivals", kernel)
        self.assertIn("__hip_atomic_store(arrivals", kernel)
        self.assertIn("router_plan_arrivals_ + grp", record)
        self.assertIn("router_plan_arrivals_ = strata::kernels::router_fuse_plan_enabled() ? b.take<uint32_t>(2) : nullptr;", init)
        self.assertLess(init.index("cudaMemsetAsync(arena_, 0, count.used, cs_)"),
                        init.index("carve(real)"))
