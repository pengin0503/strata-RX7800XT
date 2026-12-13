"""Pytest harness compiling and executing a C++17 ASan/UBSan test binary against
engine/include/strata/spec/external_block_drafter_rx7800xt.hpp.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_PATH = (
    REPO_ROOT
    / "engine"
    / "include"
    / "strata"
    / "spec"
    / "external_block_drafter_rx7800xt.hpp"
)

CPP_TEST_SOURCE = r"""
#include "strata/spec/external_block_drafter_rx7800xt.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

using namespace strata::spec;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const char* g_mock_env_val = nullptr;
const char* mock_env_lookup(const char* name) {
    if (name != nullptr && std::strcmp(name, kExternalBlockDrafterEnvVar) == 0) {
        return g_mock_env_val;
    }
    return nullptr;
}

void test_all_drafter_kinds() {
    // Verify all 4 XeStrata external block drafter descriptors & string parsing
    const ExternalBlockDrafterKind kinds[4] = {
        ExternalBlockDrafterKind::DFlash2,
        ExternalBlockDrafterKind::BDraft2,
        ExternalBlockDrafterKind::DSpark,
        ExternalBlockDrafterKind::DFly2,
    };
    const char* names[4] = {"dflash2", "bdraft2", "dspark", "dfly2"};

    for (int i = 0; i < 4; ++i) {
        ExternalBlockDrafterKind parsed = ExternalBlockDrafterKind::DFlash2;
        CHECK(parse_drafter_kind(names[i], parsed));
        CHECK(parsed == kinds[i]);
        CHECK(std::strcmp(drafter_kind_name(kinds[i]), names[i]) == 0);

        const auto desc = make_drafter_descriptor(kinds[i]);
        CHECK(desc.kind == kinds[i]);
        CHECK(std::strcmp(desc.name, names[i]) == 0);
        CHECK(desc.n_layers >= 3);
        CHECK(desc.hidden >= 2304);
        CHECK(desc.default_block_rows == 8);
        CHECK(desc.default_max_drafts() == 7);
        CHECK(desc.draft_steps_per_round == 1);
        CHECK(desc.exact_sampling.supports_exact_traversal_verify);
        CHECK(desc.exact_sampling.supports_coupled_draft_sampling);
        CHECK(desc.exact_sampling.greedy_bit_identical);
        CHECK(desc.exact_sampling.fp64_free_device_wire);
        CHECK(desc.exact_sampling.linear_verify_only_in_verifier);
        CHECK(desc.exact_sampling.separated_df2_dq_calibration);
        CHECK(desc.exact_sampling.max_draft_dist_k == 8);
        CHECK(desc.exact_sampling.guaranteed_delta_kld == 0.0);
    }

    // Unknown drafter string must fail parsing
    ExternalBlockDrafterKind bad = ExternalBlockDrafterKind::DFlash2;
    CHECK(!parse_drafter_kind("unknown_drafter", bad));
    CHECK(!parse_drafter_kind("", bad));

    // Kind-specific invariants ported from XeStrata 725e13c / bbaaf28
    const auto df2 = make_drafter_descriptor(ExternalBlockDrafterKind::DFlash2);
    CHECK(df2.ring_slots == 2064 && df2.max_block_rows == 16 && df2.supports_draft_head_int4);

    const auto bd2 = make_drafter_descriptor(ExternalBlockDrafterKind::BDraft2);
    CHECK(bd2.hidden == 5120 && bd2.supports_shead && bd2.default_optional_head_mib > 0.0);

    const auto dsp = make_drafter_descriptor(ExternalBlockDrafterKind::DSpark);
    CHECK(dsp.n_layers == 3 && dsp.supports_folded_head && dsp.supports_shortlist);

    const auto dfl = make_drafter_descriptor(ExternalBlockDrafterKind::DFly2);
    CHECK(dfl.zero_draft_kv && !dfl.uses_target_taps && dfl.ring_slots == 0 &&
          dfl.supports_draft_head_sketch);

    std::printf("[PASS] test_all_drafter_kinds\n");
}

void test_dual_os_vram_budget() {
    // Exact Dual-OS caps and 512 MiB safety margin
    CHECK(os_vram_cap_mib(Rx7800XtOsProfile::Ubuntu2404Display) == 15360.0);
    CHECK(os_vram_cap_mib(Rx7800XtOsProfile::Ubuntu2404Headless) == 15872.0);
    CHECK(os_vram_cap_mib(Rx7800XtOsProfile::Windows11Wddm) == 14848.0);
    CHECK(kVramSafetyMarginMiB == 512.0);
    CHECK(os_usable_vram_mib(Rx7800XtOsProfile::Ubuntu2404Display) == 14848.0);
    CHECK(os_usable_vram_mib(Rx7800XtOsProfile::Ubuntu2404Headless) == 15360.0);
    CHECK(os_usable_vram_mib(Rx7800XtOsProfile::Windows11Wddm) == 14336.0);

    // 1. Exact fit on ubuntu_2404_display (usable = 14848 MiB)
    ExternalBlockDrafterConfig cfg{};
    cfg.enabled = true;
    cfg.kind = ExternalBlockDrafterKind::DFlash2;
    cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
    cfg.has_gdn_recurrent_state = true;
    cfg.gdn_layers = 30;
    cfg.gdn_recurrent_state_mib = 61.4;
    cfg.drafter_weights_mib_override = 680.0;
    cfg.drafter_workspace_mib_override = 64.0;
    cfg.optional_head_mib_override = 0.0;
    // base + kv + 61.4 + 744.0 == 14848.0 -> base + kv = 14042.6
    cfg.base_model_weights_mib = 12842.6;
    cfg.kv_and_runtime_mib = 1200.0;

    auto plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
    CHECK(plan.admitted);
    CHECK(plan.status == AdmissionStatus::Admitted);
    CHECK(plan.strict_zero_ssd_satisfied);
    CHECK(std::fabs(plan.headroom_mib) < 1e-6);

    // 2. +1.0 MiB over ubuntu_2404_display ceiling -> rejected (0-SSD)
    cfg.kv_and_runtime_mib = 1201.0;
    plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
    CHECK(!plan.admitted);
    CHECK(plan.status == AdmissionStatus::RejectedVramBudgetExceeded);
    CHECK(!plan.strict_zero_ssd_satisfied);

    // 3. Same footprint on ubuntu_2404_headless (usable = 15360 MiB) -> admitted!
    cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Headless;
    plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
    CHECK(plan.admitted);
    CHECK(plan.status == AdmissionStatus::Admitted);
    CHECK(plan.headroom_mib > 500.0);

    // 4. Tighter windows_11_wddm (usable = 14336 MiB) -> rejected for 14849 MiB
    cfg.os_profile = Rx7800XtOsProfile::Windows11Wddm;
    plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
    CHECK(!plan.admitted);
    CHECK(plan.status == AdmissionStatus::RejectedVramBudgetExceeded);

    // 5. Fits on windows_11_wddm when total <= 14336 MiB
    cfg.base_model_weights_mib = 12000.0;
    cfg.kv_and_runtime_mib = 1200.0;
    plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
    CHECK(plan.admitted);
    CHECK(plan.status == AdmissionStatus::Admitted);
    CHECK(plan.total_vram_mib <= 14336.0);

    // 6. BDraft2 SHEAD Auto graceful fallback when VRAM is tight
    ExternalBlockDrafterConfig bd_cfg{};
    bd_cfg.enabled = true;
    bd_cfg.kind = ExternalBlockDrafterKind::BDraft2;
    bd_cfg.os_profile = Rx7800XtOsProfile::Windows11Wddm;  // usable 14336
    bd_cfg.head_mode = ExternalDraftHeadMode::Auto;
    bd_cfg.base_model_weights_mib = 12200.0;
    bd_cfg.kv_and_runtime_mib = 1150.0;
    bd_cfg.has_gdn_recurrent_state = true;
    bd_cfg.gdn_recurrent_state_mib = 61.4;
    // base = 13411.4; core bdraft2 = 740 + 96 = 836 -> 14247.4 <= 14336 (fits without SHEAD)
    // with SHEAD (+220) = 14467.4 > 14336 -> Auto must drop SHEAD and admit!
    auto bd_auto = ExternalBlockDrafterRx7800XtAdapter::evaluate(bd_cfg);
    CHECK(bd_auto.admitted);
    CHECK(!bd_auto.optional_head_admitted);
    CHECK(bd_auto.strict_zero_ssd_satisfied);

    // Forcing HeadMode::On when SHEAD doesn't fit must reject!
    bd_cfg.head_mode = ExternalDraftHeadMode::On;
    auto bd_on = ExternalBlockDrafterRx7800XtAdapter::evaluate(bd_cfg);
    CHECK(!bd_on.admitted);
    CHECK(bd_on.status == AdmissionStatus::RejectedVramBudgetExceeded);

    // On ubuntu_2404_display (usable 14848), BDraft2 Auto admits WITH SHEAD!
    bd_cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
    bd_cfg.head_mode = ExternalDraftHeadMode::Auto;
    auto bd_ubuntu = ExternalBlockDrafterRx7800XtAdapter::evaluate(bd_cfg);
    CHECK(bd_ubuntu.admitted);
    CHECK(bd_ubuntu.optional_head_admitted);

    std::printf("[PASS] test_dual_os_vram_budget\n");
}

void test_gdn_linear_only_guard() {
    static_assert(!ExternalBlockDrafterRx7800XtAdapter::kAllowTreeVerifyOnGdn,
                  "Tree-Verify must be statically forbidden for 30-layer GDN");
    static_assert(ExternalBlockDrafterRx7800XtAdapter::kGdnLayers == 30,
                  "GDN recurrent state layer count must be 30");
    CHECK(std::fabs(ExternalBlockDrafterRx7800XtAdapter::kGdnStateMiB - 61.4) < 1e-9);

    // Every drafter kind must reject Tree-Verify when 30-layer GDN (61.4 MiB) is active
    const ExternalBlockDrafterKind kinds[4] = {
        ExternalBlockDrafterKind::DFlash2,
        ExternalBlockDrafterKind::BDraft2,
        ExternalBlockDrafterKind::DSpark,
        ExternalBlockDrafterKind::DFly2,
    };
    for (auto kind : kinds) {
        ExternalBlockDrafterConfig cfg{};
        cfg.enabled = true;
        cfg.kind = kind;
        cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Headless;
        cfg.base_model_weights_mib = 11000.0;
        cfg.kv_and_runtime_mib = 1000.0;
        cfg.has_gdn_recurrent_state = true;
        cfg.gdn_layers = 30;
        cfg.gdn_recurrent_state_mib = 61.4;
        cfg.requested_topology = VerifyTopology::TreeVerify;

        auto plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
        CHECK(!plan.admitted);
        CHECK(!plan.tree_verify_allowed);
        CHECK(plan.status == AdmissionStatus::RejectedTreeVerifyOnGdn);
        CHECK(plan.resolved_topology == VerifyTopology::LinearChain);

        // Switching to LinearChain must admit cleanly
        cfg.requested_topology = VerifyTopology::LinearChain;
        plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(cfg);
        CHECK(plan.admitted);
        CHECK(!plan.tree_verify_allowed);
        CHECK(plan.resolved_topology == VerifyTopology::LinearChain);
    }

    // Even without GDN, external block drafters reject Tree-Verify per XeStrata bbaaf28
    ExternalBlockDrafterConfig non_gdn{};
    non_gdn.enabled = true;
    non_gdn.kind = ExternalBlockDrafterKind::DFly2;
    non_gdn.has_gdn_recurrent_state = false;
    non_gdn.gdn_layers = 0;
    non_gdn.gdn_recurrent_state_mib = 0.0;
    non_gdn.base_model_weights_mib = 10000.0;
    non_gdn.kv_and_runtime_mib = 1000.0;
    non_gdn.requested_topology = VerifyTopology::TreeVerify;
    auto non_gdn_plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(non_gdn);
    CHECK(!non_gdn_plan.admitted);
    CHECK(non_gdn_plan.status == AdmissionStatus::RejectedTreeVerifyForExternalBlockDrafter);

    std::printf("[PASS] test_gdn_linear_only_guard\n");
}

void test_default_off_invariant() {
    static_assert(!ExternalBlockDrafterRx7800XtAdapter::kDefaultEnabled,
                  "ExternalBlockDrafterRx7800XtAdapter must default OFF");

    // Default-constructed config is OFF
    ExternalBlockDrafterConfig def{};
    CHECK(!def.enabled);
    auto plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(def);
    CHECK(!plan.admitted);
    CHECK(!plan.enabled);
    CHECK(plan.status == AdmissionStatus::RejectedDisabledByDefault);
    CHECK(plan.drafter_vram_mib == 0.0);
    CHECK(plan.guaranteed_delta_kld == 0.0);

    // Env parser: ONLY exact "1" enables
    const char* falsy[] = {nullptr, "", "0", "true", "TRUE", "yes", "on", "2", "1 "};
    for (const char* v : falsy) {
        g_mock_env_val = v;
        auto env_cfg = make_opt_in_config_from_env(mock_env_lookup);
        CHECK(!env_cfg.enabled);
    }
    g_mock_env_val = "1";
    auto on_cfg = make_opt_in_config_from_env(mock_env_lookup);
    CHECK(on_cfg.enabled);
    g_mock_env_val = nullptr;

    std::printf("[PASS] test_default_off_invariant\n");
}

void test_sampler_bridge_and_calibration() {
    // 1. DraftSamplingBridge: greedy clears DraftDist; sampled binds valid Q; greedy revert clears again
    DraftSamplingBridge bridge;
    SamplerSyncParams sp{};
    sp.greedy = false;
    sp.temperature = 0.8f;
    sp.seed = 42;
    bridge.set_draft_sampling(sp, /*coupled=*/true);
    CHECK(bridge.sampled_traversal_active());

    DraftDistRecord rec{};
    rec.seed = 42;
    rec.base = 100;
    rec.pos = 101;
    rec.status = 1;
    rec.round = 1;
    rec.x = 77;
    rec.count = 2;
    rec.ids[0] = 77;
    rec.ids[1] = 88;
    rec.q[0] = 0.75;
    rec.q[1] = 0.25;
    CHECK(bridge.bind_draft_dist(0, rec));
    CHECK(bridge.n_draft_dists() == 1);
    CHECK(bridge.draft_dists() != nullptr && bridge.draft_dists()[0].x == 77);

    // Reject malformed (non-normalized) distribution
    DraftDistRecord bad_rec = rec;
    bad_rec.q[0] = 0.5;
    bad_rec.q[1] = 0.1;
    CHECK(!bridge.bind_draft_dist(1, bad_rec));

    // Reverting to greedy clears DraftDist (bit-identical greedy invariant)
    sp.greedy = true;
    sp.temperature = 0.0f;
    bridge.set_draft_sampling(sp, /*coupled=*/true);
    CHECK(!bridge.sampled_traversal_active());
    CHECK(bridge.n_draft_dists() == 0);
    CHECK(bridge.draft_dists() == nullptr);

    // 2. Separated df2_dq calibration independent of MTP statistics (XeStrata f6828f7)
    SeparatedBlockCalibration cal;
    const float sel_conf[4] = {0.85f, 0.85f, 0.85f, 0.85f};
    for (int i = 0; i < 20; ++i) {
        cal.observe_block_drafts(sel_conf, 5, /*accepted=*/0);  // block rejected
        cal.observe_mtp_drafts(sel_conf, 5, /*accepted=*/4);    // MTP accepted
    }
    CHECK(cal.df2_draft_q(0.85f) < 0.20);
    CHECK(cal.mtp_draft_q(0.85f) > 0.90);

    std::printf("[PASS] test_sampler_bridge_and_calibration\n");
}

void test_adversarial_inputs_and_zero_ssd() {
    // SSD spill explicitly forbidden
    ExternalBlockDrafterConfig spill{};
    spill.enabled = true;
    spill.allow_ssd_spill = true;
    auto spill_plan = ExternalBlockDrafterRx7800XtAdapter::evaluate(spill);
    CHECK(!spill_plan.admitted);
    CHECK(spill_plan.status == AdmissionStatus::RejectedSsdSpillForbidden);
    CHECK(!spill_plan.strict_zero_ssd_satisfied);

    // NaN / Inf / negative inputs rejected safely
    const double bad_vals[3] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -10.0,
    };
    for (double v : bad_vals) {
        ExternalBlockDrafterConfig c{};
        c.enabled = true;
        c.base_model_weights_mib = v;
        auto p = ExternalBlockDrafterRx7800XtAdapter::evaluate(c);
        CHECK(!p.admitted);
        CHECK(p.status == AdmissionStatus::RejectedInvalidInput);
    }

    std::printf("[PASS] test_adversarial_inputs_and_zero_ssd\n");
}

}  // namespace

int main() {
    test_all_drafter_kinds();
    test_dual_os_vram_budget();
    test_gdn_linear_only_guard();
    test_default_off_invariant();
    test_sampler_bridge_and_calibration();
    test_adversarial_inputs_and_zero_ssd();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL_TESTS_PASSED (6/6)\n");
    return 0;
}
"""


def _compiler_supports_sanitizers(gpp: str | None) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        src = pathlib.Path(tmpdir) / "probe.cpp"
        binary = pathlib.Path(tmpdir) / f"probe{ext}"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                str(src),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([str(binary)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataExternalBlockDrafter(unittest.TestCase):
    gpp: Optional[str] = None
    san_ok: bool = False
    compiled_and_run: Optional[Dict[str, object]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        if not cls.gpp:
            return
        cls.san_ok = _compiler_supports_sanitizers(cls.gpp)
        if not cls.san_ok:
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            ext = ".exe" if os.name == "nt" else ""
            cpp_file = tmp / "test_external_block_drafter_rx7800xt.cpp"
            bin_file = tmp / f"test_external_block_drafter_rx7800xt{ext}"
            cpp_file.write_text(CPP_TEST_SOURCE, encoding="utf-8")

            compile_cmd = [
                cls.gpp,
                "-std=c++17",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                f"-I{REPO_ROOT / 'engine' / 'include'}",
                str(cpp_file),
                "-o",
                str(bin_file),
            ]
            compile_proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

            run_proc = None
            if compile_proc.returncode == 0:
                run_proc = subprocess.run(
                    [str(bin_file)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )

            cls.compiled_and_run = {
                "compile_proc": compile_proc,
                "run_proc": run_proc,
            }

    def _require_compiled(self) -> Dict[str, object]:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok or self.compiled_and_run is None:
            self.skipTest("ASan/UBSan not supported by host g++")
        return self.compiled_and_run

    def test_header_exists(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Expected header at {HEADER_PATH}")

    def test_compiles_cleanly_with_asan_ubsan_zero_warnings(self) -> None:
        compiled = self._require_compiled()
        compile_proc = compiled["compile_proc"]
        self.assertIsInstance(compile_proc, subprocess.CompletedProcess)
        assert isinstance(compile_proc, subprocess.CompletedProcess)
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"Compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"Expected zero compiler warnings, got:\n{compile_proc.stderr}",
        )

    def test_all_drafter_kinds_and_exact_speculative_sampling(self) -> None:
        compiled = self._require_compiled()
        run_proc = compiled["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(
            run_proc.returncode,
            0,
            f"ASan/UBSan test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("[PASS] test_all_drafter_kinds", run_proc.stdout)
        self.assertIn("[PASS] test_sampler_bridge_and_calibration", run_proc.stdout)

    def test_dual_os_vram_budget_admission_and_rejection(self) -> None:
        compiled = self._require_compiled()
        run_proc = compiled["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_dual_os_vram_budget", run_proc.stdout)

    def test_gdn_30_layer_linear_only_guard(self) -> None:
        compiled = self._require_compiled()
        run_proc = compiled["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_gdn_linear_only_guard", run_proc.stdout)

    def test_default_off_and_adversarial_zero_ssd_invariants(self) -> None:
        compiled = self._require_compiled()
        run_proc = compiled["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_default_off_invariant", run_proc.stdout)
        self.assertIn("[PASS] test_adversarial_inputs_and_zero_ssd", run_proc.stdout)
        self.assertIn("ALL_TESTS_PASSED (6/6)", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
