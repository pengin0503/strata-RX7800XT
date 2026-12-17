from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CPP_TEST_DRIVER = r'''
#include "strata/spec/traversal_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char* name) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_failed;
    } else {
        std::printf("PASS: %s\n", name);
    }
}

void test_exact_rejection_and_residual_parity() {
    using namespace strata::spec;

    // 1. Deterministic maximal_couple_decide check:
    //    q = [0.60, 0.30, 0.10] on tokens {10, 20, 30}
    //    p = [0.20, 0.30, 0.30, 0.20] on tokens {10, 20, 30, 40} (token 40 is out-of-draft-support!)
    //    For draft x = 10: p(10) = 0.20 < q(10) = 0.60 => accept prob = p(10)/q(10) = 1/3.
    //    Residual max(0, p - q):
    //      tok 10: max(0, 0.20 - 0.60) = 0.00
    //      tok 20: max(0, 0.30 - 0.30) = 0.00
    //      tok 30: max(0, 0.30 - 0.10) = 0.20
    //      tok 40: max(0, 0.20 - 0.00) = 0.20
    //    Normalized residual norm(max(0, p - q)): P_res(30) = 0.50, P_res(40) = 0.50.
    constexpr int64_t kVocab = 1024;
    DraftDist s{};
    s.seed = 42;
    s.base = 100;
    s.pos = 100;
    s.status = 1;
    s.round = 1;
    s.x = 10;
    s.count = 3;
    s.ids[0] = 10; s.q[0] = 0.60;
    s.ids[1] = 20; s.q[1] = 0.30;
    s.ids[2] = 30; s.q[2] = 0.10;
    check(draft_dist_valid(s, kVocab), "draft_dist_valid_basic");

    const int32_t p_ids[4] = {10, 20, 30, 40};
    const float p_logits[4] = {
        static_cast<float>(std::log(0.20)),
        static_cast<float>(std::log(0.30)),
        static_cast<float>(std::log(0.30)),
        static_cast<float>(std::log(0.20)),
    };

    // Acceptance boundary around p(10)/q(10) = 1/3
    int32_t out = -1;
    check(maximal_couple_decide(s, p_ids, p_logits, 4, kVocab, 0.33, 0.99, &out) && out == 10,
          "maximal_couple_accept_below_ratio");
    check(maximal_couple_decide(s, p_ids, p_logits, 4, kVocab, 0.34, 0.25, &out) && out == 30,
          "maximal_couple_reject_residual_slot_30");
    check(maximal_couple_decide(s, p_ids, p_logits, 4, kVocab, 0.34, 0.75, &out) && out == 40,
          "maximal_couple_reject_residual_off_support_40");

    // Verify exact residual empirical proportions over a 1000-point uniform grid
    int cnt30 = 0, cnt40 = 0, cnt_other = 0;
    for (int i = 0; i < 1000; ++i) {
        const double u_res = (static_cast<double>(i) + 0.5) / 1000.0;
        int32_t tok = -1;
        const bool ok = maximal_couple_decide(s, p_ids, p_logits, 4, kVocab, 0.99, u_res, &tok);
        if (!ok) { ++cnt_other; continue; }
        if (tok == 30) ++cnt30;
        else if (tok == 40) ++cnt40;
        else ++cnt_other;
    }
    check(cnt_other == 0 && std::abs(cnt30 - 500) <= 1 && std::abs(cnt40 - 500) <= 1,
          "residual_norm_max_0_p_minus_q_exact_grid");

    // When p(x) >= q(x) (here x = 30: p(30)=0.30 >= q(30)=0.10), must accept even for u_accept = 0.999999
    DraftDist s_dom = s;
    s_dom.x = 30;
    out = -1;
    check(maximal_couple_decide(s_dom, p_ids, p_logits, 4, kVocab, 0.999999, 0.5, &out) && out == 30,
          "maximal_couple_always_accept_when_p_ge_q");

    // 2. Multi-seed exact Leviathan/traversal equivalence for Q != P (4000 trials, matching XeStrata dflash2_parity)
    const int32_t q_ids[5] = {10, 20, 30, 50, 60};
    const float q_logits[5] = {1.2f, 0.4f, -0.3f, 0.1f, -0.8f};
    const int32_t t_ids[5] = {10, 20, 30, 50, 77};  // 77 is out-of-support of Q
    const float t_logits[5] = {0.6f, 0.05f, -0.50f, -1.05f, -1.60f};

    double p_exact[5] = {};
    double mx = t_logits[0], sum = 0.0;
    for (int m = 0; m < 5; ++m) mx = std::max(mx, static_cast<double>(t_logits[m]));
    for (int m = 0; m < 5; ++m) {
        p_exact[m] = std::exp(static_cast<double>(t_logits[m]) - mx);
        sum += p_exact[m];
    }
    for (int m = 0; m < 5; ++m) p_exact[m] /= sum;

    const int32_t bonus_id[1] = {999};
    const float bonus_val[1] = {0.0f};
    const TargetRowView views[2] = {{t_ids, t_logits, 5}, {bonus_id, bonus_val, 1}};

    for (int mode = 0; mode < 2; ++mode) {
        TravOpt opt{};
        opt.use_fixed_point = (mode == 1);
        int64_t counts[5] = {};
        constexpr int kTrials = 4000;
        int bad = 0;
        for (int trial = 0; trial < kTrials; ++trial) {
            const uint64_t seed = 100000ULL + static_cast<uint64_t>(trial);
            const uint64_t pos0 = 512ULL;
            DraftDist d{};
            if (!draft_dist_sample_chain(q_ids, q_logits, 5, kVocab, seed, pos0, pos0, 1, &d)) {
                ++bad;
                continue;
            }
            const int32_t chain[2] = {7, d.x};
            int32_t vout[2] = {-1, -1};
            if (!trav_verify_chain(chain, 2, &d, 1, views, kVocab, seed, pos0, vout, opt)) {
                ++bad;
                continue;
            }
            int found = -1;
            for (int m = 0; m < 5; ++m) {
                if (t_ids[m] == vout[0]) { found = m; break; }
            }
            if (found < 0) ++bad;
            else ++counts[found];
        }
        double worst = 0.0;
        for (int m = 0; m < 5; ++m) {
            const double emp = static_cast<double>(counts[m]) / static_cast<double>(kTrials);
            worst = std::max(worst, std::fabs(emp - p_exact[m]));
        }
        check(bad == 0 && worst < 0.025,
              mode == 0 ? "trav_verify_chain_fp64_exact_distribution_parity"
                        : "trav_verify_chain_fixed_point_exact_distribution_parity");
    }

    // 3. DraftDeviceOut FP32 & FP64 wire unpacking parity
    DraftDeviceOut raw32{};
    raw32.seed = 999;
    raw32.base = 64;
    raw32.pos = 64;
    raw32.status = 1;
    raw32.round = 1;
    raw32.x = 11;
    raw32.count = 2;
    raw32.ids[0] = 11;
    raw32.ids[1] = 22;
    const float q0f = 0.75f, q1f = 0.25f;
    uint32_t b0 = 0, b1 = 0;
    std::memcpy(&b0, &q0f, sizeof(uint32_t));
    std::memcpy(&b1, &q1f, sizeof(uint32_t));
    raw32.q_bits[0] = b0;
    raw32.q_bits[1] = b1;
    raw32.q_is_fp64 = 0;
    DraftDist unpacked32{};
    draft_dist_from_device(raw32, unpacked32);
    check(draft_dist_binds(unpacked32, 999, 64, 11, kVocab) &&
              std::fabs(unpacked32.q[0] - 0.75) < 1e-6 &&
              std::fabs(unpacked32.q[1] - 0.25) < 1e-6,
          "draft_dist_from_device_fp32_wire_parity");
}

void test_greedy_and_stochastic_lossless_acceptance() {
    using namespace strata::spec;

    constexpr int64_t kVocab = 2048;
    constexpr int kRows = 4;
    constexpr int kT = kRows + 1;

    // Construct target rows where argmax at row r is (100 + r) and bonus row argmax is 777.
    std::vector<std::vector<int32_t>> r_ids(kT);
    std::vector<std::vector<float>> r_val(kT);
    std::vector<TargetRowView> views(kT);
    for (int r = 0; r < kRows; ++r) {
        r_ids[r] = {100 + r, 200 + r, 300 + r};
        r_val[r] = {4.0f, 1.0f, -1.0f};
        views[r] = {r_ids[r].data(), r_val[r].data(), 3};
    }
    r_ids[kRows] = {777, 778};
    r_val[kRows] = {20.0f, -20.0f};
    views[kRows] = {r_ids[kRows].data(), r_val[kRows].data(), 2};

    // --- Greedy (T == 0) lossless acceptance ---
    ExactSpecPolicyConfig greedy_cfg = make_rx7800xt_mix_s_gdn30_policy(
        /*temperature=*/0.0f, /*spec_env_override=*/"1", /*tree_env_override=*/"0");
    ExactSpecPolicyDecision dec{};

    // Case A: All drafts match target argmax => all 4 accepted + bonus 777.
    const int32_t chain_match[kT] = {5, 100, 101, 102, 103};
    int32_t out_greedy[kT] = {-1, -1, -1, -1, -1};
    const bool ok_g_all = trav_verify_chain_guarded(
        greedy_cfg, chain_match, kT, nullptr, kRows, views.data(), kVocab, 12345ULL, 10ULL, out_greedy, &dec);
    int acc = 0;
    while (acc < kT - 1 && chain_match[acc + 1] == out_greedy[acc]) ++acc;
    check(ok_g_all && dec.active && dec.greedy_mode && acc == kRows && out_greedy[kRows] == 777,
          "greedy_T0_all_accept_and_bonus");

    // Case B: Mismatch at step 2 (draft proposed 999 instead of 102) => accept prefix == 2, out[2] == 102.
    const int32_t chain_mismatch[kT] = {5, 100, 101, 999, 103};
    int32_t out_mis[kT] = {-1, -1, -1, -1, -1};
    const bool ok_g_mis = trav_verify_chain_guarded(
        greedy_cfg, chain_mismatch, kT, nullptr, kRows, views.data(), kVocab, 99999ULL, 10ULL, out_mis, &dec);
    int acc_mis = 0;
    while (acc_mis < kT - 1 && chain_mismatch[acc_mis + 1] == out_mis[acc_mis]) ++acc_mis;
    check(ok_g_mis && acc_mis == 2 && out_mis[2] == 102,
          "greedy_T0_mid_chain_rejection_emits_exact_argmax");

    // --- Stochastic (T > 0) lossless acceptance & bonus-row isolation ---
    ExactSpecPolicyConfig stoch_cfg = make_rx7800xt_mix_s_gdn30_policy(
        /*temperature=*/0.8f, /*spec_env_override=*/"1", /*tree_env_override=*/"0");
    std::vector<DraftDist> states(kRows);
    std::vector<int32_t> stoch_chain(kT);
    stoch_chain[0] = 5;
    const uint64_t seed = 20261210ULL;
    const uint64_t base_pos = 128ULL;
    for (int r = 0; r < kRows; ++r) {
        const bool ok_s = draft_dist_sample_chain(
            r_ids[r].data(), r_val[r].data(), 3, kVocab, seed, base_pos, base_pos + static_cast<uint64_t>(r),
            r + 1, &states[r]);
        check(ok_s && draft_dist_binds(states[r], seed, base_pos + static_cast<uint64_t>(r), states[r].x, kVocab),
              "stochastic_draft_dist_sample_chain_binds");
        stoch_chain[r + 1] = states[r].x;
    }

    // When Q == P on all draft rows, traversal verify must accept all 4 drafts and emit bonus 777.
    int32_t out_stoch[kT] = {-1, -1, -1, -1, -1};
    const bool ok_s_all = trav_verify_chain_guarded(
        stoch_cfg, stoch_chain.data(), kT, states.data(), kRows, views.data(), kVocab, seed, base_pos, out_stoch, &dec);
    int acc_s = 0;
    while (acc_s < kT - 1 && stoch_chain[acc_s + 1] == out_stoch[acc_s]) ++acc_s;
    check(ok_s_all && dec.active && !dec.greedy_mode && acc_s == kRows && out_stoch[kRows] == 777,
          "stochastic_T_gt_0_Q_eq_P_all_accept_and_bonus");

    // Disjoint target at row 0 must reject at step 0 and never leak bonus token 777.
    const int32_t rej_id[1] = {1555};
    const float rej_val[1] = {0.0f};
    std::vector<TargetRowView> views_rej = views;
    views_rej[0] = {rej_id, rej_val, 1};
    int32_t out_rej[kT] = {-1, -1, -1, -1, -1};
    const bool ok_s_rej = trav_verify_chain_guarded(
        stoch_cfg, stoch_chain.data(), kT, states.data(), kRows, views_rej.data(), kVocab, seed, base_pos, out_rej, &dec);
    int acc_rej = 0;
    while (acc_rej < kT - 1 && stoch_chain[acc_rej + 1] == out_rej[acc_rej]) ++acc_rej;
    check(ok_s_rej && acc_rej == 0 && out_rej[0] == 1555,
          "stochastic_T_gt_0_disjoint_row0_rejects_without_bonus_leak");
}

void test_opt_in_default_off_and_gdn30_linear_only_guard() {
    using namespace strata::spec;

    // 1. Default OFF checks: unset / "0" / "" / "true" / "yes" must all be OFF.
    check(!exact_spec_sampling_enabled(""), "opt_in_empty_is_off");
    check(!exact_spec_sampling_enabled("0"), "opt_in_zero_is_off");
    check(!exact_spec_sampling_enabled("true"), "opt_in_true_is_off");
    check(!exact_spec_sampling_enabled("yes"), "opt_in_yes_is_off");
    check(exact_spec_sampling_enabled("1"), "opt_in_exact_one_is_on");

    // Default-constructed config must be OFF
    ExactSpecPolicyConfig default_cfg{};
    const ExactSpecPolicyDecision default_dec = evaluate_exact_spec_policy(default_cfg);
    check(!default_dec.active && default_dec.mode == ExactSpecVerifyMode::Disabled &&
              !default_dec.tree_verify_allowed && default_dec.delta_kld == 0.0,
          "default_config_is_disabled_off");

    // 30-layer GDN (61.4 MiB) preset with default OFF (env override "0")
    const ExactSpecPolicyConfig gdn_off = make_rx7800xt_mix_s_gdn30_policy(0.7f, "0", "1");
    const ExactSpecPolicyDecision gdn_off_dec = evaluate_exact_spec_policy(gdn_off);
    check(!gdn_off_dec.active && gdn_off_dec.mode == ExactSpecVerifyMode::Disabled &&
              gdn_off.gdn_layers == 30 && std::fabs(gdn_off.gdn_state_mib - 61.4) < 1e-9,
          "gdn30_default_off_ignores_tree_flag");

    // 2. 30-layer GDN (61.4 MiB) with opt-in ON + Tree-Verify requested => MUST force LinearChainOnly!
    const ExactSpecPolicyConfig gdn_tree_req = make_rx7800xt_mix_s_gdn30_policy(0.7f, "1", "1");
    const ExactSpecPolicyDecision gdn_dec = evaluate_exact_spec_policy(gdn_tree_req);
    check(gdn_dec.active &&
              gdn_dec.mode == ExactSpecVerifyMode::LinearChainOnly &&
              !gdn_dec.tree_verify_allowed &&
              gdn_dec.gdn_linear_only_guard_triggered &&
              gdn_dec.delta_kld == 0.0,
          "gdn30_61_4mib_blocks_tree_verify_and_forces_linear_only");

    // Build a small 2-branch speculative tree to test trav_walk_guarded on GDN vs non-GDN.
    constexpr int64_t kVocab = 256;
    const int32_t root_ids[3] = {10, 20, 30};
    const float root_val[3] = {1.0f, 0.8f, -0.5f};
    DraftDist root_s{};
    root_s.seed = 777;
    root_s.base = 32;
    root_s.pos = 32;
    root_s.round = 1;
    check(build_draft_dist(root_ids, root_val, 3, kVocab, &root_s), "tree_root_build_draft_dist");
    root_s.status = 1;
    rrs_draw_siblings(&root_s, 0, 2);

    const int32_t leaf_ids[2] = {40, 41};
    const float leaf_val[2] = {2.0f, 0.0f};
    struct SimpleTree {
        DraftDist root_dist;
        const int32_t* r_ids;
        const float* r_val;
        const int32_t* l_ids;
        const float* l_val;
        int64_t v_size;

        const DraftDist* state(int v) const { return v == 0 ? &root_dist : nullptr; }
        bool cand(int v, const int32_t** ids, const float** val, int64_t* n) const {
            if (v == 0) { *ids = r_ids; *val = r_val; *n = 3; return true; }
            if (v == 1 || v == 2) { *ids = l_ids; *val = l_val; *n = 2; return true; }
            return false;
        }
        int child(int v, int32_t tok) const {
            if (v != 0) return -1;
            if (tok == root_dist.ids[0]) return 1;
            if (tok == root_dist.ids[1]) return 2;
            return -1;
        }
        int64_t vocab() const { return v_size; }
    };
    SimpleTree tree{root_s, root_ids, root_val, leaf_ids, leaf_val, kVocab};

    // Guarded tree walk MUST refuse on 30-layer GDN (61.4 MiB)
    TravOut gdn_tree_out{};
    ExactSpecPolicyDecision gdn_walk_dec{};
    const bool gdn_tree_ran = trav_walk_guarded(
        gdn_tree_req, tree, 0, 777, 32, &gdn_tree_out, &gdn_walk_dec);
    check(!gdn_tree_ran && gdn_walk_dec.gdn_linear_only_guard_triggered && !gdn_walk_dec.tree_verify_allowed,
          "trav_walk_guarded_refuses_30_layer_gdn");

    // Guarded tree walk MUST succeed on non-GDN model when explicitly opted in
    const ExactSpecPolicyConfig non_gdn_tree = make_exact_spec_policy_from_env(
        /*is_gdn_hybrid=*/false, /*gdn_layers=*/0, /*gdn_state_mib=*/0.0,
        /*temperature=*/0.7f, /*spec_env_override=*/"1", /*tree_env_override=*/"1");
    TravOut non_gdn_out{};
    ExactSpecPolicyDecision non_gdn_dec{};
    const bool non_gdn_ran = trav_walk_guarded(
        non_gdn_tree, tree, 0, 777, 32, &non_gdn_out, &non_gdn_dec);
    check(non_gdn_ran && non_gdn_dec.tree_verify_allowed && !non_gdn_dec.gdn_linear_only_guard_triggered &&
              non_gdn_out.n >= 1 && non_gdn_out.has_y,
          "trav_walk_guarded_allows_non_gdn_opt_in");

    // Guarded chain verify MUST refuse when opt-in is OFF
    const int32_t tok2[2] = {1, 10};
    const TargetRowView row2[2] = {{root_ids, root_val, 3}, {leaf_ids, leaf_val, 2}};
    int32_t out2[2] = {-1, -1};
    ExactSpecPolicyDecision off_dec{};
    check(!trav_verify_chain_guarded(gdn_off, tok2, 2, &root_s, 1, row2, kVocab, 777, 32, out2, &off_dec) &&
              !off_dec.active,
          "trav_verify_chain_guarded_refuses_when_default_off");
}

}  // namespace

int main() {
    test_exact_rejection_and_residual_parity();
    test_greedy_and_stochastic_lossless_acceptance();
    test_opt_in_default_off_and_gdn30_linear_only_guard();
    if (g_failed != 0) {
        std::fprintf(stderr, "TOTAL FAILED: %d\n", g_failed);
        return 1;
    }
    std::printf("ALL XESTRATA EXACT SPEC SAMPLING TESTS PASSED\n");
    return 0;
}
'''


def _compiler_supports_sanitizers() -> bool:
    gpp = shutil.which("g++")
    if not gpp:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        binary = os.path.join(tmpdir, f"san_probe{ext}")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataExactSpecSampling(unittest.TestCase):
    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        repo_root = Path(__file__).resolve().parent.parent
        hdr = repo_root / "engine" / "include" / "strata" / "spec" / "traversal_verify.hpp"
        if not hdr.is_file():
            return
        cls.san_ok = _compiler_supports_sanitizers()
        variants: list[tuple[str, list[str]]] = [("release_O2_Werror", [])]
        if cls.san_ok:
            variants.append(("asan_ubsan", ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]))

        def _build_and_run(label: str, extra_flags: list[str]):
            with tempfile.TemporaryDirectory() as tmpdir:
                test_cpp = os.path.join(tmpdir, "test_spec_exact_sampling.cpp")
                with open(test_cpp, "w", encoding="utf-8") as f:
                    f.write(CPP_TEST_DRIVER)
                ext = ".exe" if os.name == "nt" else ""
                binary = os.path.join(tmpdir, f"test_spec_exact_{label}{ext}")
                opt_flag = "-O0" if any(f.startswith("-fsanitize=") for f in extra_flags) else "-O2"
                compile_cmd = [
                    cls.gpp,
                    "-std=c++17",
                    opt_flag,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *extra_flags,
                    f"-I{repo_root / 'engine' / 'include'}",
                    test_cpp,
                    "-o",
                    binary,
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
                if compile_proc.returncode == 0 and not compile_proc.stderr.strip():
                    run_proc = subprocess.run(
                        [binary],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                    )
                return compile_proc, run_proc

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futs = {label: pool.submit(_build_and_run, label, flags) for label, flags in variants}
            for label, fut in futs.items():
                cls.results[label] = fut.result()

    def _assert_variant(self, label: str) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        repo_root = Path(__file__).resolve().parent.parent
        hdr = repo_root / "engine" / "include" / "strata" / "spec" / "traversal_verify.hpp"
        self.assertTrue(hdr.is_file(), f"Missing header: {hdr}")
        compile_proc, run_proc = self.results[label]
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"[{label}] g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"[{label}] Expected zero compiler warnings, got:\n{compile_proc.stderr}",
        )
        self.assertIsNotNone(run_proc)
        assert run_proc is not None
        self.assertEqual(
            run_proc.returncode,
            0,
            f"[{label}] C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertEqual(
            run_proc.stderr.strip(),
            "",
            f"[{label}] Expected zero stderr/sanitizer errors, got:\n{run_proc.stderr}",
        )
        self.assertIn("ALL XESTRATA EXACT SPEC SAMPLING TESTS PASSED", run_proc.stdout)

    def test_release_strict_zero_warnings(self) -> None:
        self._assert_variant("release_O2_Werror")

    def test_asan_ubsan_zero_errors(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("ASan/UBSan not supported by host g++")
        self._assert_variant("asan_ubsan")


if __name__ == "__main__":
    unittest.main()
