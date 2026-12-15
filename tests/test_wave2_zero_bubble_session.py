#!/usr/bin/env python3
"""Wave 2 Lane 2 regression tests: Zero-Bubble Host Runtime & Pipelined Decode Session Overhaul.

Verifies:
  1. STRATA_GFX11_ZERO_BUBBLE_PIPE lock-free std::atomic + std::strtol wiring (default ON on gfx1101)
     across session.cpp, session_token_graph.inl, verify_pipelined.inl, verify_helpers.inl, and verify_init.inl.
  2. Asynchronous DeviceVerifyCommitMailbox epoch polling with adaptive short-pause backoff
     (zero busy-spin power waste) replacing blocking stream syncs on the zero-bubble path.
  3. Live SpecDepthCostController integration feeding per-round accepted_tokens and round_ms
     for dynamic k selection (including lifecycle init/reset/erase cleanup).
  4. Hot-path std::getenv hoisting into lock-free std::atomic caches and zero forbidden
     `static const ... std::getenv` or `std::atoi` / `std::atoll` patterns.
  5. Balanced #if / #ifdef / #ifndef / #else / #elif / #endif directives across all owned files.
  6. Live C++20 host probe (when g++ is available) exercising async mailbox epoch polling,
     SpecDepthCostController dynamic k adaptation, and lock-free strtol env parsing.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent

OWNED_CPP_FILES = (
    ROOT / "engine/src/core/session.cpp",
    ROOT / "engine/src/core/session_token_graph.inl",
    ROOT / "engine/src/core/verify_pipelined.inl",
    ROOT / "engine/src/core/verify_helpers.inl",
    ROOT / "engine/src/core/verify_init.inl",
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _check_balanced_preprocessor(text: str, path: Path) -> list[str]:
    errors: list[str] = []
    depth = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        s = raw.lstrip()
        if not s.startswith("#"):
            continue
        m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b", s)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            depth += 1
        elif kw in ("elif", "else"):
            if depth <= 0:
                errors.append(f"{path.name}:{lineno}: unexpected #{kw} at depth {depth}")
        elif kw == "endif":
            depth -= 1
            if depth < 0:
                errors.append(f"{path.name}:{lineno}: unmatched #endif")
    if depth != 0:
        errors.append(f"{path.name}: unclosed #if block(s), final depth={depth}")
    return errors


class TestWave2ZeroBubbleSession(unittest.TestCase):
    def test_1_zero_bubble_mailbox_and_backoff_wiring(self) -> None:
        vh = (ROOT / "engine/src/core/verify_helpers.inl").read_text(encoding="utf-8")
        vi = (ROOT / "engine/src/core/verify_init.inl").read_text(encoding="utf-8")
        vp = (ROOT / "engine/src/core/verify_pipelined.inl").read_text(encoding="utf-8")
        sc = (ROOT / "engine/src/core/session.cpp").read_text(encoding="utf-8")
        tg = (ROOT / "engine/src/core/session_token_graph.inl").read_text(encoding="utf-8")

        # STRATA_GFX11_ZERO_BUBBLE_PIPE default ON on gfx1101 via lock-free atomic + strtol
        for name, src in (("verify_helpers.inl", vh), ("session.cpp", sc)):
            self.assertIn("STRATA_GFX11_ZERO_BUBBLE_PIPE", src, f"{name} missing env toggle")
            self.assertIn("gfx1101", src, f"{name} missing gfx1101 default-ON detection")
            self.assertIn("parse_env_tristate_strtol", src, f"{name} missing strtol tristate parser")
            self.assertIn("std::atomic<int>", src, f"{name} missing lock-free atomic cache")
            self.assertIn("std::this_thread::yield()", src, f"{name} missing adaptive yield backoff")
            self.assertIn("std::this_thread::sleep_for", src, f"{name} missing adaptive sleep backoff")
            self.assertIn("DeviceVerifyCommitMailbox", src, f"{name} missing mailbox type")
            self.assertIn("host_visible_epoch", src, f"{name} missing mailbox host_visible_epoch poll")

        # verify_init.inl wires zero_bubble_pipe_enabled and gfx1101 cache
        self.assertIn("zero_bubble_pipe_enabled", vi)
        self.assertIn("zero_bubble_is_gfx1101_device", vi)

        # verify_pipelined.inl wires mailbox epoch polling + verify_commit_seed_mailbox
        self.assertIn("zero_bubble_pipe_enabled", vp)
        self.assertIn("poll_verify_mailbox_epoch_async", vp)
        self.assertIn("verify_commit_seed_mailbox", vp)
        self.assertIn("verify_commit_dag::ensure_slot", vp)

        # session_token_graph.inl wires zero_bubble_on + adaptive pause + async final wait
        self.assertIn("session_zero_bubble_pipe_enabled", tg)
        self.assertIn("session_adaptive_pause", tg)
        self.assertIn("session_poll_mailbox_epoch_async", tg)

    def test_2_adaptive_spec_depth_controller_integration(self) -> None:
        vh = (ROOT / "engine/src/core/verify_helpers.inl").read_text(encoding="utf-8")
        vi = (ROOT / "engine/src/core/verify_init.inl").read_text(encoding="utf-8")
        vp = (ROOT / "engine/src/core/verify_pipelined.inl").read_text(encoding="utf-8")
        sc = (ROOT / "engine/src/core/session.cpp").read_text(encoding="utf-8")
        tg = (ROOT / "engine/src/core/session_token_graph.inl").read_text(encoding="utf-8")

        for name, src in (("verify_helpers.inl", vh), ("session.cpp", sc)):
            self.assertIn('#include "strata/spec/controller.hpp"', src, f"{name} must include controller.hpp")
            self.assertIn("SpecDepthCostController", src, f"{name} must instantiate SpecDepthCostController")
            self.assertIn("obs.accepted_tokens", src, f"{name} must feed accepted_tokens")
            self.assertIn("obs.round_ms", src, f"{name} must feed round_ms")
            self.assertIn("choose_depth", src, f"{name} must call choose_depth for dynamic k")

        # Lifecycle hooks (init/reset & erase on teardown)
        self.assertIn("zero_bubble_spec_registry().init(", vi)
        self.assertIn("zero_bubble_spec_registry().erase(this)", vi)
        self.assertIn("zero_bubble_spec_registry().observe_and_choose(", vp)
        self.assertIn("session_spec_depth_registry().reset(&s", sc)
        self.assertIn("session_spec_depth_registry().erase(&s)", sc)
        self.assertIn("session_spec_depth_registry().observe_and_choose(", sc)
        self.assertIn("session_spec_depth_registry().observe_and_choose(", tg)

    def test_3_lock_free_atomic_env_parsing_and_no_forbidden_patterns(self) -> None:
        forbidden_static_getenv = re.compile(r"\bstatic\s+const\b[^\n;]*\bstd::getenv\b")
        forbidden_atoi = re.compile(r"\bstd::ato(?:i|ll)\s*\(")

        for path in OWNED_CPP_FILES:
            code = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                forbidden_static_getenv.search(code),
                f"{path.name} contains forbidden `static const ... std::getenv`",
            )
            self.assertIsNone(
                forbidden_atoi.search(code),
                f"{path.name} contains forbidden `std::atoi`/`std::atoll`",
            )

        # Verify hot-path env lookups were hoisted into lock-free atomic caches
        vp_code = _strip_comments((ROOT / "engine/src/core/verify_pipelined.inl").read_text(encoding="utf-8"))
        self.assertIn("ple_batch_prefetch_on()", vp_code)
        self.assertNotIn('env_on("STRATA_PLE_BATCH_PREFETCH")', vp_code)

        tg_code = _strip_comments((ROOT / "engine/src/core/session_token_graph.inl").read_text(encoding="utf-8"))
        self.assertIn("token_graph_flush_us()", tg_code)
        self.assertIn("token_graph_strict_fence()", tg_code)
        self.assertIn("std::strtol", tg_code)

        vh_code = _strip_comments((ROOT / "engine/src/core/verify_helpers.inl").read_text(encoding="utf-8"))
        self.assertIn("std::strtol", vh_code)
        self.assertIn("ple_batch_prefetch_on", vh_code)

    def test_4_balanced_preprocessor_directives(self) -> None:
        all_errors: list[str] = []
        for path in OWNED_CPP_FILES:
            text = path.read_text(encoding="utf-8")
            all_errors.extend(_check_balanced_preprocessor(text, path))
        self.assertEqual(all_errors, [], "\n".join(all_errors))

    def test_5_cpp20_live_mailbox_and_spec_depth_probe(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available in environment")

        cpp_probe = r"""
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "strata/core/verify_replay.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "strata/spec/controller.hpp"

namespace {

inline void adaptive_pause(uint32_t spins) noexcept {
    if (spins < 64u) {
        strata_cpu_pause();
    } else if (spins < 512u) {
        strata_cpu_pause();
        strata_cpu_pause();
        strata_cpu_pause();
        strata_cpu_pause();
    } else if (spins < 2048u) {
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
}

inline bool zero_bubble_eval_env(bool is_gfx1101) noexcept {
    const int ov = strata::core::parse_env_tristate_strtol("STRATA_GFX11_ZERO_BUBBLE_PIPE");
    if (ov >= 0) return ov != 0;
    return is_gfx1101;
}

}  // namespace

int main() {
    // 1. Lock-free strtol env parsing: default ON on gfx1101, OFF on non-gfx1101 when unset.
    unsetenv("STRATA_GFX11_ZERO_BUBBLE_PIPE");
    assert(zero_bubble_eval_env(true) == true);
    assert(zero_bubble_eval_env(false) == false);
    setenv("STRATA_GFX11_ZERO_BUBBLE_PIPE", "0", 1);
    assert(zero_bubble_eval_env(true) == false);
    setenv("STRATA_GFX11_ZERO_BUBBLE_PIPE", "1", 1);
    assert(zero_bubble_eval_env(false) == true);
    setenv("STRATA_GFX11_ZERO_BUBBLE_PIPE", "invalid", 1);
    assert(zero_bubble_eval_env(true) == true);
    unsetenv("STRATA_GFX11_ZERO_BUBBLE_PIPE");

    // 2. Async DeviceVerifyCommitMailbox epoch polling with adaptive short-pause backoff.
    strata::core::DeviceVerifyCommitMailbox mb{};
    strata::core::VerifyCommitDagLifecycle lc;
    const uint64_t target_epoch = lc.next_commit_epoch();
    assert(target_epoch == 1);

    std::thread gpu_sim([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        mb.accepted_count = 4;
        mb.next_pos = 104;
        mb.epoch = target_epoch;
        std::atomic_thread_fence(std::memory_order_release);
        mb.host_visible_epoch = target_epoch;
    });

    uint32_t spins = 0;
    while (*reinterpret_cast<const volatile uint64_t*>(&mb.host_visible_epoch) < target_epoch) {
        adaptive_pause(spins++);
    }
    strata_load_fence();
    gpu_sim.join();
    assert(lc.validate_mailbox_epoch(mb));
    assert(mb.accepted_count == 4);
    assert(mb.next_pos == 104);

    // 3. SpecDepthCostController live round feedback adapts k dynamically.
    strata::spec::set_spec_adaptive_cost_override(1);
    strata::spec::SpecDepthCostController::Config cfg{};
    cfg.max_spec = 6;
    cfg.cooldown_rounds = 0;
    cfg.min_streak = 1;
    strata::spec::SpecDepthCostController ctrl(cfg);
    ctrl.reset(2);

    // High acceptance rounds should increase k.
    for (int i = 0; i < 8; ++i) {
        strata::spec::SpecDepthCostController::Observation obs{};
        obs.proposed_k = ctrl.current_k();
        obs.accepted_tokens = obs.proposed_k;
        obs.round_ms = 5.0 + 0.4 * obs.proposed_k;
        ctrl.observe(obs);
        (void) ctrl.choose_depth(cfg.max_spec);
    }
    const int high_k = ctrl.current_k();
    assert(high_k >= 3);

    // Low acceptance rounds should decrease k back down.
    for (int i = 0; i < 16; ++i) {
        strata::spec::SpecDepthCostController::Observation obs{};
        obs.proposed_k = ctrl.current_k();
        obs.accepted_tokens = 0;
        obs.round_ms = 6.0 + 1.8 * obs.proposed_k;
        ctrl.observe(obs);
        (void) ctrl.choose_depth(cfg.max_spec);
    }
    const int low_k = ctrl.current_k();
    assert(low_k < high_k);

    strata::spec::set_spec_adaptive_cost_override(-1);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "probe_wave2_zero_bubble.cpp"
            bin_path = Path(td) / "probe_wave2_zero_bubble"
            src_path.write_text(cpp_probe, encoding="utf-8")
            compile_res = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-O2",
                    "-pthread",
                    f"-I{ROOT / 'engine/include'}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"C++20 probe compile failed:\n{compile_res.stderr}",
            )
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(
                run_res.returncode,
                0,
                f"C++20 probe execution failed:\n{run_res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
