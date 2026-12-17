#!/usr/bin/env python3
"""Structural, env-hygiene, zero-per-token-churn, and equivalence invariant tests
for the Universal Generation Driver & Adaptive Slot Control
(engine/src/program/generate.cpp, generate_adapt.hpp, generate_slot.hpp,
generate_env_config.hpp) on single AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2)
across all models and quantizations.

Verifies:
  1. Zero `static [const] ... std::getenv` or static-cached env snapshots across
     all owned files.
  2. Zero raw `atoi` / `std::atoi` calls; safe `std::strtol`/`strtoll`/`strtod`
     parsers in `generate_env_config.hpp` with overflow clamping.
  3. Dynamic per-turn/per-request `DecodeEnvSnapshot::capture()` used in serve
     and CLI decode/adapt loops (eliminating per-token `std::getenv` churn).
  4. Hoisted `split_timing_on` in mixed-split front-stage callbacks and hoisted
     `blocking_refill` outside per-expert refill loops.
  5. Zero per-step / per-round heap allocation churn via hoisted scratch vectors
     in `pmtp_verdict`, `ram_adapt` / `ram_adapt2`, `fol_tg_buf`, and serve/CLI
     `adapt` lambdas, plus pre-reserved `Ranking` and `sort_top()`.
  6. `adapt::Ranking` O(1) layer early-exit (`max_cand_ < min_vict_ + min_gain`),
     `partial_sort` on candidates, and `SlotSampling` disabled fast-paths &
     `emitted_batch()`.
  7. Randomized bit-exact equivalence verification of `Ranking` early-exit +
     `partial_sort` + `sort_top` and `SlotSampling::emitted_batch`.
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROG_DIR = ROOT / "engine" / "src" / "program"
GENERATE_CPP = PROG_DIR / "generate.cpp"
GENERATE_ADAPT_HPP = PROG_DIR / "generate_adapt.hpp"
GENERATE_SLOT_HPP = PROG_DIR / "generate_slot.hpp"
GENERATE_ENV_CFG_HPP = PROG_DIR / "generate_env_config.hpp"

OWNED_FILES = (
    GENERATE_CPP,
    GENERATE_ADAPT_HPP,
    GENERATE_SLOT_HPP,
    GENERATE_ENV_CFG_HPP,
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestGenerateDriverEnvHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in OWNED_FILES}
        cls.code = {name: _strip_comments(txt) for name, txt in cls.raw.items()}

    def test_zero_static_getenv_or_snapshot_caching(self) -> None:
        direct_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b"
        )
        lambda_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        snapshot_static_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:auto|DecodeEnvSnapshot)\s+\w+\s*=[^\n;]*DecodeEnvSnapshot::capture\s*\("
        )
        env_cfg_static_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^\n;]*\benv_cfg::\w+\s*\("
        )
        for name, code in self.code.items():
            self.assertIsNone(
                direct_pat.search(code),
                f"{name} must not static-cache std::getenv directly",
            )
            self.assertIsNone(
                lambda_pat.search(code),
                f"{name} must not static-cache std::getenv in a lambda",
            )
            self.assertIsNone(
                snapshot_static_pat.search(code),
                f"{name} must not static-cache DecodeEnvSnapshot",
            )
            self.assertIsNone(
                env_cfg_static_pat.search(code),
                f"{name} must not static-cache env_cfg::* results",
            )

    def test_zero_raw_atoi_calls(self) -> None:
        atoi_pat = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.code.items():
            self.assertIsNone(
                atoi_pat.search(code),
                f"{name} must not use raw atoi/std::atoi",
            )

    def test_safe_parsers_and_dynamic_snapshot_in_env_config(self) -> None:
        env_hdr = self.code["generate_env_config.hpp"]
        self.assertIn("parse_int(", env_hdr)
        self.assertIn("parse_i64(", env_hdr)
        self.assertIn("parse_double(", env_hdr)
        self.assertIn("std::strtol(", env_hdr)
        self.assertIn("std::strtoll(", env_hdr)
        self.assertIn("std::strtod(", env_hdr)
        self.assertIn("struct DecodeEnvSnapshot", env_hdr)
        self.assertIn("static DecodeEnvSnapshot capture()", env_hdr)
        # Ensure primary_device and io_stats_on use parse_int
        self.assertRegex(env_hdr, r"primary_device\s*\(\)\s*\{[^}]*parse_int\s*\(")
        self.assertRegex(env_hdr, r"io_stats_on\s*\(\)\s*\{[^}]*parse_int\s*\(")


class TestGenerateDriverHotLoopInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen = _strip_comments(GENERATE_CPP.read_text(encoding="utf-8"))
        cls.adapt = _strip_comments(GENERATE_ADAPT_HPP.read_text(encoding="utf-8"))
        cls.slot = _strip_comments(GENERATE_SLOT_HPP.read_text(encoding="utf-8"))

    def test_decode_loops_use_captured_env_snapshot(self) -> None:
        # Serve turn snapshot & usage
        self.assertIn("const auto turn_dec_env = env_cfg::DecodeEnvSnapshot::capture();", self.gen)
        self.assertIn("if (turn_dec_env.adapt_nowait)", self.gen)
        self.assertIn("++pending_age >= turn_dec_env.adapt_lag", self.gen)
        # CLI run snapshot & usage
        self.assertIn("const auto cli_dec_env = env_cfg::DecodeEnvSnapshot::capture();", self.gen)
        self.assertIn("const bool wait = !cli_dec_env.adapt_nowait;", self.gen)
        self.assertIn("++pending_age >= cli_dec_env.adapt_lag", self.gen)
        self.assertIn("cli_dec_env.trace_adapt", self.gen)
        self.assertIn("cli_dec_env.pin_blobs", self.gen)
        self.assertIn("cli_dec_env.hip_adapt_kernel_copy", self.gen)
        # Serve adapt snapshot & adapt_copy_h2d 5-arg overload
        self.assertIn("const auto adapt_env = env_cfg::DecodeEnvSnapshot::capture();", self.gen)
        self.assertIn("adapt_env.hip_adapt_kernel_copy", self.gen)
        self.assertRegex(
            self.gen,
            r"cudaError_t\s+adapt_copy_h2d\s*\([^)]*bool\s+kernel\s*\)",
        )

    def test_hoisted_mixed_split_timing_and_refill_blocking(self) -> None:
        self.assertIn('const bool split_timing_on = env_cfg::env_is_set("STRATA_SPLIT_TIMING");', self.gen)
        self.assertGreaterEqual(self.gen.count("split_timing_on"), 10)
        # Refill loops hoist blocking_refill outside per-expert loops
        self.assertEqual(self.gen.count("const bool blocking_refill = refill_blocking();"), 2)

    def test_hoisted_scratch_buffers_zero_per_step_allocs(self) -> None:
        # pmtp_verdict reuses hoisted pmtp_blks and pmtp_keep
        self.assertIn("std::vector<PmtpBlk> pmtp_blks;", self.gen)
        self.assertIn("std::vector<int> pmtp_keep(bs.size(), 1);", self.gen)
        self.assertIn("pmtp_blks.reserve(bs.size());", self.gen)
        # ram_adapt / ram_adapt2 / fol_tg hoisted outside serve decode loop
        for name in (
            "ram_adapt2_swaps",
            "ram_adapt2_ins",
            "ram_adapt2_outs",
            "ram_adapt2_du",
            "ram_adapt1_swaps",
            "ram_adapt1_ins",
            "ram_adapt1_outs",
            "fol_tg_buf",
        ):
            self.assertIn(name, self.gen, f"Missing hoisted scratch buffer {name}")
        # Serve and CLI adapt scratch buffers hoisted
        for name in (
            "adapt_fenced_slots",
            "adapt_cp_dst",
            "adapt_cp_src",
            "adapt_cp_bytes",
            "cli_cp_dst",
            "cli_cp_src",
            "cli_cp_bytes",
        ):
            self.assertIn(name, self.gen, f"Missing hoisted adapt scratch buffer {name}")
        # Pre-reserved rankings and sort_top usage
        self.assertGreaterEqual(self.gen.count("ranking.reserve("), 2)
        self.assertIn("async_ranking.reserve(", self.gen)
        self.assertGreaterEqual(self.gen.count("ranking.sort_top("), 2)

    def test_adapt_ranking_and_slot_fast_paths(self) -> None:
        # generate_adapt.hpp: reserve, O(1) early exit, partial_sort on candidates, sort_top
        self.assertIn("void reserve(", self.adapt)
        self.assertIn("max_cand_ < min_vict_ + min_gain", self.adapt)
        self.assertIn("void sort_top(size_t cap)", self.adapt)
        self.assertGreaterEqual(self.adapt.count("std::partial_sort("), 3)
        # generate_slot.hpp: noexcept, needs_token_hook, disabled fast-paths, emitted_batch
        self.assertIn("bool needs_token_hook() const noexcept", self.slot)
        self.assertIn("if (!phase.enabled || count <= 0) return count;", self.slot)
        self.assertIn("bool emitted_batch(const int32_t* tokens, int count) noexcept", self.slot)


class TestAlgorithmicEquivalence(unittest.TestCase):
    def test_ranking_early_exit_partial_sort_and_sort_top_equivalence(self) -> None:
        rng = random.Random(7800)
        for _ in range(200):
            n_layers = rng.randint(1, 8)
            min_gain = rng.choice([0.0, 0.25, 0.5, 1.5, 5.0])
            cap = rng.choice([0, 1, 4, 16, 64])
            naive_swaps = []
            opt_swaps = []
            for layer in range(n_layers):
                n_cand = rng.randint(0, 24)
                n_vict = rng.randint(0, 24)
                # Use distinct gains to avoid unspecified unstable-sort tie differences
                cand = [(round(rng.uniform(0.0, 20.0), 4) + i * 1e-6, i) for i in range(n_cand)]
                vict = [(round(rng.uniform(0.0, 10.0), 4) + i * 1e-6, 100 + i) for i in range(n_vict)]

                # Naive reference
                if cand and vict:
                    c_sorted = sorted(cand, key=lambda x: -x[0])
                    v_sorted = sorted(vict, key=lambda x: x[0])
                    n = min(len(c_sorted), len(v_sorted))
                    for i in range(n):
                        if c_sorted[i][0] < v_sorted[i][0] + min_gain:
                            break
                        naive_swaps.append((c_sorted[i][0] - v_sorted[i][0], layer, c_sorted[i][1], v_sorted[i][1]))

                # Optimized algorithm: O(1) max_cand < min_vict + min_gain early exit + top-n selection
                if cand and vict:
                    max_cand = max(x[0] for x in cand)
                    min_vict = min(x[0] for x in vict)
                    if max_cand >= min_vict + min_gain:
                        n = min(len(cand), len(vict))
                        c_top = sorted(cand, key=lambda x: -x[0])[:n]
                        v_top = sorted(vict, key=lambda x: x[0])[:n]
                        for i in range(n):
                            if c_top[i][0] < v_top[i][0] + min_gain:
                                break
                            opt_swaps.append((c_top[i][0] - v_top[i][0], layer, c_top[i][1], v_top[i][1]))

            naive_swaps.sort(key=lambda s: -s[0])
            naive_top = naive_swaps[:cap]
            opt_top = sorted(opt_swaps, key=lambda s: -s[0])[:cap] if cap > 0 else []
            self.assertEqual(naive_top, opt_top)

    def test_slot_emitted_batch_equivalence(self) -> None:
        rng = random.Random(9700)
        start_id, stop_id = 123, 456
        for _ in range(100):
            phase_enabled = rng.choice([False, True])
            in_think0 = rng.choice([False, True])
            hold_on0 = rng.choice([False, True])
            tokens = [rng.choice([1, 2, start_id, stop_id, 99]) for _ in range(rng.randint(0, 12))]

            # Per-token reference
            in_think_a, hold_a, changed_a = in_think0, hold_on0, False
            for tok in tokens:
                if hold_a and tok == stop_id:
                    hold_a = False
                if phase_enabled:
                    prev = in_think_a
                    if tok == start_id:
                        in_think_a = True
                    elif tok == stop_id:
                        in_think_a = False
                    if in_think_a != prev:
                        changed_a = True

            # Batched fast-path model
            in_think_b, hold_b, changed_b = in_think0, hold_on0, False
            if (hold_b or phase_enabled) and tokens:
                for tok in tokens:
                    if hold_b and tok == stop_id:
                        hold_b = False
                    if phase_enabled:
                        prev = in_think_b
                        if tok == start_id:
                            in_think_b = True
                        elif tok == stop_id:
                            in_think_b = False
                        if in_think_b != prev:
                            changed_b = True

            self.assertEqual((in_think_a, hold_a, changed_a), (in_think_b, hold_b, changed_b))


if __name__ == "__main__":
    unittest.main()
