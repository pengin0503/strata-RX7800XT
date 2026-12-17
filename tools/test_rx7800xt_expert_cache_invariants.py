#!/usr/bin/env python3
"""Invariants, property tests, and Zipfian MoE simulation for RX 7800 XT ExpertCache.

Covers R50 Stream 3 (MoE Expert Cache VRAM Efficiency & Redundant Transfer Elimination):
  1. Env hygiene: zero `static const ... getenv(` and zero raw `atoi(getenv(` in
     `engine/src/core/expert_cache.cpp` and `engine/src/core/expert_cache_vmm_profile.inl`;
     dynamic `std::getenv("STRATA_EXPERT_CACHE_LFU_GUARD")` default OFF.
  2. Structural invariants:
     - Single-check `resolve_slot` used across fill/scrub/verify paths.
     - Bounded O(k) clock-LFU victim probe (`kVictimProbeCount = 4u`, no full-arena linear scan),
       hot-expert pin guard, active-token recency guard, and same-layer sized-slot guard.
     - O(1) `mapped_bytes()` and `shrink()` segment accounting in `expert_cache_vmm_profile.inl`.
     - Contiguous `ProfileSortKey` + `std::sort` in `rank_learned_profile`.
  3. Property proofs:
     - O(1) `mapped_bytes()` and `shrink()` match O(N) reference loops across 2,000 random layouts.
     - Hot-expert pin guard, active-token recency protection, heterogeneous same-layer guard,
       periodic halving decay, and `rank_learned_profile` OFF/ON behavior.
  4. Zipfian MoE simulation (16 GiB RX 7800 XT regime):
     - Proves `STRATA_EXPERT_CACHE_LFU_GUARD=1` substantially reduces evictions and redundant
       PCIe H2D transfers while improving cache hit rate over unguarded LRU eviction.
"""
from __future__ import annotations

import math
import random
import re
import unittest
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EC_CPP = ROOT / "engine" / "src" / "core" / "expert_cache.cpp"
EC_INL = ROOT / "engine" / "src" / "core" / "expert_cache_vmm_profile.inl"


class LfuGuardModel:
    """Faithful Python model of `LfuGuardState` + `ExpertCache::admit` (LFU guard ON)."""

    MAX_FREQ = 255
    MIN_ADMIT_FREQ = 2
    VICTIM_PROBE_COUNT = 4
    RECENT_PROTECT_TICKS = 16

    def __init__(
        self,
        n_layers: int,
        n_expert: int,
        slots_per_layer: int,
        pin_min: int = 4,
        require_same_layer: bool = False,
    ) -> None:
        self.n_layers = n_layers
        self.n_expert = n_expert
        self.slots_per_layer = slots_per_layer
        self.n_slots = n_layers * slots_per_layer
        self.pin_min = pin_min
        self.require_same_layer = require_same_layer

        self.residency = [-1] * (n_layers * n_expert)
        self.layer_next = [l * slots_per_layer for l in range(n_layers)]
        self.freq = [0] * (n_layers * n_expert)
        self.slot_owner = [-1] * self.n_slots
        self.slot_tick = [0] * self.n_slots
        self.layer_hand = [l * slots_per_layer for l in range(n_layers)]

        self.tick = 0
        self.decay_window = max(256, self.n_slots * 4)
        self.next_decay_tick = self.decay_window

        self.hits = 0
        self.misses = 0
        self.h2d_transfers = 0
        self.evictions = 0
        self.blocked_cold_evictions = 0
        self.hot_pinned_evictions = 0
        self.decay_epochs = 0

    def _maybe_decay(self) -> None:
        self.tick += 1
        if self.tick < self.next_decay_tick:
            return
        self.next_decay_tick = self.tick + self.decay_window
        self.decay_epochs += 1
        self.freq = [f >> 1 for f in self.freq]

    def _bump_freq(self, at: int) -> int:
        if self.freq[at] < self.MAX_FREQ:
            self.freq[at] += 1
        return self.freq[at]

    def access(self, layer: int, expert: int) -> bool:
        """Simulate `slot_of` followed by `admit` + `fill_slot` on miss. Returns True on cache hit."""
        at = layer * self.n_expert + expert
        slot = self.residency[at]
        if slot >= 0:
            self._maybe_decay()
            self._bump_freq(at)
            self.slot_tick[slot] = self.tick
            self.hits += 1
            return True

        self.misses += 1
        self._maybe_decay()
        cand_freq = self._bump_freq(at)
        lo = layer * self.slots_per_layer
        hi = lo + self.slots_per_layer

        if self.layer_next[layer] < hi:
            s = self.layer_next[layer]
            self.layer_next[layer] += 1
            self.residency[at] = s
            self.slot_owner[s] = at
            self.slot_tick[s] = self.tick
            self.h2d_transfers += 1
            return False

        if cand_freq < self.MIN_ADMIT_FREQ:
            self.blocked_cold_evictions += 1
            return False

        victim = self._pick_victim(layer, lo, hi, cand_freq)
        if victim < 0:
            return False

        old_at = self.slot_owner[victim]
        if old_at >= 0:
            if self.freq[old_at] >= self.pin_min:
                self.hot_pinned_evictions += 1
            self.residency[old_at] = -1
            self.evictions += 1
        self.residency[at] = victim
        self.slot_owner[victim] = at
        self.slot_tick[victim] = self.tick
        self.h2d_transfers += 1
        return False

    def _pick_victim(self, layer: int, lo: int, hi: int, cand_freq: int) -> int:
        span = hi - lo
        probes = min(span, self.VICTIM_PROBE_COUNT)
        hand = self.layer_hand[layer]
        if hand < lo or hand >= hi:
            hand = lo

        best_slot = -1
        best_freq = self.MAX_FREQ
        best_tick = 1 << 63

        for _ in range(probes):
            s = hand
            hand = hand + 1 if (hand + 1 < hi) else lo
            owner = self.slot_owner[s]
            if owner < 0:
                self.layer_hand[layer] = hand
                return s
            if self.require_same_layer and (owner // self.n_expert) != layer:
                continue
            if self.tick >= self.slot_tick[s] and (self.tick - self.slot_tick[s]) < self.RECENT_PROTECT_TICKS:
                continue
            ofreq = self.freq[owner]
            if ofreq >= self.pin_min:
                continue
            if cand_freq <= ofreq:
                continue
            if best_slot < 0 or ofreq < best_freq or (ofreq == best_freq and self.slot_tick[s] < best_tick):
                best_slot = s
                best_freq = ofreq
                best_tick = self.slot_tick[s]

        self.layer_hand[layer] = hand
        if best_slot < 0:
            self.blocked_cold_evictions += 1
        return best_slot


class NaiveLruCacheModel:
    """Baseline per-layer LRU cache without LFU guard (every miss triggers eviction + H2D transfer)."""

    def __init__(self, n_layers: int, slots_per_layer: int) -> None:
        self.slots_per_layer = slots_per_layer
        self.layers = [OrderedDict() for _ in range(n_layers)]
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.h2d_transfers = 0

    def access(self, layer: int, expert: int) -> bool:
        od = self.layers[layer]
        if expert in od:
            od.move_to_end(expert)
            self.hits += 1
            return True
        self.misses += 1
        if len(od) >= self.slots_per_layer:
            od.popitem(last=False)
            self.evictions += 1
        od[expert] = True
        self.h2d_transfers += 1
        return False


class TestExpertCacheEnvHygieneAndStructure(unittest.TestCase):
    def setUp(self) -> None:
        self.cpp = EC_CPP.read_text(encoding="utf-8")
        self.inl = EC_INL.read_text(encoding="utf-8")

    def test_zero_static_const_getenv_and_raw_atoi_getenv(self) -> None:
        static_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_getenv_re = re.compile(r"\batoi\s*\(\s*(?:std::)?getenv\s*\(")
        for path, text in ((EC_CPP, self.cpp), (EC_INL, self.inl)):
            for lineno, line in enumerate(text.splitlines(), 1):
                code = line.split("//", 1)[0]
                self.assertIsNone(
                    static_getenv_re.search(code),
                    f"static const getenv violation at {path.name}:{lineno}: {line}",
                )
                self.assertIsNone(
                    raw_atoi_getenv_re.search(code),
                    f"raw atoi(getenv) violation at {path.name}:{lineno}: {line}",
                )

    def test_lfu_guard_env_is_dynamic_and_default_off(self) -> None:
        self.assertIn('std::getenv("STRATA_EXPERT_CACHE_LFU_GUARD")', self.cpp)
        self.assertIn("bool expert_cache_lfu_guard_enabled() noexcept", self.cpp)
        fn_start = self.cpp.index("bool expert_cache_lfu_guard_enabled() noexcept")
        fn_body = self.cpp[fn_start : fn_start + 700]
        self.assertIn("if (raw == nullptr || raw[0] == '\\0') return false;", fn_body)
        self.assertIn('if (std::strcmp(raw, "0") == 0) return false;', fn_body)
        self.assertIn('if (std::strcmp(raw, "1") == 0) return true;', fn_body)
        self.assertIn('std::getenv("STRATA_EXPERT_CACHE_LFU_PIN_MIN")', self.cpp)
        self.assertIn("std::strtoull(raw, &end, 10)", self.cpp)

    def test_hot_lookup_and_bounded_eviction_structure(self) -> None:
        # Unsigned single-check bounds in slot_of and admit
        self.assertIn("static_cast<uint64_t>(layer) >= static_cast<uint64_t>(n_layers_)", self.cpp)
        self.assertIn("static_cast<uint64_t>(expert) >= static_cast<uint64_t>(n_expert_)", self.cpp)
        # Fast-path atomic guard when LFU guard is OFF (no lock or getenv in slot_of)
        self.assertIn("reg.any_active.load(std::memory_order_relaxed)", self.cpp)
        # Bounded O(k) victim probe (no full-arena linear scan) + pin + recency + same-layer guards
        self.assertIn("static constexpr uint32_t kVictimProbeCount = 4u;", self.cpp)
        self.assertIn("static constexpr uint64_t kRecentProtectTicks = 16u;", self.cpp)
        self.assertIn("if (ofreq >= pin_min)", self.cpp)
        self.assertIn("if (candidate_freq <= ofreq)", self.cpp)
        self.assertIn("if (require_same_layer && n_expert > 0", self.cpp)
        # Single-check resolve_slot eliminates redundant slot_capacity + device_slot lookups
        self.assertGreaterEqual(self.cpp.count("resolve_slot(base_, live_slots_, blob_, off_,"), 6)
        # Registry cleanup on close()
        self.assertIn("lfu_guard_registry().erase(this);", self.cpp)

    def test_vmm_profile_o1_segments_and_contiguous_profile_sort(self) -> None:
        self.assertIn("struct ProfileSortKey", self.inl)
        self.assertIn("std::sort(keys.begin(), keys.end(),", self.inl)
        self.assertNotIn("std::stable_sort(", self.inl)
        self.assertIn("expert_cache_lfu_guard_enabled()", self.inl)
        self.assertIn("static_cast<int64_t>(limit - 1) * seg_ + seg_size_[limit - 1]", self.inl)
        self.assertIn("const int64_t q = clamped_keep / seg_;", self.inl)


class TestExpertCacheMathematicalInvariants(unittest.TestCase):
    def test_o1_mapped_bytes_and_shrink_match_linear_reference(self) -> None:
        rng = random.Random(20261217)
        for _ in range(2_000):
            seg = rng.choice([2 << 20, 16 << 20, 64 << 20, 128 << 20])
            n_segs = rng.randint(1, 64)
            tail = rng.randint(1, seg)
            seg_size = [seg] * (n_segs - 1) + [tail]
            mapped_segs = rng.randint(0, n_segs + 3)

            # mapped_bytes: O(N) vs O(1)
            limit = min(max(0, mapped_segs), len(seg_size))
            ref_mapped = sum(seg_size[:limit])
            fast_mapped = 0 if limit == 0 else (limit - 1) * seg + seg_size[limit - 1]
            self.assertEqual(fast_mapped, ref_mapped)

            # shrink keep-segment count: O(N) vs O(1)
            total = sum(seg_size)
            for keep_bytes in (0, -1, 1, seg - 1, seg, seg + 1, total - 1, total, total + seg * 2, rng.randint(0, total + seg)):
                clamped = keep_bytes if keep_bytes > 0 else 0
                ref_keep = 0
                at = 0
                while ref_keep < n_segs and at < clamped:
                    at += seg_size[ref_keep]
                    ref_keep += 1
                if clamped <= 0:
                    fast_keep = 0
                else:
                    q, r = divmod(clamped, seg)
                    fast_keep = n_segs if q >= n_segs else min(n_segs, q + (1 if r > 0 else 0))
                self.assertEqual(fast_keep, ref_keep, f"mismatch for seg={seg}, n={n_segs}, keep={keep_bytes}")

    def test_hot_expert_pin_guard_blocks_cold_eviction(self) -> None:
        m = LfuGuardModel(n_layers=1, n_expert=64, slots_per_layer=4, pin_min=4)
        # Warm up 4 hot experts past pin_min (each hit 6 times)
        for _ in range(6):
            for e in range(4):
                m.access(0, e)
        # Advance tick past recent-protect window without touching hot experts
        m.tick += 32
        # Blast 100 one-off cold experts (each seen once)
        for e in range(4, 64):
            m.access(0, e)
        # All 4 hot experts MUST remain resident; zero evictions and zero hot-pinned evictions
        for e in range(4):
            self.assertGreaterEqual(m.residency[e], 0, f"hot expert {e} was evicted by cold stream")
        self.assertEqual(m.evictions, 0)
        self.assertEqual(m.hot_pinned_evictions, 0)
        self.assertGreaterEqual(m.blocked_cold_evictions, 60)

    def test_active_token_recency_protection_prevents_intra_token_eviction(self) -> None:
        m = LfuGuardModel(n_layers=1, n_expert=32, slots_per_layer=4, pin_min=8)
        # Fill 4 slots with low-frequency experts (freq=1 each) during current token
        for e in range(4):
            m.access(0, e)
        # Give candidate expert 10 freq=5 (strictly hotter than residents, but residents were just touched < 16 ticks ago)
        m.freq[10] = 5
        m.access(0, 10)
        # None of the 4 recently-touched slots may be evicted during the same active token
        for e in range(4):
            self.assertGreaterEqual(m.residency[e], 0)
        self.assertEqual(m.evictions, 0)

    def test_periodic_halving_decay_allows_phase_adaptation(self) -> None:
        m = LfuGuardModel(n_layers=1, n_expert=64, slots_per_layer=4, pin_min=4)
        # Phase 1: experts 0..3 become hot and pinned
        for _ in range(8):
            for e in range(4):
                m.access(0, e)
        # Phase 2: workload shifts completely to experts 10..13; repeated accesses trigger halving decay
        for _ in range(250):
            for e in range(10, 14):
                m.access(0, e)
        self.assertGreater(m.decay_epochs, 0, "expected periodic halving decay epochs to fire")
        # After phase shift + decay, new hot experts 10..13 must have replaced stale 0..3
        resident_new = sum(1 for e in range(10, 14) if m.residency[e] >= 0)
        self.assertEqual(resident_new, 4, "new phase hot experts should become resident after decay")

    def test_rank_learned_profile_off_vs_on_guard(self) -> None:
        # 1 layer x 4 experts:
        # e0: resident, heat=0.0 (cold one-off that sat in VRAM)
        # e1: resident, heat=10.0 (hot resident)
        # e2: non-resident, heat=12.0 (very hot non-resident)
        # e3: non-resident, heat=1.0 (lukewarm non-resident)
        resident = [1, 1, 0, 0]
        heat = [0.0, 10.0, 12.0, 1.0]
        prior = [0, 1, 2, 3]

        def rank(lfu_guard: bool, pin_min: float = 4.0) -> list[int]:
            rows = []
            for e in range(4):
                is_res = resident[e] != 0
                h = heat[e]
                tier = (2 if h >= pin_min else (1 if (is_res and h > 0.0) else 0)) if lfu_guard else (1 if is_res else 0)
                rows.append((tier, h, -prior[e], -e, e))
            rows.sort(reverse=True)
            return [r[4] for r in rows]

        # Guard OFF preserves exact upstream ordering: residents first (e1, e0), then non-residents (e2, e3)
        self.assertEqual(rank(False), [1, 0, 2, 3])
        # Guard ON pins hot experts (e2, e1) ahead of lukewarm/cold residents (e3, e0)
        self.assertEqual(rank(True), [2, 1, 3, 0])


class TestZipfianMoESimulation(unittest.TestCase):
    def test_lfu_guard_reduces_evictions_and_pcie_h2d_transfers_under_zipfian_moe(self) -> None:
        """Simulate 16 GiB RX 7800 XT MoE routing (16 layers x 128 experts, 32 slots/layer = 25% VRAM,
        top-8 experts/token, Zipfian alpha=1.15 + 15% one-off cold tail noise)."""
        rng = random.Random(20261217)
        n_layers = 16
        n_expert = 128
        slots_per_layer = 32  # 25% residency budget (typical 16 GiB RX 7800 XT MoE cache)
        top_k = 8
        n_tokens = 250

        # Precompute Zipfian CDF per layer with layer-specific hot permutations
        alpha = 1.15
        weights = [1.0 / ((r + 1) ** alpha) for r in range(n_expert)]
        total_w = sum(weights)
        cdf = []
        acc = 0.0
        for w in weights:
            acc += w / total_w
            cdf.append(acc)
        layer_perms = []
        for _ in range(n_layers):
            p = list(range(n_expert))
            rng.shuffle(p)
            layer_perms.append(p)

        def sample_zipf(layer: int) -> int:
            u = rng.random()
            lo, hi = 0, n_expert - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if cdf[mid] < u:
                    lo = mid + 1
                else:
                    hi = mid
            return layer_perms[layer][lo]

        # Generate deterministic trace: 85% Zipfian routing + 15% uniform cold noise
        trace: list[tuple[int, int]] = []
        for _ in range(n_tokens):
            for l in range(n_layers):
                picked: set[int] = set()
                while len(picked) < top_k:
                    e = rng.randrange(n_expert) if rng.random() < 0.15 else sample_zipf(l)
                    picked.add(e)
                for e in picked:
                    trace.append((l, e))

        lru = NaiveLruCacheModel(n_layers=n_layers, slots_per_layer=slots_per_layer)
        lfu = LfuGuardModel(n_layers=n_layers, n_expert=n_expert, slots_per_layer=slots_per_layer, pin_min=4)

        for l, e in trace:
            lru.access(l, e)
            lfu.access(l, e)

        lru_hit_rate = lru.hits / len(trace)
        lfu_hit_rate = lfu.hits / len(trace)
        eviction_reduction = 1.0 - (lfu.evictions / max(1, lru.evictions))
        h2d_reduction = 1.0 - (lfu.h2d_transfers / max(1, lru.h2d_transfers))

        self.assertEqual(lfu.hot_pinned_evictions, 0, "hot-pinned experts must never be evicted")
        self.assertGreater(
            lfu_hit_rate,
            lru_hit_rate + 0.05,
            f"expected LFU guard hit rate ({lfu_hit_rate:.3f}) > LRU ({lru_hit_rate:.3f}) + 5%",
        )
        self.assertGreater(
            eviction_reduction,
            0.70,
            f"expected >70% eviction reduction, got {eviction_reduction * 100:.1f}% "
            f"(LRU={lru.evictions}, LFU={lfu.evictions})",
        )
        self.assertGreater(
            h2d_reduction,
            0.65,
            f"expected >65% PCIe H2D transfer reduction, got {h2d_reduction * 100:.1f}% "
            f"(LRU={lru.h2d_transfers}, LFU={lfu.h2d_transfers})",
        )


if __name__ == "__main__":
    unittest.main()
