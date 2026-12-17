#!/usr/bin/env python3
"""Invariants for Engine Expert Source Adapter, GGUF Stage & Pin Complement (R55 Stream 10).

Covers model-agnostic and quant-agnostic optimizations in:
  - engine/src/core/expert_source_adapter.inl
  - engine/src/core/expert_source_gguf_stage.inl
  - engine/src/core/expert_source_pin_complement.inl

Verifies:
  1. Env hygiene: zero `static const ... getenv`, zero raw `atoi`/`std::atoi`,
     and zero static-latched env caches in adapter and pin-complement helpers.
  2. Adapter O(1) OOR grouping, incremental top-4 next-layer prefetch selection,
     hoisted usage sorting, sparse `job_of` clearing, and zero-byte guards.
  3. GGUF stage zero-byte copy guards, hoisted decode/gate checks, overflow-safe
     victim scan, stack-buffer cgroup v2 parsing, and conditional timing.
  4. Pin-complement 0-SSD safety (`STRATA_STRICT_ZERO_SSD`), division-free
     `trim_to_expert_boundary`, empty-complement worker skip, and zero-byte guards.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_INL = ROOT / "engine/src/core/expert_source_adapter.inl"
GGUF_STAGE_INL = ROOT / "engine/src/core/expert_source_gguf_stage.inl"
PIN_COMPLEMENT_INL = ROOT / "engine/src/core/expert_source_pin_complement.inl"

TARGET_FILES: tuple[Path, ...] = (
    ADAPTER_INL,
    GGUF_STAGE_INL,
    PIN_COMPLEMENT_INL,
)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_CONST_GETENV = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _read_stripped(path: Path) -> str:
    return _strip_comments(path.read_text(encoding="utf-8"))


def _reference_group_ids(ids: list[int], n_expert: int) -> tuple[list[int], list[list[int]]]:
    """Reference grouping of routed expert IDs (including -1 and other OOR IDs)."""
    distinct: list[int] = []
    groups: list[list[int]] = []
    first_for: dict[int, int] = {}
    for i, e in enumerate(ids):
        if e not in first_for:
            first_for[e] = len(distinct)
            distinct.append(i)
            groups.append([i])
        else:
            groups[first_for[e]].append(i)
    return distinct, groups


def _fast_group_ids(ids: list[int], n_expert: int) -> tuple[list[int], list[list[int]]]:
    """Model of the O(1) valid + O(1) -1 + compact OOR grouping in expert_source_adapter.inl."""
    first_by_expert = [-1] * n_expert
    next_same = [-1] * len(ids)
    tail_same = [-1] * len(ids)
    distinct: list[int] = []
    oor_neg1_first = -1
    oor_vals: list[int] = []
    oor_firsts: list[int] = []
    for i, e in enumerate(ids):
        if 0 <= e < n_expert:
            prev = first_by_expert[e]
            if prev < 0:
                first_by_expert[e] = i
                tail_same[i] = i
                distinct.append(i)
            else:
                next_same[tail_same[prev]] = i
                tail_same[prev] = i
        elif e == -1:
            if oor_neg1_first < 0:
                oor_neg1_first = i
                tail_same[i] = i
                distinct.append(i)
            else:
                next_same[tail_same[oor_neg1_first]] = i
                tail_same[oor_neg1_first] = i
        else:
            prev = -1
            for o, val in enumerate(oor_vals):
                if val == e:
                    prev = oor_firsts[o]
                    break
            if prev < 0:
                oor_vals.append(e)
                oor_firsts.append(i)
                tail_same[i] = i
                distinct.append(i)
            else:
                next_same[tail_same[prev]] = i
                tail_same[prev] = i

    groups: list[list[int]] = []
    for d0 in distinct:
        chain: list[int] = []
        cur = d0
        while cur >= 0:
            chain.append(cur)
            cur = next_same[cur]
        groups.append(chain)
    return distinct, groups


def _top4_reference(nl_res: list[int], nl_use: list[float] | None) -> list[int]:
    top_e = [-1, -1, -1, -1]
    top_u = [-1.0, -1.0, -1.0, -1.0]
    found = 0
    for e, res in enumerate(nl_res):
        if res >= 0:
            continue
        u = nl_use[e] if nl_use is not None else 0.0
        if found < 4:
            top_e[found] = e
            top_u[found] = u
            found += 1
            if nl_use is None and found == 4:
                break
        elif nl_use is not None:
            min_i = 0
            for j in range(1, 4):
                if top_u[j] < top_u[min_i]:
                    min_i = j
            if u > top_u[min_i]:
                top_e[min_i] = e
                top_u[min_i] = u
    return top_e[:found]


def _top4_incremental(nl_res: list[int], nl_use: list[float] | None) -> list[int]:
    top_e = [-1, -1, -1, -1]
    top_u = [-1.0, -1.0, -1.0, -1.0]
    found = 0
    min_i = 0
    min_u = -1.0
    for e, res in enumerate(nl_res):
        if res >= 0:
            continue
        u = nl_use[e] if nl_use is not None else 0.0
        if found < 4:
            top_e[found] = e
            top_u[found] = u
            if found == 0 or u < min_u:
                min_i = found
                min_u = u
            found += 1
            if nl_use is None and found == 4:
                break
        elif nl_use is not None and u > min_u:
            top_e[min_i] = e
            top_u[min_i] = u
            min_i = 0
            min_u = top_u[0]
            for j in range(1, 4):
                if top_u[j] < min_u:
                    min_i = j
                    min_u = top_u[j]
    return top_e[:found]


def _trim_boundary_reference(
    offsets: list[int], layer_blob_bytes: list[int], n_expert: int, total_bytes: int, limit: int, no_comp: int
) -> int:
    if limit >= total_bytes:
        return limit
    for i, off in enumerate(offsets):
        if off == no_comp:
            continue
        b = layer_blob_bytes[i // n_expert]
        if off < limit and off + b > limit:
            return off
    return limit


def _trim_boundary_no_div(
    offsets: list[int], layer_blob_bytes: list[int], n_expert: int, total_bytes: int, limit: int, no_comp: int
) -> int:
    if limit >= total_bytes:
        return limit
    n_layers = len(layer_blob_bytes)
    for l in range(n_layers):
        b = layer_blob_bytes[l]
        if b == 0:
            continue
        base = l * n_expert
        for e in range(n_expert):
            off = offsets[base + e]
            if off != no_comp and off < limit and off + b > limit:
                return off
    return limit


class TestExpertAdapterStagePinInvariants(unittest.TestCase):
    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self) -> None:
        for path in TARGET_FILES:
            src = _read_stripped(path)
            self.assertIsNone(
                _RE_STATIC_CONST_GETENV.search(src),
                f"{path.name}: found static const getenv",
            )
            self.assertIsNone(
                _RE_RAW_ATOI.search(src),
                f"{path.name}: found raw atoi/std::atoi",
            )

    def test_no_static_latched_env_caches(self) -> None:
        adapter_src = _read_stripped(ADAPTER_INL)
        self.assertNotIn("AdapterEnvCache", adapter_src)
        self.assertNotIn("adapter_env_cache", adapter_src)
        self.assertIn("parse_env_long(", adapter_src)

        pin_src = _read_stripped(PIN_COMPLEMENT_INL)
        header_ns = pin_src.split("bool FileExpertSource::pin_cache_complement", 1)[0]
        self.assertNotIn("static std::atomic", header_ns)
        self.assertIn("parse_env_long(", header_ns)

    def test_adapter_dead_array_and_oor_n2_removed(self) -> None:
        src = _read_stripped(ADAPTER_INL)
        self.assertNotIn("first_of[", src)
        self.assertNotIn("for (int64_t j = 0; j < i; ++j)", src)
        self.assertIn("oor_neg1_first", src)
        self.assertIn("oor_vals[kMaxWindowEntries]", src)

    def test_adapter_sparse_job_of_and_zero_byte_guards(self) -> None:
        src = _read_stripped(ADAPTER_INL)
        self.assertIn("job_experts[kMaxWindowEntries]", src)
        self.assertIn("n_job_experts", src)
        self.assertIn("d.parts_elems > 0", src)
        self.assertIn("layer_blob <= 0", src)
        self.assertIn("float mu[kMaxWindowEntries];", src)
        self.assertIn("float cu[64];", src)
        self.assertIn("float vic_u[64];", src)
        self.assertIn("float min_u = -1.0f;", src)

    def test_gguf_stage_zero_byte_hoist_and_cgroup_stack_buf(self) -> None:
        src = _read_stripped(GGUF_STAGE_INL)
        self.assertIn("if (sp[i].n == 0) continue;", src)
        self.assertIn("const bool allow_pread = io_pf_ && !(dec && !gate_open());", src)
        self.assertIn("if (per > 0) std::memcpy(", src)
        self.assertIn("if (nbytes > 0) std::memcpy(dst, b, nbytes);", src)
        self.assertIn("epoch_ >= ep[i] && epoch_ - ep[i] >= kStageAge", src)
        self.assertIn("parse_env_long(pin_env, parsed_pin)", src)
        self.assertIn("auto read_small_file =", src)
        self.assertIn("io_pf_ ? std::chrono::steady_clock::now()", src)

    def test_pin_complement_zero_ssd_and_optimizations(self) -> None:
        src = _read_stripped(PIN_COMPLEMENT_INL)
        self.assertIn("strict_zero_ssd_from_env()", src)
        self.assertIn("STRATA_STRICT_ZERO_SSD=1", src)
        self.assertNotIn("layer_blob_bytes_[i / (size_t) n_expert_]", src)
        self.assertIn("if (bytes > 0 || role_ptr_.empty()) {", src)
        self.assertIn("if (blob_bytes > 0) {", src)
        self.assertIn("if (!ahead.empty()) (void) advise_pairs(", src)
        self.assertIn("if (layer_bytes > 0 && !unmapped_", src)
        self.assertIn("if (layer_bytes > 0 && fd_ >= 0", src)

    def test_behavioral_oor_grouping_equivalence(self) -> None:
        cases = [
            (64, [0, 5, 0, -1, 5, -1, 63, -1]),
            (256, [-1, -1, -1, 10, 20, 10, -2, 300, -2, 300, 255, 0]),
            (512, [511, 0, -1, 512, -5, 511, -1, 512, -5, 1]),
            (1024, [1000, -1, 1000, 1023, -1, 2048, 0, 2048]),
        ]
        for n_expert, ids in cases:
            self.assertEqual(
                _fast_group_ids(ids, n_expert),
                _reference_group_ids(ids, n_expert),
            )

    def test_behavioral_top4_prefetch_equivalence(self) -> None:
        res_cases = [
            [-1, 0, -1, -1, 1, -1, -1, -1, 2, -1],
            [-1] * 128,
            [0, 1, 2, 3, -1, -1],
        ]
        for nl_res in res_cases:
            n = len(nl_res)
            self.assertEqual(_top4_incremental(nl_res, None), _top4_reference(nl_res, None))
            uses = [float((i * 37) % 19) * 0.5 for i in range(n)]
            self.assertEqual(_top4_incremental(nl_res, uses), _top4_reference(nl_res, uses))
            tie_uses = [1.0 if i % 3 == 0 else 2.0 for i in range(n)]
            self.assertEqual(_top4_incremental(nl_res, tie_uses), _top4_reference(nl_res, tie_uses))

    def test_behavioral_trim_boundary_equivalence(self) -> None:
        no_comp = (1 << 64) - 1
        layer_blobs = [1_000_000, 0, 1_500_000, 750_000]
        n_expert = 8
        offsets = [no_comp] * (len(layer_blobs) * n_expert)
        at = 0
        for l, b in enumerate(layer_blobs):
            for e in range(n_expert):
                if (l + e) % 2 == 0 and b > 0:
                    offsets[l * n_expert + e] = at
                    at += b
        total = at
        for limit in [0, 500_000, 1_000_000, 2_250_000, total - 1, total, total + 4096]:
            self.assertEqual(
                _trim_boundary_no_div(offsets, layer_blobs, n_expert, total, limit, no_comp),
                _trim_boundary_reference(offsets, layer_blobs, n_expert, total, limit, no_comp),
            )


if __name__ == "__main__":
    unittest.main()
