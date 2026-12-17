#!/usr/bin/env python3
"""Invariants for Peer Experts, Remote Experts & VMM Profile (R57 Stream 8).

Covers model-agnostic and quantization-agnostic optimizations in:
  - engine/src/core/peer_experts.cpp
  - engine/src/core/remote_experts.cpp
  - engine/src/core/expert_cache_vmm_profile.inl

Verifies:
  1. Env hygiene: zero `static ... getenv`, zero raw `atoi`/`std::atoi`, zero hot-loop `getenv`.
  2. O(N^2) -> O(N) generation-stamped grouping in PeerExperts::launch and RemoteExperts::begin.
  3. Zero-byte transfer guards, partial_sort, early-return fast paths, and redundant sync/query elimination.
  4. Unified VMM helpers (`vmm_query_device`, `seg_va`) and guarded `cudaDeviceSynchronize`.
  5. Bit-exact equivalence between O(N) generation-stamped grouping and O(N^2) reference scan.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEER_CPP = ROOT / "engine/src/core/peer_experts.cpp"
REMOTE_CPP = ROOT / "engine/src/core/remote_experts.cpp"
VMM_INL = ROOT / "engine/src/core/expert_cache_vmm_profile.inl"

TARGET_FILES: tuple[Path, ...] = (PEER_CPP, REMOTE_CPP, VMM_INL)

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_GETENV = re.compile(r"\bstatic\b[^\n;]*\bgetenv\s*\(")
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")


def _strip_comments(src: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def _read_stripped(path: Path) -> str:
    return _strip_comments(path.read_text(encoding="utf-8"))


def _extract_fn_body(code: str, sig_prefix: str) -> str:
    idx = code.find(sig_prefix)
    assert idx >= 0, f"Function not found: {sig_prefix}"
    brace = code.find("{", idx)
    assert brace >= 0
    depth = 0
    for i in range(brace, len(code)):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[brace : i + 1]
    raise AssertionError(f"Unbalanced braces for {sig_prefix}")


def _group_reference_o_n2(ids: list[int], kind: list[int], k: int, target_kind: int) -> tuple[list[int], list[int], list[int], list[int]]:
    n = len(ids)
    visited = [False] * n
    group_eids: list[int] = []
    starts: list[int] = []
    toks: list[int] = []
    out_rows: list[int] = []
    rows = 0
    for i in range(n):
        if kind[i] != target_kind or visited[i]:
            continue
        eid = ids[i]
        group_eids.append(eid)
        starts.append(rows)
        for j in range(i, n):
            if kind[j] == target_kind and ids[j] == eid:
                visited[j] = True
                toks.append(j // k)
                out_rows.append(j)
                rows += 1
    starts.append(rows)
    return group_eids, starts, toks, out_rows


def _group_fast_o_n(ids: list[int], kind: list[int], k: int, target_kind: int, n_expert: int) -> tuple[list[int], list[int], list[int], list[int]]:
    n = len(ids)
    seen_gen = [0] * n_expert
    eid_group = [-1] * n_expert
    gen = 1
    entry_group = [-1] * n
    group_eids: list[int] = []
    gcount: list[int] = []
    for i in range(n):
        if kind[i] != target_kind:
            continue
        eid = ids[i]
        if seen_gen[eid] == gen:
            g = eid_group[eid]
        else:
            g = len(group_eids)
            seen_gen[eid] = gen
            eid_group[eid] = g
            group_eids.append(eid)
            gcount.append(0)
        entry_group[i] = g
        gcount[g] += 1
    starts = [0] * (len(group_eids) + 1)
    gwrite = [0] * len(group_eids)
    rows = 0
    for g, c in enumerate(gcount):
        starts[g] = rows
        gwrite[g] = rows
        rows += c
    starts[len(group_eids)] = rows
    toks = [0] * rows
    out_rows = [0] * rows
    for i in range(n):
        g = entry_group[i]
        if g < 0:
            continue
        pos = gwrite[g]
        gwrite[g] = pos + 1
        toks[pos] = i // k
        out_rows[pos] = i
    return group_eids, starts, toks, out_rows


class TestPeerRemoteVmmInvariants(unittest.TestCase):
    def test_target_files_exist(self) -> None:
        for path in TARGET_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")

    def test_env_hygiene_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        for path in TARGET_FILES:
            code = _read_stripped(path)
            self.assertIsNone(_RE_STATIC_GETENV.search(code), f"Forbidden static getenv in {path.name}")
            self.assertIsNone(_RE_RAW_ATOI.search(code), f"Forbidden raw atoi() in {path.name}")

    def test_zero_hot_loop_getenv(self) -> None:
        peer_code = _read_stripped(PEER_CPP)
        launch_body = _extract_fn_body(peer_code, "bool PeerExperts::launch(")
        self.assertNotIn("getenv", launch_body)

        remote_code = _read_stripped(REMOTE_CPP)
        begin_body = _extract_fn_body(remote_code, "bool RemoteExperts::begin(")
        finish_body = _extract_fn_body(remote_code, "bool RemoteExperts::finish(")
        self.assertNotIn("getenv", begin_body)
        self.assertNotIn("getenv", finish_body)

    def test_peer_experts_invariants(self) -> None:
        code = _read_stripped(PEER_CPP)
        self.assertIn("std::strtol(v, &end, 10)", code)
        self.assertIn("bool switched = false;", code)
        self.assertIn("if (switched) cudaSetDevice(prev);", code)
        self.assertIn("g_peer_direct_for_dev", code)
        self.assertIn("PeerGroupScratch", code)
        self.assertNotIn("uint8_t visited[CAP];", code)
        self.assertGreaterEqual(code.count("std::partial_sort("), 3)
        self.assertIn("if (bb > 0 && !ck(cudaMemcpyAsync(", code)

    def test_remote_experts_invariants(self) -> None:
        code = _read_stripped(REMOTE_CPP)
        self.assertIn("kRx7800XtSafeHipCapBytes", code)
        self.assertIn("std::strtol(v, &end, 10)", code)
        self.assertIn("g_remote_spin_for_dev", code)
        self.assertIn("RemoteGroupScratch", code)
        self.assertIn("const int32_t* layer_primary_res =", code)
        self.assertNotIn("if (group_id_[g] == e)", code)
        self.assertIn("if (bytes > 0)", code)
        self.assertIn("if (!any_helper) return fallback_.copy_blobs(layers, experts, dst, n);", code)

    def test_vmm_profile_invariants(self) -> None:
        code = _read_stripped(VMM_INL)
        self.assertIn("bool vmm_query_device(int& dev)", code)
        self.assertIn("CUdeviceptr seg_va(CUdeviceptr va, size_t idx, int64_t seg_bytes)", code)
        self.assertIn("segs_.reserve(n_segs);", code)
        self.assertIn("seg_size_.reserve(n_segs);", code)
        self.assertIn("if (base_ != nullptr && mapped_segs_ > 0) cudaDeviceSynchronize();", code)
        self.assertIn("if (mapped_segs_ >= (int64_t) segs_.size() || want_bytes <= at ||", code)

    def test_o_n_grouping_bit_exact_vs_o_n2(self) -> None:
        cases = [
            ([], [], 4, 8),
            ([3, 1, 3, 5, 1, 3, 2, 0], [0, 2, 2, 1, 2, 2, 2, 0], 4, 8),
            ([7, 7, 7, 7, 0, 0, 7, 0], [2, 2, 2, 2, 2, 2, 2, 2], 2, 16),
            ([1, 2, 3, 4], [0, 1, 0, 1], 2, 8),
        ]
        for ids, kind, k, n_expert in cases:
            self.assertEqual(
                _group_fast_o_n(ids, kind, k, 2, n_expert),
                _group_reference_o_n2(ids, kind, k, 2),
            )


if __name__ == "__main__":
    unittest.main()
