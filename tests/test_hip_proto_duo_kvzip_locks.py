#!/usr/bin/env python3
"""Unit tests for the hardware-free HIP/C++20 DuoAttention + KVzip + LOCKS prototype (gfx1101)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_HEADER = (
    REPO_ROOT / "tools" / "patches" / "qwen4_specific_prototypes" / "duo_kvzip_locks_gfx1101.cuh"
)


def _load_auditor():
    for path in (
        REPO_ROOT / "tools" / "audit_rdna3_roofline.py",
        Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py"),
    ):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("audit_rdna3_roofline", path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("audit_rdna3_roofline.py not found")


def _exec_temp_root() -> str | None:
    if os.name == "posix" and Path("/var/tmp").is_dir() and os.access("/var/tmp", os.W_OK):
        return "/var/tmp"
    return None


CPP_DEFAULT_OFF = r"""
#include "duo_kvzip_locks_gfx1101.cuh"
static_assert(STRATA_RX7800XT_DUO_KVZIP_LOCKS == 0, "Opt-in macro must default to 0");
int main() { return 0; }
"""

CPP_HOST_DRIVER = r"""
#include "duo_kvzip_locks_gfx1101.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

using namespace strata::hip_proto::duo_kvzip_locks;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "FAIL[" << __LINE__ << "]: " << (msg) << "\n";       \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int test_duo_attention_streaming_vram_and_bw_savings() {
    // 10 QSA layers x 4 KV heads = 40 KV heads; 50% Retrieval, 50% Streaming.
    std::vector<DuoHeadPolicy> policies;
    for (uint32_t layer = 0; layer < kQsaLayers; ++layer) {
        for (uint32_t h = 0; h < 4U; ++h) {
            const float alpha = (h < 2U) ? 0.85f : 0.15f;
            const auto pol = classify_duo_head(layer, h, alpha);
            if (h < 2U) {
                CHECK(pol.is_retrieval(), "High-alpha head must be Retrieval");
                CHECK(pol.active_token_budget() == kRetrievalTopKTokens, "Retrieval top-2048");
                CHECK(pol.cold_kv_fetch_tokens() == kRetrievalTopKTokens, "Retrieval cold fetch");
            } else {
                CHECK(pol.is_streaming(), "Low-alpha head must be Streaming");
                CHECK(pol.active_token_budget() == kStreamingTotalTokens, "Streaming 128+1024");
                CHECK(pol.cold_kv_fetch_tokens() == 0U, "Streaming must have zero cold KV traffic");
            }
            policies.push_back(pol);
        }
    }

    const auto stats = compute_duo_vram_bw_savings(policies, kContextTokens512K);
    CHECK(stats.total_heads == 40U, "40 KV heads total");
    CHECK(stats.retrieval_heads == 20U && stats.streaming_heads == 20U, "20/20 split");
    CHECK(stats.streaming_cold_bw_bytes == 0ULL, "Streaming cold BW strictly zero");
    CHECK(stats.vram_savings_ratio > 0.49, "50% Streaming heads save ~50% VRAM at 512K");
    CHECK(std::fabs(stats.cold_bw_savings_ratio - 0.50) < 1e-6, "50% cold BW savings");

    // Verify StreamingHeadRing invariant: sink [0..127] pinned + recent 1024 ring
    StreamingHeadRing ring;
    for (uint32_t tok = 0; tok < 5000U; ++tok) {
        ring.push_token(tok);
    }
    CHECK(ring.live_tokens() == kStreamingTotalTokens, "Constant 1152 tokens in Streaming ring");
    CHECK(ring.cold_kv_bytes == 0ULL, "Zero cold KV bytes in Streaming ring");
    CHECK(ring.evicted_tokens == 5000ULL - kStreamingTotalTokens, "Exact eviction count");
    for (uint32_t s = 0; s < kStreamingSinkTokens; ++s) {
        CHECK(ring.contains(s), "All 128 sink tokens preserved");
    }
    for (uint32_t r = 5000U - kStreamingRecentTokens; r < 5000U; ++r) {
        CHECK(ring.contains(r), "All 1024 recent tokens preserved");
    }
    CHECK(!ring.contains(500U), "Middle token evicted from Streaming ring");

    std::cout << "DUO_VRAM_SAVINGS=" << stats.vram_savings_ratio
              << " DUO_COLD_BW_SAVINGS=" << stats.cold_bw_savings_ratio << "\n";
    return 0;
}

int test_locks_upper_bound_admissibility_and_needle_preservation() {
    constexpr uint32_t kNumPages = 512U;
    constexpr uint32_t kTopKPages = 32U;
    constexpr uint32_t kNeedleCount = 8U;

    std::mt19937 rng(20261209U);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    float q[kKeyDim];
    for (uint32_t d = 0; d < kKeyDim; ++d) {
        q[d] = dist(rng);
    }

    // Plant 8 single-token needle pages deep in the context (15 background tokens + 1 needle token)
    // and 32 topic-relevant pages so the K-th centroid threshold is positive while
    // locally-coherent background pages are safely pruned by LOCKS.
    std::unordered_set<uint32_t> needle_pages = {61U, 127U, 193U, 251U, 317U, 389U, 443U, 499U};
    CHECK(needle_pages.size() == kNeedleCount, "8 needle pages");

    std::vector<LocksPageSummary> summaries(kNumPages);
    std::vector<float> all_keys(kNumPages * kPageTokens * kKeyDim);
    std::vector<std::pair<float, uint32_t>> exact_page_max(kNumPages);

    for (uint32_t p = 0; p < kNumPages; ++p) {
        float* pk = all_keys.data() + p * kPageTokens * kKeyDim;
        const bool is_needle = needle_pages.count(p) > 0U;
        const bool is_topic_relevant = (!is_needle) && (p >= 16U && p < 48U);

        // Page-local base key (models low-rank / locally coherent keys within a 16-token page)
        float page_base[kKeyDim];
        const float base_align = is_topic_relevant ? 0.65f : -0.25f;
        for (uint32_t d = 0; d < kKeyDim; ++d) {
            page_base[d] = base_align * q[d] + 0.20f * dist(rng);
        }

        float page_max_logit = -1e30f;
        for (uint32_t t = 0; t < kPageTokens; ++t) {
            float* kt = pk + t * kKeyDim;
            float dot = 0.0f;
            for (uint32_t d = 0; d < kKeyDim; ++d) {
                if (is_needle && t == 7U) {
                    // Sharp single-token needle buried inside a background page:
                    // page centroid stays low, so ONLY the LOCKS min/max bounding box catches it!
                    kt[d] = 1.65f * q[d] + 0.05f * dist(rng);
                } else {
                    kt[d] = page_base[d] + 0.06f * dist(rng);
                }
                dot += q[d] * kt[d];
            }
            page_max_logit = std::max(page_max_logit, dot);
        }

        build_locks_page_summary(pk, p, kPageTokens, summaries[p], p < kStreamingSinkPages);
        exact_page_max[p] = {page_max_logit, p};

        // Verify pointwise admissibility: centroid_lb <= exact_max <= upper_bound
        const float ub = locks_page_upper_bound(q, summaries[p]);
        const float lb = locks_page_centroid_lower_bound(q, summaries[p]);
        CHECK(ub >= page_max_logit, "LOCKS upper bound must dominate exact page max logit");
        CHECK(lb <= page_max_logit + 1e-4f, "LOCKS centroid lower bound must not exceed exact max");
    }

    // Ground-truth top-K pages by exact max logit
    std::sort(exact_page_max.begin(), exact_page_max.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::unordered_set<uint32_t> true_topk;
    for (uint32_t i = 0; i < kTopKPages; ++i) {
        true_topk.insert(exact_page_max[i].second);
    }
    for (uint32_t np : needle_pages) {
        CHECK(true_topk.count(np) == 1U, "Planted needle must be in true top-K");
    }

    // Run LOCKS admissible pruning
    const auto pruned = locks_prune_pages_admissible(q, summaries.data(), kNumPages, kTopKPages);
    std::unordered_set<uint32_t> survivors(pruned.surviving_page_indices.begin(),
                                           pruned.surviving_page_indices.end());

    // Zero false negatives: EVERY true top-K page (including all needles) must survive!
    for (uint32_t tp : true_topk) {
        CHECK(survivors.count(tp) == 1U, "LOCKS pruned a true top-K page (admissibility violated)");
    }
    for (uint32_t np : needle_pages) {
        CHECK(survivors.count(np) == 1U, "LOCKS pruned a needle page");
    }
    CHECK(pruned.pruned_count >= 400U, "LOCKS must prune the majority of non-competitive pages");

    std::cout << "LOCKS_PRUNED=" << pruned.pruned_count << "/" << kNumPages
              << " TRUE_TOPK_RECALL=1.0\n";
    return 0;
}

int test_kvzip_query_agnostic_sink_and_needle_recall() {
    constexpr uint32_t kNumPages = 256U;
    constexpr uint32_t kBudgetPages = 64U;  // 4x KVzip compression (25% retained)
    std::unordered_set<uint32_t> needle_pages = {29U, 73U, 111U, 149U, 181U, 211U, 239U, 250U};

    std::vector<LocksPageSummary> pages(kNumPages);
    std::vector<KvzipPageMetrics> metrics(kNumPages);

    std::mt19937 rng(20261209U);
    std::uniform_real_distribution<float> bg_attn(0.01f, 0.12f);
    std::uniform_real_distribution<float> bg_vnorm(0.40f, 1.10f);
    std::uniform_real_distribution<float> bg_dist(0.05f, 0.25f);

    for (uint32_t p = 0; p < kNumPages; ++p) {
        pages[p] = LocksPageSummary{};
        pages[p].page_id = p;
        pages[p].token_count = kPageTokens;
        pages[p].flags = kPageFlagValid;

        const bool is_sink = (p < kStreamingSinkPages);
        const bool is_needle = needle_pages.count(p) > 0U;
        if (is_sink) pages[p].flags |= kPageFlagSink;
        if (is_needle) pages[p].flags |= kPageFlagNeedle;

        metrics[p] = KvzipPageMetrics{
            is_needle ? 0.92f : bg_attn(rng),
            is_needle ? 1.85f : bg_attn(rng) * 1.2f,
            is_needle ? 3.20f : bg_vnorm(rng),
            is_needle ? 1.60f : bg_dist(rng),
            p,
            is_sink,
        };
    }

    const auto ev = kvzip_evict_pages(pages, metrics, kBudgetPages);
    CHECK(ev.retained_page_ids.size() == kBudgetPages, "Exact 4x KVzip budget");
    CHECK(ev.sinks_retained == kStreamingSinkPages && ev.total_sinks == kStreamingSinkPages,
          "100% sink preservation");

    std::unordered_set<uint32_t> retained(ev.retained_page_ids.begin(), ev.retained_page_ids.end());
    for (uint32_t s = 0; s < kStreamingSinkPages; ++s) {
        CHECK(retained.count(s) == 1U, "Sink page missing after KVzip eviction");
    }
    uint32_t needle_hits = 0;
    for (uint32_t np : needle_pages) {
        if (retained.count(np) == 1U) ++needle_hits;
    }
    const double needle_recall = static_cast<double>(needle_hits) / static_cast<double>(needle_pages.size());
    std::cout << "KVZIP_SINK_RECALL=1.0 KVZIP_NEEDLE_RECALL=" << needle_recall << "\n";
    CHECK(needle_recall == 1.0, "KVzip needle recall must equal 100%");
    return 0;
}

int main() {
    if (test_duo_attention_streaming_vram_and_bw_savings() ||
        test_locks_upper_bound_admissibility_and_needle_preservation() ||
        test_kvzip_query_agnostic_sink_and_needle_recall()) {
        return 1;
    }
    std::cout << "ALL_CPP20_CHECKS_PASS\n";
    return 0;
}
"""


class TestHipProtoDuoKvzipLocks(unittest.TestCase):
    def test_rdna3_roofline_static_audit_zero_p0_p1_p2(self) -> None:
        self.assertTrue(PROTO_HEADER.is_file(), f"Missing header: {PROTO_HEADER}")
        report = _load_auditor().audit_paths([PROTO_HEADER])
        self.assertEqual(report["files_scanned"], 1)
        findings = [
            f for f in report["findings"] if f["severity"] in ("P0", "P1", "P2")
        ]
        self.assertEqual(
            len(findings),
            0,
            f"Expected 0 P0/P1/P2 findings, got: {findings}",
        )

    def test_opt_in_default_off_and_cpp20_host_verification(self) -> None:
        inc = str(PROTO_HEADER.parent)
        with tempfile.TemporaryDirectory(
            prefix="hip_proto_duo_kvzip_locks_", dir=_exec_temp_root()
        ) as tmp:
            tmp_dir = Path(tmp)

            probe_cpp = tmp_dir / "probe.cpp"
            probe_bin = tmp_dir / "probe"
            probe_cpp.write_text(CPP_DEFAULT_OFF, encoding="utf-8")
            r0 = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-I",
                    inc,
                    str(probe_cpp),
                    "-o",
                    str(probe_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r0.returncode, 0, f"Default-OFF compile failed:\n{r0.stderr}")
            self.assertEqual(r0.stderr.strip(), "", f"Default-OFF warnings:\n{r0.stderr}")

            drv_cpp = tmp_dir / "host_test.cpp"
            drv_bin = tmp_dir / "host_test"
            drv_cpp.write_text(CPP_HOST_DRIVER, encoding="utf-8")
            rc = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-DSTRATA_RX7800XT_DUO_KVZIP_LOCKS=1",
                    "-I",
                    inc,
                    str(drv_cpp),
                    "-o",
                    str(drv_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rc.returncode, 0, f"Host test compile failed:\n{rc.stderr}")
            self.assertEqual(rc.stderr.strip(), "", f"Host test warnings:\n{rc.stderr}")

            rr = subprocess.run([str(drv_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(
                rr.returncode, 0, f"Host test failed:\n{rr.stdout}\n{rr.stderr}"
            )
            self.assertIn("TRUE_TOPK_RECALL=1.0", rr.stdout)
            self.assertIn("KVZIP_NEEDLE_RECALL=1", rr.stdout)
            self.assertIn("ALL_CPP20_CHECKS_PASS", rr.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
