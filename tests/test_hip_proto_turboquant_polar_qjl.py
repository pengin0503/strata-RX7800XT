#!/usr/bin/env python3
"""Hardware-free static audit and C++20 host verification for TurboQuant (PolarQuant + 1-bit QJL, gfx1101)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
PROTO_CUH = TOOLS_DIR / "patches" / "hip_prototypes" / "turboquant_polar_qjl_gfx1101.cuh"

for candidate_tools in (TOOLS_DIR, Path("/tmp/strata_r31_stage/tools")):
    if (candidate_tools / "audit_rdna3_roofline.py").is_file():
        if str(candidate_tools) not in sys.path:
            sys.path.insert(0, str(candidate_tools))
        break

import audit_rdna3_roofline  # noqa: E402


HOST_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "turboquant_polar_qjl_gfx1101.cuh"

using namespace strata::turboquant_polar_qjl;
static_assert(STRATA_RX7800XT_TURBOQUANT_POLAR_QJL == 0, "Opt-in default must be OFF");
static_assert(sizeof(TurboQuantKVSlot) == 240, "Slot must be 240 bytes");
static_assert(alignof(TurboQuantKVSlot) == 16, "Slot must be 16-byte aligned");

static float dot_f32(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

static double cosine_f32(const float* a, const float* b, int n) {
    const double num = static_cast<double>(dot_f32(a, b, n));
    const double da = std::sqrt(static_cast<double>(dot_f32(a, a, n)));
    const double db = std::sqrt(static_cast<double>(dot_f32(b, b, n)));
    return (da > 0.0 && db > 0.0) ? (num / (da * db)) : 0.0;
}

static void ref_decode_attention(
    const float* q, const std::vector<float>& k, const std::vector<float>& v,
    int seq_len, float scale, std::vector<float>& out) {
    out.assign(kHeadDim, 0.0f);
    std::vector<float> logits(seq_len, 0.0f);
    float max_l = -1e30f;
    for (int s = 0; s < seq_len; ++s) {
        logits[s] = dot_f32(q, &k[s * kHeadDim], kHeadDim) * scale;
        if (logits[s] > max_l) max_l = logits[s];
    }
    float denom = 0.0f;
    for (int s = 0; s < seq_len; ++s) {
        const float p = std::exp(logits[s] - max_l);
        denom += p;
        for (int d = 0; d < kHeadDim; ++d) out[d] += p * v[s * kHeadDim + d];
    }
    for (int d = 0; d < kHeadDim; ++d) out[d] /= denom;
}

int main() {
    // 1. Verify v_perm_b32 LUT unpack and XOR-popcount primitives.
    bool primitives_ok = true;
    for (uint32_t b = 0; b < 8; b += 4) {
        const uint32_t sel = b | ((b + 1) << 8) | ((b + 2) << 16) | ((b + 3) << 24);
        if (unpack_q3_x4(sel) != pack_i8x4(kLut3Int8[b], kLut3Int8[b + 1], kLut3Int8[b + 2], kLut3Int8[b + 3])) {
            primitives_ok = false;
        }
    }
    if (host_v_perm_b32(0x80000001u, 0x80000002u, 0x0D0C0900u) != 0xFF00FF02u) primitives_ok = false;
    if (popc_u32(0xF0F0A5A5u ^ 0x0F0F5A5Au) != 32u) primitives_ok = false;
    if (popc_u32(0x12345678u ^ 0x12345678u) != 0u) primitives_ok = false;

    // Verify Wave32 DPP butterfly host reductions.
    float lanes[kWaveSize];
    float ref_sum = 0.0f, ref_max = -1e30f;
    for (int i = 0; i < kWaveSize; ++i) {
        lanes[i] = static_cast<float>(i - 10) * 0.25f;
        ref_sum += lanes[i];
        if (lanes[i] > ref_max) ref_max = lanes[i];
    }
    if (std::fabs(wave32_dpp_reduce_sum_host(lanes) - ref_sum) > 1e-5f) primitives_ok = false;
    if (std::fabs(wave32_dpp_reduce_max_host(lanes) - ref_max) > 1e-6f) primitives_ok = false;

    // 2. Unbiased inner-product estimation: QJL residual sketch reduces bias vs bare 3-bit PolarQuant.
    std::mt19937 rng(20261209u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int num_trials = 512;
    double sum_err_bare = 0.0, sum_err_qjl = 0.0;
    double sum_sq_bare = 0.0, sum_sq_qjl = 0.0;
    double sum_cos_k = 0.0, min_cos_k = 1.0;
    double sum_cos_v = 0.0, min_cos_v = 1.0;

    for (int t = 0; t < num_trials; ++t) {
        float k[kHeadDim], v[kHeadDim], q[kHeadDim], k_hat[kHeadDim], v_hat[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) {
            k[d] = dist(rng);
            v[d] = dist(rng);
            // Correlated query (attention match regime where bare MSE shrinkage bias appears).
            q[d] = 0.6f * k[d] + 0.8f * dist(rng);
        }
        TurboQuantKVSlot slot{};
        pack_slot(k, v, slot);
        unpack_slot(slot, k_hat, v_hat);

        PreparedQuery pq{};
        prepare_query(q, pq);

        const double true_ip = static_cast<double>(dot_f32(q, k, kHeadDim));
        const double bare_ip = static_cast<double>(dot_q_k_bare_3bit(pq.q_rot, slot));
        const double qjl_ip = static_cast<double>(dot_q_k_turboquant(pq, slot));

        const double eb = bare_ip - true_ip;
        const double eq = qjl_ip - true_ip;
        sum_err_bare += eb;
        sum_err_qjl += eq;
        sum_sq_bare += eb * eb;
        sum_sq_qjl += eq * eq;

        const double ck = cosine_f32(k, k_hat, kHeadDim);
        const double cv = cosine_f32(v, v_hat, kHeadDim);
        sum_cos_k += ck;
        sum_cos_v += cv;
        if (ck < min_cos_k) min_cos_k = ck;
        if (cv < min_cos_v) min_cos_v = cv;
    }

    const double bias_bare = sum_err_bare / static_cast<double>(num_trials);
    const double bias_qjl = sum_err_qjl / static_cast<double>(num_trials);
    const double rmse_bare = std::sqrt(sum_sq_bare / static_cast<double>(num_trials));
    const double rmse_qjl = std::sqrt(sum_sq_qjl / static_cast<double>(num_trials));
    const double mean_cos_k = sum_cos_k / static_cast<double>(num_trials);
    const double mean_cos_v = sum_cos_v / static_cast<double>(num_trials);

    // 3. End-to-end decode attention verification (seq_len=128).
    const int seq_len = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> q_dec(kHeadDim), k_seq(seq_len * kHeadDim), v_seq(seq_len * kHeadDim);
    for (float& x : q_dec) x = dist(rng);
    for (float& x : k_seq) x = dist(rng);
    for (float& x : v_seq) x = dist(rng);
    // Inject one strong attention target key.
    for (int d = 0; d < kHeadDim; ++d) k_seq[17 * kHeadDim + d] = 0.8f * q_dec[d] + 0.6f * dist(rng);

    std::vector<TurboQuantKVSlot> slots(seq_len);
    for (int s = 0; s < seq_len; ++s) {
        pack_slot(&k_seq[s * kHeadDim], &v_seq[s * kHeadDim], slots[s]);
    }
    std::vector<float> ref_out, tq_out(kHeadDim, 0.0f);
    ref_decode_attention(q_dec.data(), k_seq, v_seq, seq_len, scale, ref_out);
    turboquant_decode_attention_host(q_dec.data(), slots.data(), seq_len, scale, tq_out.data(), nullptr, true);
    const double attn_cos = cosine_f32(ref_out.data(), tq_out.data(), kHeadDim);

    // 4. 512K KV footprint vs FP16 (Qwen4-35B-A3B: 10 full-attn layers, 2 KV heads, head_dim=256).
    const uint64_t seq_512k = 524288ULL;
    const uint64_t tq_bytes = compute_kv_footprint_bytes(seq_512k, 10u, 2u);
    const uint64_t fp16_bytes = seq_512k * 10ULL * 2ULL * kFp16SlotBytes;

    std::printf(
        "{\"slot_bytes\":%zu,\"slot_align\":%zu,\"payload_bits\":%.4f,\"total_bits\":%.4f,"
        "\"primitives_ok\":%s,\"bias_bare\":%.6f,\"bias_qjl\":%.6f,"
        "\"rmse_bare\":%.6f,\"rmse_qjl\":%.6f,"
        "\"mean_cos_k\":%.6f,\"min_cos_k\":%.6f,\"mean_cos_v\":%.6f,\"min_cos_v\":%.6f,"
        "\"attn_cos\":%.6f,\"kv_512k_tq_bytes\":%llu,\"kv_512k_fp16_bytes\":%llu,"
        "\"ratio_vs_fp16\":%.6f}\n",
        sizeof(TurboQuantKVSlot), alignof(TurboQuantKVSlot),
        effective_payload_bits_per_elem(), effective_total_bits_per_elem(),
        primitives_ok ? "true" : "false",
        bias_bare, bias_qjl, rmse_bare, rmse_qjl,
        mean_cos_k, min_cos_k, mean_cos_v, min_cos_v,
        attn_cos,
        static_cast<unsigned long long>(tq_bytes),
        static_cast<unsigned long long>(fp16_bytes),
        compression_ratio_vs_fp16());
    return primitives_ok ? 0 : 1;
}
"""


def _run_compiled_binary(exe: Path) -> subprocess.CompletedProcess[str]:
    """Execute compiled binary directly, falling back to memfd_create on noexec /tmp."""
    try:
        return subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    except PermissionError:
        if not hasattr(os, "memfd_create"):
            raise
        fd = os.memfd_create("turboquant_polar_qjl_harness", 0)
        try:
            os.write(fd, exe.read_bytes())
            return subprocess.run(
                [f"/proc/self/fd/{fd}"], capture_output=True, text=True, pass_fds=(fd,), check=False
            )
        finally:
            os.close(fd)


class TestHipProtoTurboQuantPolarQjl(unittest.TestCase):
    def test_header_exists_and_passes_rdna3_static_audit(self) -> None:
        self.assertTrue(PROTO_CUH.is_file(), f"Missing prototype header: {PROTO_CUH}")
        text = PROTO_CUH.read_text(encoding="utf-8")
        self.assertIn("#define STRATA_RX7800XT_TURBOQUANT_POLAR_QJL 0", text)
        self.assertIn("__builtin_amdgcn_perm", text)
        self.assertIn("host_v_perm_b32", text)
        self.assertIn("__builtin_amdgcn_mov_dpp", text)
        self.assertIn("__builtin_amdgcn_permlanex16", text)
        self.assertIn("__popc", text)
        self.assertIn("std::popcount", text)
        self.assertIn("__shared__ __align__(16)", text)

        report = audit_rdna3_roofline.audit_paths([PROTO_CUH])
        self.assertEqual(report["files_scanned"], 1)
        self.assertEqual(report["counts"]["P0"], 0, f"P0 findings: {report['findings']}")
        self.assertEqual(report["counts"]["P1"], 0, f"P1 findings: {report['findings']}")
        self.assertEqual(report["counts"]["P2"], 0, f"P2 findings: {report['findings']}")

    def test_cpp20_host_harness_verification(self) -> None:
        exec_base = (
            "/var/tmp"
            if os.path.isdir("/var/tmp") and os.access("/var/tmp", os.W_OK)
            else None
        )
        with tempfile.TemporaryDirectory(prefix="turboquant_polar_qjl_", dir=exec_base) as tmpdir:
            tmp = Path(tmpdir)
            src, exe = tmp / "harness.cpp", tmp / "harness"
            src.write_text(HOST_HARNESS_CPP, encoding="utf-8")
            cmd = [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I", str(PROTO_CUH.parent), str(src), "-o", str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"Compile failed:\n{comp.stderr}")

            run = _run_compiled_binary(exe)
            self.assertEqual(run.returncode, 0, f"Harness failed:\n{run.stdout}\n{run.stderr}")
            m = json.loads(run.stdout.strip())

            self.assertEqual(m["slot_bytes"], 240)
            self.assertEqual(m["slot_align"], 16)
            self.assertAlmostEqual(m["payload_bits"], 3.5, places=4)
            self.assertAlmostEqual(m["total_bits"], 3.75, places=4)
            self.assertTrue(m["primitives_ok"])

            # QJL residual sketch must substantially reduce inner-product bias & RMSE vs bare 3-bit.
            self.assertGreater(abs(m["bias_bare"]), 2.0)
            self.assertLess(abs(m["bias_qjl"]), abs(m["bias_bare"]) * 0.25)
            self.assertLess(m["rmse_qjl"], m["rmse_bare"])

            # Cosine similarity > 0.97 on K, V, and full decode attention output.
            self.assertGreater(m["mean_cos_k"], 0.97)
            self.assertGreater(m["mean_cos_v"], 0.97)
            self.assertGreater(m["attn_cos"], 0.97)

            # 512K KV footprint reduction vs FP16.
            self.assertEqual(m["kv_512k_tq_bytes"], 524288 * 10 * 2 * 240)
            self.assertEqual(m["kv_512k_fp16_bytes"], 524288 * 10 * 2 * 1024)
            self.assertAlmostEqual(m["ratio_vs_fp16"], 1024.0 / 240.0, places=4)
            self.assertGreater(m["kv_512k_fp16_bytes"] / m["kv_512k_tq_bytes"], 4.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
