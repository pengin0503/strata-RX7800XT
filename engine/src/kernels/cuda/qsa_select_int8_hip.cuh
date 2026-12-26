// src/kernels/cuda/qsa_select_int8_hip.cuh - opt-in ROCm/HIP Wave32 INT8 pooled indexer
// two-pass QSA block scoring hook, tuned for RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2).
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
namespace {

// Clang may predefine a default Wave64 on the host pass, even for a Wave32 target.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "qsa_select_int8_hip.cuh requires gfx1101 Wave32");
#endif

constexpr uint32_t kQsaIdx8Rx7800XtCUs = 60u;
constexpr uint32_t kQsaIdx8ScatterMaxGrid = kQsaIdx8Rx7800XtCUs * 4u;  // 240 WGs persistent 60-CU grid

// Opt-in default-OFF (`STRATA_QSA_INDEXER_INT8=1`) ROCm/HIP Wave32 INT8 pooled indexer
// two-pass scoring hook (from `strata/kernels/qsa_indexer_int8_hip.cuh`).
// When unset or != "1", `qsa_idx8_hip_config().enabled` is false and the default FP32 path runs unchanged.
inline const qsa_idx8::QsaIndexerInt8Config& qsa_idx8_hip_config() noexcept {
    static const qsa_idx8::QsaIndexerInt8Config cfg = qsa_idx8::qsa_indexer_int8_config_from_env();
    return cfg;
}

#if defined(__HIPCC__)
// Scatter rescored exact FP32 candidate scores back into a query's score row.
__global__ void __launch_bounds__(256, 4) qsa_idx8_scatter_scores_kernel(const int32_t* __restrict__ candidate_ids,
                                               const float* __restrict__ candidate_scores,
                                               int64_t n_candidates,
                                               int64_t n_blocks,
                                               float* __restrict__ out_row) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t c = idx; c < n_candidates; c += stride) {
        const int32_t blk_id = candidate_ids[c];
        if (blk_id >= 0 && static_cast<int64_t>(blk_id) < n_blocks) {
            out_row[blk_id] = candidate_scores[c];
        }
    }
}

static bool qsa_idx8_hip_device_ok(const qsa_idx8::QsaIndexerInt8Config& cfg) {
    const auto* p = qsa_current_device_props();
    return p != nullptr && p->warp_size == 32 &&
           qsa_idx8::hip::qsa_indexer_int8_hip_should_run(cfg, p->gcn_arch_name);
}

struct QsaIdx8HipWorkspace {
    int device = -1;
    int64_t cap_blocks = 0;
    qsa_idx8::QsaIdxBlockInt8Fp16* d_pooled_int8 = nullptr;
    qsa_idx8::hip::QsaIdxQueryInt8* d_q_int8 = nullptr;
    float* d_eps = nullptr;
    float* d_lower = nullptr;
    float* d_upper = nullptr;
    int32_t* d_cand_ids = nullptr;
    int32_t* d_cand_count = nullptr;
    float* d_cand_scores = nullptr;

    void release() noexcept {
        if (d_pooled_int8) { (void) cudaFree(d_pooled_int8); d_pooled_int8 = nullptr; }
        if (d_q_int8)      { (void) cudaFree(d_q_int8);      d_q_int8 = nullptr; }
        if (d_eps)         { (void) cudaFree(d_eps);         d_eps = nullptr; }
        if (d_lower)       { (void) cudaFree(d_lower);       d_lower = nullptr; }
        if (d_upper)       { (void) cudaFree(d_upper);       d_upper = nullptr; }
        if (d_cand_ids)    { (void) cudaFree(d_cand_ids);    d_cand_ids = nullptr; }
        if (d_cand_count)  { (void) cudaFree(d_cand_count);  d_cand_count = nullptr; }
        if (d_cand_scores) { (void) cudaFree(d_cand_scores); d_cand_scores = nullptr; }
        cap_blocks = 0;
        device = -1;
    }

    ~QsaIdx8HipWorkspace() { release(); }

    bool ensure(int dev, int64_t need_blocks, cudaStream_t st = nullptr) {
        if (need_blocks <= 0) return false;
        if (device == dev && cap_blocks >= need_blocks && d_pooled_int8 != nullptr && d_q_int8 != nullptr) {
            return true;
        }
        if (d_pooled_int8 || d_q_int8 || d_eps || d_lower || d_upper ||
            d_cand_ids || d_cand_count || d_cand_scores) {
            (void)(st ? cudaStreamSynchronize(st) : cudaDeviceSynchronize());
        }
        release();
        const size_t nb = static_cast<size_t>(need_blocks);
        if (cudaMalloc(&d_pooled_int8, nb * sizeof(qsa_idx8::QsaIdxBlockInt8Fp16)) != cudaSuccess ||
            cudaMalloc(&d_q_int8, sizeof(qsa_idx8::hip::QsaIdxQueryInt8)) != cudaSuccess ||
            cudaMalloc(&d_eps, nb * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_lower, nb * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_upper, nb * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_cand_ids, nb * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_cand_count, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_cand_scores, nb * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            release();
            return false;
        }
        device = dev;
        cap_blocks = need_blocks;
        return true;
    }
};

static bool qsa_block_scores_int8_hip(const float* pooled, const float* dead, const float* q_idx,
                                      const int32_t* steps, int64_t nq, int64_t max_blocks,
                                      float* scores, void* stream, int64_t active_blocks) {
    const qsa_idx8::QsaIndexerInt8Config& cfg = qsa_idx8_hip_config();
    if (!cfg.enabled || !cfg.use_fp16_scale || nq <= 0 || max_blocks <= 0 ||
        pooled == nullptr || dead == nullptr || q_idx == nullptr || steps == nullptr || scores == nullptr) {
        return false;
    }
    if (!qsa_idx8_hip_device_ok(cfg)) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return false;   // HIP graph capture: fall back to capturable FP32 path
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    static thread_local std::vector<int32_t> h_steps;
    static thread_local std::vector<float> h_q_idx;
    static thread_local std::vector<float> h_lower;
    static thread_local QsaIdx8HipWorkspace ws;

    h_steps.resize(static_cast<size_t>(nq) * static_cast<size_t>(kStepCount));
    h_q_idx.resize(static_cast<size_t>(nq) * static_cast<size_t>(IDX_HEADS * IDX_DIM));
    if (cudaMemcpyAsync(h_steps.data(), steps, h_steps.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_q_idx.data(), q_idx, h_q_idx.size() * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    int64_t max_nbid = 0;
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t n_bid = h_steps[static_cast<size_t>(qi) * kStepCount + kStepNBid];
        if (n_bid > max_nbid) max_nbid = n_bid;
    }
    int64_t n_blocks = max_nbid < max_blocks ? max_nbid : max_blocks;
    if (active_blocks > 0 && active_blocks < n_blocks) {
        n_blocks = active_blocks;
    }
    if (n_blocks <= 0) return false;
    if (!ws.ensure(dev, n_blocks)) return false;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "qsa select: opt-in HIP Wave32 INT8 two-pass indexer active (STRATA_QSA_INDEXER_INT8=1)\n");
    }

    // Quantize pooled FP32 indexer keys -> QsaIdxBlockInt8Fp16 once for all queries in this call.
    if (!qsa_idx8::hip::launch_qsa_idx8_quantize_blocks_fp16(cfg, pooled, n_blocks, ws.d_pooled_int8, st)) {
        return false;
    }

    h_lower.resize(static_cast<size_t>(n_blocks));
    const float kNegInf = -std::numeric_limits<float>::infinity();

    for (int64_t qi = 0; qi < nq; ++qi) {
        const int32_t* step_q = h_steps.data() + static_cast<size_t>(qi) * kStepCount;
        const int64_t n_kv = step_q[kStepNKv];
        const int64_t n_bid = step_q[kStepNBid];
        const int64_t width = step_q[kStepWidth];
        const int64_t q_blocks = (n_bid < n_blocks) ? n_bid : n_blocks;
        if (q_blocks <= 0 || n_kv <= width) continue;

        int64_t top_k_blocks = (width + R - 1) / R;
        if (top_k_blocks < 1) top_k_blocks = 1;
        if (top_k_blocks > q_blocks) top_k_blocks = q_blocks;

        qsa_idx8::hip::QsaIdxQueryInt8 h_q8{};
        qsa_idx8::hip::prepare_query_int8_host(h_q_idx.data() + static_cast<size_t>(qi) * IDX_HEADS * IDX_DIM, h_q8);
        if (cudaMemcpyAsync(ws.d_q_int8, &h_q8, sizeof(h_q8), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }

        float* q_scores = scores + qi * max_blocks;
        // Pass 1: Wave32 INT8 coarse scoring + rigorous error-bound enclosure [sc - eps, sc + eps].
        if (!qsa_idx8::hip::launch_qsa_idx8_score_blocks(cfg, ws.d_pooled_int8, ws.d_q_int8, q_blocks,
                                                         q_scores, ws.d_eps, ws.d_lower, ws.d_upper, nullptr, st)) {
            return false;
        }

        if (cudaMemcpyAsync(h_lower.data(), ws.d_lower, static_cast<size_t>(q_blocks) * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (int64_t b = 0; b < q_blocks; ++b) {
            if (std::isnan(h_lower[static_cast<size_t>(b)])) h_lower[static_cast<size_t>(b)] = kNegInf;
        }

        auto kth_it = h_lower.begin() + static_cast<std::ptrdiff_t>(top_k_blocks - 1);
        std::nth_element(h_lower.begin(), kth_it, h_lower.begin() + static_cast<std::ptrdiff_t>(q_blocks),
                         [](float a, float b) { return a > b; });
        const float t_lb = *kth_it;

        if (cudaMemsetAsync(ws.d_cand_count, 0, sizeof(int32_t), st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (!qsa_idx8::hip::launch_qsa_idx8_filter_candidates(cfg, ws.d_upper, q_blocks, t_lb, nullptr,
                                                              ws.d_cand_ids, ws.d_cand_count,
                                                              static_cast<int32_t>(q_blocks), st)) {
            return false;
        }

        int32_t h_cand_count = 0;
        if (cudaMemcpyAsync(&h_cand_count, ws.d_cand_count, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const int64_t n_cand = (h_cand_count <= 0) ? 0
                             : (static_cast<int64_t>(h_cand_count) > q_blocks ? q_blocks : static_cast<int64_t>(h_cand_count));

        // Pass 2: Exact FP32 candidate rescore + scatter back into q_scores on a 60-CU persistent grid.
        if (n_cand > 0) {
            if (!qsa_idx8::hip::launch_qsa_idx8_rescore_candidates_fp32(
                    cfg, pooled, q_idx + qi * IDX_HEADS * IDX_DIM, ws.d_cand_ids, n_cand, q_blocks,
                    ws.d_cand_scores, nullptr, st)) {
                return false;
            }
            constexpr uint32_t kScatterThreads = 256u;
            const int64_t sblocks = (n_cand + kScatterThreads - 1) / kScatterThreads;
            const uint32_t sgrid = (sblocks > kQsaIdx8ScatterMaxGrid) ? kQsaIdx8ScatterMaxGrid
                                                                      : static_cast<uint32_t>(sblocks);
            qsa_idx8_scatter_scores_kernel<<<dim3(sgrid), dim3(kScatterThreads), 0, st>>>(
                ws.d_cand_ids, ws.d_cand_scores, n_cand, q_blocks, q_scores);
        }
    }

    block_scores_tail_kernel<<<static_cast<unsigned>(nq), 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_scores (int8 hip): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif  // defined(__HIPCC__)

}  // namespace
#endif  // defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
