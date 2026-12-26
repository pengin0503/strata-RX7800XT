// src/q4lite/q4_loop.cu - see q4_loop.hpp.  Self-contained: a safetensors reader (BF16 -> fp32), the weights on the device and five small kernels.
#include "q4_loop.hpp"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "swift_w7_q4lite_callsite_bridge_gfx1101.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif
#include "strata/core/hip_wave32_primitives.cuh"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cstring>
#include <fstream>
#include <map>

namespace strata::q4lite {
namespace {

constexpr int kThinkEnd = 248069;   // </think>
constexpr float kLoraScale = 0.25f;
constexpr int kMaxRank = 128;
constexpr int kTG = 256;

#define LP_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

// ---- a minimal safetensors header reader: {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}, "__metadata__": {...}}
struct TInfo { std::string dtype; std::vector<int64_t> shape; uint64_t a = 0, b = 0; };

struct Js {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    explicit Js(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string str() {
        std::string r;
        ws();
        if (i >= s.size() || s[i] != '"') { ok = false; return r; }
        ++i;
        while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && i + 1 < s.size()) ++i; r += s[i++]; }
        if (i >= s.size()) { ok = false; return r; }
        ++i;
        return r;
    }
    uint64_t u64() {
        ws();
        if (i >= s.size() || s[i] < '0' || s[i] > '9') { ok = false; return 0; }
        errno = 0;
        char* e = nullptr;
        const unsigned long long v = std::strtoull(s.c_str() + i, &e, 10);
        if (errno == ERANGE || e == s.c_str() + i) { ok = false; return 0; }
        i = static_cast<size_t>(e - s.c_str());
        return static_cast<uint64_t>(v);
    }
    int64_t i64() {
        ws();
        if (i >= s.size()) { ok = false; return 0; }
        errno = 0;
        char* e = nullptr;
        const long long v = std::strtoll(s.c_str() + i, &e, 10);
        if (errno == ERANGE || e == s.c_str() + i) { ok = false; return 0; }
        i = static_cast<size_t>(e - s.c_str());
        return static_cast<int64_t>(v);
    }
    void skip() {   // any value
        ws();
        if (i >= s.size()) { ok = false; return; }
        if (s[i] == '"') { str(); return; }
        if (s[i] == '{' || s[i] == '[') {
            const char open = s[i], close = open == '{' ? '}' : ']';
            ++i;
            if (lit(close)) return;
            do { if (open == '{') { str(); lit(':'); } skip(); } while (ok && lit(','));
            lit(close);
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
};

bool read_header(std::ifstream& f, std::map<std::string, TInfo>& out, std::map<std::string, std::string>& meta, uint64_t& data_start, std::string& err) {
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { err = "loop file: bad safetensors header length"; return false; }
    std::string h(n, '\0');
    f.read(&h[0], static_cast<std::streamsize>(n));
    if (!f) { err = "loop file: truncated header"; return false; }
    data_start = 8 + n;
    Js j(h);
    if (!j.lit('{')) { err = "loop file: header is not a JSON object"; return false; }
    if (j.lit('}')) return true;
    do {
        const std::string name = j.str();
        j.lit(':');
        if (name == "__metadata__") {
            j.lit('{');
            if (!j.lit('}')) do { const std::string k = j.str(); j.lit(':'); meta[k] = j.str(); } while (j.ok && j.lit(','));
            j.lit('}');
            continue;
        }
        TInfo t;
        j.lit('{');
        do {
            const std::string k = j.str();
            j.lit(':');
            if (k == "dtype") t.dtype = j.str();
            else if (k == "shape") { j.lit('['); if (!j.lit(']')) do { t.shape.push_back(j.i64()); } while (j.ok && j.lit(',')); j.lit(']'); }
            else if (k == "data_offsets") { j.lit('['); t.a = j.u64(); j.lit(','); t.b = j.u64(); j.lit(']'); }
            else j.skip();
        } while (j.ok && j.lit(','));
        j.lit('}');
        out[name] = t;
    } while (j.ok && j.lit(','));
    if (!j.ok) { err = "loop file: header parse error"; return false; }
    return true;
}

// ---- kernels
template <int M>
__device__ __forceinline__ float w32_shfl_xor_f32(float v) {
    return ::strata::core::wave32_shfl_xor_f32<M>(v);
}

__device__ __forceinline__ float w32_reduce_sum(float v) {
    return ::strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ float w32_broadcast_lane0(float v) {
    return ::strata::core::wave32_bcast_f32(v, 0);
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = w32_reduce_sum(v);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    STRATA_HIP_LDS_BARRIER();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    t = w32_reduce_sum(t);
    t = w32_broadcast_lane0(t);
    STRATA_HIP_LDS_BARRIER();
    return t;
}

// dn[t, k] = (m[t, k] - x[t, k]) * rsqrt(mean_k (m - x)^2 + eps) * w1[k]     grid (N), 128-bit float4 vectorized
__global__ void __launch_bounds__(kTG) k_dual_norm(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1, float* __restrict__ dn, int hd, float eps) {
    __shared__ __align__(16) float sm[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * hd;
    float s = 0.0f;
    if ((hd & 3) == 0) {
        const int hd4 = hd >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* m4 = reinterpret_cast<const float4*>(m + base);
        const float4* w4 = reinterpret_cast<const float4*>(w1);
        float4* dn4 = reinterpret_cast<float4*>(dn + base);
        for (int k = threadIdx.x; k < hd4; k += blockDim.x) {
            const float4 mv = m4[k], xv = x4[k];
            const float d0 = mv.x - xv.x, d1 = mv.y - xv.y, d2 = mv.z - xv.z, d3 = mv.w - xv.w;
            s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        s = block_sum(s, sm);
        const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
        for (int k = threadIdx.x; k < hd4; k += blockDim.x) {
            const float4 mv = m4[k], xv = x4[k], wv = w4[k];
            dn4[k] = make_float4((mv.x - xv.x) * inv * wv.x, (mv.y - xv.y) * inv * wv.y,
                                 (mv.z - xv.z) * inv * wv.z, (mv.w - xv.w) * inv * wv.w);
        }
    } else {
        for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = m[base + k] - x[base + k]; s += d * d; }
        s = block_sum(s, sm);
        const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
        for (int k = threadIdx.x; k < hd; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
    }
}

// tmp[t, r] = [silu](sum_k x[t, k] * A[r, k])     grid (rank, N), 128-bit float4 vectorized
template <bool APPLY_SILU>
__global__ void __launch_bounds__(kTG) k_proj_a(const float* __restrict__ x, const float* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank) {
    __shared__ __align__(16) float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* xr = x + static_cast<size_t>(t) * in_dim;
    const float* ar = a + static_cast<size_t>(r) * in_dim;
    float s = 0.0f;
    if ((in_dim & 3) == 0) {
        const int d4 = in_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        for (int k = threadIdx.x; k < d4; k += blockDim.x) {
            const float4 xv = x4[k], av = a4[k];
            s += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
        }
    } else {
        for (int k = threadIdx.x; k < in_dim; k += blockDim.x) s += xr[k] * ar[k];
    }
    s = block_sum(s, sm);
    if (threadIdx.x == 0) {
        if constexpr (APPLY_SILU) {
            if (!isfinite(s)) s = (s > 0.0f) ? s : 0.0f;
            else if (s <= -88.0f) s = 0.0f;
            else if (s < 88.0f) s = s / (1.0f + expf(-s));
        }
        tmp[static_cast<size_t>(t) * rank + r] = s;
    }
}

// Stream-asynchronous transition flag fill (eliminates H2D + cudaStreamSynchronize stall on </think> chunk)
__global__ void __launch_bounds__(256) k_set_flag_transition(float* __restrict__ flag, int N, int split) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < N) flag[t] = (t >= split) ? 1.0f : 0.0f;
}

// tmp[t, :] *= cd where flag[t] > 0.5     (grid N, block kMaxRank: zero integer division and early-out per row)
__global__ void __launch_bounds__(kMaxRank) k_scale_flag(float* __restrict__ tmp, int rank, const float* __restrict__ flag, float cd) {
    const int t = blockIdx.x;
    if (flag[t] <= 0.5f) return;
    const int r = threadIdx.x;
    if (r < rank) tmp[static_cast<size_t>(t) * rank + r] *= cd;
}

// y[t, o] += (HAS_GATE ? g[o] : 1) * sum_r tmp[t, r] * B[o, r]     grid (ceil(out / 256), N), LDS-cached tmp[t, :] + float4 weights
template <bool HAS_GATE>
__global__ void __launch_bounds__(256) k_proj_b_add(const float* __restrict__ tmp, const float* __restrict__ b, const float* __restrict__ g, float* __restrict__ y, int out_dim, int rank) {
    __shared__ __align__(16) float sh_tr[kMaxRank];
    const int t = blockIdx.y;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    if (threadIdx.x < rank) sh_tr[threadIdx.x] = tr[threadIdx.x];
    STRATA_HIP_LDS_BARRIER();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    if ((rank & 3) == 0) {
        const int r4 = rank >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(br);
        const float4* t4 = reinterpret_cast<const float4*>(sh_tr);
        for (int r = 0; r < r4; ++r) {
            const float4 bv = b4[r], tv = t4[r];
            acc += tv.x * bv.x + tv.y * bv.y + tv.z * bv.z + tv.w * bv.w;
        }
    } else {
        for (int r = 0; r < rank; ++r) acc += sh_tr[r] * br[r];
    }
    if constexpr (HAS_GATE) acc *= g[o];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

}  // namespace

float* LoopAdapter::up(const std::vector<float>& v, std::string& err) {
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(float)) != cudaSuccess) { err = "loop: cudaMalloc failed"; return nullptr; }
    allocs_.push_back(p);
    if (cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "loop: cudaMemcpy failed"; return nullptr; }
    return p;
}

void LoopAdapter::destroy() {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    mix_.clear();
    core_.clear();
    coda_.clear();
    cd_.clear();
    d_ns_ = d_tmp_ = d_flag_ = d_ones_ = nullptr;
    flag_state_ = kFlagMixed;
    flag_valid_n_ = 0;
    passes_ = 0;
}

bool LoopAdapter::load(const std::string& path, const std::string& coda, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err) {
    destroy();
    if (passes < 2 || passes > 3) { err = "loop: --loop must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)"; return false; }
    if (coda != "universal" && coda != "compact") { err = "loop: --loop-coda must be universal or compact"; return false; }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop: cannot open " + path; return false; }
    std::map<std::string, TInfo> T;
    std::map<std::string, std::string> meta;
    uint64_t data0 = 0;
    if (!read_header(f, T, meta, data0, err)) return false;
    if (meta.count("format") == 0 || meta["format"] != "strata_dual_coda_loop_v1") { err = "loop: " + path + " is not a strata_dual_coda_loop_v1 file"; return false; }
    int c0 = 0, c1 = 0, d0 = 0, d1 = 0;
    if (std::sscanf(meta["core_layers"].c_str(), "%d..%d", &c0, &c1) != 2 || std::sscanf(meta["coda_layers"].c_str(), "%d..%d", &d0, &d1) != 2 ||
        c0 < 0 || c1 < c0 || c1 >= n_layers || d0 != c1 + 1 || d1 < d0 || d1 >= n_layers) {
        err = "loop: the file's core_layers / coda_layers are missing or not adjacent";
        return false;
    }
    core_start_ = c0; core_end_ = c1 + 1; coda_n_ = d1 - d0 + 1;
    if (core_end_ + coda_n_ != n_layers) { err = "loop: the file's layer ranges do not fit this model's " + std::to_string(n_layers) + " layers"; return false; }
    D_ = D; hc_ = hc; n_layers_ = n_layers; max_tokens_ = max_tokens; device_ = device;
    auto fail_load = [&]() { destroy(); return false; };
    LP_CK(cudaSetDevice(device), err);
    const int hd = hc * D;
    auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "loop: missing tensor " + name; return false; }
        const TInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) {
            if (d <= 0 || n > (std::numeric_limits<uint64_t>::max() / 2) / static_cast<uint64_t>(d)) { err = "loop: invalid tensor shape for " + name; return false; }
            n *= static_cast<uint64_t>(d);
        }
        if (t.dtype != "BF16" || t.b < t.a || t.b - t.a != n * 2 || t.a > std::numeric_limits<uint64_t>::max() - data0 || t.b > std::numeric_limits<uint64_t>::max() - data0) {
            err = "loop: tensor " + name + " is not BF16 of the expected size";
            return false;
        }
        std::vector<uint16_t> raw(static_cast<size_t>(n));
        f.seekg(static_cast<std::streamoff>(data0 + t.a));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
        if (!f) { err = "loop: truncated data for " + name; return false; }
        out.resize(n);
        for (uint64_t i = 0; i < n; ++i) { const uint32_t w = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&out[i], &w, 4); }
        if (shape) *shape = t.shape;
        return true;
    };
    const int core_len = core_end_ - core_start_;
    mix_.resize(core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(core_start_ + i) + ".";
        std::vector<float> w1, a, b, g;
        std::vector<int64_t> sa, sb;
        if (!get(p + "norm.weight", w1) || !get(p + "mix_a.weight", a, &sa) || !get(p + "mix_b.weight", b, &sb) || !get(p + "gate.weight", g)) return fail_load();
        if (static_cast<int>(w1.size()) != hd || sa.size() != 2 || sa[1] != hd || sb.size() != 2 || sb[0] != hd || sb[1] != sa[0] || static_cast<int>(g.size()) != hd) {
            err = "loop: mixer shape mismatch at layer " + std::to_string(core_start_ + i);
            return fail_load();
        }
        const int layer_rank = static_cast<int>(sa[0]);
        if (layer_rank <= 0 || layer_rank > kMaxRank) { err = "loop: mixer rank out of range"; return fail_load(); }
        if (i == 0) rank_mix_ = layer_rank;
        else if (layer_rank != rank_mix_) { err = "loop: mixer rank mismatch at layer " + std::to_string(core_start_ + i); return fail_load(); }
        for (float& v : w1) v += 1.0f;                           // rms_norm_f32(delta, 1 + norm)
        for (float& v : g) v = 1.0f / (1.0f + std::exp(-v));     // g = sigmoid(gate)
        mix_[i].norm1 = up(w1, err); mix_[i].a = up(a, err); mix_[i].b = up(b, err); mix_[i].gate = up(g, err);
        if (!mix_[i].norm1 || !mix_[i].a || !mix_[i].b || !mix_[i].gate) return fail_load();
    }
    auto pair = [&](const std::string& base, Lora& dst) -> bool {
        std::vector<float> a, b;
        std::vector<int64_t> sa, sb;
        if (!get(base + "_a.weight", a, &sa) || !get(base + "_b.weight", b, &sb)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] <= 0 || sa[0] > kMaxRank || sa[1] != D || sb[0] != D) { err = "loop: bad LoRA shapes for " + base; return false; }
        for (float& v : b) v *= kLoraScale;
        dst.a = up(a, err); dst.b = up(b, err);
        dst.in = static_cast<int>(sa[1]); dst.out = static_cast<int>(sb[0]); dst.rank = static_cast<int>(sa[0]);
        return dst.a && dst.b;
    };
    const char* kinds[2] = {"attn", "mlp"};
    core_.resize(static_cast<size_t>(passes - 1) * core_len * 2);
    for (int p = 1; p < passes; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k)
                if (!pair("core_lora.pass_" + std::to_string(p) + "." + std::to_string(core_start_ + i) + "." + kinds[k], core_[(static_cast<size_t>(p - 1) * core_len + i) * 2 + k])) return fail_load();
    coda_.resize(static_cast<size_t>(coda_n_) * 2);
    for (int j = 0; j < coda_n_; ++j)
        for (int k = 0; k < 2; ++k)
            if (!pair("coda_lora." + coda + "." + std::to_string(core_end_ + j) + "." + kinds[k], coda_[static_cast<size_t>(j) * 2 + k])) return fail_load();
    if (!get("meta.cd_omega", cd_)) return fail_load();
    if (static_cast<int>(cd_.size()) < coda_n_) { err = "loop: meta.cd_omega is shorter than the coda"; return fail_load(); }
    for (float& v : cd_) v = std::min(1.0f, std::max(0.0f, v));
    auto alloc_dev = [&](float** p, size_t count) -> bool {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(p), count * sizeof(float));
        if (e != cudaSuccess) { err = std::string("loop: cudaMalloc failed: ") + cudaGetErrorString(e); return false; }
        allocs_.push_back(*p);
        return true;
    };
    if (!alloc_dev(&d_ns_, static_cast<size_t>(max_tokens) * hd) ||
        !alloc_dev(&d_tmp_, static_cast<size_t>(max_tokens) * kMaxRank) ||
        !alloc_dev(&d_flag_, static_cast<size_t>(max_tokens))) return fail_load();
    if (cudaError_t e = cudaMemset(d_flag_, 0, static_cast<size_t>(max_tokens) * sizeof(float)); e != cudaSuccess) {
        err = std::string("loop: cudaMemset failed: ") + cudaGetErrorString(e);
        return fail_load();
    }
    std::vector<float> ones(static_cast<size_t>(max_tokens), 1.0f);
    d_ones_ = up(ones, err);
    if (!d_ones_) return fail_load();
    passes_ = passes;
    flag_state_ = kFlagZero;
    flag_valid_n_ = max_tokens;
    h_flag_.assign(max_tokens, 0.0f);
    char b[200];
    std::snprintf(b, sizeof b, "loop T=%d core=[%d,%d) coda=%d (%s) mixer rank %d, %zu LoRA pairs", passes, core_start_, core_end_, coda_n_, coda.c_str(), rank_mix_, core_.size() / 2 + coda_.size() / 2);
    summary_ = b;
#if defined(__HIP_PLATFORM_AMD__)
    if (const char* tel = std::getenv("STRATA_SWIFT_TELEMETRY"); tel && tel[0] == '1' && tel[1] == '\0') {
        const uint32_t m_all  = strata::swift_master::master_active_mask();
        const uint32_t m_w811 = strata::swift_master::w8_w11_active_mask();
        const bool gdn_dec = (m_w811 & (1u << strata::swift_bridge::kW11FusedGdnDecInplace)) != 0u;
        const bool gdn_w11 = (m_w811 & (1u << strata::swift_bridge::kW11GdnChunkWmmaNospill)) != 0u;
        const bool qsa_w11 = (m_w811 & (1u << strata::swift_bridge::kW11DeferredMoeHcQsa)) != 0u;
        std::fprintf(stderr,
                     "[swift_master][q4_loop] active=%u/%u mask=0x%06X w11_gdn_dec=%d w11_gdn_wmma=%d w11_qsa=%d\n",
                     strata::swift_master::master_active_count(m_all),
                     strata::swift_master::kTotalMasterArmCount,
                     m_all, gdn_dec ? 1 : 0, gdn_w11 ? 1 : 0, qsa_w11 ? 1 : 0);
    }
#endif
    return true;
}

void LoopAdapter::set_flags(const int* ids, int N, int pos0, cudaStream_t s) {
    if (pos0 == 0 || pos0 <= close_pos_) close_pos_ = INT64_MAX;   // a new sequence, or a rewind to / before the first </think>
    if (close_pos_ == INT64_MAX) {
        for (int t = 0; t < N; ++t) {
            if (ids[t] == kThinkEnd) {
                close_pos_ = static_cast<int64_t>(pos0) + t;
                break;
            }
        }
    }
    // Wave 14b: avoid per-step cudaStreamSynchronize(s) and redundant H2D on uniform all-zero / all-one spans.
    if (close_pos_ == INT64_MAX || static_cast<int64_t>(pos0) + N <= close_pos_) {
        if (flag_state_ == kFlagZero && N <= flag_valid_n_) return;
        cudaMemsetAsync(d_flag_, 0, static_cast<size_t>(N) * sizeof(float), s);
        flag_state_ = kFlagZero;
        flag_valid_n_ = N;
        return;
    }
    if (static_cast<int64_t>(pos0) >= close_pos_) {
        if (flag_state_ == kFlagOne && N <= flag_valid_n_) return;
        cudaMemcpyAsync(d_flag_, d_ones_, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToDevice, s);
        flag_state_ = kFlagOne;
        flag_valid_n_ = N;
        return;
    }
    const int split = static_cast<int>(close_pos_ - static_cast<int64_t>(pos0));
    k_set_flag_transition<<<(N + 255) >> 8, 256, 0, s>>>(d_flag_, N, split);
    flag_state_ = kFlagMixed;
    flag_valid_n_ = 0;
}

void LoopAdapter::mixer(int il, float* h, const float* mprev, int N, cudaStream_t s) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_dual_norm<<<N, kTG, 0, s>>>(h, mprev, m.norm1, d_ns_, hd, 1e-6f);
    k_proj_a<true><<<dim3(rank_mix_, N), kTG, 0, s>>>(d_ns_, m.a, d_tmp_, hd, rank_mix_);
    k_proj_b_add<true><<<dim3((hd + 255) >> 8, N), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_);
}

void LoopAdapter::lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s) {
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[(static_cast<size_t>(pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    k_proj_a<false><<<dim3(l->rank, N), kTG, 0, s>>>(x, l->a, d_tmp_, l->in, l->rank);
    if (coda && cd != 1.0f) k_scale_flag<<<N, kMaxRank, 0, s>>>(d_tmp_, l->rank, d_flag_, cd);
    k_proj_b_add<false><<<dim3((l->out + 255) >> 8, N), 256, 0, s>>>(d_tmp_, l->b, nullptr, y, l->out, l->rank);
}

}  // namespace strata::q4lite
