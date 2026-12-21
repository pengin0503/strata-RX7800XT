// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <mutex>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
std::mutex g_cvec_mu;
int cur_device() {
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) {
        (void) cudaGetLastError();
        return -1;
    }
    return d;
}
bool upload_here_locked(std::string& err) {
    const int d = cur_device();
    if (d < 0) {
        err = "control vector: invalid CUDA device";
        return false;
    }
    DevTables& t = g_dev[d];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.on != nullptr) cudaFree(t.on);
        (void) cudaGetLastError();
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

__device__ __forceinline__ float cvec_warp_sum_f32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kWarpFullMask, v, o);
    return v;
#endif
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
__global__ void __launch_bounds__(THREADS, 2) cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ __align__(16) float part[THREADS / 32];
        dot = cvec_warp_sum_f32(dot);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        const int lane = threadIdx.x & 31;
        float p = lane < THREADS / 32 ? part[lane] : 0.0f;
        p = cvec_warp_sum_f32(p);
        dot = p * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK || hc < 1) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    int prev = 0;   // a new vector replaces the old one on every device
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void) cudaGetLastError();
    g_cvec = Cvec{};
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            (void) cudaDeviceSynchronize();
            (void) cudaFree(g_dev[d].dir);
            (void) cudaFree(g_dev[d].s);
            (void) cudaFree(g_dev[d].on);
        }
        (void) cudaGetLastError();
        g_dev[d] = DevTables{};
    }
    if (have_prev && cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here_locked(err)) {
        g_on_host = false;
        return false;
    }
    const int d = cur_device();
    if (d < 0) {
        g_on_host = false;
        err = "control vector: invalid CUDA device";
        return false;
    }
    const DevTables& t = g_dev[d];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) {
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    return !g_cvec.loaded() || upload_here_locked(err);
}

void cvec_set_enabled(bool on) {
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void) cudaGetLastError();
    const int v = on ? 1 : 0;
    bool all_ok = true;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess ||   // nothing in flight may still read the flag
            cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            all_ok = false;
        }
    }
    if (have_prev && cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
    if (all_ok) g_on_host = on;
}

bool cvec_enabled() {
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    return g_cvec.loaded() && g_on_host;
}

bool cvec_tables(const float** dir, const float** s, const int** on) {
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    if (!g_cvec.loaded() || dir == nullptr || s == nullptr || on == nullptr) return false;
    const int d = cur_device();
    if (d < 0) return false;
    const DevTables& t = g_dev[d];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.on;
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    std::lock_guard<std::mutex> lk(g_cvec_mu);
    if (!g_cvec.loaded() || T < 1) return;
    if (R == nullptr || (write && (bo == nullptr || inj == nullptr)) ||
        layer < 0 || (size_t) layer >= g_cvec.steered.size() ||
        T > 65535 || g_cvec.hc <= 0) {
        throw std::runtime_error("cvec_apply: invalid arguments");
    }
    const int d = cur_device();
    if (d < 0 || g_dev[d].dir == nullptr) {
        throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    }
    const DevTables& t = g_dev[d];
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace strata::kernels
