// src/prefill/gemm_hiplt.inl - Included by src/prefill/gemm.cu inside namespace strata::prefill.
// Contains HIP range/widening helpers, hipBLASLt (O(1) cached descriptors/algos + reusable workspace)
// & rocBLAS tuning states, and Gemm lifecycle / initialization methods (HIP + CUDA).

namespace {

inline int64_t parse_i64_safe(const char* s, int64_t fallback = 0) {
    if (s == nullptr || s[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s) return fallback;
    if (errno == ERANGE) return v == LLONG_MAX ? INT64_MAX : INT64_MIN;
    return static_cast<int64_t>(v);
}

inline int parse_int_safe(const char* s, int fallback = 0) {
    const int64_t v = parse_i64_safe(s, static_cast<int64_t>(fallback));
    if (v > INT_MAX) return INT_MAX;
    if (v < INT_MIN) return INT_MIN;
    return static_cast<int>(v);
}

#if defined(__HIPCC__)
inline bool sync_stream_query_first(hipStream_t stream) {
    const hipError_t q = hipStreamQuery(stream);
    if (q == hipSuccess) return true;
    if (q != hipErrorNotReady) {
        (void) hipGetLastError();
        return false;
    }
    const hipError_t e = hipStreamSynchronize(stream);
    if (e != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}
#else
inline bool sync_stream_query_first(cudaStream_t stream) {
    const cudaError_t q = cudaStreamQuery(stream);
    if (q == cudaSuccess) return true;
    if (q != cudaErrorNotReady) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
#endif

#if defined(__HIPCC__)
// STRATA_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16).
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}

// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void __launch_bounds__(256, 2) widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(__ldg(&h[c])) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}

__device__ __forceinline__ __half bf16_u16_to_f16_sat(uint16_t bits) {
    const float f = __uint_as_float((uint32_t) bits << 16);
    return __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

// BF16 weight rows -> FP16, saturated. Vectorized 128-bit (8 x 16-bit) fast path on gfx1101 when range-check is off.
__global__ void __launch_bounds__(256, 4) bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    const bool range_on = g_f16_range_on_g != 0;
    if (!range_on && ((((uintptr_t) s | (uintptr_t) d) & 15u) == 0)) {
        const int64_t n8 = n >> 3;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(s);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(d);
        for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n8; i += (int64_t) gridDim.x * blockDim.x) {
            const uint4 v = s4[i];
            const uint16_t b[8] = {
                (uint16_t) (v.x & 0xffffu), (uint16_t) (v.x >> 16),
                (uint16_t) (v.y & 0xffffu), (uint16_t) (v.y >> 16),
                (uint16_t) (v.z & 0xffffu), (uint16_t) (v.z >> 16),
                (uint16_t) (v.w & 0xffffu), (uint16_t) (v.w >> 16),
            };
            uint16_t o[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = __half_as_ushort(bf16_u16_to_f16_sat(b[k]));
            d4[i] = make_uint4(
                (uint32_t) o[0] | ((uint32_t) o[1] << 16),
                (uint32_t) o[2] | ((uint32_t) o[3] << 16),
                (uint32_t) o[4] | ((uint32_t) o[5] << 16),
                (uint32_t) o[6] | ((uint32_t) o[7] << 16));
        }
        const int64_t tail = n8 << 3;
        for (int64_t i = tail + blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
            d[i] = bf16_u16_to_f16_sat(s[i]);
        }
        return;
    }
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (range_on) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
    }
}
#endif
}  // namespace

void gemm_set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_on_g), &v, sizeof v) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", hipGetErrorString(hipGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}

bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    if (max_abs == nullptr || over == nullptr) return false;
    unsigned bits[2] = {0, 0};
    unsigned long long o[2] = {0, 0};
    if (hipMemcpyFromSymbol(bits, HIP_SYMBOL(g_f16_range_max_g), sizeof bits) != hipSuccess ||
        hipMemcpyFromSymbol(o, HIP_SYMBOL(g_f16_range_over_g), sizeof o) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    for (int k = 0; k < 2; ++k) {
        union { unsigned u; float f; } c;
        c.u = bits[k];
        max_abs[k] = c.f;
        over[k] = o[k];
    }
    if (reset) {
        const unsigned z[2] = {0, 0};
        const unsigned long long zz[2] = {0, 0};
        if (hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_max_g), z, sizeof z) != hipSuccess) (void) hipGetLastError();
        if (hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_over_g), zz, sizeof zz) != hipSuccess) (void) hipGetLastError();
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: hipBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: hipBLAS status %d (continuing)\n", what, (int) s);
}

#if defined(__HIPCC__)
struct HipDevArchCache {
    std::atomic<int> state{0};   // 0 empty, 1 populating, 2 ready
    char arch_raw[256]{};
    char arch_base[256]{};
    int integrated = 0;
};

bool cached_hip_dev_arch(int device, std::string& arch_base_out, char* arch_raw_out = nullptr,
                         size_t arch_raw_cap = 0, int* integrated_out = nullptr) {
    constexpr int kMaxDev = 64;
    auto fill_from_prop = [&](const hipDeviceProp_t& prop) {
        arch_base_out.assign(prop.gcnArchName);
        if (const auto s = arch_base_out.find(':'); s != std::string::npos) arch_base_out.resize(s);
        if (arch_raw_out && arch_raw_cap > 0) {
            std::strncpy(arch_raw_out, prop.gcnArchName, arch_raw_cap - 1);
            arch_raw_out[arch_raw_cap - 1] = '\0';
        }
        if (integrated_out) *integrated_out = prop.integrated;
    };
    if (device < 0 || device >= kMaxDev) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) { (void) hipGetLastError(); return false; }
        fill_from_prop(prop);
        return true;
    }
    static HipDevArchCache slots[kMaxDev];
    HipDevArchCache& slot = slots[device];
    int st = slot.state.load(std::memory_order_acquire);
    if (st != 2) {
        int expected = 0;
        if (slot.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
                (void) hipGetLastError();
                slot.state.store(0, std::memory_order_release);
                return false;
            }
            std::strncpy(slot.arch_raw, prop.gcnArchName, sizeof(slot.arch_raw) - 1);
            slot.arch_raw[sizeof(slot.arch_raw) - 1] = '\0';
            std::strncpy(slot.arch_base, slot.arch_raw, sizeof(slot.arch_base) - 1);
            slot.arch_base[sizeof(slot.arch_base) - 1] = '\0';
            if (char* colon = std::strchr(slot.arch_base, ':')) *colon = '\0';
            slot.integrated = prop.integrated;
            slot.state.store(2, std::memory_order_release);
        } else {
            while ((st = slot.state.load(std::memory_order_acquire)) == 1) { std::this_thread::yield(); }
            if (st != 2) {
                hipDeviceProp_t prop{};
                if (hipGetDeviceProperties(&prop, device) != hipSuccess) { (void) hipGetLastError(); return false; }
                fill_from_prop(prop);
                return true;
            }
        }
    }
    arch_base_out.assign(slot.arch_base);
    if (arch_raw_out && arch_raw_cap > 0) {
        std::strncpy(arch_raw_out, slot.arch_raw, arch_raw_cap - 1);
        arch_raw_out[arch_raw_cap - 1] = '\0';
    }
    if (integrated_out) *integrated_out = slot.integrated;
    return true;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
inline bool hipblaslt_verbose() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HIPBLASLT_VERBOSE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    int ldb;
    uint32_t beta_bits;

    bool operator==(const HipLtCallKey& o) const {
        return type == o.type && t == o.t && n == o.n && k == o.k &&
               ldy == o.ldy && ldb == o.ldb && beta_bits == o.beta_bits;
    }
};

struct HipLtCallKeyHash {
    size_t operator()(const HipLtCallKey& k) const noexcept {
        uint64_t h = (uint64_t) static_cast<int>(k.type) * 0x9e3779b97f4a7c15ull;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix((uint64_t) (uint32_t) k.t);
        mix((uint64_t) (uint32_t) k.n);
        mix((uint64_t) (uint32_t) k.k);
        mix((uint64_t) (uint32_t) k.ldy);
        mix((uint64_t) (uint32_t) k.ldb);
        mix((uint64_t) k.beta_bits);
        return (size_t) h;
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    HipLtDescriptors() = default;
    HipLtDescriptors(const HipLtDescriptors&) = delete;
    HipLtDescriptors& operator=(const HipLtDescriptors&) = delete;
    HipLtDescriptors(HipLtDescriptors&& o) noexcept : op(o.op), a(o.a), b(o.b), c(o.c) {
        o.op = nullptr;
        o.a = nullptr;
        o.b = nullptr;
        o.c = nullptr;
    }
    HipLtDescriptors& operator=(HipLtDescriptors&& o) noexcept {
        if (this != &o) {
            reset();
            op = o.op;
            a = o.a;
            b = o.b;
            c = o.c;
            o.op = nullptr;
            o.a = nullptr;
            o.b = nullptr;
            o.c = nullptr;
        }
        return *this;
    }

    void reset() {
        if (op) { hipblasLtMatmulDescDestroy(op); op = nullptr; }
        if (a) { hipblasLtMatrixLayoutDestroy(a); a = nullptr; }
        if (b) { hipblasLtMatrixLayoutDestroy(b); b = nullptr; }
        if (c) { hipblasLtMatrixLayoutDestroy(c); c = nullptr; }
    }

    ~HipLtDescriptors() { reset(); }

    bool valid() const { return op != nullptr && a != nullptr && b != nullptr && c != nullptr; }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        reset();
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            reset();
            return false;
        }
        return true;
    }
};

struct HipLtCachedAlgo {
    bool swift_warmed = false;
    bool swift_reported = false;
    bool supported = false;
    strata::prefill::hipblaslt::FallbackRecord fallback;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
    HipLtDescriptors desc;
};

struct HipLtSolutionEntry {
    bool valid = false;
    hipblasLtMatmulAlgo_t algo{};
    std::string kernel_name;
};

struct HipLtWorkspaceOps {
    hipStream_t stream;
    bool device_fence = false;
    bool sync() {
        if (!device_fence) return sync_stream_query_first(stream);
        const auto e = hipDeviceSynchronize();
        if (e != hipSuccess) { (void) hipGetLastError(); return false; }
        return true;
    }
    bool release(void* p) {
        if (p == nullptr) return true;
        const auto e = hipFree(p);
        if (e != hipSuccess) { (void) hipGetLastError(); return false; }
        return true;
    }
    strata::core::WorkspaceAllocation allocate(void*& p, size_t n) {
        if (n == 0) {
            p = nullptr;
            return strata::core::WorkspaceAllocation::Success;
        }
        const auto e = hipMalloc(&p, n);
        if (e == hipSuccess) return strata::core::WorkspaceAllocation::Success;
        (void) hipGetLastError();
        return e == hipErrorOutOfMemory ? strata::core::WorkspaceAllocation::OutOfMemory
                                       : strata::core::WorkspaceAllocation::Error;
    }
};

struct HipLtState {
    // Cap reusable overflow workspace to 128 MiB on 16 GiB RX 7800 XT (and always <= UINT32_MAX per ROCm 10.2 hipBLASLt 1.5.0).
    static constexpr size_t kMaxOwnedWorkspace = strata::core::HipblasLtWorkspace::kCap;

    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::core::HipblasLtWorkspace owned_workspace;
    bool geometric_workspace = false;
    int workspace_device = -1;
    int runtime_version = 0;
    strata::prefill::hipblaslt::TuningTable table;
    strata::prefill::hipblaslt::SwiftWarm swift;
    static constexpr size_t kFastCacheSize = 16;
    struct FastSlot {
        HipLtCallKey key{};
        HipLtCachedAlgo* entry = nullptr;
    };
    FastSlot fast_cache[kFastCacheSize]{};
    std::unordered_map<HipLtCallKey, HipLtCachedAlgo, HipLtCallKeyHash> cache;
    std::unordered_map<int, HipLtSolutionEntry> solution_cache;
    uint64_t lt_launches = 0;

    void invalidate_fast_cache() noexcept {
        for (auto& slot : fast_cache) slot.entry = nullptr;
    }
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    // Reuse pre-allocated external workspace when sufficient; otherwise grow and reuse owned_workspace
    // once without per-call hipMalloc/hipFree overhead.
    bool select_workspace(size_t need, hipStream_t stream, void*& out_ptr, size_t& out_bytes) {
        HipLtWorkspaceOps ops{stream};
        return owned_workspace.select(need, workspace, workspace_bytes, geometric_workspace,
                                      ops, out_ptr, out_bytes);
    }

    ~HipLtState() {
        if (hipblaslt_verbose()) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        invalidate_fast_cache();
        cache.clear();
        solution_cache.clear();
        if (owned_workspace.ptr) {
            int current = -1;
            if (hipGetDevice(&current) == hipSuccess &&
                (current == workspace_device || hipSetDevice(workspace_device) == hipSuccess)) {
                HipLtWorkspaceOps ops{nullptr, true};
                (void) owned_workspace.release(ops);
                if (current != workspace_device && hipSetDevice(current) != hipSuccess) (void) hipGetLastError();
            } else {
                (void) hipGetLastError();
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

std::string own_exe_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
#endif
}

std::string own_tuning_dir() {
    const std::string exe_dir = own_exe_dir();
    return exe_dir.empty() ? std::string() : exe_dir + "tuning/";
}

std::vector<std::string> own_tuning_dirs() {
    std::vector<std::string> dirs;
    const std::string exe_dir = own_exe_dir();
    if (!exe_dir.empty()) dirs.push_back(exe_dir + "tuning/");
    if (const char* env_dir = std::getenv("STRATA_HIPBLASLT_TUNING_DIR"); env_dir && *env_dir) {
        std::string d(env_dir);
        if (d.back() != '/' && d.back() != '\\') d.push_back('/');
        dirs.push_back(std::move(d));
    }
    if (!exe_dir.empty()) dirs.push_back(exe_dir + "../terminal/tools/hip/");
    return dirs;
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    std::string path_own;
    const std::string env_lt_tuning = [] {
        const char* v = std::getenv("STRATA_HIPBLASLT_TUNING");
        return v ? std::string(v) : std::string();
    }();
    const char* path = env_lt_tuning.empty() ? nullptr : env_lt_tuning.c_str();
    bool from_package = false, table_forced = false;
    if (!path || !*path) {
        const int table_mode = [] {                                  // 0 auto, 1 off, 2 on/forced
            const char* sw = std::getenv("STRATA_HIPBLASLT_TABLE");
            std::string low = sw != nullptr ? sw : "";
            while (!low.empty() && std::isspace((unsigned char) low.back())) low.pop_back();
            while (!low.empty() && std::isspace((unsigned char) low.front())) low.erase(low.begin());
            for (char& ch : low) ch = (char) std::tolower((unsigned char) ch);
            const auto word = [&](std::initializer_list<const char*> ws) {
                for (const char* w : ws) if (low == w) return true;
                return false;
            };
            if (word({"off", "0", "no", "false", "none", "disable", "disabled"})) return 1;
            if (word({"on", "1", "yes", "true", "force", "enable", "enabled"})) return 2;
            return 0;
        }();
        if (table_mode == 1) return nullptr;
        table_forced = (table_mode == 2);
        from_package = true;
    }

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    // ROCm 10.2.0 Known Issue: hipBLASLt 1.5.0 workspace sizes > UINT32_MAX trigger 32-bit internal overflow / UB.
    state->workspace_bytes = workspace != nullptr ? std::min<size_t>(workspace_bytes, static_cast<size_t>(UINT32_MAX)) : 0;
    state->cache.reserve(256);
    state->solution_cache.reserve(64);
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    std::string arch;
    if (hipGetDevice(&device) != hipSuccess || !cached_hip_dev_arch(device, arch)) {
        (void) hipGetLastError();
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }

    state->workspace_device = device;
    const char* growth = std::getenv("STRATA_HIPBLASLT_WORKSPACE_GROWTH");
    state->geometric_workspace = arch == "gfx1101" && !(growth && std::strcmp(growth, "0") == 0);
    bool cwsr_safe = true;
#if defined(__linux__)
    if (arch == "gfx1103") {
        auto read_small = [](const char* file) -> std::string {
            std::ifstream in(file);
            if (!in) return {};
            std::ostringstream os;
            os << in.rdbuf();
            return os.str();
        };
        const int cwsr_val = strata::prefill::hipblaslt::parse_cwsr_enable_value(
            read_small("/sys/module/amdgpu/parameters/cwsr_enable"));
        const bool cmd_off = strata::prefill::hipblaslt::cmdline_has_cwsr_disabled(read_small("/proc/cmdline"));
        cwsr_safe = strata::prefill::hipblaslt::gfx1103_hipblaslt_cwsr_safe(arch, true, cwsr_val, cmd_off);
    }
#endif

    if (from_package) {
        const bool off11_disabled = [] {
            const char* v = std::getenv("STRATA_GFX11_DEFAULTS");
            return v != nullptr && v[0] == '0';
        }();
        const bool g11_auto = !off11_disabled && strata::kernels::gfx_arch_is_gfx11_wmma(arch.c_str());
        if (!table_forced && arch != "gfx1151" && !g11_auto) return nullptr;
        if (!table_forced && !cwsr_safe) {
            std::fprintf(stderr, "prefill gemm: gfx1103 hipBLASLt tuning table skipped because amdgpu.cwsr_enable is not 0 "
                                 "(#6132/#6574); add amdgpu.cwsr_enable=0 to kernel cmdline or set STRATA_HIPBLASLT_TABLE=on "
                                 "to force; using hipBLASEx\n");
            return nullptr;
        }
        const std::vector<std::string> dirs = own_tuning_dirs();
        if (dirs.empty()) return nullptr;
        for (const std::string& dir : dirs) {
            std::string candidate = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
            std::FILE* f = std::fopen(candidate.c_str(), "rb");
            if (f != nullptr) {
                std::fclose(f);
                path_own = std::move(candidate);
                break;
            }
            // ROCm 10.2+ (hipBLASLt >= 100500): allow a V2 kernel-name table calibrated on >= 100500 when no exact version file exists.
            if (version >= 100500) {
                int best_v = -1;
                const std::string prefix = arch + "-hipblaslt-";
                std::error_code ec;
                for (auto it = std::filesystem::directory_iterator(dir, ec);
                     !ec && it != std::filesystem::directory_iterator();
                     it.increment(ec)) {
                    const auto& ent = *it;
                    std::error_code fec;
                    if (!ent.is_regular_file(fec) || fec) continue;
                    const std::string nm = ent.path().filename().string();
                    if (nm.rfind(prefix, 0) != 0 || nm.size() <= prefix.size() + 4 || nm.substr(nm.size() - 4) != ".txt") continue;
                    const int fv = parse_int_safe(nm.c_str() + prefix.size(), -1);
                    if (fv < 100500 || fv <= best_v) continue;
                    strata::prefill::hipblaslt::TuningTable probe;
                    std::string perr;
                    if (probe.load(ent.path().string(), arch, version, perr) && probe.format_version() == 2) {
                        best_v = fv;
                        path_own = ent.path().string();
                    }
                }
                if (!path_own.empty()) break;
            }
        }
        if (path_own.empty()) return nullptr;
        path = path_own.c_str();
    }
    if (!cwsr_safe) {
        std::fprintf(stderr, "prefill gemm: WARNING: loading hipBLASLt tuning table on gfx1103 while amdgpu.cwsr_enable is not 0 "
                             "(#6132/#6574); if warm-up resets the GPU, add amdgpu.cwsr_enable=0 to kernel cmdline\n");
    }
    std::string error;
    if (!state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    state->runtime_version = version;
    state->swift.configure(arch, version, state->table, std::getenv("STRATA_SWIFT_HIPBLASLT_WARM"),
                           std::getenv("STRATA_SWIFT_HIPBLASLT_PROBE"));
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    return state;
}

HipLtCachedAlgo& resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                        int n, int k, int ldy, float beta, int ldb = 0) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const int eff_ldb = ldb > k ? ldb : k;
    const HipLtCallKey key{type, t, n, k, ldy, eff_ldb, beta_bits};
    const size_t key_hash = HipLtCallKeyHash{}(key);
    auto& fast_slot = state.fast_cache[key_hash & (HipLtState::kFastCacheSize - 1)];
    if (fast_slot.entry != nullptr && fast_slot.key == key) return *fast_slot.entry;
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) {
        fast_slot.key = key;
        fast_slot.entry = &cached->second;
        return cached->second;
    }

    auto store_and_return = [&](HipLtCachedAlgo&& val) -> HipLtCachedAlgo& {
        auto& ref = state.cache.emplace(key, std::move(val)).first->second;
        fast_slot.key = key;
        fast_slot.entry = &ref;
        return ref;
    };

    HipLtCachedAlgo resolved;
    const bool verbose = hipblaslt_verbose();
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return store_and_return(std::move(resolved));
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy, eff_ldb)) {
        return store_and_return(std::move(resolved));
    }

    auto sol_it = state.solution_cache.find(row->solution_id);
    if (sol_it == state.solution_cache.end()) {
        HipLtSolutionEntry entry;
        std::vector<int> solution_ids{row->solution_id};
        std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) == HIPBLAS_STATUS_SUCCESS &&
            !candidates.empty() && candidates.front().state == HIPBLAS_STATUS_SUCCESS &&
            hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) == row->solution_id) {
            entry.valid = true;
            entry.algo = candidates.front().algo;
#if defined(HIPBLASLT_VERSION_MAJOR) && (HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH >= 100500)
            entry.kernel_name = hipblaslt_ext::getKernelNameFromAlgo(state.handle, entry.algo);
#endif
        }
        sol_it = state.solution_cache.emplace(row->solution_id, std::move(entry)).first;
    }
    if (!sol_it->second.valid) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return store_and_return(std::move(resolved));
    }

    auto algo = sol_it->second.algo;
#if defined(HIPBLASLT_VERSION_MAJOR) && (HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH >= 100500)
    if (!row->kernel_name.empty()) {
        const std::string& actual_name = sol_it->second.kernel_name;
        const bool cross_version =
            (state.table.format_version() == 2 && state.runtime_version != 0 &&
             state.table.version() != state.runtime_version);
        if ((actual_name.empty() && cross_version) || (!actual_name.empty() && actual_name != row->kernel_name)) {
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d kernel '%s' != V2 expected '%s' (cross_version=%d)\n",
                             row->solution_id, actual_name.c_str(), row->kernel_name.c_str(), cross_version ? 1 : 0);
            }
            return store_and_return(std::move(resolved));
        }
    }
#endif

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        return store_and_return(std::move(resolved));
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    resolved.desc = std::move(desc);
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d ldb=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, eff_ldb, beta, required_workspace);
    }
    return store_and_return(std::move(resolved));
}

int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const HipLtCachedAlgo& resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta, (int) k);
    const size_t avail = std::max(state->workspace_bytes, std::max(state->owned_workspace.capacity, HipLtState::kMaxOwnedWorkspace));
    if (!resolved.supported || resolved.workspace_bytes > avail) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || !x || !w || !y || t <= 0 || n <= 0 || k <= 0 || ldx < 0 ||
        t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldx > INT_MAX || ldy < n) {
        return false;
    }
    HipLtCachedAlgo& resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta, (int) ldx);
    auto note_fallback = [&] {
        resolved.fallback.note(state->fallbacks, state->fallback_shapes, type, (int) t, (int) n, (int) k, (int) ldy);
    };
    if (!resolved.supported || !resolved.desc.valid()) {
        note_fallback();
        return false;
    }
    void* active_ws = nullptr;
    size_t active_ws_bytes = 0;
    if (!state->select_workspace(resolved.workspace_bytes, (hipStream_t) stream, active_ws, active_ws_bytes)) {
        note_fallback();
        if (hipblaslt_verbose()) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, resolved.desc.op, &alpha, w, resolved.desc.a, x,
                                                   resolved.desc.b, &beta, y, resolved.desc.c, y, resolved.desc.c,
                                                   &resolved.algo, active_ws, active_ws_bytes,
                                                   (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        // Count evidence only after the actual Lt submission, not merely a
        // table match or descriptor creation. One line per distinct call key.
        if (state->swift.probe && !resolved.swift_reported && beta == 0.0f && ldy == n && ldx <= k &&
            strata::prefill::hipblaslt::is_swift_shape(type, (int) n, (int) k)) {
            resolved.swift_reported = true;
            auto algo = resolved.algo;
            std::fprintf(stderr, "prefill gemm: Swift Lt launch warmed=%d dtype=%s T=%d N=%d K=%d solution=%d\n",
                         int(resolved.swift_warmed), type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                         int(t), int(n), int(k), hipblaslt_ext::getIndexFromAlgo(algo));
        }
        return true;
    }

    (void) hipGetLastError();
    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d for T=%lld N=%lld K=%lld ldy=%lld; "
                         "dropping shape and falling back to hipBLASEx\n",
                 (int) status, (long long) t, (long long) n, (long long) k, (long long) ldy);
    if (beta != 0.0f && !strata::prefill::hipblaslt::hipblaslt_prelaunch_error((int) status)) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    resolved.supported = false;
    resolved.desc.reset();
    note_fallback();
    return false;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
inline bool rocblas_verbose() {
    static const bool on = std::getenv("STRATA_ROCBLAS_VERBOSE") != nullptr;
    return on;
}

struct RocBlasKey {
    int t, n, k, ldy;
    bool operator==(const RocBlasKey& o) const { return t == o.t && n == o.n && k == o.k && ldy == o.ldy; }
};

struct RocBlasKeyHash {
    size_t operator()(const RocBlasKey& k) const noexcept {
        uint64_t h = (uint64_t) (uint32_t) k.t * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) (uint32_t) k.n + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) (uint32_t) k.k + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) (uint32_t) k.ldy + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    static constexpr size_t kFastCacheSize = 16;
    struct FastSlot {
        RocBlasKey key{};
        Pick* pick = nullptr;
    };
    FastSlot fast_cache[kFastCacheSize]{};
    std::unordered_map<RocBlasKey, Pick, RocBlasKeyHash> cache;
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~RocBlasState() {
        for (auto& slot : fast_cache) slot.pick = nullptr;
        cache.clear();
        if (rocblas_verbose()) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream, void* workspace = nullptr, size_t ws_bytes = 0) {
    const std::string env_rb_tuning = [] {
        const char* v = std::getenv("STRATA_ROCBLAS_TUNING");
        return v ? std::string(v) : std::string();
    }();
    if (env_rb_tuning.empty()) return nullptr;
    const char* path = env_rb_tuning.c_str();
    auto state = std::make_unique<RocBlasState>();
    state->cache.reserve(128);
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    if (rocblas_set_stream(state->handle, (hipStream_t) stream) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS set_stream failed; its default kernels run\n");
        return nullptr;
    }
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    std::string arch;
    if (hipGetDevice(&device) != hipSuccess || !cached_hip_dev_arch(device, arch)) {
        (void) hipGetLastError();
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // Warm up rocBLAS kernel library on the handle; reuse pre-allocated workspace to avoid hipMalloc/hipFree + sync.
    {
        constexpr size_t kTinyBytes = 4 * 64 * 64 * 2;
        uint16_t* tiny = nullptr;
        bool own_tiny = false;
        if (workspace != nullptr && ws_bytes >= kTinyBytes) {
            tiny = static_cast<uint16_t*>(workspace);
        } else if (hipMalloc(&tiny, kTinyBytes) == hipSuccess) {
            own_tiny = true;
        } else {
            (void) hipGetLastError();
        }
        if (tiny != nullptr) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            if (own_tiny) {
                (void) sync_stream_query_first((hipStream_t) stream);
                if (hipFree(tiny) != hipSuccess) (void) hipGetLastError();
            }
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || !X || !W || !Y || T <= 0 || N <= 0 || K <= 0 || ldy < N ||
        T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const RocBlasKey key{(int) T, (int) N, (int) K, (int) ldy};
    const size_t key_hash = RocBlasKeyHash{}(key);
    auto& fast_slot = state->fast_cache[key_hash & (RocBlasState::kFastCacheSize - 1)];
    RocBlasState::Pick* pick_ptr = nullptr;
    if (fast_slot.pick != nullptr && fast_slot.key == key) {
        pick_ptr = fast_slot.pick;
    } else {
        auto it = state->cache.find(key);
        if (it == state->cache.end()) {
            RocBlasState::Pick pick;
            if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
                pick.tuned = true;
                pick.solution = row->solution;
            }
            if (rocblas_verbose()) {
                if (pick.tuned)
                    std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                                 pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
                else
                    std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                                 (long long) T, (long long) N, (long long) K, (long long) ldy);
            }
            it = state->cache.emplace(key, pick).first;
        }
        pick_ptr = &it->second;
        fast_slot.key = key;
        fast_slot.pick = pick_ptr;
    }
    if (!pick_ptr->tuned) return false;
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, pick_ptr->solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        return true;
    }
    (void) hipGetLastError();
    ++state->fallbacks;
    if (++pick_ptr->refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", pick_ptr->solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        pick_ptr->tuned = false;
    } else if (rocblas_verbose()) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", pick_ptr->solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

}  // namespace

void Gemm::warm_swift_hipblaslt(int64_t tokens) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    auto* state = static_cast<HipLtState*>(hipblaslt_state_);
    if (!state || f16_io_) return;
    state->swift.prepare(state->table, tokens, [&](const strata::prefill::hipblaslt::SwiftShape& s, int t) {
        const HipLtCallKey key{s.type, t, s.n, s.k, s.n, s.k, 0};
        if (state->cache.find(key) != state->cache.end()) return;
        auto& entry = resolve_hipblaslt_algo(*state, s.type, t, s.n, s.k, s.n, 0.0f, s.k);
        // A speculative failure must not poison the live path. Workspace
        // selection, launch and any fallback stay with try_hipblaslt.
        if (entry.supported && entry.desc.valid()) entry.swift_warmed = true;
        else {
            state->invalidate_fast_cache();
            state->cache.erase(key);
        }
    });
#else
    (void) tokens;
#endif
}

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    struct CachedEnv { bool set; std::string val; };
    const CachedEnv env_pf16 = [] {
        const char* v = std::getenv("STRATA_HIP_PROMPT_F16");
        return v != nullptr ? CachedEnv{true, std::string(v)} : CachedEnv{false, {}};
    }();
    const char* e = env_pf16.set ? env_pf16.val.c_str() : nullptr;
    std::string arch_base;
    char arch_raw[256] = {};
    int integrated = 0;
    if (!cached_hip_dev_arch(dev, arch_base, arch_raw, sizeof(arch_raw), &integrated)) { arch_raw[0] = 0; integrated = 0; }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, arch_raw, integrated != 0, kWin);
    if (on && e != nullptr) std::fprintf(stderr, "strata prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, arch_raw[0] ? " " : "", arch_raw, "\n");
    else if (on && std::strncmp(arch_raw, "gfx103", 6) == 0)
        std::fprintf(stderr, "strata prefill: HIP device %d %s - the prompt's 16-bit GEMMs run FP16 in and out by default here (rocBLAS is tuned for that on "
                             "gfx103x; STRATA_HIP_PROMPT_F16=0 keeps the old route)%s", dev, arch_raw, "\n");
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    if (T > INT64_MAX / K || (uint64_t) ldx > SIZE_MAX / sizeof(uint16_t)) return nullptr;
    const int64_t need = T * K;
    if ((uint64_t) need > SIZE_MAX / sizeof(uint16_t)) return nullptr;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) {
            (void) sync_stream_query_first((cudaStream_t) stream_);
            (void) cudaFree(unpadded_x_);
            unpadded_x_ = nullptr;
            unpadded_x_elems_ = 0;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
#if defined(__HIPCC__)
    return false;
#else
    const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
#endif
}

Gemm::~Gemm() {
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) (void) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    delete static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
#endif
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) (void) cudaFree(tc_w_);
    if (tc_x_) (void) cudaFree(tc_x_);
    if (unpadded_x_) (void) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) (void) cudaFree(scratch_);
        if (workspace_) (void) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasCreate: hipBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "hipblasSetStream");
    workspace_ = workspace;
    ws_bytes_ = workspace_ != nullptr ? ws_bytes : 0;
    note(cublasSetWorkspace(h, workspace_, ws_bytes_), "hipblasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "hipblasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_ != nullptr ? std::max<int64_t>(0, scratch_elems) : 0;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes_).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream, workspace_, ws_bytes_).release();
#endif
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_ != nullptr ? std::max<int64_t>(0, scratch_elems) : 0;
    workspace_ = workspace;
    ws_bytes_ = workspace_ != nullptr ? ws_bytes : 0;
    if (handle_) {
        const cublasStatus_t ws_st = cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes_);
        if (ws_st != CUBLAS_STATUS_SUCCESS) {
            (void) cudaGetLastError();
            workspace_ = nullptr;
            ws_bytes_ = 0;
        }
    }
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = workspace_ != nullptr ? std::min<size_t>(ws_bytes_, static_cast<size_t>(UINT32_MAX)) : 0;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->rebind_ws(workspace_, ws_bytes_);
    }
#endif
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;
            side_free_[i] = f;
            if (!made) {
                for (int j = 0; j < 2; ++j) {
                    if (side_ready_[j]) {
                        (void) cudaEventDestroy((cudaEvent_t) side_ready_[j]);
                        side_ready_[j] = nullptr;
                    }
                    if (side_free_[j]) {
                        (void) cudaEventDestroy((cudaEvent_t) side_free_[j]);
                        side_free_[j] = nullptr;
                    }
                }
                if (side_stream_) {
                    (void) cudaStreamDestroy((cudaStream_t) side_stream_);
                    side_stream_ = nullptr;
                }
                (void) cudaGetLastError();
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream, workspace_, ws).release();
#endif
    if (scratch_elems < 0) scratch_elems = 0;
    if (scratch_elems > 0) {
        if ((uint64_t) scratch_elems > SIZE_MAX / sizeof(uint16_t)) {
            err = "prefill gemm: dequant scratch size overflow";
            return false;
        }
        const size_t scratch_bytes = (size_t) scratch_elems * sizeof(uint16_t);
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, scratch_bytes); e != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_bytes >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}
