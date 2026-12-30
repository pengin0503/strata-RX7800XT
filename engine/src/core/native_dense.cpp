#include "strata/core/native_dense.hpp"
#include "strata/core/dense_arena.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split_tensors.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <cmath>
#include <cstring>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    if (bytes < kSmallAlloc) return bytes;
    if (bytes > (std::numeric_limits<uint64_t>::max)() - (kAllocGranule - 1)) return bytes;
    return (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}

// #11641: cached tight-card probe for the automatic in-place Q8_0 packed layout.
uint64_t q8_tight_hip_total_bytes() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    static const uint64_t total = [] {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return uint64_t{0};
        }
        return static_cast<uint64_t>(total_bytes);
    }();
    return total;
#else
    return uint64_t{0};
#endif
}

bool q8_tight_hip_auto_inplace(bool q8_packed_enabled) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return q8_packed_enabled && native_dense_q8_tight_hip_inplace(
        true, std::getenv("STRATA_Q8_INPLACE"), q8_tight_hip_total_bytes(), true);
#else
    (void) q8_packed_enabled;
    return false;
#endif
}

// Opt-in Qwen4-27B Dense 100%-VRAM fast-path guard (strictly default OFF => zero behavior change; dynamic env check).
bool qwen4_27b_dense_vram_guard_enabled() noexcept {
    if (qwen4_27b_dense_planner_enabled()) return true;
    const char* raw = std::getenv("STRATA_PR18_PACK");
    if (raw == nullptr || raw[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
            ++a; ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "gold") || eq_ci(raw, "silver");
}

double qwen4_27b_safe_hip_cap_mib() noexcept {
    const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') cap_env = std::getenv("STRATA_SAFE_HIP_CAP_MIB");
    if (cap_env != nullptr && cap_env[0] != '\0' && cap_env[0] != '-') {
        char* end = nullptr;
        errno = 0;
        const unsigned long long mib = std::strtoull(cap_env, &end, 10);
        if (errno == 0 && end != cap_env && *end == '\0' && mib > 0 && mib <= 1048576ULL) {
            return static_cast<double>(mib);
        }
    }
    return kQwen427BDenseSafeHipCapMiB;
}

constexpr bool is_forbidden_iq2_gguf_type(uint32_t gguf_type) noexcept {
    // GGML IQ2_XXS (16), IQ2_XS (17), IQ2_S (22) are forbidden under Fixed-Baseline KLD policy.
    return gguf_type == 16u || gguf_type == 17u || gguf_type == 22u;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
int64_t blk_layer_index(const std::string& name) noexcept {
    if (name.rfind("blk.", 0) != 0) return -1;
    const char* start = name.c_str() + 4;
    if (!std::isdigit(static_cast<unsigned char>(*start))) return -1;
    char* end = nullptr;
    errno = 0;
    const long long layer = std::strtoll(start, &end, 10);
    if (errno != 0 || end == start || *end != '.' || layer < 0 || layer >= 4096) return -1;
    return static_cast<int64_t>(layer);
}
bool in_range(const std::string& name) noexcept {
    if (g_layer_lb < 0) return true;
    const int64_t l = blk_layer_index(name);
    return l < 0 || (l >= g_layer_lb && l < g_layer_le);
}
uint64_t q8_0_matrix_bytes(int64_t ne0, int64_t ne1) noexcept {
    if (ne0 <= 0 || ne1 <= 0 || ne0 % 32 != 0) return 0;
    const uint64_t row_bytes = ((uint64_t) ne0 / 32) * 34;
    if ((uint64_t) ne1 > (std::numeric_limits<uint64_t>::max)() / row_bytes) return 0;
    return row_bytes * (uint64_t) ne1;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // Round-3 invariant lock: STRATA_HC_Q8 defaults to OFF (0) on all GPUs so BF16 hyper-connection precision
    // is preserved unless the caller explicitly opts in with STRATA_HC_Q8=1.
    const char* v = std::getenv("STRATA_HC_Q8");
    return v != nullptr && std::strcmp(v, "1") == 0;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES");
    return !(v != nullptr && std::strcmp(v, "1") == 0);
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    const char* v = std::getenv("STRATA_HC_Q8_INJECT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}
bool hc_q8_name_sv(std::string_view name) noexcept {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (!name.starts_with("blk.")) return false;
    static constexpr std::string_view suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                                    ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const std::string_view suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
bool hc_q8_name(const std::string& name) noexcept {
    return hc_q8_name_sv(name);
}
void quantize_q8_0_block(const float* v, uint8_t* o) noexcept {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float ax = std::fabs(v[j]);
        if (std::isfinite(ax) && ax > amax) amax = ax;
    }
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t hb = strata::kernels::f16_from_f32(d);
    std::memcpy(o, &hb, 2);
    // A zero reciprocal or an overflowed one gives only signed zeros,
    // infinities or NaNs, all encoded as zero by the scalar reference.
    if (id == 0.0f || !std::isfinite(id)) {
        std::memset(o + 2, 0, 32);
        return;
    }
    for (int j = 0; j < 32; ++j) {
        const float scaled = v[j] * id;
        const float clamped = std::isfinite(scaled) ? std::clamp(scaled, -127.0f, 127.0f) : 0.0f;
        // lround on a bounded float, without a libm call for each weight.
        // Subtracting its truncated integer is exact (Sterbenz, or zero);
        // adding 0.5 first could round a value *below* a tie up to it.
        const int whole = static_cast<int>(clamped);
        const float rem = clamped - static_cast<float>(whole);
        o[2 + j] = static_cast<uint8_t>(whole + (rem >= .5f) - (rem <= -.5f));
    }
}
// Serial full-output producers only. No value-initialization on resize,
// no copy of obsolete bytes on growth, no overlapping old/new payloads.
// The enclosing ShardUploads must drain every DMA before another producer.
template<class T> class OverwriteScratch {
    std::unique_ptr<T[]> ptr_;
    size_t capacity_ = 0, used_ = 0;
public:
    void resize(size_t n) {
        if (n > capacity_) {
            ptr_.reset();
            capacity_ = used_ = 0;
            ptr_.reset(new T[n]);
            capacity_ = n;
        }
        used_ = n;
    }
    void clear() { used_ = 0; }
    T* data() const { return ptr_.get(); }
    size_t size() const { return used_; }
};
void q8_0_of_into(const float* x, uint64_t n, OverwriteScratch<uint8_t>& out) {
    if (!x || n < 32) { out.clear(); return; }
    const uint64_t nb = n / 32;
    if (nb > (std::numeric_limits<size_t>::max)() / 34) { out.clear(); return; }
    out.resize((size_t) (nb * 34));
    for (uint64_t b = 0; b < nb; ++b) quantize_q8_0_block(x + b * 32, out.data() + b * 34);
}
void q8_0_of_bf16_into(const uint16_t* x, uint64_t n, OverwriteScratch<uint8_t>& out) {
    if (!x || n < 32) { out.clear(); return; }
    const uint64_t nb = n / 32;
    if (nb > (std::numeric_limits<size_t>::max)() / 34) { out.clear(); return; }
    out.resize((size_t) (nb * 34));
    auto work = [&](uint64_t b0, uint64_t b1) {
        float v[32];
        for (uint64_t b = b0; b < b1; ++b) {
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
            }
            quantize_q8_0_block(v, out.data() + b * 34);
        }
    };
    static const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    if (nb < 1024 || nt <= 1) {
        work(0, nb);
        return;
    }
    // The loading thread also owns one disjoint range. jthread joins any
    // already-started producers if constructing a later worker throws.
    std::vector<std::jthread> pool;
    pool.reserve(nt - 1);
    for (unsigned i = 1; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    work(0, nb / nt);
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
// Use the same eligibility and priority in split pricing, the VRAM
// guard and upload. Only a separate plane copy costs a second allocation.
enum class Q8Layout { Native, InPlace, Mirror };
Q8Layout q8_layout(const TensorInfo& t, const WeightRef& ref, bool inplace, bool packed) {
    if (t.type != 8 || t.name == "blk.1.ple_key.weight") return Q8Layout::Native;
    if (inplace && strata::kernels::native_q8_0_inplace_eligible((int)ref.ne0, (int)ref.ne1))
        return Q8Layout::InPlace;
    if (packed && strata::kernels::native_q8_0_packed_eligible((int)ref.ne0, (int)ref.ne1))
        return Q8Layout::Mirror;
    return Q8Layout::Native;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data = nullptr;   // NativeDense arena carve (non-owning) or owned allocation below
    DevicePtr owned;        // non-null when data came from a per-matrix cudaMalloc
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
};
// Scope ends before the source mapping goes away. Stream creation can fail:
// nullptr then denotes a real (default) stream, not the absence of copies.
struct ShardUploads {
    cudaStream_t stream;
    bool dirty = false;
    cudaError_t copy(void* dst, const void* src, size_t bytes) {
        if (bytes == 0) return cudaSuccess;
        const auto status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
        if (status == cudaSuccess) dirty = true;
        return status;
    }
    cudaError_t sync() {
        if (!dirty) return cudaSuccess;
        const cudaError_t q = cudaStreamQuery(stream);
        if (q == cudaSuccess) {
            dirty = false;
            return cudaSuccess;
        }
        if (q != cudaErrorNotReady) return q;
        const auto status = cudaStreamSynchronize(stream);
        if (status == cudaSuccess) dirty = false;
        return status;
    }
    ~ShardUploads() { (void) sync(); }
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile gguf(path, strata::GgufFile::Mapping::OnPayload);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        const bool hc_q8 = hc_q8_env();
        const bool hc_q8_inject = hc_q8 && hc_q8_inject_env();
        const bool hc_stage_local = hc_q8 && hc_q8_stage_local();
        std::unordered_set<const WeightRef*> seen;
        std::unordered_set<std::string> hc_seen;
        const bool q8_packed = strata::kernels::native_q8_0_packed_enabled();
        const bool q8_inplace = q8_packed && (strata::kernels::native_q8_0_inplace_enabled() ||
                                               q8_tight_hip_auto_inplace(q8_packed));
        const bool arena_on =
            dense_arena_enabled_or_default(std::getenv("STRATA_NATIVE_DENSE_ARENA"), /*default_on=*/true);
        uint64_t arena_total = 0;
        uint64_t total = 0;
        auto add_main_matrix = [&](uint64_t raw_bytes) -> bool {
            if (arena_on) {
                const uint64_t aligned = dense_arena_align_up(raw_bytes);
                if (aligned == 0 || arena_total > (std::numeric_limits<uint64_t>::max)() - aligned) return false;
                arena_total += aligned;
            } else {
                const uint64_t rounded = alloc_bytes(raw_bytes);
                if (total > (std::numeric_limits<uint64_t>::max)() - rounded) return false;
                total += rounded;
            }
            return true;
        };
        auto in_stage = [&](const std::string& name) {
            const int64_t l = blk_layer_index(name);
            return l < 0 || (l >= lb && l < le);
        };
        for (const auto& path : shards) {
            const strata::GgufFile gguf(path, strata::GgufFile::Mapping::OnPayload);
            for (const auto& tensor : gguf.tensors()) {
                if (hc_q8 && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                    const bool f32_inject = hc_q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type == 8 || f32_inject) && (!hc_stage_local || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 > 0 && found->second.ne1 > 0 &&
                            found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            total += alloc_bytes(q8_0_matrix_bytes(found->second.ne0, found->second.ne1));
                    }
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.find("ple") == std::string::npos && !in_stage(tensor.name)) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                // GgufFile already rejects duplicate names within one directory.
                // The canonical map owns one stable entry per name across shards.
                if (shards.size() > 1 && !seen.insert(&ref).second) continue;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    const uint64_t raw = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                    if (!add_main_matrix(raw)) { err = "native dense: weight bytes overflow " + tensor.name; return false; }
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto raw = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                if (!add_main_matrix(raw)) { err = "native dense: weight bytes overflow " + tensor.name; return false; }
                const auto cost = alloc_bytes(raw);
                if (q8_packed && q8_layout(tensor, ref, q8_inplace, true) == Q8Layout::Mirror)
                    total += cost;
            }
        }
        if (hc_q8)   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 > 0 && ref.ne1 > 0 && ref.ne0 <= (std::numeric_limits<int64_t>::max)() / ref.ne1 &&
                    ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) {
                    const uint64_t q8_b = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                    if (q8_b > 0) total += alloc_bytes(q8_b);
                }
            }
        if (arena_on && arena_total != 0) {
            const uint64_t slab = dense_arena_granule_bytes(arena_total);
            if (slab == 0 || total > (std::numeric_limits<uint64_t>::max)() - slab) {
                err = "native dense: weight bytes overflow";
                return false;
            }
            total += slab;
        }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
// Exact 256 B-aligned plan of the single contiguous NativeDense arena for `load`: the same
// shard/tensor walk and filters as load's pending matrices (BF16-as-Q8_0 and native projections),
// in the same order. Packed mirrors and STRATA_HC_Q8 copies stay per-matrix allocations.
static bool dense_arena_plan_bytes(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t layer_lo, int64_t layer_hi, DenseArena& arena, std::string& err) {
    try {
        const auto& canonical = table.all();
        auto outside = [&](const std::string& name) {
            if (layer_hi < 0) return false;
            const int64_t l = blk_layer_index(name);
            return l >= 0 && (l < layer_lo || l >= layer_hi);
        };
        std::unordered_set<const WeightRef*> seen;
        for (const auto& path : shards) {
            const strata::GgufFile gguf(path, strata::GgufFile::Mapping::OnPayload);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                const auto found = canonical.find(tensor.name);
                if (found == canonical.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (shards.size() > 1 && !seen.insert(&ref).second) {
                    err = "native dense: duplicate tensor " + tensor.name;
                    return false;
                }
                uint64_t bytes = 0;
                if (bf16_as_q8_0(tensor, ref)) {
                    bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                    if (bytes == 0) { err = "native dense: size overflow " + tensor.name; return false; }
                } else {
                    if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                    if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                    if (!ref.quantized() || tensor.shape.size() != 2 || ref.ne0 <= 0 || ref.ne0 > INT_MAX ||
                        ref.ne1 <= 0 || ref.ne1 > INT_MAX || tensor.shape[0] != (uint64_t) ref.ne0 ||
                        tensor.shape[1] != (uint64_t) ref.ne1) {
                        err = "native dense: incompatible matrix " + tensor.name;
                        return false;
                    }
                    bytes = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                    if (bytes == 0) { err = "native dense: empty matrix " + tensor.name; return false; }
                }
                if (!arena.plan_add(bytes)) { err = "native dense arena overflow"; return false; }
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static std::mutex g_hc_mu;
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};
static size_t g_hc_stride[64] = {};


NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    release_native();
    if (exact_hc_up_slab_) {
        OnDevice on(exact_hc_up_device_);
        (void) cudaFree(exact_hc_up_slab_);
    }
    exact_hc_up_slab_ = nullptr;
    exact_hc_up_device_ = -1;
    if (exact_hc_down_slab_) {
        OnDevice on(exact_hc_down_device_);
        (void) cudaFree(exact_hc_down_slab_);
    }
    exact_hc_down_slab_ = nullptr;
    exact_hc_down_device_ = -1;
    layer_bytes_.clear();
    bytes_ = 0;
    allocated_ = 0;
}

void NativeDense::release_native() {
    if (hc_materialize_) {
        const int d = hc_materialize_device_;
        OnDevice on(d);
        cudaEvent_t ev_to_destroy[2] = {nullptr, nullptr};
        if (d >= 0 && d < 64) {
            std::lock_guard<std::mutex> lock(g_hc_mu);
            for (auto& slots : g_hc_scratch[d])
                for (void*& slot : slots) slot = nullptr;
            g_hc_stride[d] = 0;
            for (int i = 0; i < 2; ++i) {
                ev_to_destroy[i] = g_hc_ev[d][i];
                g_hc_ev[d][i] = nullptr;
                g_hc_ev_set[d][i] = false;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_to_destroy[i]) (void) cudaEventDestroy(ev_to_destroy[i]);
        }
        (void) cudaFree(hc_materialize_);
        hc_materialize_ = nullptr;
        hc_materialize_device_ = -1;
    }
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    tensor_count_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {
        if (layer_hi < 0) return false;
        const int64_t l = blk_layer_index(name);
        return l >= 0 && (l < layer_lo || l >= layer_hi);
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    std::vector<WeightRef*> hc_refs_written;
    bool committed = false;
    struct RollbackGuard {
        NativeDense* self;
        std::vector<WeightRef*>& refs;
        bool& committed;
        ~RollbackGuard() {
            if (!committed) {
                for (WeightRef* r : refs) r->hc_q8 = nullptr;
                self->release_native();
            }
        }
    } rollback{this, hc_refs_written, committed};
    try {
        const bool hc_q8 = hc_q8_env();
        const bool hc_q8_inject = hc_q8 && hc_q8_inject_env();
        const bool hc_stage_local = hc_q8 && hc_q8_stage_local();
        const bool q8_packed_on = strata::kernels::native_q8_0_packed_enabled();
        const bool q8_inplace_on = strata::kernels::native_q8_0_inplace_enabled() ||
                                   q8_tight_hip_auto_inplace(q8_packed_on);
        const bool manifest_on = strata::core::manifest::enabled();
        std::vector<Pending> pending;
        pending.reserve(512);
        struct UploadStream {
            cudaStream_t s = nullptr;
            UploadStream() {
                if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                    (void) cudaGetLastError();
                    s = nullptr;
                }
            }
            ~UploadStream() {
                // ShardUploads guards all work, including default-stream
                // fallback. Do not synchronize twice after success.
                if (s != nullptr) (void) cudaStreamDestroy(s);
            }
        } up_stream;
        // Host packing and quantization are serial producers. Every
        // upload from this slot is drained before either can reuse it.
        OverwriteScratch<uint8_t> q8_buf;
        OverwriteScratch<uint16_t> bf16_host;
        auto own_hc = [&](WeightRef& ref, DevicePtr p) {
            // Record the ref before attaching, and own the allocation
            // before handing it to an asynchronous producer.
            hc_refs_written.push_back(&ref);
            weights_.push_back(p.get());
            ref.hc_q8 = p.release();
        };
        std::unordered_set<const WeightRef*> seen;
        int max_in = 0;
        // A compact slab admitted during WeightTable's pre-upload step is
        // already resident, so account for it before projecting any budgets.
        uint64_t total = bytes_, hc_q8_bytes = 0, allocated = allocated_, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        const bool dense_27b_guard = qwen4_27b_dense_vram_guard_enabled();
        Qwen427BDenseConfig dense_guard_cfg{};
        dense_guard_cfg.enabled = dense_27b_guard;
        dense_guard_cfg.safe_hip_cap_mib = qwen4_27b_safe_hip_cap_mib();
        const Qwen427BDensePlanner dense_guard_planner(dense_guard_cfg);
        auto check_dense_vram_guard = [&](uint64_t next_alloc_bytes, const std::string& tname) -> bool {
            if (!dense_27b_guard) return true;
            const uint64_t projected_bytes =
                (next_alloc_bytes > (std::numeric_limits<uint64_t>::max)() - allocated)
                    ? (std::numeric_limits<uint64_t>::max)()
                    : (allocated + next_alloc_bytes);
            const double projected_mib = static_cast<double>(projected_bytes) / 1048576.0;
            if (!dense_guard_planner.can_fit_100pct_vram(projected_mib, 0.0)) {
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "native dense (Qwen4-27B 100%%-VRAM guard): %s would reach %.1f MiB (+ %.0f MiB HIP scratch), "
                              "exceeding Safe HIP Cap %.0f MiB",
                              tname.c_str(), projected_mib, dense_guard_cfg.hip_runtime_scratch_mib,
                              dense_guard_cfg.safe_hip_cap_mib);
                err = buf;
                return false;
            }
            return true;
        };
        auto per_layer = layer_bytes_;
        per_layer.reserve(64);
        auto account_layer = [&](const std::string& name, uint64_t bytes) {
            const int64_t layer = blk_layer_index(name);
            if (layer >= 0) {
                if (per_layer.size() <= (size_t)layer) per_layer.resize((size_t)layer + 1, 0);
                per_layer[(size_t)layer] += bytes;
            }
        };
        // Pack NativeDense projections into one contiguous 256 B-aligned slab (default on both CUDA and HIP;
        // STRATA_NATIVE_DENSE_ARENA=0 keeps per-matrix cudaMalloc). Packed mirrors and STRATA_HC_Q8 copies stay
        // per-matrix, so every byte `load` allocates is acknowledged in `allocated` or in the arena's granule.
        const char* const arena_env = std::getenv("STRATA_NATIVE_DENSE_ARENA");
        const bool arena_from_default = (arena_env == nullptr || arena_env[0] == '\0');
        bool arena_on = dense_arena_enabled_or_default(arena_env, /*default_on=*/true);
        DenseArena arena;
        DevicePtr arena_own;
        if (arena_on) {
            if (!dense_arena_plan_bytes(shards, table, include_ple_key, layer_lo, layer_hi, arena, err)) return false;
            if (arena.cap > 0) {
                const uint64_t slab_alloc = dense_arena_granule_bytes(arena.cap);
                if (!check_dense_vram_guard(slab_alloc, "native dense arena")) return false;
                void* raw = nullptr;
                const auto st = cudaMalloc(&raw, arena.cap);
                if (st != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "native dense: STRATA_NATIVE_DENSE_ARENA=1 arena alloc (%.1f MiB) declined (%s); falling back to per-matrix allocations\n",
                                 (double) arena.cap / 1048576.0, cudaGetErrorString(st));
                    arena_on = false;
                } else {
                    arena_own.reset(raw);
                    arena.bind(raw);
                    allocated += slab_alloc;
                    std::fprintf(stderr, "native dense: STRATA_NATIVE_DENSE_ARENA=1%s: %llu matrices packed into 1 arena (%.1f MiB slab)\n",
                                 arena_from_default ? " (default)" : "", (unsigned long long) arena.count,
                                 (double) arena.cap / 1048576.0);
                }
            }
        }
        const bool using_arena = arena_on && arena.base != nullptr;
        auto alloc_weight = [&](uint64_t n, void*& out_ptr, DevicePtr& own) -> cudaError_t {
            if (using_arena) {
                out_ptr = arena.carve(n);
                own.reset();
                return out_ptr != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
            }
            void* raw = nullptr;
            const auto st = cudaMalloc(&raw, n);
            if (st == cudaSuccess) {
                own.reset(raw);
                out_ptr = raw;
            }
            return st;
        };
        uint64_t split_count = 0, split_tensors = 0, actual_tensors = 0;
        bool split_tensors_declared = false;
        std::set<uint64_t> split_numbers;
        std::string split_architecture;
        struct Projection {
            const TensorInfo* tensor;
            WeightRef* ref;
            const uint8_t* source; // borrowed only until this shard drains
            bool supported;
        };
        std::vector<uint64_t> offsets;
        std::vector<Projection> projections;
        projections.reserve(256);
        for (const auto& path : shards) {
            offsets.clear();
            projections.clear();
            strata::GgufFile gguf(path, strata::GgufFile::Mapping::OnPayload);
            ShardUploads uploads{up_stream.s};
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            const auto* arch = gguf.get("general.architecture");
            if ((number && !strata::meta_is_int_type(number->type)) ||
                (count && !strata::meta_is_int_type(count->type)) ||
                (tensors && !strata::meta_is_int_type(tensors->type))) {
                err = "native dense: expected integer split metadata"; return false;
            }
            if (arch && !split_architecture.empty() &&
                (arch->type != strata::MetaType::STRING || arch->s != split_architecture)) {
                err = "native dense: inconsistent architecture between shards"; return false;
            }
            if (arch && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                split_architecture = arch->s;
                if (count && number && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors ? tensors->u : 0;
                    split_tensors_declared = tensors != nullptr;
                }
            } else if (split_architecture.empty() || !split_count || !count || !number ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       !strata::artifact::split_tensors_count_ok(split_tensors, split_tensors_declared,
                                                                 tensors != nullptr, tensors ? tensors->u : 0)) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            actual_tensors += gguf.tensors().size();
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            const auto& directory = gguf.tensors();
            // Ordered directories already give the next higher offset in O(1).
            // Fall back for arbitrary order, including ties: diagnose duplicates
            // before issuing any hints, just as in the original sorted walk.
            if (std::adjacent_find(directory.begin(), directory.end(), [](const auto& a, const auto& b) {
                    return a.offset >= b.offset;
                }) != directory.end()) {
                offsets.reserve(directory.size());
                for (const auto& tensor : directory) offsets.push_back(tensor.offset);
                std::sort(offsets.begin(), offsets.end());
                if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                    err = "native dense: tensor payload offsets overlap"; return false;
                }
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            if (gguf.file_size() < gguf.data_start()) {
                err = "native dense: truncated GGUF header"; return false;
            }
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            // Borrow only for this open shard, never across a reload. Keep order
            // and defer canonical-table errors until all payload spans validate.
            if (projections.capacity() < std::min<size_t>(directory.size(), 256))
                projections.reserve(std::min<size_t>(directory.size(), 256));
            for (size_t i = 0; i < directory.size(); ++i) {
                const auto& tensor = directory[i];
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                uint64_t limit = payload;
                if (offsets.empty()) {
                    if (i + 1 < directory.size()) limit = directory[i + 1].offset;
                } else {
                    const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                    if (next != offsets.end()) limit = *next;
                }
                if (bytes > limit - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                auto found = table.table_.find(tensor.name);
                auto* ref = found == table.table_.end() ? nullptr : &found->second;
                // Use a single support lookup and mapping resolution for the
                // hint, upload and optional packed mirror. No other stage's
                // matrix or --compat-bf16 key is faulted by the hint.
                const bool supported = ref && strata::kernels::native_mmvq_supported(tensor.type);
                const auto* source = supported && ref->quantized() ? gguf.tensor_data(tensor) : nullptr;
                projections.push_back({&tensor, ref, source, supported});
                if (source) strata::platform::advise_willneed(source, bytes);
            }
            for (const auto& projection : projections) {
                const auto& tensor = *projection.tensor;
                if (!projection.ref) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = *projection.ref;
                if (shards.size() > 1 && !seen.insert(&ref).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t q8_bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                    if (q8_bytes == 0) { err = "native dense: size overflow " + tensor.name; return false; }
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    if (!check_dense_vram_guard(using_arena ? 0 : alloc_bytes(q8_bytes), tensor.name)) return false;
                    q8_0_of_bf16_into((const uint16_t*) gguf.tensor_data(tensor), n, q8_buf);
                    if (q8_buf.size() != q8_bytes) { err = "native dense: Q8_0 staging overflow " + tensor.name; return false; }
                    void* data_ptr = nullptr;
                    DevicePtr data;
                    auto status = alloc_weight(q8_buf.size(), data_ptr, data);
                    if (status == cudaSuccess) {
                        status = uploads.copy(data_ptr, q8_buf.data(), q8_buf.size());
                        if (status == cudaSuccess) status = uploads.sync();
                    }
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8_buf.size();
                    if (!using_arena) allocated += alloc_bytes(q8_buf.size());
                    account_layer(tensor.name, q8_buf.size());
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8_buf.size(), data_ptr, std::move(data), DevicePtr(), false});
                    continue;
                }
                if (!projection.supported) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                if (dense_27b_guard && is_forbidden_iq2_gguf_type(tensor.type)) {
                    err = "native dense (Qwen4-27B Fixed-Baseline KLD guard): IQ2 quantization is forbidden for " +
                          tensor.name;
                    return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                if (bytes == 0) { err = "native dense: empty matrix " + tensor.name; return false; }
                const auto layout = q8_layout(tensor, ref, q8_inplace_on, q8_packed_on);
                const bool do_inplace = layout == Q8Layout::InPlace;
                const uint64_t copies = layout == Q8Layout::Mirror ? 2 : 1;
                const uint64_t single_alloc = alloc_bytes(bytes);
                const uint64_t guard_alloc =
                    using_arena
                        ? (copies == 2 ? single_alloc : 0)
                        : ((copies == 2 && single_alloc > (std::numeric_limits<uint64_t>::max)() / 2)
                               ? (std::numeric_limits<uint64_t>::max)()
                               : (single_alloc * copies));
                if (!check_dense_vram_guard(guard_alloc, tensor.name)) return false;
                void* data_ptr = nullptr;
                DevicePtr data;
                auto status = alloc_weight(bytes, data_ptr, data);
                if (status == cudaSuccess) {
                    if (do_inplace) {
                        q8_buf.resize(bytes);
                        strata::kernels::native_q8_0_pack_host(projection.source, q8_buf.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        status = uploads.copy(data_ptr, q8_buf.data(), bytes);
                        if (status == cudaSuccess) status = uploads.sync();
                    } else {
                        status = uploads.copy(data_ptr, projection.source, bytes);
                    }
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                const uint64_t ab = alloc_bytes(bytes);
                if (copies > 1 && (bytes > (std::numeric_limits<uint64_t>::max)() / copies ||
                                   (!using_arena && ab > (std::numeric_limits<uint64_t>::max)() / copies))) {
                    err = "native dense: byte count overflow for " + tensor.name;
                    return false;
                }
                const uint64_t total_add = bytes * copies;
                const uint64_t alloc_add = using_arena ? (copies > 1 ? ab : 0) : (ab * copies);
                total = (total > (std::numeric_limits<uint64_t>::max)() - total_add)
                            ? (std::numeric_limits<uint64_t>::max)()
                            : (total + total_add);
                allocated = (allocated > (std::numeric_limits<uint64_t>::max)() - alloc_add)
                                ? (std::numeric_limits<uint64_t>::max)()
                                : (allocated + alloc_add);
                account_layer(tensor.name, total_add);
                // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                DevicePtr packed;
                if (layout == Q8Layout::Mirror) {
                    q8_buf.resize(bytes);
                    strata::kernels::native_q8_0_pack_host(projection.source, q8_buf.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    void* packed_allocation = nullptr;
                    auto packed_status = cudaMalloc(&packed_allocation, bytes);
                    packed.reset(packed_allocation);
                    if (packed_status == cudaSuccess) {
                        packed_status = uploads.copy(packed.get(), q8_buf.data(), bytes);
                        if (packed_status == cudaSuccess) packed_status = uploads.sync();
                    }
                    if (packed_status != cudaSuccess) {
                        err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                        return false;
                    }
                }
                if (manifest_on) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::ggml_type_name((uint32_t) tensor.type), 1, bytes);
                    if (packed) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, bytes);
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, data_ptr, std::move(data), std::move(packed), do_inplace});
            }
            if (hc_q8)
                for (const auto& tensor : gguf.tensors()) {
                    const bool f32_inject = hc_q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    if (hc_stage_local && (outside(tensor.name) || !in_range(tensor.name))) {
                        if (tensor.shape[0] <= (uint64_t) (std::numeric_limits<int64_t>::max)() &&
                            tensor.shape[1] <= (uint64_t) (std::numeric_limits<int64_t>::max)()) {
                            hc_q8_skipped_bytes += q8_0_matrix_bytes((int64_t) tensor.shape[0], (int64_t) tensor.shape[1]);
                        }
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 % 32 != 0 ||
                        tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                    if (bytes == 0) { err = "native dense (STRATA_HC_Q8): size overflow " + tensor.name; return false; }
                    void* p = nullptr;
                    // A deferred mmap may throw; resolve it before the raw device allocation.
                    const auto* source = gguf.tensor_data(tensor);
                    if (f32_inject) q8_0_of_into((const float*) source, (uint64_t) ref.ne0 * (uint64_t) ref.ne1, q8_buf);
                    auto hc_st = cudaMalloc(&p, bytes);
                    DevicePtr data(p);
                    if (hc_st == cudaSuccess) {
                        own_hc(ref, std::move(data));
                        hc_st = uploads.copy(p, f32_inject ? q8_buf.data() : source, bytes);
                        if (hc_st == cudaSuccess && f32_inject) hc_st = uploads.sync();
                    }
                    if (hc_st != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    hc_q8_bytes += bytes;
                    allocated += alloc_bytes(bytes);
                    if (manifest_on) strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
            projections.clear();
            if (uploads.sync() != cudaSuccess) {
                err = "native dense: shard async upload sync failed";
                return false;
            }
        }
        if (!strata::artifact::split_full_set_tensors_ok(split_tensors, split_tensors_declared,
                                                        actual_tensors, split_numbers.size() == split_count)) {
            err = "native dense: the " + std::to_string(split_count) + " shards hold " + std::to_string(actual_tensors) +
                  " tensors, but split.tensors.count is " + std::to_string(split_tensors);
            return false;
        }
        if (manifest_on) {
            const char* v = std::getenv("STRATA_HC_Q8");
            strata::core::manifest::instance().path("dense", "hc_q8", hc_q8,
                hc_q8 ? "STRATA_HC_Q8=1"
                      : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                     : "off by default on this backend"));
        }
        if (hc_q8) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            WeightTable::Bf16Reader read_bf16(table);
            ShardUploads uploads{up_stream.s};
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 > (std::numeric_limits<int64_t>::max)() / ref.ne1 ||
                    ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                if (bytes == 0) { err = "native dense (STRATA_HC_Q8): size overflow " + name; return false; }
                const uint64_t nb = (uint64_t) ref.elements / 32;
                void* p = nullptr;
                const auto status = cudaMalloc(&p, bytes);
                DevicePtr data(p);
                if (status != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                own_hc(ref, std::move(data));
                if (skipped) {
                    if ((uint64_t)ref.elements > (std::numeric_limits<size_t>::max)() / 4) {
                        err = name + ": element count overflow"; return false;
                    }
                    bf16_host.resize((size_t)ref.elements);
                    if (!read_bf16.read_into(name, ref, bf16_host.data(), bf16_host.size(), err)) return false;
                    q8_0_of_bf16_into(bf16_host.data(), (uint64_t) bf16_host.size(), q8_buf);
                    if (uploads.copy(p, q8_buf.data(), bytes) != cudaSuccess ||
                        uploads.sync() != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                } else {
                    // The kernel may throw after enqueuing. Arm before
                    // calling so rollback drains before freeing its output.
                    uploads.dirty = true;
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, up_stream.s);
                }
                hc_q8_bytes += bytes;
                allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || uploads.sync() != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        // Allocate four independently aligned materialization views in
        // one slab, pending until all registrations and other checks finish.
        DevicePtr materialize;
        struct Events {
            cudaEvent_t events[2]{};
            ~Events() { for (auto event : events) if (event) (void) cudaEventDestroy(event); }
        } hc_events;
        int materialize_device = -1;
        size_t materialize_stride = 0;
        if (hc_q8) {
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                if (elems > ((std::numeric_limits<size_t>::max)() / 4 - 255) / 2) {
                    err = "native dense (STRATA_HC_Q8): scratch size overflow"; return false;
                }
                const size_t stride = ((size_t)elems * 2 + 255) & ~size_t{255};
                size_t existing_stride = 0;
                {
                    std::lock_guard<std::mutex> lock(g_hc_mu);
                    existing_stride = g_hc_stride[dev];
                }
                if (existing_stride) {
                    if (existing_stride < stride) {
                        err = "native dense (STRATA_HC_Q8): existing scratch is too small"; return false;
                    }
                } else {
                    void* slab = nullptr;
                    const auto status = cudaMalloc(&slab, 4 * stride);
                    materialize.reset(slab);
                    if (status != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                    for (auto& event : hc_events.events)
                        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                        }
                    materialize_device = dev;
                    materialize_stride = stride;
                }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // Register before publishing references. A late registry allocation
        // failure must not leave a borrowed pointer to a freed pending item.
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        if (q8_inplace_on || q8_packed_on) {
            for (const auto& item : pending) {
                if (item.inplace_packed) { ++inplace_count; inplace_bytes += item.bytes; }
                else if (item.packed) { ++packed_count; packed_bytes += item.bytes; }
            }
            packed_keys_.reserve(packed_count + inplace_count);
        }
        weights_.reserve(weights_.size() + pending.size() + packed_count + (arena_own ? 1 : 0));
        if (hc_q8_skipped != 0 && manifest_on)   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (packed_count || inplace_count) {
            try {
                for (auto& item : pending) {
                    if (!item.inplace_packed && !item.packed) continue;
                    strata::kernels::native_q8_0_packed_register(item.data,
                        item.inplace_packed ? item.data : item.packed.get(),
                        (int)item.ref->ne0, (int)item.ref->ne1);
                    packed_keys_.push_back(item.data);
                }
            } catch (...) {
                // Unregister while the pending device allocations are live.
                for (const void* key : packed_keys_) strata::kernels::native_q8_0_packed_unregister(key);
                packed_keys_.clear();
                throw;
            }
        }
        // No further allocations or throwing callbacks.
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        layer_bytes_ = std::move(per_layer);
        allocated_ = allocated;
        if (arena_own) weights_.push_back(arena_own.release());
        for (auto& item : pending) {
            item.ref->native_data = item.data;
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch_;
            if (item.packed) weights_.push_back(item.packed.release());
            if (item.owned) weights_.push_back(item.owned.release());
        }
        tensor_count_ = pending.size() + hc_refs_written.size();
        if (materialize) {
            const int dev = materialize_device;
            uint8_t* published = nullptr;
            {
                std::lock_guard<std::mutex> lock(g_hc_mu);
                if (g_hc_stride[dev] == 0) {
                    auto* base = static_cast<uint8_t*>(materialize.release());
                    for (int cls = 0; cls < 2; ++cls)
                        for (int slot = 0; slot < 2; ++slot)
                            g_hc_scratch[dev][cls][slot] = base + (cls * 2 + slot) * materialize_stride;
                    for (int slot = 0; slot < 2; ++slot) {
                        g_hc_ev[dev][slot] = hc_events.events[slot];
                        g_hc_ev_set[dev][slot] = false;
                        hc_events.events[slot] = nullptr;
                    }
                    g_hc_stride[dev] = materialize_stride;
                    published = base;
                }
            }
            if (published) {
                hc_materialize_ = published;
                hc_materialize_device_ = dev;
            }
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        if (hc_q8)
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        committed = true;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::load_exact_hc_q8(const std::vector<std::string>& shards, WeightTable& table, std::string& reason,
                                      bool compact, bool down) {
    namespace h = strata::kernels::hc_exact_q8;
    reason.clear();
    auto*& storage = down ? exact_hc_down_slab_ : exact_hc_up_slab_;
    if ((compact ? scratch_ != nullptr : scratch_ == nullptr) || storage || shards.empty() || (down && compact)) {
        reason = "exact HC view outside its load phase, unsupported, or already published";
        return false;
    }
    struct Source {
        strata::GgufFile* file{};
        const strata::TensorInfo* tensor{};
        WeightRef* dst{};
    };
    try {
        std::vector<std::unique_ptr<strata::GgufFile>> files;
        std::array<Source, h::kMatrices> sources{};
        for (const auto& path : shards) {
            auto file = std::make_unique<strata::GgufFile>(path, strata::GgufFile::Mapping::OnPayload);
            for (const auto& tensor : file->tensors()) {
                const size_t index = h::slot(tensor.name, down);
                if (index >= sources.size()) continue;
                const auto found = table.table_.find(tensor.name);
                if (sources[index].tensor || tensor.type != 8 || tensor.shape.size() != 2 ||
                    tensor.shape[0] != (down ? h::kOutput : h::kInput) ||
                    tensor.shape[1] != (down ? h::kInput : h::kOutput) ||
                    found == table.table_.end()) {
                    reason = "non-Q8_0, duplicate or incompatible source: " + tensor.name;
                    return false;
                }
                const uint64_t start = file->data_start(), size = file->file_size();
                if (start > size || tensor.offset > size - start ||
                    h::kMatrixBytes > size - start - tensor.offset) {
                    reason = "truncated Q8_0 source: " + tensor.name;
                    return false;
                }
                auto& w = found->second;
                const bool expected_storage = compact
                    ? !w.resident && !w.data && w.source_bf16_raw16 && w.src_bytes == h::kElements * sizeof(uint16_t)
                    : w.resident && w.data;
                if (w.kind != WeightKind::Bf16InF32 || !expected_storage || w.quantized() ||
                    w.codes_bytes || w.scales_bytes || w.offset_bytes || w.hc_fp16 || w.q8_scale ||
                    w.hc_q8 || (down ? w.hc_down_exact_q8 : w.hc_up_exact_q8) ||
                    w.ne0 != int64_t(down ? h::kOutput : h::kInput) || w.ne1 != int64_t(down ? h::kInput : h::kOutput) ||
                    w.elements != h::kElements || w.bytes != h::kElements * sizeof(uint16_t)) {
                    reason = "incompatible canonical BF16 matrix: " + tensor.name;
                    return false;
                }
                sources[index] = {file.get(), &tensor, &w};
            }
            files.push_back(std::move(file));
        }
        if (std::any_of(sources.begin(), sources.end(), [](const Source& s) { return !s.dst; })) {
            reason = down ? "an HC Down matrix of the 40-layer roster is absent"
                          : "an HC Up matrix of the 40-layer roster is absent";
            return false;
        }
        // The mirror proves against live BF16. Compact mode has not
        // uploaded any Up matrix, so use the validated raw16 span from the
        // same pack index as the ordinary loader and never transfer BF16.
        // A single slab bounds device allocations in both modes.
        WeightTable::Bf16Reader read_bf16(table);
        std::unique_ptr<uint16_t[]> canonical(new uint16_t[h::kElements]);
        void* ptr = nullptr;
        const auto alloc = cudaMalloc(&ptr, h::kSlabBytes);
        DevicePtr slab(ptr);
        if (alloc != cudaSuccess) {
            (void) cudaGetLastError();
            reason = "insufficient memory for the 170 MiB optional read slab";
            return false;
        }
        // Double-buffered planar scratch overlaps CPU encoding of matrix i+1 with async H2D DMA of matrix i.
        // Declared before ShardUploads so uploads drains every DMA before planar/slab destruct.
        std::unique_ptr<uint8_t[]> planar[2] = {
            std::unique_ptr<uint8_t[]>(new uint8_t[h::kMatrixBytes]),
            std::unique_ptr<uint8_t[]>(new uint8_t[h::kMatrixBytes]),
        };
        struct ExactUploadStream {
            cudaStream_t s = nullptr;
            ExactUploadStream() {
                if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                    (void) cudaGetLastError();
                    s = nullptr;
                }
            }
            ~ExactUploadStream() { if (s != nullptr) (void) cudaStreamDestroy(s); }
        } up_stream;
        struct SlotEvents {
            cudaEvent_t ev[2]{};
            bool pending[2]{false, false};
            ~SlotEvents() { for (auto e : ev) if (e) (void) cudaEventDestroy(e); }
        } slot_ev;
        for (auto& e : slot_ev.ev) {
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                e = nullptr;
            }
        }
        ShardUploads uploads{up_stream.s};
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto& source = sources[i];
            const size_t buf_idx = i & 1u;
            if (slot_ev.pending[buf_idx]) {
                cudaError_t wait_st = cudaSuccess;
                if (slot_ev.ev[buf_idx] != nullptr) {
                    wait_st = cudaEventQuery(slot_ev.ev[buf_idx]);
                    if (wait_st == cudaErrorNotReady) wait_st = cudaEventSynchronize(slot_ev.ev[buf_idx]);
                } else {
                    wait_st = uploads.sync();
                }
                if (wait_st != cudaSuccess) {
                    (void) cudaGetLastError();
                    reason = "compressed upload sync failed: " + source.tensor->name;
                    return false;
                }
                slot_ev.pending[buf_idx] = false;
            }
            if (compact) {
                if (!read_bf16.read_into(source.tensor->name, *source.dst, canonical.get(), h::kElements, reason)) return false;
            } else if (h::kElements > 0 && cudaMemcpy(canonical.get(), source.dst->data, h::kElements * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                reason = "canonical readback failed: " + source.tensor->name;
                return false;
            }
            const auto* mapped = source.file->tensor_data(*source.tensor);
            strata::platform::advise_willneed(mapped, h::kMatrixBytes);
            if (!h::encode_matching<true>(mapped, h::kMatrixBytes, canonical.get(), h::kElements,
                                          planar[buf_idx].get(), h::kMatrixBytes)) {
                reason = "source is not bit-exact BF16: " + source.tensor->name;
                return false;
            }
            if (uploads.copy(static_cast<uint8_t*>(slab.get()) + i * h::kMatrixBytes, planar[buf_idx].get(), h::kMatrixBytes) != cudaSuccess) {
                (void) cudaGetLastError();
                reason = "compressed upload failed: " + source.tensor->name;
                return false;
            }
            if (slot_ev.ev[buf_idx] != nullptr && cudaEventRecord(slot_ev.ev[buf_idx], up_stream.s) == cudaSuccess) {
                slot_ev.pending[buf_idx] = true;
            } else if (uploads.sync() != cudaSuccess) {
                (void) cudaGetLastError();
                reason = "compressed upload sync failed: " + source.tensor->name;
                return false;
            }
        }
        if (uploads.sync() != cudaSuccess) {
            (void) cudaGetLastError();
            reason = "compressed upload final sync failed";
            return false;
        }
        // Do all potentially throwing work before publishing any borrowed pointer.
        layer_bytes_.resize(std::max(layer_bytes_.size(), h::kLayers));
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) { (void) cudaGetLastError(); cur_dev = -1; }
        (down ? exact_hc_down_device_ : exact_hc_up_device_) = cur_dev;
        storage = slab.release();
        for (size_t i = 0; i < sources.size(); ++i) {
            auto& target = down ? sources[i].dst->hc_down_exact_q8 : sources[i].dst->hc_up_exact_q8;
            target = static_cast<const uint8_t*>(storage) + i * h::kMatrixBytes;
            layer_bytes_[i / 2] += h::kMatrixBytes;
        }
        bytes_ += h::kSlabBytes;
        allocated_ += alloc_bytes(h::kSlabBytes);
        if (compact) table.report_.hc_compact_up_elements = h::kElements;
        return true;
    } catch (const std::exception& e) {
        reason = e.what();
        return false;
    }
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    (void) shards;
    // Round-3 invariant lock: never auto-enable STRATA_HC_Q8=1 via setenv; BF16 HC stays default unless explicitly opted in.
    return false;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        const bool truncated = std::strchr(line, '\n') == nullptr && !std::feof(f);
        if (line[0] != '#' && std::sscanf(line, "%255s", name) == 1) {
            const std::string_view n(name);
            if (n.starts_with("blk.") && hc_q8_name_sv(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.emplace(n);
        }
        if (truncated) {
            int ch = 0;
            while ((ch = std::fgetc(f)) != EOF && ch != '\n') {}
        }
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.hc_fp16) return nullptr; // only a scoped prefiller view may materialize exact FP16
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr || w.elements <= 0 || w.elements % 32 != 0) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    if (dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = nullptr;
    cudaEvent_t wait_ev = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_hc_mu);
        buf = g_hc_scratch[dev][cls][slot];
        if (buf == nullptr || uint64_t(w.elements) > g_hc_stride[dev] / 2) return nullptr;
        if (cls == 0 && g_hc_ev_set[dev][slot]) wait_ev = g_hc_ev[dev][slot];
    }
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (wait_ev != nullptr) {
        if (cudaStreamWaitEvent((cudaStream_t) stream, wait_ev, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1) return;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (dev < 0 || dev >= 64) return;
    std::lock_guard<std::mutex> lock(g_hc_mu);
    if (g_hc_ev[dev][slot] == nullptr) return;
    if (cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream) == cudaSuccess) {
        g_hc_ev_set[dev][slot] = true;
    } else {
        (void) cudaGetLastError();
    }
}
} // namespace strata::core
