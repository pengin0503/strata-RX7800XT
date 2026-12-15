#include "strata/core/native_dense.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <thread>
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

// Q01: Opt-in aligned slab allocator for same-lifetime NativeDense matrices.
// Guarded dynamically by STRATA_NATIVE_DENSE_SLAB (default OFF; zero static caching).
// Uses a shared 256-byte aligned offset plan across weight_bytes_for() and load().
constexpr uint64_t kSlabMatrixAlign = 256ull;

bool native_dense_slab_enabled() noexcept {
    const char* v = std::getenv("STRATA_NATIVE_DENSE_SLAB");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0;
}

struct SlabPlan {
    std::vector<uint64_t> offsets;
    uint64_t total_bytes = 0;

    bool add(uint64_t bytes, uint64_t& out_offset) {
        const uint64_t rem = total_bytes % kSlabMatrixAlign;
        const uint64_t pad = rem == 0 ? 0 : (kSlabMatrixAlign - rem);
        if (pad > (std::numeric_limits<uint64_t>::max)() - total_bytes) return false;
        const uint64_t off = total_bytes + pad;
        if (bytes > (std::numeric_limits<uint64_t>::max)() - off) return false;
        total_bytes = off + bytes;
        out_offset = off;
        offsets.push_back(off);
        return true;
    }

    uint64_t malloc_bytes() const noexcept {
        if (total_bytes == 0) return 0;
        const uint64_t rem = total_bytes % kSlabMatrixAlign;
        if (rem == 0) return total_bytes;
        const uint64_t pad = kSlabMatrixAlign - rem;
        if (total_bytes > (std::numeric_limits<uint64_t>::max)() - pad) return total_bytes;
        return total_bytes + pad;
    }

    uint64_t slab_alloc_bytes() const noexcept {
        const uint64_t mb = malloc_bytes();
        return mb == 0 ? 0 : alloc_bytes(mb);
    }
};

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
    if (cap_env != nullptr && cap_env[0] != '\0') {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(cap_env, &end, 10);
        if (end != cap_env && *end == '\0' && mib > 0 && mib <= 1048576ULL) {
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
    return name.rfind("blk.", 0) == 0 ? std::strtoll(name.c_str() + 4, nullptr, 10) : -1;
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
    return !(v != nullptr && v[0] == '1');
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    const char* v = std::getenv("STRATA_HC_Q8_INJECT");
    return v != nullptr && v[0] == '1';
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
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
    for (int j = 0; j < 32; ++j) {
        const float scaled = v[j] * id;
        const float clamped = std::isfinite(scaled) ? std::clamp(scaled, -127.0f, 127.0f) : 0.0f;
        o[2 + j] = (uint8_t) (int8_t) std::lround(clamped);
    }
}
void q8_0_of_into(const float* x, uint64_t n, std::vector<uint8_t>& out) {
    if (!x || n < 32) { out.clear(); return; }
    const uint64_t nb = n / 32;
    out.resize((size_t) (nb * 34));
    for (uint64_t b = 0; b < nb; ++b) quantize_q8_0_block(x + b * 32, out.data() + b * 34);
}
void q8_0_of_bf16_into(const uint16_t* x, uint64_t n, std::vector<uint8_t>& out) {
    if (!x || n < 32) { out.clear(); return; }
    const uint64_t nb = n / 32;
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
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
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
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
};
// Scope ends before the source mapping goes away. Stream creation can fail:
// nullptr then denotes a real (default) stream, not the absence of copies.
struct ShardUploads {
    cudaStream_t stream;
    bool dirty = false;
    cudaError_t copy(void* dst, const void* src, size_t bytes) {
        const auto status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
        if (status == cudaSuccess) dirty = true;
        return status;
    }
    cudaError_t sync() {
        if (!dirty) return cudaSuccess;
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
        const bool slab_on = native_dense_slab_enabled();
        std::set<const WeightRef*> seen;
        std::set<std::string> hc_seen;
        uint64_t total = 0;
        SlabPlan slab_plan;
        auto add_priced = [&](uint64_t b) -> bool {
            if (slab_on) {
                uint64_t off = 0;
                if (!slab_plan.add(b, off)) {
                    err = "native dense: slab size overflow";
                    return false;
                }
                return true;
            }
            total += alloc_bytes(b);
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
                            if (!add_priced(q8_0_matrix_bytes(found->second.ne0, found->second.ne1))) return false;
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
                    if (!add_priced(q8_0_matrix_bytes(ref.ne0, ref.ne1))) return false;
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
                if (!add_priced(strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1))) return false;
            }
        }
        if (hc_q8)   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 > 0 && ref.ne1 > 0 && ref.ne0 <= (std::numeric_limits<int64_t>::max)() / ref.ne1 &&
                    ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1)
                    if (!add_priced((uint64_t) ref.elements / 32 * 34)) return false;
            }
        out = slab_on ? slab_plan.slab_alloc_bytes() : total;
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
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    for (int d = 0; d < 64; ++d) {
        bool cleared_any = false;
        for (auto& cl : g_hc_scratch[d]) {
            for (void*& b : cl) {
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) {
                    b = nullptr;
                    cleared_any = true;
                }
            }
        }
        if (cleared_any) {
            bool any_left = false;
            for (const auto& cl : g_hc_scratch[d])
                for (void* b : cl)
                    if (b != nullptr) any_left = true;
            if (!any_left) {
                OnDevice on(d);
                for (int i = 0; i < 2; ++i) {
                    if (g_hc_ev[d][i] != nullptr) {
                        (void) cudaEventDestroy(g_hc_ev[d][i]);
                        g_hc_ev[d][i] = nullptr;
                    }
                    g_hc_ev_set[d][i] = false;
                }
            }
        }
    }
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
    allocated_ = 0;
    tensor_count_ = 0;
    slab_count_ = 0;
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
                self->release();
            }
        }
    } rollback{this, hc_refs_written, committed};
    try {
        const bool hc_q8 = hc_q8_env();
        const bool hc_q8_inject = hc_q8 && hc_q8_inject_env();
        const bool hc_stage_local = hc_q8 && hc_q8_stage_local();
        const bool q8_inplace_on = strata::kernels::native_q8_0_inplace_enabled();
        const bool q8_packed_on = strata::kernels::native_q8_0_packed_enabled();
        const bool manifest_on = strata::core::manifest::enabled();
        const bool slab_on = native_dense_slab_enabled();
        if (slab_on) {
            struct UploadStream {
                cudaStream_t s = nullptr;
                UploadStream() {
                    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                        (void) cudaGetLastError();
                        s = nullptr;
                    }
                }
                ~UploadStream() {
                    if (s != nullptr) {
                        (void) cudaStreamSynchronize(s);
                        (void) cudaStreamDestroy(s);
                    }
                }
            } up_stream;
            struct SlabProjPlan {
                size_t shard_idx;
                size_t tensor_idx;
                WeightRef* ref;
                int type;
                uint64_t bytes;
                uint64_t main_offset;
                uint64_t packed_offset;
                bool bf16_as_q8;
                bool do_inplace;
                bool do_packed;
            };
            struct SlabHcGgufPlan {
                size_t shard_idx;
                size_t tensor_idx;
                WeightRef* ref;
                uint64_t bytes;
                uint64_t main_offset;
                bool f32_inject;
            };
            struct SlabHcTablePlan {
                std::string name;
                WeightRef* ref;
                uint64_t bytes;
                uint64_t main_offset;
                bool skipped;
            };
            std::vector<std::unique_ptr<strata::GgufFile>> shard_files;
            shard_files.reserve(shards.size());
            std::vector<SlabProjPlan> proj_plans;
            proj_plans.reserve(512);
            std::vector<SlabHcGgufPlan> hc_gguf_plans;
            std::vector<SlabHcTablePlan> hc_table_plans;
            SlabPlan main_slab;
            SlabPlan packed_slab;
            std::set<const WeightRef*> seen;
            std::set<const WeightRef*> hc_seen_refs;
            int max_in = 0;
            uint64_t total = 0, hc_q8_bytes = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
            const bool dense_27b_guard = qwen4_27b_dense_vram_guard_enabled();
            Qwen427BDenseConfig dense_guard_cfg{};
            dense_guard_cfg.enabled = dense_27b_guard;
            dense_guard_cfg.safe_hip_cap_mib = qwen4_27b_safe_hip_cap_mib();
            const Qwen427BDensePlanner dense_guard_planner(dense_guard_cfg);
            std::vector<uint64_t> per_layer;
            per_layer.reserve(64);
            uint64_t split_count = 0, split_tensors = 0;
            std::set<uint64_t> split_numbers;
            bool have_architecture = false;

            // Pass 1: header-only validation and shared-offset slab planning across all shards (zero VRAM alloc/DMA).
            for (size_t s_idx = 0; s_idx < shards.size(); ++s_idx) {
                auto gguf_ptr = std::make_unique<strata::GgufFile>(shards[s_idx], strata::GgufFile::Mapping::OnPayload);
                const auto& gguf = *gguf_ptr;
                const auto* count = gguf.get("split.count");
                const auto* number = gguf.get("split.no");
                const auto* tensors = gguf.get("split.tensors.count");
                if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                    err = strata::check_engine_architecture(gguf);
                    if (!err.empty()) return false;
                    have_architecture = true;
                    if (count && number && tensors && number->u == 0 && count->u > 1) {
                        split_count = count->u;
                        split_tensors = tensors->u;
                    }
                } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                           count->u != split_count || number->u == 0 || number->u >= split_count ||
                           tensors->u != split_tensors) {
                    err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                    return false;
                }
                if (number && !split_numbers.insert(number->u).second) {
                    err = "native dense: duplicate split shard number"; return false;
                }
                const auto& directory = gguf.tensors();
                std::vector<uint64_t> offsets;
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
                if (gguf.file_size() < gguf.data_start()) {
                    err = "native dense: truncated GGUF header"; return false;
                }
                const uint64_t payload = gguf.file_size() - gguf.data_start();
                struct RawProj { size_t tensor_idx; WeightRef* ref; };
                std::vector<RawProj> shard_projs;
                shard_projs.reserve(std::min<size_t>(directory.size(), 256));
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
                    shard_projs.push_back({i, ref});
                }
                for (const auto& sp : shard_projs) {
                    const auto& tensor = directory[sp.tensor_idx];
                    if (!sp.ref) {
                        err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                    }
                    auto& ref = *sp.ref;
                    if (shards.size() > 1 && !seen.insert(&ref).second) {
                        err = "native dense: duplicate tensor " + tensor.name; return false;
                    }
                    if (ref.native_data) { err = "native dense: override already attached"; return false; }
                    if (bf16_as_q8_0(tensor, ref)) {
                        const uint64_t bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                        if (bytes == 0) { err = "native dense: size overflow " + tensor.name; return false; }
                        uint64_t off = 0;
                        if (!main_slab.add(bytes, off)) { err = "native dense: slab size overflow " + tensor.name; return false; }
                        max_in = (std::max)(max_in, (int) ref.ne0);
                        total += bytes;
                        proj_plans.push_back({s_idx, sp.tensor_idx, &ref, 8, bytes, off, 0, true, false, false});
                        continue;
                    }
                    if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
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
                    const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes(
                        tensor.type, (int) ref.ne0, (int) ref.ne1);
                    const bool do_inplace = q8_inplace_on && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                            strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                    const bool do_packed = !do_inplace && q8_packed_on && tensor.type == 8 &&
                                           tensor.name != "blk.1.ple_key.weight" &&
                                           strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1);
                    uint64_t off = 0, p_off = 0;
                    if (!main_slab.add(bytes, off)) { err = "native dense: slab size overflow " + tensor.name; return false; }
                    if (do_packed && !packed_slab.add(bytes, p_off)) {
                        err = "native dense: packed slab size overflow " + tensor.name; return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += bytes;
                    {
                        const int64_t layer = blk_layer_index(tensor.name);
                        if (layer >= 0) {
                            if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                            per_layer[(size_t) layer] += bytes;
                        }
                    }
                    proj_plans.push_back({s_idx, sp.tensor_idx, &ref, (int) tensor.type, bytes, off, p_off,
                                          false, do_inplace, do_packed});
                }
                if (hc_q8) {
                    for (size_t i = 0; i < directory.size(); ++i) {
                        const auto& tensor = directory[i];
                        const bool f32_inject = hc_q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                        if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                        if (hc_stage_local && (outside(tensor.name) || !in_range(tensor.name))) {
                            hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                            ++hc_q8_skipped;
                            continue;
                        }
                        auto found = table.table_.find(tensor.name);
                        if (found == table.table_.end() || found->second.hc_q8 != nullptr ||
                            !hc_seen_refs.insert(&found->second).second) continue;
                        auto& ref = found->second;
                        if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 % 32 != 0 ||
                            tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                            err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                        }
                        const uint64_t bytes = q8_0_matrix_bytes(ref.ne0, ref.ne1);
                        if (bytes == 0) { err = "native dense (STRATA_HC_Q8): size overflow " + tensor.name; return false; }
                        uint64_t off = 0;
                        if (!main_slab.add(bytes, off)) {
                            err = "native dense (STRATA_HC_Q8): slab size overflow " + tensor.name; return false;
                        }
                        hc_q8_bytes += bytes;
                        hc_gguf_plans.push_back({s_idx, i, &ref, bytes, off, f32_inject});
                    }
                }
                shard_files.push_back(std::move(gguf_ptr));
            }
            if (hc_q8) {
                for (auto& [name, ref] : table.table_) {
                    if (ref.hc_q8 != nullptr || hc_seen_refs.count(&ref) || name.rfind("blk.", 0) != 0 ||
                        !in_range(name) || !hc_q8_name(name) ||
                        !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                    const bool skipped = ref.data == nullptr;
                    if (skipped && ref.resident) continue;
                    if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 > (std::numeric_limits<int64_t>::max)() / ref.ne1 ||
                        ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 ||
                        (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                        err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                    }
                    const uint64_t bytes = ((uint64_t) ref.elements / 32) * 34;
                    uint64_t off = 0;
                    if (!main_slab.add(bytes, off)) {
                        err = "native dense (STRATA_HC_Q8): slab size overflow " + name; return false;
                    }
                    hc_q8_bytes += bytes;
                    hc_table_plans.push_back({name, &ref, bytes, off, skipped});
                }
            }
            if (proj_plans.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
            const uint64_t main_alloc_priced = main_slab.slab_alloc_bytes();
            if (dense_27b_guard) {
                const double projected_mib = static_cast<double>(main_alloc_priced) / 1048576.0;
                if (!dense_guard_planner.can_fit_100pct_vram(projected_mib, 0.0)) {
                    char buf[320];
                    std::snprintf(buf, sizeof buf,
                                  "native dense (Qwen4-27B 100%%-VRAM guard): slab would reach %.1f MiB (+ %.0f MiB HIP scratch), "
                                  "exceeding Safe HIP Cap %.0f MiB",
                                  projected_mib, dense_guard_cfg.hip_runtime_scratch_mib,
                                  dense_guard_cfg.safe_hip_cap_mib);
                    err = buf;
                    return false;
                }
            }
            // Single cudaMalloc per same-lifetime slab (plus Q8_1 scratch).
            void* main_raw = nullptr;
            auto slab_st = cudaMalloc(&main_raw, (size_t) main_slab.malloc_bytes());
            DevicePtr main_slab_mem(main_raw);
            if (slab_st != cudaSuccess) {
                err = std::string("native dense slab alloc: ") + cudaGetErrorString(slab_st); return false;
            }
            DevicePtr packed_slab_mem;
            if (packed_slab.malloc_bytes() > 0) {
                void* packed_raw = nullptr;
                const auto pst = cudaMalloc(&packed_raw, (size_t) packed_slab.malloc_bytes());
                packed_slab_mem.reset(packed_raw);
                if (pst != cudaSuccess) {
                    err = std::string("native dense packed slab alloc: ") + cudaGetErrorString(pst); return false;
                }
            }
            void* scratch_raw = nullptr;
            const auto scr_st = cudaMalloc(&scratch_raw, strata::kernels::native_q8_1_bytes(max_in));
            DevicePtr scratch(scratch_raw);
            if (scr_st != cudaSuccess) {
                err = std::string("native dense scratch: ") + cudaGetErrorString(scr_st); return false;
            }

            // Pass 2: upload shard by shard into aligned slab offsets, unmapping each shard after its sync.
            auto* const main_base = static_cast<uint8_t*>(main_slab_mem.get());
            auto* const packed_base = static_cast<uint8_t*>(packed_slab_mem.get());
            std::vector<uint8_t> pack_host;
            std::vector<uint8_t> q8_buf;
            std::vector<uint16_t> bf16_host;
            size_t proj_cur = 0, hc_cur = 0;
            for (size_t s_idx = 0; s_idx < shard_files.size(); ++s_idx) {
                auto& gguf = *shard_files[s_idx];
                const auto& directory = gguf.tensors();
                // Issue read-ahead hints for this shard's quantized projections before copying.
                for (size_t k = proj_cur; k < proj_plans.size() && proj_plans[k].shard_idx == s_idx; ++k) {
                    const auto& p = proj_plans[k];
                    if (!p.bf16_as_q8) {
                        const auto& tensor = directory[p.tensor_idx];
                        strata::platform::advise_willneed(gguf.tensor_data(tensor), p.bytes);
                    }
                }
                {
                    ShardUploads uploads{up_stream.s};
                    while (proj_cur < proj_plans.size() && proj_plans[proj_cur].shard_idx == s_idx) {
                        const auto& p = proj_plans[proj_cur++];
                        const auto& tensor = directory[p.tensor_idx];
                        uint8_t* dst = main_base + p.main_offset;
                        cudaError_t status = cudaSuccess;
                        if (p.bf16_as_q8) {
                            const uint64_t n = (uint64_t) p.ref->ne0 * (uint64_t) p.ref->ne1;
                            q8_0_of_bf16_into((const uint16_t*) gguf.tensor_data(tensor), n, q8_buf);
                            status = uploads.copy(dst, q8_buf.data(), q8_buf.size());
                            if (status == cudaSuccess) status = uploads.sync();
                            if (status == cudaSuccess) {
                                std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                             tensor.name.c_str());
                            }
                        } else if (p.do_inplace) {
                            pack_host.resize((size_t) p.bytes);
                            strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), pack_host.data(),
                                                                   (int) p.ref->ne0, (int) p.ref->ne1);
                            status = uploads.copy(dst, pack_host.data(), (size_t) p.bytes);
                            if (status == cudaSuccess) status = uploads.sync();
                        } else {
                            status = uploads.copy(dst, gguf.tensor_data(tensor), (size_t) p.bytes);
                        }
                        if (status != cudaSuccess) {
                            err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                        }
                        if (p.do_packed) {
                            pack_host.resize((size_t) p.bytes);
                            strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), pack_host.data(),
                                                                   (int) p.ref->ne0, (int) p.ref->ne1);
                            auto pst = uploads.copy(packed_base + p.packed_offset, pack_host.data(), (size_t) p.bytes);
                            if (pst == cudaSuccess) pst = uploads.sync();
                            if (pst != cudaSuccess) {
                                err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(pst);
                                return false;
                            }
                        }
                        if (manifest_on) {
                            strata::core::manifest::instance().tensors("dense", strata::ggml_type_name((uint32_t) p.type), 1, p.bytes);
                            if (p.do_packed) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, p.bytes);
                        }
                    }
                    if (manifest_on) {
                        const char* v = std::getenv("STRATA_HC_Q8");
                        strata::core::manifest::instance().path("dense", "hc_q8", hc_q8,
                            hc_q8 ? "STRATA_HC_Q8=1"
                                  : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                                 : "off by default on this backend"));
                    }
                    while (hc_cur < hc_gguf_plans.size() && hc_gguf_plans[hc_cur].shard_idx == s_idx) {
                        const auto& h = hc_gguf_plans[hc_cur++];
                        const auto& tensor = directory[h.tensor_idx];
                        uint8_t* dst = main_base + h.main_offset;
                        const auto* source = gguf.tensor_data(tensor);
                        if (h.f32_inject) q8_0_of_into((const float*) source, (uint64_t) h.ref->ne0 * (uint64_t) h.ref->ne1, q8_buf);
                        auto hc_st = uploads.copy(dst, h.f32_inject ? q8_buf.data() : source, (size_t) h.bytes);
                        if (hc_st == cudaSuccess && h.f32_inject) hc_st = uploads.sync();
                        if (hc_st != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                        }
                        strata::core::manifest::instance().tensors("dense_hc_q8_copy", h.f32_inject ? "F32->Q8_0" : "Q8_0", 1, h.bytes);
                    }
                    if (uploads.sync() != cudaSuccess) {
                        err = "native dense: shard async upload sync failed";
                        return false;
                    }
                }
                // Release this shard's mmap immediately after its DMA completes.
                shard_files[s_idx].reset();
            }
            if (!hc_table_plans.empty()) {
                for (const auto& h : hc_table_plans) {
                    uint8_t* dst = main_base + h.main_offset;
                    if (h.skipped) {
                        if (!table.read_bf16_host(h.name, bf16_host, err)) return false;
                        q8_0_of_bf16_into(bf16_host.data(), (uint64_t) bf16_host.size(), q8_buf);
                        if (cudaMemcpyAsync(dst, q8_buf.data(), (size_t) h.bytes, cudaMemcpyHostToDevice, up_stream.s) != cudaSuccess ||
                            cudaStreamSynchronize(up_stream.s) != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8) upload " + h.name; return false;
                        }
                    } else {
                        const uint64_t nb = (uint64_t) h.ref->elements / 32;
                        strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) h.ref->data, dst, (int64_t) nb, up_stream.s);
                    }
                }
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(up_stream.s) != cudaSuccess) {
                    err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
                }
            }
            if (hc_q8) {
                uint64_t elems = 0;
                for (const auto& h : hc_gguf_plans)
                    if (h.ref->data == nullptr) elems = (std::max)(elems, (uint64_t) h.ref->elements);
                for (const auto& h : hc_table_plans)
                    if (h.ref->data == nullptr) elems = (std::max)(elems, (uint64_t) h.ref->elements);
                int dev = 0;
                if (elems != 0 && elems <= (std::numeric_limits<size_t>::max)() / 2 &&
                    cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                    for (int c = 0; c < 2; ++c)
                        for (int i = 0; i < 2; ++i) {
                            void* b = nullptr;
                            if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) {
                                err = "native dense (STRATA_HC_Q8): scratch alloc"; return false;
                            }
                            weights_.push_back(b);
                            g_hc_scratch[dev][c][i] = b;
                        }
                    for (int i = 0; i < 2; ++i)
                        if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                            for (int j = 0; j < i; ++j) {
                                if (g_hc_ev[dev][j] != nullptr) {
                                    (void) cudaEventDestroy(g_hc_ev[dev][j]);
                                    g_hc_ev[dev][j] = nullptr;
                                }
                                g_hc_ev_set[dev][j] = false;
                            }
                            err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                        }
                }
            }

            // Atomic commit: publish interior slab pointers into WeightRefs and register packed keys,
            // while storing ONLY the base slab pointer(s) in weights_ so release() never double-frees.
            uint64_t packed_bytes = 0, inplace_bytes = 0;
            size_t packed_count = 0, inplace_count = 0;
            for (const auto& p : proj_plans) {
                uint8_t* ptr = main_base + p.main_offset;
                p.ref->native_data = ptr;
                p.ref->native_type = p.type;
                p.ref->native_bytes = p.bytes;
                p.ref->native_q8_1 = scratch.get();
                if (p.do_inplace) {
                    strata::kernels::native_q8_0_packed_register(ptr, ptr, (int) p.ref->ne0, (int) p.ref->ne1);
                    packed_keys_.push_back(ptr);
                    inplace_bytes += p.bytes;
                    ++inplace_count;
                } else if (p.do_packed) {
                    uint8_t* pptr = packed_base + p.packed_offset;
                    strata::kernels::native_q8_0_packed_register(ptr, pptr, (int) p.ref->ne0, (int) p.ref->ne1);
                    packed_keys_.push_back(ptr);
                    packed_bytes += p.bytes;
                    ++packed_count;
                }
            }
            for (const auto& h : hc_gguf_plans) {
                h.ref->hc_q8 = main_base + h.main_offset;
                hc_refs_written.push_back(h.ref);
            }
            for (const auto& h : hc_table_plans) {
                h.ref->hc_q8 = main_base + h.main_offset;
                hc_refs_written.push_back(h.ref);
            }
            weights_.push_back(main_slab_mem.release());
            slab_count_ = 1;
            if (packed_slab_mem) {
                weights_.push_back(packed_slab_mem.release());
                slab_count_ = 2;
            }
            tensor_count_ = proj_plans.size() + hc_gguf_plans.size() + hc_table_plans.size();
            if (packed_count)
                std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                             packed_count, packed_bytes / 1048576.0);
            if (inplace_count)
                std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                             inplace_count, inplace_bytes / 1048576.0);
            scratch_ = scratch.release();
            bytes_ = total + hc_q8_bytes;
            layer_bytes_ = std::move(per_layer);
            allocated_ = main_alloc_priced;
            std::fprintf(stderr,
                         "native dense: STRATA_NATIVE_DENSE_SLAB=1 packed %zu tensors into %zu slab(s) "
                         "(payload %.1f MiB, slab %.1f MiB, priced %.1f MiB)\n",
                         tensor_count_, slab_count_, (double) bytes_ / 1048576.0,
                         (double) main_slab.malloc_bytes() / 1048576.0, (double) allocated_ / 1048576.0);
            if (hc_q8_skipped != 0 && manifest_on)
                strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
            if (hc_q8)
                std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                             (double) hc_q8_bytes / 1073741824.0);
            committed = true;
            return true;
        }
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
                if (s != nullptr) {
                    (void) cudaStreamSynchronize(s);
                    (void) cudaStreamDestroy(s);
                }
            }
        } up_stream;
        std::vector<uint8_t> pack_host;
        std::vector<uint8_t> q8_buf;
        std::vector<uint16_t> bf16_host;
        std::set<const WeightRef*> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        const bool dense_27b_guard = qwen4_27b_dense_vram_guard_enabled();
        Qwen427BDenseConfig dense_guard_cfg{};
        dense_guard_cfg.enabled = dense_27b_guard;
        dense_guard_cfg.safe_hip_cap_mib = qwen4_27b_safe_hip_cap_mib();
        const Qwen427BDensePlanner dense_guard_planner(dense_guard_cfg);
        auto check_dense_vram_guard = [&](uint64_t next_alloc_bytes, const std::string& tname) -> bool {
            if (!dense_27b_guard) return true;
            const double projected_mib = static_cast<double>(allocated + next_alloc_bytes) / 1048576.0;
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
        std::vector<uint64_t> per_layer;
        per_layer.reserve(64);
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path, strata::GgufFile::Mapping::OnPayload);
            ShardUploads uploads{up_stream.s};
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            const auto& directory = gguf.tensors();
            // Ordered directories already give the next higher offset in O(1).
            // Fall back for arbitrary order, including ties: diagnose duplicates
            // before issuing any hints, just as in the original sorted walk.
            std::vector<uint64_t> offsets;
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
            struct Projection { const TensorInfo* tensor; WeightRef* ref; };
            std::vector<Projection> projections;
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
                projections.push_back({&tensor, ref});
            }
            // R05: sliding-window WILLNEED lookahead bounded by the unified startup budget
            // instead of advising every projection in the shard up front.
            std::vector<uint64_t> proj_advised(projections.size(), 0);
            size_t advise_cursor = 0;
            auto advance_willneed_window = [&]() {
                while (advise_cursor < projections.size() && strata::platform::willneed_budget_remaining() > 0) {
                    const auto& p = projections[advise_cursor];
                    if (p.ref && p.ref->quantized() && strata::kernels::native_mmvq_supported(p.tensor->type)) {
                        const uint64_t pbytes = strata::tensor_payload_bytes(*p.tensor);
                        const uint64_t granted = strata::platform::advise_willneed_budgeted(
                            gguf.tensor_data(*p.tensor), pbytes);
                        proj_advised[advise_cursor] = granted;
                        if (granted < pbytes) break;   // window full: resume after next upload consumes bytes
                    }
                    ++advise_cursor;
                }
            };
            struct DenseWillneedGuard {
                const std::vector<uint64_t>& advised;
                size_t& consumed_up_to;
                ~DenseWillneedGuard() {
                    for (size_t k = consumed_up_to; k < advised.size(); ++k)
                        strata::platform::willneed_consume(advised[k]);
                }
            };
            size_t consumed_cursor = 0;
            DenseWillneedGuard willneed_guard{proj_advised, consumed_cursor};
            for (size_t pi = 0; pi < projections.size(); ++pi) {
                advance_willneed_window();
                const auto& projection = projections[pi];
                struct ItemConsume {
                    const std::vector<uint64_t>& advised;
                    size_t idx;
                    size_t& cursor;
                    ~ItemConsume() {
                        strata::platform::willneed_consume(advised[idx]);
                        cursor = idx + 1;
                    }
                } item_consume{proj_advised, pi, consumed_cursor};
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
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    q8_0_of_bf16_into((const uint16_t*) gguf.tensor_data(tensor), n, q8_buf);
                    if (!check_dense_vram_guard(alloc_bytes(q8_buf.size()), tensor.name)) return false;
                    void* allocation = nullptr;
                    auto status = cudaMalloc(&allocation, q8_buf.size());
                    DevicePtr data(allocation);
                    if (status == cudaSuccess) {
                        status = uploads.copy(data.get(), q8_buf.data(), q8_buf.size());
                        if (status == cudaSuccess) status = uploads.sync();
                    }
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8_buf.size();
                    allocated += alloc_bytes(q8_buf.size());
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8_buf.size(), std::move(data), DevicePtr()});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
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
                if (!check_dense_vram_guard(alloc_bytes(bytes), tensor.name)) return false;
                const bool do_inplace = q8_inplace_on && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                        strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, bytes);
                DevicePtr data(allocation);
                if (status == cudaSuccess) {
                    if (do_inplace) {
                        pack_host.resize(bytes);
                        strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), pack_host.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        status = uploads.copy(data.get(), pack_host.data(), bytes);
                        if (status == cudaSuccess) status = uploads.sync();
                    } else {
                        status = uploads.copy(data.get(), gguf.tensor_data(tensor), bytes);
                    }
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                allocated += alloc_bytes(bytes);
                {
                    const int64_t layer = blk_layer_index(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += bytes;
                    }
                }
                // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                DevicePtr packed;
                if (!do_inplace && q8_packed_on && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                    pack_host.resize(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), pack_host.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    void* packed_allocation = nullptr;
                    auto packed_status = cudaMalloc(&packed_allocation, bytes);
                    packed.reset(packed_allocation);
                    if (packed_status == cudaSuccess) {
                        packed_status = uploads.copy(packed.get(), pack_host.data(), bytes);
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
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), std::move(packed), do_inplace});
            }
            if (manifest_on) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_q8,
                    hc_q8 ? "STRATA_HC_Q8=1"
                          : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                         : "off by default on this backend"));
            }
            if (hc_q8)
                for (const auto& tensor : gguf.tensors()) {
                    const bool f32_inject = hc_q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    if (hc_stage_local && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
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
                    if (hc_st == cudaSuccess) {
                        hc_st = uploads.copy(p, f32_inject ? q8_buf.data() : source, bytes);
                        if (hc_st == cudaSuccess && f32_inject) hc_st = uploads.sync();
                    }
                    if (hc_st != cudaSuccess) {
                        if (p) cudaFree(p);
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    hc_refs_written.push_back(&ref);
                    weights_.push_back(p);
                    hc_q8_bytes += bytes;
                    allocated += alloc_bytes(bytes);
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
            if (uploads.sync() != cudaSuccess) {
                err = "native dense: shard async upload sync failed";
                return false;
            }
        }
        if (hc_q8) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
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
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                weights_.push_back(p);
                if (skipped) {
                    if (!table.read_bf16_host(name, bf16_host, err)) return false;
                    q8_0_of_bf16_into(bf16_host.data(), (uint64_t) bf16_host.size(), q8_buf);
                    if (cudaMemcpyAsync(p, q8_buf.data(), bytes, cudaMemcpyHostToDevice, up_stream.s) != cudaSuccess ||
                        cudaStreamSynchronize(up_stream.s) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                } else {
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, up_stream.s);
                }
                ref.hc_q8 = p;
                hc_refs_written.push_back(&ref);
                hc_q8_bytes += bytes;
                allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(up_stream.s) != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && elems <= (std::numeric_limits<size_t>::max)() / 2 &&
                cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                for (int c = 0; c < 2; ++c)
                    for (int i = 0; i < 2; ++i) {
                        void* b = nullptr;
                        if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                        weights_.push_back(b);
                        g_hc_scratch[dev][c][i] = b;
                    }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        for (int j = 0; j < i; ++j) {
                            if (g_hc_ev[dev][j] != nullptr) {
                                (void) cudaEventDestroy(g_hc_ev[dev][j]);
                                g_hc_ev[dev][j] = nullptr;
                            }
                            g_hc_ev_set[dev][j] = false;
                        }
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch.get();
            if (item.inplace_packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.data.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                inplace_bytes += item.bytes;
                ++inplace_count;
            } else if (item.packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.packed.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                packed_bytes += item.bytes;
                ++packed_count;
                weights_.push_back(item.packed.release());
            }
            weights_.push_back(item.data.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        layer_bytes_ = std::move(per_layer);
        allocated_ = allocated;
        tensor_count_ = weights_.size() - packed_keys_.size();
        slab_count_ = 0;
        if (hc_q8_skipped != 0 && manifest_on)   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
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
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr || w.elements <= 0 || w.elements % 32 != 0) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    if (dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1) return;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
