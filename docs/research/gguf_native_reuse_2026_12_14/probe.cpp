// A/B probe for the native GGUF startup paths. Linux + GNU ld --wrap + HIP 7.1 headers.
// No runtime or GPU. Only the linked native loaders and the GGUF reader are production code.
#include <cuda_runtime.h>
#include "gguf_fixture.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/platform/memory.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>

#ifdef NDEBUG
#error Compile the probe with assertions enabled.
#endif

using namespace strata;
static size_t opens, maps, unmaps, closes, allocations, buffers;
static void* embedding;
static struct {
    void* dst;
    const void* src;
    size_t bytes;
} dma;

void* operator new(size_t n) {
    ++allocations;
    auto* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

// Count direct reader calls in this executable, not libc/libstdc++ internals.
extern "C" {
int __real_open(const char*, int, ...);
int __real_close(int);
void* __real_mmap(void*, size_t, int, int, int, off_t);
int __real_munmap(void*, size_t);
int __wrap_open(const char* p, int f, ...) {
    assert(!(f & O_CREAT));
    ++opens;
    return __real_open(p, f);
}
int __wrap_close(int f) { ++closes; return __real_close(f); }
void* __wrap_mmap(void* p, size_t n, int a, int b, int c, off_t d) {
    ++maps;
    return __real_mmap(p, n, a, b, c, d);
}
int __wrap_munmap(void* p, size_t n) {
    assert(!dma.src);
    ++unmaps;
    return __real_munmap(p, n);
}
}

// Host doubles for exactly the fixture's HIP calls. Delay DMA until stream sync to
// detect a released mapping even when an immediate host memcpy would have succeeded.
hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetDeviceProperties(hipDeviceProp_t* t, int) { *t = {}; return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipPeekAtLastError() { return hipSuccess; }
hipError_t hipMalloc(void** d, size_t n) {
    *d = std::malloc(n);
    assert(*d);
    ++buffers;
    return hipSuccess;
}
hipError_t hipFree(void* d) {
    assert(!dma.src);
    if (d) --buffers;
    std::free(d);
    return hipSuccess;
}
hipError_t hipHostMalloc(void** d, size_t n, unsigned) {
    const auto status = hipMalloc(d, n);
    embedding = *d;  // default embedding path: mapped pinned memory
    return status;
}
hipError_t hipFreeHost(void* d) { return hipFree(d); }
hipError_t hipHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return hipSuccess; }
hipError_t hipMemGetInfo(size_t* f, size_t* t) { *f = *t = 1ull << 32; return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(&dma);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* d, const void* src, size_t n, hipMemcpyKind, hipStream_t) {
    assert(!dma.src);
    dma = {d, src, n};
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
    if (dma.src) {
        std::memcpy(dma.dst, dma.src, dma.bytes);
        dma = {};
    }
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t) { assert(!dma.src); return hipSuccess; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "mock"; }

namespace strata::platform {
void advise_willneed(const void*, uint64_t) {}
}
namespace strata::kernels {
bool embed_type_supported(int t) noexcept { return t == 8; }
size_t iq_row_bytes(int t, int64_t n) noexcept { assert(t == 8); return n / 32 * 34; }
bool native_mmvq_supported(int t) noexcept { return t == 8; }
size_t native_mmvq_weight_bytes(int t, int a, int b) { return iq_row_bytes(t, a) * b; }
size_t native_q8_1_bytes(int a, int b) { return a / 32 * 36 * b; }
size_t native_q8_1_il_bytes(int a, int b) { return a / 32 * 36 * b; }
bool native_q6_k_pack(const void*, int, int, const char*) { return false; }
bool native_q6_k_packed_enabled() { return false; }
bool native_q8_0_sm60_pack(const void*, int, int, const char*) { return false; }
void native_q8_0_sm60_release(const void*) {}
void native_q6_k_unpack(const void*) {}
bool lm_head_nt_stream_enabled() noexcept { return false; }
bool lm_head_wave32_opt_enabled() noexcept { return false; }
bool vhead_bitplane_enabled() { return false; }
BitplaneHeadHandle* vhead_bitplane_create(int, const void*, int, int) { return nullptr; }
void vhead_bitplane_destroy(BitplaneHeadHandle*) {}
size_t vhead_bitplane_bytes(const BitplaneHeadHandle*) { return 0; }
}  // namespace strata::kernels

constexpr int width = 2048, rows = 4, bytes = width / 32 * 34 * rows;
static std::vector<std::string> paths;
static std::string sidecar;

static void exact(const void* data, int seed) {
    assert(data);
    for (int i = 0; i < bytes; ++i)
        assert(static_cast<const uint8_t*>(data)[i] == fixture::pattern(seed, i));
}

static void write_fixture(const std::string& dir) {
    using namespace fixture;
    std::filesystem::create_directories(dir);
    auto a = split_keys(0, 2, 2000);
    const std::string p = "qwen4exp.";
    const std::vector<Kv> keys = {
        str("general.architecture", "qwen4exp"), u32(p + "block_count", 40), u32(p + "embedding_length", width),
        u32(p + "expert_count", 256), u32(p + "expert_used_count", 8), u32(p + "attention.head_count", 16),
        u32(p + "attention.head_count_kv", 2)};
    a.insert(a.end(), keys.begin(), keys.end());
    std::vector<Tensor> ts[2];
    ts[0].push_back({"token_embd.weight", {width, rows}, 8, 44});
    ts[0].push_back({"per_layer_token_embd.weight", {256}, 8, 33});
    ts[1].push_back({"output.weight", {width, rows}, 8, 55});
    ts[0].push_back({"blk.1.ple_key.weight", {width, rows}, 8, 11});
    ts[1].push_back({"blk.0.attn_qkv.weight", {width, rows}, 8, 12});
    ts[1].push_back({"blk.1.attn_qkv.weight", {width, rows}, 8, 13});
    ts[1].push_back({"blk.0.hc_attn_down.weight", {width, rows}, 8, 14});
    for (int i = 7; i < 2000; ++i)
        ts[i % 2].push_back({"dummy.blk." + std::to_string(i) + ".ffn_gate_exps.weight", {1}, 0, 12});
    write(paths[0], a, ts[0]);
    write(paths[1], split_keys(1, 2, 2000), ts[1]);
    write(dir + "/sidecar.gguf", {str("general.architecture", "strata-ple")},
          {{"per_layer_token_embd.weight", {width, rows}, 8, 45}});
    write(dir + "/extra.gguf", {str("general.architecture", "strata-embd")},
          {{"token_embd.weight", {width, rows}, 8, 22}});
}

static void reset_counts() { opens = maps = closes = unmaps = allocations = 0; }

static void snapshot(const char* where) {
    std::printf("%-22s open=%zu mmap=%zu new=%zu\n", where, opens, maps, allocations);
    assert(opens == closes && maps == unmaps && !dma.src);
}

static void run() {
    reset_counts();
    std::string err;
    // Model the selected probes only. The actual generate executable is NOT linked here.
#ifdef GGUF_REUSE
    GgufSplitValidation prior;
    {
        const auto model = GgufModel::native_preflight(paths);
        prior = model.validation();
        if (sidecar.empty()) assert(model.find("per_layer_token_embd.weight"));
    }
    if (!sidecar.empty()) {
        GgufFile pg(sidecar, GgufFile::Mapping::OnPayload);
        assert(pg.tensors().size() == 1);
    }
    { GgufFile f(paths[0], GgufFile::Mapping::OnPayload); assert(check_architecture(f).empty()); }
#else
    { GgufFile f(paths[0]); assert(model_family_runs(model_family(f))); }
    {
        const GgufModel model(paths);
        if (sidecar.empty()) assert(model.find("per_layer_token_embd.weight"));
    }
    { GgufFile pg(sidecar.empty() ? paths[0] : sidecar); assert(pg.tensors().size() >= 1); }
    { GgufFile f(paths[0]); assert(check_architecture(f).empty()); }
#endif
    snapshot("preflight+geometry");
    core::NativeEmbed e;
#ifdef GGUF_REUSE
    assert(e.load(paths, width, rows, err, &prior));
#else
    assert(e.load(paths, width, rows, err));
#endif
    exact(embedding, 44);
    snapshot("plus_embedding");
    std::set<std::string> skip;
    assert(core::NativeDense::served_names(paths, true, skip, err));
    assert(skip == std::set<std::string>({"blk.1.ple_key.weight", "blk.0.attn_qkv.weight", "blk.1.attn_qkv.weight"}));
    snapshot("plus_served_names");
    core::NativeHead h;
    for (int i = 0; i < 2; ++i) {
#ifdef GGUF_REUSE
        assert(h.load(paths, width, rows, err, -1, &prior));
#else
        assert(h.load(paths, width, rows, err));
#endif
        exact(h.weights(), 55);
        h.unload();
        snapshot(i ? "plus_restore" : "plus_head");
    }
}

static void check_prices() {
    // This test owns a non-const table. Stand in for the pack manifest only, not its price walker.
    core::WeightTable table;
    auto& model = const_cast<std::map<std::string, core::WeightRef>&>(table.all());
    for (auto name : {"blk.1.ple_key.weight", "blk.0.attn_qkv.weight", "blk.1.attn_qkv.weight", "blk.0.hc_attn_down.weight"}) {
        auto& v = model[name];
        v.ne0 = width;
        v.ne1 = rows;
        v.elements = width * rows;
        v.code_bits = 8;
    }
    reset_counts();
    std::string err;
    uint64_t out;
    for (int l = 0; l < 2; ++l) {
        for (bool ple : {false, true}) {
            assert(core::NativeDense::weight_bytes_for(paths, table, ple, l, l + 1, out, err));
            assert(out == bytes * (1 + ple));
        }
    }
    snapshot("4_weight_bytes_queries");
    std::set<std::string> names;
    assert(core::NativeDense::served_names(paths, false, names, err) && names.size() == 2);
    model.erase("blk.1.attn_qkv.weight");
    assert(!core::NativeDense::weight_bytes_for(paths, table, true, 0, 2, out, err));
    assert(err.find("absent from canonical table") != std::string::npos);
}

int main(int argc, char** argv) {
    assert(argc == 3);
    const std::string dir = argv[1], mode = argv[2];
    paths = {dir + "/main-00001-of-00002.gguf", dir + "/main-00002-of-00002.gguf"};
    if (mode == "create") {
        write_fixture(dir);
        return 0;
    }
    assert(mode == "sidecar" || mode == "inline");
    if (mode == "sidecar") sidecar = dir + "/sidecar.gguf";
    run();
    assert(buffers == 0);
    run();
    assert(buffers == 0);
    check_prices();
    std::string err;
    { core::NativeEmbed e; assert(e.load({dir + "/extra.gguf"}, width, rows, err)); exact(embedding, 22); }
    { core::NativeHead h; assert(!h.load({dir + "/extra.gguf"}, width, rows, err)); assert(!err.empty()); }
    assert(buffers == 0);
}
