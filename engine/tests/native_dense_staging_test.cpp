// Production NativeDense + WeightTable, deferred host copies and recorded GGUF read-ahead.
#include "core/gguf_fixture.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cmath>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;
static std::vector<int> hints;
static int pack_mode = 0, registered = 0, support_queries = 0, registry_owner = -1;
static bool reject_second = false;
static bool hc_kernel = false, fail_hc_kernel = false;

namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
void advise_willneed(int, uint64_t, uint64_t) {}
void advise_willneed(const void* ptr, uint64_t bytes) {
    if (bytes != 1088 && bytes != strata::kernels::hc_exact_q8::kMatrixBytes) std::abort();
    hints.push_back(*static_cast<const uint8_t*>(ptr));
}
} // namespace strata::platform

namespace strata::kernels {
bool native_mmvq_supported(int type) noexcept { ++support_queries; return type == 8; }
size_t native_mmvq_weight_bytes(int, int x, int y) { return size_t(x / 32) * y * 34; }
size_t native_q8_1_bytes(int x, int y) { return size_t(x / 32) * y * 36; }
bool native_q8_0_packed_enabled() { return pack_mode == 1; }
bool native_q8_0_inplace_enabled() { return pack_mode == 2; }
bool native_q8_0_packed_eligible(int, int) { return true; }
bool native_q8_0_inplace_eligible(int, int) { return true; }
void native_q8_0_pack_host(const void* input, void* output, int x, int y) {
    // A distinguishable, full-size mock transform, not a kernel oracle.
    const auto* bytes = static_cast<const uint8_t*>(input);
    std::reverse_copy(bytes, bytes + x / 32 * y * 34, static_cast<uint8_t*>(output));
}
void native_q8_0_packed_register(const void* key, const void* packed, int, int) {
    if ((key == packed) != (pack_mode == 2)) std::abort();
    if (reject_second && registered == 1) throw std::runtime_error("mock registry failure");
    registry_owner = staging_mock::device;
    ++registered;
}
void native_q8_0_packed_unregister(const void*) { if (staging_mock::device != registry_owner) std::abort(); --registered; }
void fused_gr_quantize_q8_0(const uint16_t* src, uint8_t* dst, int64_t blocks, void* stream) {
    if (!hc_kernel) std::abort();
    // Model a submitted GPU operation that launched work before throwing.
    if (cudaMemcpyAsync(dst, src, blocks * 34, cudaMemcpyHostToDevice, stream) != cudaSuccess) std::abort();
    if (fail_hc_kernel) throw std::runtime_error("mock HC kernel launch failure");
}
void fused_gr_dequant_q8_0(const uint8_t*, uint16_t* dst, int64_t blocks, void*) {
    if (!hc_kernel) std::abort();
    std::fill_n(dst, blocks * 32, uint16_t{});
}
} // namespace strata::kernels

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #x, err.c_str()); return 1; } } while (0)

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    std::string err;
#if defined(_WIN32)
    _putenv_s("STRATA_NATIVE_DENSE_ARENA", "0");
#else
    setenv("STRATA_NATIVE_DENSE_ARENA", "0", 1);
#endif
    const fs::path dir = fs::temp_directory_path() / ("strata-native-staging-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    const auto& g = strata::core::kCompiledGeometry;
    const std::vector<fixture::Kv> arch{
        fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", g.n_layers),
        fixture::u32("qwen4exp.embedding_length", g.n_embd), fixture::u32("qwen4exp.expert_count", g.n_expert),
        fixture::u32("qwen4exp.expert_used_count", g.n_expert_used), fixture::u32("qwen4exp.attention.head_count", g.n_head),
        fixture::u32("qwen4exp.attention.head_count_kv", g.n_head_kv)};
    const std::string q = "blk.0.attn_qkv.weight", key = "blk.1.ple_key.weight", k = "blk.2.attn_k.weight";
    const std::vector<fixture::Tensor> ts{{q, {256,4}, 8, 1}, {key, {256,4}, 8, 2}, {k, {256,4}, 8, 3}};
    const auto path = (dir / "model.gguf").string();
    const std::vector<std::string> shards{path};
    const auto written = fixture::write(path, arch, ts);
    std::ofstream(dir / "dense.bin", std::ios::binary) << std::string(2048, 'a');
    const std::string shape = " 0 0 0 0 0 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
    std::vector<uint8_t> arena(2048);
    NativeDense dense;
    WeightTable table;
    auto prepare = [&](bool bf16) {
        std::ofstream(dir / "index.txt") << "# align 256 pool 2048 tensors 3\n" << q << shape << k << shape
            << key << (bf16 ? " 0 4 0 2048 0 2048 256 4 0 0 0 0 0 0 0 0 0 0\n" : shape);
        hints.clear();
        dense.release();
        std::set<std::string> skip;
        uint64_t pool = 0;
        return NativeDense::served_names(shards, true, skip, err) && skip.size() == 3 &&
            NativeDense::keep_unquantized_ple_key(dir.string(), skip, err) && skip.count(key) == !bf16 &&
            WeightTable::pool_bytes(dir.string(), pool, err, &skip) && pool == (bf16 ? 2048u : 0u) &&
            table.load(dir.string(), arena.data(), pool, err, &skip);
    };
    auto exact = [&](const std::string& name, int seed) {
        const auto* ref = table.find(name);
        if (!ref || !ref->native_data || ref->native_bytes != 1088) return false;
        const auto* p = static_cast<const uint8_t*>(ref->native_data);
        for (size_t i = 0; i < ref->native_bytes; ++i) if (p[i] != fixture::pattern(seed, i)) return false;
        return true;
    };
    NativeDense::set_layer_range(0, 1);
    for (bool bf16 : {true, false}) {
        CHECK(prepare(bf16));
        uint64_t price = 0;
        CHECK(NativeDense::weight_bytes_for(shards, table, true, 0, 1, price, err));
        support_queries = 0;
        CHECK(dense.load(shards, table, err, true));
        CHECK(support_queries == 2); // one per eligible tensor; no repeat for the hint and upload
        CHECK(price == dense.allocated_bytes() && price == (bf16 ? 1 : 2) * 1088u);
        CHECK(staging_mock::queue.empty() && exact(q, 1) && !table.find(k)->native_data);
        CHECK(bf16 ? table.find(key)->data == arena.data() && !table.find(key)->native_data : exact(key, 2));
        std::vector<int> expected{fixture::pattern(1, 0)};
        if (!bf16) expected.push_back(fixture::pattern(2, 0));
        std::printf("BF16 pack key=%d: %zu hints, %zu uploads\n", bf16, hints.size(), dense.tensor_count());
        CHECK(hints == expected);
        // An incomplete original roster is not an exact candidate. No readback,
        // upload or ordinary BF16 pointer changes may precede that rejection.
        if (bf16) {
            const auto original = dense.allocated_bytes();
            const auto copies_before = staging_mock::copies;
            const auto sync_copies_before = staging_mock::sync_copies;
            const auto* canonical = table.find(key)->data;
            CHECK(canonical != nullptr);
            CHECK(!dense.load_exact_hc_up(shards, table, err));
            CHECK(err == "an HC Up matrix of the 40-layer roster is absent");
            CHECK(dense.allocated_bytes() == original && staging_mock::copies == copies_before &&
                  staging_mock::sync_copies == sync_copies_before);
            CHECK(table.find(key)->data == canonical && !table.find(q)->hc_up_exact_q8);
            CHECK(!dense.load_exact_hc_down(shards, table, err));
            CHECK(err == "an HC Down matrix of the 40-layer roster is absent");
            CHECK(dense.allocated_bytes() == original && staging_mock::copies == copies_before &&
                  staging_mock::sync_copies == sync_copies_before);
            CHECK(table.find(key)->data == canonical && !table.find(q)->hc_down_exact_q8);
        }
    }
    // Explicit reload applies its own range even to the otherwise replicated PLE key.
    CHECK(prepare(false));
    CHECK(dense.load(shards, table, err, true, 0, 1));
    CHECK(!table.find(key)->native_data && exact(q, 1) && hints.size() == 1);

    // The last tensor is out-of-stage, but a bad payload must still fail before any upload.
    CHECK(prepare(false));
    fixture::write(path, arch, ts, 1);
    const auto copies = staging_mock::copies;
    CHECK(!dense.load(shards, table, err, true) && err == "native dense: truncated payload " + k);
    CHECK(staging_mock::copies == copies && !table.find(q)->native_data);
    fixture::write(path, arch, ts);
    // Keep tensor names and sizes unchanged. Exercise both the strictly
    // increasing fast path and the unsorted-offset fallback.
    auto offset = [&](size_t index, uint64_t value) {
        const auto bytes = fs::file_size(path);
        std::string raw(bytes, '\0');
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.read(raw.data(), raw.size());
        auto at = raw.find(ts[index].name) + ts[index].name.size() + 4 + 2 * 8 + 4;
        f.seekp(at);
        f.write(reinterpret_cast<const char*>(&value), 8);
    };
    offset(1, 32);
    CHECK(!dense.load(shards, table, err, true) && err == "native dense: overlapping payload " + q);
    offset(1, written.offsets[1]);
    offset(0, written.offsets[2]);
    offset(2, written.offsets[0]);
    CHECK(prepare(false));
    CHECK(dense.load(shards, table, err, true) && exact(q, 3) && exact(key, 2));
    CHECK(prepare(false));
    offset(1, 32);
    CHECK(!dense.load(shards, table, err, true) && err == "native dense: overlapping payload " + k);
    offset(1, 0);
    CHECK(!dense.load(shards, table, err, true) && err == "native dense: tensor payload offsets overlap");
    // Two valid split shards with a duplicate projection. Pricing counts it
    // once, but upload rejects it and rolls back the first shard.
    auto first = arch;
    for (const auto& kv : fixture::split_keys(0, 2, 4)) first.push_back(kv);
    const auto second = (dir / "second.gguf").string();
    fixture::write(path, first, ts);
    fixture::write(second, fixture::split_keys(1, 2, 4), {ts.front()});
    CHECK(prepare(false));
    const std::vector<std::string> split{path, second};
    uint64_t split_price = 0;
    CHECK(NativeDense::weight_bytes_for(split, table, true, 0, 1, split_price, err) && split_price == 2176);
    CHECK(!dense.load(split, table, err, true) && err == "native dense: duplicate tensor " + q);
    CHECK(!table.find(q)->native_data && staging_mock::queue.empty());

    // Replicated architectures must agree even if a foreign shard's geometry happens
    // to fit. Reject bad field types instead of interpreting their zero-initialized .u.
    auto later = fixture::split_keys(1, 2, 4);
    later.push_back(fixture::str("general.architecture", "glimmer"));
    fixture::write(second, later, {ts.front()});
    CHECK(!dense.load(split, table, err, true) && err.find("inconsistent architecture") != std::string::npos);
    later.back() = fixture::str("general.architecture", "qwen4exp");
    later[0] = fixture::str(later[0].key, "1");
    fixture::write(second, later, {ts.front()});
    CHECK(!dense.load(split, table, err, true) && err.find("integer split metadata") != std::string::npos);
    // Omitted total is valid when omitted consistently; use a metadata-only
    // second shard to keep the real upload and rollback oracle exercised.
    first.pop_back();
    later = fixture::split_keys(1, 2, 4);
    later.pop_back();
    fixture::write(path, first, ts);
    fixture::write(second, later, {});
    CHECK(prepare(false));
    CHECK(dense.load(split, table, err, true) && exact(q, 1) && exact(key, 2));
    CHECK(prepare(false));

    // A later error in the SAME shard must drain earlier DMA before unmapping.
    fixture::write(path, arch, {ts.front(), {"blk.0.attn_k.weight", {256,4}, 8, 3}});
    staging_mock::fail_stream = true;
    const auto syncs = staging_mock::syncs;
    // Nothing of ours enqueued: a foreign-only shard on the default stream
    // must neither synchronize unrelated work nor suppress validation.
    NativeDense::set_layer_range(3, 4);
    CHECK(!dense.load(shards, table, err, true));
    CHECK(err == "native dense: no supported GDN/QSA matrices in supplied shards");
    CHECK(staging_mock::syncs == syncs);
    NativeDense::set_layer_range(0, 1);
    CHECK(!dense.load(shards, table, err, true));
    CHECK(err == "native dense: tensor absent from canonical table: blk.0.attn_k.weight");
    CHECK(!table.find(q)->native_data && staging_mock::queue.empty());
    CHECK(staging_mock::syncs == syncs + 1);
    staging_mock::fail_stream = false;
    NativeDense::set_layer_range(-1, -1);
    fixture::write(path, arch, ts);
    CHECK(dense.load(shards, table, err, true) && exact(q, 1) && exact(key, 2) && exact(k, 3));
    // Alternate Q8 reordering and BF16 conversion at equal size. A
    // registry allocation can fail after all uploads have succeeded.
    const std::string gate = "blk.1.attn_gate.weight";
    dense.release();
    const auto gate_file = fixture::write(path, arch, {ts.front(), {gate, {256,4}, 30, 0}, ts.back()});
    // Compare the real native upload to the former scalar lround oracle.
    // d=1 exposes signed half-way boundaries; other blocks cover zeros,
    // reciprocal overflow, non-finite values and normal mixed scales.
    std::array<uint16_t, 1024> raw{};
    std::array<uint8_t, 1088> quantized{};
    for (size_t b = 0; b < 32; ++b) {
        float values[32], amax = 0;
        for (size_t i = 0; i < 32; ++i) {
            uint32_t u = uint32_t((b * 1097 + i * 317) & 0xffff) << 16;
            if (b == 0 || b == 1) {
                float x = i == 0 ? 127.f : (float(i) - 16.5f) * (b ? -1.f : 1.f);
                std::memcpy(&u, &x, 4);
            } else if (b == 2) u = i % 2 ? 0x80000000u : 0;
            else if (b == 3) u = 0x00010000u;
            else if (b == 4 && i < 3) u = i == 0 ? 0x7f800000u : i == 1 ? 0xff800000u : 0x7fc00000u;
            raw[b * 32 + i] = uint16_t(u >> 16);
            std::memcpy(values + i, &u, 4);
            if (std::isfinite(values[i])) amax = std::max(amax, std::fabs(values[i]));
        }
        const float d = amax / 127.f, inv = d == 0 ? 0.f : 1.f / d;
        const auto scale = strata::kernels::f16_from_f32(d);
        std::memcpy(quantized.data() + b * 34, &scale, 2);
        for (size_t i = 0; i < 32; ++i) {
            const float x = values[i] * inv;
            quantized[b * 34 + 2 + i] = std::isfinite(x) ? uint8_t(std::lround(std::clamp(x, -127.f, 127.f))) : 0;
        }
    }
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(gate_file.data_start + gate_file.offsets[1]);
        CHECK(f.write(reinterpret_cast<const char*>(raw.data()), raw.size() * sizeof(uint16_t)));
    }
    std::ofstream(dir / "index.txt") << "# align 256 pool 2048 tensors 3\n" << q << shape << k << shape
        << gate << " 0 4 0 2048 0 2048 256 4 0 0 0 0 0 0 0 0 0 0\n";
    const std::set<std::string> skip{q, k};
    for (int mode : {1, 2}) {
        pack_mode = mode;
        CHECK(table.load(dir.string(), arena.data(), arena.size(), err, &skip));
        reject_second = true;
        CHECK(!dense.load(shards, table, err, false) && err == "native dense: mock registry failure");
        CHECK(!registered && !table.find(q)->native_data && !table.find(k)->native_data &&
              !table.find(gate)->native_data && !dense.allocated_bytes());
        reject_second = false;
        CHECK(dense.load(shards, table, err, false) && registered == 2);
        CHECK(table.find(gate)->native_type == 8 && staging_mock::queue.empty());
        CHECK(table.find(gate)->native_data && table.find(gate)->native_bytes == quantized.size());
        CHECK(!std::memcmp(table.find(gate)->native_data, quantized.data(), quantized.size()));
        // Two actual packed copies are not free. In-place packing replaces
        // the native projection; the BF16 conversion is one physical matrix.
        uint64_t predicted = 0;
        CHECK(NativeDense::weight_bytes_for(shards, table, false, 0, 3, predicted, err));
        const uint64_t actual_payload = (mode == 1 ? 5u : 3u) * 1088u;
        CHECK(predicted == actual_payload && dense.allocated_bytes() == predicted);
        CHECK(dense.weight_bytes() == actual_payload && dense.bytes_in(0, 3) == actual_payload);
        CHECK(dense.bytes_in(1, 2) == 1088u);
        for (const auto& name : {q, k}) {
            const auto* data = static_cast<const uint8_t*>(table.find(name)->native_data);
            for (size_t i = 0; i < 1088; ++i)
                CHECK(data[i] == fixture::pattern(name == q ? 1 : 3, mode == 1 ? i : 1087-i));
        }
        dense.release();
        CHECK(!registered);
    }
    pack_mode = 0;
#if !defined(_WIN32)
    // One skipped HC projection from GGUF; the other uses the resident
    // pack and a kernel on the default-stream fallback.
    const std::string hc_down = "blk.0.hc_ffn_down.weight", hc_up = "blk.0.hc_ffn_up.weight";
    fixture::write(path, arch, {ts.front(), {hc_down, {256,4}, 8, 0}});
    std::ofstream(dir / "index.txt") << "# align 256 pool 4096 tensors 3\n" << q << shape
        << hc_down << " 0 4 0 2048 0 2048 256 4 0 0 0 0 0 0 0 0 0 0\n"
        << hc_up << " 0 4 0 2048 2048 2048 256 4 0 0 0 0 0 0 0 0 0 0\n";
    const std::set<std::string> skip_hc{q, hc_down};
    CHECK(table.load(dir.string(), arena.data(), arena.size(), err, &skip_hc));
    CHECK(setenv("STRATA_HC_Q8", "1", 1) == 0);
    hc_kernel = fail_hc_kernel = staging_mock::fail_stream = true;
    const auto before = staging_mock::syncs;
    CHECK(!dense.load(shards, table, err, false) && err == "native dense: mock HC kernel launch failure");
    CHECK(staging_mock::queue.empty() && staging_mock::syncs > before);
    CHECK(!table.find(q)->native_data && !table.find(hc_down)->hc_q8 && !table.find(hc_up)->hc_q8);
    fail_hc_kernel = staging_mock::fail_stream = false;
    CHECK(cudaSetDevice(2) == cudaSuccess);
    CHECK(dense.load(shards, table, err, false));
    const auto* ref = table.find(hc_down);
    std::array<const uint16_t*, 4> views{};
    for (int i = 0; i < 4; ++i) {
        views[i] = NativeDense::hc_bf16_view(*ref, nullptr, i % 2, i / 2);
        CHECK(views[i] != nullptr);
        if (i) CHECK(views[i] == views[0] + i * 1024);
    }
    CHECK(cudaSetDevice(1) == cudaSuccess);
    const auto prior_destroyed = staging_mock::events_destroyed;
    dense.release();
    int restored = -1;
    CHECK(cudaGetDevice(&restored) == cudaSuccess && restored == 1 &&
          staging_mock::events_destroyed == prior_destroyed + 2);
    CHECK(cudaSetDevice(2) == cudaSuccess);
    auto skipped = *ref;
    CHECK(!NativeDense::hc_bf16_view(skipped, nullptr, 0, 0));
    CHECK(cudaSetDevice(0) == cudaSuccess);
    // Both HC projections skipped. Cover a short read after growing the
    // host staging, then a retry and all blocks of the parallel producer.
    fixture::write(path, arch, {ts.front()});
    std::ofstream(dir / "index.txt") << "# align 256 pool 67584 tensors 3\n" << q << shape
        << hc_down << " 0 4 0 2048 0 2048 256 4 0 0 0 0 0 0 0 0 0 0\n"
        << hc_up << " 0 4 2048 65536 2048 65536 256 128 0 0 0 0 0 0 0 0 0 0\n";
    const std::set<std::string> no_hc{q, hc_down, hc_up};
    CHECK(table.load(dir.string(), nullptr, 0, err, &no_hc));
    CHECK(!dense.load(shards, table, err, false));
    CHECK(staging_mock::queue.empty() && !table.find(hc_up)->hc_q8 && !table.find(hc_down)->hc_q8);
    {
        std::vector<uint16_t> bf(1024 + 32768, uint16_t{0xbf80}); // -1
        std::fill_n(bf.data(), 1024, uint16_t{0x3f80});          // +1
        std::ofstream(dir / "dense.bin", std::ios::binary).write((const char*)bf.data(), bf.size() * 2);
    }
    CHECK(dense.load(shards, table, err, false));
    const auto scale = strata::kernels::f16_from_f32(1.0f / 127.0f);
    for (const auto& name : {hc_down, hc_up}) {
        const auto* ref = table.find(name);
        const auto* data = static_cast<const uint8_t*>(ref->hc_q8);
        CHECK(data);
        for (int b = 0; b < ref->elements / 32; ++b) {
            CHECK(std::memcmp(data + b * 34, &scale, 2) == 0);
            for (int i = 2; i < 34; ++i) CHECK(data[b * 34 + i] == (name == hc_down ? 127 : 129));
        }
    }
    dense.release();
    CHECK(unsetenv("STRATA_HC_Q8") == 0);
    hc_kernel = false;
#endif
#if defined(__linux__)
    // The real compact loader, complete geometry and real pack-file offsets,
    // but sparse zero inputs and a mock device. The 80th tensor fails first;
    // no partially populated table escapes. Retry with the original bytes.
    {
        namespace h = strata::kernels::hc_exact_q8;
        const size_t matrix = h::kElements * sizeof(uint16_t);
        const size_t canonical = h::kMatrices * matrix;
        const auto sparse = (dir / "compact.gguf").string();
        const std::vector<std::string> shards{ sparse };
        std::vector<fixture::Tensor> tensors{{q, {256,4}, 8, 0}};
        std::set<std::string> skip{q};
        std::ofstream index(dir / "index.txt");
        index << "# align 256 pool " << canonical + 256 << " tensors 82\n"
              << q << shape
              << "kept 0 0 " << canonical << " 1 " << canonical << " 1 1 1 0 0 0 0 0 0 0 0 0 0\n";
        size_t slot = 0;
        for (size_t l = 0; l < h::kLayers; ++l)
            for (auto* role : {".hc_attn_up.weight", ".hc_ffn_up.weight"}) {
                const auto name = "blk." + std::to_string(l) + role;
                CHECK(h::slot(name) == slot);
                skip.insert(name);
                tensors.push_back({name, {h::kInput, h::kOutput}, 8, 0});
                index << name << " 0 4 " << slot * matrix << " " << matrix << " "
                      << slot * matrix << " " << matrix << " " << h::kInput << " " << h::kOutput
                      << " 0 0 0 0 0 0 0 0 0 0\n";
                ++slot;
            }
        index.close();
        fixture::write(sparse, arch, tensors, 0, true);
        const auto bin = dir / "dense.bin";
        {
            std::ofstream f(bin, std::ios::binary | std::ios::trunc);
            f.seekp((std::streamoff) canonical);
            f.put(42);
            CHECK(bool(f));
        }
        auto mutate = [&](char value) {
            std::fstream f(bin, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp((std::streamoff) canonical - 1);
            f.put(value);
            return bool(f);
        };
        uint64_t sized = 0;
        CHECK(WeightTable::pool_bytes(dir.string(), sized, err, &skip) && sized == 256);
        std::vector<uint8_t> arena(sized, 0xa5);
        WeightTable compact_table;
        NativeDense compact_dense;
        struct State { NativeDense& dense; const std::vector<std::string>& shards; } state{compact_dense, shards};
        const WeightTable::BeforeUpload setup{&state, [](void* ptr, WeightTable& staged, std::string& reason) {
            auto& state = *static_cast<State*>(ptr);
            return state.dense.load_exact_hc_up(state.shards, staged, reason, true);
        }};
        // The input buffer is overwrite-only. A partial pack read must
        // fail closed without inspecting its unwritten tail.
        fs::resize_file(bin, matrix - 1);
        CHECK(!compact_table.load(dir.string(), arena.data(), sized, err, &skip, false, &setup));
        CHECK(err == "blk.0.hc_attn_up.weight: short read" && compact_table.all().empty() &&
              !compact_dense.allocated_bytes() && arena[0] == 0xa5);
        {
            std::fstream f(bin, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp((std::streamoff)canonical);
            f.put(42);
            CHECK(bool(f));
        }
        CHECK(mutate(1));
        const auto prior_copies = staging_mock::copies;
        const auto prior_readback = staging_mock::sync_device_to_host;
        CHECK(!compact_table.load(dir.string(), arena.data(), sized, err, &skip, false, &setup));
        CHECK(err == "source is not bit-exact BF16: blk.39.hc_ffn_up.weight");
        CHECK(compact_table.all().empty() && compact_dense.allocated_bytes() == 0);
        // Successfully proved matrices may have filled the private slab; no
        // layer or ordinary arena write may escape the rejected transaction.
        CHECK(staging_mock::copies == prior_copies + h::kMatrices - 1 &&
              staging_mock::queue.empty() && staging_mock::sync_device_to_host == prior_readback &&
              arena[0] == 0xa5);
        CHECK(mutate(0));
        const auto upload0 = staging_mock::copies;
        const auto sync_upload0 = staging_mock::sync_host_to_device;
        CHECK(compact_table.load(dir.string(), arena.data(), sized, err, &skip, false, &setup));
        CHECK(compact_table.report().arena_bytes == sized && arena[0] == 42 &&
              compact_table.report().hc_up_view_elements() == h::kElements);
        CHECK(compact_dense.allocated_bytes() == h::kSlabBytes &&
              staging_mock::copies - upload0 == h::kMatrices + 1 && staging_mock::queue.empty() &&
              staging_mock::sync_host_to_device == sync_upload0 &&
              staging_mock::sync_device_to_host == prior_readback);
        const auto* start = compact_table.find("blk.0.hc_attn_up.weight")->hc_up_exact_q8;
        CHECK(start != nullptr && !(reinterpret_cast<uintptr_t>(start) & 15u));
        for (const auto& t : tensors) if (t.name != q) {
            const auto* w = compact_table.find(t.name);
            CHECK(w && !w->data && !w->resident && w->hc_up_exact_q8 == start + h::slot(t.name) * h::kMatrixBytes);
        }
        // A rejected ordinary stage must not free the previously admitted
        // exact slab while its WeightRefs still point into it.
        CHECK(!compact_dense.load(shards, compact_table, err, false, 1, 2));
        CHECK(err == "native dense: no supported GDN/QSA matrices in supplied shards");
        CHECK(compact_dense.allocated_bytes() == h::kSlabBytes &&
              compact_table.find("blk.0.hc_attn_up.weight")->hc_up_exact_q8 == start);
        CHECK(compact_dense.load(shards, compact_table, err, false));
        CHECK(compact_dense.weight_bytes() == h::kSlabBytes + 1088 && compact_dense.bytes_in(39, 40) == h::kMatrixBytes * 2);
        std::puts("compact HC: verified all 80 matrices, no canonical DMA, late mismatch rolled back");
    }
#endif
    // STRATA_NATIVE_DENSE_ARENA (default on): all three pending projections are carved from one 256 B-aligned
    // slab, priced exactly by weight_bytes_for, while their contents stay byte-exact.
    {
        pack_mode = 0;
        fixture::write(path, arch, ts);
        CHECK(prepare(false));
#if defined(_WIN32)
        _putenv_s("STRATA_NATIVE_DENSE_ARENA", "1");
#else
        setenv("STRATA_NATIVE_DENSE_ARENA", "1", 1);
#endif
        uint64_t arena_price = 0;
        CHECK(NativeDense::weight_bytes_for(shards, table, true, 0, 3, arena_price, err));
        CHECK(dense.load(shards, table, err, true));
        const uint64_t slab = 2ull << 20;  // 3 * align_up(1088, 256) = 3840 B fits one 2 MiB driver granule
        CHECK(arena_price == slab && dense.allocated_bytes() == slab);
        CHECK(exact(q, 1) && exact(key, 2) && exact(k, 3));
        const auto* qp = static_cast<const uint8_t*>(table.find(q)->native_data);
        const auto* keyp = static_cast<const uint8_t*>(table.find(key)->native_data);
        const auto* kp = static_cast<const uint8_t*>(table.find(k)->native_data);
        CHECK(qp && keyp && kp);
        CHECK((reinterpret_cast<uintptr_t>(qp) & 255u) == 0 &&
              (reinterpret_cast<uintptr_t>(keyp) & 255u) == 0 &&
              (reinterpret_cast<uintptr_t>(kp) & 255u) == 0);
        const std::set<uintptr_t> offsets{reinterpret_cast<uintptr_t>(qp) - reinterpret_cast<uintptr_t>(qp),
                                          reinterpret_cast<uintptr_t>(keyp) - reinterpret_cast<uintptr_t>(qp),
                                          reinterpret_cast<uintptr_t>(kp) - reinterpret_cast<uintptr_t>(qp)};
        CHECK((offsets == std::set<uintptr_t>{0, 1280, 2560}));
        dense.release();
        // A STRATA_Q8_PACKED mirror stays a per-matrix allocation outside the slab; pricing and load both add it.
        pack_mode = 1;
        CHECK(prepare(false));
        uint64_t packed_price = 0;
        CHECK(NativeDense::weight_bytes_for(shards, table, true, 0, 3, packed_price, err));
        CHECK(dense.load(shards, table, err, true));
        CHECK(packed_price == slab + 2 * 1088u && dense.allocated_bytes() == packed_price);
        CHECK(registered == 2 && exact(q, 1) && exact(key, 2) && exact(k, 3));
        CHECK(cudaSetDevice(7) == cudaSuccess);
        dense.release();
        CHECK(staging_mock::device == 7 && registered == 0);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        pack_mode = 0;
#if defined(_WIN32)
        _putenv_s("STRATA_NATIVE_DENSE_ARENA", "0");
#else
        setenv("STRATA_NATIVE_DENSE_ARENA", "0", 1);
#endif
        std::puts("native dense arena: one contiguous slab, exact price, byte-exact matrices");
    }
#ifdef __linux__
    // Header-backed placement replay. Every possible Q/K/V/O stage of 72 layers must
    // price exactly as the original independent directory walk, including its mirror.
    {
        using Clock = std::chrono::steady_clock;
        constexpr int layers=72;
        std::vector<fixture::Tensor> directory;
        std::set<std::string> skip;
        std::ofstream index(dir/"index.txt");
        index << "# align 256 pool 2048 tensors " << layers*4+1 << "\n";
        auto append = [&](int64_t l,const char* role) {
            const auto name="blk."+std::to_string(l)+"."+role+".weight";
            directory.push_back({name,{256,4},8,1}); skip.insert(name);
            index << name << shape;
        };
        for(int l=0;l<layers;++l)
            for(auto role:{"attn_q","attn_k","attn_v","attn_output"}) append(l,role);
        constexpr int64_t sparse_layer = int64_t{1}<<40;
        append(sparse_layer,"attn_q");
        index.close();
        fixture::write(path,arch,directory);
        CHECK(table.load(dir.string(),nullptr,0,err,&skip));
        pack_mode=1;
        // Optional benchmark: let the GGUF reader cache a cold-created fixture's
        // header under the same stable-file policy used for installed artifacts.
        if (argc>1 && std::string_view(argv[1])=="--warm-pricing") std::this_thread::sleep_for(std::chrono::seconds(4));
        strata::core::DenseStagePrice prices;
        const auto start=Clock::now();
        CHECK(NativeDense::prepare_stage_price(shards,table,false,prices,err));
        std::vector<uint64_t> results;
        for(int lo=0;lo<layers;++lo) for(int hi=lo+1;hi<=layers;++hi) {
            uint64_t packed=0;
            CHECK(prices.quote(lo,hi,packed));
            CHECK(packed==uint64_t(hi-lo)*4*1088*2);
            results.push_back(packed);
        }
        const auto prepared_us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        const auto baseline=Clock::now();
        size_t cursor=0;
        for(int lo=0;lo<layers;++lo) for(int hi=lo+1;hi<=layers;++hi) {
            uint64_t direct=0;
            CHECK(NativeDense::weight_bytes_for(shards,table,false,lo,hi,direct,err));
            CHECK(direct==results[cursor++]);
        }
        const auto walks_us=std::chrono::duration<double,std::micro>(Clock::now()-baseline).count();
        uint64_t last=0;
        CHECK(prices.quote(sparse_layer,sparse_layer+1,last) && last==2176);
        NativeDense::set_layer_range(sparse_layer,sparse_layer+1);
        std::thread other_loader([]{ NativeDense::set_layer_range(0,1); });
        other_loader.join();
        CHECK(dense.load(shards,table,err,false));
        NativeDense::set_layer_range(-1,-1);
        CHECK(dense.tensor_count()==1 && dense.bytes_in(sparse_layer,sparse_layer+1)==last);
        dense.release();
        pack_mode=0;
        // A same-size replacement is a different physical model, even with identical mtime.
        const auto old_stamp=fs::last_write_time(path);
        const auto replacement=(dir/"new.gguf").string();
        fixture::write(replacement,arch,directory);
        fs::last_write_time(replacement,old_stamp);
        fs::rename(replacement,path);
        CHECK(!prices.quote(0,1,last));
        // A bad, unrelated layer must not block a smaller stage: the production
        // auto-splitper keeps its independent range-only pricing fallback.
        directory.push_back({"blk.999.attn_v.weight",{256,4},8,1});
        fixture::write(path,arch,directory);
        strata::core::DenseStagePrice failed;
        CHECK(!NativeDense::prepare_stage_price(shards,table,false,failed,err) && !failed.quote(0,1,last));
        CHECK(NativeDense::weight_bytes_for(shards,table,false,0,1,last,err) && last==4352);
        CHECK(!NativeDense::weight_bytes_for(shards,table,false,999,1000,last,err));
        strata::core::DenseStagePrice overflow;
        CHECK(overflow.add(0,0,UINT64_MAX) && overflow.add(1,0,10) && !overflow.finish() &&
              !overflow.finish() && !overflow.quote(0,1,last));
        std::printf("dense pricing: %zu exact ranges; direct %.1f us, prepare+all quotes %.1f us\n",
                    cursor, walks_us, prepared_us);
    }
#endif
    std::puts("native_dense_staging_test: PASS");
}
