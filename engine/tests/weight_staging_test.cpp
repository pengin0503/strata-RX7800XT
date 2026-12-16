// Exercise the production loader with deferred host copies instead of a GPU.
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/hc_fp16.hpp"
#include "strata/platform/memory.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
void advise_willneed(int, uint64_t, uint64_t) {}
}  // namespace strata::platform

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #x, err.c_str()); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    using namespace staging_mock;
    std::string err;
    unsigned exact = 0;
    for (unsigned bits = 0; bits < 65536; ++bits) {
        using namespace strata::kernels;
        const auto b = static_cast<uint16_t>(bits);
        const auto candidate = f16_from_f32(f32_from_bf16(b));
        const bool finite = (b & 0x7f80u) != 0x7f80u;
        const bool expected = finite && bf16_from_f32(f32_from_f16(candidate)) == b;
        CHECK(hc_fp16::representable(b) == expected);
        if (expected) {
            CHECK(hc_fp16::convert_exact(b) == candidate);
            ++exact;
        }
    }
    CHECK(exact == 8704);
    const auto dir = fs::temp_directory_path() / ("strata-staging-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            fs::remove(path / "index.txt"); fs::remove(path / "dense.bin");
            fs::remove(path / "embd.bin"); fs::remove(path);
        }
    } cleanup{dir};

    using Bytes = std::vector<unsigned char>;
    strata::core::WeightTable table;
    Bytes arena;
    auto load = [&](const std::string& index, const Bytes& src, size_t size, const std::set<std::string>* skip = nullptr, bool hc_fp16 = false) {
        std::ofstream(dir / "index.txt") << "# align 256 pool " << size << " tensors 1\n" << index;
        std::ofstream(dir / "dense.bin", std::ios::binary).write(reinterpret_cast<const char*>(src.data()), src.size());
        pinned = copies = done = 0;
        arena.assign(size, 0xcd);
        return table.load(dir.string(), arena.data(), size, err, skip, hc_fp16);
    };
    // Three contiguous verbatim planes cross two chunk boundaries.
    constexpr size_t chunk = 4U << 20;
    Bytes raw(2 * chunk + 32);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<unsigned char>(i * 31 + i / chunk);
    const std::string multi = "raw 0 0 0 8388640 0 8388640 2048 4096 0 0 0 0 0 8388600 32 8 0 0\n";
    CHECK(load(multi, raw, raw.size()));
    CHECK(arena == raw && queue.empty());
    std::printf("verbatim: %zu pinned bytes, %zu uploads\n", pinned, copies);
    CHECK(pinned == 2 * chunk && copies == 3);

    // A scale plane larger than CHUNK exercises the full two-slot bound.
    Bytes wide(chunk + 8, 0);
    wide.front() = 42;
    wide[5] = wide[chunk + 5] = 60;
    CHECK(load("w 0 0 0 4194312 0 8388620 1 1 0 0 0 0 0 4 8388616 0 1 0\n", wide, 2 * chunk + 12));
    // CPU-only conversion input is never DMA-visible; only the two upload slots are pinned.
    CHECK(copies == 3 && pinned == 4 * chunk);
    CHECK(arena[0] == 42 && arena[6] == 128 && arena[7] == 63);
    CHECK(arena[2 * chunk + 6] == 128 && arena[2 * chunk + 7] == 63);
    std::printf("widened: %zu pinned bytes, %zu uploads\n", pinned, copies);

    // Mixed FP32 -> BF16, FP32 -> FP16, raw16, widened FP16 scales, offsets.
    const std::string mixed =
        "bf 0 1 0 4 0 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "fp 0 3 4 4 2 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "raw16 0 4 8 2 4 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "wide 0 0 10 6 6 8 1 1 0 0 0 0 0 2 4 2 1 0\n";
    const Bytes src{0,0,128,63, 0,0,0,64, 1,2, 3,4, 0,60, 5,6};
    const Bytes expected{128,63, 0,64, 1,2, 3,4, 0,0,128,63, 5,6};
    CHECK(load(mixed, src, expected.size()));
    std::printf("mixed: %zu pinned bytes, %zu uploads\n", pinned, copies);
    CHECK(arena == expected && copies == 1 && pinned <= 4096);
    CHECK(table.find("wide")->data == arena.data() + 6 && table.find("fp")->data == arena.data() + 2);
    CHECK(table.report().re_rounded == 2 && table.report().tensors == 4);
    const std::string hc = "blk.0.hc_attn_up.weight 0 4 0 16 0 16 8 1 0 0 0 0 0 0 0 0 0 0\n";
    const Bytes hw{0x80,0x3f, 0x00,0xbf, 0x00,0x80, 0x80,0x33, 0x80,0x37, 0,0, 0,0, 0,0};
    const Bytes hh{0x00,0x3c, 0x00,0xb8, 0x00,0x80, 0x01,0x00, 0x00,0x01, 0,0, 0,0, 0,0};
    CHECK(load(hc, hw, hw.size()));
    CHECK(arena == hw && table.report().hc_fp16_tensors == 0);
    // Recovery must observe the same skipped metadata/host bits, and no
    // canonical GPU transfer may escape if optional verification declines.
    {
        using T = strata::core::WeightTable;
        struct Context { bool called{}, accept{}; const Bytes* exact{}; };
        Context state{false, false, &hw};
        const T::BeforeUpload check = {&state, [](void* ptr, T& next, std::string& reason) {
            auto& state = *static_cast<Context*>(ptr);
            state.called = true;
            const auto* w = next.find("blk.0.hc_attn_up.weight");
            std::vector<uint16_t> host;
            if (!w || w->resident || w->data || !w->source_bf16_raw16 ||
                !next.read_bf16_host("blk.0.hc_attn_up.weight", host, reason) ||
                host.size() * 2 != state.exact->size() ||
                std::memcmp(host.data(), state.exact->data(), state.exact->size()) != 0) {
                reason = "wrong skipped metadata or source bytes";
                return false;
            }
            if (!state.accept) reason = "synthetic mismatch";
            return state.accept;
        }};
        const std::set<std::string> skip{"blk.0.hc_attn_up.weight"};
        const std::string kept = "kept 0 0 0 1 16 1 1 1 0 0 0 0 0 0 0 0 0 0\n";
        std::ofstream(dir / "index.txt") << "# align 256 pool 256 tensors 2\n" << hc << kept;
        arena.assign(256, 0xcd);
        pinned = copies = done = 0;
        CHECK(!table.load(dir.string(), arena.data(), arena.size(), err, &skip, false, &check));
        CHECK(err == "synthetic mismatch" && state.called && copies == 0 && pinned == 0 &&
              queue.empty() && table.all().empty() && arena.front() == 0xcd);
        state.accept = true;
        CHECK(table.load(dir.string(), arena.data(), arena.size(), err, &skip, false, &check));
        CHECK(copies == 1 && arena[0] == hw[0] && !table.find(*skip.begin())->data);
    }
    CHECK(load(hc, hw, hw.size(), nullptr, true));
    CHECK(arena == hh && pinned == 512 && copies == 1 && table.report().hc_fp16_tensors == 1);
    CHECK(table.report().hc_fp16_max_elements == 8 && table.find("blk.0.hc_attn_up.weight")->hc_fp16);
    for (const Bytes& tail : {Bytes{0x01,0x00}, Bytes{0x80,0x7f}, Bytes{0xc0,0x7f}, Bytes{0x80,0x47}, Bytes{0x00,0x33}}) {
        auto bad = hw;
        bad[14] = tail[0]; bad[15] = tail[1];
        CHECK(load(hc, bad, bad.size(), nullptr, true));
        CHECK(arena == bad && !table.find("blk.0.hc_attn_up.weight")->hc_fp16 && table.report().hc_fp16_tensors == 0);
    }
    CHECK(load("blk.0.hc_attn_inject.weight 0 4 0 16 0 16 8 1 0 0 0 0 0 0 0 0 0 0\n",
               hw, hw.size(), nullptr, true));
    CHECK(arena == hw && table.report().hc_fp16_tensors == 0);
    CHECK(load("blk.0.hc_attn_down.weight 0 4 0 16 0 16 8 1 0 0 0 0 0 0 0 0 0 0\n",
               hw, hw.size(), nullptr, true));
    CHECK(arena == hw && table.report().hc_fp16_tensors == 0);
    CHECK(load("blk.0.hc_attn_up.weight 0 4 0 16 2 16 8 1 0 0 0 0 0 0 0 0 0 0\n", hw, 18, nullptr, true));
    CHECK(table.report().hc_fp16_tensors == 0 && arena == Bytes({0xcd,0xcd,0x80,0x3f,0,0xbf,0,0x80,0x80,0x33,0x80,0x37,0,0,0,0,0,0}));
    // A gap in the destination must stay untouched. The CPU float writer
    // must also restart at an aligned slot even with byte-aligned pack codes.
    CHECK(load("x 0 0 0 1 0 1 1 1 0 0 0 0 0 0 0 0 0 0\n"
               "y 0 0 1 1 4 1 1 1 0 0 0 0 0 0 0 0 0 0\n", {5,6}, 5));
    CHECK(arena == Bytes({5,0xcd,0xcd,0xcd,6}) && copies == 2);
    CHECK(load("odd 0 0 0 3 0 5 1 1 0 0 0 0 0 1 4 0 1 0\n", {9,0,60}, 5));
    CHECK(arena == Bytes({9,0,0,128,63}) && copies == 2);
    // Many small aligned tensors: wrap both 256-byte upload slots repeatedly,
    // then flush the last partial slot. Source order need not match device order.
    std::string index;
    Bytes packed(32 * 35), reversed;
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = (unsigned char) (i * 13 + i / 32);
    for (size_t i = 0; i < 35; ++i) {
        const size_t at = (34 - i) * 32;
        index += "t" + std::to_string(i) + " 0 0 " + std::to_string(at) + " 32 " +
            std::to_string(i * 32) + " 32 1 1 0 0 0 0 0 0 0 0 0 0\n";
        reversed.insert(reversed.end(), packed.begin() + at, packed.begin() + at + 32);
    }
    CHECK(load(index, packed, packed.size()));
    std::printf("small tensors: %zu pinned bytes, %zu uploads\n", pinned, copies);
    CHECK(arena == reversed && pinned == 512 && copies == 5 && queue.empty());
    // A large slot plus two contiguous 32 KiB copies reaches the
    // positional-read threshold on Linux. The same boundary tests the
    // transactional upload guarantee when the last byte is unavailable.
    Bytes grouped(3 * 65536);
    for (size_t i = 0; i < grouped.size(); ++i) grouped[i] = (unsigned char)(i * 19 + i / 307);
    const std::string large_spans =
        "anchor 0 0 0 131072 0 131072 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "first 0 0 131072 32768 131072 32768 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "last 0 0 163840 32768 163840 32768 1 1 0 0 0 0 0 0 0 0 0 0\n";
    CHECK(load(large_spans, grouped, grouped.size()));
    CHECK(arena == grouped && copies == 2 && queue.empty());
    grouped.pop_back();
    err.clear();
    CHECK(!load(large_spans, grouped, grouped.size() + 1));
    CHECK(copies == 1 && err.find("short read") != std::string::npos && queue.empty());
    CHECK(std::equal(grouped.begin(), grouped.begin() + 131072, arena.begin()));
    CHECK(std::all_of(arena.begin() + 131072, arena.end(), [](auto x) { return x == 0xcd; }));

    // Contiguous arena offsets cannot hide a hole in the source.
    CHECK(load("first 0 0 0 2 0 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
               "next 0 0 4 2 2 2 1 1 0 0 0 0 0 0 0 0 0 0\n", {1,2,99,99,3,4}, 4));
    CHECK(arena == Bytes({1,2,3,4}) && copies == 1);
    // Pending bytes belong to that open file, even when the next file's
    // offset and destination could be mistaken for its continuation.
    std::ofstream(dir / "embd.bin", std::ios::binary).write("\x05\x06\x07\x08", 4);
    CHECK(load("first 0 0 0 2 0 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
               "next 1 0 2 2 2 2 1 1 0 0 0 0 0 0 0 0 0 0\n", {1,2,99,99}, 4));
    CHECK(arena == Bytes({1,2,7,8}) && copies == 2);
    CHECK(fs::remove(dir / "embd.bin"));

    // HC consumes its raw Copy immediately and must not see an unfilled
    // slot. Place a pending plain Copy on each side in one DMA batch.
    const std::string hc_in_copy_run = "head 0 0 0 16 0 16 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "blk.0.hc_attn_up.weight 0 4 16 16 16 16 8 1 0 0 0 0 0 0 0 0 0 0\n"
        "tail 0 0 32 16 32 16 1 1 0 0 0 0 0 0 0 0 0 0\n";
    Bytes hc_pack(48, 0x22);
    std::copy(hw.begin(), hw.end(), hc_pack.begin() + 16);
    CHECK(load(hc_in_copy_run, hc_pack, hc_pack.size(), nullptr, true));
    std::copy(hh.begin(), hh.end(), hc_pack.begin() + 16);
    CHECK(arena == hc_pack && copies == 1 && table.report().hc_fp16_tensors == 1 && queue.empty());
    fail_record = true;
    CHECK(!load(mixed, src, expected.size()) && copies == 1 && queue.empty());
    fail_record = false;
    CHECK(table.all().empty() && !table.report().tensors);
    const std::set<std::string> skip{"bf", "fp", "wide"};
    CHECK(load(mixed, src, 256, &skip));
    CHECK(copies == 1 && arena[0] == 1 && arena[1] == 2 && !table.find("wide")->resident);
    const std::set<std::string> all{"bf", "fp", "wide", "raw16"};
    CHECK(load(mixed, src, 256, &all));
    CHECK(copies == 0 && pinned == 0);
    CHECK(!load("bad 0 0 0 6 0 9 1 1 0 0 0 0 0 2 4 2 1 0\n", src, 9));
    CHECK(copies == 0 && err.find("segments cover") != std::string::npos);
    CHECK(!load(multi, src, raw.size()));
    CHECK(queue.empty());
    // A failed second file open must drain the first file's pending DMA.
    CHECK(!load("first 0 0 0 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
                "second 1 0 0 4 4 4 1 1 0 0 0 0 0 0 0 0 0 0\n", src, 8));
    CHECK(copies == 1 && queue.empty() && err.find("cannot open") != std::string::npos);
    CHECK(table.all().empty() && table.report().tensors == 0 && !table.find("first"));
    // The arena is large enough for these reads, but a Copy segment is
    // not a conversion: the recorded row span must equal the source span.
    for (const auto* bad : {
             "over 0 0 0 4 0 2 1 1 0 0 0 0 0 0 0 0 0 0\n",
             "under 0 4 0 2 0 4 2 1 0 0 0 0 0 0 0 0 0 0\n",
             "scale 0 0 0 3 0 4 1 1 0 0 0 0 0 2 2 0 1 0\n",
             "overflow 0 0 18446744073709551614 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n",
             "both 0 0 0 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
             "both 0 0 4 4 4 4 1 1 0 0 0 0 0 0 0 0 0 0\n",
             "x 0 0 0 4 2 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
             "y 0 0 4 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n"}) {
        CHECK(load(mixed, src, expected.size()));
        err.clear();
        CHECK(!load(bad, src, 8) && !err.empty());
        CHECK(!copies && !pinned && arena == Bytes(8, 0xcd));
        CHECK(table.all().empty() && !table.report().arena_bytes && !table.report().tensors);
    }
    // Nonmonotonic destination offsets are legal if the spans do not overlap.
    CHECK(load("x 0 0 0 4 4 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
               "y 0 0 4 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n", src, 8));
    CHECK(arena == Bytes({0,0,0,64, 0,0,128,63}));
    std::puts("weight_staging_test: PASS");
}
