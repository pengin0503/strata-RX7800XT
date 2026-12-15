// Exercise the production loader with deferred host copies instead of a GPU.
#include "strata/core/weights.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/memory.hpp"
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
bool read_ahead_enabled() { return true; }
void advise_willneed(int, uint64_t, uint64_t) {}
}  // namespace strata::platform

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #x, err.c_str()); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    using namespace staging_mock;
    std::string err;
    const auto dir = fs::temp_directory_path() / ("strata-staging-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { fs::remove(path / "index.txt"); fs::remove(path / "dense.bin"); fs::remove(path); }
    } cleanup{dir};

    using Bytes = std::vector<unsigned char>;
    strata::core::WeightTable table;
    Bytes arena;
    auto load = [&](const std::string& index, const Bytes& src, size_t size, const std::set<std::string>* skip = nullptr) {
        std::ofstream(dir / "index.txt") << "# align 256 pool " << size << " tensors 1\n" << index;
        std::ofstream(dir / "dense.bin", std::ios::binary).write(reinterpret_cast<const char*>(src.data()), src.size());
        reset();
        arena.assign(size, 0xcd);
        return table.load(dir.string(), arena.data(), size, err, skip);
    };
    // Three contiguous verbatim planes cross two chunk boundaries.
    constexpr size_t chunk = 4U << 20;
    Bytes raw(2 * chunk + 32);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<unsigned char>(i * 31 + i / chunk);
    const std::string multi = "raw 0 0 0 8388640 0 8388640 2048 4096 0 0 0 0 0 8388600 32 8 0 0\n";
    CHECK(load(multi, raw, raw.size()));
    CHECK(arena == raw && queue.empty());
    std::printf("verbatim: %zu pinned bytes, %zu uploads\n", pinned, copies);
    CHECK(pinned == 2 * chunk && copies == 3 && widens == 0);

    // R07: A scale plane larger than CHUNK offloads WidenF16 to GPU: 16-bit H2D cuts pinned
    // staging and PCIe transfer in half (2*CHUNK pinned instead of 4*CHUNK).
    Bytes wide(chunk + 8, 0);
    wide.front() = 42;
    wide[5] = wide[chunk + 5] = 60;
    CHECK(load("w 0 0 0 4194312 0 8388620 1 1 0 0 0 0 0 4 8388616 0 1 0\n", wide, 2 * chunk + 12));
    CHECK(copies == 3 && widens == 2 && pinned == 2 * chunk && h2d_bytes == chunk + 8);
    CHECK(arena[0] == 42 && arena[6] == 128 && arena[7] == 63);
    CHECK(arena[2 * chunk + 6] == 128 && arena[2 * chunk + 7] == 63);
    std::printf("widened (GPU R07): %zu pinned bytes, %zu uploads, %zu gpu widens, %zu H2D bytes\n",
                pinned, copies, widens, h2d_bytes);

    // R07: Exhaustive 65,536-value FP16 -> FP32 bit-exact verification (normals, subnormals, +-0, +-inf, sNaN/qNaN).
    {
        constexpr size_t kAllF16 = 65536;
        Bytes all_src(4 + kAllF16 * 2, 0);
        all_src[0] = 0x5A;
        for (size_t i = 0; i < kAllF16; ++i) {
            const uint16_t h = static_cast<uint16_t>(i);
            std::memcpy(all_src.data() + 4 + i * 2, &h, 2);
        }
        const size_t dst_total = 4 + kAllF16 * 4;
        CHECK(load("all65536 0 0 0 131076 0 262148 1 1 0 0 0 0 0 4 262144 0 1 0\n", all_src, dst_total));
        CHECK(widens == 1 && copies == 2 && h2d_bytes == all_src.size() && queue.empty());
        CHECK(arena[0] == 0x5A);
        for (size_t i = 0; i < kAllF16; ++i) {
            const float ref = strata::kernels::f32_from_f16(static_cast<uint16_t>(i));
            uint32_t ref_bits = 0, got_bits = 0;
            std::memcpy(&ref_bits, &ref, 4);
            std::memcpy(&got_bits, arena.data() + 4 + i * 4, 4);
            CHECK(got_bits == ref_bits);
        }
        std::printf("widened (65536 bit-exact): PASS\n");
    }

    // R07: Graceful CPU fallback when device scratch allocation fails (VRAM OOM).
    fail_dev_malloc = true;
    CHECK(load("w 0 0 0 4194312 0 8388620 1 1 0 0 0 0 0 4 8388616 0 1 0\n", wide, 2 * chunk + 12));
    fail_dev_malloc = false;
    CHECK(copies == 3 && widens == 0 && pinned == 4 * chunk && h2d_bytes == 2 * chunk + 12);
    CHECK(arena[0] == 42 && arena[6] == 128 && arena[7] == 63);
    CHECK(arena[2 * chunk + 6] == 128 && arena[2 * chunk + 7] == 63);
    std::printf("widened (OOM CPU fallback): %zu pinned bytes, %zu uploads\n", pinned, copies);

    // Mixed FP32 -> BF16, FP32 -> FP16, raw16, widened FP16 scales (< 64 KiB stays on CPU), offsets.
    const std::string mixed =
        "bf 0 1 0 4 0 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "fp 0 3 4 4 2 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "raw16 0 4 8 2 4 2 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "wide 0 0 10 6 6 8 1 1 0 0 0 0 0 2 4 2 1 0\n";
    const Bytes src{0,0,128,63, 0,0,0,64, 1,2, 3,4, 0,60, 5,6};
    const Bytes expected{128,63, 0,64, 1,2, 3,4, 0,0,128,63, 5,6};
    CHECK(load(mixed, src, expected.size()));
    std::printf("mixed: %zu pinned bytes, %zu uploads\n", pinned, copies);
    CHECK(arena == expected && copies == 1 && widens == 0 && pinned <= 4096);
    CHECK(table.find("wide")->data == arena.data() + 6 && table.find("fp")->data == arena.data() + 2);
    CHECK(table.report().re_rounded == 2 && table.report().tensors == 4);
    // A gap in the destination must stay untouched. The CPU float writer
    // must also restart at an aligned slot even with byte-aligned pack codes.
    CHECK(load("x 0 0 0 1 0 1 1 1 0 0 0 0 0 0 0 0 0 0\n"
               "y 0 0 1 1 4 1 1 1 0 0 0 0 0 0 0 0 0 0\n", {5,6}, 5));
    CHECK(arena == Bytes({5,0xcd,0xcd,0xcd,6}) && copies == 2);
    CHECK(load("odd 0 0 0 3 0 5 1 1 0 0 0 0 0 1 4 0 1 0\n", {9,0,60}, 5));
    CHECK(arena == Bytes({9,0,0,128,63}) && copies == 2 && widens == 0);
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
    // Contiguous source and destination Copy runs share one positional read.
    const Bytes contiguous{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::string grouped =
        "g0 0 0 0 4 0 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "g1 0 0 4 4 4 4 1 1 0 0 0 0 0 0 0 0 0 0\n"
        "g2 0 0 8 4 8 4 1 1 0 0 0 0 0 0 0 0 0 0\n";
    CHECK(load(grouped, contiguous, contiguous.size()));
    CHECK(arena == contiguous && copies == 1);
    fail_record = true;
    CHECK(!load(mixed, src, expected.size()) && copies == 1 && queue.empty());
    fail_record = false;
    fail_widen = true;
    CHECK(!load("w 0 0 0 4194312 0 8388620 1 1 0 0 0 0 0 4 8388616 0 1 0\n", wide, 2 * chunk + 12));
    CHECK(queue.empty() && err.find("GPU WidenF16") != std::string::npos);
    fail_widen = false;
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
    std::puts("weight_staging_test: PASS");
}
