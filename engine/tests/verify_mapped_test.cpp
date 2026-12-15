// CPU descriptor oracle: the graph kernels themselves need gfx1101 replay.
#include "strata/core/verify_mapped.hpp"

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; std::abort(); } } while (0)
using strata::kernels::RopePositionLayout;
static_assert(RopePositionLayout{}.valid(12));
static_assert(RopePositionLayout{6,24}.valid(12));
static_assert(!RopePositionLayout{6,24}.valid(13));
static_assert(!RopePositionLayout{6,5}.valid(12));
static_assert(!RopePositionLayout{0,24}.valid(12));
namespace {
int launches, words;
int stream_id;

void transfer(void* dst, const void* src, int64_t count) {
    CHECK(count > 0);
    words += count;
    std::memcpy(dst, src, count * sizeof(int32_t));
}
}
namespace strata::kernels {
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t count, void* stream) {
    CHECK(stream == &stream_id);
    ++launches;
    transfer(dst, src, count);
}
void copy_from_mapped(float* dst, const float* src, int64_t count, void* stream) {
    CHECK(stream == &stream_id);
    ++launches;
    transfer(dst, src, count);
}
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    CHECK(stream == &stream_id && n > 0 && n <= 8);
    ++launches;
    for (int i = 0; i < n; ++i) transfer(copies[i].dst, copies[i].src, copies[i].words);
}
}

int main() {
    using namespace strata::core;
    std::mt19937 gen(945);
    using namespace strata::kernels;
    for (int heads = 1; heads <= 257; ++heads) {
        const QsaTokenLayout layout(heads);
        CHECK(layout.step_offset >= heads && layout.step_offset < heads + 4 && layout.step_offset % 4 == 0);
        std::vector<int32_t> host(layout.words + 1, 0), device(layout.words + 1, -1);
        host.back() = 42;
        for (int pos : {0, 31, 32, 131071}) {
            std::fill_n(host.begin(), heads, pos + 7);
            std::iota(host.begin() + layout.step_offset, host.end() - 1, pos);
            std::memcpy(device.data(), host.data(), layout.words * sizeof(int32_t));
            CHECK(device.back() == -1 && host[layout.step_offset + kStepCount] == 42);
            for (int i = 0; i < heads; ++i) CHECK(device[i] == pos + 7);
            for (int i = 0; i < kStepCount; ++i) CHECK(device[layout.step_offset + i] == pos + i);
        }
    }

    for (int n = 1; n <= 8; ++n) {
        for (int rep = 0; rep < 512; ++rep) {
            MappedGrid grid{};
            int counts[8] = {};
            for (int i = 0; i < n; ++i) {
                const int64_t size = rep == 0 ? 32768 : rep == 1 ? 0 : gen() % 45000;
                counts[i] = std::min<int64_t>(32, (size + 1023) / 1024);
                grid.add(i, size);
            }
            int block = 0;
            for (int i = 0; i < n; ++i)
                for (int x = 0; x < counts[i]; ++x) {
                    const auto slice = grid.locate(block++);
                    CHECK(slice.copy == i && slice.local == x && slice.width == counts[i]);
                }
            CHECK(grid.total == block);
        }
    }
    MappedGrid skew{};
    for (int i = 0; i < 7; ++i) skew.add(i, i == 4 ? 51200 : 16);
    CHECK(skew.total == 38);
    for (int i = 0; i < 3000; ++i) {
        const int S = 1 + gen() % 16, stride = 3 + gen() % 78;
        int slots[40], rows[16], groups = 0;
        std::iota(slots, slots + 40, 0);
        std::shuffle(slots, slots + 40, gen);
        for (int t = 0; t < S; ++t) {
            if (!t || gen() % 4 != 0) ++groups;
            rows[t] = slots[groups - 1];
        }
        std::vector<int32_t> src(40 * stride), a(src.size(), -1), b(a);
        std::iota(src.begin(), src.end(), 1);
        launches = words = 0;
        copy_commit_ranges(rows, S, stride, a.data(), src.data(), &stream_id, false);
        CHECK(launches == groups && words == groups * stride);
        launches = words = 0;
        copy_commit_ranges(rows, S, stride, b.data(), src.data(), &stream_id, true);
        CHECK(launches == (groups + 7) / 8 && words == groups * stride && a == b);
        // Nonzero first row, unused slots, and a group split inside a run.
        const int first = gen() % S;
        std::vector<float> tails(40 * stride), snaps(40 * 3 * stride, -1);
        std::iota(tails.begin(), tails.end(), 1.0f);
        launches = words = 0;
        copy_tail_snapshots(rows, first, S, 3, 1, stride, snaps.data(),
                            [&](int t) { return tails.data() + rows[t] * stride; }, &stream_id);
        int active_count = 0;
        for (int slot = 0; slot < 40; ++slot) {
            const bool active = std::find(rows + first, rows + S, slot) != rows + S;
            active_count += active;
            for (int j = 0; j < 3 * stride; ++j) {
                const float expected = active && j / stride == 1 ? tails[slot * stride + j - stride] : -1;
                CHECK(snaps[slot * 3 * stride + j] == expected);
            }
        }
        CHECK(launches == (active_count + 7) / 8 && words == active_count * stride);
        for (int t = 0; t < 40; ++t) {
            const bool active = std::find(rows, rows + S, t) != rows + S;
            for (int j = t * stride; j < (t + 1) * stride; ++j) CHECK(b[j] == (active ? src[j] : -1));
        }
    }
    for (bool branch : {false, true})
    for (int T = 1; T <= 16; ++T)
    for (int nh : {8, 32, 64})
    for (int nkv : {0, 4, 16})
    for (int iq : {0, 8, 32}) {
        const int mt = 16, steps = 21, dim = nh + nkv + iq;
        std::vector<int32_t> src(mt * (dim + steps)), pos(mt * dim, -1), step(T * steps), tok(T, -1);
        std::iota(src.begin(), src.end(), 19);
        launches = words = 0;
        copy_window_inputs(T, mt, nh, nkv, iq, steps, branch ? nullptr : tok.data(), src.data(), step.data(),
                           src.data(), pos.data(), src.data(), &stream_id);
        const int copied = nkv <= nh && iq <= nh ? T : mt;
        CHECK(launches == 1 && words == copied * dim + T * (steps + !branch));
        CHECK(std::equal(step.begin(), step.end(), src.begin()));
        for (int j = 0; j < T; ++j) CHECK(tok[j] == (branch ? -1 : src[j]));
        int offset = 0;
        for (int width : {nh, nkv, iq}) {
            for (int j = 0; j < mt * width; ++j)
                CHECK(pos[offset + j] == (j < copied * width ? src[offset + j] : -1));
            offset += mt * width;
        }
    }
    std::cout << "257 QSA layouts, 4096 grids, 3000 commit/snapshot layouts and 864 input shapes OK\n";
}
