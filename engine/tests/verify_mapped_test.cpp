// CPU descriptor oracle: the graph kernels themselves need gfx1101 replay.
#include "strata/core/verify_mapped.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; std::abort(); } } while (0)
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
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    CHECK(stream == &stream_id && n > 0 && n <= 8);
    ++launches;
    for (int i = 0; i < n; ++i) transfer(copies[i].dst, copies[i].src, copies[i].words);
}
}

int main() {
    using namespace strata::core;
    std::mt19937 gen(945);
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
    std::cout << "3000 commit layouts + 864 input shapes OK\n";
}
