// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 unit test for model-agnostic & quant-agnostic VMM optimizations
// in engine/include/strata/core/vmm.hpp and engine/src/core/vmm.cpp.

#include "strata/core/vmm.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <random>
#include <chrono>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_vmm_opt_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_mapped_byte_spans() {
    using strata::core::vmm_detail::covers_bytes;
    const std::vector<strata::core::VmmChunk> handles{1, 2, 0, 3};
    return expect(covers_bytes(handles, 6, 1, 11), "span can end exactly at a loan boundary") &&
           expect(!covers_bytes(handles, 6, 1, 12), "unmapped tail chunk") &&
           expect(!covers_bytes(handles, 6, 3, 16), "unmapped interior chunk") &&
           expect(covers_bytes(handles, 6, 18, 6), "mapped tail after a hole") &&
           expect(!covers_bytes(handles, 6, 18, 7), "past reservation") &&
           expect(!covers_bytes(handles, 6, UINT64_MAX, 2), "byte-end overflow") &&
           expect(!covers_bytes(handles, 0, 0, 1), "uninitialized reservation") &&
           expect(!covers_bytes(handles, 6, 0, 0), "empty slot is not writable");
}

bool test_granularity_and_chunk_alignment() {
    using namespace strata::core::vmm_detail;

    constexpr uint64_t kKiB = 1024ull;
    constexpr uint64_t kMiB = 1024ull * kKiB;
    constexpr uint64_t kGiB = 1024ull * kMiB;
    constexpr uint64_t kMaxU64 = (std::numeric_limits<uint64_t>::max)();
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());

    // Granularity alignment to >= 2 MiB huge-page minimum.
    if (!expect(align_granularity_min(0, kHugePageMinGranularityBytes) == 0,
                "zero reported granularity must return 0")) return false;
    if (!expect(align_granularity_min(64 * kKiB, kHugePageMinGranularityBytes) == 2 * kMiB,
                "64 KiB granularity must align up to 2 MiB")) return false;
    if (!expect(align_granularity_min(2 * kMiB, kHugePageMinGranularityBytes) == 2 * kMiB,
                "2 MiB granularity must remain 2 MiB")) return false;
    if (!expect(align_granularity_min(4 * kMiB, kHugePageMinGranularityBytes) == 4 * kMiB,
                "4 MiB granularity must remain 4 MiB")) return false;
    if (!expect(align_granularity_min(768 * kKiB, kHugePageMinGranularityBytes) == 2304 * kKiB,
                "non-power-of-two granularity must round up to exact multiple")) return false;
    if (!expect(align_granularity_min(3, 10) == 12,
                "3 aligned to >= 10 must be 12")) return false;
    if (!expect(align_granularity_min(2, kMaxU64) == 0,
                "align_granularity_min overflow (gran=2, min=UINT64_MAX) must return 0")) return false;
    if (!expect(align_granularity_min(3, kMaxU64) == kMaxU64,
                "UINT64_MAX is divisible by 3 and must not overflow")) return false;
    if (!expect(align_granularity_min(7, kMaxU64) == 0,
                "align_granularity_min overflow (gran=7, min=UINT64_MAX) must return 0")) return false;

    // Chunk count and aligned reserve bytes.
    if (!expect(chunk_count_for_bytes(0, 2 * kMiB) == 0,
                "0 bytes must yield 0 chunks")) return false;
    if (!expect(chunk_count_for_bytes(2 * kMiB, 0) == 0,
                "0 granularity must yield 0 chunks")) return false;
    if (!expect(chunk_count_for_bytes(1, 2 * kMiB) == 1,
                "1 byte must round up to 1 chunk")) return false;
    if (!expect(chunk_count_for_bytes(2 * kMiB, 2 * kMiB) == 1,
                "exact 2 MiB must yield 1 chunk")) return false;
    if (!expect(chunk_count_for_bytes(2 * kMiB + 1, 2 * kMiB) == 2,
                "2 MiB + 1 must round up to 2 chunks")) return false;
    if (!expect(chunk_count_for_bytes(16 * kGiB, 2 * kMiB) == 8192,
                "16 GiB at 2 MiB granularity must yield 8192 chunks")) return false;
    if (!expect(aligned_reserve_bytes(2 * kMiB + 1, 2 * kMiB) == 4 * kMiB,
                "aligned_reserve_bytes(2 MiB + 1, 2 MiB) must be 4 MiB")) return false;
    if (!expect(aligned_reserve_bytes(0, 2 * kMiB) == 0,
                "aligned_reserve_bytes(0, 2 MiB) must be 0")) return false;

    // Overflow safety.
    if (!expect(chunk_count_for_bytes(kMaxU64, 2 * kMiB) == 0,
                "UINT64_MAX bytes at 2 MiB must overflow safely to 0")) return false;
    if (!expect(aligned_reserve_bytes(kMaxU64, 2 * kMiB) == 0,
                "aligned_reserve_bytes(UINT64_MAX, 2 MiB) must be 0")) return false;
    if (!expect(chunk_count_for_bytes(kMaxU64, 1) == 0,
                "UINT64_MAX bytes at gran=1 exceeds int64_t::max and must return 0")) return false;
    if (!expect(chunk_count_for_bytes(kMaxI64, 1) == kMaxI64,
                "INT64_MAX bytes at gran=1 must succeed")) return false;
    if (!expect(chunk_count_for_bytes(kMaxI64 + 1, 1) == 0,
                "INT64_MAX + 1 bytes at gran=1 must return 0")) return false;

    return true;
}

bool test_clamp_and_coalesced_runs() {
    using namespace strata::core;
    using namespace strata::core::vmm_detail;

    // Range clamping.
    if (!expect(clamp_chunk_range(-5, 10, 8).lo == 0 && clamp_chunk_range(-5, 10, 8).hi == 8,
                "clamp_chunk_range must clamp both ends")) return false;
    if (!expect(clamp_chunk_range(5, 5, 8).empty(),
                "equal lo/hi must be empty")) return false;
    if (!expect(clamp_chunk_range(7, 3, 8).empty(),
                "inverted lo/hi must be empty")) return false;
    if (!expect(clamp_chunk_range(0, 10, 0).empty(),
                "zero total_chunks must be empty")) return false;
    if (!expect(clamp_chunk_range(2, 6, 8).count() == 4,
                "count() of [2, 6) must be 4")) return false;

    // Coalesced mapped run discovery.
    std::vector<std::pair<int64_t, int64_t>> runs;
    auto collect = [&](const std::vector<VmmChunk>& chunks, int64_t lo, int64_t hi) {
        runs.clear();
        for_each_mapped_run(chunks.data(), lo, hi, [&](int64_t a, int64_t b) {
            runs.emplace_back(a, b);
        });
    };

    std::vector<VmmChunk> empty_chunks(16, 0);
    collect(empty_chunks, 0, 16);
    if (!expect(runs.empty(), "all-zero chunk array must produce 0 runs")) return false;

    std::vector<VmmChunk> full_chunks(16, 100);
    collect(full_chunks, 0, 16);
    if (!expect(runs.size() == 1 && runs[0] == std::pair<int64_t, int64_t>{0, 16},
                "all-mapped array must coalesce into a single [0, 16) run")) return false;

    std::vector<VmmChunk> frag(12, 0);
    frag[0] = 1; frag[1] = 2; frag[2] = 3;
    frag[5] = 4;
    frag[8] = 5; frag[9] = 6; frag[10] = 7; frag[11] = 8;

    collect(frag, 0, 12);
    if (!expect(runs.size() == 3 &&
                runs[0] == std::pair<int64_t, int64_t>{0, 3} &&
                runs[1] == std::pair<int64_t, int64_t>{5, 6} &&
                runs[2] == std::pair<int64_t, int64_t>{8, 12},
                "fragmented array must yield exact 3 maximal runs")) return false;

    collect(frag, 1, 10);
    if (!expect(runs.size() == 3 &&
                runs[0] == std::pair<int64_t, int64_t>{1, 3} &&
                runs[1] == std::pair<int64_t, int64_t>{5, 6} &&
                runs[2] == std::pair<int64_t, int64_t>{8, 10},
                "sub-range [1, 10) must slice runs cleanly")) return false;

    // Null pointer / empty range safety.
    runs.clear();
    for_each_mapped_run(nullptr, 0, 10, [&](int64_t a, int64_t b) { runs.emplace_back(a, b); });
    if (!expect(runs.empty(), "nullptr chunk pointer must be a safe no-op")) return false;

    return true;
}

bool test_access_bitset_dedup_and_boundaries() {
    using namespace strata::core::vmm_detail;

    AccessBitset bs;
    bs.reset(260);  // Spans 5 uint64_t words (0..63, 64..127, 128..191, 192..255, 256..259)
    if (!expect(bs.size() == 260, "bitset size must be 260")) return false;
    if (!expect(!bs.all_set(0, 260), "fresh bitset must not be all_set")) return false;
    if (!expect(bs.all_set(10, 10), "empty range must be trivially all_set")) return false;

    // Single-word set/test/clear across bit 0 and bit 63.
    bs.set_range(0, 1);
    if (!expect(bs.test(0) && !bs.test(1) && bs.all_set(0, 1) && !bs.all_set(0, 2),
                "single bit 0 set_range failed")) return false;
    bs.set_range(63, 65);  // Crosses word 0 -> word 1 boundary.
    if (!expect(bs.test(63) && bs.test(64) && !bs.test(62) && !bs.test(65) && bs.all_set(63, 65),
                "cross-word boundary [63, 65) failed")) return false;

    // Multi-word full set [0, 260) -> all_set true, 0 unset runs (zero redundant SetAccess calls!).
    bs.set_range(0, 260);
    if (!expect(bs.all_set(0, 260), "full range must be all_set")) return false;
    int unset_calls = 0;
    const bool ok_none = bs.for_each_unset_run(0, 260, [&](int64_t, int64_t) {
        ++unset_calls;
        return true;
    });
    if (!expect(ok_none && unset_calls == 0,
                "already-accessible range must emit 0 unset runs")) return false;

    // Clear two disjoint ranges (one multi-word [64, 192), one partial [250, 258)) and verify exact unset runs.
    bs.clear_range(64, 192);
    bs.clear_range(250, 258);
    if (!expect(bs.all_set(0, 64), "[0, 64) must remain set")) return false;
    if (!expect(!bs.all_set(63, 65), "[63, 65) must not be all_set after clearing 64")) return false;
    if (!expect(bs.all_set(192, 250), "[192, 250) must remain set")) return false;
    if (!expect(bs.all_set(258, 260), "[258, 260) must remain set")) return false;

    std::vector<std::pair<int64_t, int64_t>> unset_runs;
    const bool ok_two = bs.for_each_unset_run(0, 260, [&](int64_t a, int64_t b) {
        unset_runs.emplace_back(a, b);
        return true;
    });
    if (!expect(ok_two && unset_runs.size() == 2 &&
                unset_runs[0] == std::pair<int64_t, int64_t>{64, 192} &&
                unset_runs[1] == std::pair<int64_t, int64_t>{250, 258},
                "for_each_unset_run must coalesce multi-word and cross-word unset runs")) return false;

    // Early abort when callback returns false.
    int seen = 0;
    const bool aborted = bs.for_each_unset_run(0, 260, [&](int64_t, int64_t) {
        ++seen;
        return false;
    });
    if (!expect(!aborted && seen == 1,
                "for_each_unset_run must stop immediately when callback returns false")) return false;

    // Individual clear_bit and set_bit.
    bs.set_range(0, 260);
    bs.clear_bit(127);
    if (!expect(!bs.test(127) && bs.test(126) && bs.test(128),
                "clear_bit(127) must only clear bit 127")) return false;
    unset_runs.clear();
    (void) bs.for_each_unset_run(0, 260, [&](int64_t a, int64_t b) {
        unset_runs.emplace_back(a, b);
        return true;
    });
    if (!expect(unset_runs.size() == 1 && unset_runs[0] == std::pair<int64_t, int64_t>{127, 128},
                "single cleared bit 127 must produce [127, 128)")) return false;

    // Out-of-bounds safety.
    bs.set_bit(-1);
    bs.set_bit(260);
    bs.clear_bit(-1);
    bs.clear_bit(260);
    if (!expect(!bs.test(-1) && !bs.test(260), "out-of-bounds test() must return false")) return false;

    bs.clear();
    if (!expect(bs.size() == 0 && bs.all_set(0, 10), "cleared bitset must have size 0")) return false;

    return true;
}

bool test_sparse_word_transition() {
    using namespace strata::core::vmm_detail;
    AccessBitset bits;bits.reset(8195);
    std::vector<uint8_t> plain(8195,0);
    std::mt19937 rng(0xA18);
    for(int trial=0;trial<2000;++trial){
        int a=int(rng()%8195),b=std::min(8195,a+int(rng()%200));
        bool set=(rng()%2)==0;
        if(set)bits.set_range(a,b);else bits.clear_range(a,b);
        std::fill(plain.begin()+a,plain.begin()+b,set);
        int lo=int(rng()%8195),hi=std::min(8195,lo+int(rng()%8195));
        std::vector<std::pair<int64_t,int64_t>> expected,actual;
        for(int i=lo;i<hi;){
            if(plain[i]){++i;continue;}
            int end=i+1;while(end<hi&&!plain[end])++end;
            expected.push_back({i,end});i=end;
        }
        if(!expect(bits.for_each_unset_run(lo,hi,[&](int64_t x,int64_t y){actual.push_back({x,y});return true;})
                   &&expected==actual,"sparse/partial word runs exact"))return false;
    }
    bits.set_range(0,8195);
    std::vector<uint64_t> oldwords((8195+63)/64,UINT64_MAX);
    for(int i=47;i<8195;i+=113){bits.clear_bit(i);oldwords[i/64]&=~(uint64_t(1)<<(i%64));}
    uint64_t old_sum=0,new_sum=0;
    const auto t0=std::chrono::steady_clock::now();
    for(int rep=0;rep<20000;++rep){
        int64_t run=-1;
        for(int i=0;i<8195;){
            if((i&63)==0 && 8195-i>=64){
                const auto w=oldwords[i/64];
                if(w==UINT64_MAX){if(run>=0){old_sum+=uint64_t(run+i);run=-1;}i+=64;continue;}
                if(w==0){if(run<0)run=i;i+=64;continue;}
            }
            if(!bits.test(i)){if(run<0)run=i;}
            else if(run>=0){old_sum+=uint64_t(run+i);run=-1;}
            ++i;
        }
        if(run>=0)old_sum+=uint64_t(run+8195);
    }
    const auto t1=std::chrono::steady_clock::now();
    for(int rep=0;rep<20000;++rep)bits.for_each_unset_run(0,8195,[&](int64_t a,int64_t b){new_sum+=uint64_t(a+b);return true;});
    const auto t2=std::chrono::steady_clock::now();
    if(!expect(old_sum==new_sum,"sparse word-transition checksum exact"))return false;
    std::printf("VMM sparse receipt scan 8195 chunks x20K %.3f -> %.3f ms\n",
        std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(t2-t1).count());
    return true;
}

bool read_file_text(const char* path, std::string& out) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool test_static_hygiene() {
    const char* files[] = {
        "engine/include/strata/core/vmm.hpp",
        "engine/src/core/vmm.cpp",
    };

    bool checked_any = false;
    for (const char* path : files) {
        std::string text;
        if (!read_file_text(path, text)) {
            continue;
        }
        checked_any = true;
        std::istringstream lines(text);
        std::string line;
        while (std::getline(lines, line)) {
            const bool has_static_const = line.find("static const") != std::string::npos;
            const bool has_getenv = line.find("getenv") != std::string::npos;
            if (!expect(!(has_static_const && has_getenv),
                        "must not cache std::getenv in static const")) return false;
            if (!expect(line.find("atoi(getenv") == std::string::npos &&
                        line.find("atoi(std::getenv") == std::string::npos,
                        "must not use raw atoi(getenv(...))")) return false;
        }
    }

    if (checked_any) {
        std::string cpp_text;
        if (read_file_text("engine/src/core/vmm.cpp", cpp_text)) {
            if (!expect(cpp_text.find("single_device") != std::string::npos,
                        "vmm.cpp must cache single_device to avoid redundant GetDevice calls")) return false;
            if (!expect(cpp_text.find("access_bits_.all_set") != std::string::npos,
                        "vmm.cpp must skip redundant SetAccess calls via access_bits_.all_set")) return false;
            if (!expect(cpp_text.find("for_each_mapped_run") != std::string::npos,
                        "vmm.cpp must coalesce contiguous unmaps via for_each_mapped_run")) return false;
        }
    }

    return true;
}

}  // namespace

int main() {
    if (!test_mapped_byte_spans()) return 1;
    if (!test_granularity_and_chunk_alignment()) return 1;
    if (!test_clamp_and_coalesced_runs()) return 1;
    if (!test_access_bitset_dedup_and_boundaries()) return 1;
    if (!test_sparse_word_transition()) return 1;
    if (!test_static_hygiene()) return 1;
    std::printf("rx7800xt_vmm_opt_test PASS (%d checks)\n", g_checks);
    return 0;
}
