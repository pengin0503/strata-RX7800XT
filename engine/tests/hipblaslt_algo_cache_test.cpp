// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/hipblaslt_algo_cache_test.cpp
// Standalone C++20 unit tests for strata::core::hipblaslt_algo_cache.hpp:
// - Dynamic std::getenv("STRATA_HIPBLASLT_ALGO_CACHE") (default OFF, runtime toggle)
// - Dynamic STRATA_HIPBLASLT_ALGO_CACHE_CAP parsing & clamping
// - Quantization-agnostic M-bucketing & (M_bucket, N, K, dtype, transA, transB) keys
// - Bounded LRU eviction, stream-safe eviction callbacks, erase/clear/resize
// - Multi-threaded stress test with exact descriptor lifetime accounting

#include "strata/core/hipblaslt_algo_cache.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

struct MockPlan {
    int algo_id = 0;
    int cached_m = 0;
    bool has_desc = false;
};

void test_dynamic_env_gating() {
    using namespace strata::core;

    unset_env("STRATA_HIPBLASLT_ALGO_CACHE");
    CHECK(!hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "");
    CHECK(!hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "0");
    CHECK(!hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "false");
    CHECK(!hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "1");
    CHECK(hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "TRUE");
    CHECK(hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "  on ");
    CHECK(hipblaslt_algo_cache_enabled());

    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "Yes");
    CHECK(hipblaslt_algo_cache_enabled());

    // Must flip back OFF dynamically without process restart
    put_env("STRATA_HIPBLASLT_ALGO_CACHE", "0");
    CHECK(!hipblaslt_algo_cache_enabled());

    unset_env("STRATA_HIPBLASLT_ALGO_CACHE");
    CHECK(!hipblaslt_algo_cache_enabled());
}

void test_dynamic_capacity_clamping() {
    using namespace strata::core;

    unset_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheDefaultCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "4");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMinCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "999999");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMaxCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "128");
    CHECK(hipblaslt_algo_cache_capacity() == 128u);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "-5");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheDefaultCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "64abc");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheDefaultCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "  128  ");
    CHECK(hipblaslt_algo_cache_capacity() == 128u);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "0");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMinCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "99999999999999999999999999999");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheMaxCap);

    put_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP", "99999999999999999999999999999abc");
    CHECK(hipblaslt_algo_cache_capacity() == kHipblasLtAlgoCacheDefaultCap);

    unset_env("STRATA_HIPBLASLT_ALGO_CACHE_CAP");
}

void test_m_bucketing_and_shape_keys() {
    using namespace strata::core;

    CHECK(hipblaslt_bucket_m(-1) == 0);
    CHECK(hipblaslt_bucket_m(0) == 0);
    CHECK(hipblaslt_bucket_m(1) == 16);
    CHECK(hipblaslt_bucket_m(16) == 16);
    CHECK(hipblaslt_bucket_m(17) == 32);
    CHECK(hipblaslt_bucket_m(32) == 32);
    CHECK(hipblaslt_bucket_m(64) == 64);
    CHECK(hipblaslt_bucket_m(128) == 128);
    CHECK(hipblaslt_bucket_m(129) == 160);
    CHECK(hipblaslt_bucket_m(256) == 256);
    CHECK(hipblaslt_bucket_m(257) == 320);
    CHECK(hipblaslt_bucket_m(512) == 512);
    CHECK(hipblaslt_bucket_m(1024) == 1024);
    CHECK(hipblaslt_bucket_m(1025) == 1152);
    CHECK(hipblaslt_bucket_m(2048) == 2048);
    CHECK(hipblaslt_bucket_m(4096) == 4096);
    CHECK(hipblaslt_bucket_m(4097) == 4352);
    CHECK(hipblaslt_bucket_m(std::numeric_limits<std::int32_t>::max()) ==
          std::numeric_limits<std::int32_t>::max());

    // Monotonicity across ragged prompt lengths
    std::int32_t prev = 0;
    for (std::int32_t m = 1; m <= 5000; ++m) {
        const std::int32_t b = hipblaslt_bucket_m(m);
        CHECK(b >= m);
        CHECK(b >= prev);
        prev = b;
    }

    // All 6 tuple fields distinguish keys
    const auto k_fp16_tn = make_hipblaslt_shape_key(200, 4096, 2048, HipblasLtDtype::FP16, HipblasLtTranspose::OpT, HipblasLtTranspose::OpN);
    const auto k_fp16_same_bucket = make_hipblaslt_shape_key(210, 4096, 2048, HipblasLtDtype::FP16, HipblasLtTranspose::OpT, HipblasLtTranspose::OpN);
    const auto k_bf16_tn = make_hipblaslt_shape_key(200, 4096, 2048, HipblasLtDtype::BF16, HipblasLtTranspose::OpT, HipblasLtTranspose::OpN);
    const auto k_fp16_nn = make_hipblaslt_shape_key(200, 4096, 2048, HipblasLtDtype::FP16, HipblasLtTranspose::OpN, HipblasLtTranspose::OpN);
    const auto k_fp16_tt = make_hipblaslt_shape_key(200, 4096, 2048, HipblasLtDtype::FP16, HipblasLtTranspose::OpT, HipblasLtTranspose::OpT);
    CHECK(k_fp16_tn == k_fp16_same_bucket);
    CHECK(!(k_fp16_tn == k_bf16_tn));
    CHECK(!(k_fp16_tn == k_fp16_nn));
    CHECK(!(k_fp16_tn == k_fp16_tt));
}

void test_lru_eviction_and_callbacks() {
    using namespace strata::core;

    HipblasLtAlgoCache<MockPlan> cache(16u);
    CHECK(cache.capacity() == 16u);

    std::vector<int> evicted_algos;
    auto on_evict = [&](const HipblasLtShapeKey&, MockPlan& p) {
        if (p.has_desc) {
            evicted_algos.push_back(p.algo_id);
            p.has_desc = false;
        }
    };

    // Insert 16 distinct shapes
    for (int i = 0; i < 16; ++i) {
        const auto key = make_hipblaslt_shape_key(128, 1024 + i * 64, 2048, HipblasLtDtype::FP16);
        cache.put(key, MockPlan{100 + i, 128, true}, on_evict);
    }
    CHECK(cache.size() == 16u);
    CHECK(evicted_algos.empty());

    // Touch key 0 so key 1 becomes the LRU victim
    const auto key0 = make_hipblaslt_shape_key(128, 1024, 2048, HipblasLtDtype::FP16);
    int seen_algo = -1;
    CHECK(cache.with_hit(key0, [&](MockPlan& p) { seen_algo = p.algo_id; }));
    CHECK(seen_algo == 100);

    // Insert key 16 -> must evict key 1 (algo_id 101), keeping key 0
    const auto key16 = make_hipblaslt_shape_key(128, 1024 + 16 * 64, 2048, HipblasLtDtype::BF16);
    cache.put(key16, MockPlan{116, 128, true}, on_evict);
    CHECK(cache.size() == 16u);
    CHECK(evicted_algos.size() == 1u);
    CHECK(evicted_algos[0] == 101);
    CHECK(cache.get_copy(key0).has_value());

    const auto key1 = make_hipblaslt_shape_key(128, 1024 + 64, 2048, HipblasLtDtype::FP16);
    CHECK(!cache.get_copy(key1).has_value());

    // Erase key0 explicitly (simulating failed matmul invalidation)
    CHECK(cache.erase(key0, on_evict));
    CHECK(evicted_algos.size() == 2u);
    CHECK(evicted_algos[1] == 100);
    CHECK(!cache.get_copy(key0).has_value());

    // Replacing an existing key invokes eviction callback on old payload without incrementing evictions
    const auto key2 = make_hipblaslt_shape_key(128, 1024 + 2 * 64, 2048, HipblasLtDtype::FP16);
    const auto before_rep = cache.stats();
    cache.put(key2, MockPlan{202, 128, true}, on_evict);
    const auto after_rep = cache.stats();
    CHECK(after_rep.entries == before_rep.entries);
    CHECK(after_rep.evictions == before_rep.evictions);
    CHECK(evicted_algos.size() == 3u);
    CHECK(evicted_algos[2] == 102);
    const auto rep_copy = cache.get_copy(key2);
    CHECK(rep_copy.has_value() && rep_copy->algo_id == 202);

    // Clear destroys all remaining entries cleanly
    cache.clear(on_evict);
    CHECK(cache.size() == 0u);
    CHECK(evicted_algos.size() == 18u);

    // set_capacity shrink evicts LRU victims in order and updates stats
    HipblasLtAlgoCache<MockPlan> shrink_cache(32u);
    std::vector<int> shrink_evicted;
    auto on_shrink_evict = [&](const HipblasLtShapeKey&, MockPlan& p) {
        shrink_evicted.push_back(p.algo_id);
    };
    for (int i = 0; i < 20; ++i) {
        const auto k = make_hipblaslt_shape_key(64, 512 + i * 64, 1024, HipblasLtDtype::FP16);
        shrink_cache.put(k, MockPlan{300 + i, 64, true}, on_shrink_evict);
    }
    shrink_cache.set_capacity(16u, on_shrink_evict);
    const auto st = shrink_cache.stats();
    CHECK(st.capacity == 16u);
    CHECK(st.entries == 16u);
    CHECK(st.evictions == 4u);
    CHECK(shrink_evicted.size() == 4u);
    CHECK(shrink_evicted[0] == 300 && shrink_evicted[1] == 301 &&
          shrink_evicted[2] == 302 && shrink_evicted[3] == 303);
    shrink_cache.clear(on_shrink_evict);
}

void test_multithreaded_stress() {
    using namespace strata::core;

    HipblasLtAlgoCache<MockPlan> cache(32u);
    std::atomic<int> created{0};
    std::atomic<int> destroyed{0};

    auto on_evict = [&](const HipblasLtShapeKey&, MockPlan& p) {
        if (p.has_desc) {
            destroyed.fetch_add(1, std::memory_order_relaxed);
            p.has_desc = false;
        }
    };

    constexpr int kThreads = 8;
    constexpr int kIters = 500;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                const int m = 128 + ((i * 37 + t * 13) % 512);
                const int n = 512 + (((i + t) % 48) * 64);
                const int k = 1024 + ((t % 3) * 1024);
                const HipblasLtDtype dt = (i % 2 == 0) ? HipblasLtDtype::FP16 : HipblasLtDtype::BF16;
                const auto key = make_hipblaslt_shape_key(m, n, k, dt);
                if (!cache.with_hit(key, [](MockPlan&) {})) {
                    created.fetch_add(1, std::memory_order_relaxed);
                    cache.put(key, MockPlan{i, m, true}, on_evict);
                }
                if ((i % 97) == 0) {
                    (void)cache.erase(key, on_evict);
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    CHECK(cache.size() <= cache.capacity());
    cache.clear(on_evict);
    CHECK(cache.size() == 0u);
    CHECK(created.load() == destroyed.load());
}

}  // namespace

int main() {
    test_dynamic_env_gating();
    test_dynamic_capacity_clamping();
    test_m_bucketing_and_shape_keys();
    test_lru_eviction_and_callbacks();
    test_multithreaded_stress();
    if (g_fails == 0) {
        std::printf("hipblaslt_algo_cache_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "hipblaslt_algo_cache_test: %d FAILURES\n", g_fails);
    return 1;
}
