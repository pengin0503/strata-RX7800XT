#include "strata/core/batch_graph_key.hpp"
#include "strata/core/token_graph_binding.hpp"

#include <climits>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <type_traits>
#include <unordered_map>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

namespace {

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

int test_token_graph_binding() {
    using namespace strata::core;
    int graph = 1, other_graph = 2, table = 3, other_table = 4, parts = 5, other_parts = 6;
    const ModelGeometry geometry{};
    TokenGraphBinding empty;
    CHECK(!empty.matches_runtime(&graph, 17, geometry));
    TokenGraphBinding key{&graph, &table, &parts, 17, 19, 23, geometry, 7, true};
    CHECK(key.matches_runtime(&graph, 17, geometry));
    CHECK(key.matches_capture(&graph, 17, geometry, &table, 23, &parts, 19));
    CHECK(!key.matches_runtime(&other_graph, 17, geometry));
    CHECK(!key.matches_runtime(&graph, 18, geometry));
    CHECK(!key.matches_capture(&graph, 17, geometry, &other_table, 23, &parts, 19));
    CHECK(!key.matches_capture(&graph, 17, geometry, &table, 24, &parts, 19));
    CHECK(!key.matches_capture(&graph, 17, geometry, &table, 23, &other_parts, 19));
    CHECK(!key.matches_capture(&graph, 17, geometry, &table, 23, &parts, 20));
    // Change each integral dimension separately, even if n_layers stays the same.
    constexpr int64_t ModelGeometry::*integers[] = {
        &ModelGeometry::n_embd, &ModelGeometry::n_layers, &ModelGeometry::qsa_interval, &ModelGeometry::n_vocab,
        &ModelGeometry::ssm_state_size, &ModelGeometry::ssm_k_heads, &ModelGeometry::ssm_v_heads,
        &ModelGeometry::ssm_d_conv, &ModelGeometry::ssm_conv_channels, &ModelGeometry::ssm_value_dim,
        &ModelGeometry::n_head, &ModelGeometry::n_head_kv, &ModelGeometry::head_dim, &ModelGeometry::n_rot,
        &ModelGeometry::idx_q_heads, &ModelGeometry::idx_key_dim, &ModelGeometry::idx_block,
        &ModelGeometry::idx_top_k, &ModelGeometry::hc, &ModelGeometry::hc_lr,
        &ModelGeometry::n_expert, &ModelGeometry::n_expert_used, &ModelGeometry::n_ff,
        &ModelGeometry::n_ff_shexp, &ModelGeometry::n_mtp_layers, &ModelGeometry::n_ff_dense,
        &ModelGeometry::sliding_window, &ModelGeometry::swa_pattern
    };
    for (auto member : integers) {
        auto changed = geometry;
        ++(changed.*member);
        CHECK(!key.matches_runtime(&graph, 17, changed));
    }
    constexpr double ModelGeometry::*reals[] = {
        &ModelGeometry::rms_eps, &ModelGeometry::rope_freq_base, &ModelGeometry::rope_freq_base_swa
    };
    for (auto member : reals) {
        auto changed = geometry;
        changed.*member += 1.0;
        CHECK(!key.matches_runtime(&graph, 17, changed));
    }
    auto changed = geometry; changed.family = strata::ModelFamily::Hy4Flash;
    CHECK(!key.matches_runtime(&graph, 17, changed));
    changed = geometry; changed.has_post_norm = !changed.has_post_norm;
    CHECK(!key.matches_runtime(&graph, 17, changed));
    changed = geometry; changed.tied_embeddings = !changed.tied_embeddings;
    CHECK(!key.matches_runtime(&graph, 17, changed));
    TokenGraphBinding second{&other_graph, &other_table, &other_parts, 31, 37, 41, geometry, 99, false};
    CHECK(key.flush_us == 7 && key.strict_fence && second.flush_us == 99 && !second.strict_fence);
    second = {};
    CHECK(!second.matches_runtime(&other_graph, 31, geometry) && key.matches_runtime(&graph, 17, geometry));
    return 0;
}

int test_shape_graph_cache_r6_lane1() {
    using namespace strata::core;

    static_assert(std::is_trivially_copyable_v<ShapeGraphKey>);

    set_env_var("STRATA_HIP_GRAPH", nullptr);
    // 1. Dynamic std::getenv switches (never static-const cached, =0/false/off disables cleanly).
    set_env_var(kShapeGraphCacheEnvVar, nullptr);
    CHECK(!shape_graph_cache_enabled(false));
    CHECK(shape_graph_cache_enabled(true));

    set_env_var(kShapeGraphCacheEnvVar, "1");
    CHECK(shape_graph_cache_enabled(false));
    set_env_var(kShapeGraphCacheEnvVar, "true");
    CHECK(shape_graph_cache_enabled(false));
    set_env_var(kShapeGraphCacheEnvVar, "ON");
    CHECK(shape_graph_cache_enabled(false));
    set_env_var(kShapeGraphCacheEnvVar, "0");
    CHECK(!shape_graph_cache_enabled(true));
    set_env_var(kShapeGraphCacheEnvVar, "false");
    CHECK(!shape_graph_cache_enabled(true));
    set_env_var(kShapeGraphCacheEnvVar, "off");
    CHECK(!shape_graph_cache_enabled(true));

    set_env_var(kShapeGraphMaxShapesEnvVar, nullptr);
    CHECK(shape_graph_max_shapes(16u) == 16u);
    set_env_var(kShapeGraphMaxShapesEnvVar, "0");
    CHECK(shape_graph_max_shapes(16u) == 0u);
    set_env_var(kShapeGraphMaxShapesEnvVar, "false");
    CHECK(shape_graph_max_shapes(16u) == 0u);
    set_env_var(kShapeGraphMaxShapesEnvVar, "off");
    CHECK(shape_graph_max_shapes(16u) == 0u);
    set_env_var(kShapeGraphMaxShapesEnvVar, "8");
    CHECK(shape_graph_max_shapes(16u) == 8u);
    set_env_var(kShapeGraphMaxShapesEnvVar, "9999");
    CHECK(shape_graph_max_shapes(16u) == kShapeGraphHardMaxShapes);
    set_env_var(kShapeGraphMaxShapesEnvVar, nullptr);

    // 2. KV bucketing & pointer signature sensitivity.
    CHECK(shape_graph_kv_bucket(0u) == 0u);
    CHECK(shape_graph_kv_bucket(1u) == 64u);
    CHECK(shape_graph_kv_bucket(64u) == 64u);
    CHECK(shape_graph_kv_bucket(65u) == 128u);
    CHECK(shape_graph_kv_bucket(1024u) == 1024u);
    CHECK(shape_graph_kv_bucket(1025u) == 2048u);

    int a = 0, b = 0, c = 0;
    const uint64_t sig1 = shape_graph_ptr_signature(&a, &b);
    const uint64_t sig2 = shape_graph_ptr_signature(&a, &c);
    CHECK(sig1 != sig2);

    // 3. Multi-shape LRU stability across n_tok=1 decode <-> n_tok=2..4 MTP spec verify.
    int destroyed_count = 0;
    auto destroy_fn = [&](int& h) {
        if (h != 0) {
            ++destroyed_count;
            h = 0;
        }
    };
    ShapeGraphLruCache<int, decltype(destroy_fn)> cache(
        destroy_fn, /*default_max_shapes=*/8u, /*vram_budget_bytes=*/8ULL << 20, kShapeGraphDisplayVramCapBytes);

    auto make_key = [&](int n_tok, uint32_t kv_bucket, uint64_t gen, GraphSpecMode mode,
                        uint64_t lora, uint64_t ptr_sig) {
        ShapeGraphKey k{};
        k.n_tok = n_tok;
        k.kv_bucket = kv_bucket;
        k.residency_gen = gen;
        k.spec_mode = static_cast<uint8_t>(mode);
        k.active_lora_hash = lora;
        k.ptr_signature = ptr_sig;
        return k;
    };

    const ShapeGraphKey k_dec1 = make_key(1, 1024u, 7u, GraphSpecMode::Decode, 0u, sig1);
    const ShapeGraphKey k_mtp2 = make_key(2, 1024u, 7u, GraphSpecMode::MtpVerify, 0u, sig1);
    const ShapeGraphKey k_mtp3 = make_key(3, 1024u, 7u, GraphSpecMode::MtpVerify, 0u, sig1);
    const ShapeGraphKey k_mtp4 = make_key(4, 1024u, 7u, GraphSpecMode::MtpVerify, 0u, sig1);

    CHECK(cache.insert(k_dec1, 101, 512ULL * 1024ULL));
    CHECK(cache.insert(k_mtp2, 102, 512ULL * 1024ULL));
    CHECK(cache.insert(k_mtp3, 103, 512ULL * 1024ULL));
    CHECK(cache.insert(k_mtp4, 104, 512ULL * 1024ULL));
    CHECK(cache.size() == 4u);

    // Alternate decode (n_tok=1) and MTP verify (n_tok=2, 3, 4) 50 times -> zero thrashing/evictions!
    for (int step = 0; step < 50; ++step) {
        int* h1 = cache.find(k_dec1);
        CHECK(h1 != nullptr && *h1 == 101);
        const ShapeGraphKey& mtp = (step % 3 == 0) ? k_mtp2 : ((step % 3 == 1) ? k_mtp3 : k_mtp4);
        int* hm = cache.find(mtp);
        CHECK(hm != nullptr && *hm == (step % 3 == 0 ? 102 : (step % 3 == 1 ? 103 : 104)));
    }
    CHECK(cache.stats().evictions == 0u);
    CHECK(cache.stats().hits == 100u);

    // 4. Safe invalidation on residency_gen, kv_grow, ptr_signature, and active_lora_hash.
    const ShapeGraphKey k_gen8 = make_key(1, 2048u, 8u, GraphSpecMode::Decode, 0xABCDu, sig2);
    CHECK(cache.insert(k_gen8, 201, 512ULL * 1024ULL));
    CHECK(cache.size() == 5u);

    // Invalidate stale residency generation (<> 8) -> removes all 4 gen=7 shapes.
    CHECK(cache.invalidate_residency_gen(8u) == 4u);
    CHECK(cache.size() == 1u);
    CHECK(cache.contains(k_gen8));
    CHECK(destroyed_count == 4);

    // KV-grow invalidation: add a 1024 bucket and grow to 2048 -> removes 1024, keeps 2048.
    const ShapeGraphKey k_kv1024 = make_key(2, 1024u, 8u, GraphSpecMode::MtpVerify, 0xABCDu, sig2);
    CHECK(cache.insert(k_kv1024, 202, 512ULL * 1024ULL));
    CHECK(cache.invalidate_kv_grow(2048u) == 1u);
    CHECK(cache.size() == 1u);
    CHECK(cache.contains(k_gen8));

    // Pointer change invalidation: switching from sig2 -> sig1 removes k_gen8.
    CHECK(cache.invalidate_ptr_signature(sig1) == 1u);
    CHECK(cache.size() == 0u);

    // LoRA invalidation.
    const ShapeGraphKey k_lora1 = make_key(1, 2048u, 8u, GraphSpecMode::Decode, 0x1111u, sig1);
    const ShapeGraphKey k_lora2 = make_key(1, 2048u, 8u, GraphSpecMode::Decode, 0x2222u, sig1);
    CHECK(cache.insert(k_lora1, 301, 512ULL * 1024ULL));
    CHECK(cache.insert(k_lora2, 302, 512ULL * 1024ULL));
    CHECK(cache.invalidate_lora(0x2222u) == 1u);
    CHECK(cache.size() == 1u);
    CHECK(cache.contains(k_lora2));

    // Live usage includes k_lora2's evictable 512 KiB. Only 128 KiB is free.
    const int before_destroy = destroyed_count;
    const uint64_t almost_full_vram = kShapeGraphDisplayVramCapBytes - (128ULL * 1024ULL);
    const auto successor = make_key(4, 2048u, 8u, GraphSpecMode::MtpVerify, 0x2222u, sig1);
    constexpr uint64_t headroom = (128u + 512u) * 1024u;
    CHECK(!cache.insert(successor, 401, headroom + 1, almost_full_vram));
    CHECK(cache.contains(k_lora2));
    CHECK(destroyed_count == before_destroy + 1);
    CHECK(cache.stats().fallbacks == 1u);
    CHECK(cache.insert(successor, 403, headroom, almost_full_vram));
    CHECK(destroyed_count == before_destroy + 2);
    CHECK(cache.stats().evictions == 1u);
    CHECK(!cache.contains(k_lora2) && cache.contains(successor));
    CHECK(cache.stats().current_vram_bytes == headroom);

    // A missing or stale sample cannot make known resident graph bytes disappear.
    for (const uint64_t live : {0ULL, 10ULL}) {
        ShapeGraphLruCache<int, decltype(destroy_fn)> small(destroy_fn, 8u, 2000u, 1000u);
        CHECK(small.insert(k_lora1, 501, 600, live));
        CHECK(small.insert(k_lora2, 502, 400, live));
        CHECK(small.size() == 2);
        CHECK(small.insert(k_lora2, 503, 401, live));
        CHECK(small.size() == 1 && small.contains(k_lora2));
        CHECK(small.stats().peak_vram_bytes == 1000);
        CHECK(small.stats().current_vram_bytes == 401);
    }

    // 6. Dynamic STRATA_HIP_GRAPH_MAX_SHAPES=0 disables inserts cleanly with fallback.
    set_env_var(kShapeGraphMaxShapesEnvVar, "0");
    CHECK(!cache.insert(make_key(3, 2048u, 8u, GraphSpecMode::MtpVerify, 0x2222u, sig1),
                        402, 512ULL * 1024ULL, 0u));
    CHECK(cache.stats().fallbacks == 2u);

    set_env_var(kShapeGraphMaxShapesEnvVar, nullptr);
    set_env_var(kShapeGraphCacheEnvVar, nullptr);
    return 0;
}

}  // namespace

int main() {
    using strata::core::BatchGraphKey;
    using strata::kernels::kWindowMaxT;
    static_assert(std::is_trivially_copyable_v<BatchGraphKey>);
    static_assert(sizeof(BatchGraphKey) <= sizeof(int) * (kWindowMaxT + 3));
    int slots[kWindowMaxT] = {};
    const BatchGraphKey empty;  // instantiate_evicting on a single-request window
    CHECK(empty == BatchGraphKey(nullptr, 1, 0, false));
    CHECK(empty == BatchGraphKey(slots, 0, 0, false));
    CHECK(empty == BatchGraphKey(slots, kWindowMaxT + 1, 0, false));
    CHECK(empty < BatchGraphKey(slots, 1, 0, false));
    CHECK(BatchGraphKey(slots, 1, 0, true) < BatchGraphKey(slots, 1, 1, false));
    CHECK(BatchGraphKey(slots, 2, 0, false) < BatchGraphKey(slots, 1, 0, true));
    CHECK(BatchGraphKey(slots, 1, 0, false) < BatchGraphKey(slots, 1, 0, true));
    std::map<std::vector<int>, int> legacy;
    std::map<BatchGraphKey, int> current;
    std::mt19937 rng(746);
    for (int run = 0; run < 20000; ++run) {
        const int n = 1 + rng() % kWindowMaxT;
        const int base = (rng() % 4) * kWindowMaxT;
        const bool off = rng() % 2;
        for (int j = 0; j < n; ++j) slots[j] = (run % 17 == 0) ? INT_MAX : int(rng() % 64);
        std::vector<int> old{base};
        old.insert(old.end(), slots, slots + n);
        old.push_back(off);
        const BatchGraphKey key(slots, n, base, off);
        legacy[old] = run;
        current[key] = run;
        slots[n - 1] ^= 32;
        CHECK(!(key == BatchGraphKey(slots, n, base, off)));
        CHECK(current.find(key)->second == run);
    }
    CHECK(legacy.size() == current.size());
    auto it = current.begin();
    for (const auto& pair : legacy) {
        CHECK(it != current.end() && pair.second == it->second);
        ++it;
    }
    CHECK(it == current.end());

    if (test_token_graph_binding() != 0 || test_shape_graph_cache_r6_lane1() != 0) {
        return 1;
    }
    std::cout << "PASS: batch_graph_key_test (legacy BatchGraphKey + Roadmap #18 ShapeGraphLruCache)\n";
    return 0;
}
