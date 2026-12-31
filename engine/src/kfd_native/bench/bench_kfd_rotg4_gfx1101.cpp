#include "kfd_driver.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "kfd_hsaco_registry.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::kfd;

inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float deterministic_val(uint64_t idx, float scale) noexcept {
    uint64_t z = idx * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= (z >> 31);
    const int32_t s = static_cast<int32_t>(z & 0xFFFFu) - 32768;
    return (static_cast<float>(s) / 32768.0f) * scale;
}

struct KernelSpec {
    const char* name;
    const char* label;
    uint32_t    gx;
    uint32_t    r_blk;
    uint32_t    bx;
};

} // namespace

int main(int argc, char** argv) {
    std::string hsaco_path = "build-kfd-native-hsaco/hsaco/glimmer_attention_gfx1101.gfx1101.hsaco";
    int iters = 15;
    if (argc >= 2) hsaco_path = argv[1];
    if (argc >= 3) iters = std::max(3, std::atoi(argv[2]));

    auto drv_res = KfdDriver::open();
    if (!drv_res) {
        std::cerr << "[FAIL] KfdDriver::open: " << drv_res.error().message << "\n";
        return 1;
    }
    auto& drv = **drv_res;

    HsacoRegistry reg;
    auto loaded = reg.load_file(drv, hsaco_path);
    if (!loaded) {
        std::cerr << "[FAIL] Failed to load " << hsaco_path << ": " << loaded.error().message << "\n";
        return 1;
    }

    // Optional third argument: exact paired prepared-query microbenchmark.
    // The old split for the same S is the reference, not legacy 1Q.
    const bool check_prepared=argc>=4&&std::string_view(argv[3])=="--prepared-q";
    const bool check_pair=argc>=4&&std::string_view(argv[3])=="--tree-pair";
    if(check_prepared) {
        const auto path=std::filesystem::path(hsaco_path).parent_path()/
            "glimmer_rotg4_prepared_gfx1101.gfx1101.hsaco";
        if(!reg.load_file(drv,path.string())) {
            std::cerr<<"[FAIL] prepared-Q code object unavailable\n"; return 1;
        }
    }
    if(check_pair) {
        const auto path=std::filesystem::path(hsaco_path).parent_path()/
            "glimmer_rotg4_tree_pair_gfx1101.gfx1101.hsaco";
        if(!reg.load_file(drv,path.string())) {
            std::cerr<<"[FAIL] Tree pair code object unavailable\n";return 1;
        }
    }
    const auto* k_pair=check_pair?reg.find("glimmer_gqa16_global_rotg4_splitk_tree_pair_p2_kernel"):nullptr;
    if(check_pair&&(!k_pair||k_pair->kernarg_size!=sizeof(kv2bit::Gqa16GlobalRotG4SplitP2Args))) {
        std::cerr<<"[FAIL] Tree pair ABI unavailable\n";return 1;
    }
    const auto* k_prepare=check_prepared?reg.find("glimmer_rotg4_prepare_query_kernel"):nullptr;
    const auto* k_prepared_p1=check_prepared?reg.find("glimmer_gqa16_global_rotg4_splitk_prepared_p1_kernel"):nullptr;
    if(check_prepared&&(!k_prepare||!k_prepared_p1||
       k_prepare->kernarg_size!=sizeof(kv2bit::PrepareRotG4QArgs)||
       k_prepared_p1->kernarg_size!=sizeof(kv2bit::Gqa16GlobalRotG4SplitP1Args)+sizeof(elf::Cov5ImplicitArgs))) {
        std::cerr<<"[FAIL] prepared-Q ABI unavailable\n"; return 1;
    }
    const auto* k_evict = reg.find("glimmer_kv_evict_fp16_to_rotg4_kernel");
    const auto* k_base  = reg.find("glimmer_gqa16_global_rotg4_rows_kernel");
    const auto* k_sk_p1 = reg.find("glimmer_gqa16_global_rotg4_splitk_p1_kernel");
    const auto* k_sk_p2 = reg.find("glimmer_gqa16_global_rotg4_splitk_p2_kernel");
    if (!k_evict || !k_base || ((check_prepared||check_pair)&&(!k_sk_p1||!k_sk_p2))) {
        std::cerr << "[FAIL] Missing baseline RotG4 kernels in " << hsaco_path << "\n";
        return 1;
    }

    const std::vector<KernelSpec> candidates = {
        {"glimmer_gqa16_global_rotg4_rows_kernel",      "base_1q_1w",    32u, 1u,  32u},
        {"glimmer_gqa16_global_rotg4_coop16q_kernel",   "coop16q_16x",    2u, 1u, 128u},
        {"glimmer_gqa16_global_rotg4_coop16q_r2_kernel","coop16q_r2_32x", 2u, 2u, 256u},
    };

    std::cout << "=== RotG4 Kernel Metadata (" << hsaco_path << ") ===\n";
    for (const auto& c : candidates) {
        const auto* rk = reg.find(c.name);
        if (!rk) {
            std::cout << "  " << std::left << std::setw(16) << c.label << " [MISSING]\n";
            continue;
        }
        std::cout << "  " << std::left << std::setw(16) << c.label
                  << " lds=" << rk->group_segment_fixed_size
                  << " scratch=" << rk->private_segment_fixed_size
                  << " wave32=" << (rk->wave32 ? 1 : 0)
                  << " karg=" << rk->kernarg_size << "\n";
        if (rk->private_segment_fixed_size != 0u || rk->group_segment_fixed_size > 32768u || !rk->wave32) {
            std::cerr << "[FAIL] Invariant violation on " << c.name << "\n";
            return 1;
        }
    }
    for (const auto* rk : {k_sk_p1, k_sk_p2,k_prepare,k_prepared_p1,k_pair}) {
        if (!rk) continue;
        std::cout << "  " << std::left << std::setw(42) << rk->symbol
                  << " lds=" << rk->group_segment_fixed_size
                  << " scratch=" << rk->private_segment_fixed_size
                  << " wave32=" << (rk->wave32 ? 1 : 0)
                  << " karg=" << rk->kernarg_size << "\n";
        if (rk->private_segment_fixed_size != 0u || rk->group_segment_fixed_size > 32768u || !rk->wave32) {
            std::cerr << "[FAIL] Invariant violation on " << rk->symbol << "\n";
            return 1;
        }
    }

    auto cq_res = drv.create_compute_queue();
    if (!cq_res) {
        std::cerr << "[FAIL] create_compute_queue: " << cq_res.error().message << "\n";
        return 1;
    }
    auto cq = *cq_res;
    auto ring = cq.as_compute_ring();

    KernargArena arena;
    if (!arena.init(drv, 4ull << 20)) {
        std::cerr << "[FAIL] KernargArena init failed\n";
        return 1;
    }

    auto gtt_ctrl = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096, true);
    auto ib_buf   = drv.alloc_buffer(MemoryDomain::GttCoherent, 65536, true, abi::kGpuPageSize, true);
    auto pos_buf  = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096, true);
    auto mask_buf = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096, true);

    constexpr uint32_t kMaxRows = 64u;
    constexpr uint32_t kMaxCtx  = 262144u;
    constexpr uint32_t kMaxColdBlks = kv2bit::RotG4KvLayout::blocks_for(kMaxCtx);
    constexpr uint32_t kSinkToks = 64u;
    constexpr uint32_t kRecentToks = 2048u;
    constexpr uint32_t kKvWidth = 256u; // 2 KV heads * 128

    // Allocate all tensor buffers in VRAM (cpu_map=true via Large BAR) for true HBM/MALL bandwidth
    auto q_buf      = drv.alloc_buffer(MemoryDomain::VramData, kMaxRows * 4096ull * sizeof(float), true);
    auto gate_buf   = drv.alloc_buffer(MemoryDomain::VramData, kMaxRows * 4096ull * sizeof(float), true);
    auto out_ref_b  = drv.alloc_buffer(MemoryDomain::VramData, kMaxRows * 4096ull * sizeof(float), true);
    auto out_cand_b = drv.alloc_buffer(MemoryDomain::VramData, kMaxRows * 4096ull * sizeof(float), true);
    auto k_hot_buf  = drv.alloc_buffer(MemoryDomain::VramData, (kSinkToks + kRecentToks) * kKvWidth * 2ull, true);
    auto v_hot_buf  = drv.alloc_buffer(MemoryDomain::VramData, (kSinkToks + kRecentToks) * kKvWidth * 2ull, true);
    auto tk_buf     = drv.alloc_buffer(MemoryDomain::VramData, 16ull * kKvWidth * 2ull, true);
    auto tv_buf     = drv.alloc_buffer(MemoryDomain::VramData, 16ull * kKvWidth * 2ull, true);
    auto k_cold_buf = drv.alloc_buffer(MemoryDomain::VramData, uint64_t{kMaxColdBlks} * kv2bit::RotG4KvLayout::kKBlockBytes, true);
    auto v_cold_buf = drv.alloc_buffer(MemoryDomain::VramData, uint64_t{kMaxColdBlks} * kv2bit::RotG4KvLayout::kVBlockBytes, true);
    // Split-K partials scratch (supports up to 64 rows x 32 Q x 32 splits)
    constexpr uint32_t kMaxSplits = 32u;
    const uint64_t max_stat_elems = uint64_t{kMaxRows} * 32ull * kMaxSplits;
    auto part_a_buf = drv.alloc_buffer(MemoryDomain::VramData, max_stat_elems * 128ull * sizeof(float), false);
    auto part_m_buf = drv.alloc_buffer(MemoryDomain::VramData, max_stat_elems * sizeof(float), false);
    auto part_l_buf = drv.alloc_buffer(MemoryDomain::VramData, max_stat_elems * sizeof(float), false);

    if (!gtt_ctrl || !ib_buf || !pos_buf || !mask_buf || !q_buf || !gate_buf || !out_ref_b ||
        !out_cand_b || !k_hot_buf || !v_hot_buf || !tk_buf || !tv_buf || !k_cold_buf || !v_cold_buf ||
        !part_a_buf || !part_m_buf || !part_l_buf) {
        std::cerr << "[FAIL] Buffer allocation failed\n";
        return 1;
    }

    auto* q_h = static_cast<float*>(q_buf->host_ptr);
    auto* g_h = static_cast<float*>(gate_buf->host_ptr);
    for (size_t i = 0; i < kMaxRows * 4096ull; ++i) {
        q_h[i] = deterministic_val(i + 1000ull, 0.8f);
        g_h[i] = deterministic_val(i + 900000ull, 1.5f);
    }
    auto* kh_h = static_cast<uint16_t*>(k_hot_buf->host_ptr);
    auto* vh_h = static_cast<uint16_t*>(v_hot_buf->host_ptr);
    for (size_t i = 0; i < (kSinkToks + kRecentToks) * kKvWidth; ++i) {
        kh_h[i] = f32_to_f16_bits(deterministic_val(i + 2000000ull, 1.2f));
        vh_h[i] = f32_to_f16_bits(deterministic_val(i + 4000000ull, 1.0f));
    }
    auto* tk_h = static_cast<uint16_t*>(tk_buf->host_ptr);
    auto* tv_h = static_cast<uint16_t*>(tv_buf->host_ptr);
    for (size_t i = 0; i < 16ull * kKvWidth; ++i) {
        tk_h[i] = f32_to_f16_bits(deterministic_val(i + 6000000ull, 1.2f));
        tv_h[i] = f32_to_f16_bits(deterministic_val(i + 7000000ull, 1.0f));
    }
    auto* masks_h = static_cast<uint16_t*>(mask_buf->host_ptr);
    // Realistic Tree16 causal/branching masks
    for (uint32_t r = 0; r < 16u; ++r) {
        uint16_t m = 0;
        for (uint32_t j = 0; j <= r; ++j) {
            if (j <= 3 || (j % 2 == r % 2) || j == r) m |= static_cast<uint16_t>(1u << j);
        }
        masks_h[r] = m;
    }

    auto* ctrl = new (gtt_ctrl->host_ptr) GttControlSlot{};
    const uint64_t fence_va = gtt_ctrl->gpu_va + offsetof(GttControlSlot, seq_verify_done);
    uint32_t seq = 0;

    auto run_ib = [&](const pm4::StaticIB& ib) {
        ++seq;
        ring.submit_ib_step(ib, fence_va, seq, false);
        if (!spin_wait_gtt_seq(&ctrl->seq_verify_done, seq, 200'000'000u)) {
            std::cerr << "[FAIL] KFD timeout at seq=" << seq << "\n";
            std::exit(1);
        }
    };

    // Encode 32 distinct cold blocks with the real GPU RotG4 evict kernel, then replicate across kMaxColdBlks
    constexpr uint32_t kUniqueBlks = 32u;
    const uint64_t k_recent_va = k_hot_buf->gpu_va + kSinkToks * kKvWidth * 2ull;
    const uint64_t v_recent_va = v_hot_buf->gpu_va + kSinkToks * kKvWidth * 2ull;
    {
        pm4::StaticIB ib{static_cast<uint32_t*>(ib_buf->host_ptr), ib_buf->gpu_va, 0u, 16384u};
        for (uint32_t b = 0; b < kUniqueBlks; ++b) {
            const uint32_t rhead = (b * 64u) & (kRecentToks - 1u);
            if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_evict, 2u, 64u, 1u, 32u, 1u, 1u,
                    kv2bit::KvEvictFp16To2BitArgs{k_recent_va, k_cold_buf->gpu_va, 0ull, rhead, b, 5, 0}) ||
                !HsacoRegistry::emit_kernel(ib, arena, drv, *k_evict, 2u, 64u, 1u, 32u, 1u, 1u,
                    kv2bit::KvEvictFp16To2BitArgs{v_recent_va, v_cold_buf->gpu_va, 0ull, rhead, b, 4, 0})) {
                std::cerr << "[FAIL] Evict emit failed\n";
                return 1;
            }
        }
        ib.emit_intra_chain_barrier();
        ib.finalize();
        run_ib(ib);
    }
    // Replicate 32 unique encoded blocks across the cold pool
    {
        auto* kc = static_cast<uint8_t*>(k_cold_buf->host_ptr);
        auto* vc = static_cast<uint8_t*>(v_cold_buf->host_ptr);
        for (uint32_t b = kUniqueBlks; b < kMaxColdBlks; b += kUniqueBlks) {
            const uint32_t n = std::min(kUniqueBlks, kMaxColdBlks - b);
            std::memcpy(kc + size_t{b} * kv2bit::RotG4KvLayout::kKBlockBytes, kc,
                        size_t{n} * kv2bit::RotG4KvLayout::kKBlockBytes);
            std::memcpy(vc + size_t{b} * kv2bit::RotG4KvLayout::kVBlockBytes, vc,
                        size_t{n} * kv2bit::RotG4KvLayout::kVBlockBytes);
        }
    }

    struct Case {
        const char* label;
        int32_t     base_pos;
        uint32_t    rows;
        bool        tree;
    };
    const std::vector<Case> cases = {
        {"38.4K_M1_AR",     38400,  1u, false},
        {"38.4K_M16_Tree",  38401, 16u, true},
        {"38.4K_M64_PF64",  38400, 64u, false},
        {"128K_M16_Tree",  128000, 16u, true},
        {"256K_M16_Tree",  256000, 16u, true},
        {"256K_M64_PF64",  256000, 64u, false},
    };

    auto* pos_h = static_cast<int32_t*>(pos_buf->host_ptr);
    bool all_ok = true;

    // Warm up RX 7800 XT DPM SCLK to steady boost clock (~200 ms heavy run) before timing
    {
        *pos_h = 38400;
        arena.reset();
        pm4::StaticIB ib{static_cast<uint32_t*>(ib_buf->host_ptr), ib_buf->gpu_va, 0u, 16384u};
        kv2bit::Gqa16Global2BitArgs wa{
            q_buf->gpu_va, gate_buf->gpu_va, k_hot_buf->gpu_va, v_hot_buf->gpu_va,
            k_cold_buf->gpu_va, 0ull, v_cold_buf->gpu_va, 0ull, out_cand_b->gpu_va,
            pos_buf->gpu_va, 0ull, 0ull, 0ull, 0.08838834764831845f, 64u};
        HsacoRegistry::emit_kernel(ib, arena, drv, *k_base, 32u, 64u, 1u, 32u, 1u, 1u, wa);
        ib.emit_intra_chain_barrier();
        ib.finalize();
        const auto tw0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() < 250.0) {
            run_ib(ib);
        }
    }

    std::cout << "\n=== RotG4 Real RX 7800 XT A/B & Bit-Exact Parity (DPM boosted, iters=" << iters << ") ===\n";
    for (const auto& tc : cases) {
        *pos_h = tc.base_pos;
        std::cout << "\n[" << tc.label << " | base=" << tc.base_pos << " rows=" << tc.rows
                  << (tc.tree ? " tree" : " causal") << "]\n";
        double base_ms = 0.0;
        std::vector<float> ref_host(tc.rows * 4096ull);

        for (const auto& c : candidates) {
            const auto* rk = reg.find(c.name);
            if (!rk) continue;
            const bool is_base = (std::strcmp(c.name, k_base->symbol.c_str()) == 0) ||
                                 (std::string_view(c.label) == "base_1q_1w");
            const uint64_t out_va = is_base ? out_ref_b->gpu_va : out_cand_b->gpu_va;
            const uint32_t gy = (tc.rows + c.r_blk - 1u) / c.r_blk;

            arena.reset();
            pm4::StaticIB ib{static_cast<uint32_t*>(ib_buf->host_ptr), ib_buf->gpu_va, 0u, 16384u};
            kv2bit::Gqa16Global2BitArgs args{
                q_buf->gpu_va, gate_buf->gpu_va,
                k_hot_buf->gpu_va, v_hot_buf->gpu_va,
                k_cold_buf->gpu_va, 0ull,
                v_cold_buf->gpu_va, 0ull,
                out_va, pos_buf->gpu_va,
                tc.tree ? tk_buf->gpu_va : 0ull,
                tc.tree ? tv_buf->gpu_va : 0ull,
                tc.tree ? mask_buf->gpu_va : 0ull,
                0.08838834764831845f,
                tc.rows
            };
            if (!HsacoRegistry::emit_kernel(ib, arena, drv, *rk, c.gx, gy, 1u, c.bx, 1u, 1u, args)) {
                std::cerr << "[FAIL] emit_kernel failed for " << c.label << "\n";
                return 1;
            }
            ib.emit_intra_chain_barrier();
            ib.finalize();

            // Warmup (2 runs)
            run_ib(ib);
            run_ib(ib);

            std::vector<double> times;
            times.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                run_ib(ib);
                const auto t1 = std::chrono::steady_clock::now();
                times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(times.begin(), times.end());
            const double med_ms = times[times.size() / 2];

            if (is_base) {
                base_ms = med_ms;
                std::memcpy(ref_host.data(), out_ref_b->host_ptr, ref_host.size() * sizeof(float));
                std::cout << "  " << std::left << std::setw(16) << c.label
                          << " 1L=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                          << "  13L=" << std::setw(7) << (med_ms * 13.0) << " ms"
                          << "  speedup=1.00x  [BASELINE]\n";
            } else {
                const auto* cand_h = static_cast<const float*>(out_cand_b->host_ptr);
                float max_abs = 0.0f;
                size_t exact = 0;
                size_t nan_cnt = 0;
                const size_t n = ref_host.size();
                for (size_t i = 0; i < n; ++i) {
                    const float a = ref_host[i];
                    const float b = cand_h[i];
                    if (!std::isfinite(b)) { ++nan_cnt; continue; }
                    uint32_t ua = 0, ub = 0;
                    std::memcpy(&ua, &a, 4);
                    std::memcpy(&ub, &b, 4);
                    if (ua == ub) ++exact;
                    const float d = std::fabs(a - b);
                    if (d > max_abs) max_abs = d;
                }
                const bool pass = (nan_cnt == 0 && max_abs <= 1e-5f);
                if (!pass) all_ok = false;
                std::cout << "  " << std::left << std::setw(16) << c.label
                          << " 1L=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                          << "  13L=" << std::setw(7) << (med_ms * 13.0) << " ms"
                          << "  speedup=" << std::setprecision(2) << (base_ms / med_ms) << "x"
                          << "  max_diff=" << std::scientific << std::setprecision(2) << max_abs
                          << "  bit_exact=" << exact << "/" << n
                          << (pass ? "  [PASS]" : "  [FAIL]") << "\n";
            }
        }

        // Also sweep Split-K 2-Pass (Pass 1 + barrier + Pass 2 in one StaticIB)
        if (k_sk_p1 && k_sk_p2) {
            std::vector<uint32_t> splits;
            if (tc.rows == 1u)       splits = {8u, 16u, 32u};
            else if (tc.rows <= 16u) splits = {2u, 4u, 8u, 16u};
            else                     splits = {2u, 4u};
            for (uint32_t S : splits) {
              std::vector<float> split_ref;
              const bool can_prepare=bool(kv2bit::prepared_rotg4_q_plan(
                  check_prepared,32,2,128,tc.rows,S,q_buf->gpu_va,q_buf->size,
                  out_cand_b->gpu_va,out_cand_b->size));
              const auto pair=kv2bit::rotg4_tree_pair_plan(check_pair,32,2,128,tc.rows,
                  tc.tree?mask_buf->gpu_va:0,tc.tree?tk_buf->gpu_va:0,tc.tree?tv_buf->gpu_va:0);
              for(unsigned mode=0;mode<((can_prepare||pair)?2u:1u);++mode) {
                arena.reset();
                pm4::StaticIB ib{static_cast<uint32_t*>(ib_buf->host_ptr), ib_buf->gpu_va, 0u, 16384u};
                kv2bit::Gqa16GlobalRotG4SplitP1Args p1{
                    q_buf->gpu_va, k_cold_buf->gpu_va, v_cold_buf->gpu_va,
                    part_a_buf->gpu_va, part_m_buf->gpu_va, part_l_buf->gpu_va,
                    pos_buf->gpu_va, tc.tree ? mask_buf->gpu_va : 0ull,
                    0.08838834764831845f, tc.rows, S, 0u};
                kv2bit::Gqa16GlobalRotG4SplitP2Args p2{
                    q_buf->gpu_va, gate_buf->gpu_va, k_hot_buf->gpu_va, v_hot_buf->gpu_va,
                    part_a_buf->gpu_va, part_m_buf->gpu_va, part_l_buf->gpu_va,
                    out_cand_b->gpu_va, pos_buf->gpu_va,
                    tc.tree ? tk_buf->gpu_va : 0ull, tc.tree ? tv_buf->gpu_va : 0ull,
                    tc.tree ? mask_buf->gpu_va : 0ull,
                    0.08838834764831845f, tc.rows, S, 0u};
                const uint32_t gy_p1 = (tc.rows + 1u) / 2u;
                if(mode&&can_prepare) {
                    if(!HsacoRegistry::emit_kernel(ib,arena,drv,*k_prepare,8u,tc.rows,1u,128u,1u,1u,
                        kv2bit::PrepareRotG4QArgs{p1.q_in,p2.out_f32,p1.base_pos,p1.masks,p1.attn_scale,tc.rows})) {
                        std::cerr<<"[FAIL] prepare query dispatch\n";return 1;
                    }
                    ib.emit_intra_chain_barrier();
                    p1.q_in=p2.out_f32;
                }
                if (!HsacoRegistry::emit_kernel(ib, arena, drv, *(mode&&can_prepare?k_prepared_p1:k_sk_p1), 2u, gy_p1, S, 256u, 1u, 1u, p1)) {
                    std::cerr << "[FAIL] emit splitk p1 failed\n"; return 1;
                }
                ib.emit_intra_chain_barrier();
                if (!HsacoRegistry::emit_kernel(ib, arena, drv, *(mode&&pair?k_pair:k_sk_p2),
                    mode&&pair?pair->grid_x:8u,mode&&pair?pair->grid_y:tc.rows,1u,32u,1u,1u,p2)) {
                    std::cerr << "[FAIL] emit splitk p2 failed\n"; return 1;
                }
                ib.emit_intra_chain_barrier();
                ib.finalize();

                run_ib(ib);
                run_ib(ib);
                std::vector<double> times;
                times.reserve(static_cast<size_t>(iters));
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    run_ib(ib);
                    const auto t1 = std::chrono::steady_clock::now();
                    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(times.begin(), times.end());
                const double med_ms = times[times.size() / 2];

                const auto* cand_h = static_cast<const float*>(out_cand_b->host_ptr);
                float max_abs = 0.0f;
                size_t nan_cnt = 0;
                const size_t n = ref_host.size();
                for (size_t i = 0; i < n; ++i) {
                    const float b = cand_h[i];
                    if (!std::isfinite(b)) { ++nan_cnt; continue; }
                    const float d = std::fabs(ref_host[i] - b);
                    if (d > max_abs) max_abs = d;
                }
                if(!mode&&(can_prepare||pair))split_ref.assign(cand_h,cand_h+n);
                const bool exact=!mode||(split_ref.size()==n&&
                    std::memcmp(cand_h,split_ref.data(),n*sizeof(float))==0);
                const bool pass = (nan_cnt == 0 && max_abs <= 1e-4f && exact);
                if (!pass) all_ok = false;
                const std::string lbl = (mode?(can_prepare?"prepared_S":"treepair_S"):"splitk_S") + std::to_string(S);
                std::cout << "  " << std::left << std::setw(16) << lbl
                          << " 1L=" << std::fixed << std::setprecision(3) << std::setw(7) << med_ms << " ms"
                          << "  13L=" << std::setw(7) << (med_ms * 13.0) << " ms"
                          << "  speedup=" << std::setprecision(2) << (base_ms / med_ms) << "x"
                          << "  max_diff=" << std::scientific << std::setprecision(2) << max_abs
                          << (mode?(exact?" bitwise=PASS":" bitwise=FAIL"):"")
                          << (pass ? "  [PASS]" : "  [FAIL]") << "\n";
              }
            }
        }
    }

    arena.destroy(drv);
    drv.destroy_queue(cq);
    drv.free_buffer(*part_l_buf);
    drv.free_buffer(*part_m_buf);
    drv.free_buffer(*part_a_buf);
    drv.free_buffer(*k_cold_buf);
    drv.free_buffer(*v_cold_buf);
    drv.free_buffer(*tv_buf);
    drv.free_buffer(*tk_buf);
    drv.free_buffer(*v_hot_buf);
    drv.free_buffer(*k_hot_buf);
    drv.free_buffer(*out_cand_b);
    drv.free_buffer(*out_ref_b);
    drv.free_buffer(*gate_buf);
    drv.free_buffer(*q_buf);
    drv.free_buffer(*mask_buf);
    drv.free_buffer(*pos_buf);
    drv.free_buffer(*ib_buf);
    drv.free_buffer(*gtt_ctrl);

    return all_ok ? 0 : 1;
}
