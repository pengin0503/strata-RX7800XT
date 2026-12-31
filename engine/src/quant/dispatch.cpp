// src/quant/dispatch.cpp - kernel lookup: the best kernel of an arithmetic contract that this CPU can run.
// PR #19 Lane 03 / Pack 4 Lane 9: zero-allocation Zen 5 AVX-512 selection, safe ISA/contract fallback, null/cap guards.
// R46 Stream 3: O(1) immutable direct-indexed lookup table + zero hot-path std::getenv on satisfied AVX-512 CPUs.
#include <cstdlib>
#include <cstring>
#include <limits>

#include "registry.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace {

constexpr int kMaxK = 32;
constexpr int kTypeLutSize = 48;   // covers ggml dense types F32(0)..Q2_0(42); out-of-range falls back cleanly
constexpr int kArithLutSize = 4;   // Generic(0)..Neon(3)
constexpr int kIsaLutSize = 5;     // Scalar(0)..Avx512(4)

// Strictly opt-in environment switches (default OFF -> exact baseline behavior, Delta-KLD = 0).
inline bool env_flag_enabled(const char* name) noexcept {
    const char* raw = std::getenv(name);
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool strict_zen5_avx512_enabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_AVX512_STRICT_VNNI");
}

inline bool safe_fallback_enabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_SAFE_FALLBACK");
}

inline bool dot_x4_disabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_NO_DOT_X4");
}

// Resolves the effective ISA ceiling for this CPU.
// On Zen 5 (Ryzen 7 9700X) with strict VNNI mode opted in, requires the full
// AVX-512F/DQ/BW/VL + AVX-512 VNNI + AVX2 + BMI2 bundle before selecting Avx512,
// otherwise cleanly falling back to Avx2 -> Avx1 -> Scalar.
inline Isa resolve_effective_max_isa(Isa max_isa, bool avx512_strict_satisfied) noexcept {
    if (max_isa == Isa::Avx512 && !avx512_strict_satisfied && strict_zen5_avx512_enabled()) [[unlikely]] {
        return Isa::Avx2;
    }
    return max_isa;
}

template <typename K, typename T, int N>
int gather(const T (&tables)[N], Type t, Arith a, const K** out, int cap, Type K::*field) noexcept {
    if (out == nullptr || cap <= 0) [[unlikely]] return 0;

    // Collect into a stack scratch buffer first, stable-sort best-ISA-first (zero heap allocation;
    // std::stable_sort allocates a temp buffer in libstdc++), then truncate to `cap`.
    const K* scratch[kMaxK];
    int found = 0;
    for (const T& tb : tables) {
        if (tb.v == nullptr || tb.n <= 0) continue;
        for (int i = 0; i < tb.n; ++i) {
            const K& k = tb.v[i];
            if (k.fn == nullptr) continue;
            if (k.*field == t && k.arith == a && found < kMaxK) {
                scratch[found++] = &k;
            }
        }
    }

    // Inherently stable insertion sort (descending ISA; preserves deterministic table order on ties).
    for (int i = 1; i < found; ++i) {
        const K* key = scratch[i];
        const int key_isa = static_cast<int>(key->isa);
        int j = i - 1;
        while (j >= 0 && static_cast<int>(scratch[j]->isa) < key_isa) {
            scratch[j + 1] = scratch[j];
            --j;
        }
        scratch[j + 1] = key;
    }

    const int n = found < cap ? found : cap;
    for (int i = 0; i < n; ++i) out[i] = scratch[i];
    return n;
}

template <typename K, typename T, int N>
const K* select_best(const T (&tables)[N], Type t, Arith a, Isa max_isa, Type K::*field) noexcept {
    const Caps& c = caps();
    const bool avx512_strict_ok = c.avx512 && c.avx512_vnni && c.avx2 && c.bmi2;
    const Isa effective_max = resolve_effective_max_isa(max_isa, avx512_strict_ok);
    const int effective_max_i = static_cast<int>(effective_max);
    const K* best = nullptr;
    for (const T& tb : tables) {
        if (tb.v == nullptr || tb.n <= 0) continue;
        for (int i = 0; i < tb.n; ++i) {
            const K& k = tb.v[i];
            if (k.fn == nullptr) continue;
            const int ki = static_cast<int>(k.isa);
            if (k.*field == t && k.arith == a && ki <= effective_max_i && isa_ok(k.isa)) {
                if (best == nullptr || ki > static_cast<int>(best->isa)) {
                    best = &k;
                    if (k.isa == effective_max) return best;   // cannot beat effective_max; early exit
                }
            }
        }
    }
    return best;
}

template <typename K, typename T, int N>
void populate_lut(const T (&tables)[N], const K* (&lut)[kTypeLutSize][kArithLutSize][kIsaLutSize], Type K::*field) noexcept {
    for (const T& tb : tables) {
        if (tb.v == nullptr || tb.n <= 0) continue;
        for (int i = 0; i < tb.n; ++i) {
            const K& k = tb.v[i];
            if (k.fn == nullptr || !isa_ok(k.isa)) continue;
            const int ti = static_cast<int>(k.*field);
            const int ai = static_cast<int>(k.arith);
            const int ki = static_cast<int>(k.isa);
            if (static_cast<unsigned>(ti) >= static_cast<unsigned>(kTypeLutSize) ||
                static_cast<unsigned>(ai) >= static_cast<unsigned>(kArithLutSize) ||
                static_cast<unsigned>(ki) >= static_cast<unsigned>(kIsaLutSize)) [[unlikely]] continue;
            for (int max_i = ki; max_i < kIsaLutSize; ++max_i) {
                if (lut[ti][ai][max_i] == nullptr || ki > static_cast<int>(lut[ti][ai][max_i]->isa)) {
                    lut[ti][ai][max_i] = &k;
                }
            }
        }
    }
}

// Purely derived from immutable compile-time kernel tables and immutable CPU caps() (zero std::getenv cached).
struct DispatchCache {
    const DotKernel* dot[kTypeLutSize][kArithLutSize][kIsaLutSize]{};
    const DotX4Kernel* dot_x4[kTypeLutSize][kArithLutSize][kIsaLutSize]{};
    const ActKernel* act[kTypeLutSize][kArithLutSize][kIsaLutSize]{};
    bool avx512_strict_satisfied = false;
};

#if defined(__GNUC__)
[[gnu::noinline, gnu::cold]]
#endif
DispatchCache build_dispatch_cache() noexcept {
    DispatchCache cache{};
    const Caps& c = caps();
    cache.avx512_strict_satisfied = c.avx512 && c.avx512_vnni && c.avx2 && c.bmi2;
    const DotTable dot_tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_dot_table(), avx2_dot_table(), avx_dot_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_dot_table(),
#endif
        generic_dot_table(),
    };
    populate_lut(dot_tables, cache.dot, &DotKernel::weight);
#ifdef STRATA_QUANT_X86_TIERS
    const DotX4Table x4_tables[] = {avx512_dot_x4_table(), avx2_dot_x4_table()};
    populate_lut(x4_tables, cache.dot_x4, &DotX4Kernel::weight);
#endif
    const ActTable act_tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_act_table(), avx2_act_table(), avx_act_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_act_table(),
#endif
        generic_act_table(),
    };
    populate_lut(act_tables, cache.act, &ActKernel::act);
    return cache;
}

inline const DispatchCache& dispatch_cache() noexcept {
    static const DispatchCache cache = build_dispatch_cache();
    return cache;
}

inline int effective_isa_idx(Isa max_isa, bool avx512_strict_satisfied) noexcept {
    return static_cast<int>(resolve_effective_max_isa(max_isa, avx512_strict_satisfied));
}

int collect_dots(Type w, Arith a, const DotKernel** out, int cap) noexcept {
    // Widest hardware tables listed first for deterministic preference and zero truncation risk.
    const DotTable tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_dot_table(), avx2_dot_table(), avx_dot_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_dot_table(),
#endif
        generic_dot_table(),
    };
    return gather(tables, w, a, out, cap, &DotKernel::weight);
}

const DotKernel* select_dot_for_arith(Type w, Arith a, Isa max_isa) noexcept {
    const DispatchCache& cache = dispatch_cache();
    const int ti = static_cast<int>(w);
    const int ai = static_cast<int>(a);
    const int ii = effective_isa_idx(max_isa, cache.avx512_strict_satisfied);
    if (static_cast<unsigned>(ti) < static_cast<unsigned>(kTypeLutSize) &&
        static_cast<unsigned>(ai) < static_cast<unsigned>(kArithLutSize) &&
        static_cast<unsigned>(ii) < static_cast<unsigned>(kIsaLutSize)) [[likely]] {
        return cache.dot[ti][ai][ii];
    }
    const DotTable tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_dot_table(), avx2_dot_table(), avx_dot_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_dot_table(),
#endif
        generic_dot_table(),
    };
    return select_best(tables, w, a, max_isa, &DotKernel::weight);
}

const ActKernel* select_act_for_arith(Type act, Arith a, Isa max_isa) noexcept {
    const DispatchCache& cache = dispatch_cache();
    const int ti = static_cast<int>(act);
    const int ai = static_cast<int>(a);
    const int ii = effective_isa_idx(max_isa, cache.avx512_strict_satisfied);
    if (static_cast<unsigned>(ti) < static_cast<unsigned>(kTypeLutSize) &&
        static_cast<unsigned>(ai) < static_cast<unsigned>(kArithLutSize) &&
        static_cast<unsigned>(ii) < static_cast<unsigned>(kIsaLutSize)) [[likely]] {
        return cache.act[ti][ai][ii];
    }
    const ActTable tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_act_table(), avx2_act_table(), avx_act_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_act_table(),
#endif
        generic_act_table(),
    };
    return select_best(tables, act, a, max_isa, &ActKernel::act);
}

}  // namespace

int dot_kernels(Type w, Arith a, const DotKernel** out, int cap) noexcept { return collect_dots(w, a, out, cap); }

const DotKernel* dot_kernel(Type w, Arith a, Isa max_isa) noexcept {
    if (const DotKernel* k = select_dot_for_arith(w, a, max_isa)) [[likely]] return k;
    // Opt-in safe fallback ladder: if the requested SIMD arithmetic contract has no runnable
    // kernel at or below `max_isa`, gracefully fall back to Generic scalar reference.
    if (a != Arith::Generic && safe_fallback_enabled()) [[unlikely]] {
        return select_dot_for_arith(w, Arith::Generic, max_isa);
    }
    return nullptr;
}

const DotKernel* dot_kernel(Type w, Arith a) noexcept { return dot_kernel(w, a, best_isa()); }

const DotX4Kernel* dot_x4_kernel(Type w, Arith a, Isa max_isa) noexcept {
    if (dot_x4_disabled()) [[unlikely]] return nullptr;
#ifdef STRATA_QUANT_X86_TIERS
    const DispatchCache& cache = dispatch_cache();
    const int ti = static_cast<int>(w);
    const int ai = static_cast<int>(a);
    const int ii = effective_isa_idx(max_isa, cache.avx512_strict_satisfied);
    if (static_cast<unsigned>(ti) < static_cast<unsigned>(kTypeLutSize) &&
        static_cast<unsigned>(ai) < static_cast<unsigned>(kArithLutSize) &&
        static_cast<unsigned>(ii) < static_cast<unsigned>(kIsaLutSize)) [[likely]] {
        return cache.dot_x4[ti][ai][ii];
    }
    const DotX4Table tables[] = {avx512_dot_x4_table(), avx2_dot_x4_table()};
    return select_best(tables, w, a, max_isa, &DotX4Kernel::weight);
#else
    (void) w;
    (void) a;
    (void) max_isa;
    return nullptr;
#endif
}

const DotX4Kernel* dot_x4_kernel(Type w, Arith a) noexcept { return dot_x4_kernel(w, a, best_isa()); }

const ActKernel* act_kernel(Type act, Arith a, Isa max_isa) noexcept {
    if (const ActKernel* k = select_act_for_arith(act, a, max_isa)) [[likely]] return k;
    if (a != Arith::Generic && safe_fallback_enabled()) [[unlikely]] {
        return select_act_for_arith(act, Arith::Generic, max_isa);
    }
    return nullptr;
}

const ActKernel* act_kernel(Type act, Arith a) noexcept { return act_kernel(act, a, best_isa()); }

QuantizedRowDotPlan prepare_quantized_row_dot(Type weight, int64_t elements,
    Arith preferred, Isa max_isa, bool allow_same_type_act) noexcept {
    if (elements <= 0 || elements > std::numeric_limits<int>::max()) return {};
    const TypeInfo* ti = type_info(weight);
    if (!ti || !ti->has_dot || (!allow_same_type_act && ti->act == weight)) return {};
    const size_t wr = row_bytes(static_cast<int>(weight), elements);
    const size_t ar = row_bytes(static_cast<int>(ti->act), elements);
    if (!wr || !ar) return {};
    const auto* dk = dot_kernel(weight, preferred, max_isa);
    if (!dk || !dk->fn || dk->weight != weight || dk->act != ti->act) return {};
    // dot_kernel can opt into generic fallback; activation must then use
    // Generic rounding too. Never mix two independently resolved modes.
    const auto* ak = act_kernel(dk->act, dk->arith, max_isa);
    if (!ak || !ak->fn || ak->act != dk->act || ak->arith != dk->arith) return {};
    const auto* x4 = dot_x4_kernel(weight, dk->arith, max_isa);
    if (x4 && (!x4->fn || x4->weight != weight || x4->act != dk->act || x4->arith != dk->arith)) x4 = nullptr;
    return {dk, x4, ak, wr, ar, static_cast<int>(elements)};
}

}  // namespace strata::quant
