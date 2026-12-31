// Native (GGUF-form) experts: ggml activation quantizers and format-specific CPU row kernels.
// Default keeps the existing dispatch. WindowInvariant preserves that dispatch's single-token arithmetic
// while retaining shared weight decoding where the grouped kernel gives the same result.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/quant/dot_x4_policy.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/row_prefetch.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels::cpu {
namespace {

using namespace pq;

inline bool mul_overflow_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) return true;
    out = a * b;
    return false;
}

inline bool add_overflow_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max)() - a) return true;
    out = a + b;
    return false;
}

inline int parse_int_strtol(const char* s, int fallback) noexcept {
    if (s == nullptr || s[0] == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return fallback;
    return (int) v;
}

inline int parse_int_csv_elem(const char* s, int fallback) noexcept {
    if (s == nullptr || s[0] == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || (*end != '\0' && *end != ',') || errno == ERANGE || v < INT_MIN || v > INT_MAX) return fallback;
    return (int) v;
}

inline int env_int(const char* name, int fallback) noexcept {
    return parse_int_strtol(std::getenv(name), fallback);
}

inline float swiglu_f32(float g, float u) { return (g / (1.f + std::exp(-g))) * u; }

struct SynthRng {
    uint32_t seed;
    uint32_t next() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    }
};

void fill_synth_weights(std::vector<uint8_t>& w, int rows, size_t rb, size_t nb, size_t bb,
                        SynthRng& rng, bool dual_scale = false, int type = 0) {
    w.resize((size_t) rows * rb);
    for (auto& b : w) b = (uint8_t) rng.next();
    for (int r = 0; r < rows; ++r) {
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* d = &w[(size_t) r * rb + k * bb];
            if (type == 29) {
                uint16_t sc[4];
                std::memcpy(sc, d + 48, 8);
                const uint16_t sv = 0x2e66;
                sc[0] = (uint16_t) ((sc[0] & 0x0fffu) | ((sv & 0x000fu) << 12));
                sc[1] = (uint16_t) ((sc[1] & 0x0fffu) | ((sv & 0x00f0u) << 8));
                sc[2] = (uint16_t) ((sc[2] & 0x0fffu) | ((sv & 0x0f00u) << 4));
                sc[3] = (uint16_t) ((sc[3] & 0x0fffu) | (sv & 0xf000u));
                std::memcpy(d + 48, sc, 8);
            } else if (type == 14 && bb >= 210) {
                d[208] = 0x66;
                d[209] = 0x2e;   // Q6_K stores fp16 d at offset 208
            } else {
                d[0] = 0x66;
                d[1] = 0x2e;   // d ~ 0.1 (f16)
                if (dual_scale) { d[2] = 0x66; d[3] = 0x2e; }
            }
        }
    }
}

void fill_synth_acts(const Tr& ta, int n, int nt, size_t ab, std::vector<uint8_t>& act,
                     const void** ap, SynthRng& rng, bool scale_t3 = false) {
    act.resize((size_t) nt * ab);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        const float mul = (scale_t3 && (t % 3 == 0)) ? 4.f : 1.f;
        for (auto& v : x) v = ((float) (rng.next() % 2001) - 1000.f) * 0.001f * mul;
        ta.from_float(x.data(), act.data() + (size_t) t * ab, n);
        ap[t] = act.data() + (size_t) t * ab;
    }
}

bool tq_rows_own(int type) {
    if (!tq_supported(type)) return false;
    if (tq_kernels_enabled()) return true;
#if defined(STRATA_OWN_CPU_QUANT)
    return !traits(type).has_dot();
#else
    return type >= (int) GGML_TYPE_COUNT || !traits(type).has_dot();
#endif
}

// Self-verification against the linked dot product (bit-exact parity checks, memoized once per type).
bool iq4nl_reference_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTIq4nl), t8 = traits(kTQ8_0);
        if (!tr.has_dot() || !t8.has_from_float()) return false;
        SynthRng rng{4242u};
        for (const int n : {64, 96, 160, 640}) {
            constexpr int rows = 16;
            const size_t rb = row_size_of(kTIq4nl, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w, act;
            fill_synth_weights(w, rows, rb, nb, bb, rng);
            const void* hp[1];
            fill_synth_acts(t8, n, 1, row_size_of(kTQ8_0, (int64_t) n), act, hp, rng);
            std::vector<float> got((size_t) rows), want((size_t) rows);
            float* op[1] = {got.data()};
            iq4nl_reference_rows(w.data(), rb, n, hp, 1, op, 0, rows);
            for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) r], w.data() + (size_t) r * rb, hp[0]);
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=%d): its dot runs per token instead\n", n);
                return false;
            }
        }
        return true;
    }();
    return ok;
}

template <typename Tag, typename Fn>
bool cached_type_check(int type, Fn&& fn) {
    if (type <= 0 || type >= 32) return false;
    alignas(64) static std::atomic<int> fast[32]{};
    const int cached = fast[type].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    const int again = fast[type].load(std::memory_order_relaxed);
    if (again != 0) return again > 0;
    const bool ok = fn(type);
    fast[type].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool iq512_reference_ok(int type) {
    struct Tag {};
    return cached_type_check<Tag>(type, [](int t) {
        const Tr tr = traits(t), t8 = traits(kTQ8_K);
        if (!tr.has_dot() || !t8.has_from_float()) return false;
        constexpr int n = 2560, rows = 24;
        const size_t rb = row_size_of(t, n), nb = (size_t) n / 256, bb = rb / nb;
        SynthRng rng{777u};
        std::vector<uint8_t> w, act;
        fill_synth_weights(w, 2 * rows, rb, nb, bb, rng);
        const void* ap[1];
        fill_synth_acts(t8, n, 1, row_size_of(kTQ8_K, n), act, ap, rng);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        float* fp[1] = {got.data()};
        iq512_reference_gu_rows(t, w.data(), rb, (size_t) rows * rb, n, ap, 1, fp, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tr.dot(n, &g, w.data() + (size_t) r * rb, ap[0]);
            tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[0]);
            want[(size_t) r] = swiglu_f32(g, u);
        }
        const bool ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the window-invariant 512-bit rows of type %d differ from this ggml-cpu's dot: its dot runs per token instead\n", t);
        return ok;
    });
}

bool x512_one_ok(int type) {
    struct Tag {};
    return cached_type_check<Tag>(type, [](int t) {
        const Tr tr = traits(t), t8 = traits(kTQ8_K);
        if (!tr.has_dot() || !t8.has_from_float() || !iq512x_supported(t)) return false;
        constexpr int n = 2560, rows = 24, nt = 3;
        const size_t rb = row_size_of(t, n), nb = (size_t) n / 256, bb = rb / nb;
        SynthRng rng{12345u + (uint32_t) t};
        std::vector<uint8_t> w, act;
        fill_synth_weights(w, rows, rb, nb, bb, rng, false, t);
        const void* ap[nt];
        fill_synth_acts(t8, n, nt, row_size_of(kTQ8_K, n), act, ap, rng);
        std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
        float* op[nt];
        for (int k = 0; k < nt; ++k) op[k] = &got[(size_t) k * rows];
        iq512x_rows(t, w.data(), rb, n, ap, nt, op, 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) k * rows + r], w.data() + (size_t) r * rb, ap[k]);
        bool ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (ok) {
            std::vector<float> got1((size_t) rows);
            float* op1[1] = {got1.data()};
            iq512x_rows(t, w.data(), rb, n, ap, 1, op1, 0, rows);
            ok = std::memcmp(got1.data(), want.data(), (size_t) rows * sizeof(float)) == 0;
        }
        if (!ok) std::fprintf(stderr, "strata: the 512-bit exact one-token rows of type %d differ from this ggml-cpu's dot: not used\n", t);
        return ok;
    });
}

bool iq512f_ok(int type) {
    struct Tag {};
    return cached_type_check<Tag>(type, [](int t) {
        const Tr tr = traits(t), t8 = traits(kTQ8_K);
        if (!tr.has_dot() || !t8.has_from_float() || !iq512f_supported(t)) return false;
        constexpr int n = 2560, rows = 24, nt = 3;
        const size_t rb = row_size_of(t, n), nb = (size_t) n / 256, bb = rb / nb;
        SynthRng rng{4711u + (uint32_t) t};
        std::vector<uint8_t> w, act;
        fill_synth_weights(w, 2 * rows, rb, nb, bb, rng, false, t);
        const void* ap[nt];
        fill_synth_acts(t8, n, nt, row_size_of(kTQ8_K, n), act, ap, rng);
        std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
        float* fp[nt];
        for (int k = 0; k < nt; ++k) fp[k] = &got[(size_t) k * rows];
        iq512_fused_gu_rows(t, w.data(), rb, (size_t) rows * rb, n, ap, nt, fp, 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) {
                float g = 0.f, u = 0.f;
                tr.dot(n, &g, w.data() + (size_t) r * rb, ap[k]);
                tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[k]);
                want[(size_t) k * rows + r] = swiglu_f32(g, u);
            }
        bool ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (ok) {
            std::vector<float> got1((size_t) rows);
            float* fp1[1] = {got1.data()};
            iq512_fused_gu_rows(t, w.data(), rb, (size_t) rows * rb, n, ap, 1, fp1, 0, rows);
            ok = std::memcmp(got1.data(), want.data(), (size_t) rows * sizeof(float)) == 0;
        }
        if (!ok) std::fprintf(stderr, "strata: the fused 512-bit gate/up rows of type %d differ from this ggml-cpu's dot: not used\n", t);
        return ok;
    });
}

bool q50_512_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTQ5_0), t8 = traits(kTQ8_0);
        if (!cpu_vnni_ok() || !tr.has_dot() || !t8.has_from_float()) return false;
        SynthRng rng{31337u};
        for (const int n : {96, 640}) {
            constexpr int rows = 16, nt = 3;
            const size_t rb = row_size_of(kTQ5_0, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w, act;
            fill_synth_weights(w, rows, rb, nb, bb, rng);
            const void* hp[nt];
            fill_synth_acts(t8, n, nt, row_size_of(kTQ8_0, n), act, hp, rng);
            std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
            float* gp[nt];
            for (int t = 0; t < nt; ++t) gp[t] = &got[(size_t) t * rows];
            q50_512_down_rows(w.data(), rb, n, hp, nt, gp, 0, rows);
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, hp[t]);
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the 512-bit Q5_0 down rows differ from this ggml-cpu's dot: not used\n");
                return false;
            }
        }
        return true;
    }();
    return ok;
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { layer_init(); });
}

inline bool env_disabled_fast(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    return parse_int_strtol(v, 0) != 0;
}

inline int dyn_row_pf_bytes() noexcept {
    if (const char* e = std::getenv("STRATA_ROW_PF"); e != nullptr && e[0] != '\0') return parse_int_strtol(e, 0);
    return env_int("STRATA_IQ3XXS_TIER1_FAST", 0) != 0 ? 4096 : 0;
}

inline int dyn_row_pf_hint() noexcept { return env_int("STRATA_ROW_PF_HINT", 1); }

inline int dyn_iq_mt_min(int gu_type) noexcept {
    const char* mt_env = std::getenv("STRATA_IQ_MT_MIN");
    if (mt_env != nullptr && mt_env[0] != '\0') return parse_int_strtol(mt_env, 2);
    if (gu_type == 21 && env_int("STRATA_IQ3S_MT1", 0) != 0 && cpu_avx2_ok() && !env_disabled_fast("STRATA_NO_IQ256") &&
        !cpu_avx512_ok() && iq256_gather_setting() != 0 && cpu_gather_fast()) {
        return 1;
    }
    return 2;
}

// Dynamic evaluation of active STRATA_* env knobs + cached CPUID ISA predicates.
struct alignas(64) NativeExpertCfg {
    bool cpu_vnni = false;
    bool cpu_avx512 = false;
    bool cpu_avx2 = false;
    bool flav_avx2 = false;
    bool avx512 = false;
    bool avx2 = false;
    bool avx1 = false;
    bool exact_one = false;
    bool iq3xxs_tier1_fast = false;
    bool x512_one = false;
    bool iq4xs512 = false;
    int iq4xs512_min = 1;
    int fused_max = 0;
    unsigned fused_types = 0;
    bool q50_512 = false;
    int q50_min = 2;
    bool iq4nl_mt = true;
    bool nvfp4_512 = false;
    bool nvfp4_256 = false;
    int iq_mt_min = 2;
    bool iq3s_mt1 = false;
    bool no_kq512 = false;
    int kq512_min = 8;
    bool kq256 = false;
    bool no_q8k_avx2 = false;
    bool no_q8k_avx1 = false;
    bool generic_policy_loaded = false;
    int row_pf_bytes = 0;
    int row_pf_prologue = 1;
    int row_pf_hint = 1;
#if defined(STRATA_OWN_CPU_QUANT)
    int x4_mode = 0;
#endif

    constexpr NativeExpertCfg() noexcept = default;

    // A row slice uses either gate/up or down, never both. Keep the
    // switches dynamic while avoiding unrelated per-slice environment
    // scans (in particular the IQ512 list parser on every down slice).
    enum class Part { GateUp, Down };
    NativeExpertCfg(Part part, int type, int nt) noexcept {
        cpu_avx2 = cpu_avx2_ok();
        flav_avx2 = flavour_avx2();
        avx1 = !cpu_avx2 && cpu_avx1_ok() && !env_disabled_fast("STRATA_NO_IQ128");
        if (type == kNvfp4Type) {
            nvfp4_512 = cpu_avx512_ok() && !env_disabled_fast("STRATA_NO_NVFP4_512");
            nvfp4_256 = cpu_avx2 && !env_disabled_fast("STRATA_NO_NVFP4_256");
        }
        if (part == Part::Down) {
            if (type == 6) {
                q50_512 = cpu_vnni_ok() && !env_disabled_fast("STRATA_NO_Q50_512");
                q50_min = env_int("STRATA_Q50_512_MIN", 2);
            } else if (type == 20) {
                iq4nl_mt = !env_disabled_fast("STRATA_NO_IQ4NL");
                iq_mt_min = env_int("STRATA_IQ_MT_MIN", 2);
            } else if (type == 16 || type == 17 || type == 18 || type == 19 || type == 21 || type == 22 || type == 29) {
                cpu_vnni = cpu_vnni_ok();
                avx512 = cpu_vnni && !env_disabled_fast("STRATA_NO_IQ512");
            }
            return;
        }

        cpu_vnni = cpu_vnni_ok();
        // The full AVX512 probe matters only for exact-one or IQ3_S MT1.
        cpu_avx512 = (nt == 1 || type == 21) && cpu_avx512_ok();
        avx512 = cpu_vnni && !env_disabled_fast("STRATA_NO_IQ512");
        avx2 = cpu_avx2 && !env_disabled_fast("STRATA_NO_IQ256");
        const char* mt_env = std::getenv("STRATA_IQ_MT_MIN");
        iq_mt_min = (mt_env != nullptr && mt_env[0] != '\0') ? parse_int_strtol(mt_env, 2) : 2;
        iq3s_mt1 = type == 21 && (mt_env == nullptr || mt_env[0] == '\0') && env_int("STRATA_IQ3S_MT1", 0) != 0 &&
                   avx2 && !cpu_avx512 && iq256_gather_setting() != 0 && cpu_gather_fast();
        if (nt == 1) {
            if (const char* v = std::getenv("STRATA_CPU_IQ_ALL_EXACT1"))
                exact_one = v[0] == '1' && v[1] == '\0' && flav_avx2 && !flavour_avx512();
            x512_one = avx512 && !env_disabled_fast("STRATA_NO_IQ512X1");
        }
        if (!avx512) return;
        if (type == 18) iq3xxs_tier1_fast = env_int("STRATA_IQ3XXS_TIER1_FAST", 0) != 0;
        if (type == 23) {
            iq4xs512 = !env_disabled_fast("STRATA_NO_IQ4XS512");
            iq4xs512_min = env_int("STRATA_IQ4XS512_MIN", 1);
        }
        if (nt < 2) return;
        fused_max = env_int("STRATA_IQ512_FUSED_MAX", 0);
        if (nt <= fused_max) {
            const char* e = std::getenv("STRATA_IQ512_FUSED_TYPES");
            const char* at = e && *e ? e : "18,21,22";
            while (*at) {
                const int t = parse_int_csv_elem(at, 0);
                if (t > 0 && t < 32) fused_types |= 1u << t;
                const char* comma = std::strchr(at, ',');
                if (!comma) break;
                at = comma + 1;
            }
        }
    }

    // Full batch snapshot used once per NativeEnvBatchScope to avoid per-slice getenv scans.
    void refresh() noexcept {
        cpu_vnni = cpu_vnni_ok();
        cpu_avx512 = cpu_avx512_ok();
        cpu_avx2 = cpu_avx2_ok();
        flav_avx2 = flavour_avx2();
        avx512 = cpu_vnni && !env_disabled_fast("STRATA_NO_IQ512");
        avx2 = cpu_avx2 && !env_disabled_fast("STRATA_NO_IQ256");
        avx1 = !cpu_avx2 && cpu_avx1_ok() && !env_disabled_fast("STRATA_NO_IQ128");
        exact_one = false;
        if (const char* v = std::getenv("STRATA_CPU_IQ_ALL_EXACT1"))
            exact_one = v[0] == '1' && v[1] == '\0' && flav_avx2 && !flavour_avx512();
        iq3xxs_tier1_fast = avx512 && env_int("STRATA_IQ3XXS_TIER1_FAST", 0) != 0;
        x512_one = avx512 && !env_disabled_fast("STRATA_NO_IQ512X1");
        iq4xs512 = avx512 && !env_disabled_fast("STRATA_NO_IQ4XS512");
        iq4xs512_min = env_int("STRATA_IQ4XS512_MIN", 1);
        fused_max = avx512 ? env_int("STRATA_IQ512_FUSED_MAX", 0) : 0;
        fused_types = 0;
        if (fused_max >= 2) {
            const char* e = std::getenv("STRATA_IQ512_FUSED_TYPES");
            const char* at = e && *e ? e : "18,21,22";
            while (*at) {
                const int t = parse_int_csv_elem(at, 0);
                if (t > 0 && t < 32) fused_types |= 1u << t;
                const char* comma = std::strchr(at, ',');
                if (!comma) break;
                at = comma + 1;
            }
        }
        q50_512 = cpu_vnni && !env_disabled_fast("STRATA_NO_Q50_512");
        q50_min = env_int("STRATA_Q50_512_MIN", 2);
        iq4nl_mt = !env_disabled_fast("STRATA_NO_IQ4NL");
        nvfp4_512 = cpu_avx512 && !env_disabled_fast("STRATA_NO_NVFP4_512");
        nvfp4_256 = cpu_avx2 && !env_disabled_fast("STRATA_NO_NVFP4_256");
        const char* mt_env = std::getenv("STRATA_IQ_MT_MIN");
        iq_mt_min = (mt_env != nullptr && mt_env[0] != '\0') ? parse_int_strtol(mt_env, 2) : 2;
        iq3s_mt1 = (mt_env == nullptr || mt_env[0] == '\0') && env_int("STRATA_IQ3S_MT1", 0) != 0 &&
                   avx2 && !cpu_avx512 && iq256_gather_setting() != 0 && cpu_gather_fast();
        no_kq512 = env_disabled_fast("STRATA_NO_KQ512");
        kq512_min = env_int("STRATA_KQ512_MIN", 8);
        kq256 = env_int("STRATA_KQ256", 0) != 0;
        no_q8k_avx2 = env_disabled_fast("STRATA_NO_Q8K_AVX2");
        no_q8k_avx1 = env_disabled_fast("STRATA_NO_Q8K_AVX1");
        load_generic_row_policy();
    }

    // Specialized rows return before reaching this fallback.
    void load_generic_row_policy() noexcept {
        row_pf_bytes = dyn_row_pf_bytes();
        if (row_pf_bytes > 0) {
            row_pf_prologue = env_int("STRATA_ROW_PF_PRO", 1);
            row_pf_hint = dyn_row_pf_hint();
        }
#if defined(STRATA_OWN_CPU_QUANT)
        x4_mode = strata::quant::dot_x4_mode(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"));
#endif
        generic_policy_loaded = true;
    }
};

// Lock-free 4-slot ring of batch snapshots (constant-initialized, zero static constructors).
// Writers serialize under native_batch_mu(); worker reads are completely lock-free via epoch + TLS.
alignas(64) std::atomic<uint64_t> g_native_batch_seq{0};
alignas(64) std::atomic<uint64_t> g_native_batch_epoch{0};
std::mutex& native_batch_mu() { static std::mutex m; return m; }
alignas(64) int                   g_native_batch_depth = 0;
alignas(64) uint64_t              g_native_batch_active_ep = 0;
alignas(64) NativeExpertCfg       g_native_batch_slots[4]{};

inline const NativeExpertCfg* native_batch_cfg_ptr() noexcept {
    const uint64_t ep = g_native_batch_epoch.load(std::memory_order_acquire);
    if (ep == 0) return nullptr;
    thread_local uint64_t tl_ep = 0;
    thread_local NativeExpertCfg tl_snap{};
    if (tl_ep != ep) {
        std::lock_guard<std::mutex> lk(native_batch_mu());
        const uint64_t cur = g_native_batch_epoch.load(std::memory_order_relaxed);
        if (cur == 0) return nullptr;
        tl_snap = g_native_batch_slots[cur & 3u];
        tl_ep = cur;
    }
    return &tl_snap;
}
}  // namespace

void native_env_batch_begin() noexcept {
    std::lock_guard<std::mutex> lk(native_batch_mu());
    if (g_native_batch_depth++ == 0) {
        const uint64_t ep = g_native_batch_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        NativeExpertCfg& slot = g_native_batch_slots[ep & 3u];
        slot.refresh();
#if defined(__x86_64__) || defined(_M_X64)
        if (slot.cpu_vnni) iq512_env_batch_begin(ep);
#endif
        g_native_batch_active_ep = ep;
        g_native_batch_epoch.store(ep, std::memory_order_release);
    }
}

void native_env_batch_end() noexcept {
    std::lock_guard<std::mutex> lk(native_batch_mu());
    if (g_native_batch_depth <= 0) return;
    if (--g_native_batch_depth == 0) {
        const uint64_t ep = g_native_batch_active_ep;
        g_native_batch_epoch.store(0, std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
        if (ep != 0 && g_native_batch_slots[ep & 3u].cpu_vnni) iq512_env_batch_end();
#endif
        g_native_batch_active_ep = 0;
    }
}

int row_pf_bytes() noexcept {
    if (const NativeExpertCfg* bcfg = native_batch_cfg_ptr()) return bcfg->row_pf_bytes;
    return dyn_row_pf_bytes();
}
int row_pf_hint() noexcept {
    if (const NativeExpertCfg* bcfg = native_batch_cfg_ptr()) return bcfg->row_pf_hint;
    return dyn_row_pf_hint();
}
bool native_experts_available() noexcept { return true; }

// Kept out of wide-ISA translation units (#795).
bool iq512_supported(int type) noexcept { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22; }
bool iq256_supported(int type) noexcept { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23; }
bool kq256_supported(int type) noexcept { return type == 10 || type == 11 || type == 12 || type == 14 || type == 7 || type == 8; }
bool kq512_supported(int type) noexcept { return type == 12 || type == 14 || type == 7 || type == 8; }

namespace {

bool kq512_ok(int type) {
    struct Tag {};
    return cached_type_check<Tag>(type, [](int t) {
        const Tr tr = traits(t);
        if (!cpu_avx512_ok() || !kq512_supported(t) || !tr.has_dot()) return false;
        const Tr ta = traits(tr.vec_dot_type);
        if (!ta.has_from_float()) return false;
        const size_t bb = type_size_of(t);
        SynthRng rng{90210u + (uint32_t) t};
        static constexpr int ns_q4k[3] = {256, 512, 2560};
        static constexpr int ns_other[3] = {32, 96, 640};
        const int (&ns)[3] = (t == 12 || t == 14) ? ns_q4k : ns_other;
        for (const int n : ns) {
            constexpr int rows = 16, kT = 13;
            const size_t rb = row_size_of(t, (int64_t) n), nb = rb / bb;
            std::vector<uint8_t> w, act;
            fill_synth_weights(w, 2 * rows, rb, nb, bb, rng, t == 12 || t == 7, t);
            const void* ap[kT];
            fill_synth_acts(ta, n, kT, row_size_of(tr.vec_dot_type, (int64_t) n), act, ap, rng, true);
            for (const int nt : {1, 2, 5, 7, 13}) {
                std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
                float* gp[kT];
                for (int k = 0; k < nt; ++k) gp[k] = &got[(size_t) k * rows];
                if (t == 12 || t == 14) {
                    kq512_gu_rows(t, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp, 0, rows);
                    for (int k = 0; k < nt; ++k)
                        for (int r = 0; r < rows; ++r) {
                            float g = 0.f, u = 0.f;
                            tr.dot(n, &g, w.data() + (size_t) r * rb, ap[k]);
                            tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[k]);
                            want[(size_t) k * rows + r] = swiglu_f32(g, u);
                        }
                } else {
                    kq512_rows(t, w.data(), rb, n, ap, nt, gp, 0, rows);
                    for (int k = 0; k < nt; ++k)
                        for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) k * rows + r], w.data() + (size_t) r * rb, ap[k]);
                }
                if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "strata: the AVX-512 rows of type %d differ from this build's dot (n=%d, %d tokens): its dot runs per token instead\n", t, n, nt);
                    return false;
                }
            }
        }
        return true;
    });
}

// STRATA_ACT_DUMP=<prefix> (research, off by default).
struct ActAcc {
    int64_t n = 0, count = 0;
    std::vector<double> sq, cov;
};

struct ActDump {
    bool on = false, cov = false;
    std::string prefix;
    std::vector<int> layers;
    std::map<std::pair<int, int>, ActAcc> acc;
    std::mutex mu;
    int64_t records = 0;
    ActDump() {
        const char* p = std::getenv("STRATA_ACT_DUMP");
        if (p == nullptr || *p == 0) return;
        prefix = p;
        cov = env_int("STRATA_ACT_DUMP_COV", 0) != 0;
        if (const char* l = std::getenv("STRATA_ACT_DUMP_LAYERS")) {
            std::string s(l);
            size_t at = 0;
            while (at < s.size()) {
                layers.push_back(parse_int_csv_elem(s.c_str() + at, 0));
                const size_t c = s.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
        }
        on = !layers.empty();
        if (on) std::atexit([] { act_dump_flush(); });
    }
    static void act_dump_flush();
};

ActDump& act_dump() {
    static ActDump* d = new ActDump;
    return *d;
}

void ActDump::act_dump_flush() {
    ActDump& d = act_dump();
    std::lock_guard<std::mutex> lk(d.mu);
    for (auto& kv : d.acc) {
        const std::string path = d.prefix + "_L" + std::to_string(kv.first.first) + (kv.first.second ? "_dn.bin" : "_gu.bin");
        FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
        if (!f) continue;
        std::fwrite(&kv.second.n, 8, 1, f);
        std::fwrite(&kv.second.count, 8, 1, f);
        std::fwrite(kv.second.sq.data(), 8, kv.second.sq.size(), f);
        if (!kv.second.cov.empty()) std::fwrite(kv.second.cov.data(), 8, kv.second.cov.size(), f);
        std::fclose(f);
        std::rename((path + ".tmp").c_str(), path.c_str());
    }
}

void act_dump_record(int layer, int kind, const float* v, int64_t n) {
    if (!v || n <= 0) return;
    ActDump& d = act_dump();
    if (std::find(d.layers.begin(), d.layers.end(), layer) == d.layers.end()) return;
    std::lock_guard<std::mutex> lk(d.mu);
    ActAcc& a = d.acc[{layer, kind}];
    if (a.n == 0) {
        size_t cov_elems = 0;
        if (d.cov && mul_overflow_size((size_t) n, (size_t) n, cov_elems)) return;
        a.n = n;
        a.sq.assign((size_t) n, 0.0);
        if (d.cov) a.cov.assign(cov_elems, 0.0);
    } else if (a.n != n) {
        return;
    }
    double* __restrict__ sq = a.sq.data();
    const float* __restrict__ vp = v;
    for (int64_t i = 0; i < n; ++i) sq[i] += (double) vp[i] * vp[i];
    if (d.cov)
        for (int64_t i = 0; i < n; ++i) {
            double* __restrict__ row = a.cov.data() + (size_t) i * (size_t) n;
            const double vi = vp[i];
            for (int64_t j = 0; j < n; ++j) row[j] += vi * vp[j];
        }
    ++a.count;
    if (++d.records % (d.cov ? 400000 : 2000) == 0) {
        d.mu.unlock();
        ActDump::act_dump_flush();
        d.mu.lock();
    }
}

void native_quant_vec_prepared(int layer, int kind, int act_type, int64_t n, const float* x, void* dst) {
    {
        alignas(64) static std::atomic<int> act_dump_state{0};   // 0 = uninit, -1 = off, 1 = on
        int ds = act_dump_state.load(std::memory_order_acquire);
        if (ds == 0) [[unlikely]] {
            const char* p = std::getenv("STRATA_ACT_DUMP");
            ds = (p != nullptr && p[0] != '\0' && act_dump().on) ? 1 : -1;
            act_dump_state.store(ds, std::memory_order_release);
        }
        if (ds > 0) [[unlikely]] act_dump_record(layer, kind, x, n);
    }
    if (n >= 256) {
        row_prefetch_line(x, 0);
        row_prefetch_line(x + 16, 0);
        row_prefetch_line(x + 32, 0);
        row_prefetch_line(x + 48, 0);
    }
    if (act_type == (int) kTQ8_K) {
        const NativeExpertCfg* bcfg = native_batch_cfg_ptr();
        if (bcfg != nullptr) {
            if (bcfg->cpu_avx2) {
                if (!bcfg->no_q8k_avx2) { q8k_quant_avx2(x, dst, n); return; }
            } else if (cpu_avx1_ok() && !bcfg->no_q8k_avx1) {
                q8k_quant_avx1(x, dst, n);
                return;
            }
        } else if (cpu_avx2_ok()) {
            if (!env_disabled_fast("STRATA_NO_Q8K_AVX2")) { q8k_quant_avx2(x, dst, n); return; }
        } else if (cpu_avx1_ok() && !env_disabled_fast("STRATA_NO_Q8K_AVX1")) {
            q8k_quant_avx1(x, dst, n);
            return;
        }
    }
    traits(act_type).from_float(x, dst, n);
}

void native_quant_vec(int layer, int kind, bool do_had, int had_block, const float* signs,
                      int act_type, int64_t n, const float* src, void* dst) {
    if (!src || !dst || n <= 0 || n > INT_MAX) return;
    if (!do_had) [[likely]] {
        native_quant_vec_prepared(layer, kind, act_type, n, src, dst);
        return;
    }
    if (n <= 4096) {
        alignas(64) float stack_tmp[4096];
        std::memcpy(stack_tmp, src, (size_t) n * sizeof(float));
        hadamard_rotate(stack_tmp, (int) n, had_block, signs);
        native_quant_vec_prepared(layer, kind, act_type, n, stack_tmp, dst);
        return;
    }
    thread_local std::vector<float> tmp;
    tmp.resize((size_t) n);
    std::memcpy(tmp.data(), src, (size_t) n * sizeof(float));
    hadamard_rotate(tmp.data(), (int) n, had_block, signs);
    native_quant_vec_prepared(layer, kind, act_type, n, tmp.data(), dst);
}

}  // namespace

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    init_once();
    if (n_embd <= 0 || n_ff <= 0 || n_embd > INT_MAX || n_ff > INT_MAX) {
        err = "native experts: invalid dimensions";
        return false;
    }
    const bool tq_g = tq_supported(gu_type), tq_d = tq_supported(d_type);
    const Tr tg = tq_g ? Tr{} : traits(gu_type);
    const Tr td = tq_d ? Tr{} : traits(d_type);
    if ((!tq_g && !tg.has_dot()) || (!tq_d && !td.has_dot())) {
        err = "native experts: " STRATA_POOL_LIB " has no dot product for type " + std::to_string(!tq_g && !tg.has_dot() ? gu_type : d_type);
        return false;
    }
    const int vdt_g = tq_g ? kTQ8_0 : tg.vec_dot_type;
    const int vdt_d = tq_d ? kTQ8_0 : td.vec_dot_type;
    const Tr ag = traits(vdt_g);
    const Tr ad = traits(vdt_d);
    if (!ag.has_from_float() || !ad.has_from_float()) {
        err = "native experts: " STRATA_POOL_LIB " cannot quantize an activation for this layer";
        return false;
    }
    const int64_t gu_blk = tq_g ? kTqBlock : blck_size_of(gu_type);
    const int64_t d_blk = tq_d ? kTqBlock : blck_size_of(d_type);
    const int64_t vg_blk = blck_size_of(vdt_g);
    const int64_t vd_blk = blck_size_of(vdt_d);
    if (gu_blk <= 0 || d_blk <= 0 || vg_blk <= 0 || vd_blk <= 0 ||
        (n_embd % gu_blk) != 0 || (n_ff % d_blk) != 0 ||
        (n_embd % vg_blk) != 0 || (n_ff % vd_blk) != 0) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) vdt_g;
    f.d_act = (int) vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = tq_g ? (size_t) (n_embd / kTqBlock) * tq_block_bytes(gu_type) : row_size_of(gu_type, n_embd);
    f.d_row = tq_d ? (size_t) (n_ff / kTqBlock) * tq_block_bytes(d_type) : row_size_of(d_type, n_ff);
    f.tail_off = 0;
    size_t up_off = 0, down_off = 0, down_bytes = 0, total_bytes = 0;
    if (f.gu_row == 0 || f.d_row == 0 ||
        mul_overflow_size(f.gu_row, (size_t) n_ff, up_off) ||
        mul_overflow_size(2u, up_off, down_off) ||
        mul_overflow_size(f.d_row, (size_t) n_embd, down_bytes) ||
        add_overflow_size(down_off, down_bytes, total_bytes)) {
        err = "native experts: expert geometry byte size overflow";
        return false;
    }
    f.up_off = up_off;
    f.down_off = down_off;
    f.bytes = total_bytes;
    if (gu_type == kNvfp4Type || d_type == kNvfp4Type) {
        size_t with_tail = 0;
        if (add_overflow_size(f.bytes, kNvfp4Tail, with_tail)) {
            err = "native experts: expert geometry tail byte size overflow";
            return false;
        }
        f.tail_off = f.bytes;
        f.bytes = with_tail;
    }
    f.act_bytes = row_size_of(vdt_g, n_embd);
    f.h_bytes = row_size_of(vdt_d, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    native_quant_vec(f.layer, 0, f.had_gu, f.had_block, f.gu_signs, f.gu_act, f.n_embd, x, dst);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    native_quant_vec(f.layer, 1, f.had_d, f.had_block, f.d_signs, f.d_act, f.n_ff, h, dst);
}

int native_gu_mt_min(int gu_type) {
    if (const NativeExpertCfg* bcfg = native_batch_cfg_ptr())
        return (gu_type == 21 && bcfg->iq3s_mt1) ? 1 : bcfg->iq_mt_min;
    return dyn_iq_mt_min(gu_type);
}

namespace {

template <NativeArithmetic Arithmetic>
void native_gu_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                         int r0, int r1) {
    if (!blob || !act || !ff || nt <= 0 || f.n_embd <= 0 || f.n_embd > INT_MAX || f.gu_row == 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    const NativeExpertCfg* const bcfg = native_batch_cfg_ptr();
    // v0.2.48 low-bit grouped rows: opt-in, no model or microarchitecture label.
    // This path matches AVX2 single-token arithmetic; all other contracts stay on their normal route.
    if ((f.gu_type == 10 || f.gu_type == 11) && !f.tail_off && f.n_embd % 256 == 0 && nt >= 2 &&
        (bcfg ? bcfg->kq256 && bcfg->cpu_avx2 && bcfg->flav_avx2 :
         env_int("STRATA_KQ256", 0) != 0 && cpu_avx2_ok() && flavour_avx2())) {
        kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // Fast-path K-quant (Q4_K=12, Q6_K=14) without parsing 20+ unrelated IQ/NVFP4 env vars per slice.
    if (f.gu_type == 12 || f.gu_type == 14) {
        const bool allow_arith = (Arithmetic == NativeArithmetic::Default || (bcfg ? bcfg->flav_avx2 : flavour_avx2()));
        const bool has_512 = bcfg ? bcfg->cpu_avx512 : cpu_avx512_ok();
        const bool no_kq512 = bcfg ? bcfg->no_kq512 : env_disabled_fast("STRATA_NO_KQ512");
        const int kq512_min = bcfg ? bcfg->kq512_min : env_int("STRATA_KQ512_MIN", 8);
        if (allow_arith && has_512 && !no_kq512 && nt >= kq512_min && kq512_ok(f.gu_type)) {
            kq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        const bool has_256 = bcfg ? bcfg->cpu_avx2 : cpu_avx2_ok();
        const bool use_kq256 = bcfg ? bcfg->kq256 : (env_int("STRATA_KQ256", 0) != 0);
        if (allow_arith && has_256 && nt >= 2 && use_kq256) {
            kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    NativeExpertCfg local_cfg;
    const NativeExpertCfg& cfg = bcfg != nullptr ? *bcfg : (local_cfg = NativeExpertCfg(NativeExpertCfg::Part::GateUp, f.gu_type, nt));
    const int mt_min = cfg.iq3s_mt1 && f.gu_type == 21 ? 1 : cfg.iq_mt_min;
    if (cfg.exact_one && nt == 1 && nt < mt_min && cfg.avx2 && !cfg.cpu_avx512 &&
        (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22)) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "strata ab: GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1\n"); });
        iq256_gu_rows_exact_one(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1);
        return;
    }
    if (cfg.iq3xxs_tier1_fast && cfg.avx512 && f.gu_type == 18 && nt >= 1 && nt <= 4 && f.tail_off == 0 &&
        iq512f_supported(18) && iq512f_ok(18)) {
        iq512_fused_gu_rows(18, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // 0.2.5 / Zen 5: ONE token of an IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S expert on the 512-bit exact rows
    // (iq512x_rows: ggml-cpu's single-token AVX2 dot bit-for-bit, using AVX-512 VNNI + VPOPCNTDQ and vector-register
    // LUT loads when !gather on Zen 4/5 or gathers on Intel).  Where the multi-token rule (#152) already sends one token
    // to the multi-token kernel (STRATA_IQ_MT_MIN=1) that stays; STRATA_NO_IQ512X1=1 turns this off; the first use
    // checks the bits against this ggml (x512_one_ok).
    if (cfg.x512_one && nt == 1 && nt < mt_min && f.tail_off == 0 &&
        (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22) &&
        x512_one_ok(f.gu_type)) {
        const int n1 = (int) f.n_embd;
        alignas(64) float g[64], u[64];
        float* gp[1] = {g};
        float* up[1] = {u};
        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int cnt = std::min(r1 - c0, 64);
            const uint8_t* const g_base = blob + (size_t) c0 * f.gu_row;
            const uint8_t* const u_base = blob + f.up_off + (size_t) c0 * f.gu_row;
            row_prefetch_line(u_base, 1);
            row_prefetch_line(u_base + 64, 1);
            iq512x_rows(f.gu_type, g_base, f.gu_row, n1, act, 1, gp, 0, cnt);
            if (c0 + 64 < r1) {
                row_prefetch_line(blob + (size_t) (c0 + 64) * f.gu_row, 1);
                row_prefetch_line(blob + f.up_off + (size_t) (c0 + 64) * f.gu_row, 1);
            }
            iq512x_rows(f.gu_type, u_base, f.gu_row, n1, act, 1, up, 0, cnt);
            float* const dst_row = ff[0] + c0;
            for (int k = 0; k < cnt; ++k) dst_row[k] = swiglu_f32(g[k], u[k]);
        }
        return;
    }
    if (cfg.avx512 && (f.gu_type == 19 || f.gu_type == 29) && f.tail_off == 0 && iq512f_ok(f.gu_type)) {
        iq512_fused_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    if (cfg.iq4xs512 && f.gu_type == 23 && nt >= cfg.iq4xs512_min && f.tail_off == 0 && iq512_reference_ok(23)) {
        iq512_reference_gu_rows(23, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    if (cfg.fused_max >= 2 && cfg.avx512 && nt >= 2 && nt <= cfg.fused_max && f.tail_off == 0 &&
        f.gu_type > 0 && f.gu_type < 32 && ((cfg.fused_types >> f.gu_type) & 1u) &&
        iq512f_supported(f.gu_type) && iq512f_ok(f.gu_type)) {
        iq512_fused_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const bool singleton_iq = Arithmetic == NativeArithmetic::WindowInvariant && mt_min > 1;

    if (tq_rows_own(f.gu_type)) {
        tq_gu_rows(tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    if (nt >= mt_min && (iq512_supported(f.gu_type) || (!cfg.cpu_vnni && iq256_supported(f.gu_type)))) {
        if (singleton_iq) {
#if defined(__x86_64__) || defined(_M_X64)
            if (cfg.avx512 && cfg.flav_avx2 &&
                (f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22) && iq512_reference_ok(f.gu_type)) {
                iq512_reference_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
#endif
        } else {
            if (cfg.avx512 && iq512_supported(f.gu_type)) {
                row_prefetch_line(blob + (size_t) r0 * f.gu_row, 1);
                row_prefetch_line(blob + f.up_off + (size_t) r0 * f.gu_row, 1);
                iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
            if (cfg.avx2 && iq256_supported(f.gu_type)) {
                iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
        }
    }
    if (!singleton_iq && cfg.avx1 && nt >= mt_min && iq128_supported(f.gu_type)) {
        iq128_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    float sg = 1.f, su = 1.f;
    if (f.tail_off) {
        float tail[4];
        std::memcpy(tail, blob + f.tail_off, sizeof tail);
        sg = tail[0];
        su = tail[1];
    }
    if (f.gu_type == kNvfp4Type && cfg.nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    if (f.gu_type == kNvfp4Type && cfg.nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    if (!cfg.generic_policy_loaded) local_cfg.load_generic_row_policy();
    const Tr dot = traits(f.gu_type);
#if defined(STRATA_OWN_CPU_QUANT)
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(cfg.x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || cfg.flav_avx2))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.gu_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    const size_t pf_r = (cfg.row_pf_bytes > 0 && f.gu_row > 0)
                            ? (1u + ((size_t) cfg.row_pf_bytes - 1u) / f.gu_row)
                            : 0u;
    const int pf_rows = pf_r > (size_t) (r1 - r0) ? (r1 - r0) : (int) pf_r;
    const int pf_hint = cfg.row_pf_hint;
    if (pf_rows > 0 && cfg.row_pf_prologue != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k) {
            row_prefetch_range(blob + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(blob + f.up_off + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
        }
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* gr = blob + (size_t) r * f.gu_row;
            const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
            if (pf_rows > 0) {
                for (int k = 0; k < 4 && r + pf_rows + k < r1; ++k) {
                    row_prefetch_range(gr + (size_t) (pf_rows + k) * f.gu_row, f.gu_row, pf_hint);
                    row_prefetch_range(ur + (size_t) (pf_rows + k) * f.gu_row, f.gu_row, pf_hint);
                }
            }
            for (int t = 0; t < nt; ++t) {
                alignas(64) float g4[4], u4[4];
                x4->fn(n, g4, gr, f.gu_row, act[t]);
                x4->fn(n, u4, ur, f.gu_row, act[t]);
                float* const dst_row = ff[t] + r;
                for (int k = 0; k < 4; ++k) dst_row[k] = swiglu_f32(g4[k] * sg, u4[k] * su);
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        if (pf_rows > 0 && r + pf_rows < r1) {
            row_prefetch_range(gr + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(ur + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
        }
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot.dot(n, &g, gr, act[t]);
            dot.dot(n, &u, ur, act[t]);
            const float gs = f.tail_off ? (g * sg) : g;
            const float us = f.tail_off ? (u * su) : u;
            ff[t][r] = swiglu_f32(gs, us);
        }
    }
}

template <NativeArithmetic Arithmetic>
void native_down_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                           int r0, int r1) {
    if (!blob || !hq || !out || nt <= 0 || f.n_ff <= 0 || f.n_ff > INT_MAX || f.d_row == 0) return;
    if (r0 < 0) r0 = 0;
    if (r0 >= r1) return;
    if (tq_rows_own(f.d_type)) {
        tq_rows(tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const NativeExpertCfg* const bcfg = native_batch_cfg_ptr();
    // Fast-path KQ down types (Q6_K=14, Q5_1=7, Q8_0=8) without parsing unrelated IQ/NVFP4 env vars per slice.
    if ((f.d_type == 10 || f.d_type == 11) && !f.tail_off && f.n_ff % 256 == 0 && nt >= 2 &&
        (bcfg ? bcfg->kq256 && bcfg->cpu_avx2 && bcfg->flav_avx2 :
         env_int("STRATA_KQ256", 0) != 0 && cpu_avx2_ok() && flavour_avx2())) {
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (f.d_type == 14 || f.d_type == 7 || f.d_type == 8) {
        const bool allow_arith = (Arithmetic == NativeArithmetic::Default || (bcfg ? bcfg->flav_avx2 : flavour_avx2()));
        const bool has_512 = bcfg ? bcfg->cpu_avx512 : cpu_avx512_ok();
        const bool no_kq512 = bcfg ? bcfg->no_kq512 : env_disabled_fast("STRATA_NO_KQ512");
        const int kq512_min = bcfg ? bcfg->kq512_min : env_int("STRATA_KQ512_MIN", 8);
        if (allow_arith && has_512 && !no_kq512 && nt >= kq512_min && kq512_ok(f.d_type)) {
            kq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        const bool has_256 = bcfg ? bcfg->cpu_avx2 : cpu_avx2_ok();
        const bool use_kq256 = bcfg ? bcfg->kq256 : (env_int("STRATA_KQ256", 0) != 0);
        if (allow_arith && has_256 && nt >= 2 && use_kq256) {
            kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
    NativeExpertCfg local_cfg;
    const NativeExpertCfg& cfg = bcfg != nullptr ? *bcfg : (local_cfg = NativeExpertCfg(NativeExpertCfg::Part::Down, f.d_type, nt));
    if (f.tail_off == 0 &&
        (f.d_type == 16 || f.d_type == 17 || f.d_type == 18 || f.d_type == 19 || f.d_type == 21 || f.d_type == 22 || f.d_type == 29) &&
        cfg.avx512 && x512_one_ok(f.d_type)) {
        row_prefetch_line(blob + f.down_off + (size_t) r0 * f.d_row, 1);
        iq512x_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cfg.q50_512 && f.d_type == 6 && nt >= cfg.q50_min && f.tail_off == 0 && q50_512_ok()) {
        q50_512_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cfg.cpu_avx2 && nt >= cfg.iq_mt_min && f.d_type == 20 && cfg.iq4nl_mt) {
        if (Arithmetic == NativeArithmetic::Default || cfg.iq_mt_min <= 1) {
            iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (cfg.flav_avx2 && iq4nl_reference_ok()) {
            iq4nl_reference_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#endif
    }
    if (cfg.avx1 && iq128_down_supported(f.d_type)) {
        iq128_down_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    float sd = 1.f;
    if (f.tail_off) std::memcpy(&sd, blob + f.tail_off + 2 * sizeof(float), sizeof sd);
    if (f.d_type == kNvfp4Type && cfg.nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    if (f.d_type == kNvfp4Type && cfg.nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    if (!cfg.generic_policy_loaded) local_cfg.load_generic_row_policy();
    const Tr dot = traits(f.d_type);
#if defined(STRATA_OWN_CPU_QUANT)
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(cfg.x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || cfg.flav_avx2))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.d_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    const size_t pf_r = (cfg.row_pf_bytes > 0 && f.d_row > 0)
                            ? (1u + ((size_t) cfg.row_pf_bytes - 1u) / f.d_row)
                            : 0u;
    const int pf_rows = pf_r > (size_t) (r1 - r0) ? (r1 - r0) : (int) pf_r;
    const int pf_hint = cfg.row_pf_hint;
    if (pf_rows > 0 && cfg.row_pf_prologue != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k)
            row_prefetch_range(blob + f.down_off + (size_t) (r0 + k) * f.d_row, f.d_row, pf_hint);
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
            if (pf_rows > 0) {
                for (int k = 0; k < 4 && r + pf_rows + k < r1; ++k)
                    row_prefetch_range(dr + (size_t) (pf_rows + k) * f.d_row, f.d_row, pf_hint);
            }
            for (int t = 0; t < nt; ++t) {
                alignas(64) float s4[4];
                x4->fn(n, s4, dr, f.d_row, hq[t]);
                float* const dst_row = out[t] + r;
                for (int k = 0; k < 4; ++k) dst_row[k] = s4[k] * sd;
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        if (pf_rows > 0 && r + pf_rows < r1) row_prefetch_range(dr + (size_t) pf_rows * f.d_row, f.d_row, pf_hint);
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot.dot(n, &s, dr, hq[t]);
            out[t][r] = s * sd;
        }
    }
}

}  // namespace

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                    float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::Default>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                      float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::Default>(f, blob, hq, nt, out, r0, r1);
}

void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, hq, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
