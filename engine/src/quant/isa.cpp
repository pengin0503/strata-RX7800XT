// src/quant/isa.cpp - the CPU probe of the quant layer (own-stack phase 2).  No ggml.
#include "strata/quant/isa.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define STRATA_QUANT_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define STRATA_QUANT_ARM64 1
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace strata::quant {
namespace {

#ifdef STRATA_QUANT_X86
constexpr unsigned long long kXcr0YmmMask = 0x06ull;  // XMM (bit 1) + YMM (bit 2)
constexpr unsigned long long kXcr0ZmmMask = 0xE6ull;  // XMM + YMM + opmask (5) + ZMM_Hi256 (6) + Hi16_ZMM (7)

inline void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) noexcept {
#if defined(_MSC_VER)
    int a[4] = {0, 0, 0, 0};
    __cpuidex(a, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(a[i]);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

inline unsigned long long xgetbv0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<unsigned long long>(edx) << 32) | static_cast<unsigned long long>(eax);
#endif
}

inline bool bit_set(unsigned reg, unsigned bit) noexcept {
    return ((reg >> bit) & 1u) != 0u;
}

bool read_env(const char* name, char* buf, size_t buf_sz) noexcept {
    if (name == nullptr || buf == nullptr || buf_sz == 0) return false;
#if defined(_MSC_VER)
    size_t len = 0;
    return getenv_s(&len, buf, buf_sz, name) == 0 && len > 0 && buf[0] != '\0';
#else
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    const size_t n = std::strlen(v);
    if (n >= buf_sz) return false;
    std::memcpy(buf, v, n + 1);
    return true;
#endif
}

// STRATA_FORCE_ISA caps the probes like the pool's own (expert_layout.cpp): avx2 = no AVX-512, avx = AVX only, sse = SSE4.2 only.
int isa_cap() noexcept {
    char buf[32] = {};
    if (!read_env("STRATA_FORCE_ISA", buf, sizeof(buf))) return 3;
    if (std::strcmp(buf, "avx2") == 0) return 2;
    if (std::strcmp(buf, "avx") == 0) return 1;
    if (std::strcmp(buf, "sse") == 0) return 0;
    std::fprintf(stderr, "strata: STRATA_FORCE_ISA=%s is not avx2, avx or sse; ignored\n", buf);
    return 3;
}
#endif

Caps probe() noexcept {
    Caps c;
#ifdef STRATA_QUANT_X86
    unsigned r[4] = {0, 0, 0, 0};
    cpuid(0, 0, r);
    const unsigned maxleaf = r[0];

    bool ymm = false;
    bool zmm = false;
    bool fma = false;
    bool f16c = false;
    if (maxleaf >= 1) {
        cpuid(1, 0, r);
        const unsigned ecx1 = r[2];
        c.sse42 = bit_set(ecx1, 20);
        const bool osxsave = bit_set(ecx1, 27);
        const unsigned long long xcr0 = osxsave ? xgetbv0() : 0ull;
        ymm = (xcr0 & kXcr0YmmMask) == kXcr0YmmMask;
        zmm = (xcr0 & kXcr0ZmmMask) == kXcr0ZmmMask;
        c.avx = ymm && bit_set(ecx1, 28);
        fma = bit_set(ecx1, 12);
        f16c = bit_set(ecx1, 29);
    }

    if (maxleaf >= 7) {
        cpuid(7, 0, r);
        const unsigned max_subleaf7 = r[0];
        const unsigned ebx = r[1];
        const unsigned ecx = r[2];
        c.avx2 = c.avx && fma && f16c && bit_set(ebx, 5);
        c.bmi2 = bit_set(ebx, 8);
        // Zen 5 / AVX-512 tier TUs are compiled with -mbmi2 -mavx512f/dq/bw/vl/vnni -mavx2 -mfma -mf16c:
        // require AVX2+FMA+F16C, BMI2, OS ZMM state, and F, DQ, BW, VL.
        c.avx512 = c.avx2 && c.bmi2 && zmm &&
                   bit_set(ebx, 16) && bit_set(ebx, 17) && bit_set(ebx, 30) && bit_set(ebx, 31);
        c.avx512_vnni = c.avx512 && bit_set(ecx, 11);
        if (max_subleaf7 >= 1) {
            cpuid(7, 1, r);
            c.avx_vnni = c.avx2 && bit_set(r[0], 4);
        }
    }

    const int cap = isa_cap();
    if (cap < 3) c.avx512 = c.avx512_vnni = false;
    if (cap < 2) c.avx2 = c.avx_vnni = c.bmi2 = false;
    if (cap < 1) c.avx = false;
#elif defined(STRATA_QUANT_ARM64)
    c.neon = true;
#if defined(__linux__)
    const unsigned long hw = getauxval(AT_HWCAP);
    c.dotprod = ((hw >> 20) & 1ul) != 0ul;   // HWCAP_ASIMDDP
    const unsigned long hw2 = getauxval(AT_HWCAP2);
    c.i8mm = ((hw2 >> 13) & 1ul) != 0ul;     // HWCAP2_I8MM
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof v;
    c.dotprod = sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0 && v != 0;
    v = 0;
    sz = sizeof v;
    c.i8mm = sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v != 0;
#endif
#endif
    return c;
}

}  // namespace

const Caps& caps() noexcept {
    static const Caps c = probe();
    return c;
}

Isa best_isa() noexcept {
    static const Isa best = []() noexcept {
        const Caps& c = caps();
        if (c.avx512 && c.avx512_vnni) return Isa::Avx512;
        if (c.avx2) return Isa::Avx2;
        if (c.avx) return Isa::Avx1;
        if (c.neon && c.dotprod) return Isa::Neon;   // the tier is ggml-cpu's dotprod flavour (the i8mm two-row code is not in it)
        return Isa::Scalar;
    }();
    return best;
}

Arith default_arith() noexcept {
    static const Arith def = []() noexcept {
        const Caps& c = caps();
        if (c.neon) return c.dotprod ? Arith::Neon : Arith::Generic;
        if (c.avx2) return Arith::Avx2;
        if (c.avx) return Arith::Avx;
        return Arith::Generic;
    }();
    return def;
}

bool isa_ok(Isa i) noexcept {
    const Caps& c = caps();
    switch (i) {
        case Isa::Scalar: return true;
        case Isa::Neon:   return c.neon && c.dotprod;
        case Isa::Avx1:   return c.avx;
        case Isa::Avx2:   return c.avx2;
        case Isa::Avx512: return c.avx512 && c.avx512_vnni;
    }
    return false;
}

const char* isa_name(Isa i) noexcept {
    switch (i) {
        case Isa::Scalar: return "scalar";
        case Isa::Neon:   return "neon";
        case Isa::Avx1:   return "avx";
        case Isa::Avx2:   return "avx2";
        case Isa::Avx512: return "avx512";
    }
    return "?";
}

const char* arith_name(Arith a) noexcept {
    switch (a) {
        case Arith::Generic: return "generic";
        case Arith::Avx:     return "avx";
        case Arith::Avx2:    return "avx2";
        case Arith::Neon:    return "neon";
    }
    return "?";
}

}  // namespace strata::quant
