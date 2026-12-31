#pragma once
// The decode miss split between the CPU pool and the PCIe link (PcieAuto): the share of a layer's missed experts the link carries is
// link / (link + k R), R the CPU pool's rate in GB/s of expert bytes, rounded to 0.05 and kept between 0.10 and a ceiling.
// 0.2.10.1 (HYBRID, round 0211): the ceiling is 0.95 and k falls with R, on a discrete card; STRATA_PCIE_SHARE_MAX and STRATA_PCIE_K_RULE
// set either by hand, STRATA_PCIE_AUTO_SPLIT=0/1 decides whether a CUDA layer split refines its shares too.  #4007: on by default on discrete
// gfx103x (pcie_auto_hip_default).  Pure functions, no GPU.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "strata/kernels/gfx_arch.hpp"

namespace strata {

/// Parse a base-10 integer env var safely without raw std::atoi; returns true when a non-zero integer is parsed.
inline bool pcie_env_nonzero(const char* env) {
    if (env == nullptr || env[0] == 0) return false;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(env, &end, 10);
    return errno == 0 && end != env && *end == '\0' && v != 0;
}

/// The shipped ceiling and the 0.95 of the rule that follows the pool.
inline constexpr double kPcieCeilingShipped = 0.60;
inline constexpr double kPcieCeilingFollow  = 0.95;

/// The factor k.  1.85 (shipped; fits a strong pool whose reads compete with the uploads for RAM bandwidth) at R >= 30 GB/s of expert bytes,
/// falling linearly to 0.8 at R <= 12 (a compute-bound weak pool: 4 workers settled best at 0.85 where 1.85 gave 0.70).  k_rule false: 1.85.
inline double pcie_pool_k(double r, bool k_rule) {
    if (!k_rule || r >= 30.0) return 1.85;
    if (r <= 12.0) return 0.8;
    return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
}

/// The share for a link of `link` GB/s against a pool of `r` GB/s, rounded to 0.05, between 0.10 and `ceiling`.
inline double pcie_share_for(double link, double r, double ceiling, bool k_rule) {
    const double safe_ceil = std::isfinite(ceiling) ? (std::min)(1.0, (std::max)(0.10, ceiling)) : kPcieCeilingShipped;
    if (!std::isfinite(link) || link <= 0.0) return 0.10;
    if (!std::isfinite(r) || r <= 0.0) return safe_ceil;
    const double denom = link + pcie_pool_k(r, k_rule) * r;
    if (!std::isfinite(denom) || denom <= 0.0) return 0.10;
    const double raw = link / denom;
    return (std::min)(safe_ceil, (std::max)(0.10, std::round(raw * 20.0) / 20.0));
}

/// Does PcieAuto also refine a layer split's shares?  `env` is STRATA_PCIE_AUTO_SPLIT (nullptr when unset): an explicit value wins either way.
/// Unset: on for a discrete CUDA card (2 x RTX PRO 6000, 12 GB per card: +12% decode), off on HIP (opt-in; measured on 2 x R9700 with mixed
/// results), off on an integrated GPU and under the master switch 026.
inline bool pcie_auto_split_default(bool hip_build, bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return pcie_env_nonzero(env);
    return !hip_build && discrete && !v026;
}

/// The pool-rate factor on?  STRATA_PCIE_K_RULE (nullptr unset) wins; unset: on for a discrete card, off for an integrated GPU (its "link" is the
/// shared memory, not PCIe) and under the master switch 026.
inline bool pcie_k_rule_default(bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return pcie_env_nonzero(env);
    return discrete && !v026;
}

/// PcieAuto on a HIP part outside gfx12 (gfx12 has it through the decode defaults).  `env` is STRATA_PCIE_FRAC_DEFAULT (nullptr unset): "auto"
/// turns it on for any HIP part; any other value (for example "old", which the caller also reads to keep the start-up rule) leaves it off.
/// Unset: on for discrete gfx103x (RX 6000) and discrete RDNA3 (gfx1100 / gfx1101 / gfx1102: RX 7000 / W7000), off for every other part,
/// for an integrated GPU (gfx1035 / gfx1036 / gfx1103 / gfx115x APUs share the host's RAM) and under the master switch 026.
inline bool pcie_auto_hip_default(const char* gcn_arch, bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::strcmp(env, "auto") == 0;
    return discrete && !v026 && gcn_arch != nullptr &&
           (std::strncmp(gcn_arch, "gfx103", 6) == 0 || strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch));
}

/// The ceiling.  STRATA_PCIE_SHARE_MAX (nullptr unset) wins (clamped 0.10..1.0); unset: 0.95 on a discrete card, 0.60 otherwise.
inline double pcie_share_ceiling(bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) {
        char* end = nullptr;
        errno = 0;
        const double parsed = std::strtod(env, &end);
        if (errno == 0 && end != env && *end == '\0' && std::isfinite(parsed)) {
            return (std::min)(1.0, (std::max)(0.10, parsed));
        }
    }
    return discrete && !v026 ? kPcieCeilingFollow : kPcieCeilingShipped;
}

/// Opt-in STRATA_PCIE_FAST_LINK=1: on a discrete GPU with a fast PCIe link (>= 20 GB/s H2D),
/// allow PcieAuto and the start-up rule to jump to pcie_frac = 1.0 (0 CPU experts) instead of
/// stopping at kPcieCeilingFollow (0.95) or splitting misses across the CPU pool (which pays a
/// per-layer CPU barrier/dispatch stall on partial-VRAM MoE packs like IQ3_S and UD-Q4_K_XL).
/// Slow links (e.g. PCIe x4/x2 < 20 GB/s), integrated GPUs, and STRATA_DEFAULTS=026 stay unchanged.
inline constexpr double kPcieFastLinkMinGbps = 20.0;
inline constexpr double kPcieFastLinkRatio   = 0.75;

inline bool pcie_fast_link_on(bool discrete, bool v026, const char* env) {
    return discrete && !v026 && pcie_env_nonzero(env);
}

inline double pcie_share_for_fast(double link, double r, double ceiling, bool k_rule, bool fast_link) {
    if (fast_link && std::isfinite(link) && std::isfinite(r) && link >= kPcieFastLinkMinGbps && (r <= 0.0 || link >= kPcieFastLinkRatio * r))
        return 1.0;
    return pcie_share_for(link, r, ceiling, k_rule);
}

// Exact discrete miss split for callers that know the number/size of jobs.
// Unlike a rounded fractional rule, zero link jobs is a viable choice.
// Models serialized PCIe upload and independent CPU service, with fixed
// per-upload latency. A result is a cost estimate, never a residency promise.
struct PcieMissAssignment {
    bool valid{};
    uint32_t link_jobs{}, host_jobs{};
    double predicted_us{};
};
inline PcieMissAssignment pcie_share_for_jobs(double link,double pool,uint32_t jobs,
    uint64_t bytes_per_job,double ceiling,bool k_rule,double upload_us) noexcept {
    if(!jobs)return {true,0,0,0};
    if(!bytes_per_job || !std::isfinite(upload_us) || upload_us<0 || !std::isfinite(ceiling))return {};
    const bool have_link=std::isfinite(link)&&link>0;
    const bool have_pool=std::isfinite(pool)&&pool>0;
    uint32_t cap=have_link?static_cast<uint32_t>(std::floor(std::clamp(ceiling,0.,1.)*jobs)):0;
    const uint32_t low=have_pool?0:jobs;
    if(low>cap)return {};
    const double p=have_pool?double(bytes_per_job)/(pcie_pool_k(pool,k_rule)*pool*1e3):0;
    const double q=have_link?double(bytes_per_job)/(link*1e3)+upload_us:0;
    if(!std::isfinite(p)||!std::isfinite(q))return {};
    const double ideal=(!have_pool)?double(jobs):(!have_link)?0:double(jobs)*(p/(p+q));
    if(!std::isfinite(ideal))return {};
    const uint32_t a=static_cast<uint32_t>(std::clamp(ideal,double(low),double(cap)));
    const uint32_t b=a<cap?a+1:a;
    auto score=[&](uint32_t n){return std::max(double(n)*q,double(jobs-n)*p);};
    const auto n=score(b)<score(a)?b:a;
    const double t=score(n);
    return std::isfinite(t)?PcieMissAssignment{true,n,jobs-n,t}:PcieMissAssignment{};
}

inline double pcie_start_frac_fast(double gbps, double base, bool fast_link) {
    if (!std::isfinite(gbps) || gbps <= 0.0) return base;
    if (fast_link && gbps >= kPcieFastLinkMinGbps) return 1.0;
    return base * (std::min)(1.0, gbps / 20.0);
}

}  // namespace strata
