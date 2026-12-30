// deterministic_config.hpp - X29 (upstream v0.2.45/46 deterministic settings): resolve
// --deterministic / STRATA_DETERMINISTIC / STRATA_REPEATABLE at engine startup, record the
// effective placement / swap / verify-width policy, and never claim a reproducibility
// guarantee when a timing-dependent setting remains active.
//
// Header-only, no CUDA/HIP: tests/core/deterministic_config_test.cpp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace strata::program::deterministic {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

inline bool env_on(std::string_view v) { return trim(v) == "1"; }
inline bool env_off(std::string_view v) { return trim(v) == "0"; }

struct Resolution {
    bool on = false;
    std::string source = "unset";   // "unset" | "cli" | "env" | "cli+env" | "disabled"
    bool cli = false;               // --deterministic / --repeatable
    bool env_deterministic = false; // STRATA_DETERMINISTIC=1
    bool env_repeatable = false;    // STRATA_REPEATABLE=1
    bool env_disabled = false;      // STRATA_DETERMINISTIC=0 (authoritative disable)
};

/// An explicit STRATA_DETERMINISTIC=0 is authoritative over --deterministic and
/// STRATA_REPEATABLE=1 (the launch contract in terminal/strata_cli/launch/cmd.py).
/// Other env values ("true", "", garbage) are ignored; mode stays off unless asked.
template <class Argv, class Env>
inline Resolution resolve_from(int argc, Argv argv, Env env) {
    Resolution r;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i] == nullptr ? "" : std::string_view(argv[i]);
        if (a == "--deterministic" || a == "--repeatable") r.cli = true;
    }
    const auto d = trim(env("STRATA_DETERMINISTIC"));
    const auto rep = trim(env("STRATA_REPEATABLE"));
    r.env_disabled = env_off(d);
    r.env_deterministic = env_on(d);
    r.env_repeatable = env_on(rep);
    const bool env_asks = r.env_deterministic || r.env_repeatable;
    r.on = !r.env_disabled && (r.cli || env_asks);
    if (!r.on) r.source = r.env_disabled ? "disabled" : "unset";
    else if (r.cli && env_asks) r.source = "cli+env";
    else if (r.cli) r.source = "cli";
    else r.source = "env";
    return r;
}

inline Resolution resolve(int argc, char** argv) {
    return resolve_from(argc, argv, [](const char* key) -> std::string_view {
        const char* v = std::getenv(key);
        return v == nullptr ? std::string_view{} : std::string_view(v);
    });
}

/// The effective values observed at engine startup, in the units the engine uses.
struct Observed {
    int spec = 0;                       // effective verify width (o.spec)
    double pcie_frac = -1.0;            // effective GPU-executed share after defaults
    bool pcie_frac_explicit = false;    // user supplied --pcie-frac
    int64_t adapt_swaps = 0;            // dynamic expert swaps per round
    int pipeline_windows = -1;          // >0: pipelined groups (timing-dependent)
    bool early_yield = false;           // BYIELD give_way in generate.cpp
    std::string prefill_cpu_share;      // "" = unset (set to 0 by mode), "0" = off, else conflict
    std::string spec_fixed;             // "" = unset (set to 1 by mode), "1" = fixed, else conflict
    std::string extra_reason;           // other timing-dependent settings seen by the caller
};

struct Audit {
    bool guaranteed = false;
    std::string reasons;                // "ok" when guaranteed, else semicolon-separated reasons
};

inline Audit evaluate(const Resolution& res, const Observed& o) {
    Audit a;
    if (!res.on) { a.reasons = "mode-off"; return a; }
    std::string r = o.extra_reason;
    const auto add = [&](const char* why) {
        if (!r.empty()) r += "; ";
        r += why;
    };
    if (o.pcie_frac_explicit && o.pcie_frac < 1.0) add("explicit pcie_frac below 1");
    if (!o.prefill_cpu_share.empty() && o.prefill_cpu_share != "0") add("prefill CPU share enabled");
    if (!o.spec_fixed.empty() && o.spec_fixed != "1") add("timed verify width enabled");
    if (o.adapt_swaps > 0) add("dynamic expert swaps enabled");
    if (o.pipeline_windows > 0) add("pipelined groups enabled");
    if (o.early_yield) add("early BYIELD yield enabled");
    if (o.spec < 1) add("no verify window");
    a.guaranteed = r.empty();
    a.reasons = a.guaranteed ? "ok" : r;
    return a;
}

/// One startup line when the mode is on; empty when off (zero behaviour change by default).
inline std::string format_line(const Resolution& res, const Observed& o, const Audit& a) {
    if (!res.on) return {};
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "strata generate: deterministic=1 source=%s spec=%d pcie_frac=%.2f "
                  "adapt_swaps=%lld pipeline_windows=%d early_yield=%d",
                  res.source.c_str(), o.spec, o.pcie_frac,
                  static_cast<long long>(o.adapt_swaps), o.pipeline_windows,
                  o.early_yield ? 1 : 0);
    std::string line(buf);
    line += " spec_fixed=" + (o.spec_fixed.empty() ? std::string("1(set)") : o.spec_fixed);
    line += " prefill_cpu_share=" + (o.prefill_cpu_share.empty() ? std::string("0(set)") : o.prefill_cpu_share);
    line += a.guaranteed ? " guarantee=recorded" : " guarantee=NOT-MET (" + a.reasons + ")";
    return line;
}

}  // namespace strata::program::deterministic
