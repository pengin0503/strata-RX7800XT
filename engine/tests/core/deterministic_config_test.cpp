// X29 (upstream v0.2.45/46 deterministic settings): offline CPU test for startup
// resolution, effective-policy audit and no-guarantee reporting.
// Build: g++ -std=c++23 -O2 -Iengine/src/program engine/tests/core/deterministic_config_test.cpp -o /tmp/det_test
#include "deterministic_config.hpp"

#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using namespace strata::program::deterministic;

static Resolution resolve_argv(const std::vector<std::string>& args,
                               const std::map<std::string, std::string>& env = {}) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1);
    argv.push_back("strata");
    for (const auto& a : args) argv.push_back(a.c_str());
    return resolve_from(static_cast<int>(argv.size()), argv.data(), [&](const char* key) -> std::string_view {
        const auto it = env.find(key);
        return it == env.end() ? std::string_view{} : std::string_view(it->second);
    });
}

static void check(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}

int main() {
    // Off unless asked.
    {
        const auto r = resolve_argv({"--model", "pack.gguf", "--spec", "4"});
        check(!r.on && r.source == "unset" && !r.cli && !r.env_disabled, "default off");
    }
    // CLI forms (also after other arguments).
    for (const char* flag : {"--deterministic", "--repeatable"}) {
        const auto r = resolve_argv({"--model", "pack.gguf", flag, "--spec", "2"});
        check(r.on && r.source == "cli" && r.cli && !r.env_disabled, "cli on");
    }
    // Env forms and source attribution.
    {
        const auto r = resolve_argv({}, {{"STRATA_DETERMINISTIC", "1"}});
        check(r.on && r.source == "env" && r.env_deterministic && !r.cli, "env deterministic");
    }
    {
        const auto r = resolve_argv({}, {{"STRATA_REPEATABLE", "1"}});
        check(r.on && r.source == "env" && r.env_repeatable && !r.env_deterministic, "env repeatable");
    }
    {
        const auto r = resolve_argv({"--deterministic"}, {{"STRATA_REPEATABLE", "1"}});
        check(r.on && r.source == "cli+env" && r.cli && r.env_repeatable, "cli+env");
    }
    // Explicit STRATA_DETERMINISTIC=0 is authoritative over CLI and STRATA_REPEATABLE=1.
    {
        const auto r = resolve_argv({"--deterministic"}, {{"STRATA_DETERMINISTIC", "0"}});
        check(!r.on && r.source == "disabled" && r.env_disabled && r.cli, "env 0 disables cli");
    }
    {
        const auto r = resolve_argv({}, {{"STRATA_DETERMINISTIC", "0"}, {"STRATA_REPEATABLE", "1"}});
        check(!r.on && r.source == "disabled" && r.env_disabled, "env 0 beats repeatable");
    }
    // Unrecognised env values are ignored, never treated as enabling or disabling.
    for (const char* v : {"", "true", "yes", "2", "  ", "-1", "01"}) {
        const auto r = resolve_argv({"--deterministic"}, {{"STRATA_DETERMINISTIC", v}});
        check(r.on && r.source == "cli" && !r.env_disabled && !r.env_deterministic, "ignored env value");
    }
    {
        const auto r = resolve_argv({}, {{"STRATA_DETERMINISTIC", " 1 "}});
        check(r.on && r.env_deterministic, "trimmed env 1");
    }

    // Audit: a clean deterministic configuration is recorded (no false guarantee).
    {
        const auto r = resolve_argv({"--deterministic"});
        Observed o;
        o.spec = 4;
        o.pcie_frac = 1.0;
        o.adapt_swaps = 0;
        o.pipeline_windows = 0;
        o.early_yield = false;
        const auto a = evaluate(r, o);
        check(a.guaranteed && a.reasons == "ok", "clean audit");
        const auto line = format_line(r, o, a);
        check(line.find("deterministic=1 source=cli") != std::string::npos &&
              line.find("spec=4") != std::string::npos &&
              line.find("pcie_frac=1.00") != std::string::npos &&
              line.find("guarantee=recorded") != std::string::npos, "clean line");
    }
    // Mode off: no startup line and no guarantee.
    {
        const auto r = resolve_argv({});
        Observed o;
        const auto a = evaluate(r, o);
        check(!a.guaranteed && a.reasons == "mode-off", "off audit");
        check(format_line(r, o, a).empty(), "off prints nothing");
    }
    // Every timing-dependent conflict is reported, including caller-detected env state.
    {
        const auto r = resolve_argv({"--deterministic"});
        Observed o;
        o.spec = 2;
        o.pcie_frac = 0.55;
        o.pcie_frac_explicit = true;
        o.adapt_swaps = 96;
        o.pipeline_windows = 2;
        o.early_yield = true;
        o.prefill_cpu_share = "auto";
        o.spec_fixed = "0";
        o.extra_reason = "STRATA_VERIFY_DEVICE_HITS=1";
        const auto a = evaluate(r, o);
        check(!a.guaranteed, "conflicts not guaranteed");
        for (const char* piece : {"explicit pcie_frac below 1", "prefill CPU share enabled",
                                  "timed verify width enabled", "dynamic expert swaps enabled",
                                  "pipelined groups enabled", "early BYIELD yield enabled",
                                  "STRATA_VERIFY_DEVICE_HITS=1"})
            check(a.reasons.find(piece) != std::string::npos, piece);
        const auto line = format_line(r, o, a);
        check(line.find("guarantee=NOT-MET") != std::string::npos &&
              line.find("dynamic expert swaps enabled") != std::string::npos, "conflict line");
    }
    // Each conflict alone is sufficient to withdraw the guarantee.
    {
        const auto r = resolve_argv({}, {{"STRATA_DETERMINISTIC", "1"}});
        Observed base;
        base.spec = 2;
        base.pcie_frac = 1.0;
        base.pipeline_windows = 0;
        check(evaluate(r, base).guaranteed, "base clean");
        for (int i = 0; i < 7; ++i) {
            Observed o = base;
            switch (i) {
                case 0: o.pcie_frac_explicit = true; o.pcie_frac = 0.55; break;
                case 1: o.prefill_cpu_share = "auto"; break;
                case 2: o.spec_fixed = "0"; break;
                case 3: o.adapt_swaps = 1; break;
                case 4: o.pipeline_windows = 1; break;
                case 5: o.early_yield = true; break;
                case 6: o.spec = 0; break;
            }
            check(!evaluate(r, o).guaranteed, "single conflict withdraws guarantee");
        }
    }
    // A mode forced off by env=0 says disabled even with --deterministic.
    {
        const auto r = resolve_argv({"--deterministic"}, {{"STRATA_DETERMINISTIC", "0"}});
        check(r.source == "disabled" && format_line(r, Observed{}, evaluate(r, Observed{})).empty(),
              "disabled prints nothing");
    }
    std::fprintf(stderr, "deterministic_config_test: ALL PASS\n");
    return 0;
}
