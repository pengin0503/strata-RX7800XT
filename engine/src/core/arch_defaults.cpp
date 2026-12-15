// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/rx7800xt_waste_cut.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/gfx12_extra.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/core/hipblaslt_algo_cache.hpp"
#include "strata/core/sota_profile_presets.hpp"
#include "strata/core/sota_runtime_orchestrator.hpp"
#include "strata/core/sota_universal_profile_bridge.hpp"
#endif

#include "strata/kernels/gfx_arch.hpp"

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {

constexpr std::uint64_t kGfx1101Win11SafeHipCapMiB = 14848;         // 14.50 GiB of 16 GiB GDDR6 (1536 MiB WDDM reserve)
constexpr std::uint64_t kGfx1101LinuxDisplaySafeHipCapMiB = 15360;  // 15.00 GiB of 16 GiB GDDR6 (1024 MiB display + ROCm reserve)
constexpr std::uint64_t kGfx1101LinuxHeadlessSafeHipCapMiB = 15872; // 15.50 GiB of 16 GiB GDDR6 (512 MiB ROCm KFD reserve)

const char* strip_strata_prefix(const std::string& s) noexcept {
    return std::strncmp(s.c_str(), "STRATA_", 7) == 0 ? s.c_str() + 7 : s.c_str();
}

#if defined(_WIN32)
constexpr bool kWinHost = true;
#else
constexpr bool kWinHost = false;
#endif

bool env_is_zero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}

bool env_is_nonempty(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

void set_default_cstr(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val);
#else
    setenv(key, val, 0);
#endif
}

void set_default(const std::pair<std::string, std::string>& kv) {
    set_default_cstr(kv.first.c_str(), kv.second.c_str());
}

template <typename PairVec>
std::vector<std::string> apply_env_table(const PairVec& table) {
    std::vector<std::string> set;
    set.reserve(table.size());
    for (const auto& kv : table) {
        const std::string key(kv.first);
        if (std::getenv(key.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        const std::string val(kv.second);
        set_default_cstr(key.c_str(), val.c_str());
        set.push_back(key);
    }
    return set;
}

void print_switch_list(const std::vector<std::string>& names) {
    for (size_t i = 0; i < names.size(); ++i) {
        std::fprintf(stderr, "%s%s", i ? " " : "", strip_strata_prefix(names[i]));
    }
}

void warn_if_gfx1101_vram_cap_exceeds(std::uint64_t safe_cap_mib, const char* cap_label, const char* eviction_label) {
    const char* cap_env = std::getenv("STRATA_VRAM_CAP_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') return;
    while (*cap_env != '\0' && std::isspace(static_cast<unsigned char>(*cap_env))) ++cap_env;
    if (*cap_env == '\0' || *cap_env == '-') return;
    errno = 0;
    char* endp = nullptr;
    const unsigned long long req_mib = std::strtoull(cap_env, &endp, 10);
    if (endp == cap_env || errno == ERANGE) return;
    while (*endp != '\0' && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return;
    if (req_mib > safe_cap_mib) {
        std::fprintf(stderr,
                     "strata: WARNING: STRATA_VRAM_CAP_MIB=%llu exceeds RX 7800 XT (gfx1101) %s "
                     "(%llu MiB); exceeding this cap risks %s and SSD swap wear\n",
                     req_mib, cap_label, (unsigned long long) safe_cap_mib, eviction_label);
    }
}

bool linux_display_active() noexcept {
    return env_is_nonempty("DISPLAY") || env_is_nonempty("WAYLAND_DISPLAY");
}

std::uint64_t gfx1101_linux_safe_hip_cap_mib() noexcept {
    return linux_display_active() ? kGfx1101LinuxDisplaySafeHipCapMiB : kGfx1101LinuxHeadlessSafeHipCapMiB;
}

/// RX 7800 XT (gfx1101) Linux ROCm 10.2 KFD runtime defaults + safety guard:
///   - Applies ROCm 10.2 async SDMA / MALL / VRAM residency defaults (15872 MiB headless, 15360 MiB display)
///     when STRATA_GFX11_DEFAULTS!=0 and not STRATA_DEFAULTS=026, without overwriting user env vars.
///   - NEVER sets GPU_MAX_HW_QUEUES (1 serializes async SDMA/compute streams; 6 triggers queue contention).
///   - Warns on unsafe GPU_MAX_HW_QUEUES=1/6, HSA_ENABLE_SDMA=0, STRATA_VRAM_CAP_MIB > safe cap, or STRATA_DRIVE_TEMP.
void apply_gfx1101_linux_rocm_guard(const char* gcn_arch, bool integrated, bool windows) {
    if (windows || integrated || !strata::kernels::gfx_arch_is(gcn_arch, "gfx1101")) {
        return;
    }
    const bool display_active = linux_display_active();
    const std::uint64_t safe_cap_mib = gfx1101_linux_safe_hip_cap_mib();
    warn_if_gfx1101_vram_cap_exceeds(
        safe_cap_mib,
        display_active ? "Linux ROCm display-active safe HIP cap (15.00 GiB)"
                       : "Linux ROCm headless safe HIP cap (15.50 GiB)",
        "GTT eviction");
    if (const char* dt = std::getenv("STRATA_DRIVE_TEMP"); dt != nullptr && dt[0] != '\0') {
        std::fprintf(stderr,
                     "strata: WARNING: STRATA_DRIVE_TEMP=%s is set on RX 7800 XT (gfx1101); "
                     "keep STRATA_DRIVE_TEMP unset to uphold the 0 B SSD write invariant\n",
                     dt);
    }
    if (const char* hwq = std::getenv("GPU_MAX_HW_QUEUES");
        hwq != nullptr && (std::strcmp(hwq, "1") == 0 || std::strcmp(hwq, "6") == 0)) {
        std::fprintf(stderr,
                     "strata: WARNING: GPU_MAX_HW_QUEUES=%s is set on RX 7800 XT (gfx1101) Linux ROCm 10.2; "
                     "keep GPU_MAX_HW_QUEUES unset (1 serializes async SDMA/compute streams; 6 risks queue contention)\n",
                     hwq);
    }
    if (env_is_zero("HSA_ENABLE_SDMA")) {
        std::fprintf(stderr,
                     "strata: WARNING: HSA_ENABLE_SDMA=0 is set on RX 7800 XT (gfx1101) Linux ROCm 10.2; "
                     "disabling SDMA forces H2D expert transfers onto compute shaders and hurts PCIe 4.0 x16 DMA overlap\n");
    }
    if (env_is_zero("STRATA_GFX11_DEFAULTS") || strata::qwen_defaults_026()) {
        return;
    }
    // Maximize async SDMA / 64 MiB MALL / GDDR6 VRAM residency on Ubuntu 24.04.5 + ROCm 10.2 (user overrides win).
    // GPU_MAX_HW_QUEUES is intentionally NEVER set here.
    set_default_cstr("STRATA_VRAM_CAP_MIB", display_active ? "15360" : "15872");
    set_default_cstr("HSA_ENABLE_SDMA", "1");
    set_default_cstr("HSA_ENABLE_SDMA_GPU_POLL", "1");
    set_default_cstr("GPU_STREAMOPS_CP_WAIT", "1");
    set_default_cstr("HIP_FORCE_DEV_KERNARG", "1");
}

/// Opt-in SOTA profile expansion (Pack 23 Lane 8):
///   - When STRATA_SOTA_PROFILE is unset / empty / unknown / BaselineOff: no-op (0 env vars touched, 0 stderr output).
///   - When a valid non-baseline profile is selected: validates profile invariants, expands to_env_pairs(spec)
///     via apply_env_table (preserving explicit user STRATA_* overrides and STRATA_HC_Q8=0 / STRATA_KV_FP8=0),
///     appends newly set keys to `set`, and logs a 1-line SotaRuntimeOrchestrator startup banner to stderr.
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
void apply_sota_profile_defaults(std::vector<std::string>& set) {
    const SotaProfileId profile_id = active_sota_profile_from_env();
    if (profile_id == SotaProfileId::BaselineOff) {
        return;
    }

    const SotaProfileSpec spec = get_sota_profile_spec(profile_id);
    const SotaProfileValidationResult validation = validate_profile_invariants(spec);
    if (!validation.ok) {
        std::fprintf(stderr,
                     "strata: WARNING: SOTA profile '%.*s' failed invariant validation; skipping expansion\n",
                     static_cast<int>(spec.canonical_name.size()), spec.canonical_name.data());
        return;
    }

    // Fail-closed runtime invariant gate BEFORE expanding any SOTA env flags:
    // refuse profile expansion if STRATA_KV_FP8!=0, STRATA_HC_Q8!=0,
    // STRATA_ALLOW_SSD_KV_SPILL!=0, STRATA_GDN_QUANT_UNSAFE!=0, STRATA_DRIVE_TEMP is set,
    // or STRATA_ZERO_SSD_PASS / STRATA_GDN_LINEAR_ONLY were explicitly forced off.
    const SotaHardwareProfile hw = spec.requires_dual_gpu
                                       ? SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu()
                                       : SotaHardwareProfile::rx7800xt_single_gpu();
    const SotaRuntimeOrchestrator pre_orch(hw);
    const SotaHardInvariantReport pre_inv = pre_orch.verify_hard_invariants();
    const bool drive_temp_set = env_is_nonempty("STRATA_DRIVE_TEMP");
    const char* zssd = std::getenv("STRATA_ZERO_SSD_PASS");
    const bool zero_ssd_disabled = (zssd != nullptr && zssd[0] != '\0' && std::strcmp(zssd, "1") != 0);
    const char* gdn_lin = std::getenv("STRATA_GDN_LINEAR_ONLY");
    const bool gdn_linear_disabled = (gdn_lin != nullptr && gdn_lin[0] != '\0' && std::strcmp(gdn_lin, "1") != 0);
    if (!pre_inv.ok || drive_temp_set || zero_ssd_disabled || gdn_linear_disabled) {
        std::fprintf(stderr,
                     "strata: WARNING: SOTA profile '%.*s' blocked (fail-closed) due to runtime invariant violation (%s%s%s%s); skipping expansion\n",
                     static_cast<int>(spec.canonical_name.size()), spec.canonical_name.data(),
                     pre_inv.diagnostic_summary.c_str(),
                     drive_temp_set ? ", STRATA_DRIVE_TEMP_set" : "",
                     zero_ssd_disabled ? ", STRATA_ZERO_SSD_PASS!=1" : "",
                     gdn_linear_disabled ? ", STRATA_GDN_LINEAR_ONLY!=1" : "");
        return;
    }

    const std::vector<std::string> sota_set = apply_env_table(to_env_pairs(spec));
    set.insert(set.end(), sota_set.begin(), sota_set.end());

    const SotaRuntimeOrchestrator orch(hw);
    const std::string summary = orch.format_runtime_telemetry_summary();
    std::fprintf(stderr, "strata: SOTA profile=%.*s (+%zu env) %s\n",
                 static_cast<int>(spec.display_name.size()), spec.display_name.data(),
                 sota_set.size(), summary.c_str());
}
/// Returns true when STRATA_SOTA_PROFILE is explicitly set to a non-empty value
/// other than an off/baseline alias (so STRATA_SOTA_PROFILE keeps precedence
/// over STRATA_SOTA_UNIVERSAL_PROFILE).
bool sota_profile_takes_precedence() {
    const char* raw = std::getenv("STRATA_SOTA_PROFILE");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string_view sv = detail_universal_profile_bridge::trim_ascii(raw);
    if (sv.empty()) {
        return false;
    }
    const auto parsed = try_parse_sota_profile_name(sv);
    if (parsed.has_value() && *parsed == SotaProfileId::BaselineOff) {
        return false;
    }
    return true;
}

/// Opt-in 100% model-agnostic universal profile expansion (Pack 27 Lane 6):
///   - 100% default-OFF no-op when STRATA_SOTA_UNIVERSAL_PROFILE is unset, empty, or baseline_off.
///   - Defers to STRATA_SOTA_PROFILE whenever STRATA_SOTA_PROFILE is explicitly set (non-empty and not off/baseline).
///   - Fail-closed if any of the 5 hard safety invariants are violated (STRATA_HC_Q8=1, STRATA_KV_FP8=1,
///     STRATA_ZERO_SSD_PASS=0, STRATA_GDN_LINEAR_ONLY=0, STRATA_ALLOW_SSD_KV_SPILL=1).
///   - Expands universal_profile_to_env_pairs(spec) via apply_env_table (never overwriting user-set STRATA_* vars).
void apply_sota_universal_profile_defaults(std::vector<std::string>& set) {
    if (sota_profile_takes_precedence()) {
        return;
    }

    const char* raw_univ = std::getenv("STRATA_SOTA_UNIVERSAL_PROFILE");
    if (raw_univ == nullptr || detail_universal_profile_bridge::trim_ascii(raw_univ).empty()) {
        return;
    }

    const UniversalProfileEnvResolution res = universal_profile_resolve_from_env();
    if (res.requested_id == UniversalProfileId::BaselineOff) {
        return;
    }

    const bool drive_temp_set = env_is_nonempty("STRATA_DRIVE_TEMP");
    const char* gdn_unsafe = std::getenv("STRATA_GDN_QUANT_UNSAFE");
    const bool gdn_quant_unsafe =
        (gdn_unsafe != nullptr && !detail_universal_profile_bridge::trim_ascii(gdn_unsafe).empty() &&
         detail_universal_profile_bridge::trim_ascii(gdn_unsafe) != "0");

    if (res.fail_closed_triggered || !res.validation.ok || drive_temp_set || gdn_quant_unsafe) {
        const std::string_view req_name = universal_profile_name(res.requested_id);
        std::fprintf(stderr,
                     "strata: WARNING: SOTA universal profile '%.*s' blocked (fail-closed) due to "
                     "runtime invariant violation (%zu violations%s%s); skipping expansion\n",
                     static_cast<int>(req_name.size()), req_name.data(),
                     res.validation.violations.size(),
                     drive_temp_set ? ", STRATA_DRIVE_TEMP_set" : "",
                     gdn_quant_unsafe ? ", STRATA_GDN_QUANT_UNSAFE!=0" : "");
        return;
    }

    if (res.effective_id == UniversalProfileId::BaselineOff) {
        return;
    }

    const UniversalProfileValidationResult spec_val = universal_profile_validate_spec(res.spec);
    if (!spec_val.ok) {
        std::fprintf(stderr,
                     "strata: WARNING: SOTA universal profile '%.*s' failed spec validation; skipping expansion\n",
                     static_cast<int>(res.spec.canonical_name.size()),
                     res.spec.canonical_name.data());
        return;
    }

    const std::vector<std::string> univ_set = apply_env_table(universal_profile_to_env_pairs(res.spec));
    set.insert(set.end(), univ_set.begin(), univ_set.end());

    std::fprintf(stderr,
                 "strata: SOTA universal profile=%.*s (+%zu env, %u model-agnostic modules)\n",
                 static_cast<int>(res.spec.display_name.size()), res.spec.display_name.data(),
                 univ_set.size(), res.spec.modules.enabled_count());
}
#endif

}  // namespace

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    return arch_default_env(gcn_arch, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026) {
#if defined(_WIN32)
    return arch_default_env(gcn_arch, defaults026, true);
#else
    return arch_default_env(gcn_arch, defaults026, false);
#endif
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (RDNA4): the PROMPT half of the gfx1151 table (reported exact on an R9700 in #1478, re-checked
        // bitwise in notes-142-amd.md) plus four decode switches measured one at a time on an R9700 in 0.2.7 (p620, IQ3_S,
        // engine 0.1.51, 8K prompt, rotated pairs): ATTN_LANECELL + ATTN_MERGE_V2 +1.9%, TSUM +1.9%, EXPDEC +0.6%, GDN_SPLIT
        // 0.0%; the four together +3.5% (3/3 pairs) with the answer md5 identical to the default.  The rest of the gfx1151
        // decode half stays out (PF_GEMM/PF_FUSED are bit-changing; Q8_PACKED, SH_STREAM and QFUSE were measured on other
        // cards only, and the whole half measured slower here when it was tried as one block).
        // STRATA_HCD_EXACT is left out: it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every start
        // and does nothing (measured: with and without it identical, 0.0 to +0.1%).
        // STRATA_GDN_CONVL2 is AMD-only on purpose: it is not bitwise on CUDA 13.3 sm_120 (#1522), and this table is never
        // consulted by a CUDA build.
        if (env_is_zero("STRATA_GFX12_DEFAULTS")) return t;
        t.reserve(defaults026 ? 5 : 12);
        t.emplace_back("STRATA_GDN_HEAD", "1");
        t.emplace_back("STRATA_GDN_PP", "2");
        t.emplace_back("STRATA_GDN_CONVL2", "1");
        t.emplace_back("STRATA_GDN_NOY", "1");
        t.emplace_back("STRATA_CVEC_FUSE", "1");
        if (defaults026) return t;   // STRATA_DEFAULTS=026: v0.2.6's table, the prompt half only
        // decode (bit-identical on the R9700 measurement above)
        t.emplace_back("STRATA_ATTN_LANECELL", "1");
        t.emplace_back("STRATA_ATTN_MERGE_V2", "1");
        t.emplace_back("STRATA_TSUM", "1");
        t.emplace_back("STRATA_EXPDEC", "1");
        // AMD-Q (p620, R9700, IQ3_S, serve, interleaved pairs): the constant-trip loads of Blackwell's BW-DENSE (bit 0 the router-shaped bf16 read,
        // bit 1 the GDN a/b projection) and two load-ordering variants of the Q8 hyper-connection read (2 rows a warp loaded together in the
        // up read, the down read's staging loads of all tokens together); each is the same arithmetic in the same order (kernel hashes equal).
        t.emplace_back("STRATA_SMALL_UNR", "3");
        t.emplace_back("STRATA_GR_Q32_G", "2");
        t.emplace_back("STRATA_GR_Q8_PFS", "1");
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    const bool win_modern = windows && !defaults026;
    t.reserve(win_modern ? 20 : 19);
    // prompt
    t.emplace_back("STRATA_GDN_HEAD", "1");        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
    t.emplace_back("STRATA_GDN_PP", "2");          //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
    t.emplace_back("STRATA_GDN_CONVL2", "1");      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
    t.emplace_back("STRATA_GDN_NOY", "1");         // no dead FP32 store of the norm (stream A)
    t.emplace_back("STRATA_CVEC_FUSE", "1");       // a steered layer's write, control vector and next norm in one pass (S23)
    t.emplace_back("STRATA_HCD_EXACT", "1");       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
    t.emplace_back("STRATA_PF_PAD", "1");          // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
    t.emplace_back("STRATA_TOPK_REG_MIN_BLOCKS", "4096");   // the register top-k from 16K cells, not 28K: same ids; per 2,048 queries the ref takes 1.0 / 2.4 / 3.9 ms at 16K / 20K / 24K cells, the scan 0.87 / 0.93 / 1.00
    // decode
    t.emplace_back("STRATA_Q8_PACKED", "1");       // the packed Q8_0 decode layout: +2.3% (S26)
    t.emplace_back("STRATA_Q6_PACKED", "1");       // the packed Q6_K heads (S26)
    t.emplace_back("STRATA_MMVF_ROWS", "1");       // bf16 multi-row GEMV, 4 rows per block (S25)
    t.emplace_back("STRATA_ATTN_LANECELL", "1");   // decode attention scores, one cell per thread (S25)
    t.emplace_back("STRATA_EXPERT_V2", "1");       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
    t.emplace_back("STRATA_TSUM", "1");            // several warp sums as one transposed butterfly (S26)
    t.emplace_back("STRATA_LFUSE", "1");           // fewer launches around the shared expert and the KV append (S26)
    t.emplace_back("STRATA_GDN_SPLIT", "1");       // the GDN step over 4 blocks per head (S25/S26)
    t.emplace_back("STRATA_QFUSE", "1");           // activation q8_1 images written by their producers (S26)
    t.emplace_back("STRATA_PLE_BATCH", "1");       // the verify window's PLE key / value projections at once (S25)
    // 0.2.7: Windows gfx1151 leaves the shared-expert fork off (the HIP default).  Interleaved A/B on a Strix Halo Windows PC (Qwen
    // IQ3_S, engine 0.1.51, 9 chat answers each, 4K prompt): decode 43.9 / 43.6 / 43.2 tok/s with it, 48.3 / 46.0 / 46.6 without
    // (+6.9% median), prompts unchanged, the token ids identical either way (docs/STRIX_HALO_WINDOWS.md).  Linux gfx1151 keeps the
    // fork on until it is measured there.  STRATA_SH_STREAM=1 turns it back on; STRATA_DEFAULTS=026 keeps v0.2.6's table.
    if (win_modern) {
        // round 0215 (STRIX-PK): two load-ordering switches of the decode kernels, each the same arithmetic in the same order as without it
        // (the kernel hashes are equal; first-token logits and outputs identical in the engine).  UD-Q4_K_XL on a Strix Halo Windows PC, DFlash2
        // serve, 4 request rounds x 2 passes x 4 prompts, interleaved: window time -0.25% (25 of 32 pairs faster, the same window and token count in
        // every pair), alone +0.2% / +0.3%.  Small but consistent; Linux gfx1151 is unmeasured and keeps its table.
        t.emplace_back("STRATA_SMALL_UNR", "3");
        t.emplace_back("STRATA_GR_Q8_PFS", "1");
    } else {
        t.emplace_back("STRATA_SH_STREAM", "1");   // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
    }
    return t;
}

bool gfx12_prefill_share_default(const char* gcn_arch, bool defaults026) {
    if (defaults026 || !strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return false;
    return !env_is_zero("STRATA_GFX12_DEFAULTS");
}

bool gfx12_prefill_share_default(const char* gcn_arch) {
    return gfx12_prefill_share_default(gcn_arch, strata::qwen_defaults_026());
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    if (env_is_zero("STRATA_IGPU_DEFAULTS")) return false;
    const char* e = std::getenv("STRATA_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    // 0.2.8: Strix Halo (gfx1151) gets the matrix-core prompt set on Windows by default.  Measured on the strix box
    // (Qwen3.8-Flash-Next IQ3_S, engine 0.1.52, ids prompts of 4,095 / 8,191 tokens, interleaved pairs, one engine at a
    // time): 4K 690 -> 1,090 and 8K 785 -> 1,183 on the f-024-strix-pp branch (0.2.3 engine, the same switches as
    // environment variables), i.e. x1.58 / x1.51; the first-token KL against the accepted HC_Q8 bar was 0.0088 mean
    // (0.0228 allowed), top-1 the same on every prompt.  Linux gfx1151 stays opt-in until it is measured there; gfx1103
    // keeps its own rule below.
    if (windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) return true;
    return kIgpuPromptSetDefaultOn && !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("STRATA_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
    // 0.2.1.2: a Strix Halo (gfx1151) on Windows.  Registering the 47 GiB arena with the driver took ALL the free VRAM (91 GiB before,
    // 0 after; BIOS carve-out 64 GB + 32 GB shared): the expert cache got 0 slots and the engine exited ("the embedding buffer
    // failed"), 3 of 3 starts (notes-022-strix.md).  Unregistered, the arena is held by the working-set lock and the cache gets
    // 24,576 slots.  Independent of `on` (that is the 780M's opt-in).  STRATA_ARENA_PIN_GIB=N / 0 still registers it.
    if (windows) return strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_arena_no_thp_default(const char* gcn_arch, bool integrated, bool windows) {
    if (!integrated || windows) return false;
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1152") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1153");
}

bool igpu_kfd_settle_default(const char* gcn_arch, bool integrated, bool windows) {
    return igpu_arena_no_thp_default(gcn_arch, integrated, windows);   // the same device class
}

bool igpu_cache_drop_default(const char* gcn_arch, bool integrated, bool windows) {
    return igpu_arena_no_thp_default(gcn_arch, integrated, windows);   // the same device class
}

bool igpu_fused_prompt_default(const char* gcn_arch, bool integrated, bool windows) {
    if (!integrated || windows) return false;
    return igpu_prompt_defaults_arch(gcn_arch);
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;
    // gfx1151 (Strix Halo) on Windows: SELECT_WMMA is in since 0.2.9 (x1.008 at 8K, x1.037 at 32K, x1.077 at 64K), and PF_FUSED (the
    // fused int8 gate/up prompt experts, #136) measured x1.12 there and joins the set.  The 780M and the 890M keep the
    // table below exactly as measured on them.
    if (win && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) {
        t = {
            {"STRATA_HIP_WMMA", "1"},
            {"STRATA_PF_GEMM", "1"},
            {"STRATA_PA_FAST", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_PF_FUSED", "1"},
            {"STRATA_SELECT_WMMA", "1"},   // 0.2.9: the block scorer on matrix cores; not bitwise (about 10 of 2,051 selected cells flip at the cutoff
                                           // for queries past ~5K tokens), x1.008 at 8K, x1.037 at 32K, x1.077 at 64K (STRIX-Q-RESULTS.md)
            // 0.2.19 (RDNA3 Wave-2): upgrade gfx1151 Windows prompt experts to native_h11p_kernel (STRATA_PF_F16=2, 128-tok FP16 WMMA),
            // cover Q5_K/Q8_0 layers with STRATA_PF_P1A_L2=1, and enable Wave32 WMMA DFlash2 (2.78x) + rdna_gr/rdna_mmvq (HIP_FAST_DEC=1).
            // Live Strix Halo IQ3_S: +7.5% decode (62.68 -> 67.41 tps), +2.9% pp4k, +1.7% pp8k, +7.6% short pp, KL 4.2e-11..7.6e-7, top1 EXACT.
            {"STRATA_PF_F16", "2"},
            // Round 0215 (STRIX-FIT): the down rows of the F16 expert kernels go to the combine as FP16 (half the bytes written and read).
            {"STRATA_PF_DM16", "1"},
            // The Q4_K / Q5_K gate/up + Q5_1 / Q8_0 down layers (48 of 48 in UD-Q4_K_XL) on the F16 WMMA kernels of src/prefill/moe_p1a.cu.
            {"STRATA_PF_P1A", "1"},
            {"STRATA_PF_P1A_L2", "1"},
            {"STRATA_DFLASH_WMMA", "1"},
            {"STRATA_HIP_FAST_DEC", "1"},
        };
        return t;
    }
    // Measured on a Radeon 780M (gfx1103, P2006, Q2_0, notes-153-igpu.md / notes-148-amd.md): prompts 109.5 -> 214.7 tok/s
    // with the first four, 233 with HC_UPMIX, decode unchanged.  Dense projections are 63% of a prompt's GPU time there.
    t = {
        {"STRATA_HIP_WMMA", "1"},      // the prompt attention on matrix cores
        {"STRATA_PF_GEMM", "1"},       // the prompt's FP16 projections on the 128 x 256 WMMA GEMM
        {"STRATA_PA_FAST", "1"},       // the prompt attention with single FP16 q and p
        {"STRATA_SELECT_WMMA", "1"},   // the block scorer on matrix cores
        {"STRATA_HC_UPMIX", "1"},      // the hyper-connection up projection with its epilogue
    };
    return t;
}

static std::vector<std::pair<std::string, std::string>> parallel_stack_table() {
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

std::vector<std::pair<std::string, std::string>> parallel_default_env(const char* gcn_arch, bool windows, int batch_slots) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows || batch_slots < 2 || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return t;
    return parallel_stack_table();
}

std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots) {
    if (!linux_cuda || batch_slots < 2) return {};
    return parallel_stack_table();
}

std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots) {
    return apply_env_table(parallel_default_env_cuda(linux_cuda, batch_slots));
}

std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return {{"STRATA_GDN_TC", "1"}, {"STRATA_GDN_CONVL2", "2"}};
}

std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda) {
    return apply_env_table(gdn_default_env_cuda(linux_cuda));
}

std::vector<std::pair<std::string, std::string>> gdn_chunked_default_env(bool linux_host, bool all_gfx12) {
    if (!linux_host || !all_gfx12) return {};
    return {{"STRATA_GDN_CHUNKED", "1"}};
}

std::vector<std::string> apply_gdn_chunked_default(bool linux_host, bool all_gfx12) {
    return apply_env_table(gdn_chunked_default_env(linux_host, all_gfx12));
}

std::vector<std::pair<std::string, std::string>> launch_default_env(const char* gcn_arch, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return t;
    t = {{"STRATA_VERIFY_ASYNC_LAUNCH", "1"}};
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated, int batch_slots, bool mmq_built) {
    // the community-made gfx1010 / gfx1030 changes (amd_community.hpp): one line, and only on those two cards
    if (const std::string note = strata::amd_community::startup_line(gcn_arch); !note.empty())
        std::fprintf(stderr, "%s\n", note.c_str());
    std::vector<std::string> set = apply_env_table(arch_default_env(gcn_arch));
    {   // discrete RDNA3 (gfx1100 / gfx1101 / gfx1102, gfx11_extra.hpp); kept apart from the returned list like gfx12_extra.hpp
        if (!integrated) {
            // Apply Linux ROCm 10.2 gfx1101 runtime defaults (async SDMA, MALL kernarg, 15872 MiB headless cap)
            // and safety warnings (GPU_MAX_HW_QUEUES=1/6, HSA_ENABLE_SDMA=0, STRATA_DRIVE_TEMP, VRAM cap).
            apply_gfx1101_linux_rocm_guard(gcn_arch, integrated, kWinHost);

            std::vector<std::string> ex11;
            ex11.reserve(32);
            for (const auto& kv : gfx11_discrete_exact_env(gcn_arch, kWinHost)) {
                // Hard RDNA3 rule: never auto-set GPU_MAX_HW_QUEUES (1 serializes async SDMA/streams; 6 risks contention).
                if (kv.first == "GPU_MAX_HW_QUEUES") continue;
                if (std::getenv(kv.first.c_str()) != nullptr) continue;
                set_default(kv);
                ex11.push_back(kv.first);
            }
            if (!ex11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): %zu exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): ",
                             ex11.size());
                print_switch_list(ex11);
                std::fprintf(stderr, "\n");
            }
            const std::vector<std::string> wm11 = apply_env_table(gfx11_discrete_wmma_env(gcn_arch));
            if (!wm11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): %zu matrix-core prompt & MoE switches on by default (STRATA_GFX11_WMMA_DEFAULTS=0 or STRATA_GFX11_DEFAULTS=0 turns them off; NAME=0 turns one off): ",
                             wm11.size());
                print_switch_list(wm11);
                std::fprintf(stderr, "\n");
            }
            const std::vector<std::string> swift11 = apply_env_table(gfx11_swift_env(
                gcn_arch,
                strata::core::kCompiledGeometry.n_embd == 2048 && strata::core::kCompiledGeometry.n_layers == 40 &&
                    strata::core::kCompiledGeometry.n_head == 16 && strata::core::kCompiledGeometry.n_head_kv == 2 &&
                    strata::core::kCompiledGeometry.n_expert == 256 && strata::core::kCompiledGeometry.hc_lr == 256,
                strata::qwen_defaults_026(), kWinHost));
            if (!swift11.empty()) {
                std::fprintf(stderr, "strata: gfx11 Swift q4_lite: %zu additional fast switches on by default "
                                     "(STRATA_GFX1101_SWIFT_DEFAULTS=0, STRATA_GFX11_WMMA_DEFAULTS=0 or STRATA_GFX11_DEFAULTS=0 "
                                     "turns them off; NAME=0 turns one off): ",
                             swift11.size());
                print_switch_list(swift11);
                std::fprintf(stderr, "\n");
            }
            const auto waste11 = apply_rx7800xt_waste_cut_env(gcn_arch);
            if (!waste11.empty()) {
                std::fprintf(stderr, "strata: gfx11 Swift/q4_lite: %zu bit-exact waste-cut switches on (STRATA_RX7800XT_WASTE_CUT=0 "
                                     "or NAME=0 turns one off): ", waste11.size());
                std::vector<std::string> names;
                names.reserve(waste11.size());
                for (const auto& kv : waste11) names.push_back(kv.first);
                print_switch_list(names);
                std::fprintf(stderr, "\n");
            }
            const std::vector<std::string> par11 = apply_env_table(gfx11_discrete_parallel_env(gcn_arch, batch_slots));
            if (!par11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): exact parallel-request switches on for %d batch slots (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): ",
                             batch_slots);
                print_switch_list(par11);
                std::fprintf(stderr, "\n");
            }
        }
    }
    {   // gfx12 extras kept apart from the table (gfx12_extra.hpp); not counted in the returned list
        const std::vector<std::string> extra = apply_env_table(gfx12_exact_extra_env(gcn_arch));
        if (!extra.empty()) {
            std::fprintf(stderr, "strata: gfx12 (RDNA4): exact extra switches on by default (STRATA_GFX12_DEFAULTS=0 turns them off; a switch you set is kept): ");
            print_switch_list(extra);
            std::fprintf(stderr, "\n");
        }
    }
    {   // gfx12 defaults that change the answers (gfx12_extra.hpp): the matrix-core QSA scorer from 28,672 tokens; its own line
        const auto vc = gfx12_value_changing_env(gcn_arch);
        bool any = false, kq = false;
        for (const auto& kv : vc) {
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            set_default(kv);
            if (kv.first == "STRATA_MMQ_KQ") kq = true; else any = true;
        }
        if (kq && !mmq_built)   // a build without MMQ: the 'prompt kernels' line (prefill.cpp mmq_plan) follows in every such build once a prompt runs
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels; "
                                 "the 'prompt kernels' line below gives the counts\n");
        else if (kq)   // the engine says nothing more on a pack without K-quant experts: the variable is never read there
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels (+10..17%% prompt speed on an R9700, "
                                 "first-token KL against the FP16 path about 0.03; STRATA_MMQ_KQ=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
        if (any && !env_is_zero("STRATA_SELECT_WMMA"))
            std::fprintf(stderr, "strata: gfx12 (RDNA4): the matrix-core QSA block scorer is on once a prompt is past 28,672 tokens (+5.7%% prompt speed at 98K on an R9700, shorter prompts unchanged; "
                                 "the first-token KL against the warp kernel is 0.002 on average above 30K; STRATA_SELECT_WMMA=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
    }
    const bool is_gfx12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
    if (is_gfx12 && std::getenv("STRATA_GDN_CHUNKED") == nullptr) {   // the length-gated chunked GDN scan (prefill/kernels.cu: gdn_chunked_auto)
        if (!env_is_zero("STRATA_GFX12_DEFAULTS"))
            std::fprintf(stderr, "strata: RDNA4 (gfx12): prompt chunks of 30,000+ tokens use the chunked GDN scan (STRATA_GDN_CHUNKED=0 turns it off)\n");
    }
    if (!set.empty()) {
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     is_gfx12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     is_gfx12 ? "STRATA_GFX12_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        print_switch_list(set);
        std::fprintf(stderr, "\n");
    }
    const std::vector<std::string> igpu = apply_env_table(igpu_default_env(gcn_arch, integrated));
    if (!igpu.empty()) {
        std::fprintf(stderr, "strata: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch ? gcn_arch : "");
        print_switch_list(igpu);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example STRATA_HC_UPMIX=0), all of them with STRATA_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    // Linux integrated gfx11 (gfx1103 / gfx1150 / gfx1151): the prompt experts on Strata's fused int8 kernels.  Silent: the prefill's own line
    // ("prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1 ...") is printed when the kernels are taken.  A value the user set is kept (=0 = MMQ).
    if (igpu_fused_prompt_default(gcn_arch, integrated, kWinHost) && std::getenv("STRATA_PF_FUSED") == nullptr)
        set_default({"STRATA_PF_FUSED", "1"});
    const std::vector<std::string> par = apply_env_table(parallel_default_env(gcn_arch, kWinHost, batch_slots));
    if (!par.empty()) {
        std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the exact parallel-request switches are on for %d batch slots (STRATA_GFX1151_DEFAULTS=0 turns them off; a switch you set is kept): ", batch_slots);
        print_switch_list(par);
        std::fprintf(stderr, "\n");
        set.insert(set.end(), par.begin(), par.end());
    }
    const std::vector<std::string> lau = apply_env_table(launch_default_env(gcn_arch, kWinHost));
    if (!lau.empty()) {
        std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the verify window's graph is launched from a helper thread (the main thread serves the doorbells meanwhile; STRATA_GFX1151_DEFAULTS=0 or STRATA_VERIFY_ASYNC_LAUNCH=0 turns it off)\n");
        set.insert(set.end(), lau.begin(), lau.end());
    }
#if defined(__linux__)
    if (integrated) {
        if (std::FILE* osf = std::fopen("/proc/sys/kernel/osrelease", "r")) {
            char osrel[256] = {0};
            if (std::fgets(osrel, sizeof(osrel), osf) && wsl2_ryzen_apu_unsupported(gcn_arch, integrated, osrel)) {
                std::fprintf(stderr, "strata: WARNING: WSL2 on an integrated Ryzen APU (%s) is unsupported in ROCm 10.2 (#10097) "
                                     "and may stall or reset KFD/dxgkrnl; run the native Windows HIP build instead\n",
                             gcn_arch);
            }
            std::fclose(osf);
        }
    }
#endif
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    apply_sota_profile_defaults(set);
    apply_sota_universal_profile_defaults(set);
    if (hipblaslt_algo_cache_enabled()) {
        std::fprintf(stderr,
                     "strata: hipBLASLt shape-keyed algo cache enabled (LRU cap=%zu, M-bucketed, quantization-agnostic)\n",
                     hipblaslt_algo_cache_capacity());
    }
#endif
    return set;
}

}  // namespace strata::core
