// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"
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
#include "swift_1m_resident_planner.hpp"
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

#include "strata/kernels/gfx_arch.hpp"

#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace strata::core {

namespace {

constexpr std::uint64_t kGfx1101Win11SafeHipCapMiB = 14848;         // 14.50 GiB of 16 GiB GDDR6 (1536 MiB WDDM reserve)
constexpr std::uint64_t kGfx1101LinuxDisplaySafeHipCapMiB = 15360;  // 15.00 GiB of 16 GiB GDDR6 (1024 MiB display + ROCm reserve)
constexpr std::uint64_t kGfx1101LinuxHeadlessSafeHipCapMiB = 15872; // 15.50 GiB of 16 GiB GDDR6 (512 MiB ROCm KFD reserve)

struct EnvKV {
    const char* key;
    const char* val;
};

constexpr std::array<EnvKV, 5> kGfx12PromptTable = {{
    {"STRATA_GDN_HEAD", "1"},
    {"STRATA_GDN_PP", "2"},
    {"STRATA_GDN_CONVL2", "1"},
    {"STRATA_GDN_NOY", "1"},
    {"STRATA_CVEC_FUSE", "1"},
}};

constexpr std::array<EnvKV, 7> kGfx12DecodeTable = {{
    {"STRATA_ATTN_LANECELL", "1"},
    {"STRATA_ATTN_MERGE_V2", "1"},
    {"STRATA_TSUM", "1"},
    {"STRATA_EXPDEC", "1"},
    {"STRATA_SMALL_UNR", "3"},
    {"STRATA_GR_Q32_G", "2"},
    {"STRATA_GR_Q8_PFS", "1"},
}};

constexpr std::array<EnvKV, 18> kGfx1151CommonTable = {{
    {"STRATA_GDN_HEAD", "1"},             // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
    {"STRATA_GDN_PP", "2"},               //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
    {"STRATA_GDN_CONVL2", "1"},           // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
    {"STRATA_GDN_NOY", "1"},              // no dead FP32 store of the norm (stream A)
    {"STRATA_CVEC_FUSE", "1"},            // a steered layer's write, control vector and next norm in one pass (S23)
    {"STRATA_HCD_EXACT", "1"},            // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
    {"STRATA_PF_PAD", "1"},               // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
    {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
    {"STRATA_Q8_PACKED", "1"},            // the packed Q8_0 decode layout: +2.3% (S26)
    {"STRATA_Q6_PACKED", "1"},            // the packed Q6_K heads (S26)
    {"STRATA_MMVF_ROWS", "1"},            // bf16 multi-row GEMV, 4 rows per block (S25)
    {"STRATA_ATTN_LANECELL", "1"},        // decode attention scores, one cell per thread (S25)
    {"STRATA_EXPERT_V2", "1"},            // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
    {"STRATA_TSUM", "1"},                 // several warp sums as one transposed butterfly (S26)
    {"STRATA_LFUSE", "1"},                // fewer launches around the shared expert and the KV append (S26)
    {"STRATA_GDN_SPLIT", "1"},            // the GDN step over 4 blocks per head (S25/S26)
    {"STRATA_QFUSE", "1"},                // activation q8_1 images written by their producers (S26)
    {"STRATA_PLE_BATCH", "1"},            // the verify window's PLE key / value projections at once (S25)
}};

constexpr std::array<EnvKV, 2> kGfx1151WinModernTail = {{
    {"STRATA_SMALL_UNR", "3"},
    {"STRATA_GR_Q8_PFS", "1"},
}};

constexpr std::array<EnvKV, 1> kGfx1151DefaultTail = {{
    {"STRATA_SH_STREAM", "1"},            // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
}};

constexpr std::array<EnvKV, 12> kIgpuWinGfx1151Table = {{
    {"STRATA_HIP_WMMA", "1"},
    {"STRATA_PF_GEMM", "1"},
    {"STRATA_PA_FAST", "1"},
    {"STRATA_HC_UPMIX", "1"},
    {"STRATA_PF_FUSED", "1"},
    {"STRATA_SELECT_WMMA", "1"},
    {"STRATA_PF_F16", "2"},
    {"STRATA_PF_DM16", "1"},
    {"STRATA_PF_P1A", "1"},
    {"STRATA_PF_P1A_L2", "1"},
    {"STRATA_DFLASH_WMMA", "1"},
    {"STRATA_HIP_FAST_DEC", "1"},
}};

constexpr std::array<EnvKV, 5> kIgpuDefaultTable = {{
    {"STRATA_HIP_WMMA", "1"},             // the prompt attention on matrix cores
    {"STRATA_PF_GEMM", "1"},              // the prompt's FP16 projections on the 128 x 256 WMMA GEMM
    {"STRATA_PA_FAST", "1"},              // the prompt attention with single FP16 q and p
    {"STRATA_SELECT_WMMA", "1"},          // the block scorer on matrix cores
    {"STRATA_HC_UPMIX", "1"},             // the hyper-connection up projection with its epilogue
}};

constexpr std::array<EnvKV, 9> kParallelStackTable = {{
    {"STRATA_CKPT_POOL", "1"},
    {"STRATA_CKPT_POOL_READY", "4"},
    {"STRATA_SLOT_CKPT_MOVE", "1"},
    {"STRATA_SLOT_COPY_DIRECT", "1"},
    {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
    {"STRATA_BATCH_GDN_GROUPS", "1"},
    {"STRATA_BATCH_ATTN_ROWS", "1"},
    {"STRATA_BATCH_SELF_COMMIT", "1"},
    {"STRATA_QSA_SLOTS", "1"},
}};

constexpr std::array<EnvKV, 2> kGdnCudaTable = {{
    {"STRATA_GDN_TC", "1"},
    {"STRATA_GDN_CONVL2", "2"},
}};

constexpr std::array<EnvKV, 1> kGdnChunkedTable = {{
    {"STRATA_GDN_CHUNKED", "1"},
}};

constexpr std::array<EnvKV, 1> kLaunchDefaultTable = {{
    {"STRATA_VERIFY_ASYNC_LAUNCH", "1"},
}};

const char* strip_strata_prefix(const std::string& s) noexcept {
    return std::strncmp(s.c_str(), "STRATA_", 7) == 0 ? s.c_str() + 7 : s.c_str();
}

#if defined(_WIN32)
constexpr bool kWinHost = true;
#else
constexpr bool kWinHost = false;
#endif

inline const char* c_str_of(const char* s) noexcept { return s; }
inline const char* c_str_of(const std::string& s) noexcept { return s.c_str(); }

bool env_is_zero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}

bool env_is_nonempty(const char* name) noexcept {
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

template <std::size_t N>
void append_kv_array(std::vector<std::pair<std::string, std::string>>& dst,
                     const std::array<EnvKV, N>& src) {
    for (const auto& kv : src) {
        dst.emplace_back(kv.key, kv.val);
    }
}

template <std::size_t N>
std::vector<std::pair<std::string, std::string>> materialize_kv_array(const std::array<EnvKV, N>& src) {
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(N);
    append_kv_array(out, src);
    return out;
}

template <std::size_t N>
void apply_kv_array_into(const std::array<EnvKV, N>& table, std::vector<std::string>& set) {
    for (const auto& kv : table) {
        if (std::getenv(kv.key) != nullptr) continue;   // the user's setting wins, =0 included
        set_default_cstr(kv.key, kv.val);
        set.emplace_back(kv.key);
    }
}

template <std::size_t N>
std::vector<std::string> apply_kv_array(const std::array<EnvKV, N>& table) {
    std::vector<std::string> set;
    set.reserve(N);
    apply_kv_array_into(table, set);
    return set;
}

template <typename PairVec>
std::vector<std::string> apply_env_table(const PairVec& table) {
    std::vector<std::string> set;
    set.reserve(table.size());
    for (const auto& kv : table) {
        if constexpr (std::is_same_v<std::decay_t<decltype(kv.first)>, std::string_view>) {
            const std::string key(kv.first);
            if (std::getenv(key.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
            const std::string val(kv.second);
            set_default_cstr(key.c_str(), val.c_str());
            set.push_back(key);
        } else {
            const char* key_c = c_str_of(kv.first);
            if (std::getenv(key_c) != nullptr) continue;   // the user's setting wins, =0 included
            set_default_cstr(key_c, c_str_of(kv.second));
            set.emplace_back(kv.first);
        }
    }
    return set;
}

std::vector<std::string> apply_arch_default_env_direct(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::string> set;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        if (env_is_zero("STRATA_GFX12_DEFAULTS")) return set;
        set.reserve(defaults026 ? kGfx12PromptTable.size()
                                : (kGfx12PromptTable.size() + kGfx12DecodeTable.size()));
        apply_kv_array_into(kGfx12PromptTable, set);
        if (!defaults026) {
            apply_kv_array_into(kGfx12DecodeTable, set);
        }
        return set;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return set;
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return set;
    const bool win_modern = windows && !defaults026;
    set.reserve(kGfx1151CommonTable.size() + (win_modern ? kGfx1151WinModernTail.size() : kGfx1151DefaultTail.size()));
    apply_kv_array_into(kGfx1151CommonTable, set);
    if (win_modern) {
        apply_kv_array_into(kGfx1151WinModernTail, set);
    } else {
        apply_kv_array_into(kGfx1151DefaultTail, set);
    }
    return set;
}

std::vector<std::string> apply_igpu_default_env_direct(const char* gcn_arch, bool integrated) {
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return {};
    if (!igpu_prompt_set_enabled(gcn_arch, kWinHost)) return {};
    if (kWinHost && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) {
        return apply_kv_array(kIgpuWinGfx1151Table);
    }
    return apply_kv_array(kIgpuDefaultTable);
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
#if defined(__linux__)
    // Check if the discrete RX 7800 XT (PCI device 0x747e) actually has a connected display.
    // When display is offloaded to Ryzen 7 9700X iGPU (gfx1036), DISPLAY/WAYLAND_DISPLAY are set
    // even though the dGPU is 100% headless (safe cap = 15872 MiB).
    for (int card = 0; card < 8; ++card) {
        char dev_path[128];
        std::snprintf(dev_path, sizeof dev_path, "/sys/class/drm/card%d/device/device", card);
        FILE* f = std::fopen(dev_path, "r");
        if (!f) continue;
        char id[32]{};
        const bool got = (std::fgets(id, sizeof id, f) != nullptr);
        std::fclose(f);
        if (!got || std::strstr(id, "747e") == nullptr) continue;
        // Found RX 7800 XT cardN: check if any connector on cardN is connected.
        const char* conns[] = {"DP-1", "DP-2", "DP-3", "DP-4", "HDMI-A-1", "HDMI-A-2"};
        for (const char* c : conns) {
            char st_path[128];
            std::snprintf(st_path, sizeof st_path, "/sys/class/drm/card%d-%s/status", card, c);
            FILE* sf = std::fopen(st_path, "r");
            if (!sf) continue;
            char st[32]{};
            const bool sg = (std::fgets(st, sizeof st, sf) != nullptr);
            std::fclose(sf);
            if (sg && std::strncmp(st, "connected", 9) == 0) return true;
        }
        return false; // RX 7800 XT has 0 connected displays -> true headless!
    }
#endif
    return env_is_nonempty("DISPLAY") || env_is_nonempty("WAYLAND_DISPLAY");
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
    const std::uint64_t safe_cap_mib =
        display_active ? kGfx1101LinuxDisplaySafeHipCapMiB : kGfx1101LinuxHeadlessSafeHipCapMiB;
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
    for (const char* stale : {"HSA_OVERRIDE_GFX_VERSION", "STRATA_RDNA23_NO_PLE_MMAP", "STRATA_RDNA23_SPEC"}) {
        if (env_is_nonempty(stale)) {
            std::fprintf(stderr,
                         "strata: WARNING: %s is set on RX 7800 XT (gfx1101) Linux ROCm 10.2; "
                         "keep it unset per RedStrata#1 hygiene\n",
                         stale);
        }
    }
    if (env_is_zero("STRATA_GFX11_DEFAULTS") || strata::qwen_defaults_026()) {
        return;
    }
    // Maximize async SDMA / 64 MiB MALL / GDDR6 VRAM residency on Ubuntu 24.04.5 + ROCm 10.2 (user overrides win).
    // GPU_MAX_HW_QUEUES is intentionally NEVER set here.
    if (!env_is_nonempty("STRATA_HIP_SAFE_CAP_MIB")) {
        set_default_cstr("STRATA_VRAM_CAP_MIB", display_active ? "15360" : "15872");
    }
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
    const std::string_view gdn_unsafe_sv =
        (gdn_unsafe != nullptr) ? detail_universal_profile_bridge::trim_ascii(gdn_unsafe) : std::string_view{};
    const bool gdn_quant_unsafe = (!gdn_unsafe_sv.empty() && gdn_unsafe_sv != "0");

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

/// Opt-in RX 7800 XT (gfx1101) Session 11 Swift 1M residency & Session 9 winning flag profile:
///   - Default OFF (no-op unless STRATA_GFX1101_SWIFT_S11_DEFAULTS=1 or STRATA_SWIFT_1M_PLAN=1).
///   - Fails closed if STRATA_KV_FP8!=0, STRATA_HC_Q8!=0, STRATA_ALLOW_SSD_KV_SPILL!=0,
///     STRATA_DRIVE_TEMP is set, or rejected Session 9 flags (STRATA_GDN_COMMIT_FACTORS=1) are set.
///   - Applies planner-selected DFlash2 head mode (M2_248K for ctx >= 512K, M1_K256 otherwise)
///     and Session 9 wins (STRATA_RDNA_KQ_FUSED=1, STRATA_GU_FUSED_N64=1, STRATA_ONE_TOKEN_COMMIT=1)
///     without overwriting explicit user env vars.
void apply_gfx1101_swift_s11_defaults(const char* gcn_arch,
                                      bool integrated,
                                      bool windows,
                                      std::vector<std::string>& set) {
    if (windows || integrated || !strata::kernels::gfx_arch_is(gcn_arch, "gfx1101")) {
        return;
    }
    auto env_is_one = [](const char* name) noexcept {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    };
    if (!env_is_one("STRATA_GFX1101_SWIFT_S11_DEFAULTS") && !env_is_one("STRATA_SWIFT_1M_PLAN")) {
        return;
    }
    auto env_int_default = [](const char* name, int def) noexcept {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def;
        return std::atoi(v);
    };
    std::uint64_t ctx_tokens = swift1m::kCtx32K;
    if (const char* ctx_env = std::getenv("STRATA_SWIFT_PLAN_CTX"); ctx_env != nullptr && ctx_env[0] != '\0') {
        errno = 0;
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(ctx_env, &endp, 10);
        if (errno == 0 && endp != ctx_env && *endp == '\0' && parsed > 0) {
            ctx_tokens = static_cast<std::uint64_t>(parsed);
        }
    }
    const bool plain_t1 = env_is_one("STRATA_SWIFT_PLAIN_T1");
    const swift1m::WorkloadKind workload =
        plain_t1 ? swift1m::WorkloadKind::PlainT1 : swift1m::WorkloadKind::DFlash2Spec;
    swift1m::EnvFlagsInput flags{};
    flags.kv_fp8 = env_int_default("STRATA_KV_FP8", 0);
    flags.hc_q8 = env_int_default("STRATA_HC_Q8", 0);
    flags.allow_ssd_kv_spill = env_is_one("STRATA_ALLOW_SSD_KV_SPILL");
    flags.drive_temp_set = env_is_nonempty("STRATA_DRIVE_TEMP");
    flags.zero_ssd_pass = env_int_default("STRATA_ZERO_SSD_PASS", 1);
    flags.gdn_commit_factors = env_int_default("STRATA_GDN_COMMIT_FACTORS", 0);
    flags.ple_fused_wait_copy = env_int_default("STRATA_PLE_FUSED_WAIT_COPY", 0);
    flags.max_scratch_bytes = 0;

    const swift1m::SafetyReport sr = swift1m::validate_runtime_flags(flags, workload);
    if (!sr.ok) {
        std::fprintf(stderr,
                     "strata: WARNING: gfx1101 Swift S11 profile blocked (fail-closed): %s\n",
                     sr.violations.empty() ? "invariant violation" : sr.violations.front().c_str());
        return;
    }

    const swift1m::DisplayMode dm =
        linux_display_active() ? swift1m::DisplayMode::Display15360 : swift1m::DisplayMode::Headless15872;
    const swift1m::PlanResult plan = swift1m::build_plan(dm, ctx_tokens, workload);
    const std::vector<std::string> applied = apply_env_table(plan.recommended_env);
    set.insert(set.end(), applied.begin(), applied.end());
    std::fprintf(stderr,
                 "strata: gfx1101 Swift S11 plan mode=%s ctx=%llu head=%s (+%zu env, headroom=%lld MiB, 10240_fits=%d)\n",
                 swift1m::display_mode_name(dm),
                 static_cast<unsigned long long>(ctx_tokens),
                 swift1m::df2_head_mode_name(plan.selected_head_mode),
                 applied.size(),
                 static_cast<long long>(plan.estimate.all_resident_headroom_mib),
                 plan.estimate.all_resident_10240_fits ? 1 : 0);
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
        if (env_is_zero("STRATA_GFX12_DEFAULTS")) return t;
        t.reserve(defaults026 ? kGfx12PromptTable.size()
                              : (kGfx12PromptTable.size() + kGfx12DecodeTable.size()));
        append_kv_array(t, kGfx12PromptTable);
        if (defaults026) return t;   // STRATA_DEFAULTS=026: v0.2.6's table, the prompt half only
        append_kv_array(t, kGfx12DecodeTable);
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return t;
    const bool win_modern = windows && !defaults026;
    t.reserve(kGfx1151CommonTable.size() + (win_modern ? kGfx1151WinModernTail.size() : kGfx1151DefaultTail.size()));
    append_kv_array(t, kGfx1151CommonTable);
    if (win_modern) {
        append_kv_array(t, kGfx1151WinModernTail);
    } else {
        append_kv_array(t, kGfx1151DefaultTail);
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
    if (windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) return true;
    return kIgpuPromptSetDefaultOn && !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("STRATA_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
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
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return {};
    if (!igpu_prompt_set_enabled(gcn_arch, kWinHost)) return {};
    if (kWinHost && strata::kernels::gfx_arch_is(gcn_arch, "gfx1151")) {
        return materialize_kv_array(kIgpuWinGfx1151Table);
    }
    return materialize_kv_array(kIgpuDefaultTable);
}

std::vector<std::pair<std::string, std::string>> parallel_default_env(const char* gcn_arch, bool windows, int batch_slots) {
    if (!windows || batch_slots < 2 || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return {};
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return {};
    return materialize_kv_array(kParallelStackTable);
}

std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots) {
    if (!linux_cuda || batch_slots < 2) return {};
    return materialize_kv_array(kParallelStackTable);
}

std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots) {
    if (!linux_cuda || batch_slots < 2) return {};
    return apply_kv_array(kParallelStackTable);
}

std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return materialize_kv_array(kGdnCudaTable);
}

std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return apply_kv_array(kGdnCudaTable);
}

std::vector<std::pair<std::string, std::string>> gdn_chunked_default_env(bool linux_host, bool all_gfx12) {
    if (!linux_host || !all_gfx12) return {};
    return materialize_kv_array(kGdnChunkedTable);
}

std::vector<std::string> apply_gdn_chunked_default(bool linux_host, bool all_gfx12) {
    if (!linux_host || !all_gfx12) return {};
    return apply_kv_array(kGdnChunkedTable);
}

std::vector<std::pair<std::string, std::string>> launch_default_env(const char* gcn_arch, bool windows) {
    if (!windows || !strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return {};
    if (env_is_zero("STRATA_GFX1151_DEFAULTS")) return {};
    return materialize_kv_array(kLaunchDefaultTable);
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated, int batch_slots, bool mmq_built) {
    // the community-made gfx1010 / gfx1030 changes (amd_community.hpp): one line, and only on those two cards
    if (const std::string note = strata::amd_community::startup_line(gcn_arch); !note.empty())
        std::fprintf(stderr, "%s\n", note.c_str());
    const bool is_gfx12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
    const bool is_gfx1151 = !is_gfx12 && strata::kernels::gfx_arch_is_gfx1151(gcn_arch);
    std::vector<std::string> set = apply_arch_default_env_direct(gcn_arch, strata::qwen_defaults_026(), kWinHost);
    {   // discrete RDNA3 (gfx1100 / gfx1101 / gfx1102, gfx11_extra.hpp); kept apart from the returned list like gfx12_extra.hpp
        if (!integrated) {
            // Apply Linux ROCm 10.2 gfx1101 runtime defaults (async SDMA, MALL kernarg, 15872 MiB headless cap)
            // and safety warnings (GPU_MAX_HW_QUEUES=1/6, HSA_ENABLE_SDMA=0, STRATA_DRIVE_TEMP, VRAM cap).
            apply_gfx1101_linux_rocm_guard(gcn_arch, integrated, kWinHost);
            (void) apply_rx7800xt_waste_cut_env(gcn_arch);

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
            const std::vector<std::string> par11 = apply_env_table(gfx11_discrete_parallel_env(gcn_arch, batch_slots));
            if (!par11.empty()) {
                std::fprintf(stderr, "strata: gfx11 (RDNA3): exact parallel-request switches on for %d batch slots (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): ",
                             batch_slots);
                print_switch_list(par11);
                std::fprintf(stderr, "\n");
            }
        }
    }
    if (is_gfx12) {   // gfx12 extras kept apart from the table (gfx12_extra.hpp); not counted in the returned list
        const std::vector<std::string> extra = apply_env_table(gfx12_exact_extra_env(gcn_arch));
        if (!extra.empty()) {
            std::fprintf(stderr, "strata: gfx12 (RDNA4): exact extra switches on by default (STRATA_GFX12_DEFAULTS=0 turns them off; a switch you set is kept): ");
            print_switch_list(extra);
            std::fprintf(stderr, "\n");
        }
        // gfx12 defaults that change the answers (gfx12_extra.hpp): the matrix-core QSA scorer from 28,672 tokens; its own line
        const auto vc = gfx12_value_changing_env(gcn_arch);
        bool wmma_set = false, kq = false;
        for (const auto& kv : vc) {
            if (kv.first == "STRATA_SELECT_ALT_MIN_TOKENS" && env_is_zero("STRATA_SELECT_WMMA")) continue;
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            set_default(kv);
            if (kv.first == "STRATA_MMQ_KQ") kq = true;
            else if (kv.first == "STRATA_SELECT_WMMA") wmma_set = true;
        }
        if (kq && !mmq_built)   // a build without MMQ: the 'prompt kernels' line (prefill.cpp mmq_plan) follows in every such build once a prompt runs
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels; "
                                 "the 'prompt kernels' line below gives the counts\n");
        else if (kq)   // the engine says nothing more on a pack without K-quant experts: the variable is never read there
            std::fprintf(stderr, "strata: gfx12 (RDNA4): a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels (+10..17%% prompt speed on an R9700, "
                                 "first-token KL against the FP16 path about 0.03; STRATA_MMQ_KQ=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
        if (wmma_set && !env_is_zero("STRATA_SELECT_WMMA"))
            std::fprintf(stderr, "strata: gfx12 (RDNA4): the matrix-core QSA block scorer is on once a prompt is past 28,672 tokens (+5.7%% prompt speed at 98K on an R9700, shorter prompts unchanged; "
                                 "the first-token KL against the warp kernel is 0.002 on average above 30K; STRATA_SELECT_WMMA=0 or STRATA_GFX12_DEFAULTS=0 turns it off)\n");
        if (std::getenv("STRATA_GDN_CHUNKED") == nullptr && !env_is_zero("STRATA_GFX12_DEFAULTS")) {
            std::fprintf(stderr, "strata: RDNA4 (gfx12): prompt chunks of 30,000+ tokens use the chunked GDN scan (STRATA_GDN_CHUNKED=0 turns it off)\n");
        }
    }
    if (!set.empty()) {
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     is_gfx12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     is_gfx12 ? "STRATA_GFX12_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        print_switch_list(set);
        std::fprintf(stderr, "\n");
    }
    const std::vector<std::string> igpu = apply_igpu_default_env_direct(gcn_arch, integrated);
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
        set_default_cstr("STRATA_PF_FUSED", "1");
    if (is_gfx1151 && kWinHost && !env_is_zero("STRATA_GFX1151_DEFAULTS")) {
        if (batch_slots >= 2) {
            const std::vector<std::string> par = apply_kv_array(kParallelStackTable);
            if (!par.empty()) {
                std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the exact parallel-request switches are on for %d batch slots (STRATA_GFX1151_DEFAULTS=0 turns them off; a switch you set is kept): ", batch_slots);
                print_switch_list(par);
                std::fprintf(stderr, "\n");
                set.insert(set.end(), par.begin(), par.end());
            }
        }
        const std::vector<std::string> lau = apply_kv_array(kLaunchDefaultTable);
        if (!lau.empty()) {
            std::fprintf(stderr, "strata: gfx1151 (Strix Halo): the verify window's graph is launched from a helper thread (the main thread serves the doorbells meanwhile; STRATA_GFX1151_DEFAULTS=0 or STRATA_VERIFY_ASYNC_LAUNCH=0 turns it off)\n");
            set.insert(set.end(), lau.begin(), lau.end());
        }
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
    apply_gfx1101_swift_s11_defaults(gcn_arch, integrated, kWinHost, set);
    if (!integrated && strata::kernels::gfx_arch_is(gcn_arch, "gfx1101")) {
        static const bool sm_logged = []() {
            namespace sm = strata::swift_master;
            const std::string summary = sm::master_summary();
            std::fprintf(stderr, "strata: [swift_master][arch_defaults] %s SCR=0B\n", summary.c_str());
            return true;
        }();
        (void) sm_logged;
    }
    if (hipblaslt_algo_cache_enabled()) {
        std::fprintf(stderr,
                     "strata: hipBLASLt shape-keyed algo cache enabled (LRU cap=%zu, M-bucketed, quantization-agnostic)\n",
                     hipblaslt_algo_cache_capacity());
    }
#endif
    return set;
}

}  // namespace strata::core
