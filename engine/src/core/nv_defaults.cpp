// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/prefill/fused_tile_rule.hpp"

#include <cstdio>
#include <cstdlib>
#include <iterator>

namespace strata::core {

namespace {
struct EnvKV { const char* key; const char* val; };

struct ArchProfile {
    int cc;
    const char* label;
    const char* off_env;
    const EnvKV* entries;
    size_t count;
    bool skip_on_026;
    bool has_adapt_fetch;
    bool is_exact;
};

bool off(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

bool set_env_if_unset(const char* key, const char* val) {
    if (key == nullptr || key[0] == '\0' || std::getenv(key) != nullptr) return false;
#if defined(_WIN32)
    return _putenv_s(key, val) == 0;
#else
    return setenv(key, val, 0) == 0;
#endif
}

// sm_86 (Ampere: mj == 8 && mn == 6): 148-nv + 0.2.19/0.2.20 bit-exact stack; QFUSE/HC_Q8/ADAPT_NOWAIT stay opt-in.
constexpr EnvKV kSm86Defaults[] = {
    {"STRATA_ADAPT_LAG", "2"}, {"STRATA_CPU_IQ_ALL_EXACT1", "1"}, {"STRATA_SIDE_MIXER", "2"},
    {"STRATA_ATTN_DAILY", "1"}, {"STRATA_GR_UP75", "1"}, {"STRATA_GU_SWIGLU", "1"},
    {"STRATA_QSA_ROWS", "1"}, {"STRATA_B6_MMVQ_ROWS", "1"}, {"STRATA_DEQUANT_SIDE", "1"},
    {"STRATA_LFUSE", "1"}, {"STRATA_PLE_COMPACT", "1"}, {"STRATA_PLE_COPY_STREAM", "1"},
    {"STRATA_PF_FUSED_KQ", "1"}, {"STRATA_HC_UPMIX", "1"}, {"STRATA_Q80_ROWS1", "1"},
    {"STRATA_EXP_MODE", "8"}, {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
};

// sm_89 (Ada Lovelace: mj == 8 && mn == 9): #6462 bit-exact set; L2_PF (#6431) & QFUSE (#6583) stay opt-in.
constexpr EnvKV kSm89Defaults[] = {
    {"STRATA_ADAPT_LAG", "2"}, {"STRATA_ATTN_DAILY", "1"}, {"STRATA_GR_UP75", "1"},
    {"STRATA_GU_SWIGLU", "1"}, {"STRATA_QSA_ROWS", "1"}, {"STRATA_B6_MMVQ_ROWS", "1"},
    {"STRATA_HC_UPMIX", "1"}, {"STRATA_Q80_ROWS1", "1"}, {"STRATA_EXP_MODE", "8"},
    {"STRATA_SIDE_MIXER", "2"}, {"STRATA_DEQUANT_SIDE", "1"}, {"STRATA_LFUSE", "1"},
    {"STRATA_PLE_COMPACT", "1"}, {"STRATA_PLE_COPY_STREAM", "1"}, {"STRATA_PF_FUSED_KQ", "1"},
    {"STRATA_PREFILL_CPU_SHARE_NT", "32"}, {"STRATA_PREFILL_CPU_SHARE_MAX", "6144"},
};

// sm_120 (RTX 50 / PRO Blackwell: mj == 12 && mn == 0, CUDA build only); L2_PF stays opt-in (#6431).
constexpr EnvKV kSm120Defaults[] = {
    {"STRATA_HC_UPMIX", "1"}, {"STRATA_Q80_ROWS1", "1"}, {"STRATA_EXP_MODE", "8"},
    {"STRATA_SIDE_MIXER", "2"}, {"STRATA_DEQUANT_SIDE", "1"}, {"STRATA_QFUSE", "1"},
    {"STRATA_LFUSE", "1"}, {"STRATA_PLE_COMPACT", "1"}, {"STRATA_PLE_COPY_STREAM", "1"},
    {"STRATA_PF_FUSED_KQ", "1"}, {"STRATA_PREFILL_CPU_SHARE_NT", "32"}, {"STRATA_PREFILL_NVFP4", "w4a4"},
};

// sm_70 (Volta: mj == 7 && mn == 0): 21 validated bit-exact switches.
constexpr EnvKV kSm70Defaults[] = {
    {"STRATA_ADAPT_OVERLAP", "1"}, {"STRATA_SM70_TABLE", "1"}, {"STRATA_B6_MMVQ_ROWS", "1"},
    {"STRATA_TSUM", "1"}, {"STRATA_SMALL_UNR", "3"}, {"STRATA_GR_NORM_FAST", "1"},
    {"STRATA_SIDE_MIXER", "2"}, {"STRATA_ARGMAX_ROWS_SM70", "1"}, {"STRATA_LFUSE", "1"},
    {"STRATA_GDN_SPLIT", "1"}, {"STRATA_SH_STREAM", "1"}, {"STRATA_Q80_ROWS1", "1"},
    {"STRATA_NO_MMVQ_ROWS2", "1"}, {"STRATA_CPU_IQ_ALL_EXACT1", "1"}, {"STRATA_GR_Q8_DOWN_MODE", "2"},
    {"STRATA_GR_Q8_UP_COLS", "16"}, {"STRATA_GR_Q8_UP_MODE", "2"}, {"STRATA_SCORES_HALVE", "1"},
    {"STRATA_SCORES_THREAD", "1"}, {"STRATA_TOPK_SAMPLE", "1"}, {"STRATA_SELECT_LONG", "1"},
};

// sm_60 (Pascal: mj == 6 && mn == 0): 148-nv Tesla P100 bit-exact stack.
constexpr EnvKV kSm60Defaults[] = {
    {"STRATA_ADAPT_NOWAIT", "1"}, {"STRATA_ADAPT_LAG", "2"}, {"STRATA_SIDE_MIXER", "2"},
    {"STRATA_FUSE_WAIT", "2"}, {"STRATA_B6_MMVQ_ROWS", "1"}, {"STRATA_FUSE_DECODE", "1"},
    {"STRATA_GR_UP75", "1"},
};

// sm_121 (GB10 / DGX Spark: mj == 12 && mn == 1): measured speed switches (fused/NVFP4 prompt paths round differently).
constexpr EnvKV kSm121Defaults[] = {
    {"STRATA_PF_FUSED", "1"}, {"STRATA_PF_FUSED_KQ", "1"}, {"STRATA_HC_UPMIX", "1"},
    {"STRATA_SIDE_MIXER", "2"}, {"STRATA_SPEC_COST", "1"}, {"STRATA_DEQUANT_SIDE", "1"},
    {"STRATA_QFUSE", "1"}, {"STRATA_LFUSE", "1"}, {"STRATA_PLE_COMPACT", "1"},
    {"STRATA_PLE_COPY_STREAM", "1"}, {"STRATA_PREFILL_NVFP4", "w4a4"},
};

constexpr ArchProfile kArchProfiles[] = {
    {86,  "sm_86 (Ampere)",     "STRATA_SM86_PERF",  kSm86Defaults,  std::size(kSm86Defaults),  false, true,  true},
    {89,  "sm_89 (Ada)",        "STRATA_SM89_PERF",  kSm89Defaults,  std::size(kSm89Defaults),  true,  true,  true},
    {120, "sm_120 (Blackwell)", "STRATA_SM120_PERF", kSm120Defaults, std::size(kSm120Defaults), true,  true,  true},
    {121, "sm_121 (GB10)",      "STRATA_SM121_PERF", kSm121Defaults, std::size(kSm121Defaults), true,  true,  false},
    {70,  "sm_70 (Volta)",      "STRATA_SM70_PERF",  kSm70Defaults,  std::size(kSm70Defaults),  true,  false, true},
    {60,  "sm_60 (Pascal)",     "STRATA_SM60_PERF",  kSm60Defaults,  std::size(kSm60Defaults),  false, false, true},
};

constexpr const ArchProfile* find_arch_profile(int cc) noexcept {
    for (const auto& p : kArchProfiles) {
        if (p.cc == cc) return &p;
    }
    return nullptr;
}

constexpr EnvKV kSpecAdaptDefaults[] = {
    {"STRATA_SPEC_ADAPT_EVERY", "2"},
    {"STRATA_SPEC_ADAPT_WARM", "200"},
};
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int cc = strata::cc_of(major, minor);
    if (vram_bytes == 0) return false;
    if ((cc / 10) == 12) return vram_bytes <= kAdaptFetchMaxVramBytes;
    if (cc == 86 || cc == 89) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    std::vector<std::pair<std::string, std::string>> t;
    const ArchProfile* prof = find_arch_profile(strata::cc_of(major, minor));
    if (!prof || off(prof->off_env) || (prof->skip_on_026 && defaults026)) return t;
    t.reserve(prof->count + (prof->has_adapt_fetch ? 1u : 0u));
    for (size_t i = 0; i < prof->count; ++i) t.emplace_back(prof->entries[i].key, prof->entries[i].val);
    if (prof->has_adapt_fetch && !defaults026) {
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes) {
    const int cc = strata::cc_of(major, minor);
    const auto entries = nv_default_env(major, minor, strata::qwen_defaults_026(), main_vram_bytes);
    std::vector<std::string> set;
    set.reserve(entries.size());
    bool fetch_set = false, split_set = false;
    for (const auto& kv : entries) {
        if (!set_env_if_unset(kv.first.c_str(), kv.second.c_str())) continue;   // the user's setting wins, whatever it is
        set.push_back(kv.first);
        if (kv.first == "STRATA_ADAPT_FETCH") fetch_set = true;
        if (kv.first == "STRATA_GDN_SPLIT") split_set = true;
    }
    adapt_fetch_default_flag() = fetch_set;
    gdn_split_default_flag() = split_set;
    if (!set.empty()) {
        const ArchProfile* prof = find_arch_profile(cc);
        const char* label = prof ? prof->label : "sm_60 (Pascal)";
        const char* off_env = prof ? prof->off_env : "STRATA_SM60_PERF";
        const bool exact = (prof ? prof->is_exact : true) && !fetch_set;
        const bool honors_026 = prof ? prof->skip_on_026 : false;
        const char* fetch_msg = "";
        if (fetch_set) {
            fetch_msg = (cc == 86 || cc == 89)
                ? "; ADAPT_FETCH is on because this card has 13 GiB of memory or less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0 turns it off"
                : "; ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0 turns it off";
        }
        std::fprintf(stderr, "strata: %s: %zu %sspeed switches on by default (%s=0 turns them off%s; a switch you set is kept%s): ",
                     label, set.size(), exact ? "exact " : "", off_env,
                     honors_026 ? ", as does STRATA_DEFAULTS=026" : "",
                     fetch_msg);
        for (size_t i = 0; i < set.size(); ++i) {
            const char* name = (set[i].size() > 7 && set[i].compare(0, 7, "STRATA_") == 0)
                                   ? set[i].c_str() + 7 : set[i].c_str();
            std::fprintf(stderr, "%s%s", i ? " " : "", name);
        }
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026 || strata::cc_of(min_major, min_minor) / 10 < 8) return t;
    const char* sw = std::getenv("STRATA_NV_KQ_DEFAULT");
    if (sw != nullptr && sw[0] == '0' && sw[1] == '\0') return t;
    if (!kNvKqDefaultOn && !(sw != nullptr && sw[0] == '1' && sw[1] == '\0')) return t;
    t.reserve(1);
    t.push_back({"STRATA_MMQ_KQ", "1"});
    return t;
}

bool nv_kq_fused_here(int major, int minor, int sms) {
    namespace ft = strata::prefill::fused_tile;
    if (ft::pf_env(std::getenv("STRATA_PF_FUSED")) == 0) return false;
    const ft::Card c{strata::sm120_default(major, minor), major == 12 && minor == 1, sms, ft::s86_class(major, minor, off("STRATA_PF_FUSED_SM86"))};
    return ft::kq_takes(ft::pf_env(std::getenv("STRATA_PF_FUSED_KQ")), c, ft::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40")));
}

std::string nv_kq_default_line(bool fused_here) { return nv_kq_default_line(fused_here, true); }

std::string nv_kq_default_line(bool fused_here, bool mmq_built) {
    if (!mmq_built) {
        if (fused_here)
            return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels "
                   "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); the 'prompt kernels' line below gives the counts";
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own int8 kernels (this engine has no MMQ kernels)";
    }
    if (fused_here)
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels where they cover the layer "
               "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) and on llama.cpp's MMQ kernels for the rest (STRATA_PF_FUSED_KQ=0 gives all of them back to MMQ)";
    return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels "
           "(STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)";
}

bool nv_kq_expert_type(int ggml_type) {
    // ggml type ids: Q5_1 = 7, Q4_K = 12, Q5_K = 13, Q6_K = 14 (prefill::mmq::supported() behind kq_ok()).
    return ggml_type == 7 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14;
}

bool nv_kq_line_wanted(const std::vector<std::pair<int, int>>& layer_gate_up_down_types) {
    for (const auto& l : layer_gate_up_down_types)
        if (nv_kq_expert_type(l.first) || nv_kq_expert_type(l.second)) return true;
    return false;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor, bool fused_here, bool say) {
    const auto entries = nv_kq_default_env(min_major, min_minor);
    std::vector<std::string> set;
    set.reserve(entries.size());
    for (const auto& kv : entries) {
        if (!set_env_if_unset(kv.first.c_str(), kv.second.c_str())) continue;   // the user's setting wins, whatever it is
        set.push_back(kv.first);
    }
    if (say && !set.empty()) std::fprintf(stderr, "%s\n", nv_kq_default_line(fused_here).c_str());
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    if (strata::cc_of(major, minor) != 86) return;   // opt-in on sm_86 only (STRATA_SPEC_ADAPT_SM86=1)
    if (const char* v = std::getenv("STRATA_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1' || v[1] != '\0') return;
    if (off("STRATA_SM86_PERF")) return;
    for (const auto& p : kSpecAdaptDefaults) (void) set_env_if_unset(p.key, p.val);
}

}  // namespace strata::core
