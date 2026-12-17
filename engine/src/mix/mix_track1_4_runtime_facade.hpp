#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mix_composite_drafter.hpp"
#include "mix_longctx_yarn_leansparse.hpp"
#include "mix_lossless_sampler.hpp"
#include "mix_quality_guards.hpp"
#include "mix_serve_session.hpp"

namespace strata::mix {

enum class SamplerPreset : uint8_t { ExactGreedy = 0, CodeJson = 1, JaChat = 2, ThinkReasoning = 3 };

inline constexpr std::string_view sampler_preset_name(SamplerPreset preset) noexcept {
  switch (preset) {
    case SamplerPreset::ExactGreedy:    return "exact_greedy";
    case SamplerPreset::CodeJson:       return "code_json";
    case SamplerPreset::JaChat:         return "ja_chat";
    case SamplerPreset::ThinkReasoning: return "think_reasoning";
  }
  return "exact_greedy";
}

inline SamplerConfig sampler_config_for_preset(SamplerPreset preset) {
  switch (preset) {
    case SamplerPreset::ExactGreedy:    return SamplerConfig::exact_greedy();
    case SamplerPreset::CodeJson:       return SamplerConfig::code_json();
    case SamplerPreset::JaChat:         return SamplerConfig::ja_chat();
    case SamplerPreset::ThinkReasoning: return SamplerConfig::think_reasoning();
  }
  return SamplerConfig::exact_greedy();
}

enum class ValidationErrorCode : uint8_t {
  HardLockHcQ8Enabled = 1,
  HardLockKvFp8Enabled = 2,
  HardLockDriveTempSet = 3,
  HardLockTreeVerifyEnabled = 4,
  HardLockLoraStackConflict = 5,
  InvalidSamplerPreset = 6,
  InvalidYarnTargetCtx = 7,
  InvalidBooleanFlag = 8,
};

struct ValidationError {
  ValidationErrorCode code = ValidationErrorCode::InvalidBooleanFlag;
  std::string key{};
  std::string message{};
};

struct ValidationResult {
  bool ok = true;
  std::vector<ValidationError> errors{};

  void add_error(ValidationErrorCode code, std::string key, std::string message) {
    ok = false;
    errors.push_back(ValidationError{code, std::move(key), std::move(message)});
  }

  bool has_error(ValidationErrorCode code) const noexcept {
    for (const auto& err : errors) {
      if (err.code == code) return true;
    }
    return false;
  }

  std::string summary() const {
    if (ok) return "OK";
    std::size_t total = 0;
    for (std::size_t i = 0; i < errors.size(); ++i) {
      if (i > 0) total += 2;
      total += errors[i].key.size() + 2 + errors[i].message.size();
    }
    std::string out;
    out.reserve(total);
    for (std::size_t i = 0; i < errors.size(); ++i) {
      if (i > 0) out.append("; ");
      out.append(errors[i].key).append(": ").append(errors[i].message);
    }
    return out;
  }
};

struct Track14RuntimeConfig {
  bool enable_lossless_sampler = false;
  bool enable_composite_drafter = true;
  bool enable_quality_guards = true;
  bool enable_serve_session = false;
  bool enable_yarn_leansparse = false;

  SamplerPreset sampler_preset = SamplerPreset::ExactGreedy;
  uint32_t yarn_orig_ctx = 262144;
  uint32_t yarn_target_ctx = 262144;
  uint32_t yarn_rope_dim = 64;
  double yarn_rope_theta = 1000000.0;

  bool enable_json_grammar_mask = false;
  bool json_root_object_only = true;
  bool allow_mtp_drafter = true;
  bool allow_dflash2_drafter = true;

  SuffixV3Drafter::Config suffix_config{};
  CompositeDrafterPolicy::Config drafter_policy_config{};
  ThinkLoopGuardConfig think_guard_config{};
  LoraAutoLangConfig lora_auto_lang_config{};

  std::size_t max_checkpoint_turns = kDefaultCheckpointRingTurns;
  std::size_t max_checkpoint_ram_bytes = kDefaultCheckpointRingRamBytes;
  std::vector<std::string> lora_adapters{};

  bool hc_q8_requested = false;
  bool kv_fp8_requested = false;
  std::string drive_temp_path{};
  bool tree_verify_requested = false;

  constexpr bool is_exact_baseline_mode() const noexcept {
    return !enable_lossless_sampler && !enable_composite_drafter &&
           !enable_quality_guards && !enable_serve_session && !enable_yarn_leansparse;
  }
};

struct EnvParseResult {
  Track14RuntimeConfig config{};
  ValidationResult validation{};
};

using EnvMap = std::unordered_map<std::string, std::string>;

namespace detail {

inline std::string_view trim_view(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) sv.remove_prefix(1);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) sv.remove_suffix(1);
  return sv;
}

inline char ascii_lower(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
}

inline bool equals_ascii_ci(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
  }
  return true;
}

inline bool contains_ascii_ci(std::string_view haystack, std::string_view needle) noexcept {
  if (needle.empty() || needle.size() > haystack.size()) return false;
  const std::size_t limit = haystack.size() - needle.size();
  for (std::size_t i = 0; i <= limit; ++i) {
    if (equals_ascii_ci(haystack.substr(i, needle.size()), needle)) return true;
  }
  return false;
}

inline bool parse_bool_strict(std::string_view raw, bool& out_val) noexcept {
  const std::string_view v = trim_view(raw);
  if (v.empty() || v == "0" || equals_ascii_ci(v, "false") ||
      equals_ascii_ci(v, "off") || equals_ascii_ci(v, "no")) {
    out_val = false;
    return true;
  }
  if (v == "1" || equals_ascii_ci(v, "true") ||
      equals_ascii_ci(v, "on") || equals_ascii_ci(v, "yes")) {
    out_val = true;
    return true;
  }
  return false;
}

inline bool parse_sampler_preset_str(std::string_view raw, SamplerPreset& out_preset) noexcept {
  const std::string_view v = trim_view(raw);
  if (equals_ascii_ci(v, "exact_greedy"))    { out_preset = SamplerPreset::ExactGreedy;    return true; }
  if (equals_ascii_ci(v, "code_json"))       { out_preset = SamplerPreset::CodeJson;       return true; }
  if (equals_ascii_ci(v, "ja_chat"))         { out_preset = SamplerPreset::JaChat;         return true; }
  if (equals_ascii_ci(v, "think_reasoning")) { out_preset = SamplerPreset::ThinkReasoning; return true; }
  return false;
}

inline bool is_supported_yarn_target_ctx(uint32_t ctx) noexcept {
  return ctx == 262144u || ctx == 524288u || ctx == 1048576u;
}

inline bool parse_yarn_target_ctx_str(std::string_view raw, uint32_t& out_ctx) noexcept {
  const std::string_view trimmed = trim_view(raw);
  if (trimmed == "262144")  { out_ctx = 262144u;  return true; }
  if (trimmed == "524288")  { out_ctx = 524288u;  return true; }
  if (trimmed == "1048576") { out_ctx = 1048576u; return true; }
  return false;
}

inline void append_delim_list(std::string_view raw, char delim, std::vector<std::string>& items) {
  std::size_t start = 0;
  while (start <= raw.size()) {
    const std::size_t pos = raw.find(delim, start);
    const std::string_view cleaned = trim_view(
        (pos == std::string_view::npos) ? raw.substr(start) : raw.substr(start, pos - start));
    if (!cleaned.empty()) items.emplace_back(cleaned);
    if (pos == std::string_view::npos) break;
    start = pos + 1;
  }
}

inline std::vector<std::string> split_delim_list(std::string_view raw, char delim) {
  std::vector<std::string> items;
  append_delim_list(raw, delim, items);
  return items;
}

inline std::vector<std::string> split_comma_list(std::string_view raw) {
  return split_delim_list(raw, ',');
}

inline std::vector<std::string> split_semicolon_list(std::string_view raw) {
  return split_delim_list(raw, ';');
}

inline bool has_lpfchan_os_software_conflict(const std::vector<std::string>& adapters) noexcept {
  bool has_lpfchan = false, has_os_software = false;
  for (const auto& adapter : adapters) {
    if (!has_lpfchan && contains_ascii_ci(adapter, "lpfchan")) has_lpfchan = true;
    if (!has_os_software && contains_ascii_ci(adapter, "os-software")) has_os_software = true;
    if (has_lpfchan && has_os_software) return true;
  }
  return false;
}

inline int32_t argmax_prob_index(const std::vector<float>& probs) {
  if (probs.empty()) throw std::invalid_argument("target_probs entry must not be empty");
  const float* p = probs.data();
  const std::size_t n = probs.size();
  std::size_t first = 0;
  while (first < n && std::isnan(p[first])) ++first;
  if (first == n) return 0;
  int32_t best_id = static_cast<int32_t>(first);
  float best_val = p[first];
  for (std::size_t i = first + 1; i < n; ++i) {
    if (p[i] > best_val) { best_val = p[i]; best_id = static_cast<int32_t>(i); }
  }
  return best_id;
}

}  // namespace detail

inline ValidationResult validate_config(const Track14RuntimeConfig& cfg) {
  ValidationResult res;
  if (cfg.hc_q8_requested) {
    res.add_error(ValidationErrorCode::HardLockHcQ8Enabled, "STRATA_HC_Q8",
                  "Hard lock violation: STRATA_HC_Q8=1 is rejected (must remain 0).");
  }
  if (cfg.kv_fp8_requested) {
    res.add_error(ValidationErrorCode::HardLockKvFp8Enabled, "STRATA_KV_FP8",
                  "Hard lock violation: STRATA_KV_FP8=1 is rejected (must remain 0).");
  }
  if (!detail::trim_view(cfg.drive_temp_path).empty()) {
    res.add_error(ValidationErrorCode::HardLockDriveTempSet, "STRATA_DRIVE_TEMP",
                  "Hard lock violation: STRATA_DRIVE_TEMP must be unset/empty (strict 0-SSD on mix-s).");
  }
  if (cfg.tree_verify_requested || cfg.drafter_policy_config.enable_tree_verify) {
    res.add_error(ValidationErrorCode::HardLockTreeVerifyEnabled, "STRATA_MIX_TREE_VERIFY",
                  "Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state).");
  }
  if (detail::has_lpfchan_os_software_conflict(cfg.lora_adapters)) {
    res.add_error(ValidationErrorCode::HardLockLoraStackConflict, "STRATA_LORA_ADAPTERS",
                  "Hard lock violation: LoRA stacking of LPFchan + OS-Software is forbidden.");
  } else if (cfg.lora_adapters.size() > 1) {
    res.add_error(ValidationErrorCode::HardLockLoraStackConflict, "STRATA_LORA_ADAPTERS",
                  "Hard lock violation: single-LoRA invariant violated (at most 1 adapter allowed).");
  }
  if (!detail::is_supported_yarn_target_ctx(cfg.yarn_target_ctx)) {
    res.add_error(ValidationErrorCode::InvalidYarnTargetCtx, "STRATA_MIX_YARN_TARGET_CTX",
                  "Unsupported YaRN target context; expected 262144, 524288, or 1048576.");
  }
  return res;
}

namespace detail {

template <typename LookupFn>
inline EnvParseResult parse_config_from_lookup(LookupFn&& lookup) {
  EnvParseResult out;
  auto& cfg = out.config;
  auto& val = out.validation;

  auto parse_flag = [&](const char* key, bool& dst) {
    std::string_view raw;
    if (!lookup(key, raw)) return;
    bool parsed = false;
    if (!parse_bool_strict(raw, parsed)) {
      std::string msg;
      msg.reserve(25u + raw.size());
      msg.append("Invalid boolean value: '").append(raw).append("'.");
      val.add_error(ValidationErrorCode::InvalidBooleanFlag, key, std::move(msg));
      return;
    }
    dst = parsed;
  };

  parse_flag("STRATA_MIX_ENABLE_LOSSLESS_SAMPLER", cfg.enable_lossless_sampler);
  parse_flag("STRATA_MIX_ENABLE_COMPOSITE_DRAFTER", cfg.enable_composite_drafter);
  parse_flag("STRATA_MIX_ENABLE_QUALITY_GUARDS", cfg.enable_quality_guards);
  parse_flag("STRATA_MIX_ENABLE_SERVE_SESSION", cfg.enable_serve_session);
  parse_flag("STRATA_MIX_ENABLE_YARN_LEANSPARSE", cfg.enable_yarn_leansparse);
  parse_flag("STRATA_MIX_ENABLE_JSON_MASK", cfg.enable_json_grammar_mask);
  parse_flag("STRATA_HC_Q8", cfg.hc_q8_requested);
  parse_flag("STRATA_KV_FP8", cfg.kv_fp8_requested);
  parse_flag("STRATA_MIX_TREE_VERIFY", cfg.tree_verify_requested);

  std::string_view raw_val;
  if (lookup("STRATA_DRIVE_TEMP", raw_val)) cfg.drive_temp_path.assign(raw_val);
  if (lookup("STRATA_LORA_ADAPTERS", raw_val)) append_delim_list(raw_val, ',', cfg.lora_adapters);
  if (lookup("STRATA_MIX_LORAS", raw_val)) append_delim_list(raw_val, ';', cfg.lora_adapters);
  if (lookup("STRATA_MIX_SAMPLER_PRESET", raw_val) && !trim_view(raw_val).empty()) {
    SamplerPreset preset = SamplerPreset::ExactGreedy;
    if (!parse_sampler_preset_str(raw_val, preset)) {
      std::string msg;
      msg.reserve(90u + raw_val.size());
      msg.append("Invalid sampler preset '").append(raw_val)
         .append("'; expected exact_greedy, code_json, ja_chat, or think_reasoning.");
      val.add_error(ValidationErrorCode::InvalidSamplerPreset, "STRATA_MIX_SAMPLER_PRESET", std::move(msg));
    } else {
      cfg.sampler_preset = preset;
    }
  }
  if (lookup("STRATA_MIX_YARN_TARGET_CTX", raw_val) && !trim_view(raw_val).empty()) {
    uint32_t target_ctx = 262144u;
    if (!parse_yarn_target_ctx_str(raw_val, target_ctx)) {
      std::string msg;
      msg.reserve(68u + raw_val.size());
      msg.append("Invalid YaRN target context '").append(raw_val)
         .append("'; expected 262144, 524288, or 1048576.");
      val.add_error(ValidationErrorCode::InvalidYarnTargetCtx, "STRATA_MIX_YARN_TARGET_CTX", std::move(msg));
    } else {
      cfg.yarn_target_ctx = target_ctx;
    }
  }

  const ValidationResult cfg_val = validate_config(cfg);
  for (const auto& err : cfg_val.errors) {
    if (!val.has_error(err.code)) val.add_error(err.code, err.key, err.message);
  }
  return out;
}

inline const char* getenv_dynamic(const char* key) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  return std::getenv(key);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

}  // namespace detail

inline EnvParseResult parse_config_from_env(const EnvMap& env) {
  if (env.empty()) return EnvParseResult{};
  std::string key_buf;
  key_buf.reserve(40);
  return detail::parse_config_from_lookup([&](const char* key, std::string_view& out_val) -> bool {
    key_buf.assign(key);
    const auto it = env.find(key_buf);
    if (it == env.end()) return false;
    out_val = it->second;
    return true;
  });
}

inline EnvMap read_known_process_env() {
  static constexpr const char* kKnownKeys[] = {
      "STRATA_MIX_ENABLE_LOSSLESS_SAMPLER", "STRATA_MIX_ENABLE_COMPOSITE_DRAFTER",
      "STRATA_MIX_ENABLE_QUALITY_GUARDS",   "STRATA_MIX_ENABLE_SERVE_SESSION",
      "STRATA_MIX_ENABLE_YARN_LEANSPARSE",  "STRATA_MIX_ENABLE_JSON_MASK",
      "STRATA_HC_Q8", "STRATA_KV_FP8", "STRATA_DRIVE_TEMP", "STRATA_MIX_TREE_VERIFY",
      "STRATA_LORA_ADAPTERS", "STRATA_MIX_LORAS", "STRATA_MIX_SAMPLER_PRESET", "STRATA_MIX_YARN_TARGET_CTX",
  };
  EnvMap env;
  env.reserve(sizeof(kKnownKeys) / sizeof(kKnownKeys[0]));
  for (const char* key : kKnownKeys) {
    const char* value = detail::getenv_dynamic(key);
    if (value != nullptr) env.emplace(key, std::string(value));
  }
  return env;
}

inline EnvParseResult parse_config_from_process_env() {
  return detail::parse_config_from_lookup([](const char* key, std::string_view& out_val) noexcept -> bool {
    const char* value = detail::getenv_dynamic(key);
    if (value == nullptr) return false;
    out_val = value;
    return true;
  });
}

struct TurnBeginResult {
  bool exact_baseline_mode = true;
  ResumePlan resume_plan{};
  LangScanResult lang_scan{};
  float active_lora_scale = 0.0f;
  SamplerPreset active_preset = SamplerPreset::ExactGreedy;
  SamplerConfig active_sampler_config = SamplerConfig::exact_greedy();
  double active_yarn_scale = 1.0;
  double active_yarn_mscale = 1.0;
  bool think_guard_active = false;
  bool json_mask_active = false;
};

struct SpeculativeProposal {
  CompositeDrafterPolicy::Decision decision{};
  SuffixV3Drafter::MatchResult suffix_match{};
  std::vector<TokenId> proposed_tokens{};
  bool tree_verify_allowed = CompositeDrafterPolicy::kAllowTreeVerify;
};

struct VerifyStepResult {
  SpeculativeResult speculative{};
  DrafterKind drafter_used = DrafterKind::None;
  int proposed_k = 0;
  std::vector<ThinkStepResult> think_steps{};
  bool think_close_triggered = false;
  ThinkStepResult triggered_think_result{};
};

struct RuntimeStatusSummary {
  bool enable_lossless_sampler = false;
  bool enable_composite_drafter = true;
  bool enable_quality_guards = true;
  bool enable_serve_session = false;
  bool enable_yarn_leansparse = false;
  bool exact_baseline_mode = false;
  float lora_scale = 0.0f;
  ResumeAction last_resume_action = ResumeAction::ColdPrefill;
  SamplerPreset sampler_preset = SamplerPreset::ExactGreedy;
  CompositeDrafterPolicy::DrafterStats suffix_v3_stats{};
  CompositeDrafterPolicy::DrafterStats mtp_stats{};
  CompositeDrafterPolicy::DrafterStats dflash2_stats{};
  bool tree_verify_allowed = CompositeDrafterPolicy::kAllowTreeVerify;
  ThinkState think_state = ThinkState::Outside;
  ThinkTriggerReason think_last_trigger = ThinkTriggerReason::None;
  std::size_t think_tokens = 0;
  std::size_t think_budget = 0;
  bool think_injected_close = false;
  double yarn_scale = 1.0;
  double yarn_mscale = 1.0;
  uint32_t yarn_target_ctx = 262144u;
  std::size_t cached_tokens_len = 0;
  std::size_t saved_checkpoints = 0;
  bool json_complete = false;
  uint64_t verify_steps = 0;
  uint64_t emitted_tokens = 0;
};

class Track14RuntimeFacade {
 public:
  explicit Track14RuntimeFacade(Track14RuntimeConfig config = {})
      : config_(std::move(config)),
        serve_session_(config_.max_checkpoint_turns, config_.max_checkpoint_ram_bytes),
        suffix_drafter_(config_.suffix_config),
        drafter_policy_(validate_and_pass_drafter_cfg(config_)),
        think_guard_(config_.think_guard_config),
        lora_gate_(config_.lora_auto_lang_config),
        json_mask_(config_.json_root_object_only) {
    if (config_.enable_yarn_leansparse) {
      YarnRopeConfig ycfg;
      ycfg.dim = config_.yarn_rope_dim;
      ycfg.rope_theta = config_.yarn_rope_theta;
      ycfg.orig_ctx = config_.yarn_orig_ctx;
      ycfg.target_ctx = config_.yarn_target_ctx;
      yarn_schedule_ = compute_yarn_inv_freqs(ycfg);
    } else {
      yarn_schedule_.scale = 1.0;
      yarn_schedule_.mscale = 1.0;
    }
    active_sampler_config_ = config_.enable_lossless_sampler
                                 ? sampler_config_for_preset(config_.sampler_preset)
                                 : SamplerConfig::exact_greedy();
  }

  bool is_exact_baseline_mode() const noexcept { return config_.is_exact_baseline_mode(); }

  TurnBeginResult begin_turn(std::string_view prompt_text,
                             const std::vector<TokenId>& prompt_tokens) {
    TurnBeginResult out;
    out.exact_baseline_mode = config_.is_exact_baseline_mode();
    if (config_.enable_serve_session) {
      out.resume_plan = serve_session_.plan_request(prompt_tokens);
    } else {
      out.resume_plan.action = ResumeAction::ColdPrefill;
      out.resume_plan.request_len = prompt_tokens.size();
      out.resume_plan.tokens_to_prefill = prompt_tokens.size();
    }
    last_resume_action_ = out.resume_plan.action;

    if (config_.enable_quality_guards) {
      out.lang_scan = lora_gate_.analyze(prompt_text);
      out.active_lora_scale = out.lang_scan.scale;
      think_guard_.reset();
      json_mask_.reset();
      out.think_guard_active = true;
      out.json_mask_active = config_.enable_json_grammar_mask;
    }
    last_lora_scale_ = out.active_lora_scale;

    if (config_.enable_lossless_sampler) {
      out.active_preset = config_.sampler_preset;
      out.active_sampler_config = sampler_config_for_preset(config_.sampler_preset);
    }
    active_sampler_config_ = out.active_sampler_config;

    if (config_.enable_composite_drafter) {
      suffix_drafter_.reset();
      suffix_drafter_.append_tokens(prompt_tokens);
    }
    out.active_yarn_scale = config_.enable_yarn_leansparse ? yarn_schedule_.scale : 1.0;
    out.active_yarn_mscale = config_.enable_yarn_leansparse ? yarn_schedule_.mscale : 1.0;
    return out;
  }

  void propose_speculative_step_into(
      int max_k,
      SpeculativeProposal& prop) const {
    prop.decision = CompositeDrafterPolicy::Decision{};
    prop.suffix_match.match_len = 0;
    prop.suffix_match.draft_tokens.clear();
    prop.proposed_tokens.clear();
    prop.tree_verify_allowed = CompositeDrafterPolicy::kAllowTreeVerify;
    if (!config_.enable_composite_drafter) return;

    const int capped_k = std::clamp(max_k, CompositeDrafterPolicy::kMinDraftLen,
                                    CompositeDrafterPolicy::kMaxDraftLen);
    prop.suffix_match = suffix_drafter_.propose(static_cast<std::size_t>(capped_k));
    prop.decision = drafter_policy_.select_best(CompositeDrafterPolicy::StepContext{
        static_cast<int>(prop.suffix_match.draft_tokens.size()),
        config_.allow_mtp_drafter, config_.allow_dflash2_drafter, capped_k});
    prop.tree_verify_allowed = prop.decision.tree_verify_allowed;

    if (prop.decision.drafter == DrafterKind::SuffixV3 && prop.decision.k > 0) {
      const std::size_t take = std::min(static_cast<std::size_t>(prop.decision.k),
                                        prop.suffix_match.draft_tokens.size());
      prop.proposed_tokens.assign(prop.suffix_match.draft_tokens.begin(),
                                  prop.suffix_match.draft_tokens.begin() + static_cast<std::ptrdiff_t>(take));
    }
  }

  SpeculativeProposal propose_speculative_step(
      int max_k = CompositeDrafterPolicy::kMaxDraftLen) const {
    SpeculativeProposal prop;
    propose_speculative_step_into(max_k, prop);
    return prop;
  }

  template <typename Rng>
  void verify_and_observe_step_into(
      DrafterKind drafter_used,
      const std::vector<TokenId>& draft_tokens,
      const std::vector<std::vector<float>>& draft_probs,
      const std::vector<std::vector<float>>& target_probs,
      Rng& rng,
      VerifyStepResult& out) {
    out.drafter_used = drafter_used;
    out.proposed_k = static_cast<int>(draft_tokens.size());
    out.speculative.tokens.clear();
    out.speculative.num_accepted = 0;
    out.speculative.all_accepted = false;
    out.speculative.rejected_index = -1;
    out.think_steps.clear();
    out.think_close_triggered = false;
    out.triggered_think_result = ThinkStepResult{};

    if (config_.enable_lossless_sampler) {
      out.speculative = LosslessSampler::speculative_verify_probs(
          draft_tokens, draft_probs, target_probs, rng);
    } else {
      if (target_probs.size() != draft_tokens.size() + 1) {
        throw std::invalid_argument("target_probs.size() must equal draft_tokens.size() + 1");
      }
      out.speculative.tokens.reserve(draft_tokens.size() + 1);
      bool rejected = false;
      for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
        const TokenId greedy_tok = detail::argmax_prob_index(target_probs[i]);
        out.speculative.tokens.push_back(greedy_tok);
        if (greedy_tok == draft_tokens[i]) {
          ++out.speculative.num_accepted;
        } else {
          out.speculative.all_accepted = false;
          out.speculative.rejected_index = static_cast<int>(i);
          rejected = true;
          break;
        }
      }
      if (!rejected) {
        out.speculative.tokens.push_back(detail::argmax_prob_index(target_probs[draft_tokens.size()]));
        out.speculative.all_accepted = true;
        out.speculative.rejected_index = -1;
      }
    }

    if (config_.enable_quality_guards) out.think_steps.reserve(out.speculative.tokens.size());
    for (TokenId tok : out.speculative.tokens) {
      if (config_.enable_quality_guards) {
        const ThinkStepResult step = think_guard_.observe_token(tok);
        out.think_steps.push_back(step);
        if (step.should_inject_close && !out.think_close_triggered) {
          out.think_close_triggered = true;
          out.triggered_think_result = step;
        }
      }
      if (config_.enable_composite_drafter) suffix_drafter_.append_token(tok);
    }

    if (config_.enable_composite_drafter && drafter_used != DrafterKind::None && !draft_tokens.empty()) {
      drafter_policy_.record_observation(drafter_used, static_cast<int>(draft_tokens.size()),
                                         out.speculative.num_accepted);
    }
    ++verify_steps_;
    emitted_tokens_ += static_cast<uint64_t>(out.speculative.tokens.size());
  }

  template <typename Rng>
  VerifyStepResult verify_and_observe_step(
      DrafterKind drafter_used,
      const std::vector<TokenId>& draft_tokens,
      const std::vector<std::vector<float>>& draft_probs,
      const std::vector<std::vector<float>>& target_probs,
      Rng& rng) {
    VerifyStepResult out;
    verify_and_observe_step_into(drafter_used, draft_tokens, draft_probs, target_probs, rng, out);
    return out;
  }

  void append_emitted_token(TokenId tok) {
    if (config_.enable_composite_drafter) suffix_drafter_.append_token(tok);
    ++emitted_tokens_;
  }

  void record_drafter_observation(DrafterKind kind, int proposed_k, int accepted) {
    if (config_.enable_composite_drafter && kind != DrafterKind::None && proposed_k > 0) {
      drafter_policy_.record_observation(kind, proposed_k, accepted);
    }
  }

  bool commit_turn(std::uint64_t turn_id,
                   std::vector<TokenId> full_tokens,
                   std::vector<std::uint8_t> gdn_snapshot) {
    return config_.enable_serve_session &&
           serve_session_.commit_turn(turn_id, std::move(full_tokens), std::move(gdn_snapshot));
  }

  void begin_think() noexcept { if (config_.enable_quality_guards) think_guard_.begin_think(); }
  void end_think() noexcept { if (config_.enable_quality_guards) think_guard_.end_think(); }

  std::size_t mask_json_top_k(
      const std::vector<std::string_view>& candidates,
      std::vector<float>& logits,
      float neg_inf = -std::numeric_limits<float>::infinity()) const noexcept {
    if (!config_.enable_quality_guards || !config_.enable_json_grammar_mask) {
      return std::min(candidates.size(), logits.size());
    }
    return json_mask_.mask_top_k(candidates, logits, neg_inf);
  }

  bool advance_json_mask(std::string_view token_str) noexcept {
    return (!config_.enable_quality_guards || !config_.enable_json_grammar_mask) ||
           json_mask_.advance(token_str);
  }

  RuntimeStatusSummary status_summary() const noexcept {
    RuntimeStatusSummary s;
    s.enable_lossless_sampler = config_.enable_lossless_sampler;
    s.enable_composite_drafter = config_.enable_composite_drafter;
    s.enable_quality_guards = config_.enable_quality_guards;
    s.enable_serve_session = config_.enable_serve_session;
    s.enable_yarn_leansparse = config_.enable_yarn_leansparse;
    s.exact_baseline_mode = config_.is_exact_baseline_mode();
    s.lora_scale = last_lora_scale_;
    s.last_resume_action = last_resume_action_;
    s.sampler_preset = config_.enable_lossless_sampler ? config_.sampler_preset : SamplerPreset::ExactGreedy;
    s.suffix_v3_stats = drafter_policy_.stats(DrafterKind::SuffixV3);
    s.mtp_stats = drafter_policy_.stats(DrafterKind::MTP);
    s.dflash2_stats = drafter_policy_.stats(DrafterKind::DFlash2);
    s.think_state = think_guard_.state();
    s.think_last_trigger = think_guard_.last_trigger();
    s.think_tokens = think_guard_.think_tokens();
    s.think_budget = think_guard_.think_budget();
    s.think_injected_close = think_guard_.has_injected_close();
    s.yarn_scale = config_.enable_yarn_leansparse ? yarn_schedule_.scale : 1.0;
    s.yarn_mscale = config_.enable_yarn_leansparse ? yarn_schedule_.mscale : 1.0;
    s.yarn_target_ctx = config_.enable_yarn_leansparse ? config_.yarn_target_ctx : config_.yarn_orig_ctx;
    s.cached_tokens_len = serve_session_.cached_tokens().size();
    s.saved_checkpoints = serve_session_.checkpoints().size();
    s.json_complete = json_mask_.is_complete();
    s.verify_steps = verify_steps_;
    s.emitted_tokens = emitted_tokens_;
    return s;
  }

  const Track14RuntimeConfig& config() const noexcept { return config_; }
  const SamplerConfig& active_sampler_config() const noexcept { return active_sampler_config_; }
  const MixServeSession& serve_session() const noexcept { return serve_session_; }
  const SuffixV3Drafter& suffix_drafter() const noexcept { return suffix_drafter_; }
  const CompositeDrafterPolicy& drafter_policy() const noexcept { return drafter_policy_; }
  const ThinkLoopGuard& think_guard() const noexcept { return think_guard_; }
  const LoraAutoLangGate& lora_gate() const noexcept { return lora_gate_; }
  const JsonGrammarMask& json_mask() const noexcept { return json_mask_; }
  const YarnRopeSchedule& yarn_schedule() const noexcept { return yarn_schedule_; }

 private:
  static CompositeDrafterPolicy::Config validate_and_pass_drafter_cfg(const Track14RuntimeConfig& cfg) {
    const ValidationResult vr = validate_config(cfg);
    if (!vr.ok) throw std::invalid_argument("Track14RuntimeFacade hard-lock rejection: " + vr.summary());
    return cfg.drafter_policy_config;
  }

  Track14RuntimeConfig config_;
  MixServeSession serve_session_;
  SuffixV3Drafter suffix_drafter_;
  CompositeDrafterPolicy drafter_policy_;
  ThinkLoopGuard think_guard_;
  LoraAutoLangGate lora_gate_;
  JsonGrammarMask json_mask_;
  YarnRopeSchedule yarn_schedule_{};
  SamplerConfig active_sampler_config_ = SamplerConfig::exact_greedy();

  float last_lora_scale_ = 0.0f;
  ResumeAction last_resume_action_ = ResumeAction::ColdPrefill;
  uint64_t verify_steps_ = 0;
  uint64_t emitted_tokens_ = 0;
};

}  // namespace strata::mix
