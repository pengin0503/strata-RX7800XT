#pragma once
// vLLM V1 / Sarathi-Serve / SplitFuse stall-free chunked-prefill & continuous-batching scheduler.
// Strictly opt-in via STRATA_CHUNKED_PREFILL_SCHED (default OFF; never cached); 0-SSD PASS.

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>
#include "strata/core/external_wave2_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::core {

inline constexpr std::uint32_t kChunkedPrefillWave32Tile = sota_common::kRx7800XtWaveSize;
inline constexpr std::uint32_t kChunkedPrefillWmmaTile = 64u;
inline constexpr std::uint32_t kChunkedPrefillDefaultBudget = 512u;
inline constexpr std::uint32_t kChunkedPrefillRx7800XtDisplayCapMiB = 15360u;
inline constexpr std::uint32_t kChunkedPrefillRx7800XtSafeHipCapMiB = 14848u;
inline constexpr std::uint32_t kChunkedPrefillDualGpuCapMiB = 28672u;
inline constexpr bool kChunkedPrefillZeroSsdPass = true;

namespace detail {

inline std::uint32_t chunked_prefill_env_u32(const char* name, std::uint32_t fallback) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return fallback;
#else
    if (!name || name[0] == '\0') return fallback;
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    if (*v < '0' || *v > '9') return fallback;
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (errno == ERANGE || end == v) return fallback;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || parsed > static_cast<unsigned long long>((std::numeric_limits<std::uint32_t>::max)())) {
        return fallback;
    }
    return static_cast<std::uint32_t>(parsed);
#endif
}

inline std::uint32_t double_ceil_to_u32_sat(double x) noexcept {
    constexpr std::uint32_t kMaxU32 = (std::numeric_limits<std::uint32_t>::max)();
    if (!std::isfinite(x)) return (std::isnan(x) || x <= 0.0) ? 0u : kMaxU32;
    if (x <= 0.0) return 0u;
    const double c = std::ceil(x);
    return (c >= static_cast<double>(kMaxU32)) ? kMaxU32 : static_cast<std::uint32_t>(c);
}

inline std::uint32_t saturating_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    constexpr std::uint32_t kMaxU32 = (std::numeric_limits<std::uint32_t>::max)();
    return (a > kMaxU32 - b) ? kMaxU32 : (a + b);
}

inline std::uint32_t saturating_sub_u32(std::uint32_t a, std::uint32_t b) noexcept {
    return (a > b) ? (a - b) : 0u;
}

}  // namespace detail

inline bool chunked_prefill_sched_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_CHUNKED_PREFILL_SCHED");
}

inline constexpr std::uint32_t align_token_budget_to_tile(
    std::uint32_t budget,
    std::uint32_t tile = kChunkedPrefillWmmaTile) noexcept {
    if (budget == 0u || tile <= 1u) return budget;
    const std::uint32_t aligned = (budget / tile) * tile;
    return (aligned > 0u) ? aligned : budget;
}

enum class RequestPhase : std::uint8_t {
    WaitingPrefill = 0,
    RunningPrefill = 1,
    RunningDecode = 2,
    Preempted = 3,
    Completed = 4,
    Cancelled = 5,
};

enum class PreemptionMode : std::uint8_t {
    None = 0,
    SwapToHostRam = 1,
    Recompute = 2,
};

struct ChunkedPrefillConfig {
    std::uint32_t token_budget = kChunkedPrefillDefaultBudget;
    std::uint32_t tile_alignment = kChunkedPrefillWmmaTile;
    std::uint32_t min_prefill_chunk = kChunkedPrefillWmmaTile;
    std::uint32_t max_prefill_starvation_steps = 4u;
    std::uint32_t vram_cap_mib = kChunkedPrefillRx7800XtDisplayCapMiB;
    std::uint32_t vram_safety_floor_mib = 512u;
    std::uint32_t vram_throttle_headroom_mib = 1024u;
    double kv_mib_per_token = 0.0625;
    PreemptionMode default_preemption_mode = PreemptionMode::SwapToHostRam;
    bool align_prefill_chunks_to_tile = false;
    std::uint32_t max_active_requests = 128u;

    static ChunkedPrefillConfig rx7800xt_default() noexcept { return ChunkedPrefillConfig{}; }

    static ChunkedPrefillConfig dual_gpu_28gib_default() noexcept {
        ChunkedPrefillConfig cfg;
        cfg.token_budget = 2048u;
        cfg.min_prefill_chunk = 128u;
        cfg.vram_cap_mib = kChunkedPrefillDualGpuCapMiB;
        cfg.vram_safety_floor_mib = 1024u;
        cfg.vram_throttle_headroom_mib = 2048u;
        return cfg;
    }

    static ChunkedPrefillConfig from_env() noexcept {
        ChunkedPrefillConfig cfg = rx7800xt_default();
        const std::uint32_t env_budget = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_BUDGET", cfg.token_budget);
        cfg.token_budget = align_token_budget_to_tile(env_budget, cfg.tile_alignment);
        cfg.vram_cap_mib = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", cfg.vram_cap_mib);
        cfg.vram_safety_floor_mib = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", cfg.vram_safety_floor_mib);
        if (cfg.vram_throttle_headroom_mib < cfg.vram_safety_floor_mib) {
            cfg.vram_throttle_headroom_mib = cfg.vram_safety_floor_mib;
        }
        return cfg;
    }
};

struct RequestSpec {
    std::uint64_t request_id = 0u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t max_new_tokens = 128u;
    std::uint32_t spec_k = 0u;
    std::uint32_t priority = 0u;
    std::uint32_t initial_kv_vram_mib = 0u;
    float prefix_hit_ratio = 0.0f;
    double estimated_h2d_ms = 0.0;
    double estimated_recompute_ms = 0.0;
};

struct RequestState {
    std::uint64_t request_id = 0u;
    std::uint64_t arrival_seq = 0u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t max_new_tokens = 0u;
    std::uint32_t spec_k = 0u;
    std::uint32_t priority = 0u;

    RequestPhase phase = RequestPhase::WaitingPrefill;
    std::uint32_t prefill_done = 0u;
    std::uint32_t decode_done = 0u;
    std::uint32_t effective_prompt_tokens = 0u;
    std::uint32_t starved_steps = 0u;

    std::uint32_t kv_vram_mib = 0u;
    std::uint32_t host_ram_kv_mib = 0u;
    double kv_vram_frac_mib = 0.0;
    std::uint32_t preemption_count = 0u;
    PreemptionMode last_preemption_mode = PreemptionMode::None;
    float prefix_hit_ratio = 0.0f;
    double estimated_h2d_ms = 0.0;
    double estimated_recompute_ms = 0.0;

    std::uint32_t remaining_prefill_tokens() const noexcept {
        return detail::saturating_sub_u32(effective_prompt_tokens, prefill_done);
    }
    std::uint32_t remaining_decode_tokens() const noexcept {
        return detail::saturating_sub_u32(max_new_tokens, decode_done);
    }
    std::uint32_t decode_step_tokens() const noexcept {
        return detail::saturating_add_u32(1u, spec_k);
    }
};

struct ScheduledSlice {
    std::uint64_t request_id = 0u;
    bool is_decode = false;
    std::uint32_t token_offset = 0u;
    std::uint32_t num_tokens = 0u;
    std::uint32_t spec_k = 0u;
    bool finishes_prefill = false;
};

struct PreemptionAction {
    std::uint64_t request_id = 0u;
    PreemptionMode mode = PreemptionMode::SwapToHostRam;
    std::uint32_t reclaimed_vram_mib = 0u;
    bool zero_ssd_pass = kChunkedPrefillZeroSsdPass;
};

struct StepPlan {
    std::uint64_t step_index = 0u;
    std::uint32_t token_budget = 0u;
    std::uint32_t decode_tokens_scheduled = 0u;
    std::uint32_t prefill_tokens_scheduled = 0u;
    std::uint32_t total_tokens_scheduled = 0u;

    std::uint32_t vram_used_mib_before = 0u;
    std::uint32_t vram_headroom_mib_before = 0u;
    std::uint32_t estimated_vram_after_mib = 0u;

    bool vram_throttled = false;
    bool anti_starvation_triggered = false;
    bool decode_stalled = false;

    std::vector<ScheduledSlice> decode_slices;
    std::vector<ScheduledSlice> prefill_slices;
    std::vector<PreemptionAction> preemptions;

    bool empty() const noexcept { return decode_slices.empty() && prefill_slices.empty(); }
};

struct SchedulerStats {
    std::uint64_t total_steps = 0u;
    std::uint64_t total_decode_tokens = 0u;
    std::uint64_t total_prefill_tokens = 0u;
    std::uint64_t total_preemptions = 0u;
    std::uint64_t total_resumes = 0u;
    std::uint64_t total_cancellations = 0u;
    std::uint64_t total_completions = 0u;
    std::uint64_t total_anti_starvation_grants = 0u;
    std::uint64_t total_vram_throttled_steps = 0u;
    std::uint64_t total_ssd_spills = 0u;
};

class ChunkedPrefillScheduler {
public:
    explicit ChunkedPrefillScheduler(ChunkedPrefillConfig cfg = ChunkedPrefillConfig::rx7800xt_default()) noexcept
        : cfg_(sanitize_config(cfg)) {}

    bool add_request(const RequestSpec& spec) {
        if (spec.request_id == 0u) return false;
        auto it = requests_.find(spec.request_id);
        if (it != requests_.end() &&
            it->second.phase != RequestPhase::Completed &&
            it->second.phase != RequestPhase::Cancelled) {
            return false;
        }
        if (non_terminal_count() >= cfg_.max_active_requests) return false;

        RequestState st;
        st.request_id = spec.request_id;
        st.arrival_seq = ++next_arrival_seq_;
        st.prompt_tokens = spec.prompt_tokens;
        st.effective_prompt_tokens = spec.prompt_tokens;
        st.max_new_tokens = spec.max_new_tokens;
        st.spec_k = spec.spec_k;
        st.priority = spec.priority;
        st.kv_vram_mib = spec.initial_kv_vram_mib;
        st.kv_vram_frac_mib = static_cast<double>(spec.initial_kv_vram_mib);
        st.prefix_hit_ratio = sota_common::clamp_finite_f32(spec.prefix_hit_ratio, 0.0f, 1.0f, 0.0f);
        st.estimated_h2d_ms = sota_common::sanitize_finite_f64(spec.estimated_h2d_ms, 0.0);
        st.estimated_recompute_ms = sota_common::sanitize_finite_f64(spec.estimated_recompute_ms, 0.0);

        if (spec.prompt_tokens == 0u) {
            st.phase = (spec.max_new_tokens > 0u) ? RequestPhase::RunningDecode : RequestPhase::Completed;
            if (st.phase == RequestPhase::Completed) ++stats_.total_completions;
        } else {
            st.phase = RequestPhase::WaitingPrefill;
        }

        requests_[spec.request_id] = st;
        return true;
    }

    bool cancel_request(std::uint64_t request_id) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) return false;
        RequestState& st = it->second;
        if (st.phase == RequestPhase::Completed || st.phase == RequestPhase::Cancelled) return false;
        st.phase = RequestPhase::Cancelled;
        st.kv_vram_mib = 0u;
        st.host_ram_kv_mib = 0u;
        st.kv_vram_frac_mib = 0.0;
        ++stats_.total_cancellations;
        return true;
    }

    bool update_request_vram(std::uint64_t request_id, std::uint32_t kv_vram_mib) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) return false;
        it->second.kv_vram_mib = kv_vram_mib;
        it->second.kv_vram_frac_mib = static_cast<double>(kv_vram_mib);
        return true;
    }

    bool update_request_spec_k(std::uint64_t request_id, std::uint32_t spec_k) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) return false;
        it->second.spec_k = spec_k;
        return true;
    }

    void set_token_budget(std::uint32_t budget) noexcept { cfg_.token_budget = budget; }

    StepPlan schedule_step(std::uint32_t current_vram_used_mib) {
        StepPlan plan;
        plan.step_index = ++step_counter_;
        plan.token_budget = cfg_.token_budget;
        plan.vram_used_mib_before = current_vram_used_mib;
        plan.vram_headroom_mib_before = detail::saturating_sub_u32(cfg_.vram_cap_mib, current_vram_used_mib);

        std::uint32_t effective_vram_used = current_vram_used_mib;
        std::uint32_t headroom = plan.vram_headroom_mib_before;

        if (headroom < cfg_.vram_safety_floor_mib) {
            plan.vram_throttled = true;
            preempt_for_headroom(effective_vram_used, headroom, plan);
        }
        if (headroom >= cfg_.vram_throttle_headroom_mib) {
            resume_preempted_requests(effective_vram_used, headroom);
        }

        decode_candidates_.clear();
        prefill_candidates_.clear();

        for (auto& kv : requests_) {
            RequestState& st = kv.second;
            if (st.phase == RequestPhase::RunningDecode && st.remaining_decode_tokens() > 0u) {
                decode_candidates_.push_back(&st);
            } else if ((st.phase == RequestPhase::RunningPrefill || st.phase == RequestPhase::WaitingPrefill) &&
                       st.remaining_prefill_tokens() > 0u) {
                prefill_candidates_.push_back(&st);
            }
        }

        auto by_prio_fcfs = [](const RequestState* a, const RequestState* b) noexcept {
            return (a->priority != b->priority) ? (a->priority > b->priority) : (a->arrival_seq < b->arrival_seq);
        };
        std::sort(decode_candidates_.begin(), decode_candidates_.end(), by_prio_fcfs);
        std::sort(prefill_candidates_.begin(), prefill_candidates_.end(),
                  [&](const RequestState* a, const RequestState* b) noexcept {
                      const bool a_run = (a->phase == RequestPhase::RunningPrefill);
                      const bool b_run = (b->phase == RequestPhase::RunningPrefill);
                      return (a_run != b_run) ? a_run : by_prio_fcfs(a, b);
                  });

        if (cfg_.token_budget == 0u) {
            plan.decode_stalled = !decode_candidates_.empty();
            plan.estimated_vram_after_mib = effective_vram_used;
            if (plan.vram_throttled) ++stats_.total_vram_throttled_steps;
            return plan;
        }

        std::uint32_t remaining_budget = cfg_.token_budget;
        double headroom_above_floor_mib =
            (headroom > cfg_.vram_safety_floor_mib)
                ? static_cast<double>(headroom - cfg_.vram_safety_floor_mib)
                : 0.0;

        std::uint32_t prefill_vram_token_cap = remaining_budget;
        if (headroom < cfg_.vram_throttle_headroom_mib) {
            plan.vram_throttled = true;
            if (headroom <= cfg_.vram_safety_floor_mib) {
                prefill_vram_token_cap = 0u;
            } else {
                const std::uint32_t band =
                    detail::saturating_sub_u32(cfg_.vram_throttle_headroom_mib, cfg_.vram_safety_floor_mib);
                const double ratio = (band > 0u) ? (headroom_above_floor_mib / static_cast<double>(band)) : 0.0;
                const std::uint32_t scaled = static_cast<std::uint32_t>(std::floor(static_cast<double>(remaining_budget) * ratio));
                prefill_vram_token_cap = std::min(remaining_budget, std::max(scaled, std::min(cfg_.min_prefill_chunk, remaining_budget)));
            }
        }

        std::uint32_t prefill_reserve = 0u;
        if (!prefill_candidates_.empty() && prefill_vram_token_cap > 0u && cfg_.max_prefill_starvation_steps > 0u) {
            std::uint32_t max_starved = 0u;
            std::uint32_t starved_rem = 0u;
            for (const RequestState* st : prefill_candidates_) {
                if (st->starved_steps >= cfg_.max_prefill_starvation_steps && st->starved_steps > max_starved) {
                    max_starved = st->starved_steps;
                    starved_rem = st->remaining_prefill_tokens();
                }
            }
            if (max_starved >= cfg_.max_prefill_starvation_steps && starved_rem > 0u) {
                std::uint64_t total_decode_demand = 0u;
                for (const RequestState* st : decode_candidates_) {
                    total_decode_demand = sota_common::saturating_add_u64(
                        total_decode_demand, static_cast<std::uint64_t>(st->decode_step_tokens()));
                }
                const std::uint32_t target_quantum = std::min({cfg_.min_prefill_chunk, prefill_vram_token_cap, starved_rem});
                if (sota_common::saturating_add_u64(total_decode_demand, static_cast<std::uint64_t>(target_quantum)) >
                    static_cast<std::uint64_t>(remaining_budget)) {
                    prefill_reserve = target_quantum;
                    plan.anti_starvation_triggered = (prefill_reserve > 0u);
                    if (plan.anti_starvation_triggered) ++stats_.total_anti_starvation_grants;
                }
            }
        }

        std::uint32_t decode_budget = detail::saturating_sub_u32(remaining_budget, prefill_reserve);
        double est_vram_added_mib = 0.0;

        for (RequestState* st : decode_candidates_) {
            const std::uint32_t req_tokens = st->decode_step_tokens();
            const double req_kv_mib = estimate_kv_mib(req_tokens);
            const std::uint32_t projected_vram = detail::saturating_add_u32(
                effective_vram_used,
                detail::double_ceil_to_u32_sat(est_vram_added_mib + req_kv_mib));

            if (req_tokens <= decode_budget && (req_kv_mib <= 0.0 || projected_vram <= cfg_.vram_cap_mib)) {
                plan.decode_slices.push_back(ScheduledSlice{
                    st->request_id, true,
                    detail::saturating_add_u32(st->effective_prompt_tokens, st->decode_done),
                    req_tokens, st->spec_k, false});
                plan.decode_tokens_scheduled = detail::saturating_add_u32(plan.decode_tokens_scheduled, req_tokens);
                decode_budget -= req_tokens;
                remaining_budget -= req_tokens;
                est_vram_added_mib += req_kv_mib;
                headroom_above_floor_mib = std::max(0.0, headroom_above_floor_mib - req_kv_mib);
            } else {
                plan.decode_stalled = true;
            }
        }

        if (plan.anti_starvation_triggered && prefill_candidates_.size() > 1u) {
            const std::uint32_t thresh = cfg_.max_prefill_starvation_steps;
            std::stable_sort(prefill_candidates_.begin(), prefill_candidates_.end(),
                             [thresh](const RequestState* a, const RequestState* b) noexcept {
                                 const bool a_s = (a->starved_steps >= thresh);
                                 const bool b_s = (b->starved_steps >= thresh);
                                 if (a_s != b_s) return a_s;
                                 return a_s && (a->starved_steps > b->starved_steps);
                             });
        }
        std::uint32_t prefill_budget = std::min(remaining_budget, prefill_vram_token_cap);

        for (RequestState* st : prefill_candidates_) {
            if (prefill_budget == 0u) break;
            const std::uint32_t rem_prompt = st->remaining_prefill_tokens();
            if (rem_prompt == 0u) continue;

            std::uint32_t max_tokens_by_vram = prefill_budget;
            if (cfg_.kv_mib_per_token > 0.0) {
                if (headroom_above_floor_mib <= 0.0) {
                    plan.vram_throttled = true;
                    break;
                }
                const double allowed = std::floor(headroom_above_floor_mib / cfg_.kv_mib_per_token);
                if (allowed < 1.0) {
                    plan.vram_throttled = true;
                    break;
                }
                max_tokens_by_vram = (allowed >= static_cast<double>(prefill_budget))
                                         ? prefill_budget
                                         : static_cast<std::uint32_t>(allowed);
            }

            std::uint32_t chunk = std::min({prefill_budget, rem_prompt, max_tokens_by_vram});
            if (chunk == 0u) continue;
            const bool inline_prefill = gfx1101::ext_wave4::should_inline_prefill(
                rem_prompt, st->prefix_hit_ratio);
            if (!inline_prefill && rem_prompt > chunk && cfg_.tile_alignment > 0u && chunk >= cfg_.tile_alignment) {
                chunk = strata::core::ext_wave2::splitfuse_equal_chunk_tokens(
                    rem_prompt, chunk, cfg_.tile_alignment);
            }

            if (cfg_.align_prefill_chunks_to_tile && cfg_.tile_alignment > 1u && chunk < rem_prompt) {
                const std::uint32_t aligned = (chunk / cfg_.tile_alignment) * cfg_.tile_alignment;
                if (aligned > 0u) {
                    chunk = aligned;
                } else if (!plan.anti_starvation_triggered &&
                           !(cfg_.max_prefill_starvation_steps > 0u &&
                             st->starved_steps >= cfg_.max_prefill_starvation_steps)) {
                    continue;
                }
            }

            const double chunk_kv_mib = estimate_kv_mib(chunk);
            plan.prefill_slices.push_back(ScheduledSlice{
                st->request_id, false, st->prefill_done, chunk, 0u, chunk >= rem_prompt});
            plan.prefill_tokens_scheduled = detail::saturating_add_u32(plan.prefill_tokens_scheduled, chunk);
            prefill_budget -= chunk;
            remaining_budget -= chunk;
            est_vram_added_mib += chunk_kv_mib;
            headroom_above_floor_mib = std::max(0.0, headroom_above_floor_mib - chunk_kv_mib);
        }

        plan.total_tokens_scheduled =
            detail::saturating_add_u32(plan.decode_tokens_scheduled, plan.prefill_tokens_scheduled);
        plan.estimated_vram_after_mib = detail::saturating_add_u32(
            effective_vram_used,
            detail::double_ceil_to_u32_sat(est_vram_added_mib));
        if (plan.vram_throttled) ++stats_.total_vram_throttled_steps;
        return plan;
    }

    void commit_step(
        const StepPlan& plan,
        const std::unordered_map<std::uint64_t, std::uint32_t>* accepted_decode_tokens = nullptr,
        const std::vector<std::uint64_t>* eos_request_ids = nullptr) {
        ++stats_.total_steps;
        stats_.total_decode_tokens += plan.decode_tokens_scheduled;
        stats_.total_prefill_tokens += plan.prefill_tokens_scheduled;

        scheduled_prefill_ids_.clear();

        for (const ScheduledSlice& slice : plan.prefill_slices) {
            auto it = requests_.find(slice.request_id);
            if (it == requests_.end()) continue;
            RequestState& st = it->second;
            if (st.phase == RequestPhase::Cancelled || st.phase == RequestPhase::Completed) continue;
            scheduled_prefill_ids_.push_back(st.request_id);
            st.prefill_done = std::min(st.effective_prompt_tokens,
                                       detail::saturating_add_u32(st.prefill_done, slice.num_tokens));
            st.starved_steps = 0u;
            add_estimated_kv_vram(st, slice.num_tokens);

            if (st.prefill_done >= st.effective_prompt_tokens) {
                if (st.remaining_decode_tokens() > 0u) st.phase = RequestPhase::RunningDecode;
                else complete_request_internal(st);
            } else {
                st.phase = RequestPhase::RunningPrefill;
            }
        }

        for (const ScheduledSlice& slice : plan.decode_slices) {
            auto it = requests_.find(slice.request_id);
            if (it == requests_.end()) continue;
            RequestState& st = it->second;
            if (st.phase == RequestPhase::Cancelled || st.phase == RequestPhase::Completed) continue;

            std::uint32_t accepted = slice.num_tokens;
            if (accepted_decode_tokens != nullptr) {
                auto acc_it = accepted_decode_tokens->find(st.request_id);
                if (acc_it != accepted_decode_tokens->end()) accepted = std::min(slice.num_tokens, acc_it->second);
            }

            st.decode_done = std::min(st.max_new_tokens, detail::saturating_add_u32(st.decode_done, accepted));
            add_estimated_kv_vram(st, accepted);

            const bool hit_eos = (eos_request_ids != nullptr) &&
                (std::find(eos_request_ids->begin(), eos_request_ids->end(), st.request_id) != eos_request_ids->end());
            if (hit_eos || st.decode_done >= st.max_new_tokens) complete_request_internal(st);
        }

        if (!plan.vram_throttled) {
            if (scheduled_prefill_ids_.size() > 8u) {
                std::sort(scheduled_prefill_ids_.begin(), scheduled_prefill_ids_.end());
            }
            for (auto& kv : requests_) {
                RequestState& st = kv.second;
                if ((st.phase == RequestPhase::WaitingPrefill || st.phase == RequestPhase::RunningPrefill) &&
                    st.remaining_prefill_tokens() > 0u) {
                    const bool was_scheduled = (scheduled_prefill_ids_.size() > 8u)
                        ? std::binary_search(scheduled_prefill_ids_.begin(), scheduled_prefill_ids_.end(), st.request_id)
                        : (std::find(scheduled_prefill_ids_.begin(), scheduled_prefill_ids_.end(), st.request_id) != scheduled_prefill_ids_.end());
                    if (!was_scheduled) {
                        st.starved_steps = detail::saturating_add_u32(st.starved_steps, 1u);
                    }
                }
            }
        }
    }

    StepPlan step_and_commit(std::uint32_t current_vram_used_mib) {
        StepPlan plan = schedule_step(current_vram_used_mib);
        commit_step(plan);
        return plan;
    }

    const RequestState* find_request(std::uint64_t request_id) const noexcept {
        auto it = requests_.find(request_id);
        return (it != requests_.end()) ? &it->second : nullptr;
    }

    std::size_t active_decode_count() const noexcept {
        return count_phases([](RequestPhase p) noexcept { return p == RequestPhase::RunningDecode; });
    }

    std::size_t pending_prefill_count() const noexcept {
        return count_phases([](RequestPhase p) noexcept {
            return p == RequestPhase::WaitingPrefill || p == RequestPhase::RunningPrefill;
        });
    }

    std::size_t preempted_count() const noexcept {
        return count_phases([](RequestPhase p) noexcept { return p == RequestPhase::Preempted; });
    }

    std::uint32_t total_tracked_kv_vram_mib() const noexcept {
        std::uint32_t sum = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase != RequestPhase::Completed &&
                kv.second.phase != RequestPhase::Cancelled &&
                kv.second.phase != RequestPhase::Preempted) {
                sum = detail::saturating_add_u32(sum, kv.second.kv_vram_mib);
            }
        }
        return sum;
    }

    const ChunkedPrefillConfig& config() const noexcept { return cfg_; }
    const SchedulerStats& stats() const noexcept { return stats_; }

private:
    template <typename Pred>
    std::size_t count_phases(Pred&& pred) const noexcept {
        std::size_t count = 0u;
        for (const auto& kv : requests_) {
            if (pred(kv.second.phase)) ++count;
        }
        return count;
    }

    static ChunkedPrefillConfig sanitize_config(ChunkedPrefillConfig cfg) noexcept {
        if (cfg.tile_alignment == 0u) cfg.tile_alignment = 1u;
        if (cfg.min_prefill_chunk == 0u) cfg.min_prefill_chunk = 1u;
        if (cfg.vram_safety_floor_mib > cfg.vram_cap_mib) {
            cfg.vram_safety_floor_mib = cfg.vram_cap_mib;
        }
        if (cfg.vram_throttle_headroom_mib < cfg.vram_safety_floor_mib) {
            cfg.vram_throttle_headroom_mib = cfg.vram_safety_floor_mib;
        }
        if (cfg.vram_throttle_headroom_mib > cfg.vram_cap_mib) {
            cfg.vram_throttle_headroom_mib = cfg.vram_cap_mib;
        }
        cfg.kv_mib_per_token = sota_common::sanitize_finite_f64(cfg.kv_mib_per_token, 0.0);
        if (cfg.kv_mib_per_token < 0.0) cfg.kv_mib_per_token = 0.0;
        if (cfg.default_preemption_mode == PreemptionMode::None) {
            cfg.default_preemption_mode = PreemptionMode::SwapToHostRam;
        }
        if (cfg.max_active_requests == 0u) cfg.max_active_requests = 1u;
        return cfg;
    }

    std::size_t non_terminal_count() const noexcept {
        return count_phases([](RequestPhase p) noexcept {
            return p != RequestPhase::Completed && p != RequestPhase::Cancelled;
        });
    }

    double estimate_kv_mib(std::uint32_t num_tokens) const noexcept {
        return static_cast<double>(num_tokens) * cfg_.kv_mib_per_token;
    }

    void add_estimated_kv_vram(RequestState& st, std::uint32_t num_tokens) noexcept {
        if (cfg_.kv_mib_per_token <= 0.0 || num_tokens == 0u) return;
        st.kv_vram_frac_mib += estimate_kv_mib(num_tokens);
        const double rounded = std::floor(st.kv_vram_frac_mib + 1e-9);
        constexpr std::uint32_t kMaxU32 = (std::numeric_limits<std::uint32_t>::max)();
        if (rounded >= static_cast<double>(kMaxU32)) {
            st.kv_vram_mib = kMaxU32;
        } else if (rounded > 0.0) {
            st.kv_vram_mib = static_cast<std::uint32_t>(rounded);
        }
    }

    void complete_request_internal(RequestState& st) noexcept {
        st.phase = RequestPhase::Completed;
        st.kv_vram_mib = 0u;
        st.host_ram_kv_mib = 0u;
        st.kv_vram_frac_mib = 0.0;
        ++stats_.total_completions;
    }

    void preempt_for_headroom(std::uint32_t& effective_vram_used,
                              std::uint32_t& headroom,
                              StepPlan& plan) {
        scratch_ptrs_.clear();
        for (auto& kv : requests_) {
            RequestState& st = kv.second;
            if ((st.phase == RequestPhase::RunningPrefill || st.phase == RequestPhase::RunningDecode) &&
                st.kv_vram_mib > 0u) {
                scratch_ptrs_.push_back(&st);
            }
        }
        std::sort(scratch_ptrs_.begin(), scratch_ptrs_.end(),
                  [](const RequestState* a, const RequestState* b) noexcept {
                      if (a->priority != b->priority) return a->priority < b->priority;
                      const bool a_p = (a->phase == RequestPhase::RunningPrefill);
                      const bool b_p = (b->phase == RequestPhase::RunningPrefill);
                      return (a_p != b_p) ? a_p : (a->arrival_seq > b->arrival_seq);
                  });

        for (RequestState* victim : scratch_ptrs_) {
            if (headroom >= cfg_.vram_safety_floor_mib) break;
            const std::uint32_t reclaimed = victim->kv_vram_mib;
            PreemptionMode mode = cfg_.default_preemption_mode;
            if (victim->estimated_h2d_ms > 0.0 && victim->estimated_recompute_ms > 0.0) {
                mode = gfx1101::ext_wave4::prefer_h2d_over_recompute(
                           victim->estimated_h2d_ms, victim->estimated_recompute_ms)
                           ? PreemptionMode::SwapToHostRam
                           : PreemptionMode::Recompute;
            }
            if (mode == PreemptionMode::SwapToHostRam) {
                victim->host_ram_kv_mib = detail::saturating_add_u32(victim->host_ram_kv_mib, reclaimed);
            } else {
                victim->effective_prompt_tokens = detail::saturating_add_u32(victim->prompt_tokens, victim->decode_done);
                victim->prefill_done = 0u;
                victim->host_ram_kv_mib = 0u;
            }
            victim->kv_vram_mib = 0u;
            victim->kv_vram_frac_mib = 0.0;
            victim->phase = RequestPhase::Preempted;
            victim->last_preemption_mode = mode;
            victim->preemption_count = detail::saturating_add_u32(victim->preemption_count, 1u);

            effective_vram_used = detail::saturating_sub_u32(effective_vram_used, reclaimed);
            headroom = detail::saturating_sub_u32(cfg_.vram_cap_mib, effective_vram_used);

            plan.preemptions.push_back(PreemptionAction{victim->request_id, mode, reclaimed, kChunkedPrefillZeroSsdPass});
            ++stats_.total_preemptions;
        }
    }

    void resume_preempted_requests(std::uint32_t& effective_vram_used, std::uint32_t& headroom) {
        scratch_ptrs_.clear();
        for (auto& kv : requests_) {
            if (kv.second.phase == RequestPhase::Preempted) scratch_ptrs_.push_back(&kv.second);
        }
        if (scratch_ptrs_.empty()) return;
        std::sort(scratch_ptrs_.begin(), scratch_ptrs_.end(),
                  [](const RequestState* a, const RequestState* b) noexcept {
                      return (a->priority != b->priority) ? (a->priority > b->priority)
                                                          : (a->arrival_seq < b->arrival_seq);
                  });

        for (RequestState* st : scratch_ptrs_) {
            if (st->prefill_done >= st->effective_prompt_tokens && st->remaining_decode_tokens() == 0u) {
                complete_request_internal(*st);
                continue;
            }
            const std::uint32_t restore_mib = st->host_ram_kv_mib;
            const std::uint32_t avail_above_floor = detail::saturating_sub_u32(headroom, cfg_.vram_safety_floor_mib);
            if (restore_mib > avail_above_floor) continue;
            st->kv_vram_mib = restore_mib;
            st->kv_vram_frac_mib = static_cast<double>(restore_mib);
            st->host_ram_kv_mib = 0u;
            effective_vram_used = detail::saturating_add_u32(effective_vram_used, restore_mib);
            headroom = detail::saturating_sub_u32(cfg_.vram_cap_mib, effective_vram_used);

            if (st->prefill_done >= st->effective_prompt_tokens) {
                st->phase = RequestPhase::RunningDecode;
            } else {
                st->phase = (st->prefill_done > 0u) ? RequestPhase::RunningPrefill : RequestPhase::WaitingPrefill;
            }
            ++stats_.total_resumes;
        }
    }

    ChunkedPrefillConfig cfg_;
    SchedulerStats stats_{};
    std::uint64_t next_arrival_seq_ = 0u;
    std::uint64_t step_counter_ = 0u;
    std::unordered_map<std::uint64_t, RequestState> requests_;
    std::vector<RequestState*> decode_candidates_;
    std::vector<RequestState*> prefill_candidates_;
    std::vector<RequestState*> scratch_ptrs_;
    std::vector<std::uint64_t> scheduled_prefill_ids_;
};

}  // namespace strata::core
