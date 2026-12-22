#pragma once
// engine/include/strata/core/overlap_async_scheduler.hpp
// SGLang v0.5+ zero-overhead overlap CPU/GPU pipeline scheduler (double-buffered SPSC ring).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sota_common_primitives.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr std::size_t kOverlapNumSlots = 2u;
inline constexpr std::int32_t kFutureTokenPlaceholder = -1;
inline constexpr std::int32_t kDefaultOverlapEosTokenId = 2;

inline bool overlap_scheduler_enabled() noexcept {
    return sota_common::env_flag_enabled("STRATA_OVERLAP_SCHEDULER");
}

enum class OverlapSlotState : std::uint8_t {
    Empty = 0,
    CpuPreparing = 1,
    ReadyForGpu = 2,
    GpuRunning = 3,
    AwaitingResolve = 4,
};

inline constexpr const char* overlap_slot_state_name(OverlapSlotState state) noexcept {
    switch (state) {
        case OverlapSlotState::Empty:           return "Empty";
        case OverlapSlotState::CpuPreparing:    return "CpuPreparing";
        case OverlapSlotState::ReadyForGpu:     return "ReadyForGpu";
        case OverlapSlotState::GpuRunning:      return "GpuRunning";
        case OverlapSlotState::AwaitingResolve: return "AwaitingResolve";
    }
    return "Unknown";
}

enum class OverlapStatus : std::uint8_t {
    Ok = 0,
    EmptyBatch = 1,
    NoFreeSlot = 2,
    InvalidState = 3,
    UnknownStep = 4,
    GpuBusy = 5,
    UnresolvedPlaceholders = 6,
    AlreadyCompleted = 7,
    TokenCountMismatch = 8,
    BatchCancelledByEos = 9,
};

struct OverlapBatchEntry {
    std::uint64_t request_id = 0u;
    std::int32_t input_token_id = 0;
    std::uint32_t position = 0u;
    std::int32_t eos_token_id = kDefaultOverlapEosTokenId;
    std::vector<std::int32_t> stop_token_ids{};
    bool is_speculative_placeholder = false;
    bool cancelled_by_eos = false;

    bool is_stop_token(std::int32_t token_id,
                       const std::vector<std::int32_t>& global_stop_tokens = {}) const noexcept {
        return token_id == eos_token_id ||
               std::find(stop_token_ids.begin(), stop_token_ids.end(), token_id) != stop_token_ids.end() ||
               std::find(global_stop_tokens.begin(), global_stop_tokens.end(), token_id) != global_stop_tokens.end();
    }
};

struct OverlapSampledToken {
    std::uint64_t request_id = 0u;
    std::int32_t token_id = 0;
};

struct OverlapStepSlot {
    std::size_t slot_index = 0u;
    std::uint64_t step_id = 0u;
    std::uint64_t depends_on_step_id = 0u;
    bool has_dependency = false;
    bool overlapped_with_gpu = false;
    OverlapSlotState state = OverlapSlotState::Empty;
    std::vector<OverlapBatchEntry> entries{};
    std::size_t unresolved_placeholder_count = 0u;
    bool cancelled = false;
    double cpu_prep_us = 0.0;
    double gpu_exec_us = 0.0;
    double resolve_us = 0.0;

    std::size_t batch_size() const noexcept { return entries.size(); }
    bool has_unresolved_placeholders() const noexcept { return unresolved_placeholder_count > 0u; }

    void reset(std::size_t idx) noexcept {
        slot_index = idx;
        step_id = 0u;
        depends_on_step_id = 0u;
        has_dependency = false;
        overlapped_with_gpu = false;
        state = OverlapSlotState::Empty;
        entries.clear();
        unresolved_placeholder_count = 0u;
        cancelled = false;
        cpu_prep_us = 0.0;
        gpu_exec_us = 0.0;
        resolve_us = 0.0;
    }
};

struct OverlapResolveResult {
    OverlapStatus status = OverlapStatus::Ok;
    std::uint64_t completed_step_id = 0u;
    std::uint64_t resolved_next_step_id = 0u;
    bool had_speculative_next_batch = false;
    std::size_t placeholders_patched = 0u;
    std::size_t eos_cancelled_count = 0u;
    std::size_t surviving_next_batch_size = 0u;
    bool next_batch_fully_cancelled = false;
    std::vector<std::uint64_t> cancelled_request_ids{};
};

struct OverlapPipelineTelemetry {
    double cpu_prep_us = 0.0;
    double gpu_exec_us = 0.0;
    double exposed_cpu_stall_us = 0.0;
    double hidden_cpu_us = 0.0;
    double resolve_us = 0.0;
    std::uint64_t steps_completed = 0u;
    std::uint64_t overlapped_steps = 0u;
    std::uint64_t placeholders_patched_total = 0u;
    std::uint64_t eos_cancelled_entries_total = 0u;
    std::uint64_t eos_cancelled_batches_total = 0u;
    std::uint64_t invalid_timing_samples_guarded = 0u;

    static double sanitize_timing_us(double us, std::uint64_t* guarded_counter = nullptr) noexcept {
        if (!std::isfinite(us) || us < 0.0) {
            if (guarded_counter != nullptr) ++(*guarded_counter);
            return 0.0;
        }
        return us;
    }

    static void accumulate_finite_us(double& acc, double delta) noexcept {
        const double next = acc + delta;
        if (std::isfinite(next)) acc = next;
    }

    void record_step(double step_cpu_prep_us,
                     double step_gpu_exec_us,
                     bool was_overlapped = true) noexcept {
        const double c = sanitize_timing_us(step_cpu_prep_us, &invalid_timing_samples_guarded);
        const double g = sanitize_timing_us(step_gpu_exec_us, &invalid_timing_samples_guarded);
        accumulate_finite_us(cpu_prep_us, c);
        accumulate_finite_us(gpu_exec_us, g);
        accumulate_finite_us(exposed_cpu_stall_us, (std::max)(0.0, c - g));
        accumulate_finite_us(hidden_cpu_us, (std::min)(c, g));
        ++steps_completed;
        if (was_overlapped) ++overlapped_steps;
    }

    double overlap_efficiency() const noexcept {
        if (!std::isfinite(cpu_prep_us) || cpu_prep_us <= 0.0) return 0.0;
        if (!std::isfinite(exposed_cpu_stall_us)) return 0.0;
        if (exposed_cpu_stall_us < 0.0) return 1.0;
        const double eff = 1.0 - (exposed_cpu_stall_us / cpu_prep_us);
        return std::isfinite(eff) ? std::clamp(eff, 0.0, 1.0) : 0.0;
    }

    void reset() noexcept { *this = OverlapPipelineTelemetry{}; }
};

struct OverlapSchedulerConfig {
    std::int32_t default_eos_token_id = kDefaultOverlapEosTokenId;
    std::vector<std::int32_t> global_stop_token_ids{};
};

class OverlapAsyncScheduler {
public:
    static constexpr std::size_t kNumSlots = kOverlapNumSlots;

    explicit OverlapAsyncScheduler(OverlapSchedulerConfig config = {})
        : config_(std::move(config)) {
        for (std::size_t i = 0u; i < kNumSlots; ++i) slots_[i].reset(i);
    }

    OverlapStatus begin_cpu_prepare(std::uint64_t step_id,
                                    std::vector<OverlapBatchEntry> entries,
                                    std::uint64_t depends_on_step_id = 0u,
                                    bool has_dependency = false) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        if (entries.empty()) return OverlapStatus::EmptyBatch;
        if (find_slot_by_step_locked(step_id) != kInvalidSlot) return OverlapStatus::InvalidState;

        const std::size_t free_idx = pick_empty_slot_locked(step_id);
        if (free_idx == kInvalidSlot) return OverlapStatus::NoFreeSlot;

        const bool gpu_busy_now = (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot);
        auto& slot = slots_[free_idx];
        slot.reset(free_idx);
        slot.step_id = step_id;
        slot.depends_on_step_id = depends_on_step_id;
        slot.has_dependency = has_dependency;
        slot.overlapped_with_gpu = gpu_busy_now;
        slot.state = OverlapSlotState::CpuPreparing;

        std::size_t placeholders = 0u;
        for (auto& entry : entries) {
            entry.cancelled_by_eos = false;
            if (config_.default_eos_token_id != kDefaultOverlapEosTokenId &&
                entry.eos_token_id == kDefaultOverlapEosTokenId) {
                entry.eos_token_id = config_.default_eos_token_id;
            }
            entry.is_speculative_placeholder = (entry.input_token_id == kFutureTokenPlaceholder);
            if (entry.is_speculative_placeholder) ++placeholders;
        }
        slot.entries = std::move(entries);
        slot.unresolved_placeholder_count = placeholders;
        return OverlapStatus::Ok;
    }

    OverlapStatus finish_cpu_prepare(std::uint64_t step_id, double cpu_prep_us) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) return OverlapStatus::UnknownStep;

        auto& slot = slots_[idx];
        if (slot.state != OverlapSlotState::CpuPreparing) return OverlapStatus::InvalidState;

        slot.cpu_prep_us = OverlapPipelineTelemetry::sanitize_timing_us(
            cpu_prep_us, &telemetry_.invalid_timing_samples_guarded);
        if (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot) {
            slot.overlapped_with_gpu = true;
        }
        if (slot.cancelled || slot.entries.empty()) {
            slot.reset(idx);
            return OverlapStatus::BatchCancelledByEos;
        }
        slot.state = OverlapSlotState::ReadyForGpu;
        return OverlapStatus::Ok;
    }

    OverlapStatus prepare_cpu_step(std::uint64_t step_id,
                                   std::vector<OverlapBatchEntry> entries,
                                   double cpu_prep_us,
                                   std::uint64_t depends_on_step_id = 0u,
                                   bool has_dependency = false) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const OverlapStatus st = begin_cpu_prepare(step_id, std::move(entries), depends_on_step_id, has_dependency);
        return (st != OverlapStatus::Ok) ? st : finish_cpu_prepare(step_id, cpu_prep_us);
    }

    OverlapStatus launch_gpu_step(std::uint64_t step_id) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        if (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot) return OverlapStatus::GpuBusy;

        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) return OverlapStatus::UnknownStep;

        auto& slot = slots_[idx];
        if (slot.state != OverlapSlotState::ReadyForGpu) return OverlapStatus::InvalidState;
        if (slot.cancelled || slot.entries.empty()) return OverlapStatus::EmptyBatch;
        if (slot.has_unresolved_placeholders()) return OverlapStatus::UnresolvedPlaceholders;

        slot.state = OverlapSlotState::GpuRunning;
        return OverlapStatus::Ok;
    }

    OverlapStatus complete_gpu_step(std::uint64_t step_id, double gpu_exec_us) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) {
            return (has_completed_any_step_ && step_id == last_completed_step_id_)
                       ? OverlapStatus::AlreadyCompleted
                       : OverlapStatus::UnknownStep;
        }

        auto& slot = slots_[idx];
        if (slot.state == OverlapSlotState::AwaitingResolve) return OverlapStatus::AlreadyCompleted;
        if (slot.state != OverlapSlotState::GpuRunning) return OverlapStatus::InvalidState;

        const double clean_gpu_us = OverlapPipelineTelemetry::sanitize_timing_us(
            gpu_exec_us, &telemetry_.invalid_timing_samples_guarded);
        slot.gpu_exec_us = clean_gpu_us;
        slot.state = OverlapSlotState::AwaitingResolve;
        step_gate_.advance();
        telemetry_.record_step(slot.cpu_prep_us, clean_gpu_us, slot.overlapped_with_gpu);
        return OverlapStatus::Ok;
    }

    OverlapResolveResult resolve_future_tokens(std::uint64_t completed_step,
                                               const std::vector<std::int32_t>& sampled_tokens,
                                               double resolve_us = 0.0) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        OverlapResolveResult result{};
        result.completed_step_id = completed_step;

        const std::size_t comp_idx = validate_resolve_slot_locked(completed_step, result);
        if (comp_idx == kInvalidSlot) return result;

        auto& comp_slot = slots_[comp_idx];
        if (sampled_tokens.size() != comp_slot.entries.size()) {
            result.status = OverlapStatus::TokenCountMismatch;
            return result;
        }
        for (std::int32_t tok : sampled_tokens) {
            if (tok == kFutureTokenPlaceholder) {
                result.status = OverlapStatus::UnresolvedPlaceholders;
                return result;
            }
        }

        std::unordered_map<std::uint64_t, std::int32_t> token_by_req;
        token_by_req.reserve(comp_slot.entries.size() * 2u + 1u);
        for (std::size_t i = 0u; i < comp_slot.entries.size(); ++i) {
            if (!token_by_req.emplace(comp_slot.entries[i].request_id, sampled_tokens[i]).second) {
                result.status = OverlapStatus::InvalidState;
                return result;
            }
        }
        return finish_resolve_locked(comp_idx, completed_step, token_by_req, resolve_us, result);
    }

    OverlapResolveResult resolve_future_tokens(std::uint64_t completed_step,
                                               const std::vector<OverlapSampledToken>& sampled_tokens,
                                               double resolve_us = 0.0) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        OverlapResolveResult result{};
        result.completed_step_id = completed_step;

        const std::size_t comp_idx = validate_resolve_slot_locked(completed_step, result);
        if (comp_idx == kInvalidSlot) return result;

        if (sampled_tokens.empty()) {
            result.status = OverlapStatus::TokenCountMismatch;
            return result;
        }
        for (const auto& st : sampled_tokens) {
            if (st.token_id == kFutureTokenPlaceholder) {
                result.status = OverlapStatus::UnresolvedPlaceholders;
                return result;
            }
        }

        std::unordered_map<std::uint64_t, std::int32_t> token_by_req;
        token_by_req.reserve(sampled_tokens.size() * 2u + 1u);
        for (const auto& st : sampled_tokens) {
            if (!token_by_req.emplace(st.request_id, st.token_id).second) {
                result.status = OverlapStatus::InvalidState;
                return result;
            }
        }
        return finish_resolve_locked(comp_idx, completed_step, token_by_req, resolve_us, result);
    }

    OverlapSlotState slot_state(std::size_t slot_index) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return (slot_index < kNumSlots) ? slots_[slot_index].state : OverlapSlotState::Empty;
    }

    bool get_slot_snapshot(std::size_t slot_index, OverlapStepSlot& out) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        if (slot_index >= kNumSlots) return false;
        out = slots_[slot_index];
        return true;
    }

    bool get_step_snapshot(std::uint64_t step_id, OverlapStepSlot& out) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) return false;
        out = slots_[idx];
        return true;
    }

    OverlapPipelineTelemetry telemetry() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return telemetry_;
    }

    bool has_running_gpu_step() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot;
    }

    std::size_t free_slot_count() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        std::size_t count = 0u;
        for (const auto& s : slots_) {
            if (s.state == OverlapSlotState::Empty) ++count;
        }
        return count;
    }

    void reset(bool reset_telemetry = true) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        for (std::size_t i = 0u; i < kNumSlots; ++i) slots_[i].reset(i);
        has_completed_any_step_ = false;
        last_completed_step_id_ = 0u;
        step_gate_ = {};
        if (reset_telemetry) telemetry_.reset();
    }

    // Wave s11p76: Dual-event ping-pong input slot gate (default ON).
    [[nodiscard]] ::strata::gfx1101::ext_wave5::DualEventStepGate dual_event_step_gate() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return step_gate_;
    }

    [[nodiscard]] static constexpr bool can_enqueue_continuing_step(
        bool decision_ready_signaled,
        bool any_block_done) noexcept {
        return ::strata::gfx1101::ext_wave5::DualEventStepGate{}.can_enqueue_continuing_immediately(
            decision_ready_signaled, any_block_done);
    }

private:
    static constexpr std::size_t kInvalidSlot = (std::numeric_limits<std::size_t>::max)();

    std::size_t find_slot_by_step_locked(std::uint64_t step_id) const noexcept {
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state != OverlapSlotState::Empty && slots_[i].step_id == step_id) return i;
        }
        return kInvalidSlot;
    }

    std::size_t find_slot_by_state_locked(OverlapSlotState state) const noexcept {
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state == state) return i;
        }
        return kInvalidSlot;
    }

    std::size_t pick_empty_slot_locked(std::uint64_t step_id) const noexcept {
        const std::size_t preferred = static_cast<std::size_t>(step_id % kNumSlots);
        if (slots_[preferred].state == OverlapSlotState::Empty) return preferred;
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state == OverlapSlotState::Empty) return i;
        }
        return kInvalidSlot;
    }

    std::size_t validate_resolve_slot_locked(std::uint64_t completed_step,
                                             OverlapResolveResult& result) const noexcept {
        const std::size_t comp_idx = find_slot_by_step_locked(completed_step);
        if (comp_idx == kInvalidSlot) {
            result.status = (has_completed_any_step_ && completed_step == last_completed_step_id_)
                                ? OverlapStatus::AlreadyCompleted
                                : OverlapStatus::UnknownStep;
            return kInvalidSlot;
        }
        if (slots_[comp_idx].state != OverlapSlotState::AwaitingResolve) {
            result.status = OverlapStatus::InvalidState;
            return kInvalidSlot;
        }
        return comp_idx;
    }

    OverlapResolveResult finish_resolve_locked(
        std::size_t comp_idx,
        std::uint64_t completed_step,
        const std::unordered_map<std::uint64_t, std::int32_t>& token_by_req,
        double resolve_us,
        OverlapResolveResult& result) {
        resolve_speculative_partner_locked(comp_idx, completed_step, token_by_req, result);
        OverlapPipelineTelemetry::accumulate_finite_us(
            telemetry_.resolve_us,
            OverlapPipelineTelemetry::sanitize_timing_us(
                resolve_us, &telemetry_.invalid_timing_samples_guarded));
        last_completed_step_id_ = completed_step;
        has_completed_any_step_ = true;
        slots_[comp_idx].reset(comp_idx);
        return result;
    }

    void resolve_speculative_partner_locked(
        std::size_t comp_idx,
        std::uint64_t completed_step,
        const std::unordered_map<std::uint64_t, std::int32_t>& token_by_req,
        OverlapResolveResult& result) {
        const std::size_t partner_idx = (comp_idx + 1u) % kNumSlots;
        auto& next_slot = slots_[partner_idx];

        const bool partner_active =
            (next_slot.state == OverlapSlotState::ReadyForGpu ||
             next_slot.state == OverlapSlotState::CpuPreparing);
        const bool partner_depends =
            partner_active &&
            (next_slot.has_dependency
                 ? (next_slot.depends_on_step_id == completed_step)
                 : next_slot.has_unresolved_placeholders());
        if (!partner_depends) return;

        result.cancelled_request_ids.reserve(next_slot.entries.size());
        result.had_speculative_next_batch = true;
        result.resolved_next_step_id = next_slot.step_id;

        std::size_t write_pos = 0u;
        std::size_t remaining_placeholders = 0u;
        for (std::size_t i = 0u; i < next_slot.entries.size(); ++i) {
            auto& entry = next_slot.entries[i];
            const auto it = token_by_req.find(entry.request_id);
            if (it != token_by_req.end()) {
                const std::int32_t sampled = it->second;
                if (entry.input_token_id == kFutureTokenPlaceholder) {
                    entry.input_token_id = sampled;
                    entry.is_speculative_placeholder = false;
                    ++result.placeholders_patched;
                }
                if (entry.is_stop_token(sampled, config_.global_stop_token_ids)) {
                    entry.cancelled_by_eos = true;
                    ++result.eos_cancelled_count;
                    result.cancelled_request_ids.push_back(entry.request_id);
                    continue;
                }
            } else if (entry.input_token_id == kFutureTokenPlaceholder) {
                ++remaining_placeholders;
            }
            if (write_pos != i) next_slot.entries[write_pos] = std::move(entry);
            ++write_pos;
        }
        next_slot.entries.resize(write_pos);
        next_slot.unresolved_placeholder_count = remaining_placeholders;
        result.surviving_next_batch_size = next_slot.entries.size();

        telemetry_.placeholders_patched_total += result.placeholders_patched;
        telemetry_.eos_cancelled_entries_total += result.eos_cancelled_count;

        if (next_slot.entries.empty()) {
            result.next_batch_fully_cancelled = true;
            ++telemetry_.eos_cancelled_batches_total;
            if (next_slot.state == OverlapSlotState::CpuPreparing) {
                next_slot.cancelled = true;
            } else {
                next_slot.reset(partner_idx);
            }
        }
    }

    OverlapSchedulerConfig config_{};
    mutable std::recursive_mutex mu_{};
    std::array<OverlapStepSlot, kNumSlots> slots_{};
    OverlapPipelineTelemetry telemetry_{};
    bool has_completed_any_step_ = false;
    std::uint64_t last_completed_step_id_ = 0u;
    ::strata::gfx1101::ext_wave5::DualEventStepGate step_gate_{};
};

}  // namespace strata::core
