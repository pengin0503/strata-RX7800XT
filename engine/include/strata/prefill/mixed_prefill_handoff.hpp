#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::prefill {

enum class MixedPrefillStage { local, producer, consumer, invalid };

// Initial two-loop implementation: the first stage owns the PLE layer
// (1); there is exactly one remote boundary and no local pipeline.
constexpr MixedPrefillStage mixed_prefill_stage(int64_t lb, int64_t le, int64_t layers,
                                                 bool input, bool output, bool local_next) {
    if (!input && !output) return MixedPrefillStage::local;
    if (layers != 40 || local_next || input == output) return MixedPrefillStage::invalid;
    if (output && lb == 0 && le >= 2 && le < layers) return MixedPrefillStage::producer;
    if (input && lb >= 2 && lb < layers && le == layers) return MixedPrefillStage::consumer;
    return MixedPrefillStage::invalid;
}

// Swift prompt slots hold the four FP32 streams, with neither the pending
// decode write nor any draft metadata. Bounds precede offset multiplication.
constexpr size_t kMixedPrefillRowBytes = 4 * 2048 * sizeof(float);
constexpr bool mixed_prefill_span(int64_t offset, int64_t rows, int64_t capacity) {
    return offset >= 0 && rows > 0 && capacity > 0 && offset <= capacity &&
           rows <= capacity - offset &&
           static_cast<uint64_t>(capacity) <= std::numeric_limits<std::ptrdiff_t>::max() / kMixedPrefillRowBytes;
}

constexpr bool mixed_prefill_ahead_enabled(const char* value) {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// Same plan as the future consumer iteration; don't shorten a read-ahead
// and risk an argument/session mismatch. Check the segment before adding
// offsets or calling into the plan, and never cross its end.
template<class ChunkLength>
constexpr int64_t mixed_prefill_next_rows(int64_t offset, int64_t rows, int64_t total,
                                          int64_t capacity, int64_t stream_floor, int64_t fused_tail,
                                          ChunkLength&& chunk_length_at) {
    if (offset < 0 || offset >= total || rows <= 0 || rows >= total - offset) return 0;
    const int64_t next = offset + rows;
    const int64_t n = chunk_length_at(next);
    if (n > total - next || !mixed_prefill_span(0, n, capacity) ||
        (n < stream_floor && n > fused_tail)) return 0;
    return n;
}

}  // namespace strata::prefill
