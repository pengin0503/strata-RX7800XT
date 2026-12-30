// engine/include/strata/media/audio_chunk_planner.hpp
//
// Model- and quantization-independent streaming audio frame/chunk planner.
// Pure C++20 header-only library: no GPU, HIP/ROCm, CUDA or codec dependency.
// Shared by TTS vocoder streaming (Qwen3-TTS / Kokoro-82M / Pocket TTS) and
// synchronized audio-video generation (LTX-2.5 Audio VAE + 48 kHz BWE vocoder).
//
// Provides:
//   * token -> PCM sample chunking with deterministic final flush;
//   * causal crossfade overlap-add weights (linear equal-partition ramps) that
//     sum to exactly 1 at every output sample, with no pre-roll before sample 0;
//   * continuous-time A/V sync anchors for 1D audio RoPE (LTX-2.5:
//     video 3 Hz latent frames = 24 fps / 8; audio ~25 Hz tokens).
//
// Sources: docs/MEDIA_MODEL_SPEC_LTX_2_5.md §3-4 (48 kHz stereo BWE vocoder,
// ~1/25 s per audio token, frame_rate = 24.0 continuous-time A<->V RoPE).
// All math is analytic; GPU NOT RUN.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::media {

struct AudioFormat {
    std::uint32_t sample_rate = 48000;
    std::uint32_t channels = 2;
    std::uint32_t bytes_per_sample = 2;      // 16-bit PCM
    std::uint32_t samples_per_token = 1920;  // 48 kHz / 25 Hz

    bool valid() const noexcept {
        return sample_rate > 0 && channels > 0 && bytes_per_sample > 0 && samples_per_token > 0;
    }
};

struct StreamingConfig {
    std::uint32_t window_samples = 2048;  // vocoder receptive context per chunk
    std::uint32_t crossfade_samples = 512;  // overlap between adjacent chunks
    std::uint32_t tokens_per_chunk = 8;

    bool valid() const noexcept {
        return window_samples >= crossfade_samples && crossfade_samples > 0 &&
               tokens_per_chunk > 0;
    }
};

struct AudioChunk {
    std::uint32_t index = 0;
    std::uint32_t token_begin = 0, token_end = 0;
    std::uint64_t sample_begin = 0;
    std::uint32_t sample_count = 0;
    std::uint32_t emit_samples = 0;  // sample_count + tail crossfade (0 on flush)
    bool flush = false;
};

struct AudioStreamPlan {
    AudioFormat format;
    StreamingConfig stream;
    std::uint32_t total_tokens = 0;
    std::uint64_t total_samples = 0;
    std::uint64_t pcm_bytes = 0;
    std::vector<AudioChunk> chunks;

    bool valid() const noexcept { return format.valid() && stream.valid(); }
};

inline AudioStreamPlan plan_audio_chunks(std::uint32_t total_tokens,
                                         const AudioFormat& format,
                                         const StreamingConfig& cfg) {
    AudioStreamPlan plan;
    plan.format = format;
    plan.stream = cfg;
    plan.total_tokens = total_tokens;
    if (!plan.valid() || total_tokens == 0) return plan;
    plan.total_samples = static_cast<std::uint64_t>(total_tokens) * format.samples_per_token;
    plan.pcm_bytes = plan.total_samples * format.channels * format.bytes_per_sample;
    const std::uint32_t n_chunks =
        (total_tokens + cfg.tokens_per_chunk - 1) / cfg.tokens_per_chunk;
    plan.chunks.reserve(n_chunks);
    for (std::uint32_t i = 0; i < n_chunks; ++i) {
        AudioChunk c;
        c.index = i;
        c.token_begin = i * cfg.tokens_per_chunk;
        c.token_end = std::min(total_tokens, c.token_begin + cfg.tokens_per_chunk);
        c.sample_begin = static_cast<std::uint64_t>(c.token_begin) * format.samples_per_token;
        c.sample_count = (c.token_end - c.token_begin) * format.samples_per_token;
        c.flush = (i + 1 == n_chunks);
        c.emit_samples = c.flush ? c.sample_count : c.sample_count + cfg.crossfade_samples;
        plan.chunks.push_back(c);
    }
    return plan;
}

// Causal crossfade weight of chunk `idx` at output sample `s`.
//   * chunk 0 owns [0, b0) at weight 1 and fades out over [b0, b0 + X).
//   * chunk i > 0 fades in over [ai, ai + X), owns [ai + X, bi) at weight 1,
//     and fades out over [bi, bi + X) unless it is the flush chunk.
//   * adjacent fade-in + fade-out weights are complementary linear ramps, so
//     sum_i chunk_weight(plan, i, s) == 1 for every s in [0, total_samples).
inline double chunk_weight(const AudioStreamPlan& plan, std::size_t idx, std::uint64_t s) {
    if (!plan.valid() || idx >= plan.chunks.size() || s >= plan.total_samples) return 0.0;
    const auto& c = plan.chunks[idx];
    const std::uint64_t a = c.sample_begin;
    const std::uint64_t b = a + c.sample_count;
    const double X = static_cast<double>(plan.stream.crossfade_samples);
    if (idx == 0) {
        if (s < b) return 1.0;
        const double u = (static_cast<double>(s - b)) / X;
        return (u < 1.0) ? (1.0 - u) : 0.0;
    }
    if (s >= a && s < a + plan.stream.crossfade_samples) {
        return (static_cast<double>(s - a)) / X;
    }
    if (s >= a + plan.stream.crossfade_samples && s < b) return 1.0;
    if (!c.flush && s >= b && s < b + plan.stream.crossfade_samples) {
        const double u = (static_cast<double>(s - b)) / X;
        return (u < 1.0) ? (1.0 - u) : 0.0;
    }
    return 0.0;
}

// Continuous-time A/V sync anchor (LTX-2.5: video_fps = 24, temporal_downsample = 8,
// audio_token_hz = 25, 1D RoPE anchored at frame_rate = 24.0).
struct AvSyncAnchor {
    double video_seconds = 0.0;
    double audio_seconds = 0.0;
    double drift_seconds = 0.0;
};

inline AvSyncAnchor av_sync_anchor(std::uint32_t video_frame, std::uint32_t video_fps,
                                   std::uint32_t temporal_downsample,
                                   std::uint32_t audio_token, std::uint32_t audio_token_hz) {
    AvSyncAnchor a;
    if (video_fps == 0 || audio_token_hz == 0 || temporal_downsample == 0) {
        a.video_seconds = a.audio_seconds = a.drift_seconds =
            std::numeric_limits<double>::quiet_NaN();
        return a;
    }
    a.video_seconds = static_cast<double>(video_frame) * temporal_downsample /
                      static_cast<double>(video_fps);
    a.audio_seconds = static_cast<double>(audio_token) / static_cast<double>(audio_token_hz);
    a.drift_seconds = a.video_seconds - a.audio_seconds;
    return a;
}

inline std::uint32_t audio_token_for_video_frame(std::uint32_t video_frame,
                                                 std::uint32_t video_fps,
                                                 std::uint32_t audio_token_hz) {
    if (video_fps == 0 || audio_token_hz == 0) return 0;
    const double t = static_cast<double>(video_frame) / static_cast<double>(video_fps);
    return static_cast<std::uint32_t>(std::llround(t * audio_token_hz));
}

}  // namespace strata::media
