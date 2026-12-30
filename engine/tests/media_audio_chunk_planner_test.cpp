// engine/tests/media_audio_chunk_planner_test.cpp
//
// Standalone C++20/23 offline unit tests for the generic audio/AV chunk planner
// (engine/include/strata/media/audio_chunk_planner.hpp).
//
// Build (no GPU, no HIP/ROCm, no CMake):
//   g++ -std=c++23 -O2 -Wall -Wextra -Werror -Iengine/include
//       engine/tests/media_audio_chunk_planner_test.cpp -o /tmp/media_audio_chunk_planner_test
//   /tmp/media_audio_chunk_planner_test

#include "strata/media/audio_chunk_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_config_validation() {
    using namespace strata::media;
    CHECK(AudioFormat{}.valid());
    CHECK((!AudioFormat{0, 2, 2, 1920}.valid()));
    CHECK((!AudioFormat{48000, 0, 2, 1920}.valid()));
    CHECK((!AudioFormat{48000, 2, 2, 0}.valid()));
    CHECK(StreamingConfig{}.valid());
    CHECK((!StreamingConfig{2048, 512, 0}.valid()));
    CHECK((!StreamingConfig{256, 512, 8}.valid()));    // crossfade > window
    CHECK((!StreamingConfig{2048, 0, 8}.valid()));
}

void test_chunks_and_flush() {
    using namespace strata::media;
    const AudioFormat fmt{};          // 48 kHz stereo 16-bit, 1920 samples/token
    const StreamingConfig cfg{};      // W=2048, crossfade=512, 8 tokens/chunk
    const auto plan = plan_audio_chunks(25, fmt, cfg);
    CHECK(plan.valid() && plan.total_tokens == 25);
    CHECK(plan.total_samples == 25ULL * 1920ULL);
    CHECK(plan.pcm_bytes == plan.total_samples * 2 * 2);
    CHECK(plan.chunks.size() == 4);

    std::uint32_t tok = 0;
    std::uint64_t sample = 0;
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        const auto& c = plan.chunks[i];
        CHECK(c.index == i);
        CHECK(c.token_begin == tok);
        CHECK(c.sample_begin == sample);
        CHECK(c.sample_count == (c.token_end - c.token_begin) * fmt.samples_per_token);
        CHECK(c.flush == (i + 1 == plan.chunks.size()));
        CHECK(c.emit_samples == c.sample_count + (c.flush ? 0u : cfg.crossfade_samples));
        if (i > 0) {
            CHECK(plan.chunks[i - 1].token_end == c.token_begin);
            CHECK(plan.chunks[i - 1].sample_begin + plan.chunks[i - 1].emit_samples == c.sample_begin + cfg.crossfade_samples);
        }
        tok = c.token_end;
        sample += c.sample_count;
    }
    CHECK(tok == 25 && sample == plan.total_samples);

    // One-token stream still has a flush chunk.
    const auto one = plan_audio_chunks(1, fmt, cfg);
    CHECK(one.chunks.size() == 1 && one.chunks[0].flush);
    CHECK(one.chunks[0].emit_samples == one.total_samples);

    // Invalid input / zero tokens produce an empty plan.
    CHECK(plan_audio_chunks(0, fmt, cfg).chunks.empty());
    CHECK(!plan_audio_chunks(8, AudioFormat{}, StreamingConfig{256, 512, 8}).valid());
}

void test_crossfade_partition_of_unity() {
    using namespace strata::media;
    const AudioFormat fmt{};
    const StreamingConfig cfg{};
    const auto plan = plan_audio_chunks(25, fmt, cfg);
    CHECK(plan.valid());

    // Exact partition of unity at every output sample (boundary and interior).
    for (std::uint64_t s = 0; s < plan.total_samples; s += 13) {
        double sum = 0.0;
        for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
            const double w = chunk_weight(plan, i, s);
            CHECK(w >= -1e-12 && w <= 1.0 + 1e-12);
            sum += w;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-9);
    }
    // Check exact crossfade boundaries around chunk 1 start (8 tokens * 1920).
    const std::uint64_t b0 = 8ULL * 1920ULL;
    CHECK(chunk_weight(plan, 0, b0) == 1.0);
    CHECK(chunk_weight(plan, 1, b0) == 0.0);
    CHECK(std::fabs(chunk_weight(plan, 0, b0 + 256) - 0.5) < 1e-12);
    CHECK(std::fabs(chunk_weight(plan, 1, b0 + 256) - 0.5) < 1e-12);
    CHECK(chunk_weight(plan, 0, b0 + 512) == 0.0);
    CHECK(chunk_weight(plan, 1, b0 + 512) == 1.0);
    CHECK(chunk_weight(plan, plan.chunks.size(), 0) == 0.0);
    CHECK(chunk_weight(plan, 0, plan.total_samples) == 0.0);
}

void test_av_sync_anchor() {
    using namespace strata::media;
    // LTX-2.5: video 24 fps / temporal 8 = 3 Hz latent frames; audio ~25 Hz.
    const auto a = av_sync_anchor(1, 24, 8, 8, 25);
    CHECK(std::fabs(a.video_seconds - 1.0 / 3.0) < 1e-12);
    CHECK(std::fabs(a.audio_seconds - 8.0 / 25.0) < 1e-12);
    CHECK(std::fabs(a.drift_seconds - (1.0 / 3.0 - 8.0 / 25.0)) < 1e-12);
    const auto b = av_sync_anchor(3, 24, 8, 25, 25);
    CHECK(std::fabs(b.video_seconds - 1.0) < 1e-12 && std::fabs(b.drift_seconds) < 1e-12);
    CHECK(audio_token_for_video_frame(24, 24, 25) == 25);
    CHECK(audio_token_for_video_frame(12, 24, 25) == 13);  // round(12.5) = 13
    CHECK(std::isnan(av_sync_anchor(1, 0, 8, 8, 25).video_seconds));
    CHECK(audio_token_for_video_frame(1, 0, 25) == 0);
}

}  // namespace

int main() {
    test_config_validation();
    test_chunks_and_flush();
    test_crossfade_partition_of_unity();
    test_av_sync_anchor();
    std::cout << "MEDIA_AUDIO_CHUNK_PLANNER_TEST PASS (" << g_checks << " checks)\n";
    return 0;
}
