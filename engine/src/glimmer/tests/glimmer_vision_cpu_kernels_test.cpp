// Hardware-free C++23 unit test for Glimmer Linux CPU vision primitives & cancellation contract.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "glimmer_vision_cpu_linux.hpp"
#include "glimmer_vision_pipeline.hpp"

int main() {
    using namespace strata::glimmer;
    namespace vc = strata::glimmer::vision_cpu_linux;
    namespace vp = strata::glimmer::vision_pipeline;

    for (int n : {1, 7, 8, 9, 15, 16, 128, 257}) {
        std::vector<float> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
        double ref = 0.0;
        for (int i = 0; i < n; ++i) {
            a[static_cast<size_t>(i)] = static_cast<float>((i % 13) - 6) * 0.25f;
            b[static_cast<size_t>(i)] = static_cast<float>((i % 11) - 5) * 0.5f;
            ref += static_cast<double>(a[static_cast<size_t>(i)]) * static_cast<double>(b[static_cast<size_t>(i)]);
        }
        const float got = vc::dot_row_f32(a.data(), b.data(), n);
        assert(std::fabs(static_cast<double>(got) - ref) < 1e-4);
    }

    vc::rms_norm_inplace_no_weight(nullptr, 0);
    std::vector<float> v = {3.0f, 4.0f, -3.0f, -4.0f};
    vc::rms_norm_inplace_no_weight(v.data(), static_cast<int>(v.size()));
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    assert(std::fabs(std::sqrt(sq / static_cast<double>(v.size())) - 1.0) < 1e-4);

    std::vector<float> out;
    assert(!vc::spatial_merge_2x2(v.data(), 3, 2, 1, out));
    std::vector<float> grid = {1.0f, 2.0f, 3.0f, 4.0f};
    assert(vc::spatial_merge_2x2(grid.data(), 2, 2, 1, out));
    assert(out.size() == 4 && out[0] == 1.0f && out[1] == 2.0f && out[2] == 3.0f && out[3] == 4.0f);

    vp::SyntheticCpuVisionBackend backend;
    vp::PreprocessedImage img;
    vision::PerceptionConfig cfg{};
    cfg.use_ij_pos_encoding = true;
    strata::core::VisionOut vout;
    vp::VisionDispatchStats stats{};
    std::string err;
    const bool ok = backend.encode_and_project(img, cfg, vout, stats, &err, []() { return true; });
    assert(!ok);
    assert(err == "cancelled");
    assert(stats.images_encoded == 0);

    return 0;
}
