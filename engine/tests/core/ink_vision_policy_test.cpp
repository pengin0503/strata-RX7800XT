// engine/tests/core/ink_vision_policy_test.cpp - the picture-reader rule of Inkling-2-Mini (ink_vision_policy.h) on every backend and card size
// MIT License - Copyright (c) 2026 Strata contributors
#include "../../src/inkling2/ink_vision_policy.h"

#include <cstdio>
#include <string>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

int main() {
#if !defined(_WIN32)
    unsetenv("STRATA_INK_ELASTIC_VISION");
#endif
    // NVIDIA and AMD: CPU reader under 23.5 GiB, the card's from there; asked-for wins
    for (const char* be : {"cuda", "cuda-ep2", "cuda-ls", "hip", "hip-ep2"}) {
        for (double gib : {7.9, 11.6, 15.7, 19.8, 23.4}) {
            const VisionPlan p = plan_vision_reader(VisionAsk::Auto, be, gib);
            check(!p.gpu && !p.forced, std::string(be) + " " + std::to_string(gib) + " GiB: CPU reader by default");
        }
        for (double gib : {23.5, 23.7, 24.0, 31.4, 47.5, 95.0}) {
            const VisionPlan p = plan_vision_reader(VisionAsk::Auto, be, gib);
            check(p.gpu && !p.forced, std::string(be) + " " + std::to_string(gib) + " GiB: card's reader by default");
        }
        check(plan_vision_reader(VisionAsk::Auto, be, 0.0).gpu, std::string(be) + ": unknown memory takes the card's reader");
        VisionPlan g = plan_vision_reader(VisionAsk::Gpu, be, 11.6);
        check(g.gpu && g.forced && g.reason.find("kept as you chose") != std::string::npos, std::string(be) + ": --vision gpu on 12 GB is kept with a note");
        g = plan_vision_reader(VisionAsk::Gpu, be, 32.0);
        check(g.gpu && g.forced && g.reason.find("kept as you chose") == std::string::npos, std::string(be) + ": --vision gpu on 32 GB needs no note");
        const VisionPlan c = plan_vision_reader(VisionAsk::Cpu, be, 32.0);
        check(!c.gpu && c.forced, std::string(be) + ": --vision cpu on 32 GB is kept");
    }
    // Mac: always the GPU, whatever the memory; cpu asked is kept
    for (double gib : {8.0, 16.0, 24.0, 128.0}) {
        check(plan_vision_reader(VisionAsk::Auto, "metal", gib).gpu, "metal " + std::to_string(gib) + " GiB: GPU");
    }
    check(!plan_vision_reader(VisionAsk::Cpu, "metal", 16.0).gpu, "metal: --vision cpu kept");
    {
        const VisionPlan p = plan_vision_reader(VisionAsk::Gpu, "metal", 8.0);
        check(p.gpu && p.reason.find("kept as you chose") == std::string::npos, "metal: gpu asked on 8 GB gives no small-card note");
    }
    // Intel Arc: CPU by default at any size (Qwen's INTEL_GPU_READER_BY_DEFAULT = False), gpu when asked
    for (double gib : {8.0, 16.0, 32.0}) {
        check(!plan_vision_reader(VisionAsk::Auto, "sycl", gib).gpu, "sycl " + std::to_string(gib) + " GiB: CPU by default");
        check(plan_vision_reader(VisionAsk::Gpu, "sycl", gib).gpu, "sycl " + std::to_string(gib) + " GiB: --vision gpu kept");
    }
    // the CPU backend and unknown names read on the CPU, even when gpu is asked
    check(!plan_vision_reader(VisionAsk::Auto, "cpu", 64.0).gpu, "cpu backend: CPU");
    check(!plan_vision_reader(VisionAsk::Gpu, "cpu", 64.0).gpu, "cpu backend: gpu asked cannot be met");
    // the numbers Control holds (terminal/strata_control/vision_reader.py): the parity test in terminal/ reads them from this header
    check(kVisionGpuMinGiB == 23.5, "kVisionGpuMinGiB");
    check(kVisionIdleSecondsDefault == 120, "kVisionIdleSecondsDefault");
    check(!kVisionIntelGpuByDefault, "kVisionIntelGpuByDefault");
    check(vision_idle_seconds(-1) == 120.0 && vision_idle_seconds(0) == 0.0 && vision_idle_seconds(30) == 30.0, "vision_idle_seconds");
    check(vision_ask_from("gpu") == VisionAsk::Gpu && vision_ask_from("cpu") == VisionAsk::Cpu && vision_ask_from("auto") == VisionAsk::Auto &&
              vision_ask_from("") == VisionAsk::Auto,
          "vision_ask_from");
    check(vision_keep_resident(false, true, true, size_t(1) << 30), "warm at 1 GiB");
    check(!vision_keep_resident(false, true, true, (size_t(1) << 30) - 1), "pressure release");
    check(!vision_keep_resident(false, false, true, size_t(4) << 30), "hybrid releases");
    check(!vision_keep_resident(false, true, false, SIZE_MAX), "unknown free bytes release");
    check(vision_grid_fits(2, 3, 20, 2, 6 * 40u * 40u * 3u, 1024), "valid grid");
    check(!vision_grid_fits(INT_MAX, INT_MAX, 20, 2, 0, 1024), "giant grid");
    check(!vision_grid_fits(1, 1, 20, 2, 0, 1024), "partial pixels");
#if !defined(_WIN32)
    setenv("STRATA_INK_ELASTIC_VISION", "1", 1);
    check(plan_vision_reader(VisionAsk::Auto, "hip", 15.7).gpu, "elastic gfx1101");
    check(plan_vision_reader(VisionAsk::Auto, "cuda", 11.6).gpu, "elastic sm86");
    check(!plan_vision_reader(VisionAsk::Cpu, "hip", 15.7).gpu, "explicit CPU wins");
    check(!plan_vision_reader(VisionAsk::Auto, "sycl", 15.7).gpu, "not enabled for unrelated backend");
#endif
    const std::vector<float> image = {0.f, -1.f, 2.f, 3.f};
    std::vector<float> copied = {9.f, 8.f}; // another slot's image
    check(append_image_row(image, -1, 2, copied) == -1 && copied.size() == 2, "text chunk does not copy images");
    check(append_image_row(image, 1, 2, copied) == 1 && copied == std::vector<float>({9,8,2,3}), "used row rebased across slots");
    check(append_image_row(image, 2, 2, copied) < -1 && copied.size() == 4, "invalid row rejected");
    check(same_slot_images(image, {-1,0,1}, image, {-1,0,1,-1,-1}, 4), "exact image extension");
    check(!same_slot_images(image, {-1,0,1}, image, {0,-1,1,-1,-1}, 4), "same bytes moved is not a match");
    auto changed = image; changed[0] = -0.f;
    check(!same_slot_images(image, {-1,0,1}, changed, {-1,0,1,-1}, 3), "bitwise change invalidates KV");
    if (g_fail == 0) std::printf("ink_vision_policy_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
