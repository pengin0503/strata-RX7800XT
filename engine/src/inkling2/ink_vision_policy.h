// engine/src/inkling2/ink_vision_policy.h - which picture reader Inkling-2-Mini uses (GPU encoder or the CPU reference), one rule for every backend
// MIT License - Copyright (c) 2026 Strata contributors
//
// The rule is the one Qwen3.8-Flash-Next uses (docs/DETAILS.md "Images (vision)", terminal/strata_control/vision_reader.py default_mode):
//   * NVIDIA and AMD with under 24 GB of memory: the CPU reader, so the experts keep all of the card.
//   * 24 GB or more (23.5 GiB reported: a "24 GB" card reports 23.5 to 24 GiB): the card's reader.  On NVIDIA with one GPU the engine puts the reader on
//     the card with the first picture and takes it off again after vision_idle_s seconds (default 120) without one (Qwen's elastic reader).
//   * A Mac: the GPU (Metal), whatever its memory.
//   * Intel Arc: the CPU reader unless asked (Qwen: INTEL_GPU_READER_BY_DEFAULT = False), at any memory size.
//   * Unified-memory machines (Strix Halo, DGX Spark): the same number rule on the memory the card reports, which there is the shared pool, so they read on the GPU.
//   * Asked for: `--vision-reader gpu|cpu` (and STRATA_INK_VISION_READER) wins, with a one-line note on a small card.  The product's `--vision gpu|cpu|no`
//     (Terminal, `strata launch`, the app) becomes this flag, or leaves the Vision file out for `no`.
// The Control side (strata_control/vision_reader.py) holds the same constants; terminal/tests keep the two the same.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstring>

namespace ink2 {

// Same number as strata_control/vision_reader.py GPU_MIN_VRAM_GB.
constexpr double kVisionGpuMinGiB = 23.5;
// Qwen's idle time before the elastic reader gives its VRAM back.
constexpr int kVisionIdleSecondsDefault = 120;
// Same as strata_control/vision_reader.py INTEL_GPU_READER_BY_DEFAULT.
constexpr bool kVisionIntelGpuByDefault = false;

enum class VisionAsk { Auto, Gpu, Cpu };

inline VisionAsk vision_ask_from(const std::string& s) {
    if (s == "gpu") return VisionAsk::Gpu;
    if (s == "cpu") return VisionAsk::Cpu;
    return VisionAsk::Auto;
}

// Upstream 4844593, scoped to an explicit opt-in until small-card GPU A/B.
inline bool elastic_reader_enabled() noexcept {
    const char* v = std::getenv("STRATA_INK_ELASTIC_VISION");
    return v && v[0] == '1' && !v[1];
}
inline bool vision_keep_resident(bool unified, bool all_experts, bool measured, size_t free_bytes) noexcept {
    return unified || (all_experts && measured && free_bytes >= (size_t(1) << 30));
}
inline bool vision_grid_fits(int h, int w, int patch, int merge, size_t pixel_floats, int hidden) noexcept {
    if (h <= 0 || w <= 0 || patch <= 0 || merge <= 0 || hidden <= 0) return false;
    const uint64_t cells = uint64_t(h) * w, area = uint64_t(merge) * merge;
    if (cells > uint64_t(INT_MAX - 1) / area) return false;
    const uint64_t patches = cells * area, pix = uint64_t(patch) * patch;
    if (pix > uint64_t(INT_MAX) / 3 || patches > SIZE_MAX / (pix * 3)) return false;
    return (patches + 1) <= uint64_t(INT_MAX - 255) / unsigned(hidden) &&
           pixel_floats == size_t(patches * pix * 3);
}

// DS4 v0.2.47 picture-slot identity: token IDs alone do not identify an
// image. Compare the actual rows consumed by the model and their positions.
// Generation after the prior prompt has no image rows.
inline bool same_slot_images(const std::vector<float>& old_rows, const std::vector<int32_t>& old_map,
                             const std::vector<float>& new_rows, const std::vector<int32_t>& new_map,
                             size_t resident) noexcept {
    if (old_rows.empty() || old_rows.size() != new_rows.size() || new_map.size() < resident ||
        std::memcmp(old_rows.data(), new_rows.data(), old_rows.size() * sizeof(float)) != 0) return false;
    for (size_t i = 0; i < resident; ++i)
        if (new_map[i] != (i < old_map.size() ? old_map[i] : -1)) return false;
    return true;
}
inline bool image_slot_keep_enabled() noexcept {
    const char* e = std::getenv("STRATA_INK_IMAGE_SLOT_KEEP");
    return e && e[0] == '1' && !e[1];
}
// The scheduled chunk gets only its own image rows, not the entire request's
// embeddings on every step. expand_image_pads supplies increasing global row IDs.
inline int append_image_row(const std::vector<float>& src, int row, int hidden, std::vector<float>& dst) {
    if (row < 0) return -1;
    if (hidden <= 0 || src.size() % size_t(hidden) || size_t(row) >= src.size() / size_t(hidden) ||
        dst.size() % size_t(hidden) || dst.size() / size_t(hidden) >= size_t(INT_MAX))
        return -2;
    const auto offset = size_t(row) * size_t(hidden);
    const int result = static_cast<int>(dst.size() / size_t(hidden));
    dst.insert(dst.end(), src.begin() + offset, src.begin() + offset + hidden);
    return result;
}

struct VisionPlan {
    bool gpu = false;        // read pictures on the card (when the backend has an encoder; otherwise the CPU reader runs anyway)
    bool forced = false;     // the person asked (--vision-reader gpu|cpu)
    std::string reason;      // one plain sentence for the log
};

// backend: backend_name() ("cuda", "cuda-ls", "cuda-ep2", "hip", "hip-ep2", "metal", "sycl", "cpu" ...).  mem_gib: what the backend reports for its main card
// (0 = unknown).  The environment variable only replaces an "auto" ask.
inline VisionPlan plan_vision_reader(VisionAsk ask, const std::string& backend, double mem_gib) {
    VisionPlan p;
    const auto starts = [&](const char* k) { return backend.rfind(k, 0) == 0; };
    const bool is_cuda = starts("cuda"), is_hip = starts("hip"), is_metal = starts("metal"), is_sycl = starts("sycl");
    char mem[64];
    std::snprintf(mem, sizeof(mem), "%.1f GiB", mem_gib);
    if (!(is_cuda || is_hip || is_metal || is_sycl)) {
        p.gpu = false;
        p.reason = "this engine runs on the CPU, so pictures are read on the CPU";
        return p;
    }
    if (ask == VisionAsk::Cpu) {
        p.gpu = false;
        p.forced = true;
        p.reason = "pictures are read on the CPU, as you asked (--vision cpu); the card keeps all its memory for the model";
        return p;
    }
    if ((is_cuda || is_hip) && elastic_reader_enabled()) {
        p.gpu = true;
        p.forced = ask == VisionAsk::Gpu;
        p.reason = "the on-demand GPU reader is enabled; a picture that cannot fit is read on the CPU";
        return p;
    }
    if (ask == VisionAsk::Gpu) {
        p.gpu = true;
        p.forced = true;
        if (mem_gib > 0.0 && mem_gib < kVisionGpuMinGiB && !is_metal) {
            p.reason = std::string("pictures are read on the card, as you asked (--vision gpu); it keeps about 1.3 GB of the card's ") + mem +
                       " that the experts would use (--vision cpu reads them on the CPU instead): kept as you chose";
        } else {
            p.reason = "pictures are read on the card, as you asked (--vision gpu)";
        }
        return p;
    }
    if (is_metal) {
        p.gpu = true;
        p.reason = "pictures are read on the Mac's GPU (its memory is the system's)";
    } else if (is_sycl && !kVisionIntelGpuByDefault) {
        p.gpu = false;
        p.reason = "pictures are read on the CPU on an Intel Arc card (--vision gpu uses the card)";
    } else if (mem_gib > 0.0 && mem_gib < kVisionGpuMinGiB) {
        p.gpu = false;
        p.reason = std::string("pictures are read on the CPU: this card has ") + mem + " (under 24 GB), so the experts keep all of it (--vision gpu uses the card anyway)";
    } else {
        p.gpu = true;
        p.reason = mem_gib > 0.0 ? std::string("pictures are read on the card (") + mem + ", 24 GB or more)" : std::string("pictures are read on the card");
    }
    return p;
}

// The part of the room a GPU reader that is not elastic or elastic keeps in the plan.  The CUDA backend adds it to the memory it holds back from the experts.
inline double vision_idle_seconds(int opt) { return opt >= 0 ? (double)opt : (double)kVisionIdleSecondsDefault; }

}  // namespace ink2
