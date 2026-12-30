// engine/include/strata/media/vae_tile_planner.hpp
//
// Model- and quantization-independent VAE tiling / causal-streaming planner.
// Pure C++20 header-only library: no GPU, HIP/ROCm, CUDA or quant dependency.
// Shared by 2D image VAEs (feathered border discard + FP32 blend),
// 3D causal video VAEs (CACHE_T temporal state ring), and tiled decode budgets.
//
// Sources for the invariants: docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md §4
// (512 px tile / 384 stride, 16 px border discard, FP32 feather blend,
// tiling above 1536 px), docs/MEDIA_MODEL_SPEC_WAN_2_2.md §4
// (F % 4 == 1, 1280x704, CACHE_T = 2), docs/MEDIA_MODEL_SPEC_LTX_2_5.md §4
// (F % 8 == 1, 32x spatial, ConvVAE). All numbers here are analytic; GPU NOT RUN.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::media {

struct TileSpec {
    std::uint32_t tile = 512;           // tile extent in pixels
    std::uint32_t stride = 384;         // origin step in pixels
    std::uint32_t border_discard = 16;  // pixels dropped at interior tile borders
    std::uint32_t align = 32;           // alignment for clamped extents / latent grids

    bool valid() const noexcept {
        return tile >= stride && stride > 0 && align > 0 &&
               tile > 2 * border_discard &&
               (tile - stride) >= 2 * border_discard &&
               (tile % align == 0) && (stride % align == 0);
    }
};

// One tile in decoded pixel coordinates with its valid (artifact-free) region.
struct TileRect {
    std::uint32_t x = 0, y = 0, w = 0, h = 0;
    std::uint32_t keep_x0 = 0, keep_y0 = 0, keep_x1 = 0, keep_y1 = 0;
    std::uint32_t ix = 0, iy = 0;  // grid index along each axis
};

struct AxisPartition {
    std::uint32_t extent = 0;
    std::vector<std::uint32_t> origin;  // tile origins, strictly increasing, ends < extent
    std::vector<std::uint32_t> width;   // clamped widths, origin[k] + width[k] <= extent
    std::vector<std::uint32_t> cut;     // cut[k] between tile k and k+1 (size = origin.size()-1)
    std::vector<std::uint32_t> feather; // half-width of linear feather around each cut
};

// Build a 1D tiling partition over [0, extent) with strictly increasing origins
// 0, stride, 2*stride, ... until origin + tile >= extent; last tile is clamped.
inline AxisPartition partition_axis(std::uint32_t extent, const TileSpec& spec) {
    AxisPartition out;
    out.extent = extent;
    if (extent == 0 || !spec.valid()) return out;
    const std::uint32_t b = spec.border_discard;
    for (std::uint32_t o = 0; o < extent; o += spec.stride) {
        if (o + spec.tile >= extent) {
            // Clamped last tile; align its width down to spec.align unless it
            // reaches the image edge (right edge is never padded).
            std::uint32_t w = extent - o;
            if (o + w < extent) w -= w % spec.align;
            if (w == 0) break;
            out.origin.push_back(o);
            out.width.push_back(w);
            break;
        }
        out.origin.push_back(o);
        out.width.push_back(spec.tile);
    }
    const std::size_t n = out.origin.size();
    if (n < 2) return out;
    out.cut.resize(n - 1);
    out.feather.resize(n - 1);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // Valid overlap of tile k's right edge and tile k+1's left edge:
        //   [origin[k+1] + b, origin[k] + width[k] - b]
        // tile - stride >= 2*b guarantees this interval is non-empty.
        const std::uint32_t left = out.origin[k + 1] + b;
        const std::uint32_t right = out.origin[k] + out.width[k] - b;
        out.cut[k] = (left <= right) ? (left + right) / 2 : left;
        const std::uint32_t dist_left = out.cut[k] - (k == 0 ? 0u : out.cut[k - 1]);
        const std::uint32_t dist_right = (k + 2 < n ? out.cut[k + 1] : extent) - out.cut[k];
        out.feather[k] = std::min(b, std::min(dist_left, dist_right));
    }
    return out;
}

// Cumulative share of tile k+1 at coordinate p around cut[k] (0 -> 1).
// Symmetric linear feather of half-width f; step at f == 0.
// Telescoping identity: weight_k(p) = share(k-1,p) - share(k,p), so
// sum_k weight_k(p) == 1 for every p in [0, extent).
inline double axis_share(const AxisPartition& ax, std::size_t k, std::uint32_t p) {
    if (k >= ax.cut.size()) return 0.0;  // past the last cut: no next tile
    const std::uint32_t c = ax.cut[k];
    const std::uint32_t f = ax.feather[k];
    if (f == 0) return (p >= c) ? 1.0 : 0.0;
    if (p + f <= c) return 0.0;
    if (p >= c + f) return 1.0;
    return 0.5 * (1.0 + (static_cast<double>(p) - static_cast<double>(c)) / static_cast<double>(f));
}

// Weight of tile with grid index idx at coordinate p (partition of unity).
inline double axis_weight(const AxisPartition& ax, std::size_t idx, std::uint32_t p) {
    const double before = (idx == 0) ? 1.0 : axis_share(ax, idx - 1, p);
    const double after = axis_share(ax, idx, p);
    return before - after;
}

struct TilePlan {
    std::uint32_t width = 0, height = 0;
    TileSpec spec;
    AxisPartition ax, ay;
    std::vector<TileRect> tiles;  // row-major (iy * nx + ix)

    bool valid() const noexcept { return width > 0 && height > 0 && spec.valid() && !tiles.empty(); }
    std::uint32_t nx() const noexcept { return static_cast<std::uint32_t>(ax.origin.size()); }
    std::uint32_t ny() const noexcept { return static_cast<std::uint32_t>(ay.origin.size()); }

    // Separable 2D feather weight in FP64 for a tile at pixel (x, y).
    double weight(std::size_t tile_idx, std::uint32_t x, std::uint32_t y) const {
        if (tile_idx >= tiles.size() || x >= width || y >= height) return 0.0;
        const auto& t = tiles[tile_idx];
        return axis_weight(ax, t.ix, x) * axis_weight(ay, t.iy, y);
    }
};

inline TilePlan plan_2d_tiles(std::uint32_t height, std::uint32_t width, const TileSpec& spec) {
    TilePlan plan;
    plan.height = height;
    plan.width = width;
    plan.spec = spec;
    if (height == 0 || width == 0 || !spec.valid()) return plan;
    plan.ax = partition_axis(width, spec);
    plan.ay = partition_axis(height, spec);
    const std::size_t nx = plan.ax.origin.size();
    const std::size_t ny = plan.ay.origin.size();
    const std::uint32_t b = spec.border_discard;
    plan.tiles.reserve(nx * ny);
    for (std::size_t iy = 0; iy < ny; ++iy) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            TileRect t;
            t.ix = static_cast<std::uint32_t>(ix);
            t.iy = static_cast<std::uint32_t>(iy);
            t.x = plan.ax.origin[ix];
            t.y = plan.ay.origin[iy];
            t.w = plan.ax.width[ix];
            t.h = plan.ay.width[iy];
            // Interior borders are discarded; outer image edges are exact.
            t.keep_x0 = (t.x == 0) ? 0u : b;
            t.keep_y0 = (t.y == 0) ? 0u : b;
            t.keep_x1 = (t.x + t.w == width) ? 0u : b;
            t.keep_y1 = (t.y + t.h == height) ? 0u : b;
            plan.tiles.push_back(t);
        }
    }
    return plan;
}

// Conservative analytic VRAM estimate for GPU-resident tiled VAE decode.
// Two ping-pong buffers times two feature-map working sets (decoder conv
// input + intermediate), plus the RGBA pixel tile and resident decoder weights.
struct VaeBudget {
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t weights_bytes = 0;
    std::uint64_t fixed_scratch_bytes = 0;
    std::uint32_t latent_channels = 64;    // 64 Qwen RGBA / 48 Wan TI2V / 16 Wan2.1 / 128 LTX
    std::uint32_t bytes_per_element = 2;   // FP16/BF16 activations
    std::uint32_t ping_pong = 2;
};

inline std::uint64_t estimate_decode_peak_bytes(const VaeBudget& budget,
                                                std::uint32_t tile_h,
                                                std::uint32_t tile_w) {
    const std::uint64_t px = static_cast<std::uint64_t>(tile_h) * tile_w;
    const std::uint64_t feat = px * std::max(budget.latent_channels, 16u) * budget.bytes_per_element;
    const std::uint64_t rgba = px * 4u * budget.bytes_per_element;
    return budget.weights_bytes + budget.fixed_scratch_bytes +
           static_cast<std::uint64_t>(budget.ping_pong) * 2u * feat + rgba;
}

struct TileChoice {
    TileSpec spec;
    bool tiled = false;
    bool fits = false;
    std::uint64_t estimated_peak_bytes = 0;
};

// Choose the largest tile from `candidates` that fits the VRAM budget and
// satisfies spec.valid(). If `force_tile_above` > 0, images whose max side
// exceeds it always use tiling even when an untiled single tile would fit
// (Qwen-Image-2.1 2048^2 seam-free rule: force_tile_above = 1536).
inline TileChoice choose_tile_plan(std::uint32_t height, std::uint32_t width,
                                   const VaeBudget& budget,
                                   const std::vector<TileSpec>& candidates,
                                   std::uint32_t force_tile_above = 0) {
    TileChoice best;
    best.fits = false;
    const std::uint32_t max_side = std::max(height, width);
    const bool require_tiling = force_tile_above > 0 && max_side > force_tile_above;
    auto try_spec = [&](const TileSpec& s) {
        if (!s.valid()) return;
        const std::uint64_t peak = estimate_decode_peak_bytes(budget, s.tile, s.tile);
        if (peak <= budget.vram_budget_bytes && (!best.fits || s.tile > best.spec.tile)) {
            best.spec = s;
            best.fits = true;
            best.estimated_peak_bytes = peak;
        }
    };
    if (!require_tiling) {
        const std::uint32_t untiled = ((max_side + 31u) / 32u) * 32u;
        try_spec(TileSpec{untiled, untiled, 0, 32u});
    }
    for (const auto& s : candidates) try_spec(s);
    best.tiled = best.fits && (require_tiling || best.spec.tile < max_side);
    return best;
}

// ---- 3D causal VAE streaming ------------------------------------------------

// F % temporal_scale == 1 is mandatory (Wan: 4, LTX: 8).
inline bool valid_video_frame_count(std::uint32_t frames, std::uint32_t temporal_scale) {
    return temporal_scale > 0 && frames > 0 && ((frames - 1u) % temporal_scale == 0u);
}

inline std::uint32_t latent_frames_from_video_frames(std::uint32_t frames,
                                                     std::uint32_t temporal_scale) {
    return valid_video_frame_count(frames, temporal_scale)
        ? (frames - 1u) / temporal_scale + 1u : 0u;
}

struct CausalChunk {
    std::uint32_t latent_begin = 0, latent_end = 0;  // latent-frame range [begin, end)
    std::uint32_t frame_begin = 0, frame_end = 0;    // decoded frame range [begin, end)
    std::uint32_t cache_begin = 0, cache_end = 0;    // cached latent frames [begin, end)
    std::uint32_t causal_pad = 0;                    // causal Conv3d left padding (2 * pad_t)
};

// Split L latent frames into chunks of at most `latent_per_chunk`, carrying
// `cache_t` latent frames of CausalConv3d state across chunk boundaries.
// Decoded frame ranges are contiguous and cover exactly [0, video_frames).
inline std::vector<CausalChunk> plan_causal_chunks(std::uint32_t video_frames,
                                                   std::uint32_t temporal_scale,
                                                   std::uint32_t latent_per_chunk,
                                                   std::uint32_t cache_t = 2,
                                                   std::uint32_t conv_pad_t = 2) {
    std::vector<CausalChunk> out;
    const std::uint32_t L = latent_frames_from_video_frames(video_frames, temporal_scale);
    if (L == 0 || latent_per_chunk == 0) return out;
    for (std::uint32_t l0 = 0; l0 < L; l0 += latent_per_chunk) {
        const std::uint32_t l1 = std::min(L, l0 + latent_per_chunk);
        CausalChunk c;
        c.latent_begin = l0;
        c.latent_end = l1;
        // Latent l produces pixel frame (l-1)*scale+1 .. l*scale for l >= 1;
        // latent 0 produces only frame 0 (causal initial padding).
        c.frame_begin = (l0 == 0) ? 0u : (l0 - 1u) * temporal_scale + 1u;
        c.frame_end = (l1 - 1u) * temporal_scale + 1u;
        c.cache_begin = (l0 > cache_t) ? l0 - cache_t : 0u;
        c.cache_end = l0;
        c.causal_pad = 2u * conv_pad_t;
        out.push_back(c);
    }
    return out;
}

// Verify 1D partition-of-unity over every pixel (CPU-only invariant check).
inline bool verify_axis_partition(const AxisPartition& ax) {
    for (std::uint32_t p = 0; p < ax.extent; ++p) {
        double sum = 0.0;
        for (std::size_t k = 0; k < ax.origin.size(); ++k) sum += axis_weight(ax, k, p);
        if (std::fabs(sum - 1.0) > 1e-9) return false;
    }
    return true;
}

}  // namespace strata::media
