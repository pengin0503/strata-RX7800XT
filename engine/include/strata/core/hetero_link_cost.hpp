// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include <cstdint>
#include <limits>

namespace strata::core {

// Rates are decimal GB/s. The nominal Gen3 x4 wire ceiling excludes
// transaction overhead (128b/130b coding). Observed stable payload rates
// belong to the user's OCuLink bus, not the GPU model or a P2P guarantee.
inline constexpr double kPcieGen3x4NominalGBps = 8.0 * 4.0 * (128.0/130.0)/8.0;
inline constexpr double kPcieGen3x4ObservedLowGBps = 3.19;
inline constexpr double kPcieGen3x4ObservedHighGBps = 3.38;

constexpr bool usable_rate(double x) noexcept {
    return x>0 && x<=std::numeric_limits<double>::max()/1e9; // conversion to bytes/sec remains representable
}
constexpr bool usable_latency(double x) noexcept {
    return x>=0 && x<=std::numeric_limits<double>::max();
}

struct HeteroTransferProfile {
    bool enabled=false;
    double nv_h2d_gbs=kPcieGen3x4ObservedLowGBps;
    double nv_d2h_gbs=kPcieGen3x4ObservedLowGBps;
    // The AMD GTT mirror also moves bytes over its own link. Zero means
    // not measured/omitted from the wire estimate, NOT zero physical cost.
    double amd_d2h_gbs=0;
    double amd_h2d_gbs=0;
    double nv_copy_us=0;    // Optional common per-copy additive setup.
    double nv_h2d_us=0;     // Directional fixed overhead, excluding the calibration packet's payload.
    double nv_d2h_us=0;
    double relay_fence_us=0; // One synchronization for a layer handoff.
    double amd_memory_gbs=624;
    double nv_memory_gbs=360;
    static constexpr HeteroTransferProfile gen3x4() noexcept {
        HeteroTransferProfile p{};p.enabled=true;return p;
    }
    constexpr bool valid() const noexcept {
        return usable_rate(nv_h2d_gbs)&&usable_rate(nv_d2h_gbs)&&
            (amd_d2h_gbs==0||usable_rate(amd_d2h_gbs))&&
            (amd_h2d_gbs==0||usable_rate(amd_h2d_gbs))&&
            usable_latency(nv_copy_us)&&usable_latency(nv_h2d_us)&&usable_latency(nv_d2h_us)&&usable_latency(relay_fence_us)&&
            usable_rate(amd_memory_gbs)&&usable_rate(nv_memory_gbs);
    }
};

struct HeteroWireCost {
    std::uint64_t nv_h2d_bytes{},nv_d2h_bytes{},amd_d2h_bytes{},amd_h2d_bytes{};
    std::uint64_t nv_h2d_calls{},nv_d2h_calls{},layer_fences{};
    bool valid{};
    constexpr double ms(HeteroTransferProfile p) const noexcept {
        if(!valid||!p.valid())return std::numeric_limits<double>::infinity();
        return double(nv_h2d_bytes)/p.nv_h2d_gbs*1e-6+
               double(nv_d2h_bytes)/p.nv_d2h_gbs*1e-6+
               (p.amd_d2h_gbs?double(amd_d2h_bytes)/p.amd_d2h_gbs*1e-6:0.0)+
               (p.amd_h2d_gbs?double(amd_h2d_bytes)/p.amd_h2d_gbs*1e-6:0.0)+
               (double(nv_h2d_calls)*(p.nv_h2d_us?p.nv_h2d_us:p.nv_copy_us)+
                double(nv_d2h_calls)*(p.nv_d2h_us?p.nv_d2h_us:p.nv_copy_us))*1e-3+
               double(layer_fences)*p.relay_fence_us*1e-3;
    }
};

} // namespace strata::core
