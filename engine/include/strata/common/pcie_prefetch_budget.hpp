#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::common {

// Transfer model only: measured effective one-direction GB/s (decimal), not
// PCIe negotiated speed. Do not invent overlap where the rate/window is unknown.
inline double pcie_transfer_us(uint64_t bytes, double gbps, double launch_us) noexcept {
  if (!bytes) return 0.0;
  if (!std::isfinite(gbps) || gbps <= 0.0 || !std::isfinite(launch_us) || launch_us < 0.0)
    return std::numeric_limits<double>::infinity();
  return launch_us + (static_cast<double>(bytes) / gbps) / 1000.0;
}

// Largest complete transferable unit count within a measured scheduling
// window. Partial expert loads are never issued solely to exhaust a deadline.
inline uint32_t pcie_complete_units(uint64_t unit_bytes, uint32_t max_units,
                                    double gbps, double launch_us, double window_us) noexcept {
  if (!unit_bytes || !std::isfinite(window_us) || window_us <= 0.0) return 0;
  uint32_t lo = 0, hi = max_units;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2 + 1;
    if (mid <= std::numeric_limits<uint64_t>::max() / unit_bytes &&
        pcie_transfer_us(static_cast<uint64_t>(mid) * unit_bytes, gbps, launch_us) <= window_us)
      lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

struct SerialDmaPipelineEstimate {
  bool valid = false;
  double step_ms = std::numeric_limits<double>::infinity();
  double exposed_dma_ms = 0.0;
};

// One link, a serial layer dependency, and an explicit reusable staging
// budget. Each buffer stays live until BOTH its DMA and consumer finish.
// GPU and DMA overlap, CPU tail is serial, no SSD or hidden second link.
inline SerialDmaPipelineEstimate estimate_serial_dma_pipeline(
    uint32_t resident_layers, uint32_t dma_layers, uint32_t cpu_layers,
    uint32_t staging_slots, double gpu_ms, double h2d_ms, double cpu_ms) noexcept {
  if (staging_slots > 2 || (dma_layers && !staging_slots) ||
      !std::isfinite(gpu_ms) || !std::isfinite(h2d_ms) || !std::isfinite(cpu_ms) ||
      gpu_ms <= 0.0 || h2d_ms <= 0.0 || cpu_ms <= 0.0) return {};
  double compute_done = static_cast<double>(resident_layers) * gpu_ms;
  const double ideal_compute = (static_cast<double>(resident_layers) + dma_layers) * gpu_ms;
  double dma_done = 0.0;
  std::array<double,2> release{};
  for (uint32_t i = 0; i < dma_layers; ++i) {
    const uint32_t slot = i % staging_slots;
    dma_done = std::max(dma_done, release[slot]) + h2d_ms;
    compute_done = std::max(compute_done, dma_done) + gpu_ms;
    release[slot] = compute_done;
  }
  const double step = compute_done + static_cast<double>(cpu_layers) * cpu_ms;
  if (!std::isfinite(step)) return {};
  return {true, step, std::max(0.0, compute_done - ideal_compute)};
}

} // namespace strata::common
