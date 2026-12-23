#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"

#include <chrono>
#include <iostream>

int main() {
    auto topo = strata::kfd::discover_gfx1101_topology();
    if (!topo) {
        std::cerr << "[SKIP] RX 7800 XT (gfx1101) /dev/kfd not present: "
                  << topo.error().message << "\n";
        return 0;
    }
    const auto cwsr = strata::kfd::abi::compute_gfx1101_cwsr(*topo);
    std::cout << "Discovered RX 7800 XT (gpu_id=" << topo->gpu_id
              << ", renderD" << topo->drm_render_minor
              << ", CUs=" << topo->cu_count()
              << ", waves=" << topo->wave_count()
              << ", GC=" << topo->gc.major << "." << topo->gc.minor << "." << topo->gc.revision
              << ", PRIV_WA=" << (topo->requires_rsrc1_priv_workaround() ? 1 : 0)
              << ", CWSR=" << cwsr.total_alloc_size << " B)\n";
    return 0;
}
