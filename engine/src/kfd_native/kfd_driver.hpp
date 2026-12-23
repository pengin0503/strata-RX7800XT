#pragma once

#include "kfd_error.hpp"
#include "kfd_ioctl_abi.hpp"
#include "vram_allocator.hpp"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace strata::kfd {

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}
    ~UniqueFd() { reset(); }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
    UniqueFd& operator=(UniqueFd&& o) noexcept {
        if (this != &o) { reset(); fd_ = std::exchange(o.fd_, -1); }
        return *this;
    }
    [[nodiscard]] int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }
    void reset(int n = -1) noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = n;
    }
private:
    int fd_{-1};
};

// Sysfs topology + IP discovery parser for Ubuntu 24.04.5 LTS /dev/kfd.
inline Result<abi::GpuTopology> discover_gfx1101_topology(
    std::string_view kfd_nodes_root = "/sys/devices/virtual/kfd/kfd/topology/nodes",
    std::string_view drm_root       = "/sys/class/drm") {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(kfd_nodes_root, ec)) {
        return make_error(KfdErrc::SysfsParseError, errno, "KFD sysfs topology directory missing");
    }

    for (const auto& entry : fs::directory_iterator(kfd_nodes_root, ec)) {
        if (!entry.is_directory()) continue;
        std::ifstream gid_f(entry.path() / "gpu_id");
        uint32_t gpu_id = 0;
        if (!(gid_f >> gpu_id) || gpu_id == 0u) continue;

        abi::GpuTopology topo{};
        topo.gpu_id = gpu_id;
        std::ifstream prop_f(entry.path() / "properties");
        std::string key;
        uint64_t val = 0;
        while (prop_f >> key >> val) {
            if (key == "drm_render_minor") topo.drm_render_minor = static_cast<uint32_t>(val);
            else if (key == "gfx_target_version") topo.gfx_target_version = static_cast<uint32_t>(val);
            else if (key == "simd_count") topo.simd_count = static_cast<uint32_t>(val);
            else if (key == "simd_per_cu") topo.simd_per_cu = static_cast<uint32_t>(val);
            else if (key == "max_waves_per_simd") topo.max_waves_per_simd = static_cast<uint32_t>(val);
            else if (key == "array_count") topo.array_count = static_cast<uint32_t>(val);
            else if (key == "simd_arrays_per_engine") topo.simd_arrays_per_engine = static_cast<uint32_t>(val);
            else if (key == "cu_per_simd_array") topo.cu_per_simd_array = static_cast<uint32_t>(val);
            else if (key == "lds_size_in_kb") topo.lds_size_in_kb = static_cast<uint32_t>(val);
            else if (key == "max_slots_scratch_cu") topo.max_slots_scratch_cu = static_cast<uint32_t>(val);
            else if (key == "num_xcc" && val > 0) topo.num_xcc = static_cast<uint32_t>(val);
        }

        if (topo.gfx_target_version != abi::kGfx1101TargetVersion) continue;

        auto read_ip = [&](std::string_view block) -> abi::IpVersion {
            abi::IpVersion ip{};
            fs::path p = fs::path(drm_root) / ("renderD" + std::to_string(topo.drm_render_minor))
                       / "device" / "ip_discovery" / "die" / "0" / block / "0";
            std::ifstream(p / "major") >> ip.major;
            std::ifstream(p / "minor") >> ip.minor;
            std::ifstream(p / "revision") >> ip.revision;
            return ip;
        };
        topo.gc    = read_ip("GC");
        topo.sdma0 = read_ip("SDMA0");
        topo.nbif  = read_ip("NBIF");
        return topo;
    }
    return make_error(KfdErrc::NoGfx1101Found, 0, "No AMD RX 7800 XT (gfx1101) KFD node found");
}

// Hybrid adaptive waiter:
// - Decode / short verify: short user-space spin on coherent GTT seq word (0 syscall, ~1-2 us).
// - Long prefill: interrupt-driven AMDKFD_IOC_WAIT_EVENTS sleep (0% CPU burn during ms chunks).
inline bool spin_wait_gtt_seq(const volatile uint32_t* seq_ptr, uint32_t target_seq,
                              uint32_t max_spins) noexcept {
    for (uint32_t i = 0; i < max_spins; ++i) {
        if (*seq_ptr >= target_seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    return (*seq_ptr >= target_seq);
}

} // namespace strata::kfd
