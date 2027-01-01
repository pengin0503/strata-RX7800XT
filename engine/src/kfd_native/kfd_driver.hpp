#pragma once

#include "kfd_error.hpp"
#include "kfd_ioctl_abi.hpp"
#include "pm4_ib_engine.hpp"
#include "sdma_v6_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <sstream>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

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

    for(fs::directory_iterator it(kfd_nodes_root,ec),end;it!=end;it.increment(ec)) {
        if(ec)break;
        std::error_code entry_ec;
        const auto& entry=*it;
        if(!entry.is_directory(entry_ec)||entry_ec)continue;
        const auto node_name=entry.path().filename().string();
        uint32_t node_index{};
        const auto [node_end,node_err]=std::from_chars(node_name.data(),node_name.data()+node_name.size(),node_index);
        if(node_err!=std::errc{}||node_end!=node_name.data()+node_name.size())continue;
        std::ifstream gid_f(entry.path()/"gpu_id");
        uint64_t gpu_id=0;
        if(!(gid_f>>gpu_id)||!gpu_id||gpu_id>UINT32_MAX)continue;

        abi::GpuTopology topo{};
        topo.node_index=node_index;
        topo.gpu_id=uint32_t(gpu_id);
        std::ifstream prop_f(entry.path()/"properties");
        struct Property {std::string_view name;uint32_t* value;bool required;bool seen=false;};
        std::array<Property,11> fields{{
            {"drm_render_minor",&topo.drm_render_minor,true},
            {"gfx_target_version",&topo.gfx_target_version,true},
            {"simd_count",&topo.simd_count,true},
            {"simd_per_cu",&topo.simd_per_cu,true},
            {"max_waves_per_simd",&topo.max_waves_per_simd,true},
            {"array_count",&topo.array_count,false},
            {"simd_arrays_per_engine",&topo.simd_arrays_per_engine,false},
            {"cu_per_simd_array",&topo.cu_per_simd_array,false},
            {"lds_size_in_kb",&topo.lds_size_in_kb,false},
            {"max_slots_scratch_cu",&topo.max_slots_scratch_cu,false},
            {"num_xcc",&topo.num_xcc,false}}};
        std::string line;
        bool invalid=false;
        while(std::getline(prop_f,line)) {
            std::istringstream row(line);
            std::string key;
            row>>key;
            for(auto& f:fields) {
                if(key!=f.name)continue;
                uint64_t value{};
                std::string trailing;
                if(!(row>>value)||value>UINT32_MAX||(row>>trailing)){invalid=true;break;}
                // Older single-XCC nodes can report zero (or omit it).
                // Keep the existing gfx1101 single-XCC interpretation.
                if(key=="num_xcc"&&value==0)value=1;
                if(f.seen&&*f.value!=value){invalid=true;break;}
                *f.value=uint32_t(value);f.seen=true;
                break;
            }
            if(invalid)break;
        }
        for(const auto& f:fields)if(f.required&&!f.seen)invalid=true;
        if(invalid||prop_f.bad()||topo.gfx_target_version!=abi::kGfx1101TargetVersion||
           topo.drm_render_minor<128u||!abi::compute_gfx1101_cwsr(topo).total_alloc_size)continue;

        // Older kernels may not expose the optional IP discovery tree.
        // Retain that fallback, but a present numeric identity must be
        // complete and compatible with the native command formats.
        bool invalid_ip=false;
        auto read_ip=[&](std::string_view block,bool used) -> abi::IpVersion {
            abi::IpVersion ip{};
            const fs::path p=fs::path(drm_root)/("renderD"+std::to_string(topo.drm_render_minor))
                /"device"/"ip_discovery"/"die"/"0"/block/"0";
            std::error_code ip_ec;
            if(!fs::exists(p,ip_ec)) {
                if(used&&ip_ec)invalid_ip=true;
                return ip;
            }
            uint64_t major{},minor{},revision{};
            if(!(std::ifstream(p/"major")>>major)||!(std::ifstream(p/"minor")>>minor)||
               !(std::ifstream(p/"revision")>>revision)||major>UINT32_MAX||minor>UINT32_MAX||revision>UINT32_MAX||
               (used&&major==0)) {
                if(used)invalid_ip=true;
                return ip;
            }
            return abi::IpVersion{uint32_t(major),uint32_t(minor),uint32_t(revision)};
        };
        topo.gc=read_ip("GC",true);
        topo.sdma0=read_ip("SDMA0",true);
        topo.nbif=read_ip("NBIF",false);
        if(invalid_ip||(topo.gc.major&&(topo.gc.major!=11||topo.gc.minor!=0||topo.gc.revision>4))||
           (topo.sdma0.major&&topo.sdma0.major!=6))continue;
        return topo;
    }
    if(ec)return make_error(KfdErrc::SysfsParseError,ec.value(),"KFD topology directory enumeration failed");
    return make_error(KfdErrc::NoGfx1101Found,0,"No valid AMD RX 7800 XT (gfx1101) KFD topology found");
}

// The CLI, desktop and older launch scripts use different cap names.
// Enforce the tightest explicit limit even on direct launches.
[[nodiscard]] inline Result<uint64_t> requested_vram_cap_mib(auto getenv_fn) {
    uint64_t cap = abi::kVramCapHeadlessMiB;
    for (auto key : {"STRATA_HIP_SAFE_CAP_MIB", "STRATA_VRAM_CAP_MIB", "STRATA_SAFE_HIP_CAP_MIB"}) {
        const auto value = vram_cap_mib(getenv_fn(key));
        if (!value) {
            return make_error(KfdErrc::VramCapExceeded, EINVAL,
                std::string(key) + " must be an integer in [1, " +
                std::to_string(abi::kVramCapHeadlessMiB) + "]");
        }
        cap = std::min(cap, *value);
    }
    const auto* profile = getenv_fn("STRATA_OS_PROFILE");
    const auto* display = getenv_fn("STRATA_DGPU_DISPLAY");
    std::string flag(display ? display : "");
    for (auto& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if ((profile && std::string_view(profile) == "linux_rocm_display") ||
        flag == "1" || flag == "true" || flag == "yes" || flag == "on") {
        cap = std::min<uint64_t>(cap, abi::kVramCapDisplayMiB);
    }
    return cap;
}

// A desktop session may be driven by the Ryzen iGPU. Match connectors
// through the selected KFD node's render minor, including multi-digit cards.
[[nodiscard]] inline bool display_on_render_device(
        uint32_t minor, const std::filesystem::path& drm = "/sys/class/drm") {
    namespace fs = std::filesystem;
    const auto nodes = drm / ("renderD" + std::to_string(minor)) / "device" / "drm";
    std::error_code ec;
    for (fs::directory_iterator it(nodes, ec), end; it != end; it.increment(ec)) {
        const auto card = it->path().filename().string();
        if (!card.starts_with("card") || card.size() == 4 ||
            card.find_first_not_of("0123456789", 4) != std::string::npos) continue;
        const auto prefix = card + "-";
        for (fs::directory_iterator entry(drm, ec); entry != end; entry.increment(ec)) {
            const auto name = entry->path().filename().string();
            if (!name.starts_with(prefix)) continue;
            // Virtual DRM writeback connectors (e.g. card1-Writeback-1) always report "unknown"
            // even on headless dGPUs where every physical output is disconnected.
            if (name.compare(prefix.size(), 9, "Writeback") == 0) continue;
            std::string state;
            if (!(std::ifstream(entry->path() / "status") >> state) || state != "disconnected")
                return true;
        }
        if (ec) return true;
    }
    // With no DRM mapping, keep the supplied profile and manual limits.
    return false;
}

// Hybrid adaptive waiter:
// - Decode / short verify: short user-space spin on coherent GTT seq word (0 syscall, ~1-2 us).
// - Long prefill: sleep between sequence checks. No KFD signal event is used.
inline bool spin_wait_gtt_seq(const volatile uint32_t* seq_ptr, uint32_t target_seq,
                              uint32_t max_spins) noexcept {
    if (seq_ptr == nullptr) return false;
    auto load_seq = [&]() noexcept -> uint32_t {
        return __atomic_load_n(const_cast<const uint32_t*>(seq_ptr), __ATOMIC_ACQUIRE);
    };
    constexpr uint32_t kFastSpinCap = 8192u;
    const uint32_t fast_spins = max_spins < kFastSpinCap ? max_spins : kFastSpinCap;
    for (uint32_t i = 0; i < fast_spins; ++i) {
        if (static_cast<int32_t>(load_seq() - target_seq) >= 0) {
            return true;
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    if (max_spins > fast_spins) {
        // Wall-clock bounded sleep (cap at 5s) so huge max_spins never hangs for 24-48s.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        const uint32_t sleep_iters = (max_spins - fast_spins) / 1024u + 1u;
        for (uint32_t i = 0; i < sleep_iters; ++i) {
            if (static_cast<int32_t>(load_seq() - target_seq) >= 0) {
                return true;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            ::usleep(50u);
        }
    }
    return static_cast<int32_t>(load_seq() - target_seq) >= 0;
}

#if STRATA_HAS_LINUX_KFD_IOCTL_H

// Unique confirmed KFD BO allocations. Aliases/slices do not allocate. Keep
// a failed retirement charged; do not charge reservations before the ioctl.
struct KfdOwnedBytes {
    uint64_t live{}, phase_peak{};
    bool known{true};
    constexpr void acquire(uint64_t bytes) noexcept {
        if(!known||bytes>UINT64_MAX-live){known=false;return;}
        live+=bytes;phase_peak=std::max(phase_peak,live);
    }
    constexpr void retire(uint64_t bytes) noexcept {
        if(!known||bytes>live){known=false;return;}
        live-=bytes;
    }
    constexpr void next_phase() noexcept {phase_peak=live;}
};
struct KfdBuffer {
    uint64_t     gpu_va{0};
    uint64_t     handle{0};
    uint64_t     size{0};
    void*        host_ptr{nullptr};
    MemoryDomain domain{MemoryDomain::VramData};
    bool         mapped_to_gpu{false};
    bool         cpu_mapped{false};
};

// Retirement is ordered and resumable. Only a confirmed GPU unmap,
// restored CPU reservation, and successful driver free permit the VA
// range and VRAM charge to be returned. Failed calls retain ownership.
template<class Unmap,class Restore,class Free,class Release>
[[nodiscard]] bool retire_kfd_buffer(KfdBuffer& b,Unmap&& unmap,Restore&& restore,
        Free&& free,Release&& release) noexcept {
    if(!b.handle)return !b.gpu_va&&!b.size&&!b.host_ptr&&!b.cpu_mapped&&!b.mapped_to_gpu;
    if(b.mapped_to_gpu) {
        if(!unmap(b))return false;
        b.mapped_to_gpu=false;
    }
    if(b.cpu_mapped) {
        const bool restored=restore(b);
        b.host_ptr=nullptr;
        if(!restored)return false;
        b.cpu_mapped=false;
    }
    if(!free(b))return false;
    release(b);
    b={};
    return true;
}

struct SdmaRing {
    uint32_t*          ring_dw{nullptr};
    uint32_t           ring_mask_dw{0};
    volatile uint64_t* wptr_mem{nullptr};
    volatile uint64_t* doorbell64{nullptr};
    uint64_t           put_dw{0};
    const volatile uint64_t* rptr_mem{nullptr}; // SDMA read cursor in bytes
    bool bulk_copy{false};

    // Submits count_dw DWORDs already written at ring_dw[(put_dw + i) & ring_mask_dw]
    // or copies from a linear CommandWriter buffer into the circular SDMA v6 ring.
    // Note: SDMA v6 wptr & doorbell are in BYTES (put_dw * 4), unlike Compute PM4 (DWORDs).
    [[nodiscard]] bool submit_dwords(const uint32_t* src_dw,uint32_t count_dw) noexcept {
        const uint64_t capacity=uint64_t(ring_mask_dw)+1u;
        if(!ring_dw||!wptr_mem||!doorbell64||!src_dw||!count_dw||
           (capacity&(capacity-1u))||count_dw>capacity||put_dw>UINT64_MAX/4u-count_dw)
            return false;
        if(rptr_mem) {
            const uint64_t read_bytes=__atomic_load_n(rptr_mem,__ATOMIC_ACQUIRE);
            if(read_bytes&3u)return false;
            const uint64_t used=(put_dw-read_bytes/4u)&ring_mask_dw;
            if(count_dw>uint64_t(ring_mask_dw)-used)return false;
        }
        const uintptr_t source=reinterpret_cast<uintptr_t>(src_dw);
        const uintptr_t target=reinterpret_cast<uintptr_t>(ring_dw);
        const uint64_t source_bytes=uint64_t(count_dw)*sizeof(uint32_t);
        const uint64_t ring_bytes=capacity*sizeof(uint32_t);
        const bool disjoint=source<=target ? target-source>=source_bytes:source-target>=ring_bytes;
        if(bulk_copy&&disjoint&&source_bytes<=UINTPTR_MAX-source&&ring_bytes<=UINTPTR_MAX-target) {
            const auto begin=put_dw&ring_mask_dw;
            const auto first=std::min<uint64_t>(count_dw,capacity-begin);
            std::memcpy(ring_dw+begin,src_dw,first*sizeof(uint32_t));
            if(first<count_dw)std::memcpy(ring_dw,src_dw+first,(count_dw-first)*sizeof(uint32_t));
            put_dw+=count_dw;
        }else {
            // Preserve the original behavior for prewritten/aliased input.
            for(uint32_t i=0;i<count_dw;++i)ring_dw[put_dw++&ring_mask_dw]=src_dw[i];
        }
        const uint64_t put_bytes = put_dw * 4ull;
        std::atomic_thread_fence(std::memory_order_release);
        *wptr_mem   = put_bytes;
#if defined(__x86_64__)
        __builtin_ia32_sfence();
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        *doorbell64 = put_bytes;
        return true;
    }
};

struct KfdQueue {
    uint32_t           queue_id{0};
    uint32_t           queue_type{abi::kQueueTypeCompute};
    uint32_t           ring_size_bytes{0};
    KfdBuffer          ring_buf{};
    KfdBuffer          eop_buf{};
    KfdBuffer          cwsr_buf{};
    KfdBuffer          ptr_buf{};
    void*              doorbell_mmap{nullptr};
    uint64_t           doorbell_mmap_size{0};
    volatile uint64_t* doorbell64{nullptr};
    volatile uint64_t* wptr{nullptr};
    volatile uint64_t* rptr{nullptr};
    uint64_t           raw_doorbell_offset{0};
    bool               active{false};

    [[nodiscard]] pm4::ComputeRing as_compute_ring() const noexcept {
        return pm4::ComputeRing{
            .ring_dw      = static_cast<uint32_t*>(ring_buf.host_ptr),
            .ring_mask_dw = (ring_size_bytes / 4u) - 1u,
            .wptr_mem     = wptr,
            .doorbell64   = doorbell64,
            .put_dw       = 0ull,
            .rptr_mem     = rptr,
        };
    }

    [[nodiscard]] SdmaRing as_sdma_ring() const noexcept {
        return SdmaRing{
            .ring_dw      = static_cast<uint32_t*>(ring_buf.host_ptr),
            .ring_mask_dw = (ring_size_bytes / 4u) - 1u,
            .wptr_mem     = wptr,
            .doorbell64   = doorbell64,
            .put_dw       = 0ull,
            .rptr_mem     = rptr,
            .bulk_copy    = []{const char* v=std::getenv("STRATA_KFD_SDMA_BULK_RING");return v&&std::string_view(v)=="1";}(),
        };
    }
};

// KFD encodes mmap type/gpu metadata in the high bits of doorbell_offset;
// only the low in-window byte offset must be 8-byte aligned and hold one u64.
[[nodiscard]] constexpr bool valid_kfd_doorbell_offset(uint64_t doorbell_offset) noexcept {
    constexpr uint64_t kWin = abi::kDoorbellWindowBytes;
    const uint64_t in_off = doorbell_offset & (kWin - 1ull);
    return (in_off & 7ull) == 0ull && in_off <= kWin - sizeof(uint64_t);
}

// Stop the queue before freeing *any* resource it may reference. A
// failed destroy is not proof of retirement; leave the entire queue live.
template<class Stop,class UnmapDoorbell,class FreeBuffer>
[[nodiscard]] bool retire_kfd_queue(KfdQueue& q,Stop&& stop,UnmapDoorbell&& unmap_doorbell,
        FreeBuffer&& free_buffer) noexcept {
    if(q.active) {
        if(!stop(q))return false;
        q.active=false;
    }
    if(q.doorbell_mmap) {
        if(!unmap_doorbell(q))return false;
        q.doorbell_mmap=nullptr;
        q.doorbell_mmap_size=0;
    }
    q.doorbell64=nullptr;
    q.wptr=q.rptr=nullptr;
    bool ok=true;
    for(auto* b:{&q.ptr_buf,&q.cwsr_buf,&q.eop_buf,&q.ring_buf})
        if(!free_buffer(*b))ok=false;
    if(ok)q={};
    return ok;
}

struct ProcessApertures {
    uint64_t lds_base{0};
    uint64_t lds_limit{0};
    uint64_t scratch_base{0};
    uint64_t scratch_limit{0};
    uint64_t gpuvm_base{0};
    uint64_t gpuvm_limit{0};
};

// Pure C++23 Linux /dev/kfd + /dev/dri/renderD* direct driver (0 HIP, 0 ROCr).
class KfdDriver {
public:
    KfdDriver()=default;
    ~KfdDriver() {
        // In the fail-closed quarantine path retain the VA mapping until
        // the driver descriptors have been closed. No unconfirmed resource
        // is recycled while an active queue can still address it.
        kfd_fd_.reset();
        drm_fd_.reset();
    }
    KfdDriver(const KfdDriver&) = delete;
    KfdDriver& operator=(const KfdDriver&) = delete;

    static Result<std::unique_ptr<KfdDriver>> open(
        uint64_t vram_cap_bytes = abi::kVramCapHeadlessMiB << 20) {
        const auto requested = requested_vram_cap_mib(std::getenv);
        if (!requested) return Unexpected(requested.error());
        vram_cap_bytes = std::min(vram_cap_bytes, *requested << 20);
        auto topo = discover_gfx1101_topology();
        if (!topo) return Unexpected(topo.error());

        // Snapshot before our first KFD allocation. The arena, split planner
        // and optional head screen must all use the same remaining budget.
        const auto device_path = "/sys/class/drm/renderD" + std::to_string(topo->drm_render_minor)
                                 + "/device/";
        const auto usage_path = device_path + "mem_info_vram_used";
        const auto total_path = device_path + "mem_info_vram_total";
        uint64_t resident = 0, physical_total = 0;
        if (!(std::ifstream(usage_path) >> resident)) {
            return make_error(KfdErrc::SysfsParseError, 0, "Cannot read " + usage_path);
        }
        if (!(std::ifstream(total_path) >> physical_total) || !physical_total) {
            return make_error(KfdErrc::SysfsParseError, 0, "Cannot read " + total_path);
        }
        vram_cap_bytes = std::min(vram_cap_bytes, physical_total);
        if (display_on_render_device(topo->drm_render_minor)) {
            vram_cap_bytes = std::min<uint64_t>(vram_cap_bytes, abi::kVramCapDisplayMiB << 20);
        }
        vram_cap_bytes = available_vram_budget(vram_cap_bytes, resident);
        if (!vram_cap_bytes) {
            return make_error(KfdErrc::VramCapExceeded, 0, "Resident VRAM already reaches the configured cap");
        }

        auto drv = std::unique_ptr<KfdDriver>(new KfdDriver());
        drv->topo_ = *topo;
        drv->resident_bytes_ = resident;

        int kfd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd < 0) {
            return make_error(KfdErrc::OpenFailed, errno, "Failed to open /dev/kfd");
        }
        drv->kfd_fd_.reset(kfd);

        kfd_ioctl_get_version_args ver{};
        if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_GET_VERSION, &ver) != 0) {
            return make_error(KfdErrc::IoctlFailed, errno, "AMDKFD_IOC_GET_VERSION failed");
        }
        drv->kfd_major_ = ver.major_version;
        drv->kfd_minor_ = ver.minor_version;
        if (ver.major_version != 1u || ver.minor_version < 11u) {
            return make_error(KfdErrc::UnsupportedKfdVersion, 0, "Unsupported KFD ioctl version");
        }

        const std::string render_path =
            "/dev/dri/renderD" + std::to_string(drv->topo_.drm_render_minor);
        int drm = ::open(render_path.c_str(), O_RDWR | O_CLOEXEC);
        if (drm < 0) {
            return make_error(KfdErrc::OpenFailed, errno, "Failed to open " + render_path);
        }
        drv->drm_fd_.reset(drm);

        kfd_ioctl_acquire_vm_args acq{};
        acq.drm_fd = static_cast<uint32_t>(drv->drm_fd_.get());
        acq.gpu_id = drv->topo_.gpu_id;
        if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_ACQUIRE_VM, &acq) != 0) {
            return make_error(KfdErrc::IoctlFailed, errno, "AMDKFD_IOC_ACQUIRE_VM failed");
        }

        // Query process apertures (LDS/Scratch/GPUVM bases) BEFORE/AFTER ACQUIRE_VM
        kfd_ioctl_get_process_apertures_new_args ap_count{};
        ap_count.kfd_process_device_apertures_ptr = 0;
        ap_count.num_of_nodes = 0;
        if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_count) == 0 &&
            ap_count.num_of_nodes > 0) {
            std::vector<kfd_process_device_apertures> aps(ap_count.num_of_nodes);
            kfd_ioctl_get_process_apertures_new_args ap_args{};
            ap_args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(aps.data());
            ap_args.num_of_nodes = ap_count.num_of_nodes;
            if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) == 0) {
                for (uint32_t i = 0; i < ap_args.num_of_nodes && i < aps.size(); ++i) {
                    if (aps[i].gpu_id == drv->topo_.gpu_id) {
                        drv->apertures_ = ProcessApertures{
                            .lds_base      = aps[i].lds_base,
                            .lds_limit     = aps[i].lds_limit,
                            .scratch_base  = aps[i].scratch_base,
                            .scratch_limit = aps[i].scratch_limit,
                            .gpuvm_base    = aps[i].gpuvm_base,
                            .gpuvm_limit   = aps[i].gpuvm_limit,
                        };
                        break;
                    }
                }
            }
        }

        // Match ROCm 10.2 (Linux 7.0 KFD v1.22):
        // default=NONCOHERENT, alternate=COHERENT spanning [0x200000, 0x800000000000)
        // plus RUNTIME_ENABLE(mode_mask=1). Without alternate_aperture, GFX11 CPF hits
        // PERMISSION_FAULTS=0x3 on GTT wptr polling.
        auto res = drv->arena_.reserve(vram_cap_bytes);
        if (!res) return Unexpected(res.error());
        drv->arena_.set_va_reuse(va_reuse_enabled(std::getenv("STRATA_KFD_VA_REUSE")));

        // Split cache policy cleanly:
        //   - default_policy   = NONCOHERENT (MTYPE_NC: full 64 MiB MALL + GL2 on all VRAM & HSACO!)
        //   - alternate_policy = COHERENT    (ONLY on the 4 GiB GTT slab: rings, wptr, GttControlSlot, KernargArena!)
        kfd_ioctl_set_memory_policy_args pol{};
        pol.gpu_id                  = drv->topo_.gpu_id;
        pol.default_policy          = KFD_IOC_CACHE_POLICY_NONCOHERENT;
        pol.alternate_policy        = KFD_IOC_CACHE_POLICY_COHERENT;
        pol.alternate_aperture_base = drv->arena_.gtt_base();
        pol.alternate_aperture_size = drv->arena_.gtt_size();
        if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_SET_MEMORY_POLICY, &pol) != 0) {
            return make_error(KfdErrc::IoctlFailed, errno, "AMDKFD_IOC_SET_MEMORY_POLICY failed");
        }

        if (drv->kfd_major_ > 1u || (drv->kfd_major_ == 1u && drv->kfd_minor_ >= 14u)) {
            kfd_ioctl_runtime_enable_args rte{};
            rte.mode_mask = 1u;
            if (::ioctl(drv->kfd_fd_.get(), AMDKFD_IOC_RUNTIME_ENABLE, &rte) != 0) {
                return make_error(KfdErrc::IoctlFailed, errno, "AMDKFD_IOC_RUNTIME_ENABLE failed");
            }
        }

        return drv;
    }

    [[nodiscard]] const abi::GpuTopology& topology() const noexcept { return topo_; }
    [[nodiscard]] const ProcessApertures& apertures() const noexcept { return apertures_; }
    [[nodiscard]] uint32_t kfd_major() const noexcept { return kfd_major_; }
    [[nodiscard]] uint32_t kfd_minor() const noexcept { return kfd_minor_; }
    [[nodiscard]] uint64_t resident_bytes() const noexcept { return resident_bytes_; }
    [[nodiscard]] uint64_t vram_used_bytes() const noexcept { return arena_.vram_used_bytes(); }
    [[nodiscard]] uint64_t vram_cap_bytes() const noexcept { return arena_.vram_cap_bytes(); }
    [[nodiscard]] bool cleanup_failed() const noexcept { return cleanup_failed_; }

    struct OwnerSnapshot {KfdOwnedBytes vram,gtt;};
    [[nodiscard]] OwnerSnapshot finish_owner_phase() noexcept {
        const OwnerSnapshot r{owned_vram_,owned_gtt_};
        owned_vram_.next_phase();owned_gtt_.next_phase();return r;
    }
    Result<KfdBuffer> alloc_buffer(MemoryDomain domain, uint64_t bytes,
                                   bool cpu_map = false,
                                   uint64_t align = abi::kGpuPageSize,
                                   bool executable = false,
                                   bool zero_init = true) {
        if(cleanup_failed_)return make_error(KfdErrc::ArenaBusy,0,"KFD resource retirement failed; allocations disabled");
        const uint64_t sz = abi::align_up(bytes, abi::kGpuPageSize);
        auto va_res = arena_.alloc_va(domain, bytes, align);
        if (!va_res) return Unexpected(va_res.error());

        uint32_t flags = abi::kAllocWritable | abi::kAllocNoSubstitute;
        if (executable) flags |= abi::kAllocExecutable;
        switch (domain) {
            case MemoryDomain::VramData:
                flags |= abi::kAllocVram;
                if (cpu_map) flags |= abi::kAllocPublic;
                break;
            case MemoryDomain::GttCoherent:
                // Match ROCm 10.2 GTT flags (0x96000002 / 0xd6000002; do NOT set PUBLIC on GTT)
                flags |= abi::kAllocGtt | abi::kAllocCoherent | abi::kAllocUncached;
                break;
            case MemoryDomain::ExecutableHsaco:
                flags |= abi::kAllocVram | abi::kAllocPublic | abi::kAllocExecutable;
                break;
            case MemoryDomain::ScratchRing:
                flags |= abi::kAllocVram;
                break;
        }

        kfd_ioctl_alloc_memory_of_gpu_args alloc{};
        alloc.va_addr = *va_res;
        alloc.size    = sz;
        alloc.gpu_id  = topo_.gpu_id;
        alloc.flags   = flags;
        if (::ioctl(kfd_fd_.get(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) != 0) {
            const int saved_errno = errno;
            arena_.release_va(domain, *va_res, sz);
            if (uses_vram(domain) && !arena_.release_vram_accounting(sz)) {
                cleanup_failed_=true;
            }
            return make_error(KfdErrc::IoctlFailed, saved_errno, "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed");
        }

        (uses_vram(domain)?owned_vram_:owned_gtt_).acquire(sz);
        KfdBuffer buf{};
        buf.gpu_va = *va_res;
        buf.handle = alloc.handle;
        buf.size   = sz;
        buf.domain = domain;

        // CRITICAL: mmap(MAP_FIXED) on drm_fd BEFORE AMDKFD_IOC_MAP_MEMORY_TO_GPU (matches libhsakmt).
        // Even non-CPU-mapped VRAM BOs (eop_buf, cwsr_buf) must be backed by a DRM VMA (PROT_NONE)
        // so KFD/MES ioctls and mmu_notifier see the exact DRM BO VMA.
        {
            const int prot = cpu_map ? (PROT_READ | PROT_WRITE) : PROT_NONE;
            // MAP_FIXED can discard a reservation before failing. Once a
            // fixed replacement is attempted, retirement MUST restore the
            // PROT_NONE arena span before making its VA reusable.
            buf.cpu_mapped=true;
            void* p = ::mmap(reinterpret_cast<void*>(buf.gpu_va), sz,
                             prot, MAP_SHARED | MAP_FIXED,
                             drm_fd_.get(), static_cast<off_t>(alloc.mmap_offset));
            if (p == MAP_FAILED) {
                const int saved_errno = errno;
                free_buffer(buf);
                return make_error(KfdErrc::MmapFailed, saved_errno, "DRM mmap_offset MAP_FIXED failed");
            }
            buf.host_ptr   = cpu_map ? p : nullptr;
            if (cpu_map && zero_init) {
                std::memset(buf.host_ptr, 0, sz);
            }
        }

        uint32_t dev_id = topo_.gpu_id;
        kfd_ioctl_map_memory_to_gpu_args map_args{};
        map_args.handle               = buf.handle;
        map_args.device_ids_array_ptr = reinterpret_cast<uint64_t>(&dev_id);
        map_args.n_devices            = 1u;
        map_args.n_success            = 0u;
        const int map_rc = ::ioctl(kfd_fd_.get(), AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args);
        if (map_rc != 0 || map_args.n_success != 1u) {
            const int saved_errno = map_rc == 0 ? EIO : errno;
            buf.mapped_to_gpu = map_args.n_success == 1u;
            free_buffer(buf);
            return make_error(KfdErrc::IoctlFailed, saved_errno, "AMDKFD_IOC_MAP_MEMORY_TO_GPU failed");
        }
        buf.mapped_to_gpu = true;
        return buf;
    }

    bool free_buffer(KfdBuffer& buf) noexcept {
        // A still-live queue can reference arbitrary buffers, not only its
        // ring. Quarantine all further allocations and frees after an
        // unconfirmed queue stop; process/driver teardown owns the resources.
        if(unsafe_queue_)return false;
        const auto unmap=[&](const KfdBuffer& b) {
            uint32_t dev_id=topo_.gpu_id;
            kfd_ioctl_unmap_memory_from_gpu_args args{};
            args.handle=b.handle;
            args.device_ids_array_ptr=reinterpret_cast<uint64_t>(&dev_id);
            args.n_devices=1u;
            if(::ioctl(kfd_fd_.get(),AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,&args)!=0)return false;
            if(args.n_success!=1u){errno=EIO;return false;}
            return true;
        };
        const auto restore=[](const KfdBuffer& b) {
            void* p=::mmap(reinterpret_cast<void*>(b.gpu_va),b.size,PROT_NONE,
                MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE|MAP_FIXED,-1,0);
            return p!=MAP_FAILED&&reinterpret_cast<uint64_t>(p)==b.gpu_va;
        };
        const auto free=[&](const KfdBuffer& b) {
            kfd_ioctl_free_memory_of_gpu_args args{};
            args.handle=b.handle;
            return ::ioctl(kfd_fd_.get(),AMDKFD_IOC_FREE_MEMORY_OF_GPU,&args)==0;
        };
        bool ledger_ok=true;
        const auto release=[&](const KfdBuffer& b) {
            (uses_vram(b.domain)?owned_vram_:owned_gtt_).retire(b.size);
            if(uses_vram(b.domain)&&!arena_.release_vram_accounting(b.size)) {
                ledger_ok=false;
                cleanup_failed_=true; // physical BO is gone, but ledger is inconsistent
                std::fprintf(stderr,"[FAIL] KFD VRAM charge mismatch; VA range quarantined\n");
                return;
            }
            arena_.release_va(b.domain,b.gpu_va,b.size);
        };
        if(retire_kfd_buffer(buf,unmap,restore,free,release))return ledger_ok;
        cleanup_failed_=true;
        std::fprintf(stderr,"[FAIL] KFD buffer retirement incomplete; VA and VRAM charge retained (handle=%llu)\n",
            static_cast<unsigned long long>(buf.handle));
        return false;
    }

    Result<KfdQueue> create_compute_queue(uint32_t ring_size_bytes = 65536u,
                                          uint32_t priority = 7u) {
        if(ring_size_bytes<abi::kGpuPageSize||(ring_size_bytes&(ring_size_bytes-1u))||
           priority>KFD_MAX_QUEUE_PRIORITY)
            return make_error(KfdErrc::IoctlFailed,EINVAL,"Compute ring size/queue priority invalid");
        const auto cwsr_sz=abi::compute_gfx1101_cwsr(topo_);
        if(!cwsr_sz.total_alloc_size)return make_error(KfdErrc::UnsupportedGfxTarget,0,"Invalid gfx1101 CWSR geometry");
        KfdQueue q{};
        q.queue_type      = abi::kQueueTypeCompute;
        q.ring_size_bytes = ring_size_bytes;

        auto ring = alloc_buffer(MemoryDomain::GttCoherent, ring_size_bytes, true, abi::kGpuPageSize, true);
        if (!ring) return Unexpected(ring.error());
        q.ring_buf = *ring;

        auto eop = alloc_buffer(MemoryDomain::VramData, abi::kGpuPageSize, false, abi::kGpuPageSize, true);
        if (!eop) { destroy_queue(q); return Unexpected(eop.error()); }
        q.eop_buf = *eop;

        auto cwsr = alloc_buffer(MemoryDomain::VramData, cwsr_sz.total_alloc_size, false, abi::kGpuPageSize, true);
        if (!cwsr) { destroy_queue(q); return Unexpected(cwsr.error()); }
        q.cwsr_buf = *cwsr;

        auto ptrs = alloc_buffer(MemoryDomain::GttCoherent, abi::kGpuPageSize, true, abi::kHugePage2MiB);
        if (!ptrs) { destroy_queue(q); return Unexpected(ptrs.error()); }
        q.ptr_buf = *ptrs;

        q.wptr = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(q.ptr_buf.host_ptr) + 0);
        q.rptr = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(q.ptr_buf.host_ptr) + 64);

        kfd_ioctl_create_queue_args args{};
        args.ring_base_address        = q.ring_buf.gpu_va;
        args.write_pointer_address    = q.ptr_buf.gpu_va + 0ull;
        args.read_pointer_address     = q.ptr_buf.gpu_va + 64ull;
        args.ring_size                = ring_size_bytes;
        args.gpu_id                   = topo_.gpu_id;
        args.queue_type               = abi::kQueueTypeCompute;
        args.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE;
        args.queue_priority           = priority;
        args.eop_buffer_address       = q.eop_buf.gpu_va;
        args.eop_buffer_size          = q.eop_buf.size;
        args.ctx_save_restore_address = q.cwsr_buf.gpu_va;
        args.ctx_save_restore_size    = cwsr_sz.ctx_save_restore_size;
        args.ctl_stack_size           = cwsr_sz.ctl_stack_size;

        if (::ioctl(kfd_fd_.get(), AMDKFD_IOC_CREATE_QUEUE, &args) != 0) {
            const int saved_errno=errno;
            destroy_queue(q);
            return make_error(KfdErrc::IoctlFailed,saved_errno,"AMDKFD_IOC_CREATE_QUEUE (compute) failed");
        }
        q.queue_id = args.queue_id;
        q.active   = true;
        q.raw_doorbell_offset = args.doorbell_offset;

        auto db = map_doorbell(q, args.doorbell_offset);
        if (!db) { destroy_queue(q); return Unexpected(db.error()); }
        return q;
    }

    Result<KfdQueue> create_sdma_queue(uint32_t ring_size_bytes = 65536u) {
        if (ring_size_bytes < abi::kGpuPageSize || (ring_size_bytes & (ring_size_bytes - 1u)) != 0u) {
            return make_error(KfdErrc::IoctlFailed, EINVAL, "SDMA ring_size_bytes must be power-of-2 >= 4096");
        }
        KfdQueue q{};
        q.queue_type      = abi::kQueueTypeSdma;
        q.ring_size_bytes = ring_size_bytes;

        auto ring = alloc_buffer(MemoryDomain::GttCoherent, ring_size_bytes, true, abi::kGpuPageSize, true);
        if (!ring) return Unexpected(ring.error());
        q.ring_buf = *ring;

        auto ptrs = alloc_buffer(MemoryDomain::GttCoherent, abi::kGpuPageSize, true, abi::kHugePage2MiB);
        if (!ptrs) { destroy_queue(q); return Unexpected(ptrs.error()); }
        q.ptr_buf = *ptrs;

        q.wptr = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(q.ptr_buf.host_ptr) + 0);
        q.rptr = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(q.ptr_buf.host_ptr) + 64);

        kfd_ioctl_create_queue_args args{};
        args.ring_base_address     = q.ring_buf.gpu_va;
        args.write_pointer_address = q.ptr_buf.gpu_va + 0ull;
        args.read_pointer_address  = q.ptr_buf.gpu_va + 64ull;
        args.ring_size             = ring_size_bytes;
        args.gpu_id                = topo_.gpu_id;
        args.queue_type            = abi::kQueueTypeSdma;
        args.queue_percentage      = KFD_MAX_QUEUE_PERCENTAGE;
        args.queue_priority        = 7u;

        if (::ioctl(kfd_fd_.get(), AMDKFD_IOC_CREATE_QUEUE, &args) != 0) {
            const int saved_errno=errno;
            destroy_queue(q);
            return make_error(KfdErrc::IoctlFailed,saved_errno,"AMDKFD_IOC_CREATE_QUEUE (sdma) failed");
        }
        q.queue_id = args.queue_id;
        q.active   = true;
        q.raw_doorbell_offset = args.doorbell_offset;

        auto db = map_doorbell(q, args.doorbell_offset);
        if (!db) { destroy_queue(q); return Unexpected(db.error()); }
        return q;
    }

    bool destroy_queue(KfdQueue& q) noexcept {
        const auto stop=[&](const KfdQueue& queue) {
            kfd_ioctl_destroy_queue_args args{};
            args.queue_id=queue.queue_id;
            if(::ioctl(kfd_fd_.get(),AMDKFD_IOC_DESTROY_QUEUE,&args)==0)return true;
            unsafe_queue_=true;
            return false;
        };
        const auto unmap=[](const KfdQueue& queue) {
            return ::munmap(queue.doorbell_mmap,queue.doorbell_mmap_size)==0;
        };
        if(retire_kfd_queue(q,stop,unmap,[&](KfdBuffer& b){return free_buffer(b);}))return true;
        cleanup_failed_=true;
        std::fprintf(stderr,"[FAIL] KFD queue retirement incomplete; resources quarantined (queue=%u)\n",q.queue_id);
        return false;
    }

private:
    Result<void> map_doorbell(KfdQueue& q, uint64_t doorbell_offset) noexcept {
        constexpr uint64_t kWin = abi::kDoorbellWindowBytes; // 0x2000 (8 KiB)
        const uint64_t base_off = doorbell_offset & ~(kWin - 1ull);
        const uint64_t in_off   = doorbell_offset & (kWin - 1ull);
        if(!valid_kfd_doorbell_offset(doorbell_offset))
            return make_error(KfdErrc::MmapFailed,EINVAL,"Invalid KFD doorbell offset");
        void* p = ::mmap(nullptr, kWin, PROT_READ | PROT_WRITE, MAP_SHARED,
                         kfd_fd_.get(), static_cast<off_t>(base_off));
        if (p == MAP_FAILED) {
            return make_error(KfdErrc::MmapFailed, errno, "Failed to mmap KFD doorbell window");
        }
        q.doorbell_mmap      = p;
        q.doorbell_mmap_size = kWin;
        q.doorbell64         = reinterpret_cast<volatile uint64_t*>(
            static_cast<uint8_t*>(p) + in_off);
        return {};
    }

    abi::GpuTopology topo_{};
    ProcessApertures apertures_{};
    UniqueFd         kfd_fd_{};
    UniqueFd         drm_fd_{};
    GpuVaArena       arena_{};
    KfdOwnedBytes    owned_vram_{}, owned_gtt_{};
    uint64_t         resident_bytes_{};
    uint32_t         kfd_major_{0};
    uint32_t         kfd_minor_{0};
    bool             cleanup_failed_{false};
    bool             unsafe_queue_{false};
};

#endif // STRATA_HAS_LINUX_KFD_IOCTL_H

} // namespace strata::kfd
