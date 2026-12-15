// src/core/pinned_impl.inl - internal reservation, env/device caches, and NUMA slice placement for pinned.cu.
// Included inside namespace strata::core by engine/src/core/pinned.cu.

namespace {

constexpr uint64_t kSharedArenaHeaderBytes = 4096;
constexpr char kSharedArenaMagic[16] = "STRATA-ARENA-V1";

struct SharedArenaHeader {
    char magic[16];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t arena_bytes;
    uint64_t pack_hash;
    uint64_t reserved[4];
};
static_assert(sizeof(SharedArenaHeader) <= kSharedArenaHeaderBytes);

SharedArenaHeader make_shared_header(uint64_t bytes, uint64_t pack_hash) noexcept {
    SharedArenaHeader hdr{};
    std::memcpy(hdr.magic, kSharedArenaMagic, sizeof hdr.magic);
    hdr.version = 1;
    hdr.header_bytes = (uint32_t) kSharedArenaHeaderBytes;
    hdr.arena_bytes = bytes;
    hdr.pack_hash = pack_hash;
    return hdr;
}

#ifdef __linux__
bool has_numa_node1() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        v = (access("/sys/devices/system/node/node1", F_OK) == 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}
#endif

// Lock-free atomic environment variable caches (parsed via std::strtol).

[[maybe_unused]] bool env_no_largepages() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_NO_LARGEPAGES");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

[[maybe_unused]] bool env_numa_arena() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_NUMA_ARENA");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// 3-state cache: -1 = uninit, 0 = unset (nullptr), 1 = "0", 2 = non-zero ("1").
[[maybe_unused]] const char* env_no_arena_thp() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_NO_ARENA_THP");
        if (e == nullptr) v = 0;
        else if (e[0] == '0') v = 1;
        else v = 2;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 0 ? nullptr : (v == 1 ? "0" : "1");
}

[[maybe_unused]] bool env_arena_thp() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_ARENA_THP");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// Encoded STRATA_ARENA_PIN_GIB state:
//   INT_MIN = uninitialized
//   -4 = unset or empty
//   -3 = "none"
//   -2 = "auto"
//   -1 = set to negative integer (no register override, cap = -1)
//   >= 0 = parsed GiB cap via std::strtol (clamped to [0, INT_MAX])
constexpr int kPinEnvUnset = -4;
constexpr int kPinEnvNone  = -3;
constexpr int kPinEnvAuto  = -2;

[[maybe_unused]] int env_arena_pin_gib_state() noexcept {
    static std::atomic<int> cached{INT_MIN};
    int v = cached.load(std::memory_order_relaxed);
    if (v == INT_MIN) {
        const char* e = std::getenv("STRATA_ARENA_PIN_GIB");
        if (e == nullptr || *e == '\0') {
            v = kPinEnvUnset;
        } else if (std::strcmp(e, "none") == 0) {
            v = kPinEnvNone;
        } else if (std::strcmp(e, "auto") == 0) {
            v = kPinEnvAuto;
        } else {
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            if (end == e) {
                v = 0;
            } else if (errno == ERANGE || parsed > (long) INT_MAX) {
                v = INT_MAX;
            } else if (parsed < 0) {
                v = -1;
            } else {
                v = (int) parsed;
            }
        }
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

[[maybe_unused]] const char* env_arena_pin_gib() noexcept {
    const int s = env_arena_pin_gib_state();
    if (s == kPinEnvUnset) return nullptr;
    if (s == kPinEnvNone) return "none";
    if (s == kPinEnvAuto) return "auto";
    return "1";
}

// 3-state cache: -1 = uninit, 0 = unset (nullptr), 1 = "0", 2 = other non-null ("1").
[[maybe_unused]] const char* env_arena_lock() noexcept {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_ARENA_LOCK");
        if (e == nullptr) v = 0;
        else if (std::strcmp(e, "0") == 0) v = 1;
        else v = 2;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 0 ? nullptr : (v == 1 ? "0" : "1");
}

[[maybe_unused]] bool env_arena_lock_disabled() noexcept {
    const char* e = env_arena_lock();
    return e != nullptr && e[0] == '0' && e[1] == '\0';
}

// Lock-free atomic per-device cache for cudaGetDeviceProperties (avoids repeated driver/ROCm ioctls).
struct alignas(64) DevicePropSlot {
    std::atomic<int> state{0};   // 0 = empty, 1 = populating, 2 = ready
    cudaDeviceProp prop{};
};

[[maybe_unused]] bool cached_device_props(int dev, cudaDeviceProp& out) {
    constexpr int kMaxCachedDevices = 16;
    if (dev < 0 || dev >= kMaxCachedDevices) {
        return cudaGetDeviceProperties(&out, dev) == cudaSuccess;
    }
    static DevicePropSlot slots[kMaxCachedDevices];
    DevicePropSlot& slot = slots[dev];
    int s = slot.state.load(std::memory_order_acquire);
    if (s == 2) {
        out = slot.prop;
        return true;
    }
    int expected = 0;
    if (slot.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        cudaDeviceProp tmp{};
        if (cudaGetDeviceProperties(&tmp, dev) == cudaSuccess) {
            slot.prop = tmp;
            slot.state.store(2, std::memory_order_release);
            out = tmp;
            return true;
        }
        slot.state.store(0, std::memory_order_release);
        return false;
    }
    while ((s = slot.state.load(std::memory_order_acquire)) == 1) {
        std::this_thread::yield();
    }
    if (s == 2) {
        out = slot.prop;
        return true;
    }
    return cudaGetDeviceProperties(&out, dev) == cudaSuccess;
}

#ifdef _WIN32
// Shared-section views: MapViewOfFile address -> the section handle, so release() unmaps and closes instead of VirtualFree.
alignas(64) std::mutex g_views_mu;
std::map<void*, HANDLE> g_views;
#endif

#ifndef _WIN32
size_t pread_some(int fd, void* buf, size_t n, off_t off, bool& io_err) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    io_err = false;
    while (done < n) {
        const ssize_t r = pread(fd, p + done, n - done, off + (off_t) done);
        if (r < 0) {
            if (errno == EINTR) continue;
            io_err = true;
            return done;
        }
        if (r == 0) return done;
        done += (size_t) r;
    }
    return done;
}

bool pread_exact(int fd, void* buf, size_t n, off_t off) {
    bool io_err = false;
    return pread_some(fd, buf, n, off, io_err) == n && !io_err;
}

bool pwrite_exact(int fd, const void* buf, size_t n, off_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = pwrite(fd, p + done, n - done, off + (off_t) done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t) w;
    }
    return true;
}

// MemAvailable and, in a cgroup v2 group with a limit, the room left under it; ~0 when neither can be read
uint64_t free_ram_room() {
    uint64_t room = ~uint64_t{0};
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                room = (uint64_t) kb > UINT64_MAX / 1024ull ? UINT64_MAX : (uint64_t) kb * 1024ull;
                break;
            }
        }
        std::fclose(f);
    }
    char cg[512] = {0};
    if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (std::strncmp(line, "0::", 3) == 0) {
                std::snprintf(cg, sizeof cg, "%s", line + 3);
                break;
            }
        }
        std::fclose(f);
    }
    size_t cgl = std::strlen(cg);
    while (cgl > 0 && (cg[cgl - 1] == '\n' || cg[cgl - 1] == '\r')) cg[--cgl] = '\0';
    if (cgl > 0) {
        unsigned long long lim = 0, cur = 0;
        bool have_lim = false;
        char path[640];
        std::snprintf(path, sizeof path, "/sys/fs/cgroup%s/memory.max", cg);
        if (std::FILE* f = std::fopen(path, "r")) {
            have_lim = std::fscanf(f, "%llu", &lim) == 1;   // ("max" does not parse: no limit)
            std::fclose(f);
        }
        if (have_lim) {
            std::snprintf(path, sizeof path, "/sys/fs/cgroup%s/memory.current", cg);
            if (std::FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            room = std::min<uint64_t>(room, lim > cur ? (uint64_t) (lim - cur) : 0);
        }
    }
    return room;
}

// bytes in free blocks of 2 MiB or more (/proc/buddyinfo, order >= 9): what MADV_HUGEPAGE can get without compaction
uint64_t free_huge_bytes() {
    uint64_t total = 0;
    if (std::FILE* f = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            const char* z = std::strstr(line, "zone");
            if (z == nullptr) continue;
            const char* q = z + 4;
            while (*q == ' ') ++q;
            while (*q != '\0' && *q != ' ') ++q;   // the zone's name
            unsigned long long c[11] = {0};
            int n = 0;
            for (; n < 11; ++n) {
                char* e = nullptr;
                const unsigned long long v = std::strtoull(q, &e, 10);
                if (e == q) break;
                c[n] = v;
                q = e;
            }
            for (int o = 9; o < n; ++o) {
                const uint64_t unit = 4096ull << o;
                const uint64_t add = (uint64_t) c[o] > UINT64_MAX / unit ? UINT64_MAX : (uint64_t) c[o] * unit;
                total = add > UINT64_MAX - total ? UINT64_MAX : total + add;
            }
        }
        std::fclose(f);
    }
    return total;
}
#endif

#if defined(_WIN32)
// defined below (the Windows STRATA_NUMA_ARENA=1 slice placement): whether the placement can run on this host and
// pack - reserve() checks it before giving up large pages, so a host or pack it cannot serve keeps them.
bool numa_arena_usable(uint64_t bytes);
#endif

// A 2 MB-aligned reservation.  Large pages first, then the largest alignment the OS will give us for free.
// A non-empty shared_file instead maps one file whose first 4 KiB identify the pack and whose remaining bytes
// are the resident arena.  This shared-file layout is intended for tmpfs (/dev/shm); hugetlbfs would need
// hugepage-aligned file size and arena offset rather than the 4 KiB header layout used here.
void* reserve(uint64_t bytes, PageBacking& got, std::string& note, const std::string& shared_file,
              uint64_t shared_pack_hash, void*& mapping_base, uint64_t& mapping_bytes,
              bool numa_placeable) {
    mapping_base = nullptr;
    mapping_bytes = 0;

#ifdef _WIN32
    if (!shared_file.empty()) {
        // The shared arena on Windows is a named, pagefile-backed section (CreateFileMappingW) that every engine of the
        // replicas opens by name: "win:Local\\strata-replicas-<server pid>" (a name without the prefix is used as it is).
        // The first engine creates it at the full size, the others open it; it lives while any process holds a handle or
        // a view, so a replica that restarts joins the same pages.  The first 4 KiB are the same header as on Linux (the
        // pack hash, the size, the load state word); a new section is all zeros, so "no magic" means "nobody has been
        // here" - two engines that both find it empty write the same header.
        if (shared_pack_hash == 0) {
            note = "shared arena requires a nonzero pack hash";
            return nullptr;
        }
        if (bytes > UINT64_MAX - kSharedArenaHeaderBytes) {
            note = "shared arena size overflows its header";
            return nullptr;
        }
        const uint64_t file_bytes = bytes + kSharedArenaHeaderBytes;
        std::string nm = shared_file.rfind("win:", 0) == 0 ? shared_file.substr(4) : shared_file;
        std::wstring wname(nm.begin(), nm.end());
        // the section is committed memory (RAM plus pagefile) from the moment it exists: say so before taking it
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms) &&
            (file_bytes > UINT64_MAX - (2ull << 30) || file_bytes + (2ull << 30) > ms.ullAvailPageFile)) {
            HANDLE probe = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, wname.c_str());   // (already there: nothing new is committed)
            if (probe == nullptr) {
                note = "not enough free memory (RAM + pagefile) for the shared arena " + nm + ": it needs " +
                       std::to_string((unsigned long long) (file_bytes >> 20)) + " MiB and " +
                       std::to_string((unsigned long long) (ms.ullAvailPageFile >> 20)) + " MiB are available (2 GiB are kept back)";
                return nullptr;
            }
            CloseHandle(probe);
        }
        HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD) (file_bytes >> 32),
                                      (DWORD) (file_bytes & 0xffffffffu), wname.c_str());
        if (h == nullptr) {
            note = "cannot create shared arena section " + nm + ": Windows error " + std::to_string((unsigned long long) GetLastError());
            return nullptr;
        }
        void* view = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, 0);   // (0: the whole section, as big as it was created)
        if (view == nullptr) {
            const DWORD e = GetLastError();
            CloseHandle(h);
            note = "cannot map shared arena section " + nm + ": Windows error " + std::to_string((unsigned long long) e);
            return nullptr;
        }
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(view, &mbi, sizeof mbi) == 0 || (uint64_t) mbi.RegionSize < file_bytes) {
            UnmapViewOfFile(view);
            CloseHandle(h);
            note = "shared arena section " + nm + " is smaller than the " + std::to_string((unsigned long long) file_bytes) +
                   " B this engine needs (including its header)";
            return nullptr;
        }
        auto* hdr = static_cast<SharedArenaHeader*>(view);
        bool empty = true;
        for (char c : hdr->magic) empty = empty && c == 0;
        if (empty) {
            const SharedArenaHeader fresh = make_shared_header(bytes, shared_pack_hash);
            // fields after the magic first, the magic last: an engine that sees the magic sees a complete header (the
            // state word, reserved[0], stays zero)
            std::memcpy(reinterpret_cast<char*>(hdr) + sizeof fresh.magic, reinterpret_cast<char*>(&fresh) + sizeof fresh.magic,
                        sizeof fresh - sizeof fresh.magic);
            MemoryBarrier();
            std::memcpy(hdr->magic, fresh.magic, sizeof fresh.magic);
        } else {
            // (an engine that arrives in the instant between another one's header fields and its magic never sees a
            // half header: the magic is written last)
            if (std::memcmp(hdr->magic, kSharedArenaMagic, sizeof hdr->magic) != 0 || hdr->version != 1 ||
                hdr->header_bytes != kSharedArenaHeaderBytes || hdr->arena_bytes != bytes) {
                UnmapViewOfFile(view);
                CloseHandle(h);
                note = "shared arena section " + nm + " has an incompatible or missing header";
                return nullptr;
            }
            if (hdr->pack_hash != shared_pack_hash) {
                char b[256];
                std::snprintf(b, sizeof b, "shared arena %s was written for pack hash %016llx, expected %016llx", nm.c_str(),
                              (unsigned long long) hdr->pack_hash, (unsigned long long) shared_pack_hash);
                UnmapViewOfFile(view);
                CloseHandle(h);
                note = b;
                return nullptr;
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_views_mu);
            g_views[view] = h;
        }
        mapping_base = view;
        mapping_bytes = file_bytes;
        got = PageBacking::NormalPages;
        note = "shared section " + nm + " (pack hash checked)";
        return static_cast<uint8_t*>(view) + kSharedArenaHeaderBytes;
    }
    // MEM_LARGE_PAGES needs SeLockMemoryPrivilege.  Having it assigned to the account is not enough: the
    // PROCESS must enable it in its own token (AdjustTokenPrivileges) before VirtualAlloc, or the call fails.
    // An account without the assignment, or a failure to enable, leaves the process as it was: VirtualAlloc
    // then refuses and the 4 KB fallback below runs - that is the EXPECTED outcome on a desktop.
    {
        HANDLE tok = nullptr;
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
            TOKEN_PRIVILEGES tp{};
            tp.PrivilegeCount = 1;
            if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
                tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
            }
            CloseHandle(tok);
        }
    }
    // MEM_LARGE_PAGES needs SeLockMemoryPrivilege; a normal account does not have it and VirtualAlloc then
    // fails with ERROR_PRIVILEGE_NOT_HELD.  That is the EXPECTED outcome on a desktop, not an error.
    SIZE_T large = GetLargePageMinimum();
    // A/B switch: STRATA_NO_LARGEPAGES=1 skips the large-page attempt, same run, same boot.
    // STRATA_NUMA_ARENA=1 skips it too - but only when the slice placement can actually run (the switch set, a
    // native layout it can place, two NUMA nodes): a 2 MB large page cannot split a role across sockets (a
    // [gate | up | down] role is ~512-614 KiB), so per-slice placement needs 4 KB pages - the same reason the
    // Linux twin asks for MADV_NOHUGEPAGE.  A host or pack the placement cannot serve keeps its large pages.
    const bool no_largepages = env_no_largepages();
    const bool numa_arena = numa_placeable && numa_arena_usable(bytes);
    if (large > 0 && !no_largepages && !numa_arena &&
        bytes <= (uint64_t) (std::numeric_limits<SIZE_T>::max)() - (large - 1)) {
        // MEM_LARGE_PAGES requires an exact multiple of the large page size.
        const SIZE_T lbytes = (SIZE_T) (((SIZE_T) bytes + large - 1) / large * large);
        void* p = VirtualAlloc(nullptr, lbytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                               PAGE_READWRITE);
        if (p) {
            got = PageBacking::LargePages;
            note = "large pages (" + std::to_string((unsigned long long) large) + " B)";
            return p;
        }
        // 1450 (ERROR_NO_SYSTEM_RESOURCES) is the large-page pool saying no, 87 is a size that is not a
        // multiple of the minimum, 1314 is the privilege: without the byte count the three read as one bug.
        note = "large pages refused for " + std::to_string((unsigned long long) lbytes) + " B (GetLargePageMinimum=" +
               std::to_string((unsigned long long) large) + ", VirtualAlloc error " +
               std::to_string((unsigned long long) GetLastError()) + "); using 4 KB pages";
    } else if (numa_arena) {
        note = "large pages skipped (STRATA_NUMA_ARENA=1); using 4 KB pages";
    } else if (no_largepages) {
        note = "large pages skipped (STRATA_NO_LARGEPAGES); using 4 KB pages";
    } else {
        note = "this system has no large-page minimum; using 4 KB pages";
    }
    void* p = VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    got = PageBacking::NormalPages;
    return p;
#else
    if (!shared_file.empty()) {
        if (shared_pack_hash == 0) {
            note = "shared arena requires a nonzero pack hash";
            return nullptr;
        }
        const uint64_t max_file = std::min<uint64_t>((uint64_t) (std::numeric_limits<off_t>::max)(),
                                                     (uint64_t) (std::numeric_limits<size_t>::max)());
        if (bytes > max_file - kSharedArenaHeaderBytes) {
            note = "shared arena size overflows its header";
            return nullptr;
        }
        const uint64_t file_bytes = kSharedArenaHeaderBytes + bytes;
        const int fd = open(shared_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            note = "cannot open shared arena " + shared_file + ": " + std::strerror(errno);
            return nullptr;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            const int e = errno;
            close(fd);
            note = "cannot stat shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }

        const bool fresh = st.st_size == 0;
        if (fresh) {
            int ft_rc = 0;
            do { ft_rc = ftruncate(fd, (off_t) file_bytes); } while (ft_rc != 0 && errno == EINTR);
            if (ft_rc != 0) {
                const int e = errno;
                close(fd);
                note = "cannot size shared arena " + shared_file + ": " + std::strerror(e);
                return nullptr;
            }
            const SharedArenaHeader hdr = make_shared_header(bytes, shared_pack_hash);
            errno = 0;
            if (!pwrite_exact(fd, &hdr, sizeof hdr, 0)) {
                const int e = errno;
                close(fd);
                note = "cannot write shared arena header " + shared_file + ": " +
                       (e != 0 ? std::string(std::strerror(e)) : std::string("short write"));
                return nullptr;
            }
        } else {
            if (st.st_size < 0 || (uint64_t) st.st_size != file_bytes) {
                close(fd);
                note = "shared arena " + shared_file + " is " +
                       std::to_string((unsigned long long) st.st_size) + " B, expected " +
                       std::to_string((unsigned long long) file_bytes) + " B including its header";
                return nullptr;
            }
            SharedArenaHeader hdr{};
            bool got_header = pread_exact(fd, &hdr, sizeof hdr, 0);
            // the creator sizes the file first and writes the header right after: an engine that starts in that gap waits
            // for it (up to 10 s) instead of calling the file broken
            for (int w = 0; w < 100 && got_header &&
                                std::memcmp(hdr.magic, kSharedArenaMagic, sizeof hdr.magic) != 0 &&
                                hdr.magic[0] == 0 && hdr.magic[1] == 0; ++w) {
                usleep(100 * 1000);
                got_header = pread_exact(fd, &hdr, sizeof hdr, 0);
            }
            if (got_header && std::memcmp(hdr.magic, kSharedArenaMagic, sizeof hdr.magic) != 0 &&
                hdr.magic[0] == 0 && hdr.magic[1] == 0) {
                // Still no header after 10 s: creator died before writing it; initialize as creator would.
                hdr = make_shared_header(bytes, shared_pack_hash);
                got_header = pwrite_exact(fd, &hdr, sizeof hdr, 0);
            }
            if (!got_header ||
                std::memcmp(hdr.magic, kSharedArenaMagic, sizeof hdr.magic) != 0 ||
                hdr.version != 1 || hdr.header_bytes != kSharedArenaHeaderBytes || hdr.arena_bytes != bytes) {
                close(fd);
                note = "shared arena " + shared_file + " has an incompatible or missing header";
                return nullptr;
            }
            if (hdr.pack_hash != shared_pack_hash) {
                close(fd);
                char b[256];
                std::snprintf(b, sizeof b,
                              "shared arena %s was written for pack hash %016llx, expected %016llx",
                              shared_file.c_str(), (unsigned long long) hdr.pack_hash,
                              (unsigned long long) shared_pack_hash);
                note = b;
                return nullptr;
            }
        }

        // tmpfs: take the pages now (ftruncate only sets the length).  With /dev/shm too small the load would die with a bus
        // error part-way; here a full tmpfs is a plain error at start, for every engine that maps the file (pages already
        // taken cost nothing), and the server then starts its replicas with private copies.  A file on a disk stays sparse.
#ifdef __linux__
        {
            struct statfs sf{};
            if (fstatfs(fd, &sf) == 0 && (unsigned long) sf.f_type == 0x01021994ul) {
                // a memfd (or any tmpfs file not capped by a mount size) would take the RAM and then the OOM killer: check the
                // free RAM and the cgroup's room for the pages that are not there yet before taking them
                struct stat st2{};
                const uint64_t have = (fstat(fd, &st2) == 0 && st2.st_blocks > 0) ? (uint64_t) st2.st_blocks * 512u : 0;
                const uint64_t need = file_bytes > have ? file_bytes - have : 0;
                if (need > 0) {
                    const uint64_t room = free_ram_room();
                    if (room != ~uint64_t{0} &&
                        (need > UINT64_MAX - (2ull << 30) || need + (2ull << 30) > room)) {
                        close(fd);
                        note = "not enough free RAM for the shared arena " + shared_file + ": it needs " +
                               std::to_string((unsigned long long) (need >> 20)) + " MiB more and " +
                               std::to_string((unsigned long long) (room >> 20)) + " MiB are free (2 GiB are kept back)";
                        return nullptr;
                    }
                }
                int fe = 0;
                do { fe = posix_fallocate(fd, 0, (off_t) file_bytes); } while (fe == EINTR);
                if (fe != 0 && fe != EOPNOTSUPP && fe != EINVAL) {
                    close(fd);
                    note = "not enough room for the shared arena " + shared_file + " (" +
                           std::to_string((unsigned long long) (file_bytes >> 20)) + " MiB): " + std::strerror(fe);
                    return nullptr;
                }
            }
        }
#endif
#ifdef __linux__
        if (!fresh) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        void* map = mmap(nullptr, (size_t) file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int e = errno;
        close(fd);
        if (map == MAP_FAILED) {
            note = "cannot map shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }
        mapping_base = map;
        mapping_bytes = file_bytes;
        got = PageBacking::NormalPages;
        note = "MAP_SHARED file " + shared_file + " (pack hash checked)";
        return (uint8_t*) map + kSharedArenaHeaderBytes;
    }

    // STRATA_NO_LARGEPAGES=1 is the same-run A/B switch the Windows branch documents; honor it
    // here too, so the large-page path can be compared without changing the pool or rebooting.
    // STRATA_NUMA_ARENA=1 also uses 4 KB pages (MADV_NOHUGEPAGE) so per-role NUMA slices can be placed on separate sockets.
    const bool no_largepages = env_no_largepages();
#ifdef __linux__
    const bool numa_arena = numa_placeable && env_numa_arena() && has_numa_node1();
#else
    const bool numa_arena = numa_placeable && env_numa_arena();
#endif
    if (no_largepages || numa_arena) {
        note = numa_arena ? "large pages skipped (STRATA_NUMA_ARENA=1); using 4 KB pages"
                          : "large pages skipped (STRATA_NO_LARGEPAGES); using 4 KB pages";
    } else {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
        if (p != MAP_FAILED) {
            got = PageBacking::LargePages;
            note = "hugetlb 2 MB pages";
            return p;
        }
        // MAP_HUGETLB is all-or-nothing: a pool smaller than the mapping fails exactly like an absent
        // one, and the old message guessed "no hugetlb pool configured" either way. Name the shortfall:
        // how many 2 MiB pages the mapping needs against what vm.nr_hugepages actually holds.
        const unsigned long long need = (unsigned long long) (bytes / (1ull << 21) + (bytes % (1ull << 21) != 0 ? 1 : 0));
        unsigned long long pool = 0;
        bool have_pool = false;
        if (std::FILE* f = std::fopen("/proc/sys/vm/nr_hugepages", "r")) {
            have_pool = std::fscanf(f, "%llu", &pool) == 1;
            std::fclose(f);
        }
        note = "MAP_HUGETLB unavailable (needed " + std::to_string(need) + " 2 MiB pages, vm.nr_hugepages=" +
               (have_pool ? std::to_string(pool) : std::string("?")) + "); using 4 KB pages";
    }
    // No hugetlb mapping: a 2 MiB-aligned anonymous mapping with MADV_HUGEPAGE, so transparent huge pages back
    // it where THP is "madvise" (the common distro default). The CPU expert pool streams whole experts out of
    // this arena; with 4 KB pages every 3 MB expert costs ~750 TLB misses.
    constexpr uint64_t kAlign = 2ull << 20;
    if (bytes == 0 || bytes > UINT64_MAX - kAlign) {
        got = PageBacking::NormalPages;
        return nullptr;
    }
    const uint64_t padded = bytes + kAlign;
    void* raw = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    got = PageBacking::NormalPages;
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = (uintptr_t) raw;
    const uintptr_t aligned = (start + kAlign - 1) & ~(uintptr_t) (kAlign - 1);
    if (aligned > start) munmap(raw, aligned - start);
    const uintptr_t end = aligned + bytes, raw_end = start + padded;
    if (raw_end > end) munmap((void*) end, raw_end - end);
    void* p = (void*) aligned;
    if (numa_arena) {
        (void) madvise(p, bytes, MADV_NOHUGEPAGE);
        return p;
    }
    if (no_largepages) return p;
    // #771: with THP "always" the kernel already backs this mapping with huge pages where it can; the extra
    // MADV_HUGEPAGE only adds direct reclaim and compaction on every fault (defrag=madvise), which on a fragmented
    // machine stretched a 25 s start to 432 s.  So it is not asked for there.  STRATA_NO_ARENA_THP=1 skips it
    // anywhere (the request alone; STRATA_NO_LARGEPAGES also skips the hugetlb try).
    // STRATA_NO_ARENA_THP unset = the engine decides: an integrated gfx11 GPU under Linux asks for none (arena_no_thp_flag, set
    // from the device before the arena is made; a huge-page move inside the registered arena resets that GPU in a prompt), every other
    // device as before.  =0 asks for them there too (the user's choice; #2126's free-block check below still applies); any other value
    // skips the request on any device (as before).
    const char* no_thp = env_no_arena_thp();
    const bool user_no_thp = no_thp != nullptr && no_thp[0] != '0';
    bool thp_always = false;
    if (!user_no_thp) {
        if (std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r")) {
            char line[128] = {0};
            if (std::fgets(line, sizeof line, f) != nullptr) {
                const char* open = std::strchr(line, '[');
                const char* close = open ? std::strchr(open, ']') : nullptr;
                if (open && close && (size_t) (close - (open + 1)) == 6 &&
                    std::memcmp(open + 1, "always", 6) == 0) {
                    thp_always = true;
                }
            }
            std::fclose(f);
        }
    }
    const bool skip_thp_request = arena_skip_thp_request(no_thp, thp_always, arena_no_thp_flag().load(std::memory_order_relaxed));
    auto strip_four_k = [&]() {
        static constexpr char kFourK[] = "; using 4 KB pages";
        constexpr size_t kFourKLen = sizeof(kFourK) - 1;
        if (note.size() >= kFourKLen && note.compare(note.size() - kFourKLen, kFourKLen, kFourK) == 0)
            note.resize(note.size() - kFourKLen);
    };
    if (skip_thp_request) {
        strip_four_k();
        note += user_no_thp
                    ? "; transparent huge pages skipped (STRATA_NO_ARENA_THP)"
                    : thp_always
                    ? "; transparent huge pages are on for every mapping (THP always): MADV_HUGEPAGE not requested"
                    : "; huge pages not requested on this graphics chip";
    } else {
        const uint64_t huge_bytes = bytes & ~(kAlign - 1);
        bool stall_risk = false;
        if (!env_arena_thp()) {
            const uint64_t free_huge = free_huge_bytes();
            if (free_huge < huge_bytes / 2) {
                stall_risk = true;
                strip_four_k();
                note += "; transparent huge pages NOT requested: only " + std::to_string(free_huge >> 30) +
                        " GiB of free 2 MiB blocks for a " + std::to_string(bytes >> 30) +
                        " GiB arena, compaction would stall the load (STRATA_ARENA_THP=1 requests them anyway) (#2126)";
                std::fprintf(stderr, "strata: expert arena: %s\n", note.c_str());
            }
        }
        if (!stall_risk && huge_bytes >= kAlign && madvise(p, huge_bytes, MADV_HUGEPAGE) == 0) {
            strip_four_k();
            note += "; transparent huge pages requested (2 MiB-aligned MADV_HUGEPAGE)";
        }
    }
    return p;
#endif
}

void release(void* p, uint64_t bytes) {
    if (!p) return;
#ifdef _WIN32
    (void) bytes;
    HANDLE section = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_views_mu);
        auto it = g_views.find(p);
        if (it != g_views.end()) {
            section = it->second;
            g_views.erase(it);
        }
    }
    if (section != nullptr) {          // a shared-section view: the pages stay while another engine has the section
        UnmapViewOfFile(p);
        CloseHandle(section);
        return;
    }
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
}

#if defined(_WIN32) || defined(__linux__)
template <typename LayoutT>
void touch_numa_slice_pages(void* base, const LayoutT& lay, int k, int w, int workers_per_node) noexcept {
    constexpr uint64_t kPage = 4096;
    for (int64_t l = w; l < lay.n_layers; l += workers_per_node) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t blob = lay.blob_bytes(l);
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, blob - fm.down_off};
        for (int64_t e = 0; e < lay.n_expert; ++e) {
            uint64_t start = lay.blob_offset(l, e);
            for (int r = 0; r < 3; ++r) {
                const uint64_t mid = start + per[r] / 2, end = start + per[r];
                const uint64_t lo = k == 0 ? (start & ~(kPage - 1)) : ((mid + kPage - 1) & ~(kPage - 1));
                const uint64_t hi = k == 0 ? ((mid + kPage - 1) & ~(kPage - 1)) : (end & ~(kPage - 1));
                for (uint64_t at = lo; at < hi; at += kPage)
                    ((volatile uint8_t*) base)[at] = 0;
                start = end;
            }
        }
    }
}
#endif

#if defined(_WIN32)

// node -> GROUP_AFFINITY for nodes 0 and 1 (the only shape the slice placement serves; a host with more
// nodes gets its note saying only 0 and 1 were placed).  GetLogicalProcessorInformationEx(RelationNumaNode) is the documented
// form; this SDK's NUMA_NODE_RELATIONSHIP names the affinity GroupMask (a GroupCount + GroupMask/GroupMasks union)
// and every layout of the struct keeps it at the same offset, so GroupMask reads across SDK generations.  The older
// GetNumaNodeProcessorMaskEx is not used: on Win10 19044 it writes a bare GROUP_AFFINITY per node (observed), which
// reads back as garbage through the documented struct.  A node spanning several processor groups reports its first
// group only; the touchers still run on that node's cores, which is what first-touch needs.
struct NumaWinTopology {
    GROUP_AFFINITY ga[2];
    bool two_nodes = false;
    int nodes_seen = 0;   // RelationNumaNode entries of this host (0 and 1 are the ones placed)
};
NumaWinTopology numa_win_topology() {
    NumaWinTopology topo;
    DWORD need = 0;
    std::vector<char> buf;
    bool ok = false;
    for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
        ok = GetLogicalProcessorInformationEx(RelationNumaNode,
                                              reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                                                  buf.empty() ? nullptr : buf.data()), &need) != 0;
        if (!ok) {
            if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || need == 0) return topo;
            buf.resize(need);
        }
    }
    if (!ok || buf.empty()) return topo;
    bool filled[2] = {false, false};
    for (DWORD at = 0; at < need; ) {
        auto* it = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
        if (it->Size == 0 || at + it->Size > need) break;
        if (it->Relationship == RelationNumaNode) {
            ++topo.nodes_seen;
            const DWORD n = it->NumaNode.NodeNumber;   // file by NodeNumber: the entry order is not defined
            if (n < 2 && it->NumaNode.GroupMask.Mask != 0) {
                topo.ga[n] = it->NumaNode.GroupMask;
                filled[n] = true;
            }
        }
        at += it->Size;
    }
    topo.two_nodes = filled[0] && filled[1];
    return topo;
}

// STRATA_NUMA_ARENA=1 (the env the Linux slice placement of #6529 uses; the code paths are OS-disjoint): whether
// the placement can run here - the switch set, a native layout it knows how to place, and two NUMA nodes.  Every
// cost the switch carries (the large-page skip in reserve(), the 4 KB touch below) checks this, so a host or a
// pack the placement cannot serve keeps its default path, large pages included.
bool numa_arena_usable(uint64_t bytes) {
    if (!env_numa_arena() || bytes == 0) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    return lay.native && lay.n_layers > 0 && lay.n_expert > 0 && lay.fmt.size() == (size_t) lay.n_layers &&
           lay.total <= bytes && numa_win_topology().two_nodes;
}

// STRATA_NUMA_ARENA=1, the Windows twin of the Linux slice placement (#6529, from the Windows evidence in
// Niko1221/Strata#6023 and mw00/project-maya#56): place Slice 0 and Slice 1 of every expert's [gate | up | down]
// roles on NUMA nodes 0 and 1 BEFORE cudaHostRegister pins the pages.  Windows has no madvise/mempolicy; the
// mechanism is the documented first-touch preference (a demand-zero page prefers the node of the CPU that faults
// it, falling back to another node when that one runs out), reached through processor groups: SetThreadAffinityMask
// cannot address a second group (36+36 logical CPUs make two on the measurement host), and the #56-era "first-touch
// does not follow the touching thread" measurement was its pin masks collapsing into group 0 through exactly that
// plus a wrong struct marshal.  Measured on 2x E5-2696 v3, Win10 19044 (#6023, 2026-11-22): placement follows the
// touching thread at run granularity >= 128 KB (128 KB / 256 KB / 512 KB alternating blocks and contiguous halves
// all land ~50/50 on a QueryWorkingSetEx scan, preserved through cudaHostRegister Portable|Mapped), below that the
// first 2 MB follow it and the rest collapses onto one node.  The per-role halves this function touches are
// ~256-307 KB, inside the working zone; 8 workers a node saturate the fault path (a 56.2 GiB arena places in 15 s).
// Commit shape does not matter (one-shot commit, per-page VirtualAllocExNuma: identical distributions), so
// reserve()'s allocation stays exactly as it is.
//
// Called from the first constructor and the Deferred one, whose arenas use the packed expert layout
// expert_layout().blob_offset.  The ByNeed constructor is NOT called: pin-by-need pads every blob to a 4 KiB
// stride (ArenaExpertSource's PadMap, so any set of blobs can register exactly) and moves the destination
// offsets - placing the packed layout there would misplace every blob after the first one.
void place_arena_numa_slices_win(void* base, uint64_t bytes, std::string& note) {
    if (!env_numa_arena() || base == nullptr || bytes == 0) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.n_layers <= 0 || lay.n_expert <= 0 || lay.fmt.size() != (size_t) lay.n_layers ||
        lay.total > bytes) {
        note += "; STRATA_NUMA_ARENA=1: the pack layout is not one this placement can serve (native expert blobs "
                "required), the switch was ignored";
        return;
    }
    const NumaWinTopology topo = numa_win_topology();
    if (!topo.two_nodes) {
        note += "; STRATA_NUMA_ARENA=1: one NUMA node (or the topology query failed), slice placement not needed";
        return;
    }
    const char* extra_nodes = topo.nodes_seen > 2 ? "; more nodes seen, 0 and 1 placed" : "";
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kWorkersPerNode = 8;
    constexpr uint64_t kPage = 4096;
    std::atomic<int> pin_failures = 0;   // touchers that could not be pinned to their node's group
    std::vector<std::thread> th;
    th.reserve(2 * kWorkersPerNode);
    bool spawned_all = true;
    for (int k = 0; k < 2 && spawned_all; ++k) {
        for (int w = 0; w < kWorkersPerNode && spawned_all; ++w) {
            try {
                th.emplace_back([base, &lay, k, w, &topo, &pin_failures]() {
                    if (!SetThreadGroupAffinity(GetCurrentThread(), &topo.ga[(size_t) k], nullptr))
                        ++pin_failures;
                    touch_numa_slice_pages(base, lay, k, w, kWorkersPerNode);
                });
            } catch (const std::exception&) {   // a worker could not start: join what exists and say the placement is partial
                spawned_all = false;
            }
        }
    }
    for (auto& t : th) t.join();
    // Touch the trailing spare blob so the entire arena is faulted before cudaHostRegister (a few pages, touched
    // from the calling thread: far below the placement's own measurement noise)
    for (uint64_t at = lay.total & ~(kPage - 1); at < bytes; at += kPage)
        ((volatile uint8_t*) base)[at] = 0;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char msg[288];
    const int failures = pin_failures.load(std::memory_order_relaxed);
    if (!spawned_all || failures != 0)
        std::snprintf(msg, sizeof msg,
                      "; STRATA_NUMA_ARENA=1: WARNING: slice placement partial (%d toucher(s) off-node%s); "
                      "the pages the missing workers own stay unpinned", failures,
                      spawned_all ? "" : "; a worker could not start");
    else
        std::snprintf(msg, sizeof msg,
                      "; NUMA slice-placed (STRATA_NUMA_ARENA=1: slice 0 -> node 0, slice 1 -> node 1 in %.2f s%s)", secs,
                      extra_nodes);
    note += msg;
}
#elif defined(__linux__)
// STRATA_NUMA_ARENA=1: place Slice 0 and Slice 1 of every expert's [gate | up | down] roles on NUMA nodes 0 and 1
// before cudaHostRegister locks the pages in place. Toucher threads override any inherited MPOL_INTERLEAVE policy
// (such as numactl --interleave=all) with MPOL_DEFAULT on their pinned CPU core so first-touch allocates on the
// local node of that slice.
void place_arena_numa_slices(void* base, uint64_t bytes, std::string& note) {
    if (!env_numa_arena() || base == nullptr || bytes == 0 || !has_numa_node1()) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.n_layers <= 0 || lay.n_expert <= 0 || lay.fmt.size() != (size_t) lay.n_layers ||
        lay.total > bytes)
        return;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return;
    std::vector<int> node_cpus[2];
    node_cpus[0].reserve(32);
    node_cpus[1].reserve(32);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char p[96];
        std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/node0", c);
        if (access(p, F_OK) == 0) {
            node_cpus[0].push_back(c);
            continue;
        }
        std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/node1", c);
        if (access(p, F_OK) == 0) node_cpus[1].push_back(c);
    }
    if (node_cpus[0].empty() || node_cpus[1].empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kWorkersPerNode = 8;
    constexpr uint64_t kPage = 4096;
    std::vector<std::thread> th;
    th.reserve(2 * kWorkersPerNode);
    bool spawned_all = true;
    for (int k = 0; k < 2 && spawned_all; ++k) {
        for (int w = 0; w < kWorkersPerNode && spawned_all; ++w) {
            const int cpu = node_cpus[k][(size_t) w % node_cpus[k].size()];
            try {
            th.emplace_back([base, &lay, k, w, cpu]() {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpu, &set);
                (void) sched_setaffinity(0, sizeof set, &set);
                // MPOL_DEFAULT (0): override any process-wide MPOL_INTERLEAVE so first-touch allocates on `cpu`'s node
                (void) syscall(SYS_set_mempolicy, 0, nullptr, 0ul);
                touch_numa_slice_pages(base, lay, k, w, kWorkersPerNode);
            });
            } catch (const std::exception&) {
                spawned_all = false;
            }
        }
    }
    for (auto& t : th) t.join();
    // Touch the trailing spare blob so the entire arena is faulted before cudaHostRegister
    for (uint64_t at = lay.total & ~(kPage - 1); at < bytes; at += kPage)
        ((volatile uint8_t*) base)[at] = 0;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char msg[224];
    if (!spawned_all)
        std::snprintf(msg, sizeof msg, "; STRATA_NUMA_ARENA=1: WARNING: slice placement partial (a worker could not start)");
    else
        std::snprintf(msg, sizeof msg, "; NUMA slice-placed (STRATA_NUMA_ARENA=1: slice 0 -> node 0, slice 1 -> node 1 in %.2f s)", secs);
    note += msg;
}
#endif

}  // namespace
