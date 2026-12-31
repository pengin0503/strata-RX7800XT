ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, uint64_t max_pinned_bytes,
                             const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "ArenaExpertSource: invalid expert geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;
    if (blob < 0 || want > std::numeric_limits<uint64_t>::max() - (uint64_t) blob) {
        err = "ArenaExpertSource: expert arena byte size overflows uint64_t";
        return false;
    }
    const uint64_t packed_arena_bytes = want + (uint64_t) blob;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    uint64_t existing_file_bytes = 0;
    ExpertGgufFiles validated_gguf;
    if (from_gguf) {
        // every (file, offset) of native_experts.txt must be the tensor it claims, of the pack's type and
        // dimensions and inside its file - before the allocation, so a pack of another model or a truncated
        // shard is a message rather than an arena of plausible wrong experts
        if (!check_experts_gguf_files(gguf_, lay, err, validated_gguf)) { err = "ArenaExpertSource: " + err; return false; }
    } else {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const std::streampos pos = f.tellg();
        if (pos < 0) { err = "ArenaExpertSource: cannot size " + path; return false; }
        const uint64_t got = (uint64_t) pos;
        if (got != want && got != packed_arena_bytes) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
        existing_file_bytes = got;
    }

    // STRATA_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    const bool arena_mmap = [] { const char* v = std::getenv("STRATA_ARENA_MMAP"); return v != nullptr && std::strcmp(v, "1") == 0; }();
    if (arena_mmap) {
        const uint64_t file_bytes = packed_arena_bytes;
        const uint64_t have = existing_file_bytes;
        if (have == file_bytes && file_bytes <= (uint64_t) std::numeric_limits<size_t>::max()) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
            if (fd >= 0) {
                const char* seq = std::getenv("STRATA_EXPERTS_SEQ_READAHEAD");
                if (seq != nullptr && seq[0] == '1') (void) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            }
#endif
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            // Hint 2 MiB THP on non-NUMA-split Linux read-only arena mapping to reduce TLB pressure on 32 GiB DDR5-5600.
            if (file_bytes >= (2ull << 20)) (void) madvise(v, (size_t) file_bytes, MADV_HUGEPAGE);
#endif
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            ranges_ = false;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (STRATA_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif

    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    ram_short_ = false;
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        // --ram-keep-gib W: the arena is chosen only if W GiB stay free after it, so its need here is the arena plus W
        const uint64_t need = arena_need_with_keep(packed_arena_bytes, ram_keep_bytes);
        // under a hard limit the arena also needs the headroom (the engine's own memory comes on top of it, and the arena is never given back)
        const uint64_t limit_need = arena_hard_limit_need(packed_arena_bytes, ram_keep_bytes, hard_limit_headroom_bytes, fall_back_when_ram_short);
        const double gib = 1073741824.0;
        char buf[512];
        char keep_note[96] = "";
        if (ram_keep_bytes > 0)
            std::snprintf(keep_note, sizeof keep_note, ", with the %.2f GiB --ram-keep-gib asks to leave free", (double) ram_keep_bytes / gib);
        if (arena_ram_verdict(limit_need, ~uint64_t{0}, hm.cgroup_limit, fall_back_when_ram_short) != ArenaRamVerdict::Load) {
            if (fall_back_when_ram_short) {   // #4846: the caller reads the experts from the file instead of refusing
                std::snprintf(buf, sizeof buf, "it needs %.2f GiB (with the %.2f GiB the engine's own memory and the RAM to keep take on top of it) and this process's memory limit is %.2f GiB",
                              (double) limit_need / gib, (double) (limit_need >= packed_arena_bytes ? limit_need - packed_arena_bytes : 0) / gib, (double) hm.cgroup_limit / gib);
                err = buf;
                ram_short_ = true;
                return false;
            }
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            // #4051: the shortfall is often an engine that was still exiting (the code's own example), a few seconds
            // from giving its RAM back: wait for it, not for ever, and say so.  STRATA_ARENA_RAM_WAIT_S changes the
            // seconds (0 loads at once, as before this wait).  Still short after it (and after the give-back below): the caller's
            // --mmap-experts fallback (#4846) when it asked for one, otherwise the load goes on and only warns.
            double wait_s = 20.0;
            if (const char* w = std::getenv("STRATA_ARENA_RAM_WAIT_S"); w != nullptr && w[0] != '\0') {
                char* end = nullptr;
                const double v = std::strtod(w, &end);
                if (end != w && *end == '\0' && std::isfinite(v) && v >= 0.0 && v <= 3600.0) wait_s = v;
            }
            double waited = 0.0;
            uint64_t avail = hm.available;
            if (wait_s > 0.0) {
                const bool came = detail::wait_for_ram(
                    need, wait_s, 0.25, 5.0,
                    [](uint64_t& a) { detail::HostMemory h; if (!detail::host_available_memory(h)) return false; a = h.available; return true; },
                    [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
                    [&](double w, uint64_t a) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM%s and %.2f GiB is "
                                             "available; waiting up to %.0f s for it (another engine still exiting?) - "
                                             "%.0f s so far (STRATA_ARENA_RAM_WAIT_S changes this)\n",
                                     (double) need / gib, keep_note, (double) a / gib, wait_s, w);
                    },
                    waited, avail);
                if (came)
                    std::fprintf(stderr, "strata generate: %.2f GiB of RAM is available now (after %.1f s): loading the "
                                         "expert arena\n", (double) avail / gib, waited);
                hm.available = avail;
            }
            if (hm.available < need && give_back_ram) {
                // #4846: the shortfall survived the wait.  A lock the engine took by itself (the PLE table's residency lock) is
                // given back before the registration starts: its pages stay cached, the OS may take them for the arena.
                const uint64_t freed = give_back_ram();
                if (freed > 0) {
                    detail::HostMemory h2;
                    if (detail::host_available_memory(h2)) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM and %.2f GiB was available: "
                                             "gave back %.2f GiB of locked RAM, %.2f GiB is available now\n",
                                     (double) need / gib, (double) hm.available / gib, (double) freed / gib, (double) h2.available / gib);
                        hm.available = h2.available;
                    }
                }
            }
            const ArenaRamVerdict verdict = arena_ram_verdict(need, hm.available, ~uint64_t{0}, fall_back_when_ram_short);
#if defined(__linux__)
            // #5327: the refusal reads every shortfall as one the kernel can only serve by taking another program's
            // memory (#4051's host: an engine that was still exiting, anonymous RAM - the stall the refusal is for).
            // On a bare Linux host the usual false alarm is a reserved hugetlb pool: MemAvailable does not count free
            // huge pages, and a launcher may reserve the pool for exactly this arena (the arena maps MAP_HUGETLB
            // first), so the reserve itself takes MemAvailable below the need while the pool holds all of it.  That
            // is the case 0.1.54/0.1.55 loaded anyway ("expert arena read through the file cache") at full decode
            // speed: credit the pool when it holds the whole arena (and free pages + droppable file pages, which the
            // kernel evicts as the arena reads - only a small margin beyond MemAvailable's own count) and load,
            // LOUDLY (a service setup never sees stderr).  STRATA_ARENA_FILE_CACHE=0
            // refuses as since 0.1.56.  Not under a cgroup limit (the host's cache is not the container's to drop)
            // and not on Windows: the proceed path was never trusted there ("buffered (not Windows)", the mapped
            // view's trim needs the headroom the refusal keeps).
            const bool file_cache_off = [] { const char* v = std::getenv("STRATA_ARENA_FILE_CACHE"); return v != nullptr && v[0] == '0'; }();
            bool file_cache_arena = false;
            uint64_t memfree_b = 0, droppable_b = 0, huge_free_b = 0;
            if (verdict == ArenaRamVerdict::FallBack && hm.cgroup_limit == ~uint64_t{0} && !file_cache_off) {
                if (const int mfd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC); mfd >= 0) {
                    char mbuf[16384];
                    size_t mtot = 0;
                    while (mtot < sizeof(mbuf) - 1) {
                        const ssize_t r = ::read(mfd, mbuf + mtot, sizeof(mbuf) - 1 - mtot);
                        if (r < 0) { if (errno == EINTR) continue; break; }
                        if (r == 0) break;
                        mtot += (size_t) r;
                    }
                    ::close(mfd);
                    const std::string text = mtot > 0 ? std::string(mbuf, mtot) : std::string();
                    if (meminfo_free_and_droppable(text, memfree_b, droppable_b, &huge_free_b)) {
                        // the pool serves the arena only if the MAP_HUGETLB try is made (STRATA_NO_LARGEPAGES skips it) and
                        // the pool holds the whole mapping, which is the padded arena plus the spare blob, not `want + blob`
                        uint64_t map_bytes = packed_arena_bytes;
                        if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {
                            uint64_t at = 0;
                            bool pad_ok = true;
                            for (int64_t l = 0; l < n_layers; ++l) {
                                const uint64_t b = lay.blob_bytes(l);
                                if (b > std::numeric_limits<uint64_t>::max() - 4095ull) { pad_ok = false; break; }
                                const uint64_t s = (b + 4095ull) & ~4095ull;
                                if (s > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) { pad_ok = false; break; }
                                const uint64_t lpad = s * (uint64_t) n_expert;
                                if (at > std::numeric_limits<uint64_t>::max() - lpad) { pad_ok = false; break; }
                                at += lpad;
                            }
                            map_bytes = (pad_ok && at <= std::numeric_limits<uint64_t>::max() - (uint64_t) blob)
                                            ? (at + (uint64_t) blob)
                                            : std::numeric_limits<uint64_t>::max();
                        }
                        if (std::getenv("STRATA_NO_LARGEPAGES") != nullptr || huge_free_b < map_bytes) huge_free_b = 0;
                        file_cache_arena = arena_shortfall_served_by_file_cache(need, memfree_b, droppable_b, huge_free_b);
                    }
                }
            }
            if (file_cache_arena) {
                std::snprintf(buf, sizeof buf,
                              "the experts need %.2f GiB of RAM and %.2f GiB is free, but free memory, file cache and reserved huge "
                              "pages can hold them, so they load anyway (same answers). STRATA_ARENA_FILE_CACHE=0 reads them from "
                              "the file instead.",
                              (double) need / gib, (double) hm.available / gib);
                ram_warning_ = buf;   // the caller says it on stderr before the load's numbers
                if (notices_on_stdout) {   // --serve only: a service setup never sees stderr (#5327); a plain run keeps its token stream clean
                    std::printf("strata generate: WARNING: %s\n", buf);
                    std::fflush(stdout);
                }
            } else
#endif
            if (verdict == ArenaRamVerdict::FallBack) {
                // #4846 (owner 11-01): still short after the wait and the give-back.  Registering anyway can stall the whole host in
                // reclaim until it is power-cycled: nothing is allocated, the caller takes the --mmap-experts source for this run.
                std::snprintf(buf, sizeof buf,
                              "it needs %.2f GiB%s and %.2f GiB is available (%.2f GiB short%s)",
                              (double) need / gib, keep_note, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "");
                err = buf;
                ram_short_ = true;
                return false;
            }
            if (hm.available < need && ram_warning_.empty()) {
                std::snprintf(buf, sizeof buf,
                              "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short%s): the "
                              "load may swap or be stopped by the OS%s. Close other programs, or run with less RAM: "
                              "--mmap-experts with --resident-budget-gib N",
                              (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "",
                              hm.available < need / 2 ? " - with this little room the whole machine can stall in "
                                                        "memory reclaim until it is restarted (#4051); on Linux a "
                                                        "systemd MemoryHigh= below the RAM keeps one program from "
                                                        "taking all of it" : "");
                ram_warning_ = buf;
            }
        }
    }

    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() &&
        !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err, from_gguf ? &validated_gguf : nullptr)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    bounds.reserve((size_t) n_layers + 1);
    loff.reserve((size_t) n_layers);
    lbytes.reserve((size_t) n_layers);
    for (int64_t l = 0; l < n_layers; ++l) {
        const uint64_t bb = lay.blob_bytes(l);
        if (bb != 0 && (uint64_t) n_expert > (std::numeric_limits<uint64_t>::max)() / bb) {
            err = "ArenaExpertSource: layer byte size overflows uint64_t";
            return false;
        }
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(bb * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    // Pin by need: the arena gets a page-aligned blob STRIDE (blob rounded up to 4 KiB, ~+0.15 %), so every blob starts
    // on a page and any set of blobs can be registered exactly (a canonical blob is 337.5 pages: packed, an isolated
    // blob could never be registered without its neighbours' bytes).  Not with the mapped arena file (STRATA_ARENA_MMAP
    // writes experts.bin from the arena).  The file offsets (loff) stay packed; only the destination moves.
    padded_ = false;
    pad_ = PadMap{};
    PadMap tmp_pad;
    bool want_padded = false;
    if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {   // (a shared arena file has one layout for every process: the packed one)
        want_padded = true;
        tmp_pad.dst_off.reserve((size_t) n_layers);
        tmp_pad.blob.reserve((size_t) n_layers);
        tmp_pad.stride.reserve((size_t) n_layers);
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t b = lay.blob_bytes(l);
            if (b > (std::numeric_limits<uint64_t>::max)() - 4095ull) {
                err = "ArenaExpertSource: padded expert stride overflows uint64_t";
                return false;
            }
            const uint64_t s = (b + 4095ull) & ~4095ull;
            if (s > (std::numeric_limits<uint64_t>::max)() / (uint64_t) n_expert) {
                err = "ArenaExpertSource: padded layer byte size overflows uint64_t";
                return false;
            }
            const uint64_t lpad = s * (uint64_t) n_expert;
            if (at > (std::numeric_limits<uint64_t>::max)() - lpad) {
                err = "ArenaExpertSource: padded expert arena size overflows uint64_t";
                return false;
            }
            tmp_pad.dst_off.push_back(at);
            tmp_pad.blob.push_back(b);
            tmp_pad.stride.push_back(s);
            at += lpad;
        }
        tmp_pad.total = at;
    }
    const uint64_t arena_bytes = want_padded ? tmp_pad.total : want;   // the spare blob below comes on top, as before
    if (arena_bytes > (std::numeric_limits<uint64_t>::max)() - (uint64_t) blob) {
        err = "ArenaExpertSource: padded expert arena byte size overflows uint64_t";
        return false;
    }
    const uint64_t reserve_bytes = arena_bytes + (uint64_t) blob;
    if (want_padded) {
        pad_ = std::move(tmp_pad);
        padded_ = true;
    }
    // Pin by need: the pairs set_pin_priority gave, as byte ranges in priority order.  Neighbours (adjacent blobs) merge
    // into one range that takes the best rank of its members, so the hottest experts are registered first and the
    // number of cudaHostRegister calls stays far below the number of pairs.
    std::vector<std::pair<uint64_t, uint64_t>> need_ranges;
    const bool by_need = padded_;
    if (by_need) {
        // every blob starts on a page and owns its whole stride (pad included), so a run of adjacent blobs is one exact
        // range: [first start, last start + stride).  The best rank of a run's members is its priority.
        struct Ext { uint64_t off, len; size_t rank; int tier; };
        std::vector<Ext> ex;
        ex.reserve(pin_pairs_.size());
        const bool learned_pin = learned_expert_placement_from_env();
        std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
        std::vector<uint8_t> layer_floor_hit((size_t) n_layers, 0);
        for (size_t i = 0; i < pin_pairs_.size(); ++i) {
            const int64_t l = pin_pairs_[i].first, e = pin_pairs_[i].second;
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) (l * n_expert + e)]) continue;
            seen[(size_t) (l * n_expert + e)] = 1;
            int tier = i < pin_first_ ? 0 : 1;
            size_t rank = i;
            if (learned_pin && layer_floor_hit[(size_t) l] == 0) {
                layer_floor_hit[(size_t) l] = 1;
                tier = 0;
                rank = (size_t) l;  // per-layer residency floor boosted ahead of global tail
            } else if (learned_pin) {
                rank = (size_t) n_layers + i;
            }
            ex.push_back({arena_off(l, e), pad_.stride[(size_t) l], rank, tier});
        }
        std::sort(ex.begin(), ex.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
        std::vector<Ext> merged;
        merged.reserve(ex.size());
        for (const Ext& x : ex) {
            if (!merged.empty() && merged.back().off + merged.back().len == x.off && merged.back().tier == x.tier) {
                merged.back().len += x.len;
                merged.back().rank = std::min(merged.back().rank, x.rank);
            } else {
                merged.push_back(x);
            }
        }
#if defined(__linux__) && defined(STRATA_USE_HIP)
        // ROCm/KFD GPUVM: collapse contiguous extents across tier boundaries when fragmented (> 512 ranges)
        // to minimize KFD ioctl and GPUVM VMA registration overhead.
        if (merged.size() > 512) {
            std::vector<Ext> coalesced;
            coalesced.reserve(merged.size());
            for (const Ext& x : merged) {
                if (!coalesced.empty() && coalesced.back().off + coalesced.back().len == x.off) {
                    coalesced.back().len += x.len;
                    coalesced.back().rank = std::min(coalesced.back().rank, x.rank);
                } else {
                    coalesced.push_back(x);
                }
            }
            merged.swap(coalesced);
        }
#endif
        std::stable_sort(merged.begin(), merged.end(), [](const Ext& a, const Ext& b) { return a.rank < b.rank; });
        need_ranges.reserve(merged.size());
        for (const Ext& x : merged) need_ranges.emplace_back(x.off, x.len);
#if defined(_WIN32) && defined(STRATA_USE_HIP)
        // Windows ROCm/WDDM exhausts its internal handle table around ~4,500 hipHostRegister ranges (causing
        // subsequent hipStreamCreateWithFlags / cublasCreate to fail).  When a non-uniform frequency profile
        // fragments pin-by-need beyond 512 ranges, fall back to prefix/per-layer pinning.
        if (need_ranges.size() > 512) need_ranges.clear();
#endif
    }
    // #285: on Windows the per-layer registration runs on a thread ahead of the readers, which wait for their
    // layer's slice (the whole arena registered before the load cost ~2.5 s at 33 GiB of 4 KB pages, not hidden).
    // Only where the whole arena would be registered: no cap (STRATA_ARENA_PIN_GIB, multi-GPU), no shared arena.
    // Linux keeps the whole-arena pin (#253). OPT-IN (STRATA_DEFERRED_REGISTER=1): on the RTX 5070 / Windows the
    // arena registered per layer before it is filled decoded ~10% slower than the old order (whole-arena try, sliced
    // fallback after the load) with identical output; the start-time gain does not pay for that.
#ifdef _WIN32
    const char* defer_env = std::getenv("STRATA_DEFERRED_REGISTER");
    bool deferred = !by_need && max_pinned_bytes == 0 && arena_pin_cap_gib() == -1 && shared_arena_file.empty() &&
                          (defer_env != nullptr && defer_env[0] != 0 && defer_env[0] != '0');
#else
    bool deferred = false;
#endif
    PinnedArena* a = by_need ? new PinnedArena(reserve_bytes, PinnedArena::ByNeed{}, need_ranges,
                                               max_pinned_bytes, shared_arena_file, pack_hash)
                   : deferred ? new PinnedArena(packed_arena_bytes, bounds, PinnedArena::Deferred{})
                              : new PinnedArena(packed_arena_bytes, bounds, max_pinned_bytes,
                                                shared_arena_file, pack_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(by_need ? reserve_bytes : packed_arena_bytes) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // #285: unbuffered when the drive is read anyway and the file cache could not keep the experts for the next
    // start either (a 64 GB PC); otherwise the buffered readers, which a warm restart serves from the cache
    std::vector<std::string> files;
    if (from_gguf) {
        std::unordered_set<std::string> seen_files;
        for (int64_t l = 0; l < n_layers; ++l)
            for (int r = 0; r < 3; ++r) {
                std::string f = expert_gguf_file(gguf_, lay, l, r);
                if (seen_files.insert(f).second) files.push_back(std::move(f));
            }
    } else {
        files.push_back(path);
    }
    std::string why;
    const bool unbuffered = experts_unbuffered(files, packed_arena_bytes, why);
    const int readers = unbuffered ? std::max(threads, 16) : threads;   // 16 keep a PCIe 5 drive's queue full
    LoadStats st;
    // A shared arena (--shared-expert-arena, the replicas): ONE engine reads the experts into it, the others wait and skip the
    // read.  The state word in the file's header says who: 0 nobody, a pid loading, ~0 filled.  An engine that finds a
    // pid that is gone takes the load over (the previous one died mid-read: the arena is read again from the start), so a
    // dead loader never leaves the others waiting, and an engine that waits too long loads it itself.
    constexpr uint64_t kArenaFilled = ~uint64_t{0};
    std::atomic<uint64_t>* arena_state = padded_ ? nullptr : a->shared_state;
    bool arena_leader = false, arena_skip = false;
    if (arena_state != nullptr) {
        const uint64_t me = arena_this_pid();
        const auto t_begin = std::chrono::steady_clock::now();
        bool said = false;
        for (;;) {
            uint64_t cur = arena_state->load(std::memory_order_acquire);
            if (cur == kArenaFilled) { arena_skip = true; break; }
            if (cur == 0 || cur == me) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) { arena_leader = true; break; }
                continue;
            }
            const bool alive = arena_pid_alive(cur);
            if (!alive) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) {
                    std::fprintf(stderr, "strata generate: shared expert arena: engine %llu died while reading it; reading it again\n",
                                 (unsigned long long) cur);
                    arena_leader = true;
                    break;
                }
                continue;
            }
            if (std::chrono::steady_clock::now() - t_begin > std::chrono::minutes(45)) {
                delete a;
                err = "ArenaExpertSource: timed out waiting for shared expert arena leader (pid " + std::to_string(cur) + ")";
                return false;
            }
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata generate: shared expert arena: engine %llu is reading the experts; waiting for it "
                                     "instead of reading them again\n", (unsigned long long) cur);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    std::atomic<int> ready{0};
    std::thread reg;
    struct RegJoinGuard {
        std::thread& t;
        ~RegJoinGuard() { if (t.joinable()) t.join(); }
    } reg_guard{reg};
    if (deferred) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            deferred = false;
        } else {
            reg = std::thread([a, &ready, dev] {
                if (cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
                a->register_slices(ready);
            });
        }
    }
    const std::atomic<int>* rp = deferred ? &ready : nullptr;
    const bool drop_behind_read = strata::core::page_cache_drop::enabled() ||
                                  (strata::core::unlocked_ple_bytes() > 0 && !strata::core::page_cache_drop::off_by_env());
    if (arena_skip) {
        st.ok = true;
        st.bytes = want;
        st.seconds = 0.0;
        std::fprintf(stderr, "strata generate: shared expert arena: already filled by another engine; the read is skipped\n");
    } else if (from_gguf) {
        st = load_experts_gguf_validated(gguf_, a->data(), lay, readers, unbuffered, rp, padded_ ? &pad_ : nullptr,
                                         drop_behind_read, validated_gguf);
    } else {
        if (unbuffered && !padded_) st = load_experts_direct(path, a->data(), loff, lbytes, readers, /*chunk=*/8u << 20, rp);
        if (!unbuffered || padded_ || (!st.ok && st.error.empty()))   // unaligned ranges / the padded layout: the buffered reader
            st = load_experts_ranges(path, a->data(), loff, lbytes, threads, /*chunk=*/8u << 20, rp, padded_ ? &pad_ : nullptr,
                                     /*drop_behind=*/drop_behind_read);   // integrated gfx11 or an unlocked PLE table under Linux
    }
    if (reg.joinable()) reg.join();
    std::fprintf(stderr, "strata generate: expert arena read %s (%s)\n", unbuffered ? "unbuffered" : "through the file cache",
                 why.c_str());
    if (!st.ok) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);   // (somebody else may try)
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    if (arena_leader) arena_state->store(kArenaFilled, std::memory_order_release);   // the others may use (and skip reading) it
    if (std::getenv("STRATA_VERIFY_ARENA") != nullptr) {   // tests: the loaded arena's checksum, any loader
        std::fprintf(stderr, "strata generate: expert arena checksum %016llx (%.2f GiB)\n",
                     (unsigned long long) fnv1a64(a->data(), want), (double) want / (1ull << 30));
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before.
    // On Linux Read-Only NVMe (0 B SSD write guarantee), skip writing experts.bin unless STRATA_ALLOW_ARENA_MMAP_WRITE=1.
#if defined(__linux__)
    const bool allow_mmap_write = [] {
        const char* v = std::getenv("STRATA_ALLOW_ARENA_MMAP_WRITE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (arena_mmap && from_gguf && !allow_mmap_write)
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: skipping write of %s (read-only NVMe 0 B write guard; "
                             "set STRATA_ALLOW_ARENA_MMAP_WRITE=1 to opt in)\n", path.c_str());
#else
    constexpr bool allow_mmap_write = true;
#endif
    std::error_code space_ec;
    const uint64_t free_disk = (arena_mmap && from_gguf && allow_mmap_write) ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = allow_mmap_write && !space_ec &&
                      packed_arena_bytes <= std::numeric_limits<uint64_t>::max() - (2ull << 30) &&
                      free_disk >= packed_arena_bytes + (2ull << 30);
    if (arena_mmap && from_gguf && allow_mmap_write && !room)
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) packed_arena_bytes / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr;
        if (ok && want > 0) {
            constexpr uint64_t kWriteChunk = 64ull << 20;
            uint64_t written = 0;
            while (written < want) {
                const size_t chunk = (size_t) (std::min<uint64_t>)(kWriteChunk, want - written);
                if (std::fwrite(a->data() + written, 1, chunk, f) != chunk) { ok = false; break; }
                written += chunk;
            }
        }
        if (ok && blob > 0) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    pin_start_.clear(); pin_end_.clear(); pin_dev_.clear(); layer_pcie_.clear();
    ranges_ = false;
    if (a->by_need) {
        // device alias of each registered range's start (device_alias adds the blob's distance from it); one
        // refusal drops the whole table: no PCIe share rather than a wrong pointer
        ranges_ = true;
        pin_start_.reserve(a->pin_ranges.size());
        pin_end_.reserve(a->pin_ranges.size());
        pin_dev_.reserve(a->pin_ranges.size());
        for (const auto& r : a->pin_ranges) {
            if (r.second == 0) continue;
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + r.first), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ranges_ = false;
                break;
            }
            pin_start_.push_back(r.first);
            pin_end_.push_back(r.first + r.second);
            pin_dev_.push_back((const uint8_t*) d);
        }
        if (!ranges_) {
            pin_start_.clear(); pin_start_.shrink_to_fit();
            pin_end_.clear(); pin_end_.shrink_to_fit();
            pin_dev_.clear(); pin_dev_.shrink_to_fit();
            pinned_bytes_ = 0;
        } else {
            layer_pcie_.assign((size_t) n_layers, 0);
            n_expert_ = n_expert;   // pinned() reads it; the common tail below sets the same value
            if (!pin_start_.empty()) {
                for (int64_t l = 0; l < n_layers; ++l) {
                    const uint64_t bb = lay.blob_bytes(l);
                    const uint64_t step = padded_ ? pad_.stride[(size_t) l] : bb;
                    if (step == 0) continue;
                    const uint64_t layer_lo = arena_off(l, 0);
                    const uint64_t layer_hi = layer_lo + step * (uint64_t) n_expert;
                    const auto it = std::upper_bound(pin_end_.begin(), pin_end_.end(), layer_lo);
                    if (it == pin_end_.end()) break;
                    const size_t idx = (size_t) (it - pin_end_.begin());
                    if (pin_start_[idx] >= layer_hi) continue;
                    const int64_t e_start = pin_start_[idx] > layer_lo
                                                ? (int64_t) ((pin_start_[idx] - layer_lo) / step)
                                                : 0;
                    for (int64_t e = e_start; e < n_expert && !layer_pcie_[(size_t) l]; ++e) {
                        const uint64_t off = layer_lo + (uint64_t) e * step;
                        if (pin_range_of(off, bb) >= 0) {
                            layer_pcie_[(size_t) l] = 1;
                            break;
                        }
                    }
                }
            }
        }
    } else if (a->registered_bytes > 0) {
        const uint64_t zero_off = 0;
        const uint64_t* starts_ptr = a->slice_bytes > 0 ? a->slice_starts.data() : &zero_off;
        const size_t starts_n = a->slice_bytes > 0 ? a->slice_starts.size() : 1u;
        dev_slice_.reserve(starts_n);
        for (size_t si = 0; si < starts_n; ++si) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + starts_ptr[si]), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                dev_slice_.shrink_to_fit();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

void ArenaExpertSource::close() {
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    inputs_.shrink_to_fit();
    dev_slice_.clear();
    dev_slice_.shrink_to_fit();
    slice_bytes_ = 0;
    pinned_bytes_ = 0;
    ranges_ = false;
    padded_ = false;
    pad_.dst_off.clear(); pad_.dst_off.shrink_to_fit();
    pad_.blob.clear(); pad_.blob.shrink_to_fit();
    pad_.stride.clear(); pad_.stride.shrink_to_fit();
    pad_.total = 0;
    pin_start_.clear(); pin_start_.shrink_to_fit();
    pin_end_.clear(); pin_end_.shrink_to_fit();
    pin_dev_.clear(); pin_dev_.shrink_to_fit();
    layer_pcie_.clear(); layer_pcie_.shrink_to_fit();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
    reads_.store(0, std::memory_order_relaxed);
    note_.clear(); note_.shrink_to_fit();
    ram_warning_.clear(); ram_warning_.shrink_to_fit();
    ram_short_ = false;
    gib_per_s_ = 0.0;
    load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return;
    const uint64_t bb = lay.blob_bytes(layer);
    if (bb == 0) return;
    const uint64_t boff = lay.blob_offset(layer, expert);
    if (boff > map_bytes_ || bb > map_bytes_ - boff) return;
    const uint64_t off = boff & ~(uint64_t) 4095;
    const uint64_t end = boff + bb;
    if (end > off && end <= map_bytes_)
        (void) madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
    return 0;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return 0;
    const uint64_t bb = lay.blob_bytes(layer);
    if (bb == 0) return 0;
    const uint64_t boff = lay.blob_offset(layer, expert);
    if (boff > map_bytes_ || bb > map_bytes_ - boff || boff > std::numeric_limits<uint64_t>::max() - 4095ull) return 0;
    const uint64_t off = (boff + 4095ull) & ~4095ull;
    const uint64_t end = (boff + bb) & ~4095ull;
    if (end <= off || end > map_bytes_) return 0;
    if (madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#endif
}

int64_t ArenaExpertSource::pin_range_of(uint64_t off, uint64_t len) const {
    if (pin_start_.empty()) return -1;
    // last range starting at or before the blob; it must also end after it (a blob is inside ONE range: merged
    // neighbours are contiguous, and a blob split by a trimmed page is reported unpinned - the safe answer)
    const auto it = std::upper_bound(pin_start_.begin(), pin_start_.end(), off);
    if (it == pin_start_.begin()) return -1;
    const size_t i = (size_t) (it - pin_start_.begin()) - 1;
    return len <= pin_end_[i] && off <= pin_end_[i] - len ? (int64_t) i : -1;
}

uint64_t ArenaExpertSource::arena_off(int64_t layer, int64_t expert) const {
    return padded_ ? pad_.blob_off(layer, expert) : strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!ranges_) return device_alias(layer, 0) != nullptr;   // the prefix rule (ExpertSource's default)
    return layer >= 0 && (size_t) layer < layer_pcie_.size() && layer_pcie_[(size_t) layer] != 0;
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return false;
    const uint64_t bb = lay.blob_bytes(layer);
    if (bb == 0) return false;
    if (ranges_) return pin_range_of(arena_off(layer, expert), bb) >= 0;   // the whole blob inside ONE registered range
    return bb <= pinned_bytes_ && lay.blob_offset(layer, expert) <= pinned_bytes_ - bb;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (ranges_) {   // pin by need: the range's device base + the blob's offset inside it
        if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
        const auto& rl = strata::kernels::cpu::expert_layout();
        if (layer >= rl.n_layers) return nullptr;
        const uint64_t bb = rl.blob_bytes(layer);
        if (bb == 0) return nullptr;
        const uint64_t off = arena_off(layer, expert);
        const int64_t i = pin_range_of(off, bb);
        return i < 0 ? nullptr : pin_dev_[(size_t) i] + (off - pin_start_[(size_t) i]);
    }
    if (dev_slice_.empty() || base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return nullptr;
    const uint64_t bb = lay.blob_bytes(layer);
    if (bb == 0) return nullptr;
    const uint64_t boff = lay.blob_offset(layer, expert);
    if (bb > pinned_bytes_ || boff > pinned_bytes_ - bb) return nullptr;
    if (slice_bytes_ == 0) return dev_slice_[0] + boff;
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * bb;
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + arena_off(layer, expert);
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    return base_ + arena_off(layer, expert);   // (the padded layout of pin by need too)
}
