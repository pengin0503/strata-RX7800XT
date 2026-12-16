bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
    if (n == 0) return true;
#if defined(_WIN32)
    // NTFS runs the unbuffered reads of a file one at a time while the file is mapped or cached anywhere (the engine
    // maps the GGUF shards for the token embedding and the PLE table): measured on a PCIe 5 drive, 512 KiB reads at
    // queue depth 48 make 10.4 GB/s on a file nobody maps and 3.4 GB/s on a mapped one, 8 MiB reads 8.6 GB/s.  So
    // windows less than kGap apart (the same role of nearby experts) are merged into requests of up to kMerge bytes.
    constexpr uint64_t kGap = 1ull << 20, kMerge = 32ull << 20;
    const uint64_t kSector = direct_sector_ >= 4096 ? direct_sector_ : 4096ull;
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { HANDLE h; uint64_t a0, size, pos; };
    // this thread's aligned buffer and events, kept for its next batch
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        std::vector<HANDLE> ev;
        std::vector<OVERLAPPED> ov;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<DWORD> got;
        ~Scratch() {
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
            for (HANDLE e : ev) CloseHandle(e);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (sc.buf != nullptr) VirtualFree(sc.buf, 0, MEM_RELEASE);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    while (sc.ev.size() < sc.req.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.req.size(), OVERLAPPED{});
    // every request in flight before the first wait: the drive sees the whole batch as one queue
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (!ReadFile(r.h, sc.buf + r.pos, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
            ok = false;
            break;
        }
        ++issued;
    }
    std::vector<DWORD>& got = sc.got;
    got.assign(sc.req.size(), 0);
    for (size_t q = 0; q < issued; ++q)
        if (!GetOverlappedResult(sc.req[q].h, &sc.ov[q], &got[q], TRUE)) ok = false;
    if (!ok || issued < sc.req.size()) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if ((uint64_t) got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#elif defined(__linux__)
    // Linux: O_DIRECT descriptors (open_direct) and the kernel's asynchronous reads - every window of the batch is
    // queued with one io_submit before the first wait, so the drive sees the batch as one queue, as the overlapped
    // ReadFiles above do.  No NTFS here: windows are merged only where they touch (the 4 KiB rounding of adjacent
    // slices, consecutive experts of a role), never across a gap that would be read for nothing.  Each thread has its
    // own context and aligned buffer, kept for its next batch, so concurrent batches never see each other's events.
    constexpr uint64_t kSector = 4096, kMerge = 32ull << 20;
    constexpr long kDepth = 256;   // requests in flight per thread; a larger batch is read in waves of this many
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { int fd; uint64_t a0, size, pos; uint8_t* final = nullptr; };
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        aio_context_t ctx = 0;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<int64_t> got;
        std::vector<iocb> cb;
        std::vector<iocb*> cbp;
        std::vector<io_event> ev;
        ~Scratch() {
            std::free(buf);
            if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    const size_t est_win = n * (role_ptr_.empty() ? 1u : 3u);
    if (sc.win.capacity() < est_win) sc.win.reserve(est_win);
    constexpr uint64_t kSectorMask = kSector - 1;
    const auto& active_fds = direct_.empty() ? pdirect_ : direct_;
    if (active_fds.empty()) return false;
    auto push_win = [&](int file, uint64_t base_off, uint64_t e, uint64_t per, uint64_t at, uint8_t* dst) -> bool {
        if (per == 0) return true;
        if (e > std::numeric_limits<uint64_t>::max() / per) return false;
        const uint64_t eoff = e * per;
        if (base_off > std::numeric_limits<uint64_t>::max() - eoff) return false;
        const uint64_t off = base_off + eoff;
        if (per > std::numeric_limits<uint64_t>::max() - off ||
            off + per > std::numeric_limits<uint64_t>::max() - kSectorMask) return false;
        const uint64_t a0 = off & ~kSectorMask, a1 = (off + per + kSectorMask) & ~kSectorMask;
        sc.win.push_back({file, a0, a1 - a0, off - a0, per, at, dst, 0, 0});
        return true;
    };
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (!push_win(0, layer_offsets_[(size_t) f.layer], (uint64_t) f.e, layer_blob_bytes_[(size_t) f.layer], 0, f.dst))
                return false;
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const int rf = role_file_[i];
            if (rf < 0 || (size_t) rf >= maps_.size() || (size_t) rf >= active_fds.size()) return false;
            const Map& m = maps_[(size_t) rf];
            if (role_ptr_[i] < m.base) return false;
            if (!push_win(rf, (uint64_t) (role_ptr_[i] - m.base), (uint64_t) f.e, per, at, f.dst)) return false;
            at += per;
        }
    }
    if (sc.win.empty()) return true;
    sc.req.clear();
    uint64_t total = 0;
    if (sc.win.size() == 1) {
        Window& x = sc.win[0];
        if (x.file < 0 || (size_t) x.file >= active_fds.size()) return false;
        sc.req.push_back({(int) (intptr_t) active_fds[(size_t) x.file], x.a0, x.size, 0});
        total = x.size;
        x.req = 0;
        x.in_req = 0;
    } else {
        sc.order.resize(sc.win.size());
        for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
        std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
            return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
        });
        int last_file = -1;
        for (size_t w : sc.order) {
            Window& x = sc.win[w];
            if (!sc.req.empty() && x.file == last_file) {
                Req& q = sc.req.back();
                const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
                if (x.a0 <= end && std::max(end, xend) - q.a0 <= kMerge) {
                    if (xend > end) {
                        const uint64_t add = xend - end;
                        if (total > std::numeric_limits<uint64_t>::max() - add) return false;
                        total += add;
                        q.size = xend - q.a0;
                    }
                    x.req = sc.req.size() - 1;
                    x.in_req = x.a0 - q.a0;
                    continue;
                }
            }
            if (x.file < 0 || (size_t) x.file >= active_fds.size()) return false;
            if (total > std::numeric_limits<uint64_t>::max() - x.size) return false;
            sc.req.push_back({(int) (intptr_t) active_fds[(size_t) x.file], x.a0, x.size, total});
            total += x.size;
            last_file = x.file;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
        }
    }
    // A standalone aligned slice of one blob can go straight into its
    // private output. Multi-blob batches retain bounce/scatter semantics
    // (several consumers/overlapping output buffers are not ruled out).
    if (n == 1 && sc.req.size() == sc.win.size()) {
        for (const Window& win : sc.win) {
            auto& req = sc.req[win.req];
            auto* final = win.dst + win.at;
            if (win.skip == 0 && win.in_req == 0 && win.n == req.size &&
                (reinterpret_cast<uintptr_t>(final) & kSectorMask) == 0)
                req.final = final;
        }
        total = 0;
        for (auto& req : sc.req) {
            req.pos = total;
            if (!req.final) total += req.size;   // bounded by the previous total
        }
    }
    const auto io_buffer = [&](const Req& req) {
        return req.final ? req.final : sc.buf + req.pos;
    };
    if (total > sc.cap) {
        std::free(sc.buf);
        sc.buf = nullptr;
        sc.cap = 0;
        constexpr size_t kHugeAlign = 2u << 20;
        if (total > (uint64_t) std::numeric_limits<size_t>::max() - kHugeAlign) return false;
        const size_t huge_cap = (size_t) ((total + (uint64_t) kHugeAlign - 1) & ~((uint64_t) kHugeAlign - 1));
        void* p = nullptr;
        bool huge_ok = false;
        if (posix_memalign(&p, kHugeAlign, huge_cap) == 0) {
            sc.cap = huge_cap;
            huge_ok = true;
        } else {
            p = nullptr;
            const size_t sec_cap = (size_t) ((total + kSectorMask) & ~kSectorMask);
            if (posix_memalign(&p, (size_t) kSector, sec_cap) == 0) sc.cap = sec_cap;
        }
        sc.buf = (uint8_t*) p;
        if (sc.buf == nullptr || ((uintptr_t) sc.buf & kSectorMask) != 0) {
            std::free(sc.buf);
            sc.buf = nullptr;
            sc.cap = 0;
            return false;
        }
#if defined(MADV_HUGEPAGE)
        if (huge_ok) (void) madvise(sc.buf, sc.cap, MADV_HUGEPAGE);
#endif
    }
    sc.got.assign(sc.req.size(), -1);
    bool ok = true;
    if (sc.req.size() == 1) {
        // Single-request fast path: 1 direct pread syscall instead of io_setup/io_submit/io_getevents round-trip.
        const Req& r = sc.req[0];
        if (r.a0 > (uint64_t) std::numeric_limits<int64_t>::max() ||
            (r.a0 & kSectorMask) != 0 || (r.size & kSectorMask) != 0 || (r.pos & kSectorMask) != 0) {
            return false;
        }
        uint64_t got_b = 0;
        while (got_b < r.size && (got_b & kSectorMask) == 0) {
            const ssize_t pr = ::pread(r.fd, io_buffer(r) + got_b,
                                       (size_t) (r.size - got_b), (off_t) (r.a0 + got_b));
            if (pr < 0) { if (errno == EINTR) continue; ok = false; break; }
            if (pr == 0) break;   // genuine EOF
            got_b += (uint64_t) pr;
        }
        sc.got[0] = ok ? (int64_t) got_b : -1;
    } else {
        if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
            sc.ctx = 0;
            return false;   // no AIO (a seccomp profile, aio-max-nr): the caller falls back to the mapped copy
        }
        sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
        sc.cbp.resize(sc.cb.size());
        sc.ev.resize(sc.cb.size());
        for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
            const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
            for (size_t j = 0; j < wn; ++j) {
                const Req& r = sc.req[w0 + j];
                if (r.a0 > (uint64_t) std::numeric_limits<int64_t>::max() ||
                    (r.a0 & kSectorMask) != 0 || (r.size & kSectorMask) != 0 || (r.pos & kSectorMask) != 0) {
                    ok = false;
                    break;
                }
                iocb& c = sc.cb[j];
                std::memset(&c, 0, sizeof c);
                c.aio_lio_opcode = IOCB_CMD_PREAD;
                c.aio_fildes = (uint32_t) r.fd;
                c.aio_buf = (uint64_t) (uintptr_t) io_buffer(r);
                c.aio_nbytes = r.size;
                c.aio_offset = (int64_t) r.a0;
                c.aio_data = (uint64_t) (w0 + j);
                sc.cbp[j] = &c;
            }
            if (!ok) break;
            // every request of the wave queued; a refused submit ends the batch once what was queued has completed
            // (the kernel still writes into the buffer until then)
            size_t queued = 0;
            while (queued < wn) {
                const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
                if (r > 0) { queued += (size_t) r; continue; }
                if (r < 0 && errno == EINTR) continue;
                ok = false;
                break;
            }
            for (size_t done = 0; done < queued;) {
                const long remain = (long) (queued - done);
                const long r = syscall(SYS_io_getevents, sc.ctx, remain, remain, sc.ev.data(), nullptr);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    // the context is in an unknown state: drop it (io_destroy waits for what is still in flight)
                    (void) syscall(SYS_io_destroy, sc.ctx);
                    sc.ctx = 0;
                    return false;
                }
                if (r == 0) {
                    (void) syscall(SYS_io_destroy, sc.ctx);
                    sc.ctx = 0;
                    return false;
                }
                for (long j = 0; j < r; ++j) {
                    const io_event& e = sc.ev[(size_t) j];
                    if (e.data >= sc.got.size()) { ok = false; continue; }
                    int64_t res = e.res;
                    if (res < 0) {
                        ok = false;
                    } else if ((uint64_t) res < sc.req[(size_t) e.data].size) {
                        // Complete any sector-aligned partial AIO read with pread + EINTR retry (EOF stops cleanly).
                        const Req& req = sc.req[(size_t) e.data];
                        uint64_t got_b = (uint64_t) res;
                        while (got_b < req.size && (got_b & kSectorMask) == 0) {
                            const ssize_t pr = ::pread(req.fd, io_buffer(req) + got_b,
                                                       (size_t) (req.size - got_b), (off_t) (req.a0 + got_b));
                            if (pr < 0) { if (errno == EINTR) continue; ok = false; break; }
                            if (pr == 0) break;   // genuine EOF
                            got_b += (uint64_t) pr;
                        }
                        res = (int64_t) got_b;
                    }
                    sc.got[(size_t) e.data] = res;
                }
                done += (size_t) r;
            }
        }
    }
    if (!ok) return false;
    for (size_t wi = 0; wi < sc.win.size(); ++wi) {
        const Window& x = sc.win[wi];
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        if (sc.req[x.req].final) continue;
#if defined(__GNUC__) || defined(__clang__)
        if (wi + 1 < sc.win.size()) {
            const Window& nxt = sc.win[wi + 1];
            __builtin_prefetch(io_buffer(sc.req[nxt.req]) + nxt.in_req + nxt.skip, 0, 1);
            __builtin_prefetch(nxt.dst + nxt.at, 1, 1);
        }
#endif
        std::memcpy(x.dst + x.at, io_buffer(sc.req[x.req]) + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#else
    (void) fills; (void) n;
    return false;
#endif
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
#if defined(_WIN32)
    // PR #11 Wave 4 (opt-in, default OFF): STRATA_WIN32_PVM_BLOB=1 enables coalesced PrefetchVirtualMemory
    // for packed experts.bin on Windows 11 (where Linux io_pf_ threads are disabled).
    static std::atomic<int8_t> cached_win32_pvm_blob{-1};
    int8_t pvm_blob_flag = cached_win32_pvm_blob.load(std::memory_order_relaxed);
    if (pvm_blob_flag < 0) {
        const char* v = std::getenv("STRATA_WIN32_PVM_BLOB");
        pvm_blob_flag = (v != nullptr && v[0] == '1') ? 1 : 0;
        cached_win32_pvm_blob.store(pvm_blob_flag, std::memory_order_relaxed);
    }
    const bool allow_win32_blob = (pvm_blob_flag != 0) && role_ptr_.empty() && !unmapped_ && base_ != nullptr &&
                                  (size_t) layer < layer_offsets_.size() && (size_t) layer < layer_blob_bytes_.size();
    const bool allow_linux_blob = false;
#else
    const bool allow_win32_blob = false;
    const bool allow_linux_blob = !io_pf_ && role_ptr_.empty() && !unmapped_ && base_ != nullptr &&
                                  (size_t) layer < layer_offsets_.size() && (size_t) layer < layer_blob_bytes_.size();
#endif
    if (role_ptr_.empty() && !io_pf_ && !allow_win32_blob && !allow_linux_blob) return;
    uint32_t stamp = 0;
    if (warm_stamp_) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
#if defined(_WIN32)
    using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static std::atomic<uintptr_t> cached_pvm{1};
    uintptr_t pvm_raw = cached_pvm.load(std::memory_order_relaxed);
    if (pvm_raw == 1) {
        pvm_raw = (uintptr_t) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        cached_pvm.store(pvm_raw, std::memory_order_relaxed);
    }
    const Pvm pvm = (Pvm) (void*) pvm_raw;
    thread_local std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.clear();
    ranges.reserve((size_t) n * (role_ptr_.empty() ? 1u : 3u));
#else
    const uintptr_t pg = (uintptr_t) os_page_size();
    thread_local std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    spans.clear();
    spans.reserve((size_t) n * (role_ptr_.empty() ? 1u : 3u));
#endif
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                                    // in the RAM copy
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && direct_.empty() && gate_open()) {   // read it ahead with pread on the I/O threads (instead of an madvise hint)
            if (io_ahead_) io_enqueue(layer, e, true);
            continue;
        }
#if defined(_WIN32)
        if (allow_win32_blob) {
            const uint64_t per = layer_blob_bytes_[(size_t) layer];
            const uint64_t off = layer_offsets_[(size_t) layer] + (uint64_t) e * per;
            if (per > 0) ranges.push_back({(PVOID) (base_ + off), (SIZE_T) per});
            continue;
        }
#else
        if (allow_linux_blob) {
            const uint64_t per = layer_blob_bytes_[(size_t) layer];
            if (per > 0) append_page_span(spans, mapped_blob(layer, e), per, pg);
            continue;
        }
#endif
        if (role_ptr_.empty() || unmapped_) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) role_bytes_[i]});
#else
            append_page_span(spans, p, role_bytes_[i], pg);
#endif
        }
    }
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
    madvise_coalesced_willneed(spans);
#endif
}

static inline int la_pc64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int n = 0;
    for (; x != 0; x &= x - 1) ++n;
    return n;
#endif
}

RouterLookahead::~RouterLookahead() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fs != nullptr || !busy_) { fs_ = fs; return; }
        }
        // detaching: a prediction in progress finishes first (the swap space is about to go away)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd % 8 != 0) { err = "RouterLookahead: n_embd is not a multiple of 8"; return false; }
    for (const auto& r : routers)
        if (r.size() != (size_t) (n_embd * n_expert)) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (8 * n_embd), 0.f);
    work_x_.reserve((size_t) (8 * n_embd));
    res_.reserve((size_t) (4 * n_expert));
    work_res_.reserve((size_t) (4 * n_expert));
    thread_ = std::thread([this] {
        strata::platform::name_this_thread("strata-lookahead");
        strata::aux_cpus::pin_current_thread();
        run();
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Zero-drop latest-submission overwrite: even when busy_ is true, overwrite the pending staging slot
        // (worker runs from work_x_ / work_res_) so the freshest L+1/L+2 prediction is never skipped!
        if (pending_) skipped_.fetch_add(1, std::memory_order_relaxed);  // superseded unstarted older layer
        n_tok_ = std::min<int64_t>(n_tok, 8);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        has_res_ = host_res != nullptr;
        if (has_res_) {   // the rows of layer + 1 .. + depth, as they are now: the table changes while this runs
            const int64_t l1 = std::min<int64_t>(layer_ + depth_, (int64_t) routers_.size());
            res_.assign(host_res + (size_t) (layer_ * n_expert_), host_res + (size_t) (l1 * n_expert_));
        }
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    cv_.notify_one();
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    words_ = (n_expert_ + 63) / 64;
    pmask_.reset(new std::atomic<uint64_t>[(size_t) (n_layers * 3 * words_)]);
    pstamp_.reset(new std::atomic<uint64_t>[(size_t) n_layers]);
    for (int64_t i = 0; i < n_layers * 3 * words_; ++i) pmask_[(size_t) i].store(0, std::memory_order_relaxed);
    for (int64_t i = 0; i < n_layers; ++i) pstamp_[(size_t) i].store(0, std::memory_order_relaxed);
    pvote_.reset(new std::atomic<int32_t>[(size_t) (n_layers * kVoteN)]);
    for (int64_t i = 0; i < n_layers * kVoteN; ++i) pvote_[(size_t) i].store(0, std::memory_order_relaxed);
    stats_on_ = true;
}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if (!stats_on_ || layer < 1 || layer >= (int64_t) routers_.size()) return;
    ++st_layers_;
    if (pstamp_[(size_t) layer].load(std::memory_order_acquire) != gen_.load(std::memory_order_relaxed) + 1) {
        ++st_nopred_;
        return;
    }
    thread_local std::vector<uint64_t> act;
    act.assign((size_t) words_, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
        act[(size_t) (e >> 6)] |= 1ull << (e & 63);
    }
    uint64_t na = 0;
    for (int64_t w = 0; w < words_; ++w) na += (uint64_t) la_pc64(act[(size_t) w]);
    st_actual_ += na;
    {   // the vote-ranked top M (the experts most tokens predict) against the misses, and against the PCIe share
        static const int vm[3] = {4, 8, 12};
        int32_t vt[kVoteN];
        int nv = 0;
        for (int i = 0; i < kVoteN; ++i) {
            const int32_t v = pvote_[(size_t) (layer * kVoteN + i)].load(std::memory_order_relaxed);
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        thread_local std::vector<int32_t> order_miss;
        order_miss.clear();
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_) continue;
            if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
            if (std::find(order_miss.begin(), order_miss.end(), e) == order_miss.end()) order_miss.push_back(e);
        }
        const int m = ((int) order_miss.size() * pcie_num) >> 8;
        st_pch_ += (uint64_t) m;
        for (int s = 0; s < 3; ++s) {
            const int top = std::min(vm[s], nv);
            st_vpred_[s] += (uint64_t) top;
            for (int j = 0; j < top; ++j) {
                if ((act[(size_t) (vt[j] >> 6)] >> (vt[j] & 63)) & 1ull) ++st_vhit_[s];
                const auto it = std::find(order_miss.begin(), order_miss.end(), vt[j]);
                if (it != order_miss.end() && (int) (it - order_miss.begin()) >= (int) order_miss.size() - m) ++st_pcov_[s];
            }
        }
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t hit = 0, np = 0;
        for (int64_t w = 0; w < words_; ++w) {
            const uint64_t pm = pmask_[(size_t) ((layer * 3 + s) * words_ + w)].load(std::memory_order_relaxed);
            hit += (uint64_t) la_pc64(pm & act[(size_t) w]);
            np += (uint64_t) la_pc64(pm);
        }
        st_hit_[s] += hit;
        st_pred_[s] += np;
    }
    if (layer == (int64_t) routers_.size() - 1 && (++st_windows_ % 100) == 0) {
        const uint64_t scored = st_layers_ - st_nopred_;
        std::fprintf(stderr, "strata lookahead stats: %llu windows, %llu layers scored, %llu without a prediction (%.1f%%); "
                     "%.2f actual non-resident experts/layer;",
                     (unsigned long long) st_windows_, (unsigned long long) scored, (unsigned long long) st_nopred_,
                     st_layers_ ? 100.0 * (double) st_nopred_ / (double) st_layers_ : 0.0,
                     scored ? (double) st_actual_ / (double) scored : 0.0);
        std::fprintf(stderr, " predictor thread %.2f ms/window;",
                     (double) busy_us_.load(std::memory_order_relaxed) / 1000.0 / (double) st_windows_);
        static const int add[3] = {0, 4, 10};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " k=%d: recall %.3f precision %.3f (%.2f predicted/layer);", k_ + add[s],
                         st_actual_ ? (double) st_hit_[s] / (double) st_actual_ : 0.0,
                         st_pred_[s] ? (double) st_hit_[s] / (double) st_pred_[s] : 0.0,
                         scored ? (double) st_pred_[s] / (double) scored : 0.0);
        static const int vm[3] = {4, 8, 12};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " votes top%d: %.2f/layer, covers %.3f of the misses (precision %.3f), %.3f of the PCIe share (%.2f/layer);",
                         vm[s], scored ? (double) st_vpred_[s] / (double) scored : 0.0,
                         st_actual_ ? (double) st_vhit_[s] / (double) st_actual_ : 0.0,
                         st_vpred_[s] ? (double) st_vhit_[s] / (double) st_vpred_[s] : 0.0,
                         st_pch_ ? (double) st_pcov_[s] / (double) st_pch_ : 0.0,
                         scored ? (double) st_pch_ / (double) scored : 0.0);
        std::fprintf(stderr, "\n");
    }
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (8 * n_expert_));
    std::vector<int32_t> order((size_t) n_expert_);
    std::vector<int64_t> want;
    std::vector<float> wconf;   // 149-prefetch: per wanted expert, its best rank's confidence (warm_scored)
    want.reserve((size_t) (8 * k_));
    wconf.reserve((size_t) (8 * k_));
    std::vector<uint64_t> sm;
    std::vector<std::pair<int, int32_t>> votes;
#if !(defined(__aarch64__) && !defined(STRATA_GPU_METAL))
    const bool avx2_ok = strata::kernels::cpu::cpu_avx2_ok();
    const bool avx1_ok = strata::kernels::cpu::cpu_avx1_ok();
#endif
    for (;;) {
        int64_t layer, nt;
        const int32_t* host_res;   // res_: layer_'s row first (submit leaves it alone while busy_)
        ForesightSwap* fs;
        uint64_t sgen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            work_x_.assign(x_.data(), x_.data() + (size_t) (nt * n_embd_));
            if (has_res_) {
                work_res_ = res_;
                host_res = work_res_.data();
            } else {
                host_res = nullptr;
            }
            fs = fs_;
            sgen = sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_;   // 149: the gate closed
        for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
        layer = layer0 + dj;
        want.clear();
        wconf.clear();
        const bool scored = src_->wants_scores();
        // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
        // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Strata_Dirigo fork (rwkeyes): an
        // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
        // prefetch); the order of the additions differs between the three, the output does not depend on it.
#if defined(__aarch64__) && !defined(STRATA_GPU_METAL)   // Metal (Apple silicon) keeps the plain loop below: its bf16_rows_dot_multi is a stub
        strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                  work_x_.data(), (int) nt, logits.data());
#else
        if (avx2_ok) {
            strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                      work_x_.data(), (int) nt, logits.data());
        } else if (avx1_ok) {
            strata::kernels::cpu::bf16_rows_dot_multi_avx1(routers_[(size_t) layer].data(), (int) n_expert_,
                                                           (int) n_embd_, work_x_.data(), (int) nt, logits.data());
        } else {
            // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
            // slower on a Xeon E5-2665, measured by the fork)
            const uint16_t* rw = routers_[(size_t) layer].data();
            for (int64_t r = 0; r < n_expert_; ++r) {
                const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                for (int64_t t = 0; t < nt; ++t) {
                    const float* xr = work_x_.data() + (size_t) t * (size_t) n_embd_;
                    float acc = 0.0f;
                    for (int64_t c = 0; c < n_embd_; ++c) {
                        const uint32_t bits = (uint32_t) wr[c] << 16;
                        float wf;
                        std::memcpy(&wf, &bits, sizeof wf);
                        acc += wf * xr[c];
                    }
                    logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                }
            }
        }
#endif
        const int kmax = stats_on_ ? (int) std::min<int64_t>(k_ + 10, n_expert_) : k_;
        const int ks[3] = {k_, (int) std::min<int64_t>(k_ + 4, n_expert_), kmax};
        const float depth_scale = 1.0f / (float) (1u << dj);
        if (stats_on_ && dj == 0) {
            sm.assign((size_t) (3 * words_), 0);
            votes.clear();   // (sum of 64 - rank, expert)
        }
        for (int64_t t = 0; t < nt; ++t) {
            const float* lt = logits.data() + (size_t) (t * n_expert_);
            for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
            std::partial_sort(order.begin(), order.begin() + kmax, order.end(),
                              [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
            for (int j = 0; j < kmax; ++j) {
                const int64_t e = order[(size_t) j];
                if (host_res != nullptr && host_res[(size_t) ((layer - layer0) * n_expert_ + e)] >= 0) continue;   // on the GPU
                if (j < k_) {
                    const auto it = std::find(want.begin(), want.end(), e);
                    // confidence: 1 for a token's top pick down to 1/k_ for its k_-th, the best over the window's tokens,
                    // halved for every layer further ahead than the next (a deeper guess is less often right)
                    const float c = (float) (k_ - j) / (float) k_ * depth_scale;
                    if (it == want.end()) { want.push_back(e); wconf.push_back(c); }
                    else if (scored && c > wconf[(size_t) (it - want.begin())]) wconf[(size_t) (it - want.begin())] = c;
                    if (stats_on_ && dj == 0) {
                        auto vit = std::find_if(votes.begin(), votes.end(), [&](const auto& v) { return v.second == (int32_t) e; });
                        if (vit == votes.end()) votes.emplace_back(64 - j, (int32_t) e);
                        else vit->first += 64 - j;
                    }
                }
                if (stats_on_ && dj == 0)
                    for (int s = 0; s < 3; ++s)
                        if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
            }
        }
        if (stats_on_ && dj == 0) {
            std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < kVoteN; ++i)
                pvote_[(size_t) (layer * kVoteN + i)].store(i < (int) votes.size() ? votes[(size_t) i].second + 1 : 0,
                                                            std::memory_order_relaxed);
            for (int64_t i = 0; i < 3 * words_; ++i)
                pmask_[(size_t) (layer * 3 * words_ + i)].store(sm[(size_t) i], std::memory_order_relaxed);
            pstamp_[(size_t) layer].store(sgen + 1, std::memory_order_release);
        }
        if (scored) src_->warm_scored(layer, want.data(), wconf.data(), (int64_t) want.size(), dj + 1);
        else src_->warm(layer, want.data(), (int64_t) want.size());
        if (fs != nullptr && dj == 0)   // the next layer only: a deeper guess is too often wrong to spend a copy on
            for (const int64_t e : want) fs->predict(src_, layer, (int32_t) e);
        predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
    }
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    (void) ids;
    (void) k;
    if (!staged()) return;
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        if (layer != last_layer_) {
            ++epoch_;
            new_window = layer < last_layer_;
            last_layer_ = layer;
            io_epoch_.store(epoch_, std::memory_order_relaxed);   // 149-prefetch: the workers' deadline clock
        }
    }
    if (new_window && io_sched_) io_window_tick();
    if (new_window && gate_on_ && tl_decode) { gate_capacity(); gate_tick(); }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {
    // the io-prefetch staging of the experts.bin tier is the decode's: the prompt path keeps reading the mapping
    // (its own read-ahead hints), so this answers as it did without io prefetch
    if ((role_ptr_.empty() && direct_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    const uintptr_t pg = (uintptr_t) os_page_size();
    const bool pg_pow2 = pg != 0 && (pg & (pg - 1)) == 0;
    const unsigned pg_shift = pg_pow2 ? (unsigned) __builtin_ctzll((unsigned long long) pg) : 0u;
    thread_local std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a);
            const size_t np = pg_pow2 ? ((len + pg - 1) >> pg_shift) : ((len + pg - 1) / pg);
            vec.resize(np);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// pp-opt: the prompt path streams a chunk's experts in file order, so a stager thread's run of jobs is mostly
// neighbouring blobs of experts.bin.  One read_direct batch merges them into requests of up to 32 MiB (kMerge) where
// copy_blob made one ~2 MB request each - and NTFS serves the unbuffered reads of a mapped file one at a time, so the
// request size is what sets the rate (see read_direct).  The blobs the RAM copy holds are copied as before.
bool FileExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) return ExpertSource::copy_blobs(layers, experts, dst, n);
    thread_local std::vector<Fill> fills;
    fills.clear();
    if (fills.capacity() < n) fills.reserve(n);
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
        const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_) {
            const uint8_t* held = resident_blob(index);
            if (held == nullptr && !override_.empty()) held = override_[index];
            if (held != nullptr) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 1 < n) {
                    const int64_t nl = layers[i + 1], ne = experts[i + 1];
                    if (nl >= 0 && ne >= 0 && nl < n_layers_ && ne < n_expert_) {
                        const uint8_t* nxt_held = resident_blob((size_t) nl * (size_t) n_expert_ + (size_t) ne);
                        if (nxt_held != nullptr) __builtin_prefetch(nxt_held, 0, 1);
                    }
                    if (dst[i + 1] != nullptr) __builtin_prefetch(dst[i + 1], 1, 1);
                }
#endif
                std::memcpy(dst[i], held, (size_t) layer_blob_bytes_[(size_t) l]);
                continue;
            }
        }
        fills.push_back({0, l, e, dst[i]});
        bytes += layer_blob_bytes_[(size_t) l];
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(fills.data(), fills.size()))
        for (const Fill& f : fills)   // a failed batch: each blob on its own (copy_from_files falls back to the mapping)
            if (!copy_from_files(f.layer, f.e, f.dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (unmapped_) return nullptr;            // pp-opt: drop_mapping closed the view; read_direct reads them
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    static std::atomic<int8_t> cached_file_release{-1};
    int8_t rel_flag = cached_file_release.load(std::memory_order_relaxed);
    if (rel_flag < 0) {
        const char* v = std::getenv("STRATA_FILE_RELEASE");
        rel_flag = (v != nullptr && std::strcmp(v, "1") == 0) ? 1 : 0;
        cached_file_release.store(rel_flag, std::memory_order_relaxed);
    }
    if (rel_flag == 0) return 0;
#endif
    if (base_ == nullptr || unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const uint64_t page = os_page_size();
    const bool pow2 = page != 0 && (page & (page - 1)) == 0;
    const uint64_t mask = page - 1;
    // These read-only file views are not CUDA-registered. Resolve the file spans directly; shared boundary pages stay.
    auto trim = [&](const uint8_t* p, uint64_t bytes) -> uint64_t {
        const uint64_t misalignment = pow2 ? ((uintptr_t) p & mask) : ((uintptr_t) p % page);
        const uint64_t skip = misalignment == 0 ? 0 : page - misalignment;
        if (bytes <= skip) return 0;
        const uint64_t whole = pow2 ? ((bytes - skip) & ~mask) : ((bytes - skip) / page * page);
        if (whole == 0) return 0;
#if defined(_WIN32)
        SetLastError(ERROR_SUCCESS);
        if (!VirtualUnlock((LPVOID) (p + (size_t) skip), (SIZE_T) whole)) {
            const DWORD error = GetLastError();
            if (error != ERROR_NOT_LOCKED) {
                std::fprintf(stderr, "FileExpertSource: cannot trim mapped pages for layer %lld expert %lld "
                                     "(%llu bytes, Windows error %lu)\n",
                             (long long) layer, (long long) expert, (unsigned long long) whole,
                             (unsigned long) error);
                std::fflush(stderr);
                return 0;
            }
        }
#else
        if (madvise((void*) (p + (size_t) skip), (size_t) whole, MADV_DONTNEED) != 0) return 0;
#endif
        return whole;
    };
    if (role_ptr_.empty()) {
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, layer_blob_bytes_[(size_t) layer]);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]), role_bytes_[i]);
    }
    return bytes;
}

