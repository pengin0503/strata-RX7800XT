bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
    if (n == 0) return true;
    if (fills == nullptr) return false;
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
    if (direct_.empty()) return false;
    sc.win.clear();
    auto push_win = [&](int file, uint64_t off, uint64_t per, uint64_t at, uint8_t* dst) -> bool {
        if (per == 0) return true;
        if (file < 0 || (size_t) file >= direct_.size()) return false;
        if (per > (std::numeric_limits<uint64_t>::max)() - off) return false;
        const uint64_t end = off + per;
        if (end > (std::numeric_limits<uint64_t>::max)() - (kSector - 1)) return false;
        const uint64_t a0 = off / kSector * kSector;
        const uint64_t a1 = (end + kSector - 1) / kSector * kSector;
        sc.win.push_back({file, a0, a1 - a0, off - a0, per, at, dst, 0, 0});
        return true;
    };
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if ((size_t) f.layer >= layer_blob_bytes_.size() || (size_t) f.layer >= layer_offsets_.size()) return false;
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            if (per == 0) continue;
            if ((uint64_t) f.e > (std::numeric_limits<uint64_t>::max)() / per) return false;
            const uint64_t span = (uint64_t) f.e * per;
            if (span > (std::numeric_limits<uint64_t>::max)() - layer_offsets_[(size_t) f.layer]) return false;
            if (!push_win(0, layer_offsets_[(size_t) f.layer] + span, per, 0, f.dst)) return false;
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) f.layer * 3u + (size_t) r;
            if (i >= role_bytes_.size() || i >= role_file_.size() || i >= role_ptr_.size()) return false;
            const uint64_t per = role_bytes_[i];
            const int rf = role_file_[i];
            if (rf < 0 || (size_t) rf >= maps_.size() || (size_t) rf >= direct_.size()) return false;
            const Map& m = maps_[(size_t) rf];
            if (role_ptr_[i] == nullptr || m.base == nullptr || role_ptr_[i] < m.base) return false;
            if (per > 0 && (uint64_t) f.e > (std::numeric_limits<uint64_t>::max)() / per) return false;
            const uint64_t base_off = (uint64_t) (role_ptr_[i] - m.base);
            const uint64_t span = (uint64_t) f.e * per;
            if (span > (std::numeric_limits<uint64_t>::max)() - base_off) return false;
            if (!push_win(rf, base_off + span, per, at, f.dst)) return false;
            if(per>std::numeric_limits<uint64_t>::max()-at)return false;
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
            const uint64_t merge_end = (std::max)(end, xend);
            if (end <= (std::numeric_limits<uint64_t>::max)() - kGap && x.a0 <= end + kGap && merge_end - q.a0 <= kMerge) {
                if (xend > end) {
                    const uint64_t add = xend - end;
                    if (add > (std::numeric_limits<uint64_t>::max)() - total) return false;
                    total += add;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        if (x.size > (std::numeric_limits<uint64_t>::max)() - total) return false;
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (total > (uint64_t) (std::numeric_limits<size_t>::max)() - ((1u << 20) - 1u)) return false;
        if (sc.buf != nullptr) { VirtualFree(sc.buf, 0, MEM_RELEASE); sc.buf = nullptr; sc.cap = 0; }
        const size_t next_cap = (size_t) ((total + ((1u << 20) - 1u)) & ~uint64_t((1u << 20) - 1u));
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, next_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
        sc.cap = next_cap;
    }
    // All potentially throwing metadata allocations precede overlapped
    // submission; even a caller's OOM fallback may reuse these loaned bytes.
    sc.ev.reserve(sc.req.size());
    while (sc.ev.size() < sc.req.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.req.size(), OVERLAPPED{});
    std::vector<DWORD>& got=sc.got;
    got.assign(sc.req.size(),0);
    // every request in flight before the first wait: the drive sees the whole batch as one queue
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (r.size > (std::numeric_limits<DWORD>::max)() ||
            (!ReadFile(r.h, sc.buf + r.pos, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING)) {
            ok = false;
            break;
        }
        ++issued;
    }
    for (size_t q=0;q<issued;++q) {
        if(!GetOverlappedResult(sc.req[q].h,&sc.ov[q],&got[q],TRUE)) {
            ok=false;
            if(!HasOverlappedIoCompleted(&sc.ov[q])) {
                (void)CancelIoEx(sc.req[q].h,&sc.ov[q]);
                DWORD ignored=0;
                (void)GetOverlappedResult(sc.req[q].h,&sc.ov[q],&ignored,TRUE);
                if(!HasOverlappedIoCompleted(&sc.ov[q]))
                    exit_device_error("expert direct I/O receipt","overlapped read still pending after cancellation");
            }
        }
    }
    if (!ok || issued < sc.req.size()) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        const uint64_t g = (uint64_t) got[x.req];
        if (x.in_req > g || x.skip > g - x.in_req || x.n > g - x.in_req - x.skip) return false;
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
        void retire_context() noexcept {
            if(!retire_expert_aio_context(ctx,[](aio_context_t c){return syscall(SYS_io_destroy,c);},[]{return errno;}))
                exit_device_error("expert direct I/O receipt","io_destroy failed: completion cannot be proven");
        }
        ~Scratch() {
            // The kernel may still own the bounce or a direct-final staging
            // address. Destruction must be positively fenced before free.
            retire_context();
            std::free(buf);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    const size_t per_fill = role_ptr_.empty() ? 1u : 3u;
    if (n > std::numeric_limits<size_t>::max() / per_fill) return false;
    const size_t est_win = n * per_fill;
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
            if ((size_t) f.layer >= layer_offsets_.size() || (size_t) f.layer >= layer_blob_bytes_.size()) return false;
            if (!push_win(0, layer_offsets_[(size_t) f.layer], (uint64_t) f.e, layer_blob_bytes_[(size_t) f.layer], 0, f.dst))
                return false;
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            if (i >= role_bytes_.size() || i >= role_file_.size() || i >= role_ptr_.size()) return false;
            const uint64_t per = role_bytes_[i];
            const int rf = role_file_[i];
            if (rf < 0 || (size_t) rf >= maps_.size() || (size_t) rf >= active_fds.size()) return false;
            const Map& m = maps_[(size_t) rf];
            if (role_ptr_[i] < m.base) return false;
            if (!push_win(rf, (uint64_t) (role_ptr_[i] - m.base), (uint64_t) f.e, per, at, f.dst)) return false;
            if (per > std::numeric_limits<uint64_t>::max() - at) return false;
            at += per;
        }
    }
    if (sc.win.empty()) return true;
    sc.req.clear();
    uint64_t total = 0;
    if (sc.win.size() == 1) {
        Window& x = sc.win[0];
        if (x.file < 0 || (size_t) x.file >= active_fds.size()) return false;
        const int fd = (int) (intptr_t) active_fds[(size_t) x.file];
        if (fd < 0) return false;
        sc.req.push_back({fd, x.a0, x.size, 0});
        total = x.size;
        x.req = 0;
        x.in_req = 0;
    } else {
        bool already_sorted = true;
        for (size_t w = 1; w < sc.win.size(); ++w) {
            const Window& prev = sc.win[w - 1];
            const Window& cur = sc.win[w];
            if (cur.file < prev.file || (cur.file == prev.file && cur.a0 < prev.a0)) {
                already_sorted = false;
                break;
            }
        }
        if (!already_sorted) {
            sc.order.resize(sc.win.size());
            for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
            std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
                return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
            });
        }
        int last_file = -1;
        for (size_t idx = 0; idx < sc.win.size(); ++idx) {
            Window& x = sc.win[already_sorted ? idx : sc.order[idx]];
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
            const int fd = (int) (intptr_t) active_fds[(size_t) x.file];
            if (fd < 0) return false;
            if (total > std::numeric_limits<uint64_t>::max() - x.size) return false;
            sc.req.push_back({fd, x.a0, x.size, total});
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
        if (r.size > (uint64_t) std::numeric_limits<int64_t>::max() ||
            r.a0 > (uint64_t) std::numeric_limits<int64_t>::max() - r.size ||
            (r.a0 & kSectorMask) != 0 || (r.size & kSectorMask) != 0 || (r.pos & kSectorMask) != 0) {
            return false;
        }
        uint64_t got_b = 0;
        if (r.size == 0) { sc.got[0] = 0; }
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
                if (r.size > (uint64_t) std::numeric_limits<int64_t>::max() ||
                    r.a0 > (uint64_t) std::numeric_limits<int64_t>::max() - r.size ||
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
                if (r > 0) {
                    if(size_t(r)>wn-queued){sc.retire_context();return false;}
                    queued+=size_t(r);continue;
                }
                if (r < 0 && errno == EINTR) continue;
                ok = false;
                break;
            }
            ExpertAioWaveReceipt<(size_t)kDepth> receipt(w0,queued);
            for (size_t done = 0; done < queued;) {
                const long remain = (long) (queued - done);
                const long r = syscall(SYS_io_getevents, sc.ctx, remain, remain, sc.ev.data(), nullptr);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    // Unknown completion: fallback may overwrite the same
                    // buffers only after successful destruction (not merely
                    // an attempted syscall or resetting the context number).
                    sc.retire_context();return false;
                }
                if(r==0 || r>remain){sc.retire_context();return false;}
                for(long j=0;j<r;++j) {
                    const io_event& e=sc.ev[(size_t)j];
                    if(e.data<w0 || e.data-w0>=queued ||
                       !receipt.accept(e.data,(uintptr_t)e.obj,(uintptr_t)&sc.cb[(size_t)e.data-w0],
                                       e.res,e.res2,sc.req[(size_t)e.data].size)) {
                        sc.retire_context();return false;
                    }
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
            if(!receipt.complete()){sc.retire_context();return false;}
        }
    }
    if (!ok) return false;
    for (size_t wi = 0; wi < sc.win.size(); ++wi) {
        const Window& x = sc.win[wi];
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        if (sc.req[x.req].final || x.n == 0) continue;
#if defined(__GNUC__) || defined(__clang__)
        if (wi + 1 < sc.win.size()) {
            const Window& nxt = sc.win[wi + 1];
            if (!sc.req[nxt.req].final && nxt.n > 0) {
                __builtin_prefetch(io_buffer(sc.req[nxt.req]) + nxt.in_req + nxt.skip, 0, 1);
                __builtin_prefetch(nxt.dst + nxt.at, 1, 1);
            }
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
    if (experts == nullptr || n <= 0 || layer < 0 || layer >= n_layers_ ||
        (size_t)layer>=layer_blob_bytes_.size() || !layer_blob_bytes_[(size_t)layer]) return;
#if defined(_WIN32)
    // PR #11 Wave 4 (opt-in, default OFF): STRATA_WIN32_PVM_BLOB=1 enables coalesced PrefetchVirtualMemory
    // for packed experts.bin on Windows 11 (where Linux io_pf_ threads are disabled).
    static std::atomic<int8_t> cached_win32_pvm_blob{-1};
    int8_t pvm_blob_flag = cached_win32_pvm_blob.load(std::memory_order_relaxed);
    if (pvm_blob_flag < 0) {
        const char* v = std::getenv("STRATA_WIN32_PVM_BLOB");
        pvm_blob_flag = (v != nullptr && std::strcmp(v, "1") == 0) ? 1 : 0;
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
    const size_t per_exp = role_ptr_.empty() ? 1u : 3u;
    const size_t est_spans = (size_t) n <= std::numeric_limits<size_t>::max() / per_exp ? (size_t) n * per_exp : 0u;
    thread_local std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.clear();

#else
    const uintptr_t pg = (uintptr_t) os_page_size();
    const size_t per_exp = role_ptr_.empty() ? 1u : 3u;
    const size_t est_spans = (size_t) n <= std::numeric_limits<size_t>::max() / per_exp ? (size_t) n * per_exp : 0u;
    thread_local std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    spans.clear();

#endif
    bool hints_reserved=false,hints_ok=true;
    auto ensure_hints=[&] {
        if(hints_reserved)return hints_ok;
        hints_reserved=true;
        if(!est_spans){hints_ok=false;return false;}
        try{
#if defined(_WIN32)
            if(ranges.capacity()<est_spans)ranges.reserve(est_spans);
#else
            if(spans.capacity()<est_spans)spans.reserve(est_spans);
#endif
        }catch(const std::bad_alloc&){hints_ok=false;}
         catch(const std::length_error&){hints_ok=false;}
        return hints_ok;
    };
    const uint64_t layer_per = (allow_win32_blob || allow_linux_blob) ? layer_blob_bytes_[(size_t) layer] : 0;
#if defined(_WIN32)
    const uint64_t layer_off = allow_win32_blob ? layer_offsets_[(size_t) layer] : 0;
#endif
    const size_t layer_base_idx = (size_t) layer * (size_t) n_expert_;
    const size_t role_base = (size_t) (3 * layer);
    uint64_t warmed = 0;
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = layer_base_idx + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                                    // in the RAM copy
        if(!override_.empty() && override_[index])continue; // RAM override already owns the bytes
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        ++warmed;
        if (io_pf_ && direct_.empty() && gate_open()) {   // read it ahead with pread on the I/O threads (instead of an madvise hint)
            if (io_ahead_) io_enqueue(layer, e, true);
            continue;
        }
#if defined(_WIN32)
        if (allow_win32_blob && ensure_hints()) {
            if (layer_per > 0 && layer_per <= (std::numeric_limits<SIZE_T>::max)()) {
                const uint8_t* p = mapped_blob(layer, e);
                if (p != nullptr) ranges.push_back({(PVOID) p, (SIZE_T) layer_per});
            }
            continue;
        }
#else
        if (allow_linux_blob && ensure_hints()) {
            if (layer_per > 0) append_page_span(spans, mapped_blob(layer, e), layer_per, pg);
            continue;
        }
#endif
        if (role_ptr_.empty() || unmapped_ || role_base + 2 >= role_bytes_.size() || role_base + 2 >= role_ptr_.size() ||
            !ensure_hints()) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = role_base + (size_t) r;
            const uint64_t rb = role_bytes_[i];
            if (rb == 0 || role_ptr_[i] == nullptr) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * rb);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) rb});
#else
            append_page_span(spans, p, rb, pg);
#endif
        }
    }
    if (warmed > 0) warm_count_.fetch_add(warmed, std::memory_order_relaxed);
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
    if (!spans.empty()) madvise_coalesced_willneed(spans);
#endif
}

// Host-only predictor, also exercised directly by the mailbox fixture.
#include "router_lookahead.inl"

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
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0 ||
        n_layers_ > std::numeric_limits<int64_t>::max() / n_expert_) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    const uintptr_t pg = (uintptr_t) os_page_size();
    if (pg == 0) return -1.0;
    const bool pg_pow2 = (pg & (pg - 1)) == 0;
    const unsigned pg_shift = pg_pow2 ? (unsigned) __builtin_ctzll((unsigned long long) pg) : 0u;
    thread_local std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t a = pg_pow2 ? ((uintptr_t) p & ~(pg - 1)) : ((uintptr_t) p / pg * pg);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a);
            const size_t np = pg_pow2 ? ((len + pg - 1) >> pg_shift) : ((len + pg - 1) / pg);
            if (np == 0) continue;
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
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_ ||
        (size_t) layer >= layer_blob_bytes_.size())
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (bytes == 0) return true;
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
    if (n == 0) return true;
    if (layers == nullptr || experts == nullptr || dst == nullptr) return false;
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) return ExpertSource::copy_blobs(layers, experts, dst, n);
    if (base_ == nullptr) return false;
    thread_local std::vector<Fill> fills;
    fills.clear();
    try {if (fills.capacity() < n) fills.reserve(n);}
    catch(const std::bad_alloc&) {return ExpertSource::copy_blobs(layers,experts,dst,n);}
    catch(const std::length_error&) {return ExpertSource::copy_blobs(layers,experts,dst,n);}
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_ ||
            (size_t) l >= layer_blob_bytes_.size()) return false;
        const uint64_t lbytes = layer_blob_bytes_[(size_t) l];
        if (lbytes == 0) continue;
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
                std::memcpy(dst[i], held, (size_t) lbytes);
                continue;
            }
        }
        fills.push_back({0, l, e, dst[i]});
        bytes = bytes > std::numeric_limits<uint64_t>::max() - lbytes
                    ? std::numeric_limits<uint64_t>::max()
                    : bytes + lbytes;
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    bool read_ok=false;
    try {read_ok=read_direct(fills.data(),fills.size());}
    catch(const std::bad_alloc&){}
    catch(const std::length_error&){}
    if (!read_ok)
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
    if (page == 0) return 0;
    const bool pow2 = (page & (page - 1)) == 0;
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
        if ((size_t) layer >= layer_blob_bytes_.size()) return 0;
        const uint64_t bb = layer_blob_bytes_[(size_t) layer];
        if (bb == 0) return 0;
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, bb);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        if (i >= role_bytes_.size() || i >= role_ptr_.size()) continue;
        const uint64_t rb = role_bytes_[i];
        if (rb == 0 || role_ptr_[i] == nullptr) continue;
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * rb), rb);
    }
    return bytes;
}

