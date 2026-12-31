// ================================ CS-T: THE GGUF SHARDS IN PLACE ================================
//
// A native pack without experts.bin: every file native_experts.txt names is mapped (MapViewOfFile / mmap, no
// flag - the same retention argument as experts.bin above), and an expert's blob [gate rows | up rows | down rows]
// is three slices of three tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a
// blob is assembled when it is asked for (`blob`, into a small pool of buffers) or copied where it is needed
// (`copy_blob`: the RAM copy, the prompt path's pinned stager buffers).
namespace {
using ExpertGgufFiles = std::map<std::string, std::unique_ptr<strata::GgufFile>>;
bool check_experts_gguf_files(const std::string&, const strata::kernels::cpu::ExpertLayout&, std::string&,
                             ExpertGgufFiles&);
}
bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
#if defined(_WIN32)
    const bool checked = check_experts_gguf(gguf_, lay, err);
#else
    ExpertGgufFiles files;
    const bool checked = check_experts_gguf_files(gguf_, lay, err, files);
#endif
    if (!checked) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    auto cleanup_maps = [&]() {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr) UnmapViewOfFile(m.base);
            if (m.mapping != nullptr) CloseHandle(m.mapping);
            if (m.file != nullptr && m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
#else
            if (m.base != nullptr && m.bytes > 0) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        paths_.clear();
        role_ptr_.clear();
        role_bytes_.clear();
        role_file_.clear();
    };
    if (n_layers_ <= 0 || n_expert_ <= 0 ||
        n_layers_ > (std::numeric_limits<int64_t>::max)() / 3 ||
        n_layers_ > (std::numeric_limits<int64_t>::max)() / n_expert_ ||
        lay.fmt.size() < (size_t) n_layers_ || lay.bytes.size() < (size_t) n_layers_ ||
        layer_blob_bytes_.size() < (size_t) n_layers_) {
        err = "FileExpertSource: invalid GGUF expert layout geometry";
        return false;
    }
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        if (lay.bytes[(size_t) l] < fm.down_off ||
            fm.up_off > fm.down_off || fm.up_off > fm.down_off - fm.up_off ||
            lay.bytes[(size_t) l] > layer_blob_bytes_[(size_t) l]) {
            cleanup_maps();
            err = "FileExpertSource: invalid GGUF expert role offsets exceed layer blob bytes";
            return false;
        }
        const uint64_t per[3] = {fm.up_off, fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            if (lay.gguf_file.size() > i && !lay.gguf_file[i].empty()) {
                const std::filesystem::path rel_shard(lay.gguf_file[i]);
                bool bad_rel = rel_shard.is_absolute();
                for (const auto& part : rel_shard) if (part == "..") { bad_rel = true; break; }
                if (bad_rel) {
                    cleanup_maps();
                    err = "FileExpertSource: invalid GGUF shard path in native_experts.txt: " + lay.gguf_file[i];
                    return false;
                }
            }
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf_;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
#if defined(_WIN32)
                const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
                if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
                HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                LARGE_INTEGER sz{};
                if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) {
                    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                    cleanup_maps();
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                HANDLE mh = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (view == nullptr) {
                    if (mh != nullptr) CloseHandle(mh);
                    CloseHandle(f);
                    cleanup_maps();
                    err = "FileExpertSource: cannot map " + path;
                    return false;
                }
                m.file = f;
                m.mapping = mh;
                m.bytes = (uint64_t) sz.QuadPart;
                m.base = (const uint8_t*) view;
#else
                const auto f = files.find(path);
                const int fd = f != files.end() ? f->second->duplicate_readonly_fd() : -1;
                struct stat st{};
                if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0 ||
                    uint64_t(st.st_size) != f->second->file_size()) {
                    if (fd >= 0) ::close(fd);
                    cleanup_maps();
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (view == MAP_FAILED) { ::close(fd); cleanup_maps(); err = "FileExpertSource: cannot map " + path; return false; }
                advise_mapped_experts(view, (size_t) st.st_size, path, fd);
                m.fd = fd;
                m.bytes = (uint64_t) st.st_size;
                m.base = (const uint8_t*) view;
#endif
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(path, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            if (i >= lay.gguf_off.size() ||
                (per[r] > 0 && (uint64_t) n_expert_ > (std::numeric_limits<uint64_t>::max)() / per[r])) {
                cleanup_maps();
                err = "FileExpertSource: GGUF expert span metadata overflow in " + path;
                return false;
            }
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert_;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                cleanup_maps();
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
        }
    }
    if (maps_.empty()) { cleanup_maps(); err = "FileExpertSource: no GGUF shards mapped"; return false; }
    base_ = maps_.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    open_verify_handles();   // NAN879-LAB: no-op unless STRATA_BLOB_VERIFY=1
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if ((size_t) layer < layer_blob_bytes_.size() && layer_blob_bytes_[(size_t) layer] == 0) return true;
    if (!direct_.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) {
            verify_blob(layer, expert, dst);   // NAN879-LAB: no-op unless STRATA_BLOB_VERIFY=1
            return true;
        }
        direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
#if defined(__linux__)
    if (io_pf_ || io_stats_) {   // count what the page cache holds; with io prefetch, read what it does not with pread
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        if (ns > 0) {
            const bool dec = in_decode();
            const bool allow_pread = io_pf_ && !(dec && !gate_open());
            uint64_t sum_res = 0, sum_uncached = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].n == 0) continue;
                const uint64_t res = resident_in(sp[i].p, sp[i].n);
                sum_res += res;
                sum_uncached += (sp[i].n - res);
                if (allow_pread && res < sp[i].n && sp[i].fd >= 0) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    if (ok) {
                        io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                        continue;
                    }
                }
                std::memcpy(dst + sp[i].at, sp[i].p, (size_t) sp[i].n);
            }
            if (sum_res > 0) io_cached_.fetch_add(sum_res, std::memory_order_relaxed);
            if (sum_uncached > 0) io_uncached_.fetch_add(sum_uncached, std::memory_order_relaxed);
            if (gate_on_ && dec) {
                if (sum_res > 0) gate_c_.fetch_add(sum_res, std::memory_order_relaxed);
                if (sum_uncached > 0) gate_u_.fetch_add(sum_uncached, std::memory_order_relaxed);
            }
            return true;
        }
    }
#endif
    if (!role_ptr_.empty()) {
        if (unmapped_) return false;   // drop_mapping closed the GGUF views: only the unbuffered reads remain
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr) return false;
#if defined(__GNUC__) || defined(__clang__)
            if (r + 1 < 3 && role_ptr_[i + 1] != nullptr) {
                const uint8_t* nxt = role_ptr_[i + 1] + (size_t) ((uint64_t) expert * role_bytes_[i + 1]);
                const uint64_t nbytes = role_bytes_[i + 1];
                for (uint64_t pf = 0; pf < nbytes && pf < 256u; pf += 64u) __builtin_prefetch(nxt + pf, 0, 1);
            }
#endif
            const uint64_t per = role_bytes_[i];
            if (per > 0) std::memcpy(dst + at, role_ptr_[i] + (size_t) ((uint64_t) expert * per), (size_t) per);
            at += per;
        }
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    const size_t nbytes = (size_t) layer_blob_bytes_[(size_t) layer];
    if (nbytes > 0) std::memcpy(dst, b, nbytes);
    return true;
}

// NAN879-LAB diagnostic (see expert_source.hpp).  Plain buffered reads of the very byte ranges
// read_direct just delivered - an independent channel through the file cache.  The offsets are
// the same arithmetic read_direct uses (role_ptr_[i] - m.base survives drop_mapping: the bases
// stay only as numbers for the offsets).
void FileExpertSource::open_verify_handles() {
#if defined(_WIN32)
    const char* v = std::getenv("STRATA_BLOB_VERIFY");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return;
    verify_on_.store(true, std::memory_order_relaxed);
    const char* d = std::getenv("STRATA_BLOB_VERIFY_DELAY_SEC");
    long delay_sec = 0;
    if (d != nullptr && *d != '\0' && parse_env_long(d, delay_sec) && delay_sec > 0) {
        verify_delay_ms_ = (int64_t) delay_sec * 1000;
    }
    verify_t0_ = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "strata nan879-verify: ON (STRATA_BLOB_VERIFY=1): %zu shard file(s), per-thread synchronous handles; every read_direct blob is re-read and compared%s\n",
                 paths_.size(),
                 verify_delay_ms_ > 0 ? "; verification holds off for the startup fill (STRATA_BLOB_VERIFY_DELAY_SEC)" : "");
#endif
}

void FileExpertSource::verify_blob(int64_t layer, int64_t expert, const uint8_t* dst) const {
    if (!verify_on_.load(std::memory_order_relaxed)) return;
    if (role_ptr_.empty() || expert < 0 || expert >= n_expert_ || layer < 0 || layer >= n_layers_) return;
    if (verify_delay_ms_ > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - verify_t0_).count() <
            verify_delay_ms_)
        return;   // still in the startup fill: verifying every blob there slows the load down for nothing
#if defined(_WIN32)
    // Every blob is read TWICE into separate buffers (zeroed first).  The two buffered reads must
    // agree with each other: when they do not, the buffered channel itself is unreliable at this
    // moment (counted, no verdict).  A MISMATCH is reported only when both buffered reads agree
    // with each other and differ from what read_direct delivered - that cannot be our buffer.
    thread_local std::vector<uint8_t> tmp, tmp2;
    if ((size_t) layer >= layer_blob_bytes_.size()) return;
    const uint64_t blob = layer_blob_bytes_[(size_t) layer];
    verify_blob_n_.fetch_add(1, std::memory_order_relaxed);
    uint64_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        if (i >= role_file_.size() || i >= role_bytes_.size() || i >= role_ptr_.size()) return;
        const size_t fi = (size_t) role_file_[i];
        if (fi >= paths_.size() || fi >= maps_.size()) return;   // not a mapped-GGUF pack
        const uint64_t per = role_bytes_[i];
        if (per > blob - at) return;
        const uint64_t off = (uint64_t) (reinterpret_cast<uintptr_t>(role_ptr_[i]) -
                                         reinterpret_cast<uintptr_t>(maps_[fi].base)) +
                             (uint64_t) expert * per;
        if (tmp.size() < (size_t) per) { tmp.resize((size_t) per); tmp2.resize((size_t) per); }
        std::memset(tmp.data(), 0, (size_t) per);
        std::memset(tmp2.data(), 0, (size_t) per);
        // One synchronous, thread-owned handle per shard file: no shared file pointer between the
        // pool workers, no overlapped state, nothing another thread could move underneath us.
        // The handles live for the thread's lifetime; the OS closes them at process exit.
        thread_local std::vector<HANDLE> tls;
        if (tls.size() < paths_.size()) tls.resize(paths_.size(), nullptr);
        HANDLE h = tls[fi];
        if (h == nullptr) {
            const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
            if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) h = nullptr;
            tls[fi] = h;
        }
        if (h == nullptr) return;   // could not open this shard on this thread
        const auto read_fail = [layer, expert, r, off, per](const char* what, DWORD err, DWORD got, DWORD want) {
            std::fprintf(stderr,
                         "strata nan879-verify: BUFFERED READ FAILED (%s, error %lu, got %lu of %lu) layer %lld expert %lld role %d off %llu per %llu\n",
                         what, (unsigned long) err, (unsigned long) got, (unsigned long) want,
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
        };
        auto read_span = [h, off, per, layer, expert, r, &read_fail](std::vector<uint8_t>& buf) {
            LARGE_INTEGER pos;
            pos.QuadPart = (LONGLONG) off;
            if (SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) == 0) {
                read_fail("seek", GetLastError(), 0, 0);
                return false;
            }
            uint64_t done = 0;
            while (done < per) {
                const DWORD chunk = (DWORD) std::min<uint64_t>(per - done, 4ull << 20);
                DWORD got = 0;
                if (!ReadFile(h, buf.data() + done, chunk, &got, nullptr)) {
                    read_fail("read", GetLastError(), got, chunk);
                    return false;
                }
                if (got != chunk) {
                    read_fail("short", 0, got, chunk);
                    return false;
                }
                done += got;
            }
            return true;
        };
        const bool ok1 = read_span(tmp);
        const bool ok2 = ok1 ? read_span(tmp2) : false;
        if (!ok1 || !ok2) {
            verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "strata nan879-verify: BUFFERED READ FAILED layer %lld expert %lld role %d off %llu per %llu\n",
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
            return;
        }
        if (std::memcmp(tmp.data(), tmp2.data(), (size_t) per) != 0) {
            verify_channel_n_.fetch_add(1, std::memory_order_relaxed);   // channel read differently twice: no verdict
            return;
        }
        const uint8_t* a = dst + at;
        for (uint64_t k = 0; k < per; ++k) {
            if (a[k] != tmp[k]) {
                verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
                const uint64_t logged = verify_bad_logged_.fetch_add(1, std::memory_order_relaxed);
                if (logged < 200) {
                    const uint64_t lo = k >= 16 ? k - 16 : 0;
                    const uint64_t hi = std::min<uint64_t>(per, k + 16);
                    char hx[3][200] = {"", "", ""};
                    for (uint64_t j = lo, w = 0; j < hi && w + 3 < sizeof hx[0]; ++j, w += 3) {
                        std::snprintf(hx[0] + w, 4, "%02x ", a[j]);
                        std::snprintf(hx[1] + w, 4, "%02x ", tmp[j]);
                        std::snprintf(hx[2] + w, 4, "%02x ", tmp2[j]);
                    }
                    std::fprintf(stderr,
                                 "strata nan879-verify: MISMATCH layer %lld expert %lld role %d shard %s off %llu first-diff +%llu: direct 0x%02x buffered 0x%02x\n"
                                 "  direct   [%llu..%llu): %s\n  buffered [%llu..%llu): %s\n  buffered2[%llu..%llu): %s (blob %llu, byte %llu of %llu, logged %llu)\n",
                                 (long long) layer, (long long) expert, r, paths_[fi].c_str(),
                                 (unsigned long long) off, (unsigned long long) k, a[k], tmp[k],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[0],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[1],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[2],
                                 (unsigned long long) blob, (unsigned long long) (at + k),
                                 (unsigned long long) blob, (unsigned long long) logged);
                }
                // v3 arbitration at the moment of a confirmed mismatch: map the same span through the
                // memory manager (an independent channel; the view is created and closed here so the
                // engine's unmapped direct state is untouched the rest of the time) and give a verdict.
                if (verify_arb_n_.fetch_add(1, std::memory_order_relaxed) < 50) {
                    auto first_diff = [](const uint8_t* x, const uint8_t* y, uint64_t n) {
                        for (uint64_t i = 0; i < n; ++i)
                            if (x[i] != y[i]) return i;
                        return n;
                    };
                    const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
                    std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
                    if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
                    HANDLE mf = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                    if (mf == INVALID_HANDLE_VALUE) {
                        std::fprintf(stderr, "strata nan879-verify: ARBITRATION open failed (error %lu)\n",
                                     GetLastError());
                        return;
                    }
                    HANDLE sec = CreateFileMappingW(mf, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    void* vbase = sec != nullptr
                                      ? MapViewOfFile(sec, FILE_MAP_READ, (DWORD) ((off >> 32) & 0xFFFFFFFFu),
                                                      (DWORD) (off & 0xFFFFFFFFu), (SIZE_T) per)
                                      : nullptr;
                    uint8_t* vraw = static_cast<uint8_t*>(vbase);
                    if (vbase == nullptr && sec != nullptr && (off & 0xFFFF) != 0) {
                        // MapViewOfFile wants a 64 KiB-aligned file offset: fall back to a rounded window
                        const uint64_t mb = off & ~(uint64_t) 0xFFFF;
                        vbase = MapViewOfFile(sec, FILE_MAP_READ, (DWORD) ((mb >> 32) & 0xFFFFFFFFu),
                                              (DWORD) (mb & 0xFFFFFFFFu), (SIZE_T) (per + (off - mb)));
                        if (vbase != nullptr) vraw = static_cast<uint8_t*>(vbase) + (off - mb);
                    }
                    if (vraw != nullptr) {
                        const uint8_t* mv = vraw;
                        const uint64_t d_diff = first_diff(a, mv, per);
                        const uint64_t b_diff = first_diff(tmp.data(), mv, per);
                        const char* verdict = d_diff < per && b_diff == per
                                                  ? "DIRECT CORRUPT (mmap agrees with the buffered re-read, not with read_direct)"
                                                  : b_diff < per && d_diff == per
                                                        ? "CHANNEL ANOMALY (mmap agrees with read_direct; the buffered re-read returned foreign bytes)"
                                                        : "mmap differs from BOTH read_direct and the buffered re-read";
                        char hxm[100] = "";
                        const uint64_t xd = d_diff < per ? d_diff : 0;
                        for (uint64_t j = xd, w = 0; j < per && w + 3 < sizeof hxm; ++j, w += 3)
                            std::snprintf(hxm + w, 4, "%02x ", mv[j]);
                        std::fprintf(stderr,
                                     "strata nan879-verify: ARBITRATION layer %lld expert %lld role %d off %llu per %llu: "
                                     "direct-vs-mmap first diff +%llu, buffered-vs-mmap first diff +%llu -> %s\n"
                                     "  mmap[%llu..%llu): %s\n",
                                     (long long) layer, (long long) expert, r, (unsigned long long) off,
                                     (unsigned long long) per, (unsigned long long) d_diff,
                                     (unsigned long long) b_diff, verdict,
                                     (unsigned long long) xd, (unsigned long long) std::min<uint64_t>(per, xd + 32), hxm);
                        UnmapViewOfFile(vbase);
                    } else {
                        std::fprintf(stderr, "strata nan879-verify: ARBITRATION map failed (error %lu)\n",
                                     GetLastError());
                    }
                    if (sec != nullptr) CloseHandle(sec);
                    CloseHandle(mf);
                }
                return;
            }
        }
        at += per;
    }
#else
    (void) dst;
#endif
}

// Pinned stage buffers (PR 1237): opt-in (STRATA_STAGE_PIN=1).  On by default they corrupted IQ3_S decode after a 4096-token
// prompt in the 0.1.41 release gate (48 tokens of id 0; off = identical to 0.1.40.4): with page-locked buffers the cache-fill
// copy is truly asynchronous, so a recycled stage buffer can be overwritten before its copy finishes.  Off until that is fixed.
#define STAGE_PIN_DEFAULT 0
constexpr uint64_t kStagePinFloor = 3ull << 30;   // RAM left available after a pinned stage buffer
void FileExpertSource::StageBufFree::operator()(uint8_t* p) const noexcept {
    if (pinned) (void) cudaFreeHost(p);
#if defined(__linux__)
    else std::free(p);
#else
    else delete[] p;
#endif
}

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once
// its blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes
// first, and never while it is being filled: the pool computes a layer's misses before it starts the next, and a
// fill (the GPU cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (stage_mu_ held): true when the blob is already there (or
// being filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
bool FileExpertSource::claim_stage(int64_t key, size_t& v, bool& fill, bool ahead) {
    constexpr uint64_t kStageSeq = 256;
    const uint64_t seq = ++stage_seq_;
    auto it = stage_of_.find(key);
    fill = false;
    if (it != stage_of_.end()) {
        v = it->second;
        stage_epoch_[v] = epoch_;
        stage_used_[v] = seq;
        stage_age_order_.touch(v,seq,epoch_);
        if (!ahead && stage_pf_[v]) {   // a layer asked for what was read ahead
            stage_pf_[v] = 0;
            io_pf_used_.fetch_add(1, std::memory_order_relaxed);
            const int64_t layer_idx = n_expert_ > 0 ? (key / n_expert_) : -1;
            if (layer_idx >= 0 && (size_t) layer_idx < layer_blob_bytes_.size()) {
                io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer_idx], std::memory_order_relaxed);
            }
        }
        return true;
    }
    const size_t n_stage = stage_buf_.size();
    v=stage_age_order_.victim(stage_busy_.data(),stage_epoch_.data(),stage_used_.data(),
                              epoch_,seq,kStageAge,kStageSeq);
    if (v == n_stage) {
        if (stage_blob_ == 0 || stage_blob_ > (std::numeric_limits<size_t>::max)()) return false;   // no valid buffer size
        // Pinned, where the driver allows: a stage buffer is the source of the cache fill's cudaMemcpyAsync,
        // and a pageable source is staged through the driver's bounce buffer - an extra copy at a fraction of
        // the transfer rate, on the calling thread.  A failure falls back to pageable for this buffer.
        // STRATA_STAGE_PIN: 0 keeps them pageable (as before 0.1.41), 1 always tries to pin, unset (the default) pins while
        // the host has kStagePinFloor of RAM to spare beside this buffer (the pool grows to ~257 buffers, 0.4-0.6 GiB):
        // a low-RAM box keeps pageable ones instead of paying for the pinning (recommend, never force).
        const char* pin_env = std::getenv("STRATA_STAGE_PIN");
        int pin_mode = -1;
        if (pin_env != nullptr && pin_env[0] != '\0') {
            long parsed_pin = 0L;
            pin_mode = (parse_env_long(pin_env, parsed_pin) && parsed_pin != 0L) ? 1 : 0;
        }
        bool want_pin = pin_mode != 0;
        if (pin_mode < 0) {
            uint64_t avail = 0;
            want_pin = STAGE_PIN_DEFAULT && available_memory_bytes(avail) &&
                       avail >= kStagePinFloor && avail - kStagePinFloor >= (uint64_t) stage_blob_;
        }
        void* p = nullptr;
        cudaError_t pin_err = cudaSuccess;
        if (want_pin) pin_err = cudaHostAlloc(&p, (size_t) stage_blob_, cudaHostAllocDefault);
        const bool pinned = want_pin && pin_err == cudaSuccess && p != nullptr;
        if (want_pin && !pinned) (void) cudaGetLastError();   // the failed alloc's sticky error is ours, not the caller's
        uint8_t* raw = nullptr;
        if (pinned) {
            raw = (uint8_t*) p;
        } else {
#if defined(__linux__)
            constexpr size_t kHuge = 2u << 20;
            const size_t need = (size_t) stage_blob_;
            const size_t align = need >= kHuge ? kHuge : 4096u;
            if (need > (std::numeric_limits<size_t>::max)() - (align - 1)) return false;
            const size_t alloc_sz = (need + align - 1) & ~(align - 1);
            size_t actual_sz = alloc_sz;
            void* ap = nullptr;
            if (posix_memalign(&ap, align, alloc_sz) != 0) {
                ap = nullptr;
                const size_t fallback_sz = (need + 4095u) & ~size_t(4095);
                if (posix_memalign(&ap, 4096u, fallback_sz) != 0) ap = nullptr;
                else actual_sz = fallback_sz;
            }
            raw = static_cast<uint8_t*>(ap);
#if defined(MADV_HUGEPAGE)
            const char* no_thp = std::getenv("STRATA_NO_ARENA_THP");
            const bool allow_thp = (no_thp == nullptr || no_thp[0] != '1');
            if (allow_thp && raw != nullptr && actual_sz >= kHuge) (void) madvise(raw, actual_sz, MADV_HUGEPAGE);
#endif
#else
            raw = new (std::nothrow) uint8_t[(size_t) stage_blob_];
#endif
        }
        if (raw == nullptr) return false;
        // Own the payload before any metadata allocation can fail.
        std::unique_ptr<uint8_t[],StageBufFree> owned(raw,StageBufFree{pinned});
        const size_t want_cap=stage_directory_capacity(stage_buf_.capacity(),n_stage+1);
        try {
            // Grow geometrically rather than relocating seven parallel
            // directories at every miss beyond the first 64 blobs.
            if (stage_buf_.capacity()<want_cap) stage_buf_.reserve(want_cap);
            if (stage_of_.bucket_count()<want_cap) stage_of_.reserve(want_cap);
            if (stage_idx_.bucket_count()<want_cap) stage_idx_.reserve(want_cap);
            // A previous allocation failure may have grown only some of
            // these vectors. Check each before publishing any directory.
            if (stage_ev_.capacity() < want_cap) stage_ev_.reserve(want_cap);
            if (stage_key_.capacity() < want_cap) stage_key_.reserve(want_cap);
            if (stage_epoch_.capacity() < want_cap) stage_epoch_.reserve(want_cap);
            if (stage_used_.capacity() < want_cap) stage_used_.reserve(want_cap);
            if (stage_busy_.capacity() < want_cap) stage_busy_.reserve(want_cap);
            if (stage_pf_.capacity() < want_cap) stage_pf_.reserve(want_cap);
            stage_age_order_.reserve(want_cap);
            if (!stage_idx_.emplace(raw,n_stage).second) return false;
            if (!rekey_stage_directory(stage_of_,int64_t(-1),key,n_stage)) {
                stage_idx_.erase(raw);
                return false;
            }
        } catch (const std::bad_alloc&) {
            stage_idx_.erase(raw);
            return false;
        } catch (const std::length_error&) {
            stage_idx_.erase(raw);
            return false;
        }
        // All vector pushes below are capacity-proven and nonthrowing;
        // only now publish the stable payload address to the slot arrays.
        stage_buf_.push_back(std::move(owned));
        stage_ev_.emplace_back();
        if (pinned && !stage_pin_said_) {
            stage_pin_said_ = true;
            std::fprintf(stderr, "FileExpertSource: the stage buffers are pinned (cudaHostAlloc)\n");
        } else if (!pinned && want_pin && !stage_pin_failed_said_) {
            stage_pin_failed_said_ = true;
            std::fprintf(stderr, "FileExpertSource: cudaHostAlloc failed for a stage buffer (%s) - pageable it is\n",
                         cudaGetErrorString(pin_err));
        }
        stage_key_.push_back(-1);
        stage_epoch_.push_back(0);
        stage_used_.push_back(0);
        stage_busy_.push_back(0);
        stage_pf_.push_back(0);
        stage_age_order_.append();
        if (stage_buf_.size() == 512 && !stage_grew_) {
            stage_grew_ = true;
            std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                         stage_buf_.size(), (double) stage_buf_.size() * (double) stage_blob_ / 1073741824.0);
        }
    } else {
        // #1237: prove DMA completion before changing even the victim's
        // identity. A failed fence leaves the original buffer/cache entry intact.
        if (v >= stage_ev_.size())
            exit_device_error("FileExpertSource: invalid stage event directory", "DMA completion state missing");
        for (auto& f:stage_ev_[v].slots) {
            if (!f.live) continue;
            const OnDevice on(f.device);
            if (!on.ok()) return false;
            const auto status = complete_stage_read(f.live, f.event != nullptr,
                cudaSuccess, cudaErrorNotReady, cudaErrorInvalidValue,
                [&] { return cudaEventQuery((cudaEvent_t) f.event); },
                [&] {
                    stage_fence_waits_.fetch_add(1, std::memory_order_relaxed);
                    return cudaEventSynchronize((cudaEvent_t) f.event);
                });
            if (status != cudaSuccess) { (void) cudaGetLastError(); return false; }
        }
        // Transfer the victim's existing hash node to the new identity,
        // preserving the old slot on failure. No hot eviction allocation.
        if (!rekey_stage_directory(stage_of_,stage_key_[v],key,v)) return false;
        if (stage_pf_[v]) { stage_pf_[v] = 0; io_pf_unused_.fetch_add(1, std::memory_order_relaxed); }
    }
    stage_key_[v] = key;
    stage_epoch_[v] = epoch_;
    stage_used_[v] = seq;
    stage_age_order_.touch(v,seq,epoch_);
    stage_busy_[v] = 1;
    fill = true;
    return false;
}

// 149 STRATA_IO_PF_GATE: whether this thread reads for the decode (the dispatch's thread, and the fetch threads it starts)
namespace { thread_local bool tl_decode = false; }
FileExpertSource::DecodeScope::DecodeScope() : prev(tl_decode) { tl_decode = true; }
FileExpertSource::DecodeScope::~DecodeScope() { tl_decode = prev; }
bool FileExpertSource::in_decode() { return tl_decode; }

// once a decode window: the share of the window's demand bytes the page cache held, an EWMA, and the gate's state
void FileExpertSource::gate_tick() {
    if (!gate_on_) return;
    const uint64_t c = gate_c_.load(std::memory_order_relaxed), u = gate_u_.load(std::memory_order_relaxed);
    const uint64_t dc = c - gate_prev_c_, du = u - gate_prev_u_;
    gate_prev_c_ = c;
    gate_prev_u_ = u;
    if (dc + du < (64ull << 20)) {   // too few bytes read this window to judge; the state stays
        if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
        return;
    }
    const double h = (double) dc / (double) (dc + du);
    gate_ewma_ = gate_ewma_ < 0.0 ? h : 0.8 * gate_ewma_ + 0.2 * h;   // reported only
    if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
}

namespace {
// The room the page cache has for the experts: in a memory-limited cgroup (v2; the tightest limit of the group and its
// ancestors) the limit less what is not page cache (the group's memory.current - its "file" pages); otherwise
// MemAvailable (free + reclaimable cache).  0 when unknown.
uint64_t gate_cache_room() {
#if defined(__linux__)
    auto read_small_file = [](const char* path, char* buf, size_t cap) -> size_t {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return 0;
        size_t got = 0;
        while (got + 1 < cap) {
            const ssize_t r = ::read(fd, buf + got, (cap - 1) - got);
            if (r > 0) { got += (size_t) r; continue; }
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        ::close(fd);
        buf[got] = '\0';
        return got;
    };
    auto read_u64 = [&](const char* path, uint64_t& v) {
        char buf[64];
        if (read_small_file(path, buf, sizeof buf) == 0) return false;
        if (std::strncmp(buf, "max", 3) == 0) return false;
        char* end = nullptr;
        errno = 0;
        v = std::strtoull(buf, &end, 10);
        return errno == 0 && end != buf && v > 0;
    };
    static const std::string rel = [] {
        std::string out;
        std::ifstream g("/proc/self/cgroup");
        std::string line;
        while (std::getline(g, line))
            if (line.rfind("0::", 0) == 0) { out = line.substr(3); break; }
        return out;
    }();
    uint64_t best = 0;
    if (!rel.empty() && rel[0] == '/') {
        const std::string base = "/sys/fs/cgroup";
        std::string pbuf;
        pbuf.reserve(base.size() + rel.size() + 24);
        char stat_buf[8192];
        for (size_t at_len = rel.size();; ) {
            pbuf.assign(base);
            if (!(at_len == 1 && rel[0] == '/')) pbuf.append(rel.data(), at_len);
            const size_t dir_len = pbuf.size();
            uint64_t mx = 0, cur = 0, file = 0;
            pbuf.append("/memory.max");
            const bool has_mx = read_u64(pbuf.c_str(), mx);
            pbuf.resize(dir_len);
            pbuf.append("/memory.current");
            const bool has_cur = has_mx && read_u64(pbuf.c_str(), cur);
            if (has_cur) {
                pbuf.resize(dir_len);
                pbuf.append("/memory.stat");
                const size_t nstat = read_small_file(pbuf.c_str(), stat_buf, sizeof stat_buf);
                const char* cur_p = stat_buf;
                const char* const end_p = stat_buf + nstat;
                while (cur_p < end_p) {
                    const char* nl = static_cast<const char*>(std::memchr(cur_p, '\n', (size_t) (end_p - cur_p)));
                    const char* line_end = nl ? nl : end_p;
                    if ((size_t) (line_end - cur_p) > 5 && std::memcmp(cur_p, "file ", 5) == 0) {
                        char* end = nullptr;
                        const uint64_t parsed = std::strtoull(cur_p + 5, &end, 10);
                        if (end != cur_p + 5) file = parsed;
                        break;
                    }
                    cur_p = nl ? nl + 1 : end_p;
                }
                const uint64_t used = cur > file ? cur - file : 0;
                const uint64_t room = mx > used ? mx - used : 0;
                if (best == 0 || room < best) best = room;
            }
            if (at_len == 0 || (at_len == 1 && rel[0] == '/')) break;
            const size_t cut = rel.find_last_of('/', at_len - 1);
            if (cut == std::string::npos) break;
            at_len = (cut == 0) ? 1 : cut;
        }
    }
    if (best > 0) return best;
    char mbuf[8192];
    const size_t mgot = read_small_file("/proc/meminfo", mbuf, sizeof mbuf);
    if (mgot == 0) return 0;
    if (const char* pos = std::strstr(mbuf, "MemAvailable:")) {
        char* end = nullptr;
        errno = 0;
        const uint64_t kb = std::strtoull(pos + 13, &end, 10);
        if (errno == 0 && end != pos + 13 && kb <= ((std::numeric_limits<uint64_t>::max)() >> 10)) return kb << 10;
    }
    return detail::meminfo_bytes(std::string(mbuf, (size_t) mgot), "MemAvailable");
#else
    return 0;
#endif
}
}

double FileExpertSource::cache_room_ratio() const {
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    return total == 0 || room == 0 ? 0.0 : (double) room / (double) total;
}

void FileExpertSource::gate_capacity() {
    if (!gate_on_ || (gate_win_++ % 16) != 0) return;
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    if (total == 0 || room == 0) return;   // unknown: the state stays
    gate_ratio_ = (double) room / (double) total;
    // and the read-ahead must pay: the share of its bytes a layer then used, over these 16 windows (64 MB at least read
    // ahead to judge).  Below STRATA_IO_PF_GATE_USEFUL (0.10) it closes (a RAM tier holds what it would read: an 18 GiB
    // RAM tier, 0% used, -9..-15% decode); closed for that reason, it opens again for a probe every 256 windows.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - gate_prev_pf_, dused = used - gate_prev_used_;
    gate_prev_pf_ = pf;
    gate_prev_used_ = used;
    if (dpf >= (64ull << 20)) gate_useful_ = (double) dused / (double) dpf;
    const bool open = gate_open_.load(std::memory_order_relaxed);
    // A benefit-only closure must still get its periodic probe in the hysteresis band.
    // Only a real capacity closure needs the high watermark before reopening.
    const bool room_ok = (open || gate_useless_) ? gate_ratio_ >= gate_lo_ : gate_ratio_ > gate_hi_;
    bool want = room_ok;
    // too little to read ahead (< 128 MB in 16 windows: the RAM and VRAM tiers hold what is predicted) costs the look-ahead's
    // second layer and the I/O threads for nothing (an 18 GiB RAM tier: 2.5 GB read ahead in a run, -9..-16% decode)
    if (room_ok && open && gate_win_ > 16 && (dpf < (128ull << 20) || gate_useful_ < gate_min_useful_)) {
        want = false;
        gate_useless_ = true;
        gate_useless_since_ = gate_win_;
    } else if (room_ok && !open && gate_useless_) {
        want = gate_win_ - gate_useless_since_ >= 256;   // the probe
        if (want) gate_useless_ = false;
    }
    if (!room_ok) gate_useless_ = false;
    if (want != open) { gate_open_.store(want, std::memory_order_relaxed); ++gate_flips_; }
}

// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
bool FileExpertSource::fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok=false;
    try {ok=copy_from_files(layer,expert,dst);}catch(...){ok=false;}
    // Even allocation/read exceptions must publish failure and wake waiters.
    publish_stage(v, layer, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

void FileExpertSource::publish_stage(size_t v, int64_t layer, bool ok, double us) {
    file_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok && layer >= 0 && (size_t) layer < layer_blob_bytes_.size()) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        file_blob_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
        if (!ok) {
            stage_of_.erase(stage_key_[v]);
            stage_key_[v] = -1;
        }
    }
    stage_cv_.notify_all();
}

void FileExpertSource::note_async_read(const uint8_t* blob, void* stream) {
    if (blob == nullptr) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (stage_idx_.empty()) return;
    const auto it = stage_idx_.find(blob);
    if (it == stage_idx_.end()) return;                 // not a stage buffer: the mapping or the resident arena
    const size_t v = it->second;
    if (!stage_buf_[v].get_deleter().pinned) return;    // pageable: the driver copied it before the call returned
    if (v >= stage_ev_.size())
        exit_device_error("FileExpertSource: invalid stage event directory", "DMA completion state missing");
    auto sync = [&](void* st) { return cudaStreamSynchronize((cudaStream_t) st); };
    int dev=-1;
    auto fail_fatal = [](cudaError_t e) {
        if (e!=cudaSuccess)
            exit_device_error("FileExpertSource: unable to fence pinned DMA source", cudaGetErrorString(e));
    };
    if (cudaGetDevice(&dev)!=cudaSuccess || dev<0) {
        (void)cudaGetLastError();
        fail_fatal(sync(stream)); // old receipt remains intact
        return;
    }
    auto complete = [&](StageReadEvent& f) {
        return complete_stage_read(f.live,f.event!=nullptr,cudaSuccess,cudaErrorNotReady,cudaErrorInvalidValue,
            [&]{return cudaEventQuery((cudaEvent_t)f.event);},
            [&]{return cudaEventSynchronize((cudaEvent_t)f.event);});
    };
    const auto status=record_stage_read(stage_ev_[v],dev,stream,cudaSuccess,cudaErrorNotReady,cudaErrorInvalidValue,
        [&](StageReadEvent& f) { return cudaEventQuery((cudaEvent_t)f.event); },
        complete,
        [&](StageReadEvent& f) {
            auto switched=cudaSetDevice(f.device);
            if(switched!=cudaSuccess) return switched;
            auto r=complete(f);
            if(r==cudaSuccess) {
                r=cudaEventDestroy((cudaEvent_t)f.event);
                if(r==cudaSuccess) f={}; // even if restoring caller device fails, handle is destroyed
            }
            const auto back=cudaSetDevice(dev);
            return back==cudaSuccess?r:back;
        },
        [&](void*& event) {
            cudaEvent_t e=nullptr;
            auto r=cudaEventCreateWithFlags(&e,cudaEventDisableTiming);
            event=e;
            if(r!=cudaSuccess) (void)cudaGetLastError();
            return r;
        },
        [&](void* e,void* st) {
            auto r=cudaEventRecord((cudaEvent_t)e,(cudaStream_t)st);
            if(r!=cudaSuccess) (void)cudaGetLastError();
            return r;
        },sync,expert_source_env_bool("STRATA_STAGE_RECEIPT_LOCAL",false));
    fail_fatal(status);
}

void FileExpertSource::stage_free_events() {
    // Both startup release and close retire the same owned pinned buffers.
    // An incomplete fence must never be turned into a successful free.
    if (stage_buf_.size() != stage_ev_.size())
        exit_device_error("FileExpertSource: invalid stage event directory", "DMA completion state missing");
    for (auto& bank : stage_ev_) for (auto& f : bank.slots) {
        if (!f.event && !f.live) continue;
        const OnDevice on(f.device);
        if (!on.ok())
            exit_device_error("FileExpertSource: unable to select pinned DMA owner",cudaGetErrorString(on.err));
        const auto status = complete_stage_read(f.live, f.event != nullptr,
            cudaSuccess, cudaErrorNotReady, cudaErrorInvalidValue,
            [&] { return cudaEventQuery((cudaEvent_t) f.event); },
            [&] { return cudaEventSynchronize((cudaEvent_t) f.event); });
        if (status != cudaSuccess)
            exit_device_error("FileExpertSource: unable to retire pinned DMA source", cudaGetErrorString(status));
        if (f.event) {
            const auto e=cudaEventDestroy((cudaEvent_t)f.event);
            if (e!=cudaSuccess)
                exit_device_error("FileExpertSource: unable to destroy DMA receipt",cudaGetErrorString(e));
            f={};
        }
    }
    stage_ev_.clear();
    stage_ev_.shrink_to_fit();
    std::unordered_map<const uint8_t*, size_t>().swap(stage_idx_);
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = io_pf_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto crit = [&] {
        if (!io_pf_) return;
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    };
    {
        std::unique_lock<std::mutex> lk(stage_mu_);
        const bool have = claim_stage(key, v, fill);
        if (!have && !fill) return nullptr;
        dst = stage_buf_[v].get();
        if (have) {
            // another thread (a prefetch, the adaptive tier) is filling it: wait for that
            stage_cv_.wait(lk, [&] { return !stage_busy_[v] || stage_key_[v] != key; });
            if (stage_key_[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

