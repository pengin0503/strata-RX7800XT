// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, std::vector<uint8_t>& buf, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, std::vector<uint8_t>& buf, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const size_t n = (size_t) std::min<uint64_t>(sample, bytes);
    if (n == 0) return true;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    for (uint64_t off : starts) {
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) n);
        f.clear();
        f.seekg((std::streamoff) at);
        if (!f) {
            err = "ArenaExpertSource: seek failed while hashing pack source " + path.string();
            return false;
        }
        f.read((char*) buf.data(), (std::streamsize) n);
        if ((size_t) f.gcount() != n) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) n, h);
    }
    return true;
}

#if !defined(_WIN32)
bool hash_sampled_gguf(const std::filesystem::path& path, const strata::GgufFile& file,
                       std::vector<uint8_t>& buf, uint64_t& h, std::string& err) {
    struct Close { int fd; ~Close() { if (fd >= 0) ::close(fd); } } source{file.duplicate_readonly_fd()};
    struct stat st{};
    if (source.fd < 0 || fstat(source.fd, &st) != 0 || st.st_size < 0 ||
        uint64_t(st.st_size) != file.file_size()) {
        err = "ArenaExpertSource: validated source changed while hashing " + path.string();
        return false;
    }
    const uint64_t bytes = file.file_size();
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const size_t n = (size_t) std::min<uint64_t>(sample, bytes);
    if (!n) return true;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    for (uint64_t off : starts) {
        const uint64_t at = std::min<uint64_t>(off, bytes - uint64_t(n));
        size_t got = 0;
        while (got < n) {
            const auto r = ::pread(source.fd, buf.data() + got, n - got, (off_t)(at + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { err = "ArenaExpertSource: short read hashing validated GGUF " + path.string(); return false; }
            got += size_t(r);
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), uint64_t(n), h);
    }
    return true;
}
#endif

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err, const ExpertGgufFiles* validated = nullptr) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "strata-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    std::vector<uint8_t> scratch(64u << 10);
    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, scratch, h, err)) return false;
    }

    std::error_code exists_ec;
    if (!validated && std::filesystem::exists(experts_path, exists_ec) && !exists_ec) {
        if (!hash_sampled_file(experts_path, scratch, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        const std::filesystem::path dir = first.parent_path();
        auto sample_source = [&](const std::filesystem::path& path) {
#if !defined(_WIN32)
            if (validated) {
                const auto it = validated->find(path.string());
                if (it != validated->end()) return hash_sampled_gguf(path, *it->second, scratch, h, err);
                // Path joining can normalize redundant slash / dot elements.
                // Bind any such spelling to the checked descriptor as well.
                const auto normalized = path.lexically_normal();
                for (const auto& [name, file] : *validated)
                    if (std::filesystem::path(name).lexically_normal() == normalized)
                        return hash_sampled_gguf(path, *file, scratch, h, err);
            }
#endif
            return hash_sampled_file(path, scratch, h, err);
        };
        if (!sample_source(first)) return false;
        std::unordered_set<std::string> seen_names;
        std::unordered_set<std::string> seen_paths;
        seen_paths.insert(first.string());
        for (const std::string& name : lay.gguf_file) {
            if (name.empty() || !seen_names.insert(name).second) continue;
            const std::filesystem::path p = dir / name;
            if (!seen_paths.insert(p.string()).second) continue;
            if (!sample_source(p)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    if (l < 0 || r < 0 || r >= 3) return gguf;
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const strata::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static constexpr const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    if (lay.n_layers > 0) inputs_.reserve((size_t) lay.n_layers * 3u);
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs_.push_back({"expert blk." + std::to_string(l) + ".ffn_" + roles[r], expert_gguf_file(gguf, lay, l, r)});
}

namespace {
bool check_experts_gguf_files(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err,
                             ExpertGgufFiles& files) {
    static constexpr const char* roles[3] = {"gate", "up", "down"};
    if (!lay.native || lay.n_layers <= 0 || lay.n_expert <= 0 ||
        lay.n_layers > INT64_MAX / 3 || lay.fmt.size() < (size_t) lay.n_layers ||
        lay.bytes.size() < (size_t) lay.n_layers || lay.offset.size() < (size_t) lay.n_layers ||
        lay.gguf_off.size() != (size_t) (3 * lay.n_layers) ||
        (!lay.gguf_file.empty() && lay.gguf_file.size() != lay.gguf_off.size())) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    // Validate the entire destination plan before opening any shard or
    // touching caller memory; even a public caller may pass a forged layout.
    uint64_t at = 0;
    for (size_t l = 0; l < size_t(lay.n_layers); ++l) {
        const uint64_t blob = lay.bytes[l];
        if (!blob || lay.offset[l] != at || blob > (UINT64_MAX - at) / uint64_t(lay.n_expert)) {
            err = "native_experts.txt has an invalid destination extent at layer " + std::to_string(l);
            return false;
        }
        at += blob * uint64_t(lay.n_expert);
    }
    if (at != lay.total || at > SIZE_MAX) {
        err = "native_experts.txt total does not match the destination extent";
        return false;
    }
    // Refuse untrusted path traversal before the first shard is opened,
    // including the cold arena path (the mmap path had its own late guard).
    for (const auto& name : lay.gguf_file) {
        const std::filesystem::path relative(name);
        if (relative.is_absolute()) { err = "native_experts.txt absolute GGUF shard: " + name; return false; }
        for (const auto& piece : relative)
            if (piece == "..") { err = "native_experts.txt invalid GGUF shard: " + name; return false; }
    }
    try {
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            if (fm.down_off > blob || fm.up_off > fm.down_off || fm.up_off != fm.down_off - fm.up_off) {
                err = "native_experts.txt has invalid blob layout (up_off/down_off) at layer " + std::to_string(l);
                return false;
            }
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<strata::GgufFile>(path, strata::GgufFile::Mapping::OnPayload);
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                const strata::TensorInfo* t = f->find(name);
                const uint64_t want_type = (uint64_t) (r < 2 ? fm.gu_type : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                if (per[r] != 0 && (uint64_t) lay.n_expert > (std::numeric_limits<uint64_t>::max)() / per[r]) {
                    err = "native_experts.txt tensor byte size overflow at layer " + std::to_string(l);
                    return false;
                }
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                if (f->file_size() < f->data_start()) {
                    err = "native experts from the GGUF: corrupt shard header in " + path;
                    return false;
                }
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (strata::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: " + name + " in " + path + " " +
                          why + " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

}  // namespace

bool check_experts_gguf(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err) {
    ExpertGgufFiles files;
    return check_experts_gguf_files(gguf, lay, err, files);
}

// Plan v0.3 P6: the arena from the model's GGUF shards.  Each layer's gate, up and down tensors hold the 512
// experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.  Each role
// is read from its own file (native_experts.txt v4: a shard boundary can fall inside a layer; per role as in
// #255, gopinath87607).  The caller checks the spans first (check_experts_gguf).
// `unbuffered` (Windows, experts_unbuffered): each chunk's 4 KiB-aligned window is read with FILE_FLAG_NO_BUFFERING into
// an aligned buffer and scattered into the blobs - no copy through the file cache when the drive is read anyway.
namespace {
LoadStats load_experts_gguf_validated(const std::string& gguf, uint8_t* dst, const strata::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad,
                            bool drop_behind, const ExpertGgufFiles& files) {
    // where blob (l, e) goes in `dst`: packed (experts.bin) or the padded layout of pin by need
    auto dst_blob = [&lay, pad](int64_t l, int64_t e) -> uint64_t {
        return pad != nullptr ? pad->blob_off(l, e) : lay.blob_offset(l, e);
    };
    // `ready`: layer l is written only once *ready > l + 1 (a PinnedArena registering its slices meanwhile; the next
    // slice too, since its registration starts on the page that may hold this layer's tail)
    auto wait_ready = [ready](int64_t l) {
        if (ready != nullptr)
            while (ready->load(std::memory_order_acquire) <= l + 1) std::this_thread::yield();
    };
    LoadStats st;
    if (dst == nullptr || lay.n_layers <= 0 || lay.n_expert <= 0) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "invalid destination or expert layout while reading experts from the GGUF";
        return st;
    }
    if (pad) {
        uint64_t at = 0;
        for (size_t l = 0; l < size_t(lay.n_layers); ++l) {
            if (l >= pad->dst_off.size() || l >= pad->stride.size() ||
                lay.bytes[l] > pad->stride[l] || pad->dst_off[l] < at ||
                pad->dst_off[l] > pad->total ||
                pad->stride[l] > (pad->total - pad->dst_off[l]) / uint64_t(lay.n_expert)) {
                st.seconds = -1.0; st.ok = false;
                st.error = "invalid padded expert destination extent";
                return st;
            }
            at = pad->dst_off[l] + pad->stride[l] * uint64_t(lay.n_expert);
        }
        if (pad->total > SIZE_MAX) { st.seconds = -1.0; st.ok = false; st.error = "padded arena too large"; return st; }
    }
#if !defined(_WIN32)
    // Exactly one descriptor per validated source, shared through pread's
    // positional interface by all readers. No repeated filename opens per
    // worker/role: a replaced pathname cannot select another model's bytes.
    struct ReadFiles {
        struct Entry { int fd = -1; struct stat initial{}; };
        std::map<std::string, Entry> fd;
        ~ReadFiles() { for (const auto& item : fd) if (item.second.fd >= 0) ::close(item.second.fd); }
    } sources;
    std::vector<int> role_fd(size_t(lay.n_layers) * 3, -1);
    for (const auto& [name, file] : files) {
        auto it = sources.fd.try_emplace(name).first;
        auto& entry = it->second;
        entry.fd = file->duplicate_readonly_fd();
        auto& info = entry.initial;
        if (entry.fd < 0 || fstat(entry.fd, &info) != 0 || info.st_size < 0 ||
            uint64_t(info.st_size) != file->file_size()) {
            st.seconds = -1.0; st.ok = false;
            st.error = "validated GGUF source unavailable: " + name;
            return st;
        }
#if defined(__linux__)
        (void) ::posix_fadvise(entry.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r) {
            const auto it = sources.fd.find(expert_gguf_file(gguf, lay, l, r));
            if (it == sources.fd.end()) {
                st.seconds = -1.0; st.ok = false; st.error = "GGUF role was not validated"; return st;
            }
            role_fd[size_t(3*l+r)] = it->second.fd;
        }
#else
    (void) files;
#endif
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    alignas(64) std::atomic<int64_t> next{0};
    alignas(64) std::atomic<bool> bad{false};
#if !defined(__linux__)
    (void) unbuffered;
#endif
    auto worker = [&]() {
#if defined(_WIN32)
        struct FileCloser {
            std::FILE* fp = nullptr;
            ~FileCloser() { if (fp != nullptr) std::fclose(fp); }
        } file;
        std::string open_name;
#endif
        std::unique_ptr<uint8_t[]> buf;
        size_t buf_capacity = 0;
        for (;;) {
            const int64_t l = next.fetch_add(1, std::memory_order_relaxed);
            if (l >= lay.n_layers || bad.load(std::memory_order_relaxed)) break;
            wait_ready(l);
            if ((size_t) l >= lay.fmt.size() || (size_t) l >= lay.bytes.size() ||
                (size_t) (3 * l + 2) >= lay.gguf_off.size()) {
                bad.store(true, std::memory_order_relaxed);
                return;
            }
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            if (fm.down_off > blob || fm.up_off > fm.down_off || fm.up_off > fm.down_off - fm.up_off) {
                bad.store(true, std::memory_order_relaxed);
                return;
            }
            if (pad != nullptr && ((size_t) l >= pad->dst_off.size() || (size_t) l >= pad->stride.size() ||
                                   blob > pad->stride[(size_t) l])) {
                bad.store(true, std::memory_order_relaxed);
                return;
            }
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                if (per[r] == 0) continue;
                if ((uint64_t) lay.n_expert > (std::numeric_limits<uint64_t>::max)() / per[r]) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
#if defined(_WIN32)
                const std::string name = expert_gguf_file(gguf, lay, l, r);
                if (name != open_name) {
                    if (file.fp != nullptr) { std::fclose(file.fp); file.fp = nullptr; }
                    file.fp = std::fopen(name.c_str(), "rb");
                    if (file.fp == nullptr) { bad.store(true, std::memory_order_relaxed); return; }
                    open_name = name;
                }
#else
                const int fd = role_fd[size_t(3*l+r)];
#endif
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
#if defined(_WIN32)
                if (src > (uint64_t) (std::numeric_limits<long long>::max)() ||
                    total > (uint64_t) (std::numeric_limits<long long>::max)() - src) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
#else
                if (src > (uint64_t) (std::numeric_limits<off_t>::max)() ||
                    total > (uint64_t) (std::numeric_limits<off_t>::max)() - src) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
#endif
                const uint64_t chunk_experts = (std::min<uint64_t>)(16, (uint64_t) lay.n_expert);
                const uint64_t chunk = per[r] * chunk_experts;           // up to 16 experts per read
                if (chunk > (std::numeric_limits<size_t>::max)()) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
                if (buf_capacity < (size_t) chunk) {
                    // All bytes are overwritten by a checked read before
                    // scatter; value-initializing a multi-MiB tile is wasted.
                    auto fresh = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[(size_t) chunk]);
                    if (!fresh) { bad.store(true, std::memory_order_relaxed); return; }
                    buf = std::move(fresh);
                    buf_capacity = (size_t) chunk;
                }
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = (std::min<uint64_t>)(chunk, total - done);
#if defined(_WIN32)
                    if (STRATA_FSEEK64(file.fp, src + done) != 0 ||
                        std::fread(buf.get(), 1, (size_t) n, file.fp) != (size_t) n) {
                        bad.store(true, std::memory_order_relaxed);
                        return;
                    }
#else
                    uint64_t got = 0;
                    while (got < n) {
                        const ssize_t rbytes = ::pread(fd, buf.get() + got, (size_t) (n - got),
                                                       (off_t) (src + done + got));
                        if (rbytes < 0) {
                            if (errno == EINTR) continue;
                            bad.store(true, std::memory_order_relaxed);
                            return;
                        }
                        if (rbytes == 0) { bad.store(true, std::memory_order_relaxed); return; }
                        got += (uint64_t) rbytes;
                    }
#endif
                    const uint64_t count = n / per[r];
                    const uint64_t e0 = done / per[r];
                    for (uint64_t k = 0; k < count; ++k) {
                        std::memcpy(dst + dst_blob(l, (int64_t) (e0 + k)) + at[r], buf.get() + k * per[r], (size_t) per[r]);
                    }
#if defined(__linux__)
                    // Q4-45 (#10221): drop clean file-cache pages behind buffered expert reads so they do not evict an
                    // unlocked mapped PLE word table (or trigger kcompactd on integrated AMD GPUs).
                    if (drop_behind) (void) strata::core::page_cache_drop::drop_range(fd, src + done, n);
#else
                    (void) drop_behind;
#endif
                }
#if defined(__linux__)
                if (unbuffered) {
                    (void) ::posix_fadvise(fd, (off_t) src, (off_t) total, POSIX_FADV_DONTNEED);
                }
#endif
            }
        }
    };
    std::vector<std::thread> pool;
    if (threads > 1) pool.reserve((size_t) (threads - 1));
    for (int i = 1; i < threads; ++i) {
        try { pool.emplace_back(worker); }
        catch (const std::exception&) { break; }
    }
    worker();
    for (auto& t : pool) if (t.joinable()) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
#if !defined(_WIN32)
    // Path replacement is harmless (the lease is on the original inode).
    // In-place writes to that inode during DMA preparation are not: the
    // arena may combine bytes from different model generations. Refuse to
    // publish such an arena, without relying on a mutable pathname.
    for (const auto& [name, entry] : sources.fd) {
        struct stat after{};
        const auto& before = entry.initial;
        if (fstat(entry.fd, &after) != 0 || after.st_size != before.st_size ||
            after.st_mtime != before.st_mtime
#if defined(__linux__)
            || after.st_mtim.tv_nsec != before.st_mtim.tv_nsec
#endif
        ) {
            st.seconds = -1.0; st.ok = false;
            st.error = "GGUF source changed during arena load: " + name;
            return st;
        }
    }
#endif
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

} // namespace

LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst, const strata::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad,
                            bool drop_behind) {
    ExpertGgufFiles files;
    std::string error;
    if (!check_experts_gguf_files(gguf, lay, error, files)) {
        LoadStats st; st.ok = false; st.seconds = -1.0; st.error = std::move(error); return st;
    }
    return load_experts_gguf_validated(gguf, dst, lay, threads, unbuffered, ready, pad, drop_behind, files);
}
