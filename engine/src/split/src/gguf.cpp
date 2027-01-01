#include "gguf.hpp"

#if __has_include("strata/platform/host_helpers.hpp")
#include "strata/platform/host_helpers.hpp"
#else
#include "../../../include/strata/platform/host_helpers.hpp"
#endif
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../../include/strata/common/checked_io.hpp"
#endif
#if __has_include("strata/common/gguf_wire.hpp")
#include "strata/common/gguf_wire.hpp"
#else
#include "../../../include/strata/common/gguf_wire.hpp"
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "tensor_convert.hpp"

namespace fnx {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_S: return {256, 82};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if ((size_t) (end - p) < sizeof(T)) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string_view view() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t) (end - p)) throw std::runtime_error("gguf: truncated string");
        std::string_view s((const char*) p, n);
        p += n;
        return s;
    }
    std::string str() { return std::string(view()); }
};

int scalar_size(uint32_t t) {
    const uint64_t sz = ::strata::common::gguf_fixed_scalar_bytes(t);
    return sz > 0ULL ? static_cast<int>(sz) : -1;
}

int64_t read_int(Cur& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: not an integer type");
}

// The caller has checked the physical array once. Decode by wire width
// once per array, not once per vocabulary entry; payloads may be unaligned.
template<class T> void widen_int_array(const uint8_t* p, std::vector<int64_t>& out) {
    for (auto& value:out) { T x; std::memcpy(&x,p,sizeof(T)); value=static_cast<int64_t>(x); p+=sizeof(T); }
}
void read_int_array(Cur& c,uint32_t type,size_t bytes,std::vector<int64_t>& out) {
    switch(type) {
    case 0: case 7: widen_int_array<uint8_t>(c.p,out); break;
    case 1: widen_int_array<int8_t>(c.p,out); break;
    case 2: widen_int_array<uint16_t>(c.p,out); break;
    case 3: widen_int_array<int16_t>(c.p,out); break;
    case 4: widen_int_array<uint32_t>(c.p,out); break;
    case 5: widen_int_array<int32_t>(c.p,out); break;
    case 10: widen_int_array<uint64_t>(c.p,out); break;
    case 11: if(bytes) std::memcpy(out.data(),c.p,bytes); break;
    default: throw std::runtime_error("gguf: not an integer array");
    }
    c.p+=bytes;
}

// The calling thread is one of the workers. In particular, small staging reads need no new thread.
// Join any threads already started if construction of the next worker fails.
template<class Worker>
void run_workers(int count, Worker work) {
    if (count == 1) return work(0);
    std::vector<std::thread> pool;
    pool.reserve((size_t) count - 1);
    try {
        for (int k = 1; k < count; ++k) pool.emplace_back(work, k);
        work(0);
    } catch (...) {
        for (auto& th : pool) th.join();
        throw;
    }
    for (auto& th : pool) th.join();
}
}  // namespace

// STRATA_CONVERT_THREADS=1 forces serial conversion; otherwise default to up to eight machine threads.
static int convert_threads(int jobs) {
    int n = ::strata::platform::parse_env_int("STRATA_CONVERT_THREADS", 0);
    if (n <= 0) n = (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    return std::max(1, std::min(n, jobs));
}

Gguf::Gguf(const std::string& first) {
    std::smatch m;
    static const std::regex split(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
    if (std::regex_match(first, m, split)) {
        const int n = std::stoi(m[4]);
        if (n < 1) throw std::runtime_error("gguf: invalid shard count in " + first);
        for (int i = 1; i <= n; ++i) {
            char num[12];
            std::snprintf(num, sizeof num, "%05d", i);
            load_shard(m[1].str() + num + m[3].str() + m[4].str() + m[5].str(), i == 1);
        }
    } else {
        load_shard(first, true);
    }
    convert_small_tensors();
}

// A file with routed experts in the IQ types or Strata's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here; the routed experts are left as they are. A file without such experts
// (UD-Q4_K_XL, Q8_0) is not touched at all: the check below is the only difference for it.
void Gguf::convert_small_tensors() {
    if (!iq_experts_) return;
    // #5800: every tensor is converted on its own (its own input, its own output vector), so the conversions run on several threads: one thread took 62 s of
    // a 122 s cold load of the ISTA IQ3_S set on a 12-core Xeon.  The jobs and their output slots are made in the map's order first, so owned_ holds
    // the same vectors in the same order as before and the bytes do not depend on the thread count.  STRATA_CONVERT_THREADS=1 is the old single-threaded loop.
    struct Job {
        Tensor* t;
        uint32_t want;   // the type to convert to
        bool repack;     // the routed Q2_0 -> Q4_0 repack instead (F32 is type 0: it cannot mark it)
        std::vector<uint8_t>* out;
    };
    std::vector<Job> jobs;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        if (t.type == T_Q2_0) {   // the routed down experts of some layers: the same values as Q4_0 blocks
            owned_.emplace_back();
            jobs.push_back({&t, 0, true, &owned_.back()});
            continue;
        }
        const uint32_t want = conv::wanted_type(t.name);
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        owned_.emplace_back();
        jobs.push_back({&t, want, false, &owned_.back()});
    }
    if (jobs.empty()) return;
    const int n_threads = convert_threads((int) jobs.size());
    std::atomic<size_t> next{0};
    std::exception_ptr failed;
    std::mutex failed_mu;
    auto work = [&](int) {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= jobs.size()) return;
            try {
                const Job& j = jobs[i];
                if (j.repack) conv::repack_q2_0_to_q4_0(*j.t, *j.out);
                else conv::convert(*j.t, j.want, *j.out);
            } catch (...) {
                std::lock_guard<std::mutex> lk(failed_mu);
                if (!failed) failed = std::current_exception();
                next.store(jobs.size());   // the others stop at their next tensor
                return;
            }
        }
    };
    run_workers(n_threads, work);
    if (failed) std::rethrow_exception(failed);
    converted_ = (int) jobs.size();
    std::fprintf(stderr, "gguf: %d dense/small tensors converted to Q8_0/F32 at load (the file's routed experts keep their types)\n", converted_);
}

Gguf::Map::~Map() {
#ifdef _WIN32
    if (base) UnmapViewOfFile(base);
    if (hmap) CloseHandle((HANDLE) hmap);
    if (hfile && hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) hfile);
#else
    if (base) munmap(base, size);
    if (fd >= 0) close(fd);
#endif
}

void Gguf::load_shard(const std::string& path, bool meta) {
    Map& mp = maps_.emplace_back();
    mp.path = path;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: CreateFileMapping failed for " + path);
    }
    void* base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hm);
        CloseHandle(hf);
        throw std::runtime_error("gguf: MapViewOfFile failed for " + path);
    }
    mp.hfile = (void*) hf;
    mp.hmap = (void*) hm;
    mp.size = (size_t) fsz.QuadPart;
    mp.base = base;
#else
    mp.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (mp.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (fstat(mp.fd, &st) != 0 || st.st_size <= 0) {
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    mp.size = (size_t) st.st_size;
    mp.base = mmap(nullptr, mp.size, PROT_READ, MAP_SHARED, mp.fd, 0);
    if (mp.base == MAP_FAILED) {
        mp.base = nullptr;
        throw std::runtime_error("gguf: mmap failed for " + path);
    }
#endif
    Cur c{(const uint8_t*) mp.base, (const uint8_t*) mp.base + mp.size};
    if (c.get<uint32_t>() != ::strata::common::kGgufMagic) throw std::runtime_error("gguf: bad magic in " + path);
    const uint32_t version = c.get<uint32_t>();
    if (version < ::strata::common::kGgufMinSupportedVersion || version > ::strata::common::kGgufMaxSupportedVersion)
        throw std::runtime_error("gguf: unsupported version " + std::to_string(version) + " in " + path);
    const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = ::strata::common::kGgufDefaultAlignment;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string_view key = c.view();
        // Secondary shards keep no metadata, so never copy their keys.
        const std::string* stored=meta ? &*keys_.emplace(key).first : nullptr;
        const uint32_t vt = c.get<uint32_t>();
        if (vt == 8) {
            const auto v = c.view();
            if (meta) strs_[*stored] = v;
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (et == 8) {
                if (n > (uint64_t) (c.end - c.p) / 8) throw std::runtime_error("gguf: truncated array in " + std::string(key));
#if FNX_27B   // the tokenizer's tokens: the 27B finds its image-pad token there (Flash-Next's GGUF names it)
                if (meta && key == "tokenizer.ggml.tokens") {
                    std::vector<std::string> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = c.str();
                    str_arrays_[*stored] = std::move(v);
                } else
#endif
                for (uint64_t k = 0; k < n; ++k) c.view();
            } else {
                const int sz = scalar_size(et);
                if (sz < 0) throw std::runtime_error("gguf: nested array in " + std::string(key));
                uint64_t arr_bytes = 0;
                if (!::strata::common::checked_mul_u64(n, (uint64_t) sz, arr_bytes) || arr_bytes > (uint64_t) (c.end - c.p))
                    throw std::runtime_error("gguf: truncated array in " + std::string(key));
                if (meta && et != 6 && et != 12) {
                    std::vector<int64_t> v(n);
                    read_int_array(c,et,static_cast<size_t>(arr_bytes),v);
                    int_arrays_[*stored] = std::move(v);
                } else {
                    c.p += arr_bytes;
                }
            }
        } else if (vt == 6) {
            const float v = c.get<float>();
            if (meta) floats_[*stored] = v;
        } else if (vt == 12) {
            const double v = c.get<double>();
            if (meta) floats_[*stored] = v;
        } else {
            const int64_t v = read_int(c, vt);
            if (meta) ints_[*stored] = v;
            if (key == "general.alignment") {
                if (v < 1) throw std::runtime_error("gguf: general.alignment " + std::to_string(v) + " in " + path);
                align = (uint64_t) v;
            }
        }
    }
    // Map nodes remain stable. Keep only one pointer per directory record
    // until the payload start is known (not a second array of full Tensors).
    std::vector<Tensor*> ts;
    for (uint64_t i = 0; i < n_t; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t n_dims = c.get<uint32_t>();
        if (n_dims < 1 || n_dims > 4)
            throw std::runtime_error("gguf: tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions in " +
                                     path + " (1 to 4 allowed)");
        t.n_dims = (int) n_dims;
        for (int d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.get<uint64_t>();
            if (ne < 1 || ne > (uint64_t) INT64_MAX)
                throw std::runtime_error("gguf: tensor " + t.name + " has size " + std::to_string(ne) +
                                         " in dimension " + std::to_string(d) + " in " + path);
            t.ne[d] = (int64_t) ne;
        }
        t.type = c.get<uint32_t>();
        iq_experts_ |= t.type == T_IQ2_S || t.type == T_IQ3_XXS || t.type == T_IQ3_S || t.type == T_Q2_0;
        t.offset = c.get<uint64_t>();
        auto [where,inserted]=tensors_.try_emplace(t.name,std::move(t));
        if (!inserted) throw std::runtime_error("gguf: duplicate tensor " + t.name + " in " + path);
        ts.push_back(&where->second);
    }
    const uint64_t hdr_bytes = (uint64_t) (c.p - (const uint8_t*) mp.base);
    uint64_t data0 = hdr_bytes;
    if (!::strata::common::align_up_u64_checked(hdr_bytes, align, data0))
        throw std::runtime_error("gguf: aligned data offset overflows in " + path);
    for (Tensor* entry : ts) {
        Tensor& t=*entry;
        const TypeInfo ti = type_info(t.type);
        if (t.ne[0] % ti.block) throw std::runtime_error("gguf: tensor " + t.name + " has a partial row block in " + path);
        // element count, byte count and end offset in checked arithmetic: a wrapped product would pass the end check
        uint64_t n_el = 1, nbytes = 0, end = 0;
        for (int d = 0; d < 4; ++d)
            if (!::strata::common::checked_mul_u64(n_el, (uint64_t) t.ne[d], n_el))
                throw std::runtime_error("gguf: tensor " + t.name + "'s element count overflows in " + path);
        if (!::strata::common::checked_mul_u64(n_el / ti.block, (uint64_t) ti.bytes, nbytes) ||
            !::strata::common::checked_add_u64(data0, t.offset, end) ||
            !::strata::common::checked_add_u64(end, nbytes, end) ||
            end > mp.size)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        t.nbytes = (size_t) nbytes;
        t.offset += data0;
        t.data = (const uint8_t*) mp.base + t.offset;
        t.shard = (int) maps_.size() - 1;
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return ints_.count(key) || floats_.count(key) || int_arrays_.count(key) || strs_.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = str_arrays_.find("tokenizer.ggml.tokens");
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: no integer array " + key);
    return it->second;
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
}  // namespace

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
    free_.reserve(std::min((size_t) ahead, groups.size()));
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.cached = groups[i].cached;
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        ts.reserve(groups[i].names.size());
        for (const std::string& n : groups[i].names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n].tensor = t;   // converted at load: nothing to read
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, gr.bytes});
            }
            // Sorted tensors can only extend the final span. Its start and buffer offset are already final.
            const Span& sp = gr.spans.back();
            StagedTensor& staged = gr.t[t->name];
            staged.tensor = *t;
            staged.at = sp.at + (t->offset - sp.off);
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
    struct FdGuard {
        Stager* s;
        bool armed = true;
        ~FdGuard() {
            if (!armed) return;
#ifdef _WIN32
            for (void* h : s->plain_handle_) CloseHandle((HANDLE) h);
            s->plain_handle_.clear();
#else
            for (int fd : s->plain_fd_) ::close(fd);
            for (int fd : s->direct_fd_) if (fd >= 0) ::close(fd);
            s->plain_fd_.clear();
            s->direct_fd_.clear();
#endif
        }
    } guard{this};
#ifdef _WIN32
    plain_handle_.reserve(g.shards());
    for (int s = 0; buf_bytes_ && s < g.shards(); ++s) {
        HANDLE hf = CreateFileA(g.shard_path(s).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            for (void* h : plain_handle_) CloseHandle((HANDLE) h);
            plain_handle_.clear();
            throw std::runtime_error("stager: cannot open " + g.shard_path(s));
        }
        plain_handle_.push_back((void*) hf);
    }
#else
    plain_fd_.reserve(g.shards());
    direct_fd_.reserve(g.shards());
    bool no_direct = false;
    for (int s = 0; buf_bytes_ && s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY | O_CLOEXEC);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
#endif
    reader_ = std::thread([this] { run(); });
    guard.armed = false;
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    if (reader_.joinable()) reader_.join();
#ifdef _WIN32
    for (G& gr : groups_) if (gr.buf) _aligned_free(gr.buf);
    for (uint8_t* b : free_) if (b) _aligned_free(b);
    for (void* h : plain_handle_) CloseHandle((HANDLE) h);
#else
    for (G& gr : groups_) std::free(gr.buf);
    for (uint8_t* b : free_) std::free(b);
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
#endif
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (gr.bytes && !free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (gr.bytes && !buf) {
#ifdef _WIN32
                void* p = _aligned_malloc(std::max(buf_bytes_, PAGE), PAGE);
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#else
                void* p = nullptr;
                if (posix_memalign(&p, PAGE, std::max(buf_bytes_, PAGE)))
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#endif
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    if (pieces.empty()) return;
    const int n_readers = std::min<int>(READERS, (int) pieces.size());
    std::atomic<size_t> next{0};
    std::vector<std::string> errs((size_t) n_readers);
    run_workers(n_readers, [&](int r) {
        try {
#ifndef _WIN32
            std::vector<unsigned char> inc(gr.cached ? 0 : PIECE / PAGE);
#endif
            for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                const Span& s = *pieces[i].s;
                const uint64_t fo = s.off + pieces[i].k, n = std::min(PIECE, s.len - pieces[i].k);
                const uint64_t file = g_.shard_size(s.shard), valid = fo < file ? std::min(n, file - fo) : 0;   // the span's last page may pass the end
                uint8_t* dst = gr.buf + s.at + pieces[i].k;
#ifdef _WIN32
                HANDLE hf = (HANDLE) plain_handle_[(size_t) s.shard];
                uint64_t got = 0;
                while (got < valid) {
                    OVERLAPPED ov{};
                    const uint64_t pos = fo + got;
                    ov.Offset = (DWORD) (pos & 0xffffffffull);
                    ov.OffsetHigh = (DWORD) (pos >> 32);
                    const DWORD want = (DWORD) std::min<uint64_t>(valid - got, 16ull << 20);
                    DWORD rd = 0;
                    if (!ReadFile(hf, dst + got, want, &rd, &ov) || rd == 0)
                        throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(pos));
                    got += rd;
                }
                disk_bytes_ += valid;
#else
                bool cached = gr.cached;
                if (!cached) {
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    cached = true;
                    for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) cached &= inc[p] & 1;
                }
                const int fd = cached || direct_fd_[(size_t) s.shard] < 0 ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                uint64_t got = 0;
                while (got < valid) {
                    // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                    const ssize_t k = ::pread(fd, dst + got, (size_t) (n - got), (off_t) (fo + got));
                    if (k < 0 && errno == EINTR) continue;
                    if (k <= 0)
                        throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                 (k < 0 ? std::strerror(errno) : "end of file"));
                    got += (uint64_t) k;
                }
                (cached ? cache_bytes_ : disk_bytes_) += valid;
#endif
            }
        } catch (const std::exception& e) {
            errs[(size_t) r] = e.what();
            next = pieces.size();
        }
    });
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, staged] : gr.t)
        if (staged.tensor.shard >= 0) staged.tensor.data = gr.buf + staged.at;
    read_s_ = read_s_.load() + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " already released");
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second.tensor;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        if (gr.buf) free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why.empty() ? "stager: aborted" : why;
    }
    cv_.notify_all();
}

}  // namespace fnx
