// SPDX-FileCopyrightText: 2026 MistVVK and Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/artifact/mix1_reader.hpp
// Zero-dependency C++17 strict reader & mmap loader for MIX1 v1 containers
// (e.g., Qwen4-35B-A3B-mix-s.mix produced by MistVVK/llm-weight-tools mix_quant 0.2.0).
#pragma once

#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace strata::artifact {

static constexpr uint32_t kMix1Magic = 0x3158494Du;  // "MIX1"
static constexpr uint32_t kMix1Version = 1u;
static constexpr uint32_t kMix1MadADefault = 0x00B5297Bu;
static constexpr uint32_t kMix1MadBDefault = 0x2545F491u;
static constexpr size_t kMix1HeaderSize = 248u;
static constexpr size_t kMix1EntrySize = 136u;
static constexpr size_t kMix1PlaneSize = 16u;
static constexpr size_t kMix1EncSize = 568u;
static constexpr size_t kMix1ProfSize = 16u;
static constexpr size_t kMix1MaxPlanes = 8u;
static constexpr size_t kMix1MaxRank = 6u;

struct Mix1PlaneDesc {
    std::string role;
    uint32_t dtype_id = 0;
    uint32_t kind = 0;  // 0 = TILED, 1 = TABLE
    int64_t block[2] = {0, 0};
    int64_t extent[2] = {0, 0};

    int code_bits() const {
        switch (dtype_id) {
            case 20: return 2;  // u2
            case 24: return 3;  // u3
            case 19: return 4;  // u4
            case 26: return 5;  // u5
            case 28: return 6;  // u6
            case 30: return 7;  // u7
            default: return 0;
        }
    }
    bool is_f32() const { return dtype_id == 1; }
    bool is_bf16() const { return dtype_id == 3; }
    bool is_i8() const { return dtype_id == 8; }
    bool is_u32() const { return dtype_id == 13; }
};

struct Mix1Encoding {
    std::string scheme;     // "mix.mad1", "mix.madg", "i8", "plain"
    std::string transform;  // "", "fwht128"
    int32_t n_planes = 0;
    int32_t flags = 0;
    std::vector<Mix1PlaneDesc> planes;

    int find_plane(const char* role) const {
        if (role == nullptr) return -1;
        for (int i = 0; i < (int)planes.size(); ++i) {
            if (planes[i].role == role) return i;
        }
        return -1;
    }
};

struct Mix1PlaneSpan {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct Mix1Entry {
    int32_t index = 0;
    std::string name;
    std::string quantizer;
    std::string options;
    uint32_t enc_index = 0;
    uint32_t rank = 0;
    int64_t shape[kMix1MaxRank] = {0, 0, 0, 0, 0, 0};
    int32_t layer = -1;
    int32_t expert = -1;
    int32_t slot = -1;  // 0 = gate_up, 1 = down, -1 = non-expert
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::vector<Mix1PlaneSpan> planes;

    int64_t rows() const {
        if (rank == 0 || rank > kMix1MaxRank) return 0;
        if (rank == 1) return 1;
        int64_t r = 1;
        for (uint32_t i = 0; i + 1 < rank; ++i) {
            if (shape[i] <= 0 || r > (std::numeric_limits<int64_t>::max)() / shape[i]) return 0;
            r *= shape[i];
        }
        return r;
    }
    int64_t cols() const { return (rank > 0 && rank <= kMix1MaxRank) ? shape[rank - 1] : 0; }
};

struct Mix1ProfileEntry {
    int32_t layer = 0;
    int32_t expert = 0;
    float weight = 0.0f;
    float score = 0.0f;
};

class Mix1Reader {
public:
    Mix1Reader() = default;
    explicit Mix1Reader(const std::string& path) { open(path); }
    ~Mix1Reader() { close(); }

    Mix1Reader(const Mix1Reader&) = delete;
    Mix1Reader& operator=(const Mix1Reader&) = delete;

    void open(const std::string& path) {
        close();
        if (path.empty() || path.find('\0') != std::string::npos)
            throw std::runtime_error("Mix1Reader: empty or NUL-containing path");
        path_ = path;
#ifdef _WIN32
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, nullptr, 0);
        if (wlen <= 0) throw std::runtime_error("Mix1Reader: invalid UTF-8 path " + path_);
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, wpath.data(), wlen);
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Mix1Reader: cannot open " + path_);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) {
            CloseHandle(h);
            throw std::runtime_error("Mix1Reader: GetFileSizeEx failed or empty file");
        }
        size_ = (uint64_t)li.QuadPart;
        HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("Mix1Reader: CreateFileMapping failed");
        }
        void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("Mix1Reader: MapViewOfFile failed");
        }
        file_ = h;
        map_ = m;
        base_ = static_cast<const uint8_t*>(p);
#else
        int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::runtime_error("Mix1Reader: cannot open " + path_);
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("Mix1Reader: fstat failed, empty, or not a regular file");
        }
        const uint64_t fsz = (uint64_t)st.st_size;
        if (fsz > (std::numeric_limits<size_t>::max)()) {
            ::close(fd);
            throw std::runtime_error("Mix1Reader: file too large to map");
        }
        void* p = mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("Mix1Reader: mmap failed");
        }
        size_ = fsz;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (size_ >= (2u << 20)) (void)madvise(p, size_, MADV_HUGEPAGE);
#endif
        fd_ = fd;
        base_ = static_cast<const uint8_t*>(p);
#endif
        try {
            parse();
        } catch (...) {
            close();
            throw;
        }
    }

    void close() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (map_) CloseHandle(map_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        file_ = INVALID_HANDLE_VALUE;
        map_ = nullptr;
#else
        if (base_) munmap(const_cast<uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        path_.clear();
        base_ = nullptr;
        size_ = 0;
        str_off_ = 0;
        str_bytes_ = 0;
        data_off_ = data_bytes_ = 0;
        arch_id_.clear();
        model_name_.clear();
        quant_.clear();
        recipe_.clear();
        created_by_.clear();
        by_name_.clear();
        entries_.clear();
        encodings_.clear();
        profile_.clear();
        vocab_tokens_.clear();
        vocab_bos_ = -1;
        vocab_eos_ = 248046;
        vocab_eot_ = 248046;
        vocab_pad_ = 248044;
    }

    const std::string& arch_id() const { return arch_id_; }
    const std::string& model_name() const { return model_name_; }
    const std::string& quant() const { return quant_; }
    const std::string& recipe() const { return recipe_; }
    const std::string& created_by() const { return created_by_; }
    uint64_t file_size() const { return size_; }

    const std::vector<Mix1Encoding>& encodings() const { return encodings_; }
    const std::vector<Mix1Entry>& entries() const { return entries_; }
    const std::vector<Mix1ProfileEntry>& profile() const { return profile_; }
    const std::vector<std::string>& vocab_tokens() const { return vocab_tokens_; }
    int32_t vocab_bos() const { return vocab_bos_; }
    int32_t vocab_eos() const { return vocab_eos_; }
    int32_t vocab_eot() const { return vocab_eot_; }
    int32_t vocab_pad() const { return vocab_pad_; }

    const Mix1Entry* find(std::string_view name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second];
    }

    const uint8_t* plane_ptr(const Mix1Entry& e, const char* role, uint64_t* out_bytes = nullptr) const {
        if (out_bytes) *out_bytes = 0;
        const auto& enc = encodings_.at(e.enc_index);
        const int idx = enc.find_plane(role);
        if (idx < 0 || idx >= (int)e.planes.size()) return nullptr;
        const auto& sp = e.planes[idx];
        if (!contains(data_off_, data_bytes_, sp.offset, sp.nbytes) ||
            !contains(e.offset, e.nbytes, sp.offset, sp.nbytes)) {
            throw std::runtime_error("Mix1Reader: plane out of bounds for " + e.name);
        }
        if (out_bytes) *out_bytes = sp.nbytes;
        return base_ + sp.offset;
    }

private:
    static bool contains(uint64_t base, uint64_t len, uint64_t off, uint64_t bytes) noexcept {
        return off >= base && off - base <= len && bytes <= len - (off - base);
    }

    template <typename T>
    T read_at(uint64_t off) const {
        if (off > size_ || sizeof(T) > size_ - off) {
            throw std::runtime_error("Mix1Reader: truncated read");
        }
        T v{};
        std::memcpy(&v, base_ + off, sizeof(T));
        return v;
    }

    static std::string fixed_str(const uint8_t* p, size_t n) {
        const void* nul = std::memchr(p, 0, n);
        const size_t len = nul ? static_cast<size_t>(static_cast<const uint8_t*>(nul) - p) : n;
        return std::string(reinterpret_cast<const char*>(p), len);
    }

    std::string str_at(uint64_t rel_off) const {
        if (rel_off >= str_bytes_) {
            throw std::runtime_error("Mix1Reader: string offset out of bounds");
        }
        const uint8_t* s = base_ + str_off_ + rel_off;
        const size_t max_len = (size_t)(str_bytes_ - rel_off);
        const void* nul = std::memchr(s, 0, max_len);
        if (!nul) throw std::runtime_error("Mix1Reader: unterminated string");
        const size_t len = static_cast<size_t>(static_cast<const uint8_t*>(nul) - s);
        return std::string(reinterpret_cast<const char*>(s), len);
    }

    void parse() {
        if (size_ < kMix1HeaderSize) throw std::runtime_error("Mix1Reader: file shorter than header");
        const uint32_t magic = read_at<uint32_t>(0);
        const uint32_t version = read_at<uint32_t>(4);
        const uint64_t file_bytes = read_at<uint64_t>(8);
        if (magic != kMix1Magic) throw std::runtime_error("Mix1Reader: bad magic (expected MIX1)");
        if (version != kMix1Version) throw std::runtime_error("Mix1Reader: unsupported version");
        if (file_bytes != size_) throw std::runtime_error("Mix1Reader: file_bytes mismatch");

        uint64_t hstr[5];
        for (int i = 0; i < 5; ++i) hstr[i] = read_at<uint64_t>(16 + (uint64_t)i * 8);

        // Sections: str, meta, dir, plane, enc, vocab, prof, data (8 pairs of <u64 off, u64 cnt>)
        uint64_t sec_off[8], sec_cnt[8];
        for (int i = 0; i < 8; ++i) {
            sec_off[i] = read_at<uint64_t>(56 + (uint64_t)i * 16);
            sec_cnt[i] = read_at<uint64_t>(56 + (uint64_t)i * 16 + 8);
        }
        // The physical widths of all known sections. Metadata section 1
        // remains opaque (unused here); do not guess its record layout.
        constexpr uint64_t widths[8] = {1,0,kMix1EntrySize,kMix1PlaneSize,kMix1EncSize,1,kMix1ProfSize,1};
        std::array<std::pair<uint64_t,uint64_t>,7> spans{};
        size_t nspans = 0;
        for (size_t i = 0; i < 8; ++i) {
            if (!sec_cnt[i]) continue;
            if (sec_off[i] < kMix1HeaderSize || sec_off[i] > size_)
                throw std::runtime_error("Mix1Reader: section overlaps header or EOF");
            if (!widths[i]) continue;
            if (sec_cnt[i] > (size_ - sec_off[i]) / widths[i])
                throw std::runtime_error("Mix1Reader: section exceeds file");
            spans[nspans++] = {sec_off[i], sec_off[i] + sec_cnt[i] * widths[i]};
        }
        std::sort(spans.begin(),spans.begin()+nspans);
        for (size_t i = 1; i < nspans; ++i)
            if (spans[i].first < spans[i-1].second)
                throw std::runtime_error("Mix1Reader: overlapping sections");
        data_off_ = sec_off[7];
        data_bytes_ = sec_cnt[7];
        str_off_ = sec_off[0];
        str_bytes_ = sec_cnt[0];
        if (str_bytes_ == 0 || str_off_ > size_ || str_bytes_ > size_ - str_off_) {
            throw std::runtime_error("Mix1Reader: invalid string section");
        }

        arch_id_ = str_at(hstr[0]);
        model_name_ = str_at(hstr[1]);
        quant_ = str_at(hstr[2]);
        recipe_ = str_at(hstr[3]);
        created_by_ = str_at(hstr[4]);

        // Parse encodings (section 4)
        const uint64_t enc_off = sec_off[4];
        const uint64_t enc_cnt = sec_cnt[4];
        if (enc_cnt > 0 && (enc_off > size_ || enc_cnt > (size_ - enc_off) / kMix1EncSize)) {
            throw std::runtime_error("Mix1Reader: encoding section out of bounds");
        }
        encodings_.resize((size_t)enc_cnt);
        for (uint64_t i = 0; i < enc_cnt; ++i) {
            const uint64_t base = enc_off + i * kMix1EncSize;
            auto& ev = encodings_[(size_t)i];
            ev.scheme = fixed_str(base_ + base, 24);
            ev.transform = fixed_str(base_ + base + 24, 24);
            ev.n_planes = read_at<int32_t>(base + 48);
            ev.flags = read_at<int32_t>(base + 52);
            if (ev.n_planes < 0 || ev.n_planes > (int32_t)kMix1MaxPlanes) {
                throw std::runtime_error("Mix1Reader: invalid encoding n_planes");
            }
            ev.planes.resize((size_t)ev.n_planes);
            for (int p = 0; p < ev.n_planes; ++p) {
                const uint64_t pb = base + 56 + (uint64_t)p * 64;
                auto& pd = ev.planes[(size_t)p];
                pd.role = fixed_str(base_ + pb, 24);
                if (pd.role.empty())
                    throw std::runtime_error("Mix1Reader: empty encoding plane role");
                for (int j=0; j<p; ++j)
                    if (ev.planes[static_cast<size_t>(j)].role == pd.role)
                        throw std::runtime_error("Mix1Reader: duplicate encoding plane role");
                pd.dtype_id = read_at<uint32_t>(pb + 24);
                pd.kind = read_at<uint32_t>(pb + 28);
                pd.block[0] = read_at<int64_t>(pb + 32);
                pd.block[1] = read_at<int64_t>(pb + 40);
                pd.extent[0] = read_at<int64_t>(pb + 48);
                pd.extent[1] = read_at<int64_t>(pb + 56);
            }
        }

        // Parse directory (section 2) and plane spans (section 3)
        const uint64_t dir_off = sec_off[2];
        const uint64_t dir_cnt = sec_cnt[2];
        const uint64_t pl_off = sec_off[3];
        const uint64_t pl_cnt = sec_cnt[3];
        if (dir_cnt > 0 && (dir_off > size_ || dir_cnt > (size_ - dir_off) / kMix1EntrySize)) {
            throw std::runtime_error("Mix1Reader: directory section out of bounds");
        }
        if (pl_cnt > 0 && (pl_off > size_ || pl_cnt > (size_ - pl_off) / kMix1PlaneSize)) {
            throw std::runtime_error("Mix1Reader: plane section out of bounds");
        }
        if (dir_cnt > static_cast<uint64_t>(INT32_MAX))
            throw std::runtime_error("Mix1Reader: directory index exceeds int32");
        entries_.resize((size_t)dir_cnt);
        by_name_.reserve((size_t)dir_cnt);
        for (uint64_t i = 0; i < dir_cnt; ++i) {
            const uint64_t b = dir_off + i * kMix1EntrySize;
            auto& e = entries_[(size_t)i];
            e.index = (int32_t)i;
            e.name = str_at(read_at<uint64_t>(b + 0));
            if (e.name.empty()) throw std::runtime_error("Mix1Reader: empty tensor name");
            e.quantizer = str_at(read_at<uint64_t>(b + 8));
            e.options = str_at(read_at<uint64_t>(b + 16));
            e.enc_index = read_at<uint32_t>(b + 24);
            e.rank = read_at<uint32_t>(b + 28);
            if (e.enc_index >= encodings_.size() || e.rank == 0 || e.rank > kMix1MaxRank) {
                throw std::runtime_error("Mix1Reader: invalid entry enc_index or rank for " + e.name);
            }
            for (uint32_t d = 0; d < kMix1MaxRank; ++d) {
                e.shape[d] = read_at<int64_t>(b + 32 + (uint64_t)d * 8);
                if (d < e.rank && e.shape[d] <= 0) {
                    throw std::runtime_error("Mix1Reader: non-positive shape dim for " + e.name);
                }
            }
            const int64_t rows = e.rows();
            if (rows == 0 || rows > INT64_MAX / e.cols())
                throw std::runtime_error("Mix1Reader: tensor shape product overflow for " + e.name);
            e.layer = read_at<int32_t>(b + 80);
            e.expert = read_at<int32_t>(b + 84);
            e.slot = read_at<int32_t>(b + 88);
            const uint32_t n_pl = read_at<uint32_t>(b + 92);
            const uint64_t pfirst = read_at<uint64_t>(b + 96);
            e.offset = read_at<uint64_t>(b + 104);
            e.nbytes = read_at<uint64_t>(b + 112);
            if (!contains(data_off_,data_bytes_,e.offset,e.nbytes)) {
                throw std::runtime_error("Mix1Reader: tensor byte span out of file range for " + e.name);
            }
            if (pfirst > pl_cnt || n_pl > pl_cnt - pfirst ||
                n_pl != static_cast<uint32_t>(encodings_[e.enc_index].n_planes)) {
                throw std::runtime_error("Mix1Reader: plane span out of range or count mismatch for " + e.name);
            }
            e.planes.resize(n_pl);
            for (uint32_t p = 0; p < n_pl; ++p) {
                const uint64_t pb = pl_off + (pfirst + p) * kMix1PlaneSize;
                e.planes[p].offset = read_at<uint64_t>(pb + 0);
                e.planes[p].nbytes = read_at<uint64_t>(pb + 8);
                if (!contains(e.offset,e.nbytes,e.planes[p].offset,e.planes[p].nbytes)) {
                    throw std::runtime_error("Mix1Reader: plane span out of file range for " + e.name);
                }
            }
            // A tensor's different planes are different components, not
            // aliases of arbitrary payload bytes in an adjacent plane.
            for (size_t p=0; p<e.planes.size(); ++p)
                for (size_t q=0; q<p; ++q) {
                    const auto& a=e.planes[p]; const auto& b=e.planes[q];
                    if (a.nbytes && b.nbytes && a.offset < b.offset+b.nbytes && b.offset < a.offset+a.nbytes)
                        throw std::runtime_error("Mix1Reader: overlapping tensor planes for " + e.name);
                }
            if (!by_name_.emplace(std::string_view(e.name), i).second) {
                throw std::runtime_error("Mix1Reader: duplicate entry name " + e.name);
            }
        }

        // Parse vocab (section 5)
        vocab_tokens_.clear();
        vocab_bos_ = -1;
        vocab_eos_ = 248046;
        vocab_eot_ = 248046;
        vocab_pad_ = 248044;
        const uint64_t voff = sec_off[5];
        const uint64_t vbytes = sec_cnt[5];
        if (vbytes > 0 && (vbytes < 128 || voff > size_ || vbytes > size_ - voff)) {
            throw std::runtime_error("Mix1Reader: invalid vocab section");
        }
        if (vbytes >= 128) {
            const uint32_t nt = read_at<uint32_t>(voff + 4);
            const uint64_t tok_text_off = read_at<uint64_t>(voff + 16);
            vocab_bos_ = read_at<int32_t>(voff + 56);
            vocab_eos_ = read_at<int32_t>(voff + 60);
            vocab_eot_ = read_at<int32_t>(voff + 64);
            vocab_pad_ = read_at<int32_t>(voff + 68);
            if (nt > (1u << 22)) {
                throw std::runtime_error("Mix1Reader: implausible vocab token count");
            }
            if (nt > 0 && (tok_text_off < voff || tok_text_off > voff + vbytes ||
                static_cast<uint64_t>(nt) * 8u > (voff + vbytes) - tok_text_off)) {
                throw std::runtime_error("Mix1Reader: vocab token table out of bounds");
            }
            if (nt > 0) {
                for (int32_t id : {vocab_bos_,vocab_eos_,vocab_eot_,vocab_pad_})
                    if (id < -1 || (id >= 0 && static_cast<uint32_t>(id) >= nt))
                        throw std::runtime_error("Mix1Reader: special token ID exceeds vocabulary");
                vocab_tokens_.resize(nt);
                for (uint32_t i = 0; i < nt; ++i) {
                    const uint64_t rel = read_at<uint64_t>(tok_text_off + static_cast<uint64_t>(i) * 8u);
                    vocab_tokens_[i] = str_at(rel);
                }
            }
        }

        // Parse profile (section 6)
        const uint64_t prof_off = sec_off[6];
        const uint64_t prof_cnt = sec_cnt[6];
        if (prof_cnt > 0 && (prof_off > size_ || prof_cnt > (size_ - prof_off) / kMix1ProfSize)) {
            throw std::runtime_error("Mix1Reader: profile section out of bounds");
        }
        profile_.resize((size_t)prof_cnt);
        for (uint64_t i = 0; i < prof_cnt; ++i) {
            const uint64_t pb = prof_off + i * kMix1ProfSize;
            profile_[(size_t)i].layer = read_at<int32_t>(pb + 0);
            profile_[(size_t)i].expert = read_at<int32_t>(pb + 4);
            profile_[(size_t)i].weight = read_at<float>(pb + 8);
            profile_[(size_t)i].score = read_at<float>(pb + 12);
            if (!std::isfinite(profile_[(size_t)i].weight) || !std::isfinite(profile_[(size_t)i].score))
                throw std::runtime_error("Mix1Reader: non-finite expert profile");
        }
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE map_ = nullptr;
#else
    int fd_ = -1;
#endif
    uint64_t str_off_ = 0;
    uint64_t str_bytes_ = 0;
    uint64_t data_off_ = 0, data_bytes_ = 0;
    std::string arch_id_;
    std::string model_name_;
    std::string quant_;
    std::string recipe_;
    std::string created_by_;
    std::vector<Mix1Encoding> encodings_;
    std::vector<Mix1Entry> entries_;
    std::vector<Mix1ProfileEntry> profile_;
    // Views remain bound to entries_[i].name (entries_ is sized once before insertion and cleared after by_name_).
    std::unordered_map<std::string_view, uint64_t> by_name_;
    std::vector<std::string> vocab_tokens_;
    int32_t vocab_bos_ = -1;
    int32_t vocab_eos_ = 248046;
    int32_t vocab_eot_ = 248046;
    int32_t vocab_pad_ = 248044;
};

}  // namespace strata::artifact
