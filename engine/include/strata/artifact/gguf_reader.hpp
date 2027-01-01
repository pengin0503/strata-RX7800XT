// include/strata/artifact/gguf_reader.hpp - generated from src/artifact/gguf_reader.cpp by
// scripts/split_artifact.py.  Header-only on purpose: the reader is one translation unit's worth of
// code with no state to hide, and a header-only split cannot introduce a duplicate-symbol or
// missing-declaration bug in code that is already validated.
#pragma once
// src/artifact/gguf_reader.cpp - P1.S2: GGUF v3 reader, mmap, no ggml dependency.
//
// The C++ counterpart of tools/gguf_reader.py, which has been the reference since P0.S6 (written
// because gguf-py cannot represent type 42 / Q2_0). Per P1.S2 it must:
//   * mmap the file and parse header, metadata KV (ALL value types incl. arrays), tensor directory
//   * be multi-shard aware (split.* keys)
//   * carry an architecture guard: general.architecture == "qwen4exp" and the compiled-in constants
//     must match, refusing with a precise error otherwise
//   * have no ggml dependency
//
// This file is the reader plus a `--check` mode that validates it the way the Python one is
// validated: parse the tiny model AND both real shards, and report counts that other harnesses have
// already established independently (1,223 / 1 tensors; 202 Q2_0 in shard 1). Agreement with those
// numbers is the test.
//
// Build: scripts/build_artifact.bat        Run: gguf_reader.exe <file.gguf> [--check]

#include <atomic>
#include <array>
#include <ctime>
#include <type_traits>
#include <functional>
#include <string_view>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
#include <map>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>

#include "strata/artifact/gguf_split.hpp"
#include "strata/artifact/gguf_split_tensors.hpp"
#include "strata/core/geometry.hpp"
#include "strata/artifact/model_family.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min/max macros would break std::min/std::max in every file that includes this one
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "strata/artifact/gguf_block_geometry.hpp"

namespace strata {

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) {
            if (d == 0 || n > (std::numeric_limits<uint64_t>::max)() / d) return 0;
            n *= d;
        }
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// Physical byte extent is independent of legacy native compute admission.
// Newly recognized wire formats can be inspected safely before any backend
// claims execution support; malformed rows never share a packing block.
inline uint64_t tensor_wire_payload_bytes(const TensorInfo& t) noexcept {
    const auto* wire=quant::gguf_wire_layout(t.type);
    if(!wire || t.shape.empty() || !t.shape[0]) return 0;
    return quant::fixed_block_wire_bytes(wire->elements,wire->bytes,t.elements(),t.shape[0]).value_or(0);
}

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("GGUF: unexpected end of file in header");   // pos_ + n could wrap
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string_view view() {
        const uint64_t n = read<uint64_t>();
        if (n > (uint64_t)(size_ - pos_)) throw std::runtime_error("GGUF: unexpected end of file in header");
        std::string_view s(reinterpret_cast<const char*>(base_ + pos_), (size_t)n);
        pos_ += (size_t)n;
        return s;
    }
    std::string str(size_t max_len = (64u << 20)) {
        std::string_view s = view();
        if (s.size() > max_len) throw std::runtime_error("GGUF: string exceeds maximum length");
        return std::string(s);
    }
    const uint8_t* take(size_t n) { need(n); const auto* p=base_+pos_; pos_+=n; return p; }
    void skip(size_t n) { need(n); pos_ += n; }
    void check_bool_bytes(size_t n) {
        need(n);
        if (n == 0) return;
        const auto* first = base_ + pos_;
        if (std::any_of(first, first+n, [](uint8_t v) { return v > 1; }))
            throw std::runtime_error("GGUF: invalid boolean value");
        pos_ += n;
    }
    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

/// True when `t` is a GGUF integer scalar type (not string, array, float, or bool).
inline bool meta_is_int_type(MetaType t) {
    return t == MetaType::U8 || t == MetaType::I8 || t == MetaType::U16 || t == MetaType::I16 ||
           t == MetaType::U32 || t == MetaType::I32 || t == MetaType::U64 || t == MetaType::I64;
}

struct MetaValue {
    MetaType type = MetaType::U32;
    MetaType elem = MetaType::U32; // arrays; paired discriminants avoid per-node padding
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    uint64_t count = 0;
    size_t array_data_offset = 0; // relative to this header's file, never a cached mmap pointer
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const {
        if (type == MetaType::F32 || type == MetaType::F64) return f;
        if (type == MetaType::I8 || type == MetaType::I16 || type == MetaType::I32 || type == MetaType::I64)
            return (double)(int64_t)u;
        return (double)u;
    }
};

// Match the budget and depth contract of read_value for discarded nested
// metadata; only published samples need to materialize MetaValue nodes.
inline uint64_t gguf_sample_count(MetaType elem,uint64_t count) {
    return (elem != MetaType::STRING && elem != MetaType::ARRAY && count <= 1024)
        ? count : std::min<uint64_t>(count,64);
}
inline void gguf_charge_nodes(int depth,size_t* budget,size_t n=1) {
    if (!n) return; // an empty array has no child nodes
    if (depth>2) throw std::runtime_error("GGUF: array nesting too deep");
    if (budget) {
        if (n>*budget) throw std::runtime_error("GGUF: metadata node budget exceeded");
        *budget-=n;
    }
}
template<class Visitor>
bool gguf_visit_integer_type(MetaType t,Visitor&& run) {
    switch (t) {
    case MetaType::U8: return run(uint8_t{});
    case MetaType::I8: return run(int8_t{});
    case MetaType::U16: return run(uint16_t{});
    case MetaType::I16: return run(int16_t{});
    case MetaType::U32: return run(uint32_t{});
    case MetaType::I32: return run(int32_t{});
    case MetaType::U64: return run(uint64_t{});
    case MetaType::I64: return run(int64_t{});
    default: return false;
    }
}
inline size_t gguf_meta_scalar_bytes(MetaType t) {
    switch(t) {
    case MetaType::U8: case MetaType::I8: case MetaType::BOOL: return 1;
    case MetaType::U16: case MetaType::I16: return 2;
    case MetaType::U32: case MetaType::I32: case MetaType::F32: return 4;
    case MetaType::U64: case MetaType::I64: case MetaType::F64: return 8;
    default: return 0;
    }
}
// Check a counted sequence against the actual remaining file before reserving
// or converting to size_t. Strings and arrays have at least their fixed prefix.
inline void gguf_check_array_extent(const Cursor& c, MetaType elem, uint64_t count) {
    const auto width = elem == MetaType::STRING ? sizeof(uint64_t) :
                       elem == MetaType::ARRAY ? sizeof(uint64_t)+sizeof(uint32_t) :
                       gguf_meta_scalar_bytes(elem);
    if (!width || count > c.remaining()/width)
        throw std::runtime_error("GGUF: unexpected end of file in metadata array");
}
inline void gguf_skip_sampled_value(Cursor& c,MetaType t,int depth,size_t* node_budget);
inline void gguf_skip_array_tail(Cursor& c,MetaType elem,size_t tail,int child_depth,size_t* node_budget) {
    if (elem == MetaType::BOOL) {
        c.check_bool_bytes(tail);
    } else if (const size_t bytes=gguf_meta_scalar_bytes(elem)) {
        if (tail > (std::numeric_limits<size_t>::max)() / bytes)
            throw std::runtime_error("GGUF: metadata array size overflow");
        c.skip(bytes*tail);
    } else if (elem == MetaType::STRING) {
        for (size_t i=0;i<tail;++i)
            if (c.view().size() > (64u<<20))
                throw std::runtime_error("GGUF: string exceeds maximum length");
    } else if (elem == MetaType::ARRAY) {
        for (size_t i=0;i<tail;++i) gguf_skip_sampled_value(c,elem,child_depth,node_budget);
    }
}
inline void gguf_skip_sampled_value(Cursor& c,MetaType t,int depth,size_t* node_budget) {
    gguf_charge_nodes(depth,node_budget);
    if (t == MetaType::BOOL) { c.check_bool_bytes(1); return; }
    if (const size_t bytes=gguf_meta_scalar_bytes(t)) { c.skip(bytes); return; }
    if (t == MetaType::STRING) {
        if (c.view().size() > (64u<<20)) throw std::runtime_error("GGUF: string exceeds maximum length");
        return;
    }
    if (t != MetaType::ARRAY) throw std::runtime_error("GGUF: unknown metadata value type");
    const auto elem=(MetaType)c.read<uint32_t>();
    if (uint32_t(elem)>uint32_t(MetaType::F64)) throw std::runtime_error("GGUF: unknown metadata array element type");
    const uint64_t count=c.read<uint64_t>();
    gguf_check_array_extent(c,elem,count);
    const size_t keep=static_cast<size_t>(gguf_sample_count(elem,count));
    if (gguf_meta_scalar_bytes(elem)) {
        // The discarded numeric child has no descendants; validate its entire
        // physical extent once, while preserving the original sample budget.
        gguf_charge_nodes(depth+1,node_budget,keep);
        gguf_skip_array_tail(c,elem,static_cast<size_t>(count),depth+1,node_budget);
        return;
    }
    for (size_t i=0;i<keep;++i) gguf_skip_sampled_value(c,elem,depth+1,node_budget);
    gguf_skip_array_tail(c,elem,static_cast<size_t>(count)-keep,depth+1,node_budget);
}

inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0, size_t* node_budget = nullptr) {
    gguf_charge_nodes(depth,node_budget);
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>();
        if (v.u > 1) throw std::runtime_error("GGUF: invalid boolean value");
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        if (uint32_t(v.elem) > uint32_t(MetaType::F64))
            throw std::runtime_error("GGUF: unknown metadata array element type");
        v.count = c.read<uint64_t>();
        gguf_check_array_extent(c,v.elem,v.count);
        v.array_data_offset = c.pos();
        // Keep full per-layer numeric arrays. Validate but don't allocate or decode the discarded
        // tail of a vocabulary, merge table, token-type array, etc.
        const uint64_t keep = gguf_sample_count(v.elem,v.count);
        if (const size_t width=gguf_meta_scalar_bytes(v.elem)) {
            gguf_charge_nodes(depth+1,node_budget,static_cast<size_t>(keep));
            const uint8_t* data=c.take(width*static_cast<size_t>(keep)); // physical extent checked above
            v.items.resize(static_cast<size_t>(keep));
            const auto materialize=[&](auto zero) {
                using T=decltype(zero);
                const uint8_t* ptr=data;
                for (auto& item:v.items) {
                    T x;
                    std::memcpy(&x,ptr,sizeof(T)); ptr+=sizeof(T);
                    item.type=v.elem;
                    if constexpr(std::is_floating_point_v<T>) item.f=static_cast<double>(x);
                    else item.u=static_cast<uint64_t>(x);
                    if constexpr(std::is_same_v<T,uint8_t>)
                        if (v.elem==MetaType::BOOL && x>1) throw std::runtime_error("GGUF: invalid boolean value");
                }
                return true;
            };
            if (v.elem==MetaType::BOOL) materialize(uint8_t{});
            else if (v.elem==MetaType::F32) materialize(float{});
            else if (v.elem==MetaType::F64) materialize(double{});
            else gguf_visit_integer_type(v.elem,materialize);
        } else {
            v.items.reserve(static_cast<size_t>(keep));
            for (uint64_t i=0;i<keep;++i) v.items.push_back(read_value(c,v.elem,depth+1,node_budget));
        }
        gguf_skip_array_tail(c,v.elem,static_cast<size_t>(v.count-keep),depth+1,node_budget);
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

inline std::string_view gguf_input_scale_stem(std::string_view weight) {
    if(weight.size()>7 && weight.substr(weight.size()-7)==".weight") weight.remove_suffix(7);
    return weight;
}
inline std::string gguf_input_scale_name(const std::string& weight_name) {
    const auto stem=gguf_input_scale_stem(weight_name);
    std::string result;
    result.reserve(stem.size()+12);
    result.append(stem).append(".input_scale");
    return result;
}
// Keep std::string_view bound to a live local buffer throughout find().
template<class Find>
inline const TensorInfo* gguf_find_input_scale(std::string_view weight_name,Find&& find) {
    const auto stem=gguf_input_scale_stem(weight_name);
    constexpr std::string_view suffix=".input_scale";
    char key[256];
    if(stem.size() <= sizeof(key)-suffix.size()) {
        if(!stem.empty()) std::memcpy(key,stem.data(),stem.size());
        std::memcpy(key+stem.size(),suffix.data(),suffix.size());
        return find(std::string_view(key,stem.size()+suffix.size()));
    }
    std::string heap;
    heap.reserve(stem.size()+suffix.size());
    heap.append(stem).append(suffix);
    return find(heap);
}

class GgufFile {
public:
    using Metadata = std::map<std::string, MetaValue, std::less<>>;
    // Defer only for metadata probes and one-tensor loads. A miss still maps to parse the header.
    enum class Mapping { Eager, OnPayload };
    explicit GgufFile(const std::string& path, Mapping mapping = Mapping::Eager) : path_(path) {
        try { open(mapping); }
        catch (...) { close(); throw; }
    }
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return header_->tensors; }
    const Metadata& metadata() const { return header_->meta; }
    uint32_t version() const { return header_->version; }
    uint64_t data_start() const { return header_->data_start; }
    uint64_t file_size() const { return size_; }
    uint64_t alignment() const { return header_->alignment; }
    const std::string& path() const { return path_; }
#if !defined(_WIN32)
    // A backend that needs its own mapping / lifetime must still use the
    // file whose tensor directory was validated, not reopen the path.
    int duplicate_readonly_fd() const noexcept { return ::fcntl(fd_, F_DUPFD_CLOEXEC, 0); }
#endif

    const TensorInfo* find(std::string_view name) const {
        const auto it = header_->tensor_index.find(name);
        return it == header_->tensor_index.end() ? nullptr : &header_->tensors[it->second];
    }
    /// Companion `<stem>.input_scale` lookup for calibrated NVFP4 tensors (strata/quant/nvfp4_recipe.hpp).
    const TensorInfo* find_input_scale_for(const std::string& weight_name) const {
        return gguf_find_input_scale(weight_name,[this](std::string_view key){return find(key);});
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : header_->tensors)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(std::string_view key) const {
        auto it = header_->meta.find(key);
        return it == header_->meta.end() ? nullptr : &it->second;
    }
    // Visit every integer of a numeric metadata array, not just the retained
    // diagnostic sample. Stop immediately if the consumer rejects a value.
    // A cached header never retains a pointer into a prior mapping.
    template<class Visit>
    bool visit_integer_array(std::string_view key, Visit&& visit, uint64_t limit=UINT64_MAX, bool allow_bool=false) const {
        const MetaValue* a = get(key);
        if (!a || a->type!=MetaType::ARRAY || (!meta_is_int_type(a->elem) && !(allow_bool && a->elem==MetaType::BOOL))) return false;
        const uint64_t count=std::min(limit,a->count);
        if (count<=a->items.size()) {
            for (size_t i=0;i<count;++i) if (!visit(i,a->items[i].u)) return false;
            return true;
        }
        if (a->array_data_offset>header_->data_start ||
            a->count>(header_->data_start-a->array_data_offset)/gguf_meta_scalar_bytes(a->elem)) return false;
        ensure_mapped();
        const auto walk=[&](auto zero) {
            using T=decltype(zero);
            const uint8_t* p=base_+a->array_data_offset;
            for (size_t i=0;i<count;++i,p+=sizeof(T)) {
                T v;
                std::memcpy(&v,p,sizeof(T)); // metadata need not be naturally aligned
                if (!visit(i,static_cast<uint64_t>(v))) return false;
            }
            return true;
        };
        return a->elem == MetaType::BOOL ? walk(uint8_t{}) : gguf_visit_integer_type(a->elem,walk);
    }
    bool payload_range_in_bounds(uint64_t offset,uint64_t bytes) const noexcept {
        if (!bytes || header_->data_start>size_) return false;
        const uint64_t payload=size_-header_->data_start;
        return offset<=payload && bytes<=payload-offset;
    }
    const uint8_t* tensor_data(const TensorInfo& t) const {
        const uint64_t bytes=tensor_wire_payload_bytes(t);
        if (!bytes) throw std::runtime_error("GGUF: unknown or malformed tensor wire geometry for " + t.name);
        if (t.offset%header_->alignment != 0)
            throw std::runtime_error("GGUF: unaligned tensor offset for " + t.name);
        return diagnostic_tensor_prefix(t,bytes);
    }
    // A bounded diagnostic read of a *specified* byte prefix of a potentially
    // incomplete file. Inference loaders must request the complete tensor
    // above, never silently claim the entire tensor is present from an offset.
    const uint8_t* diagnostic_tensor_prefix(const TensorInfo& t,uint64_t bytes) const {
        if (!payload_range_in_bounds(t.offset,bytes))
            throw std::runtime_error("GGUF: tensor byte range out of bounds for " + t.name);
        ensure_mapped();
        return base_ + header_->data_start + t.offset;
    }

private:
    void ensure_mapped() const {
#ifndef _WIN32
        if (deferred_) std::call_once(map_once_, [this] { map_payload(); });
#endif
    }
    friend class GgufModel;
    friend class GgufSplitValidation;
    // Only owned header values are shared. Payloads always come from the current mapping; no
    // cached string, tensor, or index entry refers into a previously mapped file.
    struct Header {
        Header() = default;
        Header(const Header&) = delete;   // tensor_index views must stay bound to this Header's tensors.
        Header& operator=(const Header&) = delete;
        uint64_t data_start = 0, alignment = 32;
        uint32_t version = 0;
        std::vector<TensorInfo> tensors;
        // All tensors live at stable addresses (the parser reserves the complete count before
        // inserting any of them). Names remain owned by the tensors, including their short strings.
        std::unordered_map<std::string_view, size_t> tensor_index;
        Metadata meta;
    };
#ifndef _WIN32
    void map_payload() const {
        if (size_ > (std::numeric_limits<size_t>::max)())
            throw std::runtime_error("GGUF: file exceeds addressable memory");
        void* p = mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (size_ >= (2u << 20)) (void)madvise(p, size_, MADV_HUGEPAGE);
#endif
        base_ = (const uint8_t*)p;
    }
#endif
    void open(Mapping mapping) {
        if (path_.empty() || path_.find('\0') != std::string::npos)
            throw std::runtime_error("GGUF: empty or NUL-containing path");
#ifdef _WIN32
        (void) mapping;
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, nullptr, 0);
        if (wlen <= 0) throw std::runtime_error("cannot convert UTF-8 path " + path_);
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, wpath.data(), wlen);
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path_);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            CloseHandle(h);
            throw std::runtime_error("GetFileSizeEx failed");
        }
        size_ = (uint64_t)li.QuadPart;
        HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("CreateFileMapping failed");
        }
        base_ = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base_) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("MapViewOfFile failed");
        }
        map_ = m;
        file_ = h;
#else
        int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::runtime_error("cannot open " + path_);
        fd_ = fd;
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) throw std::runtime_error("fstat failed or not a regular file");
        size_ = (uint64_t)st.st_size;
#endif
        const char* cache_env = std::getenv("STRATA_GGUF_HEADER_CACHE");
        bool cache_on = cache_env == nullptr || cache_env[0] != '0';
        // A path + size + a 4 KiB prefix is not a model identity: changing a late entry (e.g.
        // after the tokenizer) could reuse a stale tensor directory. Stamp the *open file*, not
        // a later path lookup. Don't cache active writes in the filesystem's timestamp tick.
        using Stamp = std::array<uint64_t, 7>;
        Stamp stamp{};
#ifdef _WIN32
        BY_HANDLE_FILE_INFORMATION info{};
        if (cache_on && GetFileInformationByHandle(h, &info)) {
            FILETIME now{};
            GetSystemTimeAsFileTime(&now);
            const auto ticks = [](FILETIME t) { return ((uint64_t)t.dwHighDateTime << 32) | t.dwLowDateTime; };
            const uint64_t written = ticks(info.ftLastWriteTime);
            cache_on = ticks(now) > written && ticks(now) - written > 20000000;
            stamp = {size_, info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow, written};
        } else cache_on = false;
#else
        cache_on = cache_on && std::difftime(std::time(nullptr), st.st_ctime) > 2;
        stamp = {size_, (uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_mtime, (uint64_t)st.st_ctime};
#if defined(__linux__)
        stamp[5] = (uint64_t)st.st_mtim.tv_nsec;
        stamp[6] = (uint64_t)st.st_ctim.tv_nsec;
#endif
#endif
        struct Entry {
            Stamp stamp;
            std::shared_ptr<const Header> header;
        };
        static std::mutex cache_mu;
        static std::unordered_map<std::string, Entry> cache;
        if (cache_on) {
            std::lock_guard<std::mutex> lk(cache_mu);
            const auto it = cache.find(path_);
            if (it != cache.end() && it->second.stamp == stamp) header_ = it->second.header;
        }
#ifndef _WIN32
        deferred_ = header_ && mapping == Mapping::OnPayload;
        if (!deferred_) map_payload();
#endif
        if (header_) return;
        auto hnew = std::make_shared<Header>();
        parse(*hnew);
        header_ = std::move(hnew);
        if (cache_on) {
            constexpr size_t kMaxHeaderCacheEntries = 64;
            std::lock_guard<std::mutex> lk(cache_mu);
            if (cache.size() < kMaxHeaderCacheEntries) {
                // The common non-full path needs only one hash lookup.
                cache.insert_or_assign(path_,Entry{stamp,header_});
            } else {
                auto it=cache.find(path_);
                if (it!=cache.end()) it->second=Entry{stamp,header_};
                else {
                    cache.erase(cache.begin());
                    cache.emplace(path_,Entry{stamp,header_});
                }
            }
        }
    }
    void close() {
#ifdef _WIN32
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (map_) { CloseHandle((HANDLE)map_); map_ = nullptr; }
        if (file_) { CloseHandle((HANDLE)file_); file_ = nullptr; }
#else
        if (base_) { munmap((void*)base_, size_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }
    void parse(Header& h) const {
        if (size_ > (std::numeric_limits<size_t>::max)())
            throw std::runtime_error("GGUF: file exceeds addressable memory");
        Cursor c(base_, static_cast<size_t>(size_));
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        h.version = c.read<uint32_t>();
        if (h.version != 3)
            throw std::runtime_error("GGUF v" + std::to_string(h.version) + ", this reader handles v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        if (n_tensors > (1u << 24) || n_kv > (1u << 24))
            throw std::runtime_error("GGUF: implausible tensor or metadata count");

        // Every KV entry needs at least a string-length word, type and
        // one scalar byte. Avoid traversing nonsensical truncated counts.
        if (n_kv > (size_ - c.pos()) / 13)
            throw std::runtime_error("GGUF: impossible metadata count");

        size_t node_budget = (1u << 22);
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str(4096);
            MetaType t = (MetaType)c.read<uint32_t>();
            const auto [it, added] = h.meta.emplace(std::move(key), read_value(c, t, 0, &node_budget));
            if (!added) throw std::runtime_error("GGUF: duplicate metadata key '" + it->first + "' in " + path_);
        }
        // Even an empty-name, one-dimensional record needs a name length,
        // rank, extent, type and offset. Reject impossible counts before
        // reserving a tensor vector and hash table from a truncated header.
        constexpr uint64_t min_entry = 3 * sizeof(uint64_t) + 2 * sizeof(uint32_t);
        if (n_tensors > (size_ - c.pos()) / min_entry)
            throw std::runtime_error("GGUF: unexpected end of file in header");
        h.tensors.reserve((size_t)n_tensors);
        h.tensor_index.reserve((size_t)n_tensors);
        // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
        // duplicate would silently win by position.  Refuse the file at open instead, naming both.
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& t = h.tensors.emplace_back();
            t.name = c.str();
            if (!h.tensor_index.emplace(std::string_view(t.name), static_cast<size_t>(i)).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            const uint32_t nd = c.read<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
            t.type = c.read<uint32_t>();
            t.offset = c.read<uint64_t>();
        }
        uint64_t align = 32;
        if (auto it = h.meta.find("general.alignment"); it != h.meta.end()) {
            const MetaValue* a = &it->second;
            if (!meta_is_int_type(a->type))
                throw std::runtime_error("GGUF: general.alignment is not an integer");
            const bool signed_type = a->type == MetaType::I8 || a->type == MetaType::I16 ||
                                     a->type == MetaType::I32 || a->type == MetaType::I64;
            if (signed_type && static_cast<int64_t>(a->u) < 0)
                throw std::runtime_error("GGUF: invalid general.alignment " +
                                         std::to_string(static_cast<int64_t>(a->u)));
            // The wire specifies a positive uint32 multiple of eight. Keep the
            // old 1/2/4-byte inspection compatibility, but don't artificially
            // cap a valid alignment or use power-of-two rounding for other values.
            const bool legacy_small = a->u == 1 || a->u == 2 || a->u == 4;
            if (!a->u || a->u > UINT32_MAX || (!legacy_small && a->u % 8 != 0))
                throw std::runtime_error("GGUF: invalid general.alignment " + std::to_string(a->u) +
                                         " (expected a positive uint32 multiple of 8)");
            align = a->u;
        }
        h.alignment = align;
        if (c.pos() > (std::numeric_limits<uint64_t>::max)() - (align - 1))
            throw std::runtime_error("GGUF: data_start alignment overflow");
        h.data_start = (c.pos() + align - 1) / align * align;
        if (h.data_start > size_) {
            // A file with tensors needs its data section.  One without (a split model's metadata-only first
            // shard) may end at its header, before the aligned start - unsloth's UD-Q5_K_XL shard 1 ends 6 bytes
            // short, and llama.cpp's gguf-py reads it.  Nothing is read there; the clamp keeps
            // `file_size() - data_start()` (the payload checks downstream) at 0 instead of wrapping.
            if (n_tensors != 0) throw std::runtime_error("GGUF: data section starts past EOF");
            h.data_start = size_;
        }
    }

    std::string path_;
    mutable const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    std::shared_ptr<const Header> header_;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
    bool deferred_ = false;
    mutable std::once_flag map_once_;
#endif
};

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
inline uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !t.shape[0] || !block_geometry(t.type, be, bb)) return 0;
    return quant::fixed_block_wire_bytes(static_cast<uint32_t>(be), static_cast<uint32_t>(bb),
                                         t.elements(), t.shape[0]).value_or(0);
}

/// The family of the model whose metadata shard is `g` (Unknown when it has no or another architecture).
inline ModelFamily model_family(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    return (arch && arch->type == MetaType::STRING) ? model_family_from_arch(arch->s) : ModelFamily::Unknown;
}

// A successful split check, not a second cache. Weak header identities keep neither the directory
// nor the file mappings alive. Each header belongs to exactly one cache key (literal path + open-file
// stamp). A cold, changed, recently written or evicted shard therefore forces full validation.
class GgufSplitValidation {
    friend class GgufModel;
    std::vector<std::weak_ptr<const GgufFile::Header>> headers_;
};

// The shards of one model (strata::gguf_split_paths), opened together; tensors are looked up across all of them.
// From eddoursul/Strata 8029fa9, with the split-key validation of #255 (gopinath87607) made a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// qwen4exp keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, and output.weight, token_embd.weight and the PLE table live in shard 2.  So the architecture is checked
// on `meta()` and a tensor is read from the shard that holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family), a split model whose tensor directories do not add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).
class GgufModel {
    enum class Use { Full, Headers, NativePreflight, NativeWeights };
    GgufModel(const std::vector<std::string>& paths, Use use, const GgufSplitValidation* prior) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        shards_.reserve(paths.size());
        const auto mapping = use == Use::Full ? GgufFile::Mapping::Eager : GgufFile::Mapping::OnPayload;
        bool matched = prior && paths.size() > 1 && prior->headers_.size() == paths.size();
        for (const auto& p : paths) {
            auto shard = std::make_unique<GgufFile>(p, mapping);
            // Preserve --native error precedence: a known unsupported family wins over later shard errors.
            if (use == Use::NativePreflight && shards_.empty()) {
                const auto family = model_family(*shard);
                if (family != ModelFamily::Unknown && !model_family_runs(family))
                    throw std::runtime_error(model_family_not_supported(family));
            }
            if (matched) {
                const auto& expected = prior->headers_[shards_.size()];
                // Compare control blocks, not addresses that could be recycled after cache eviction.
                matched = !expected.owner_before(shard->header_) && !shard->header_.owner_before(expected);
            }
            if (!shard->tensors().empty())
                sole_tensor_shard_ = sole_tensor_shard_ == kNoTensorShard
                    ? shards_.size() : kMultipleTensorShards;
            shards_.push_back(std::move(shard));
        }
        if (matched) {
            reused_ = true;
            return;
        }
        validate_split();
        // Metadata-only split files are common. If only one directory owns
        // tensors, its validated local index is already complete. Avoid
        // constructing a third hash table and hashing every tensor again.
        if (sole_tensor_shard_ != kMultipleTensorShards) return;
        const auto duplicate = [&](const TensorInfo& t, size_t first, size_t second) {
            throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                     shards_[first]->path() + " and " + shards_[second]->path() + ")");
        };
        if (use != Use::Full && shards_.size() == 2) {
            // Native preflight and one-tensor loads have no use for a third
            // name index. In a two-shard file check exactly the second
            // directory's candidate names, in the existing error order.
            const auto& first = *shards_[0];
            if (!first.tensors().empty())
                for (const auto& t : shards_[1]->tensors())
                    if (first.find(t.name)) duplicate(t, 0, 1);
            return;
        }
        size_t total_tensors = 0;
        for (const auto& s : shards_) total_tensors += s->tensors().size();
        index_.reserve(total_tensors);
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second) duplicate(t, ins.first->second.first, i);
            }
    }
public:
    explicit GgufModel(const std::vector<std::string>& paths) : GgufModel(paths, Use::Full, nullptr) {}
    // Inspect all shard directories without faulting weight payloads or applying a backend family gate.
    static GgufModel headers(const std::vector<std::string>& paths) { return GgufModel(paths, Use::Headers, nullptr); }
    static GgufModel native_preflight(const std::vector<std::string>& paths) {
        return GgufModel(paths, Use::NativePreflight, nullptr);
    }
    static GgufModel native_weights(const std::vector<std::string>& paths, const GgufSplitValidation* prior) {
        return GgufModel(paths, Use::NativeWeights, prior);
    }
    GgufSplitValidation validation() const {
        GgufSplitValidation result;
        if (shards_.size() > 1) {
            result.headers_.reserve(shards_.size());
            for (const auto& shard : shards_) result.headers_.push_back(shard->header_);
        }
        return result;
    }
    bool reused_split_validation() const { return reused_; }
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(std::string_view name, size_t* shard = nullptr) const {
        if (sole_tensor_shard_ != kMultipleTensorShards) {
            if (sole_tensor_shard_ >= shards_.size()) return nullptr;
            const auto* t=shards_[sole_tensor_shard_]->find(name);
            if (t && shard) *shard=sole_tensor_shard_;
            return t;
        }
        if (index_.empty()) {
            // Validated narrow native loads, and warm
            // receipts resolve names in their existing shard directories.
            for (size_t i = 0; i < shards_.size(); ++i)
                if (const auto* t = shards_[i]->find(name)) {
                    if (shard) *shard = i;
                    return t;
                }
            return nullptr;
        }
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    /// Companion `<stem>.input_scale` lookup across split GGUF shards for calibrated NVFP4 tensors.
    const TensorInfo* find_input_scale_for(const std::string& weight_name, size_t* shard = nullptr) const {
        return gguf_find_input_scale(weight_name,[this,shard](std::string_view key){return find(key,shard);});
    }
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const {
        if (s >= shards_.size()) return false;
        const GgufFile& g = *shards_[s];
        const uint64_t bytes = tensor_wire_payload_bytes(t);
        return t.offset%g.alignment()==0 && g.payload_range_in_bounds(t.offset,bytes);
    }

private:
    void validate_split() const {
        const size_t n = shards_.size();
        // A non-integer field has u == 0, indistinguishable from shard 0 unless
        // the wire type is checked. Validate optional fields on singletons too.
        const auto field = [](const GgufFile& file, const char* key) {
            const auto* value = file.get(key);
            if (value && !meta_is_int_type(value->type))
                throw std::runtime_error("GGUF: " + file.path() + " has non-integer " + key);
            return value;
        };
        const MetaValue* total = field(*shards_[0], "split.tensors.count");
        if (n == 1) {
            const auto* count0 = field(*shards_[0], "split.count");
            const auto* no = field(*shards_[0], "split.no");
            if (count0 && count0->u > 1)
                throw std::runtime_error("GGUF: " + shards_[0]->path() + " is part of a split model of " + std::to_string(count0->u) + " shards" +
                                         ", but it was opened as a whole model");
            if ((count0 && count0->u != 1) || (no && no->u != 0) ||
                !artifact::split_full_set_tensors_ok(total ? total->u : 0, total != nullptr, shards_[0]->tensors().size(), true))
                throw std::runtime_error("GGUF: inconsistent split metadata on " + shards_[0]->path());
            return;
        }
        const auto* arch = shards_[0]->get("general.architecture");
        if (!arch || arch->type != MetaType::STRING || arch->s.empty())
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        uint64_t tensors = 0;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const auto* repeated = g.get("general.architecture");
            if (repeated && (repeated->type != MetaType::STRING || repeated->s != arch->s))
                throw std::runtime_error("GGUF: conflicting shard architecture on " + g.path());
            const MetaValue* count = field(g, "split.count");
            const MetaValue* no = field(g, "split.no");
            const MetaValue* tc = field(g, "split.tensors.count");
            if (!count || !no || count->u != n || no->u != i ||
                !strata::artifact::split_tensors_count_ok(total ? total->u : 0, total != nullptr,
                                                          tc != nullptr, tc ? tc->u : 0))
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                         " of " + std::to_string(n) + " of this model (split.count / split.no / "
                                         "split.tensors.count)");
            tensors += g.tensors().size();
        }
        if (!artifact::split_full_set_tensors_ok(total ? total->u : 0, total != nullptr, tensors, true))
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
    }

    bool reused_ = false;
    std::vector<std::unique_ptr<GgufFile>> shards_;
    // Built from the ordered shard owners above; the views cannot outlive the owned (not mapped) names.
    static constexpr size_t kNoTensorShard=(std::numeric_limits<size_t>::max)();
    static constexpr size_t kMultipleTensorShards=kNoTensorShard-1;
    size_t sole_tensor_shard_=kNoTensorShard;
    std::unordered_map<std::string_view, std::pair<size_t, const TensorInfo*>> index_;
};

/// Reads a `qwen35moe` attention head-count key (`attention.head_count_kv`, `attention.head_count`) that may be stored
/// either as a positive integer scalar OR as a per-layer integer array of length `block_count` (Ollama / llama.cpp
/// convention for hybrid GDN + full-attention checkpoints, e.g. `[0, 0, 0, 2] x 10`, or a uniform array `[2, ...]`).
/// Validates length == `block_count`, checks that every trunk full-attention layer (`l % interval == interval - 1`) has
/// a positive entry, requires all non-zero entries to agree, and never blindly reads entry 0.
/// Returns "" on success (writing `out`), or a precise error message.
inline std::string read_qwen35moe_layer_int(const GgufFile& g, const char* key, int64_t block_count,
                                            int64_t n_mtp_layers, int64_t full_attn_interval, int64_t& out) {
    const MetaValue* v = g.get(key);
    if (!v) return std::string("missing ") + key;
    if (v->is_num()) {
        if (!meta_is_int_type(v->type)) return std::string(key) + " is not an integer";
        const int64_t val = (int64_t) v->u;
        if (val <= 0) return std::string(key) + " must be positive";
        out = val;
        return {};
    }
    if (v->type != MetaType::ARRAY) return std::string(key) + " is not a number or per-layer array";
    if (!meta_is_int_type(v->elem)) return std::string(key) + " array elements must be integers";
    if (block_count <= 0 || v->count != (uint64_t) block_count) {
        return std::string(key) + " array length is " + std::to_string(v->count) + ", expected " +
               std::to_string(block_count) + " (qwen35moe.block_count)";
    }
    const int64_t n_trunk = block_count - n_mtp_layers;
    int64_t common = 0;
    std::string error;
    const bool ok = g.visit_integer_array(key, [&](size_t index, uint64_t raw) {
        const int64_t l = static_cast<int64_t>(index);
        const int64_t val = static_cast<int64_t>(raw);
        if (val < 0)
            error = std::string(key) + "[" + std::to_string(l) + "] = " + std::to_string(val) + " must be non-negative";
        else if (val == 0 && l < n_trunk && full_attn_interval >= 2 && l % full_attn_interval == full_attn_interval - 1)
            error = std::string(key) + "[" + std::to_string(l) + "] is 0 on a full-attention layer";
        else if (val > 0) {
            if (common == 0) common = val;
            else if (val != common)
                error = std::string(key) + "[" + std::to_string(l) + "] = " + std::to_string(val) +
                        " disagrees with full-attention value " + std::to_string(common);
        }
        return error.empty();
    });
    if (!ok) return !error.empty() ? error : std::string(key) + " has an invalid array extent";
    if (common <= 0) return std::string(key) + " has no positive full-attention entry";
    out = common;
    return {};
}

/// Qwen3.6-35B-A3B's guard: every key the geometry is read from must be present (core::geometry_from_gguf),
/// and the few that the layer pattern depends on must have the values the model has.
/// Accepts `qwen35moe.attention.head_count_kv` (and `attention.head_count`) as either a scalar or a per-layer array
/// of length `block_count` (#6522), tolerates `qwen35moe.feed_forward_length == 0` for MoE-only checkpoints, and treats
/// `qwen35moe.nextn_predict_layers` as optional (defaulting to 0 when absent).
inline std::string read_geometry_qwen35moe(const GgufFile& g, core::ModelGeometry& out) {
    static const char* const scalar_keys[] = {
        "qwen35moe.block_count", "qwen35moe.embedding_length",
        "qwen35moe.attention.key_length", "qwen35moe.attention.value_length",
        "qwen35moe.expert_count", "qwen35moe.expert_used_count", "qwen35moe.expert_feed_forward_length",
        "qwen35moe.expert_shared_feed_forward_length", "qwen35moe.ssm.conv_kernel", "qwen35moe.ssm.state_size",
        "qwen35moe.ssm.group_count", "qwen35moe.ssm.time_step_rank", "qwen35moe.ssm.inner_size",
        "qwen35moe.full_attention_interval",
    };
    for (const char* k : scalar_keys) {
        const MetaValue* v = g.get(k);
        if (!v) return std::string("missing ") + k;
        if (!meta_is_int_type(v->type)) return std::string(k) + " is not an integer";
        if (!v->u || v->u > INT64_MAX) return std::string(k) + " must be positive and fit int64";
    }
    const MetaValue* nl = g.get("qwen35moe.block_count");
    const int64_t block_count = (int64_t) nl->u;
    if (block_count <= 0) return "qwen35moe.block_count must be positive";
    int64_t n_mtp = 0;
    if (const MetaValue* mtp = g.get("qwen35moe.nextn_predict_layers")) {
        if (!meta_is_int_type(mtp->type)) return "qwen35moe.nextn_predict_layers is not an integer";
        if (mtp->u >= nl->u) return "qwen35moe.nextn_predict_layers is not smaller than qwen35moe.block_count";
        n_mtp = (int64_t) mtp->u;
    }
    const int64_t interval = (int64_t) g.get("qwen35moe.full_attention_interval")->u;
    if (interval < 2)
        return "qwen35moe.full_attention_interval must be at least 2 (the GDN / attention pattern)";
    // attention.head_count and attention.head_count_kv may be scalars or per-layer arrays of length block_count (#6522)
    int64_t hc = 0, hkv = 0;
    std::string err = read_qwen35moe_layer_int(g, "qwen35moe.attention.head_count", block_count, n_mtp, interval, hc);
    if (!err.empty()) return err;
    err = read_qwen35moe_layer_int(g, "qwen35moe.attention.head_count_kv", block_count, n_mtp, interval, hkv);
    if (!err.empty()) return err;
    // Resolve once for both the inspector and runtime. Every scalar below
    // is a checked positive integer; reject inconsistent shapes before products.
    auto dim = [&](const char* key) { return int64_t(g.get(key)->u); };
    core::ModelGeometry m{};
    m.family = ModelFamily::Qwen35Moe;
    m.n_layers = block_count - n_mtp;
    m.n_mtp_layers = n_mtp;
    m.qsa_interval = interval;
    m.n_embd = dim("qwen35moe.embedding_length");
    m.n_head = hc;
    m.n_head_kv = hkv;
    m.head_dim = dim("qwen35moe.attention.key_length");
    m.n_expert = dim("qwen35moe.expert_count");
    m.n_expert_used = dim("qwen35moe.expert_used_count");
    m.n_ff = dim("qwen35moe.expert_feed_forward_length");
    m.n_ff_shexp = dim("qwen35moe.expert_shared_feed_forward_length");
    m.ssm_d_conv = dim("qwen35moe.ssm.conv_kernel");
    m.ssm_state_size = dim("qwen35moe.ssm.state_size");
    m.ssm_k_heads = dim("qwen35moe.ssm.group_count");
    m.ssm_v_heads = dim("qwen35moe.ssm.time_step_rank");
    m.ssm_value_dim = dim("qwen35moe.ssm.inner_size");
    m.hc = m.hc_lr = m.idx_q_heads = m.idx_key_dim = 0;
    if (m.n_layers % interval) return "qwen35moe: trunk layer count is not a multiple of full_attention_interval";
    if (hc % hkv) return "qwen35moe: attention.head_count is not a multiple of attention.head_count_kv";
    if (dim("qwen35moe.attention.value_length") != m.head_dim)
        return "qwen35moe: attention.key_length != attention.value_length";
    if (m.n_expert_used > m.n_expert) return "qwen35moe.expert_used_count exceeds expert_count";
    if (m.ssm_v_heads % m.ssm_k_heads) return "qwen35moe.ssm.time_step_rank is not a multiple of ssm.group_count";
    if (m.ssm_value_dim % m.ssm_state_size || m.ssm_value_dim / m.ssm_state_size != m.ssm_v_heads)
        return "qwen35moe.ssm.inner_size != ssm.state_size * ssm.time_step_rank";
    if (m.ssm_k_heads > (INT64_MAX - m.ssm_value_dim) / 2 / m.ssm_state_size)
        return "qwen35moe: ssm_conv_channels overflows int64";
    m.ssm_conv_channels = 2 * m.ssm_state_size * m.ssm_k_heads + m.ssm_value_dim;
    if (const auto* tokens = g.get("tokenizer.ggml.tokens")) {
        if (tokens->type != MetaType::ARRAY || tokens->elem != MetaType::STRING || !tokens->count)
            return "tokenizer.ggml.tokens is not a list of tokens";
        m.n_vocab = int64_t(tokens->count);
    }
    // MoE-only checkpoints may carry feed_forward_length = 0.
    out = m;
    return {};
}

inline std::string check_architecture_qwen35moe(const GgufFile& g) {
    core::ModelGeometry ignored;
    return read_geometry_qwen35moe(g, ignored);
}

// ---- the model's geometry from its metadata, and the architecture guard (P1.S2).  The engine runs ONE
// architecture, qwen4exp.  Its dimensions are read from the file (llama.cpp's key names under the arch prefix)
// and then checked against the shape the kernels are compiled for (core/geometry.hpp), so a file of another
// shape is refused with the key that differs rather than silently mis-run.

/// Fills `g` from the metadata shard `f`.  Returns "" or the first problem.  Another architecture is refused by
/// name first: its keys carry another prefix, and "missing qwen4exp.block_count" would hide what is wrong.  The six
/// keys every qwen4exp file has carried since the first guard are required; any other key the file does not carry
/// keeps the compiled value.  The keys that describe one thing twice (the interval and `compress_ratios`, the key
/// and value head widths, the routed and shared expert widths) must agree.
inline std::string read_geometry(const GgufFile& f, core::ModelGeometry& g) {
    g = core::kCompiledGeometry;
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->type != MetaType::STRING) return "general.architecture is not a string";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    const std::string p = "qwen4exp.";
    std::string err;
    // an integer key into `out`: present and positive, or absent and not `required`
    auto read_int = [&](const char* key, int64_t& out, bool required) {
        const MetaValue* v = f.get(p + key);
        if (!v) {
            if (required) err = "missing " + p + key;
            return !required;
        }
        if (!meta_is_int_type(v->type)) {
            err = p + key + " is not an integer";
            return false;
        }
        if ((int64_t) v->u <= 0) {
            err = p + key + " = " + std::to_string((int64_t) v->u) + ", it must be positive";
            return false;
        }
        out = (int64_t) v->u;
        return true;
    };
    struct Key {
        const char* key;
        int64_t core::ModelGeometry::*field;
        bool required;
    };
    const Key keys[] = {
        {"block_count", &core::ModelGeometry::n_layers, true},
        {"embedding_length", &core::ModelGeometry::n_embd, true},
        {"expert_count", &core::ModelGeometry::n_expert, true},
        {"expert_used_count", &core::ModelGeometry::n_expert_used, true},
        {"attention.head_count", &core::ModelGeometry::n_head, true},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv, true},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval, false},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size, false},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads, false},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads, false},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv, false},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim, false},
        {"attention.key_length", &core::ModelGeometry::head_dim, false},
        {"rope.dimension_count", &core::ModelGeometry::n_rot, false},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads, false},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim, false},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k, false},
        {"hyper_connection.count", &core::ModelGeometry::hc, false},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr, false},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff, false},
    };
    for (const Key& k : keys)
        if (!read_int(k.key, g.*k.field, k.required)) return err;

    // An in-file MTP tail is not a trunk layer.  `qwen4exp` files may carry nextn_predict_layers (Qwen4-35B-A3B:
    // block_count 41 = 40 trunk + blk.40), as qwen35moe already does; the kernels and the layer split are the
    // trunk's.  Read it here so block_count, compress_ratios and the compiled shape are compared on the trunk.
    int64_t n_mtp = 0;
    if (const MetaValue* v = f.get(p + "nextn_predict_layers")) {
        if (!meta_is_int_type(v->type))
            return p + "nextn_predict_layers is not an integer";
        n_mtp = (int64_t) v->u;
        if (n_mtp < 0) return p + "nextn_predict_layers = " + std::to_string(n_mtp) + ", it cannot be negative";
    }
    if (n_mtp >= g.n_layers)
        return p + "nextn_predict_layers = " + std::to_string(n_mtp) + " leaves no trunk in block_count = " +
               std::to_string(g.n_layers);
    g.n_mtp_layers = n_mtp;
    g.n_layers -= n_mtp;

    int64_t value_length = g.head_dim, ff_shexp = g.n_ff;
    if (!read_int("attention.value_length", value_length, false) ||
        !read_int("expert_shared_feed_forward_length", ff_shexp, false))
        return err;
    if (value_length != g.head_dim)
        return p + "attention.value_length = " + std::to_string(value_length) + " and attention.key_length = " +
               std::to_string(g.head_dim) + ": the attention kernels use one head width for both";
    if (ff_shexp != g.n_ff)
        return p + "expert_shared_feed_forward_length = " + std::to_string(ff_shexp) +
               " and expert_feed_forward_length = " + std::to_string(g.n_ff) +
               ": the shared expert is read with the routed experts' width";
    g.n_ff_shexp = ff_shexp;
    if (const MetaValue* v = f.get(p + "attention.layer_norm_rms_epsilon")) {
        if (!v->is_num() || !std::isfinite(v->num()) || !(v->num() > 0)) return p + "attention.layer_norm_rms_epsilon must be a positive number";
        g.rms_eps = v->num();
    }
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens")) {
        if (v->type != MetaType::ARRAY || v->elem != MetaType::STRING || v->count == 0) return "tokenizer.ggml.tokens is not a list of tokens";
        g.n_vocab = (int64_t) v->count;
    }

    if (g.n_head % g.n_head_kv != 0)
        return p + "attention.head_count = " + std::to_string(g.n_head) + " is not a multiple of head_count_kv = " +
               std::to_string(g.n_head_kv);
    // GDN's value heads are as wide as its key heads (the state is square)
    if (g.ssm_v_heads > 0 && g.ssm_state_size > (std::numeric_limits<int64_t>::max)() / g.ssm_v_heads)
        return p + "ssm.state_size x ssm.time_step_rank overflows int64";
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads)
        return p + "ssm.inner_size = " + std::to_string(g.ssm_value_dim) + ", but ssm.state_size x ssm.time_step_rank = " +
               std::to_string(g.ssm_state_size * g.ssm_v_heads) + ": the GDN kernels take square heads";
    if (g.ssm_k_heads > (std::numeric_limits<int64_t>::max)() / 2 || (g.ssm_k_heads > 0 && g.ssm_state_size > ((std::numeric_limits<int64_t>::max)() - g.ssm_value_dim) / (2 * g.ssm_k_heads)))
        return p + "ssm_conv_channels overflows int64";
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (g.n_expert_used > g.n_expert || g.n_expert_used > 64)
        return p + "expert_used_count = " + std::to_string(g.n_expert_used) + ", the router takes 1.." +
               std::to_string(std::min<int64_t>(g.n_expert, 64)) + " of " + std::to_string(g.n_expert) + " experts";
    if (g.n_rot > g.head_dim || g.n_rot > g.idx_key_dim || g.n_rot % 2)
        return p + "rope.dimension_count = " + std::to_string(g.n_rot) + " is not an even slice of the head widths";

    // The layer split, twice over: the interval, and a ratio per layer that is non-zero (the indexer's pooling
    // block) exactly on the full-attention layers.
    if (const MetaValue* v = f.get(p + "attention.compress_ratios")) {
        // One entry per trunk layer; a file with an in-file MTP tail may list the tail too (Qwen4-35B-A3B lists 41
        // for 40 trunk layers).  Only the trunk entries are checked - the tail is not a trunk layer.
        const uint64_t listed = (uint64_t) g.n_layers + (uint64_t) g.n_mtp_layers;
        if (v->type != MetaType::ARRAY || (v->count != (uint64_t) g.n_layers && v->count != listed))
            return p + "attention.compress_ratios must list one entry for each of the " + std::to_string(g.n_layers) +
                   " layers (or the " + std::to_string(listed) + " blocks with an in-file MTP tail)";
        if (!meta_is_int_type(v->elem)) return p + "attention.compress_ratios must contain integers";
        // A list of zeros only is a converter's placeholder, not a layer split (#2396: orcarouter's
        // Qwen3.8-Flash-Next-Uncensored GGUFs carry 48 zeros; 0.1.43 never read the key): it is treated as absent
        // and the compiled pooling block is used.  A list with any non-zero entry is checked in full below.
        bool given = false;
        int64_t block = 0, bad_layer = -1, bad_ratio = 0, previous_block = 0;
        const bool scanned=f.visit_integer_array(p+"attention.compress_ratios",[&](size_t index,uint64_t raw) {
            const int64_t l=static_cast<int64_t>(index),r=static_cast<int64_t>(raw);
            given = given || r!=0;
            if (bad_layer<0 && ((r!=0)!=core::is_qsa_layer(g,l) || r<0 || (block && r && r!=block))) {
                bad_layer=l; bad_ratio=r; previous_block=block;
            }
            if (r) block=r;
            // An all-zero placeholder is legal. A nonzero element after
            // an early mismatch makes that exact first mismatch definitive.
            return bad_layer<0 || !given;
        },static_cast<uint64_t>(g.n_layers));
        if (given && bad_layer>=0)
            return p + "attention.compress_ratios[" + std::to_string(bad_layer) + "] = " + std::to_string(bad_ratio) +
                   ", but full_attention_interval = " + std::to_string(g.qsa_interval) + " makes layer " +
                   std::to_string(bad_layer) + (core::is_qsa_layer(g,bad_layer) ? " full attention" : " linear attention") +
                   (previous_block && bad_ratio ? " (and the other full-attention layers pool " + std::to_string(previous_block) + ")" : "");
        if (!scanned) return p + "attention.compress_ratios has an invalid array extent";
        if (!given) {
            static std::atomic<bool> said{false};   // the guard runs several times in one process: one line
            if (!said.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: %sattention.compress_ratios is all zeros (a converter's placeholder): "
                                     "using the compiled pooling block of %lld cells (#2396)\n",
                             p.c_str(), (long long) g.idx_block);
            }
            return {};
        }
        if (block) g.idx_block = block;
    }
    return {};
}

/// Returns "" when the compiled kernels can run `g`, else the first metadata key whose value they are not
/// compiled for.  Only the expert count and the experts per token are free (the router and the expert paths
/// take them at run time); the vocabulary is free because the head and the embedding take their tensors' shapes.
inline std::string geometry_unsupported(const core::ModelGeometry& g) {
    const core::ModelGeometry& c = core::kCompiledGeometry;
    struct Pin {
        const char* key;
        int64_t core::ModelGeometry::*field;
    };
    const Pin pins[] = {
        {"block_count", &core::ModelGeometry::n_layers},
        {"embedding_length", &core::ModelGeometry::n_embd},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim},
        {"attention.head_count", &core::ModelGeometry::n_head},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv},
        {"attention.key_length", &core::ModelGeometry::head_dim},
        {"rope.dimension_count", &core::ModelGeometry::n_rot},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim},
        {"attention.compress_ratios", &core::ModelGeometry::idx_block},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k},
        {"hyper_connection.count", &core::ModelGeometry::hc},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff},
    };
    for (const Pin& pin : pins)
        if (g.*pin.field != c.*pin.field)
            return std::string("qwen4exp.") + pin.key + " = " + std::to_string(g.*pin.field) +
                   ", the kernels are compiled for " + std::to_string(c.*pin.field);
    // one constant in the norm kernels; the files carry it as an f32, so compare at f32 precision
    if (!(std::abs(g.rms_eps - c.rms_eps) <= 1e-6 * c.rms_eps)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "qwen4exp.attention.layer_norm_rms_epsilon = %g, the kernels are compiled for %g",
                      g.rms_eps, c.rms_eps);
        return buf;
    }
    return {};
}

/// The architecture guard: "" when the engine can read the model whose metadata shard is `f`.  Qwen3.8-Flash-Next
/// (qwen4exp) is read and checked against the shape the kernels are compiled for; Qwen3.6-35B-A3B (qwen35moe) must
/// carry every key its geometry is read from (core::geometry_from_gguf).

/// Reads PLaMo 3 (`plamo3`) geometry from GGUF metadata (0.8B / 2B / 8B / 31B Translate & Base).
inline std::string read_geometry_plamo3(const GgufFile& f, core::ModelGeometry& g) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "plamo3")
        return "expected general.architecture = plamo3";
    auto req_i64 = [&](const char* key, int64_t& dst) -> std::string {
        const MetaValue* v = f.get(key);
        if (!v) return std::string("missing ") + key;
        if (!meta_is_int_type(v->type) || v->u == 0 || v->u > INT64_MAX)
            return std::string("invalid positive integer ") + key;
        const int64_t val = static_cast<int64_t>(v->u);
        dst = val;
        return {};
    };
    g = core::ModelGeometry{};
    g.family = ModelFamily::Plamo3;
    g.hc = 0;
    g.hc_lr = 0;
    g.idx_q_heads = 0;
    g.idx_key_dim = 0;
    g.n_expert = 0;
    g.n_expert_used = 0;
    g.n_ff = 0;
    g.n_ff_shexp = 0;
    g.has_post_norm = true;

    std::string err;
    if (!(err = req_i64("plamo3.block_count", g.n_layers)).empty()) return err;
    if (!(err = req_i64("plamo3.embedding_length", g.n_embd)).empty()) return err;
    if (!(err = req_i64("plamo3.feed_forward_length", g.n_ff_dense)).empty()) return err;
    if (!(err = req_i64("plamo3.attention.head_count", g.n_head)).empty()) return err;
    if (!(err = req_i64("plamo3.attention.head_count_kv", g.n_head_kv)).empty()) return err;
    if (g.n_head % g.n_head_kv != 0)
        return "plamo3.attention.head_count must be a multiple of head_count_kv";

    if (f.get("plamo3.attention.key_length")) {
        if (!(err = req_i64("plamo3.attention.key_length", g.head_dim)).empty()) return err;
    } else {
        g.head_dim = 128;
    }
    if (g.n_head_kv > INT64_MAX / 2 || g.n_head > INT64_MAX - g.n_head_kv * 2 ||
        g.n_head + g.n_head_kv * 2 > INT64_MAX / g.head_dim || g.n_ff_dense > INT64_MAX / 2)
        return "plamo3 QKV or packed FFN output width overflows";

    if (f.get("plamo3.rope.dimension_count")) {
        if (!(err = req_i64("plamo3.rope.dimension_count",g.n_rot)).empty()) return err;
    } else {
        g.n_rot = g.head_dim;
    }
    if (const MetaValue* v = f.get("plamo3.attention.layer_norm_rms_epsilon")) {
        g.rms_eps = v->num();
    } else {
        g.rms_eps = 1e-6;
    }
    if (const MetaValue* v = f.get("plamo3.attention.sliding_window")) {
        if (!meta_is_int_type(v->type) || v->u > INT64_MAX) return "invalid plamo3 sliding-window length";
        g.sliding_window = static_cast<int64_t>(v->u);
    } else {
        g.sliding_window = 0; // upstream: absent n_swa selects dense attention
    }
    if (const MetaValue* v = f.get("plamo3.attention.sliding_window_pattern")) {
        if (v->type == MetaType::ARRAY) {
            if (v->count != uint64_t(g.n_layers) || (v->elem != MetaType::BOOL && !meta_is_int_type(v->elem)))
                return "plamo3 sliding-window pattern must describe one bit per layer";
            g.swa_pattern = -1; // actual bits owned by the adapter, not a fictitious period
        } else {
            if (!meta_is_int_type(v->type) || v->u > INT64_MAX) return "invalid plamo3 sliding-window period";
            g.swa_pattern = static_cast<int64_t>(v->u);
        }
    } else {
        g.swa_pattern = 8;
    }
    g.qsa_interval = 0; // no GDN / QSA alternation
    if (const MetaValue* v = f.get("plamo3.rope.freq_base")) {
        g.rope_freq_base = v->num();
    } else {
        g.rope_freq_base = 1000000.0;
    }
    if (const MetaValue* v = f.get("plamo3.rope.freq_base_swa")) {
        g.rope_freq_base_swa = v->num();
    } else {
        g.rope_freq_base_swa = 10000.0;
    }
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens")) {
        if (v->type != MetaType::ARRAY || v->elem != MetaType::STRING || v->count == 0)
            return "tokenizer.ggml.tokens is not a list of tokens";
        g.n_vocab = static_cast<int64_t>(v->count);
    } else if (f.get("plamo3.vocab_size")) {
        if (!(err = req_i64("plamo3.vocab_size",g.n_vocab)).empty()) return err;
    } else {
        g.n_vocab = 107520;
    }
    if (g.n_vocab <= 0) return "invalid plamo3 vocab_size";
    g.tied_embeddings = (f.find("output.weight") == nullptr);
    return {};
}

inline std::string check_architecture_plamo3(const GgufFile& f) {
    core::ModelGeometry g;
    return read_geometry_plamo3(f, g);
}

inline std::string check_architecture(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->type != MetaType::STRING) return "general.architecture is not a string";
    const ModelFamily family = model_family_from_arch(arch->s);
    if (family == ModelFamily::Qwen35Moe) return check_architecture_qwen35moe(f);
    if (family == ModelFamily::Plamo3) return check_architecture_plamo3(f);
    core::ModelGeometry g;   // anything else is refused by name by read_geometry
    std::string err = read_geometry(f, g);
    if (err.empty()) err = geometry_unsupported(g);
    return err;
}

/// The engine's guard: `check_architecture`, then a family this engine has a path for.  A recognised family
/// it does not run yet (Qwen3.6 on SYCL) is refused with a message that says so.
inline std::string check_engine_architecture(const GgufFile& g) {
    std::string err = check_architecture(g);
    if (!err.empty()) return err;
    return model_family_not_supported(model_family(g));
}

} // namespace strata
