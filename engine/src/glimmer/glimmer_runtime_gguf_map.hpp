#pragma once
// Host-only directory for the legacy HIP runtime. Reusable from tests
// without linking GPU libraries.
#include "strata/quant/gguf_wire_layout.hpp"
#include "strata/common/gguf_wire.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <optional>
#include <cstdlib>
#include <string_view>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace strata::glimmer::e2e {
struct GgufTensorEntry {
  std::string name;
  uint32_t n_dims = 0;
  uint64_t dims[4] = {};
  uint32_t qtype = 0;
  uint64_t offset = 0;
  uint64_t n_bytes = 0;
};

struct GgufParsedFile {
  void* mmap_base = nullptr;
  size_t file_size = 0;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufTensorEntry> tensors;
  std::unordered_map<std::string, float> kv_f32;
  std::unordered_map<std::string, uint64_t> kv_u64;
  std::unordered_map<std::string, std::string> kv_str;
  std::unordered_map<std::string, std::vector<int32_t>> kv_i32_arr;

  ~GgufParsedFile() { close(); }
  GgufParsedFile() = default;
  GgufParsedFile(const GgufParsedFile&) = delete;
  GgufParsedFile& operator=(const GgufParsedFile&) = delete;

  void close() {
    if (mmap_base && mmap_base != MAP_FAILED) {
      munmap(mmap_base, file_size);
    }
    mmap_base = nullptr;
    file_size = 0;
    data_offset=0;
    tensors.clear();
    kv_f32.clear();kv_u64.clear();kv_str.clear();kv_i32_arr.clear();
  }

  static bool tensor_nbytes_checked(uint32_t qtype,uint64_t n_elem,uint64_t row_width,uint64_t& out) {
    const auto* wire=strata::quant::gguf_wire_layout(qtype);
    if(!wire||!n_elem||!row_width)return false;
    const auto bytes=strata::quant::fixed_block_wire_bytes(wire->elements,wire->bytes,n_elem,row_width);
    if(!bytes)return false;
    out=*bytes;return true;
  }

  bool open(const std::string& path, std::string& err) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open: " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24 || static_cast<uint64_t>(st.st_size)>std::numeric_limits<size_t>::max()) {
      ::close(fd);
      err = "cannot stat regular file: " + path;
      return false;
    }
    file_size = static_cast<size_t>(st.st_size);
    mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mmap_base == MAP_FAILED) {
      mmap_base = nullptr;
      err = "mmap failed: " + path;
      return false;
    }

    bool parsed=false;
    struct ResetOnFailure {
      GgufParsedFile& file;bool& ok;
      ~ResetOnFailure(){if(!ok)file.close();}
    } reset{*this,parsed};
    const auto* base = static_cast<const uint8_t*>(mmap_base);
    size_t pos = 0;
    // Wave s11p38: overflow-safe bounds checks in GGUF parser.
    auto rd = [&](void* dst, size_t n) -> bool {
      if (n > file_size - pos) return false;
      std::memcpy(dst, base + pos, n);
      pos += n;
      return true;
    };
    auto rd_u32 = [&](uint32_t& v) { return rd(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return rd(&v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
      uint64_t len = 0;
      if (!rd_u64(len) || len > static_cast<uint64_t>(file_size - pos)) return false;
      s.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
      return true;
    };
    auto skip_val = [&](uint32_t t, const std::string* key) -> bool {
      switch (t) {
        case 0: { uint8_t v; if (!rd(&v, 1)) return false; if (key) kv_u64[*key] = v; return true; }
        case 1: { int8_t v; if (!rd(&v, 1)) return false; return true; }
        case 2: { uint16_t v; if (!rd(&v, 2)) return false; if (key) kv_u64[*key] = v; return true; }
        case 3: { int16_t v; if (!rd(&v, 2)) return false; return true; }
        case 4: { uint32_t v; if (!rd(&v, 4)) return false; if (key) kv_u64[*key] = v; return true; }
        case 5: { int32_t v; if (!rd(&v, 4)) return false; if (key) kv_u64[*key] = static_cast<uint64_t>(v); return true; }
        case 6: { float v; if (!rd(&v, 4)) return false; if (key) kv_f32[*key] = v; return true; }
        case 7: { uint8_t v; if (!rd(&v, 1)) return false; if (key) kv_u64[*key] = v; return true; }
        case 8: {
          uint64_t len=0;
          if(!rd_u64(len)||len>file_size-pos)return false;
          // Retain short metadata as before; the only consumed string is
          // tokenizer.ggml.pre. Don't allocate an unused chat template.
          if(key && len<256)
            kv_str.emplace(*key,std::string(reinterpret_cast<const char*>(base+pos),static_cast<size_t>(len)));
          pos+=static_cast<size_t>(len);return true;
        }
        case 9: {
          uint32_t et = 0; uint64_t cnt = 0;
          if (!rd_u32(et) || !rd_u64(cnt)) return false;
          static constexpr size_t kSz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
          if (et < 13 && kSz[et] > 0) {
            if (cnt > static_cast<uint64_t>((file_size - pos) / kSz[et])) return false;
            const size_t bytes = static_cast<size_t>(cnt) * kSz[et];
            if (key && *key=="dflash.target_layers") {
              // The concrete runner's context tap array has exactly 5
              // entries. Reject inconsistent tap metadata rather than using
              // the default tap list for a different graph.
              if((et!=4&&et!=5)||cnt!=5)return false;
              std::vector<int32_t> vals(static_cast<size_t>(cnt));
              std::memcpy(vals.data(), base + pos, bytes);
              kv_i32_arr[*key] = std::move(vals);
            }
            pos += bytes;
            return true;
          }
          if (et == 8) {
            if(key&&*key=="dflash.target_layers")return false;
            for (uint64_t i = 0; i < cnt; ++i) {
              uint64_t sl = 0;
              if (!rd_u64(sl) || sl > static_cast<uint64_t>(file_size - pos)) return false;
              pos += static_cast<size_t>(sl);
            }
            return true;
          }
          return false;
        }
        case 10: { uint64_t v; if (!rd(&v, 8)) return false; if (key) kv_u64[*key] = v; return true; }
        case 11: { int64_t v; if (!rd(&v, 8)) return false; return true; }
        case 12: { double v; if (!rd(&v, 8)) return false; if (key) kv_f32[*key] = static_cast<float>(v); return true; }
        default: return false;
      }
    };

    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd_u32(ver) || (ver!=2 && ver!=3) || !rd_u64(n_tensors) || !rd_u64(n_kv)) {
      err = "invalid GGUF header";
      return false;
    }
    uint64_t alignment=32;
    std::unordered_set<std::string> keys;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string k;
      uint32_t t = 0;
      if (!rd_str(k) || !keys.emplace(k).second || !rd_u32(t) || !skip_val(t, &k)) {
        err = "failed reading GGUF KV";
        return false;
      }
      if(k=="dflash.target_layers"&&t!=9){err="invalid DFlash target tap metadata type";return false;}
      if(k=="general.alignment"){
        if(t!=4||!kv_u64.contains(k)){err="invalid GGUF alignment type";return false;}
        alignment=kv_u64.at(k);
      }
    }
    if(!strata::common::is_power_of_two_u64(alignment)||alignment>strata::common::kGgufMaxAlignment){
      err="invalid GGUF alignment";return false;
    }
    if(n_tensors>(file_size-pos)/32u){err="GGUF tensor count exceeds remaining directory";return false;}
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorEntry e{};
      if (!rd_str(e.name) || !rd_u32(e.n_dims) || !e.n_dims || e.n_dims > 4) {
        err = "failed reading tensor header";
        return false;
      }
      uint64_t ne = 1;
      for (uint32_t d = 0; d < e.n_dims; ++d) {
        if (!rd_u64(e.dims[d])) return false;
        if (!e.dims[d] || ne > (std::numeric_limits<uint64_t>::max() / e.dims[d])) {
          err = "tensor element count overflow";
          return false;
        }
        ne *= e.dims[d];
      }
      // Ported from upstream v0.2.38 (cfa9ebd3): trim trailing singleton dims on 4D GGUF tensors.
      while (e.n_dims > 1 && e.dims[e.n_dims - 1] == 1ULL) {
        --e.n_dims;
      }
      if (!rd_u32(e.qtype) || !rd_u64(e.offset)) return false;
      if (!tensor_nbytes_checked(e.qtype,ne,e.dims[0],e.n_bytes)) {
        err = "unrecognized or invalid GGUF physical tensor layout: " + e.name;
        return false;
      }
      if(e.offset%alignment){err="unaligned GGUF tensor payload: "+e.name;return false;}
      if(!tensors.emplace(e.name,std::move(e)).second){err="duplicate GGUF tensor name";return false;}
    }
    const uint64_t pos_u64 = static_cast<uint64_t>(pos);
    if (alignment - 1ULL > std::numeric_limits<uint64_t>::max() - pos_u64) {
      err = "gguf data_offset overflow";
      return false;
    }
    data_offset = ((pos_u64 + alignment - 1ULL) / alignment) * alignment;
    if (data_offset > static_cast<uint64_t>(file_size)) {
      err = "gguf data_offset exceeds file_size";
      return false;
    }
    std::vector<const GgufTensorEntry*> order;
    order.reserve(tensors.size());
    for (const auto& kv : tensors) {
      const auto& te = kv.second;
      if (te.offset > static_cast<uint64_t>(file_size) - data_offset ||
          te.n_bytes > static_cast<uint64_t>(file_size) - data_offset - te.offset) {
        err = "gguf tensor exceeds file bounds: " + te.name;
        return false;
      }
      order.push_back(&te);
    }
    std::sort(order.begin(),order.end(),[](const auto*a,const auto*b){return a->offset<b->offset;});
    for(size_t i=1;i<order.size();++i)
      if(order[i]->offset<order[i-1]->offset+order[i-1]->n_bytes){
        err="overlapping GGUF tensor payloads";return false;
      }
    parsed=true;
    return true;
  }

  const uint8_t* tensor_host_ptr(const GgufTensorEntry& e) const {
    return static_cast<const uint8_t*>(mmap_base) + data_offset + e.offset;
  }
};

// Physical recognition does not imply a compute implementation. The
// legacy HIP route's projection dispatch has these actual operators;
// new native KFD-only codecs must not fall into its default Q4_K reads.
[[nodiscard]] constexpr bool legacy_hip_projection_wire(uint32_t q) noexcept {
  switch(q){
    case 8:case 12:case 18:case 21:case 13:case 14: // explicit native kernels
    case 42:case 10:case 16:case 17:case 22:case 19:case 29:case 23:case 11: // GSQ wave32/WMMA
      return true;
    default:return false;
  }
}
[[nodiscard]] constexpr bool legacy_hip_head_wire(uint32_t q) noexcept {
  // Existing final head quantized argmax/WMMA or Q4_K output.
  return q==12||q==8||q==14||q==23||q==21||q==11||q==13;
}
struct RuntimeSlabEntry {const GgufTensorEntry* tensor;size_t destination;};
struct RuntimeSlabCopy {uint64_t source;size_t destination,bytes;};
struct RuntimeSlabPlan {
  std::vector<RuntimeSlabEntry> entries;
  std::vector<RuntimeSlabCopy> copies;
  size_t bytes{};
};
[[nodiscard]] inline bool add_runtime_slab_payload(size_t& total,uint64_t bytes,size_t& offset) noexcept {
  if(!bytes||total>std::numeric_limits<size_t>::max()-255u)return false;
  offset=(total+255u)&~size_t{255};
  if(bytes>std::numeric_limits<size_t>::max()-offset)return false;
  total=offset+static_cast<size_t>(bytes);
  return true;
}
[[nodiscard]] inline bool runtime_upload_coalesce_enabled(const char* env) noexcept {
  return env&&std::string_view(env)=="1";
}
// Default-off contiguous raw upload: order by the physical file range and
// merge only when BOTH source and destination are adjacent. No copied gap,
// extra host intermediate, changed tensor payload or residency decision.
template<class Include>
[[nodiscard]] std::optional<RuntimeSlabPlan> plan_runtime_upload(
    const std::unordered_map<std::string,GgufTensorEntry>& tensors,bool coalesce,Include&& include) {
  RuntimeSlabPlan p;
  p.entries.reserve(tensors.size());p.copies.reserve(tensors.size());
  for(const auto& [name,t]:tensors) if(include(t))p.entries.push_back({&t,0});
  if(coalesce)std::sort(p.entries.begin(),p.entries.end(),[](const auto&a,const auto& b){
    return a.tensor->offset<b.tensor->offset;
  });
  for(auto& entry:p.entries){
    const auto& t=*entry.tensor;
    if(t.n_bytes>UINT64_MAX-t.offset||!add_runtime_slab_payload(p.bytes,t.n_bytes,entry.destination))return {};
    const size_t n=static_cast<size_t>(t.n_bytes);
    if(coalesce&&!p.copies.empty()){
      auto& last=p.copies.back();
      if(last.source+last.bytes==t.offset&&last.destination+last.bytes==entry.destination){
        last.bytes+=n;continue;
      }
    }
    p.copies.push_back({t.offset,entry.destination,n});
  }
  return p;
}

} // namespace strata::glimmer::e2e
