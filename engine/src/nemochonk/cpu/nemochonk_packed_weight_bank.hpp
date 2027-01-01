#pragma once

#include "nemochonk_packed_gguf_matrix.hpp"
#include "strata/common/owned_string_map.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

namespace strata::nemochonk::cpu {

// Logical slots are chosen by the architecture adapter. The physical
// tensor's file descriptor, wire type and shape alone determine admission.
// An embedding-weight slot and tied output-head slot may point to exactly
// the same bytes; fused projections may name disjoint row intervals.
struct PackedCpuBindingRequest {
  std::string_view slot;
  std::string_view tensor;
  uint64_t matrix_index=0;
  uint32_t first_row=0;
  uint32_t rows=0;
  uint32_t cols=0;
};

class PackedCpuWeightBank {
 public:
  PackedCpuWeightBank()=default;
  PackedCpuWeightBank(const PackedCpuWeightBank&)=delete;
  PackedCpuWeightBank& operator=(const PackedCpuWeightBank&)=delete;
  PackedCpuWeightBank(PackedCpuWeightBank&& other) noexcept
    :owners_(std::move(other.owners_)),bindings_(std::move(other.bindings_)),
     storage_bytes_(std::exchange(other.storage_bytes_,0)) {other.clear();}
  PackedCpuWeightBank& operator=(PackedCpuWeightBank&& other) noexcept {
    if(this!=&other) {
      clear();
      owners_=std::move(other.owners_);
      bindings_=std::move(other.bindings_);
      storage_bytes_=std::exchange(other.storage_bytes_,0);
      other.clear();
    }
    return *this;
  }

  // Aggregate *payload* budget (old resident storage + staged replacement,
  // not a promise to fit container metadata/activation/cache memory).
  // A failed validation or short read leaves all prior bindings untouched.
  // Inference never reads a checkpoint file through a borrowed binding.
  bool load_gguf(const GgufReader& reader,std::span<const PackedCpuBindingRequest> requests,
                 uint64_t budget,std::string* err=nullptr) {
    if(requests.empty())return fail(err,"No packed matrix bindings requested.");
    try {
      struct Item {
        const GgufParsedTensor* tensor;
        uint64_t matrix;
        uint32_t first,rows,cols;
        size_t row_bytes;
        std::string_view slot;
      };
      struct Region {
        const GgufParsedTensor* tensor;
        uint64_t matrix,count;
        uint32_t first,rows;
        size_t row_bytes;
        size_t begin_item,end_item;
      };
      std::vector<Item> items;
      items.reserve(requests.size());
      strata::common::OwnedStringMap<size_t> unique_slots;
      unique_slots.reserve(requests.size());
      // Stage 1: validate every shape and the real wire decoder before I/O.
      // Repeated logical IDs are allowed only when they describe the exact
      // same physical interval.
      for(const auto& req:requests) {
        const auto* t=reader.find_tensor(req.tensor);
        if(req.slot.empty()||!t||(t->dims.size()!=2&&t->dims.size()!=3)||
           !req.rows||!req.cols||req.cols!=t->dims[0]||
           t->dims[1]>UINT32_MAX||req.first_row>=t->dims[1]||
           req.rows>t->dims[1]-req.first_row||
           req.matrix_index>=(t->dims.size()==3?t->dims[2]:1U))
          return fail(err,"Packed binding disagrees with matrix shape.");
        const auto* layout=strata::quant::gguf_wire_layout(t->ggml_type_id);
        if(!layout||req.cols%layout->elements)
          return fail(err,"Packed binding row does not contain whole wire blocks.");
        const auto decoder=strata::quant::prepare_f32_row_decoder(
           static_cast<strata::quant::Type>(t->ggml_type_id),req.cols);
        if(!decoder)return fail(err,"No CPU row decoder for physical binding type.");
        const auto row_bytes=decoder.row_bytes();
        uint64_t matrix_bytes=0,full=0;
        if(!strata::common::checked_mul_u64(row_bytes,t->dims[1],matrix_bytes)||
           !strata::common::checked_mul_u64(matrix_bytes,t->dims.size()==3?t->dims[2]:1U,full)||
           full!=t->byte_size)
          return fail(err,"Packed binding extent disagrees with GGUF payload.");
        const auto found=strata::common::find_string(unique_slots,req.slot);
        if(found!=unique_slots.end()) {
          const auto& old=items[found->second];
          if(old.tensor!=t||old.matrix!=req.matrix_index||old.first!=req.first_row||
             old.rows!=req.rows||old.cols!=req.cols)
            return fail(err,"One packed logical slot refers to conflicting intervals.");
          continue;
        }
        unique_slots.emplace(std::string(req.slot),items.size());
        items.push_back({t,req.matrix_index,req.first_row,req.rows,req.cols,row_bytes,req.slot});
      }

      // Physical order handles split GGUF shards while reducing seeks.
      // Within each tensor merge overlapping OR adjacent row requests;
      // contiguous full expert matrices become one multi-matrix allocation.
      std::sort(items.begin(),items.end(),[](const Item& a,const Item& b){
        if(a.tensor->shard_index!=b.tensor->shard_index)return a.tensor->shard_index<b.tensor->shard_index;
        if(a.tensor->absolute_offset!=b.tensor->absolute_offset)return a.tensor->absolute_offset<b.tensor->absolute_offset;
        if(a.tensor!=b.tensor)return std::less<const GgufParsedTensor*>{}(a.tensor,b.tensor);
        if(a.matrix!=b.matrix)return a.matrix<b.matrix;
        return a.first<b.first;
      });
      std::vector<Region> merged;
      merged.reserve(items.size());
      for(size_t i=0;i<items.size();) {
        const auto& a=items[i];
        size_t end=i+1;
        uint64_t last=uint64_t(a.first)+a.rows;
        while(end<items.size()&&items[end].tensor==a.tensor&&items[end].matrix==a.matrix&&
              items[end].first<=last) {
          last=std::max(last,uint64_t(items[end].first)+items[end].rows);
          ++end;
        }
        const uint32_t rows=static_cast<uint32_t>(last-a.first);
        if(!merged.empty()&&a.first==0&&rows==a.tensor->dims[1]) {
          auto& p=merged.back();
          if(p.tensor==a.tensor&&p.first==0&&p.rows==rows&&a.matrix-p.matrix==p.count) {
            ++p.count;p.end_item=end;i=end;continue;
          }
        }
        merged.push_back({a.tensor,a.matrix,1,a.first,rows,a.row_bytes,i,end});
        i=end;
      }

      // Stage 2: account the union of the real physical ranges, not the sum
      // of logical aliases. Reject an impossible aggregate budget before I/O.
      uint64_t need=0;
      for(const auto& r:merged) {
        uint64_t one=0,n=0;
        if(!strata::common::checked_mul_u64(r.row_bytes,r.rows,one)||
           !strata::common::checked_mul_u64(one,r.count,n)||n>budget-need)
          return fail(err,"Packed weight set exceeds resident payload budget.");
        need+=n;
      }
      if(storage_bytes_>budget-need)
        return fail(err,"Replacement requires memory for old and new resident weight sets.");

      // Stage 3: each region read exactly once into its final owning bytes.
      // Logical subviews remain stable across the move into the live bank.
      std::vector<PackedGgufCpuMatrix> staged;
      staged.reserve(merged.size());
      strata::common::OwnedStringMap<PackedGgufCpuMatrixView> staged_bindings;
      staged_bindings.reserve(items.size());
      uint64_t staged_bytes=0;
      for(const auto& r:merged) {
        PackedGgufCpuMatrix owner;
        const uint64_t remaining=budget-storage_bytes_-staged_bytes;
        const bool full=r.first==0&&r.rows==r.tensor->dims[1];
        const bool ok=full
          ? (r.tensor->dims.size()==3?owner.load_experts(reader,r.tensor->name,r.matrix,r.count,remaining,err)
                                     :owner.load(reader,r.tensor->name,remaining,err))
          :owner.load_rows(reader,r.tensor->name,r.matrix,r.first,r.rows,remaining,err);
        if(!ok)return false;
        staged_bytes+=owner.storage_bytes();
        for(size_t j=r.begin_item;j<r.end_item;++j) {
          const auto& item=items[j];
          const auto v=owner.matrix(item.matrix-r.matrix).subrows(item.first-r.first,item.rows);
          if(!v.valid())return fail(err,"Internal packed binding interval mismatch.");
          staged_bindings.emplace(std::string(item.slot),v);
        }
        staged.push_back(std::move(owner));
      }
      if(staged_bytes!=need)return fail(err,"Internal packed residency accounting mismatch.");
      owners_=std::move(staged);
      bindings_=std::move(staged_bindings);
      storage_bytes_=staged_bytes;
      return true;
    }catch(const std::bad_alloc&) {return fail(err,"Packed binding metadata allocation failed.");}
     catch(const std::length_error&) {return fail(err,"Packed binding extent exceeds addressable capacity.");}
  }

  // Indexed Safetensors shares the same logical slot contract as GGUF.
  // Resolve tensor and qscale metadata once per source; unscaled row unions
  // are read directly, scaled grids validate one complete physical tensor.
  bool load_safetensors(const ConsolidatedSafetensorsReader& reader,
                        std::span<const PackedCpuBindingRequest> requests,
                        uint64_t budget,std::string* err=nullptr) {
    if(requests.empty())return fail(err,"No Safetensors packed bindings requested.");
    try {
      struct Source {
        ConsolidatedSafetensorsReader::LocationView loc;
        std::string_view name;
        uint64_t matrices,rows,cols,row_bytes;
        bool grid;
      };
      struct Item {
        size_t source;
        uint64_t matrix;
        uint32_t first,rows;
        std::string_view slot;
      };
      struct Region {
        size_t source;
        uint64_t matrix,count;
        uint32_t first,rows;
        size_t begin,end;
        uint64_t bytes;
      };
      std::vector<Source> sources;
      std::vector<Item> items;
      strata::common::OwnedStringMap<size_t> source_ids,slot_ids;
      sources.reserve(requests.size());items.reserve(requests.size());
      source_ids.reserve(requests.size());slot_ids.reserve(requests.size());
      for(const auto& req:requests) {
        if(req.slot.empty()||!req.rows||!req.cols)return fail(err,"Invalid Safetensors binding.");
        auto it=strata::common::find_string(source_ids,req.tensor);
        size_t id;
        if(it==source_ids.end()) {
          auto location=reader.locate(req.tensor,err);
          if(!location)return false;
          const auto& t=location->tensor;
          if((t.shape.size()!=2&&t.shape.size()!=3)||!t.shape.back()||
             t.shape.back()>UINT32_MAX||!t.shape[t.shape.size()-2]||
             t.shape[t.shape.size()-2]>UINT32_MAX)
            return fail(err,"Safetensors binding disagrees with matrix shape.");
          const uint64_t n=t.shape.size()==3?t.shape[0]:1U,r=t.shape[t.shape.size()-2],c=t.shape.back();
          const uint32_t type=safetensors_matrix_wire(t.dtype);
          if(type==UINT32_MAX)return fail(err,"No row decoder for this Safetensors binding.");
          const auto dec=strata::quant::prepare_f32_row_decoder(static_cast<strata::quant::Type>(type),static_cast<int64_t>(c));
          if(!dec||!n)return fail(err,"Invalid physical Safetensors row geometry.");
          uint64_t bytes=0,elements=0,rows=0;
          if(!strata::common::checked_mul_u64(n,r,rows)||
             !strata::common::checked_mul_u64(rows,dec.row_bytes(),bytes)||bytes!=t.byte_length||
             !strata::common::checked_mul_u64(rows,c,elements)||elements!=t.num_elements)
            return fail(err,"Safetensors binding payload mismatch.");
          const bool grid=reader.has_tensor(paired_qscale_tensor_name(req.tensor));
          if(grid&&(type!=30||elements>UINT64_MAX-sizeof(std::array<float,256>)))
            return fail(err,"Invalid scaled Safetensors binding geometry.");
          id=sources.size();source_ids.emplace(std::string(req.tensor),id);
          sources.push_back({std::move(*location),req.tensor,n,r,c,dec.row_bytes(),grid});
        }else id=it->second;
        const auto& src=sources[id];
        if(req.cols!=src.cols||req.matrix_index>=src.matrices||req.first_row>=src.rows||
           req.rows>src.rows-req.first_row)
          return fail(err,"Safetensors binding interval outside source.");
        const auto found=strata::common::find_string(slot_ids,req.slot);
        if(found!=slot_ids.end()) {
          const auto& prev=items[found->second];
          if(prev.source!=id||prev.matrix!=req.matrix_index||prev.first!=req.first_row||prev.rows!=req.rows)
            return fail(err,"Conflicting Safetensors logical binding.");
          continue;
        }
        slot_ids.emplace(std::string(req.slot),items.size());
        items.push_back({id,req.matrix_index,req.first_row,req.rows,req.slot});
      }
      std::sort(items.begin(),items.end(),[&](const Item& a,const Item& b) {
        const auto& A=sources[a.source].loc;const auto& B=sources[b.source].loc;
        if(A.shard_filename!=B.shard_filename)return A.shard_filename<B.shard_filename;
        if(A.tensor.data_begin!=B.tensor.data_begin)return A.tensor.data_begin<B.tensor.data_begin;
        if(a.source!=b.source)return a.source<b.source;
        if(a.matrix!=b.matrix)return a.matrix<b.matrix;
        return a.first<b.first;
      });
      std::vector<Region> regions;regions.reserve(items.size());
      for(size_t i=0;i<items.size();) {
        const auto& a=items[i];const auto& src=sources[a.source];
        size_t j=i+1;uint64_t last=uint64_t(a.first)+a.rows;
        if(src.grid) {
          while(j<items.size()&&items[j].source==a.source) {
            last=std::max(last,uint64_t(items[j].first)+items[j].rows);++j;
          }
          const uint64_t count=items[j-1].matrix-a.matrix+1;
          const uint32_t first=count==1?a.first:0U;
          const uint32_t rows=count==1?static_cast<uint32_t>(last-first):static_cast<uint32_t>(src.rows);
          const uint64_t bytes=count*rows*src.cols+sizeof(std::array<float,256>); // bounded by validated full extent
          regions.push_back({a.source,a.matrix,count,first,rows,i,j,bytes});i=j;continue;
        }
        while(j<items.size()&&items[j].source==a.source&&items[j].matrix==a.matrix&&items[j].first<=last) {
          last=std::max(last,uint64_t(items[j].first)+items[j].rows);++j;
        }
        const uint32_t rows=static_cast<uint32_t>(last-a.first);
        const uint64_t bytes=rows*src.row_bytes;
        if(!regions.empty()&&a.first==0&&rows==src.rows) {
          auto& prev=regions.back();
          if(prev.source==a.source&&prev.first==0&&prev.rows==rows&&a.matrix-prev.matrix==prev.count) {
            ++prev.count;prev.end=j;prev.bytes+=bytes;i=j;continue;
          }
        }
        regions.push_back({a.source,a.matrix,1,a.first,rows,i,j,bytes});i=j;
      }
      uint64_t total=storage_bytes_;
      if(total>budget)return fail(err,"Safetensors old bank exceeds available payload budget.");
      for(const auto& r:regions) {
        if(r.bytes>budget-total)return fail(err,"Safetensors union exceeds available payload budget.");
        total+=r.bytes;
      }
      // All raw weights have exact final bytes. Grid conversion requires
      // staging at least one halfword; load these first to avoid later
      // resident allocations starving conversion unnecessarily.
      std::stable_partition(regions.begin(),regions.end(),[&](const Region& r){return sources[r.source].grid;});
      std::vector<PackedGgufCpuMatrix> staged;staged.reserve(regions.size());
      strata::common::OwnedStringMap<PackedGgufCpuMatrixView> views;views.reserve(items.size());
      uint64_t staged_bytes=0;
      for(const auto& r:regions) {
        const auto& src=sources[r.source];
        PackedGgufCpuMatrix owner;
        const uint64_t remaining=budget-storage_bytes_-staged_bytes;
        const bool ok=owner.load_safetensors_rows(reader,src.name,r.matrix,r.count,r.first,r.rows,remaining,err);
        if(!ok)return false;
        if(owner.storage_bytes()!=r.bytes)return fail(err,"Safetensors resident accounting mismatch.");
        staged_bytes+=r.bytes;
        for(size_t j=r.begin;j<r.end;++j) {
          const auto& item=items[j];
          const auto v=owner.matrix(item.matrix-r.matrix).subrows(item.first-r.first,item.rows);
          if(!v.valid())return fail(err,"Safetensors subview range mismatch.");
          views.emplace(std::string(item.slot),v);
        }
        staged.push_back(std::move(owner));
      }
      owners_=std::move(staged);bindings_=std::move(views);storage_bytes_=staged_bytes;
      return true;
    }catch(const std::bad_alloc&){return fail(err,"Safetensors binding allocation failed.");}
     catch(const std::length_error&){return fail(err,"Safetensors binding exceeds addressable capacity.");}
  }

  // Caller must keep this bank alive and not reload/clear it while a view is
  // used by the backend. Missing slots are explicit invalid views.
  PackedGgufCpuMatrixView view(std::string_view slot) const noexcept {
    const auto it=strata::common::find_string(bindings_,slot);
    return it==bindings_.end()?PackedGgufCpuMatrixView{}:it->second;
  }
  uint64_t storage_bytes() const noexcept {return storage_bytes_;}
  size_t physical_regions() const noexcept {return owners_.size();}
  size_t logical_bindings() const noexcept {return bindings_.size();}
  void clear() noexcept {bindings_.clear();owners_.clear();storage_bytes_=0;}

 private:
  static bool fail(std::string* err,const char* text){if(err)*err=text;return false;}
  std::vector<PackedGgufCpuMatrix> owners_;
  strata::common::OwnedStringMap<PackedGgufCpuMatrixView> bindings_;
  uint64_t storage_bytes_=0;
};

} // namespace strata::nemochonk::cpu
