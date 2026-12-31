#pragma once

#include "../nemochonk_gguf_reader.hpp"
#include "strata/quant/dequant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strata::nemochonk::cpu {

// A borrowed resident matrix. The actual GGUF type selects the canonical
// Strata row decoder once, rather than inferring a layout from a file name,
// model name or quantization recipe. No file reads occur during inference.
class PackedGgufCpuMatrixView {
 public:
  bool valid() const noexcept { return data_ && decoder_ && rows_ && cols_; }
  uint32_t rows() const noexcept { return rows_; }
  uint32_t cols() const noexcept { return cols_; }
  size_t row_bytes() const noexcept { return decoder_.row_bytes(); }
  bool decode_row(uint32_t row,std::span<float> out) const {
    return valid() && row<rows_ && out.size()==cols_ &&
           decoder_.decode(data_+size_t(row)*row_bytes(),out.data());
  }


  // CPU reference path, with the same ordered FP64 dot and finite guards
  // as the dense NemoChonk CPU backend. Widen only one row, reusing scratch.
  bool gemv(std::span<const float> activation,std::span<float> output,
            std::vector<float>& row_scratch) const {
    if(!valid() || activation.size()!=cols_ || output.size()!=rows_) return false;
    const std::less<const void*> lt{};
    if(lt(activation.data(),output.data()+output.size()) &&
       lt(output.data(),activation.data()+activation.size()))return false;
    const bool finite=std::all_of(activation.begin(),activation.end(),
                                 [](float v){return std::isfinite(v);});
    const auto dot=[&]<bool Finite,bool RawF32>(const uint8_t* row) {
      double acc=0.0;
      for(uint32_t c=0;c<cols_;++c) {
        float w=0.0f;
        if constexpr(RawF32)std::memcpy(&w,row+size_t(c)*sizeof(float),sizeof(float));
        else w=row_scratch[c];
        const float a=activation[c];
        if(std::isfinite(w))
          acc+=static_cast<double>(w)*static_cast<double>(Finite || std::isfinite(a) ? a : 0.0f);
      }
      const float value=std::isfinite(acc)?static_cast<float>(acc):0.0f;
      return std::isfinite(value)?value:0.0f;
    };
    if(wire_type_==static_cast<uint32_t>(strata::quant::Type::F32)) {
      // The resident wire bytes are already FP32. A memcpy scalar load
      // handles byte-aligned storage without aliasing or an entire row copy.
      for(uint32_t r=0;r<rows_;++r) {
        const auto* row=data_+size_t(r)*row_bytes();
        output[r]=finite?dot.template operator()<true,true>(row):dot.template operator()<false,true>(row);
      }
    }else{
      row_scratch.resize(cols_);
      for(uint32_t r=0;r<rows_;++r) {
        if(!decoder_.decode(data_+size_t(r)*row_bytes(),row_scratch.data()))return false;
        output[r]=finite?dot.template operator()<true,false>(nullptr):dot.template operator()<false,false>(nullptr);
      }
    }
    return true;
  }

 private:
  const uint8_t* data_=nullptr;
  strata::quant::PreparedF32RowDecoder decoder_{};
  uint32_t rows_=0,cols_=0,wire_type_=0;
  friend class PackedGgufCpuMatrix;
};

// Owned packed bytes, loaded once from a GGUF matrix or a contiguous expert
// slice of a rank-3 GGUF tensor. Caller supplies its real residency budget;
// there is no arbitrary tensor-size ceiling or implicit disk fallback.
class PackedGgufCpuMatrix {
 public:
  PackedGgufCpuMatrix()=default;
  PackedGgufCpuMatrix(const PackedGgufCpuMatrix&)=delete;
  PackedGgufCpuMatrix& operator=(const PackedGgufCpuMatrix&)=delete;
  PackedGgufCpuMatrix(PackedGgufCpuMatrix&&)=default;
  PackedGgufCpuMatrix& operator=(PackedGgufCpuMatrix&&)=default;

  bool load(const GgufReader& reader,std::string_view tensor_name,uint64_t ram_budget,
            std::string* err=nullptr) {
    const auto* t=reader.find_tensor(tensor_name);
    if(!t || (t->dims.size()!=2 && t->dims.size()!=3))
      return fail(err,"Expected rank-2 matrix or rank-3 expert tensor.");
    const uint64_t n=t->dims.size()==3?t->dims[2]:1U;
    return load_range(reader,*t,0,n,ram_budget,err);
  }

  bool load_experts(const GgufReader& reader,std::string_view tensor_name,
                    uint64_t first,uint64_t count,uint64_t ram_budget,std::string* err=nullptr) {
    const auto* t=reader.find_tensor(tensor_name);
    if(!t || t->dims.size()!=3)return fail(err,"Expected rank-3 GGUF expert tensor.");
    return load_range(reader,*t,first,count,ram_budget,err);
  }

  void reset() noexcept { data_.reset(); }
  uint64_t storage_bytes() const noexcept { return data_?bytes_:0U; }
  uint32_t wire_type() const noexcept { return type_; }
  uint64_t matrix_count() const noexcept { return data_?count_:0U; }

  PackedGgufCpuMatrixView matrix(uint64_t i=0) const noexcept {
    PackedGgufCpuMatrixView view;
    if(!data_ || i>=count_)return view;
    view.data_=data_.get()+size_t(i*matrix_bytes_);
    view.decoder_=decoder_;view.rows_=rows_;view.cols_=cols_;view.wire_type_=type_;
    return view;
  }

 private:
  static bool fail(std::string* err,const char* msg) {
    if(err)*err=msg;
    return false;
  }
  bool load_range(const GgufReader& reader,const GgufParsedTensor& t,
                  uint64_t first,uint64_t count,uint64_t budget,std::string* err) {
    if(std::endian::native!=std::endian::little)
      return fail(err,"Canonical GGUF CPU row decoder requires little-endian storage.");
    if(!t.dims[0] || t.dims[0]>UINT32_MAX || !t.dims[1] || t.dims[1]>UINT32_MAX)
      return fail(err,"GGUF matrix geometry is not representable.");
    const auto n=t.dims.size()==3?t.dims[2]:1U;
    if(first>n || !count || count>n-first)
      return fail(err,"GGUF expert range is outside tensor extent.");
    const auto* layout=strata::quant::gguf_wire_layout(t.ggml_type_id);
    if(!layout || t.dims[0]%layout->elements)
      return fail(err,"GGUF rows do not contain whole wire blocks.");
    const auto decoder=strata::quant::prepare_f32_row_decoder(
      static_cast<strata::quant::Type>(t.ggml_type_id),static_cast<int64_t>(t.dims[0]));
    if(!decoder)return fail(err,"No canonical CPU row decoder for actual GGUF wire type.");
    uint64_t matrix_bytes=0,total=0,offset=0,bytes=0;
    if(!strata::common::checked_mul_u64(decoder.row_bytes(),t.dims[1],matrix_bytes) ||
       !strata::common::checked_mul_u64(matrix_bytes,n,total) || total!=t.byte_size ||
       !strata::common::checked_mul_u64(matrix_bytes,first,offset) ||
       !strata::common::checked_mul_u64(matrix_bytes,count,bytes) ||
       bytes>std::numeric_limits<size_t>::max() || bytes>budget)
      return fail(err,"GGUF matrix extent exceeds file geometry or requested residency budget.");
    // Do not create an unreported old+new resident allocation on replacement.
    if(storage_bytes()>budget-bytes)
      return fail(err,"GGUF replacement requires room for old and new resident tensors.");
    std::unique_ptr<uint8_t[]> staged;
    try { staged=std::make_unique_for_overwrite<uint8_t[]>(size_t(bytes)); }
    catch(const std::bad_alloc&) { return fail(err,"GGUF resident allocation failed."); }
    if(!reader.read_tensor_range(t,offset,staged.get(),size_t(bytes)))
      return fail(err,"Short read of GGUF resident tensor payload.");
    data_=std::move(staged);
    decoder_=decoder;rows_=static_cast<uint32_t>(t.dims[1]);cols_=static_cast<uint32_t>(t.dims[0]);
    type_=t.ggml_type_id;count_=count;matrix_bytes_=matrix_bytes;bytes_=bytes;
    return true;
  }

  std::unique_ptr<uint8_t[]> data_;
  strata::quant::PreparedF32RowDecoder decoder_{};
  uint64_t count_=0,matrix_bytes_=0,bytes_=0;
  uint32_t rows_=0,cols_=0,type_=0;
};

struct PackedGgufExpertPair {
  PackedGgufCpuMatrixView up,down;
  bool compatible(uint32_t latent,uint32_t hidden) const noexcept {
    return up.valid() && down.valid() && up.cols()==latent && up.rows()==hidden &&
           down.cols()==hidden && down.rows()==latent;
  }
};

struct PackedGgufDenseFfnWeights {
  PackedGgufCpuMatrixView up,down;
  std::optional<PackedGgufCpuMatrixView> gate;
  bool compatible(uint32_t dim,uint32_t hidden) const noexcept {
    return up.valid() && down.valid() && up.cols()==dim && up.rows()==hidden &&
           down.cols()==hidden && down.rows()==dim &&
           (!gate || (gate->valid() && gate->cols()==dim && gate->rows()==hidden));
  }
};

} // namespace strata::nemochonk::cpu
