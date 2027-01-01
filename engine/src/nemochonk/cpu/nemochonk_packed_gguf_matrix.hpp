#pragma once

#include "../nemochonk_gguf_reader.hpp"
#include "../nemochonk_safetensors_reader.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/e4m3fn.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cfenv>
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

// Only identically interpreted physical encodings are shared with the
// common decoder. MXFP4 is tagged separately for adjacent-nibble decoding.
inline constexpr uint32_t safetensors_matrix_wire(std::string_view dtype) noexcept {
  if(dtype=="F32"||dtype=="FP32")return 0;
  if(dtype=="F16"||dtype=="FP16")return 1;
  if(dtype=="BF16")return 30;
  if(dtype=="I8")return 24;
  if(dtype=="I16")return 25;
  if(dtype=="F8_E4M3")return 43;
  if(dtype=="MXFP4")return 39;
  return UINT32_MAX;
}

// A borrowed resident matrix. The actual GGUF type selects the canonical
// Strata row decoder once, rather than inferring a layout from a file name,
// model name or quantization recipe. No file reads occur during inference.
class PackedGgufCpuMatrixView {
 public:
  bool valid() const noexcept { return data_ && (decoder_||grid_lut_) && rows_ && cols_; }
  bool same_storage(const PackedGgufCpuMatrixView& o) const noexcept {
    return valid()&&data_==o.data_&&rows_==o.rows_&&cols_==o.cols_&&
           wire_type_==o.wire_type_&&grid_lut_==o.grid_lut_&&adjacent_mxfp4_==o.adjacent_mxfp4_;
  }
  uint32_t rows() const noexcept { return rows_; }
  uint32_t cols() const noexcept { return cols_; }
  size_t row_bytes() const noexcept { return grid_lut_?cols_:decoder_.row_bytes(); }
  // Contiguous row views of fused resident tensors: no repacking, new
  // allocation or pointer relocation. Borrowed lifetime matches the owner.
  PackedGgufCpuMatrixView subrows(uint32_t first,uint32_t count) const noexcept {
    if(!valid()||!count||first>=rows_||count>rows_-first)return {};
    auto result=*this;
    result.data_+=size_t(first)*row_bytes();
    result.rows_=count;
    return result;
  }
  bool decode_row(uint32_t row,std::span<float> out) const {
    if(!valid()||row>=rows_||out.size()!=cols_)return false;
    const auto* src=data_+size_t(row)*row_bytes();
    if(grid_lut_) {
      for(uint32_t i=0;i<cols_;++i)out[i]=(*grid_lut_)[src[i]];
      return true;
    }
    if(adjacent_mxfp4_) {
      for(uint32_t c=0;c<cols_;c+=32)
        if(!expand_safetensors_mxfp4_block(src+size_t(c/32)*17,out.data()+c,32,nullptr))return false;
      return true;
    }
    return decoder_.decode(src,out.data());
  }


  // CPU reference path, with the same ordered FP64 dot and finite guards
  // as the dense NemoChonk CPU backend. Widen only one row, reusing scratch.
  bool gemv(std::span<const float> activation,std::span<float> output,
            std::vector<float>& row_scratch) const {
    if(!valid() || activation.size()!=cols_ || output.size()!=rows_) return false;
    if(overlap(activation,output)||overlap(activation,row_scratch)||overlap(output,row_scratch))return false;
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
      if(row_scratch.size()<cols_)row_scratch.resize(cols_);
      for(uint32_t r=0;r<rows_;++r) {
        if(!decode_row(r,std::span<float>(row_scratch).first(cols_)))return false;
        output[r]=finite?dot.template operator()<true,false>(nullptr):dot.template operator()<false,false>(nullptr);
      }
    }
    return true;
  }

  // Batch e.g. prefill/verify tokens. Decode each resident weight row once
  // for the batch, keeping each individual dot's original addition order.
  // Activation/output are token-major, with exactly batch*cols/rows entries.
  bool gemv_batch(std::span<const float> activations,std::span<float> outputs,
                  std::vector<float>& row_scratch) const {
    if(!valid()||activations.empty()||activations.size()%cols_)return false;
    const size_t batch=activations.size()/cols_;
    if(batch>std::numeric_limits<size_t>::max()/rows_||outputs.size()!=batch*rows_)return false;
    if(batch==1)return gemv(activations,outputs,row_scratch);
    if(overlap(activations,outputs)||overlap(activations,row_scratch)||overlap(outputs,row_scratch))return false;
    // Directed rounding makes signed-zero behavior at exceptional weights
    // observable. The single-row contract is authoritative in that mode.
    if(std::fegetround()!=FE_TONEAREST) {
      for(size_t t=0;t<batch;++t)
        if(!gemv(activations.subspan(t*cols_,cols_),outputs.subspan(t*rows_,rows_),row_scratch))return false;
      return true;
    }
    // Four independent ordered accumulators reuse each resident weight load.
    // Tail tokens take the same path, and exceptional activations are guarded
    // without contaminating the normal finite path.
    const bool finite=std::all_of(activations.begin(),activations.end(),
                                 [](float x){return std::isfinite(x);});
    const bool raw=wire_type_==static_cast<uint32_t>(strata::quant::Type::F32);
    if(!raw&&row_scratch.size()<cols_)row_scratch.resize(cols_);
    auto run=[&]<bool Raw,bool Finite>() {
      for(uint32_t r=0;r<rows_;++r) {
        const uint8_t* row=data_+size_t(r)*row_bytes();
        if constexpr(!Raw) {
          if(!decode_row(r,std::span<float>(row_scratch).first(cols_)))return false;
          for(uint32_t c=0;c<cols_;++c)if(!std::isfinite(row_scratch[c]))row_scratch[c]=0.0f;
        }
        auto weight=[&](uint32_t c) {
          if constexpr(Raw) {
            float w;
            std::memcpy(&w,row+size_t(c)*sizeof(float),sizeof(float));
            return std::isfinite(w)?w:0.0f;
          }else return row_scratch[c];
        };
        auto load=[](float x) {if constexpr(Finite)return x;else return std::isfinite(x)?x:0.0f;};
        auto finish=[](double x) {
          const float v=std::isfinite(x)?static_cast<float>(x):0.0f;
          return std::isfinite(v)?v:0.0f;
        };
        size_t t=0;
        for(;batch-t>=4;t+=4) {
          const float* a=activations.data()+t*cols_;
          const float* b=a+cols_,*c=b+cols_,*d=c+cols_;
          double x=0,y=0,z=0,w=0;
          for(uint32_t j=0;j<cols_;++j) {
            const double v=weight(j);
            x+=v*double(load(a[j]));y+=v*double(load(b[j]));
            z+=v*double(load(c[j]));w+=v*double(load(d[j]));
          }
          outputs[t*rows_+r]=finish(x);outputs[(t+1)*rows_+r]=finish(y);
          outputs[(t+2)*rows_+r]=finish(z);outputs[(t+3)*rows_+r]=finish(w);
        }
        for(;t<batch;++t) {
          const float* a=activations.data()+t*cols_;
          double acc=0;
          for(uint32_t c=0;c<cols_;++c)acc+=double(weight(c))*double(load(a[c]));
          outputs[t*rows_+r]=finish(acc);
        }
      }
      return true;
    };
    if(raw)return finite?run.template operator()<true,true>():run.template operator()<true,false>();
    return finite?run.template operator()<false,true>():run.template operator()<false,false>();
  }

  // Real packed embedding lookup: no one-hot GEMV or entire vocabulary
  // expansion. Consecutive equal IDs reuse a previously decoded row.
  bool gather_rows(std::span<const uint32_t> ids,std::span<float> out) const {
    if(!valid()||ids.size()>std::numeric_limits<size_t>::max()/cols_||
       out.size()!=ids.size()*cols_)return false;
    for(uint32_t id:ids)if(id>=rows_)return false;
    for(size_t i=0;i<ids.size();) {
      if(i&&ids[i]==ids[i-1]) {
        std::copy_n(out.data()+(i-1)*cols_,cols_,out.data()+i*cols_);
        ++i;continue;
      }
      size_t end=i+1;
      if(decoder_&&!adjacent_mxfp4_) {
        while(end<ids.size() && ids[end]==ids[end-1]+1U) ++end;
        const size_t n=end-i;
        const auto* src=data_+size_t(ids[i])*row_bytes();
        auto* dst=out.data()+i*cols_;
        if (n==1) {
          if(!decoder_.decode(src,dst))return false;
        } else if(!decoder_.decode_rows(src,n*row_bytes(),dst,n*cols_,n))return false;
      }else if(!decode_row(ids[i],out.subspan(i*cols_,cols_)))return false;
      i=end;
    }
    return true;
  }

 private:
  static bool overlap(std::span<const float> a,std::span<const float> b) noexcept {
    if(a.empty()||b.empty())return false;
    const std::less<const void*> lt{};
    return lt(a.data(),b.data()+b.size())&&lt(b.data(),a.data()+a.size());
  }
  const uint8_t* data_=nullptr;
  const std::array<float,256>* grid_lut_=nullptr;
  bool adjacent_mxfp4_=false;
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

  // Contiguous output/embedding row shard or one expert's row subrange.
  // The returned view is indexed locally from zero, not the source row ID.
  bool load_rows(const GgufReader& reader,std::string_view tensor_name,
                 uint64_t matrix_index,uint64_t first_row,uint64_t row_count,
                 uint64_t ram_budget,std::string* err=nullptr) {
    const auto* t=reader.find_tensor(tensor_name);
    if(!t||(t->dims.size()!=2&&t->dims.size()!=3)||!row_count)
      return fail(err,"Expected nonempty GGUF matrix row range.");
    return load_range(reader,*t,matrix_index,1,ram_budget,err,first_row,row_count);
  }

  // Safetensors rows are [rows,cols] or [experts,rows,cols]. The physical
  // MXFP4 layout remains distinct, preserving signed zeros and scale position.
  // Paired BF16 qscale_weights
  // become one exact E4M3 grid code per weight plus a 256-value scale LUT.
  bool load_safetensors(const ConsolidatedSafetensorsReader& reader,std::string_view name,
                        uint64_t ram_budget,std::string* err=nullptr,bool strict_ratio=true) {
    const auto resolved=reader.locate(name,err);
    return resolved&&load_safetensors_impl(reader,resolved->tensor,name,ram_budget,err,strict_ratio);
  }
  // For an indexed checkpoint use the consolidated overload; an isolated
  // shard can discover only scalar companions in that same shard.
  bool load_safetensors(const SafetensorsShardReader& reader,std::string_view name,
                        uint64_t ram_budget,std::string* err=nullptr,bool strict_ratio=true) {
    const auto* t=reader.find_tensor(name);
    return t?load_safetensors_impl(reader,*t,name,ram_budget,err,strict_ratio)
            :fail(err,"Safetensors matrix not found.");
  }

  // Read physical contiguous rows from an unscaled Safetensors matrix,
  // including rank-3 expert subsets. Scaled-grid tensors must validate the
  // whole tensor's ratio, so their bank retains one shared complete owner.
  bool load_safetensors_rows(const ConsolidatedSafetensorsReader& reader,std::string_view name,
                            uint64_t first_matrix,uint64_t matrices,uint64_t first_row,uint64_t rows,
                            uint64_t ram_budget,std::string* err=nullptr) {
    if(!matrices||!rows)return fail(err,"Empty Safetensors row interval.");
    const auto resolved=reader.locate(name,err);
    return resolved&&load_safetensors_impl(reader,resolved->tensor,name,ram_budget,err,true,
                                           first_matrix,matrices,first_row,rows);
  }

  void reset() noexcept { data_.reset();grid_lut_.reset(); }
  uint64_t storage_bytes() const noexcept { return data_?bytes_+(grid_lut_?sizeof(*grid_lut_):0U):0U; }
  bool uses_scaled_e4m3_grid() const noexcept { return data_&&grid_lut_; }
  bool uses_safetensors_mxfp4() const noexcept {return data_&&adjacent_mxfp4_;}
  uint32_t wire_type() const noexcept { return type_; }
  uint64_t matrix_count() const noexcept { return data_?count_:0U; }

  PackedGgufCpuMatrixView matrix(uint64_t i=0) const noexcept {
    PackedGgufCpuMatrixView view;
    if(!data_ || i>=count_)return view;
    view.data_=data_.get()+size_t(i*matrix_bytes_);
    view.decoder_=decoder_;view.rows_=rows_;view.cols_=cols_;view.wire_type_=type_;
    view.grid_lut_=grid_lut_.get();view.adjacent_mxfp4_=adjacent_mxfp4_;
    return view;
  }

 private:
  static bool fail(std::string* err,const char* msg) {
    if(err)*err=msg;
    return false;
  }
  bool load_range(const GgufReader& reader,const GgufParsedTensor& t,
                  uint64_t first,uint64_t count,uint64_t budget,std::string* err,
                  uint64_t first_row=0,uint64_t row_count=0) {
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
    const bool partial=row_count!=0;
    if(partial && (count!=1 || first_row>=t.dims[1] || row_count>t.dims[1]-first_row))
      return fail(err,"Requested GGUF row range is outside matrix extent.");
    if(!partial)row_count=t.dims[1];
    uint64_t matrix_bytes=0,total=0,offset=0,bytes=0;
    if(!strata::common::checked_mul_u64(decoder.row_bytes(),t.dims[1],matrix_bytes) ||
       !strata::common::checked_mul_u64(matrix_bytes,n,total) || total!=t.byte_size ||
       !strata::common::checked_mul_u64(matrix_bytes,first,offset) ||
       !strata::common::checked_mul_u64(matrix_bytes,count,bytes))
      return fail(err,"GGUF matrix extent disagrees with physical tensor.");
    if(partial) {
      const uint64_t rel=first_row*decoder.row_bytes(); // bounded by matrix_bytes
      offset+=rel;
      bytes=row_count*decoder.row_bytes();
      matrix_bytes=bytes;
    }
    if(bytes>std::numeric_limits<size_t>::max() || bytes>budget)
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
    grid_lut_.reset();
    adjacent_mxfp4_=false;
    decoder_=decoder;rows_=static_cast<uint32_t>(row_count);cols_=static_cast<uint32_t>(t.dims[0]);
    type_=t.ggml_type_id;count_=count;matrix_bytes_=matrix_bytes;bytes_=bytes;
    return true;
  }

  static uint8_t exact_grid_code(float v) noexcept {
    // v is already on the canonical E4M3 grid, not a new quantization.
    const uint32_t bits=std::bit_cast<uint32_t>(v);
    const uint8_t sign=static_cast<uint8_t>((bits>>24U)&128U);
    const float av=std::fabs(v);
    if(av<0.015625f)return static_cast<uint8_t>(sign|static_cast<uint8_t>(av*512.0f));
    const uint32_t exponent=((bits>>23U)&255U)-120U;
    return static_cast<uint8_t>(sign|(exponent<<3U)|((bits>>20U)&7U));
  }

  template<class Reader>
  bool load_safetensors_impl(const Reader& reader,const SafetensorsTensorDescriptor& t,
                            std::string_view name,uint64_t budget,std::string* err,bool strict_ratio,
                            uint64_t first_matrix=0,uint64_t selected_matrices=0,
                            uint64_t first_row=0,uint64_t selected_rows=0) {
    if(std::endian::native!=std::endian::little||(t.shape.size()!=2&&t.shape.size()!=3))
      return fail(err,"Expected little-endian rank-2/3 Safetensors matrix.");
    const uint64_t cols=t.shape.back();
    uint64_t rows=t.shape[t.shape.size()-2],count=t.shape.size()==3?t.shape[0]:1;
    if(!cols||cols>UINT32_MAX||!rows||rows>UINT32_MAX||!count)
      return fail(err,"Safetensors matrix geometry is not representable.");
    const uint32_t type=safetensors_matrix_wire(t.dtype);
    if(type==UINT32_MAX)return fail(err,"No physical resident-row decoder for this Safetensors layout.");
    const auto decoder=strata::quant::prepare_f32_row_decoder(
        static_cast<strata::quant::Type>(type),static_cast<int64_t>(cols));
    if(!decoder)return fail(err,"No physical resident-row decoder for this Safetensors layout.");
    uint64_t matrix_bytes=0,total=0,elements=0;
    if(!strata::common::checked_mul_u64(decoder.row_bytes(),rows,matrix_bytes)||
       !strata::common::checked_mul_u64(matrix_bytes,count,total)||total!=t.byte_length||
       !strata::common::checked_mul_u64(cols,rows,elements)||
       !strata::common::checked_mul_u64(elements,count,elements)||elements!=t.num_elements)
      return fail(err,"Safetensors matrix extent disagrees with physical payload.");

    const auto qname=paired_qscale_tensor_name(name);
    const bool grid=reader.has_tensor(qname);
    if(grid&&type!=30)return fail(err,"Paired qscale requires the BF16 E4M3-grid contract.");
    uint64_t relative=0;
    if(selected_matrices||selected_rows) {
      if(!selected_matrices||!selected_rows||first_matrix>=count||
         selected_matrices>count-first_matrix||first_row>=rows||selected_rows>rows-first_row||
         (selected_matrices>1&&(first_row||selected_rows!=rows)))
        return fail(err,"Invalid Safetensors contiguous matrix range.");
      relative=first_matrix*matrix_bytes+first_row*decoder.row_bytes(); // bounded by full payload
      rows=selected_rows;count=selected_matrices;
      matrix_bytes=rows*decoder.row_bytes();
      total=matrix_bytes*count; // subset of validated physical extent
    }
    // The entire scaled source is still checked against its qscale, including
    // unselected rows. Only the selected contiguous codes need residency.
    const uint64_t first_code=grid?relative/2:0;
    const uint64_t bytes=grid?total/2:total;
    const uint64_t extra=grid?sizeof(std::array<float,256>):0;
    if(bytes>std::numeric_limits<size_t>::max()||bytes>budget||extra>budget-bytes||
       storage_bytes()>budget-bytes-extra)
      return fail(err,"Safetensors resident bytes exceed requested budget.");

    std::unique_ptr<uint8_t[]> stage;
    std::unique_ptr<std::array<float,256>> lut;
    try {
      stage=std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(bytes));
      if(grid) {
        float scale=0.0f;
        if(!reader.read_scalar_f32(qname,scale,err)||!std::isfinite(scale)||scale<=0.0f)
          return fail(err,"Invalid Safetensors BF16 grid scale.");
        lut=std::make_unique<std::array<float,256>>();
        for(size_t i=0;i<lut->size();++i)(*lut)[i]=static_cast<float>(double(strata::quant::kE4m3fnF32[i])*double(scale));
        // Bounded BF16 conversion staging, included in the actual peak
        // budget. Memoize codes only when room exists and reuse can pay off.
        uint64_t remaining=budget-bytes-extra-storage_bytes();
        std::vector<uint16_t> memo;
        constexpr uint64_t memo_bytes=65536ULL*sizeof(uint16_t);
        if(elements>=65536&&remaining>=memo_bytes+2) {
          memo.assign(65536,256U);remaining-=memo_bytes;
        }
        const size_t chunk=static_cast<size_t>(std::min<uint64_t>({32768,elements,remaining/2}));
        if(!chunk)return fail(err,"Safetensors grid conversion needs one BF16 staging halfword.");
        std::vector<uint8_t> raw(chunk*2);
        float maximum=0.0f;
        for(uint64_t at=0;at<elements;) {
          const size_t n=static_cast<size_t>(std::min<uint64_t>(chunk,elements-at));
          if(!reader.read_tensor_range(name,at*2,std::span<uint8_t>(raw).first(n*2),err))return false;
          for(size_t j=0;j<n;++j) {
            const uint16_t bits=static_cast<uint16_t>(uint16_t(raw[j*2])|(uint16_t(raw[j*2+1])<<8U));
            const float w=bf16_to_f32(bits);
            if(!std::isfinite(w))return fail(err,"Non-finite BF16 trunk weight.");
            maximum=std::max(maximum,std::fabs(w));
            uint8_t code;
            if(!memo.empty()&&memo[bits]<256)code=static_cast<uint8_t>(memo[bits]);
            else {
              // Same ratio arithmetic and scalar E4M3 rounding as the
              // checkpoint's FP32 trunk loader, including signed zero.
              const double norm=double(w)/double(scale);
              const float q=quantize_scalar_to_fp8_e4m3fn(static_cast<float>(norm));
              code=exact_grid_code(q);
              if(!std::isfinite((*lut)[code]))return fail(err,"Non-finite E4M3 grid weight.");
              if(!memo.empty())memo[bits]=code;
            }
            if(at+j>=first_code && at+j-first_code<bytes)
              stage[static_cast<size_t>(at+j-first_code)]=code;
          }
          at+=n;
        }
        if(strict_ratio&&maximum>0.0f&&!inspect_trunk_qscale_weight(maximum,scale).valid_e4m3_grid_marker)
          return fail(err,"Safetensors BF16/qscale E4M3 grid ratio mismatch.");
        matrix_bytes=rows*cols;
      }else {
        if(!reader.read_tensor_range(name,relative,std::span<uint8_t>(stage.get(),static_cast<size_t>(bytes)),err))return false;
        if(type==39) {
          // Validate only the published layout and scale bytes. Keep the
          // source representation intact and decode adjacent-nibble rows
          // with the matching oracle (including negative zero).
          for(uint64_t at=16;at<bytes;at+=17)
            if(stage[static_cast<size_t>(at)]==255)return fail(err,"Non-finite MXFP4 E8M0 scale.");
        }
      }
    }catch(const std::bad_alloc&) {return fail(err,"Safetensors packed allocation failed.");}
     catch(const std::length_error&) {return fail(err,"Safetensors packed extent exceeds capacity.");}
    data_=std::move(stage);grid_lut_=std::move(lut);
    adjacent_mxfp4_=type==39;
    decoder_=grid?strata::quant::PreparedF32RowDecoder{}:decoder;
    rows_=static_cast<uint32_t>(rows);cols_=static_cast<uint32_t>(cols);
    count_=count;matrix_bytes_=matrix_bytes;bytes_=bytes;type_=type;
    return true;
  }

  std::unique_ptr<uint8_t[]> data_;
  std::unique_ptr<std::array<float,256>> grid_lut_;
  bool adjacent_mxfp4_=false;
  strata::quant::PreparedF32RowDecoder decoder_{};
  uint64_t count_=0,matrix_bytes_=0,bytes_=0;
  uint32_t rows_=0,cols_=0,type_=0;
};

// Missing member means retain the explicitly supplied legacy FP32 pointer.
// A present but invalid packed member is an error, not a silent downgrade.
using OptionalPackedProjection=std::optional<PackedGgufCpuMatrixView>;

struct PackedGgufGdpWeights {
  OptionalPackedProjection conv,q,k_h3,v_h3,beta_h3,decay,z_gate,out;
};
struct PackedGgufDsaWeights {
  OptionalPackedProjection q,k,v,o,idx_q,idx_k;
};
struct PackedGgufMoeWeights {
  OptionalPackedProjection router,latent_down,latent_up,shared_up,shared_down;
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
