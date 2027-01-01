#pragma once
// Bind all immutable native layer views before the first model VRAM upload.
// This is metadata/shape admission only; the actual backend operators and
// weight mapping must already have been independently validated.
#include "ffn_quant_contract.hpp"
#include "strata/common/gfx1101_projection.hpp"
#include <array>
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace strata::kfd {
struct NativeLayerRole { const char* suffix; int32_t n,k; }; // k==0: F32 norm vector
inline constexpr size_t kLayerFfnGate=11,kLayerFfnUp=12,kLayerFfnDown=13;
[[nodiscard]] constexpr std::array<NativeLayerRole,14> native_layer_role_specs(
    int32_t h,int32_t q,int32_t kv,int32_t i,int32_t d) noexcept {
    return {{{"attn_norm.weight",h,0},{"post_attention_norm.weight",h,0},
        {"ffn_norm.weight",h,0},{"post_ffw_norm.weight",h,0},
        {"attn_q_norm.weight",d,0},{"attn_k_norm.weight",d,0},
        {"attn_q.weight",q,h},{"attn_k.weight",kv,h},{"attn_v.weight",kv,h},
        {"attn_gate.weight",q,h},{"attn_output.weight",h,q},
        {"ffn_gate.weight",i,h},{"ffn_up.weight",i,h},{"ffn_down.weight",h,i}}};
}
template<class View>
[[nodiscard]] bool valid_native_norm(const View* t,int32_t width) noexcept {
    // The KFD kernels read float[width]; a BF16 or per-head tensor is
    // not the same ABI. A trailing singleton dimension is harmless.
    return t&&t->host_ptr&&width>0&&static_cast<uint32_t>(t->ggml_type)==0&&
        t->byte_size==uint64_t(width)*sizeof(float)&&!t->dims.empty()&&
        t->dims.front()==static_cast<uint64_t>(width)&&
        std::all_of(t->dims.begin()+1,t->dims.end(),[](uint64_t d){return d==1;});
}
template<class View,class Find>
[[nodiscard]] std::optional<std::vector<std::array<const View*,14>>> bind_native_layer_views(
    uint32_t layers,const std::array<NativeLayerRole,14>& specs,
    gfx1101::NativeBlock32Caps caps,Find&& find,std::string& error,
        gfx1101::WeightLayout execution_layout=gfx1101::WeightLayout::Tile16) {
    error.clear();
    std::vector<std::array<const View*,14>> views(layers);
    for(uint32_t l=0;l<layers;++l){
        const std::string prefix="blk."+std::to_string(l)+".";
        for(size_t r=0;r<specs.size();++r){
            const auto& role=specs[r];
            const auto name=prefix+role.suffix;
            const View* t=find(name);
            if(!t||!t->host_ptr||!t->byte_size){
                error="Missing native layer payload: "+name;return {};
            }
            if(role.k){
                const auto qt=static_cast<uint32_t>(t->ggml_type);
                // The GGUF source always contains packed rows. Skipping the
                // converter leaves GGUF rows in the native slab. In particular
                // equal byte counts are *not* a Tile16 layout certificate.
                const bool can_execute=execution_layout==gfx1101::WeightLayout::Tile16
                    ? gfx1101::repack_for_row(qt,t->dims,role.n,role.k,caps)
                    : (t->dims.size()==2 && t->dims[0]==static_cast<uint64_t>(role.k) &&
                       t->dims[1]==static_cast<uint64_t>(role.n) &&
                       gfx1101::row_projection(qt,execution_layout,role.n,role.k,1,caps).has_value());
                if(!can_execute&&execution_layout==gfx1101::WeightLayout::RawGguf) {
                    error="No raw GGUF row consumer for "+name+"; enable Tile16 repacking";return {};
                }
                if(!can_execute||
                   ffn_quant::matrix_bytes(qt,role.n,role.k)!=t->byte_size){
                    error="Incompatible GGUF row projection: "+name+" expected K="+
                        std::to_string(role.k)+" N="+std::to_string(role.n)+" and an admitted storage codec";
                    return {};
                }
            }else if(!valid_native_norm(t,role.n)){
                error="Incompatible F32 norm vector: "+name+" expected width="+std::to_string(role.n);
                return {};
            }
            views[l][r]=t;
        }
    }
    return views;
}
} // namespace strata::kfd
