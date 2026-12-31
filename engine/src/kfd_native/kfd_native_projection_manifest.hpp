#pragma once
// SSOT of the optional native block32 implementation identities. A
// compiled adapter is not a statement of installed HSACO/device/model
// compatibility: actual execution still checks each kernel descriptor.
#include "ffn_quant_contract.hpp"
#include <ostream>

namespace strata::kfd {
struct NativeProjectionManifest {
    uint32_t wire;
    const char* name;
    const char* enable_env;
    const char* cuda_enable_env;
    const char* dependency_hsaco;
    const char* projection_hsaco;
    const char* repack_symbol;
    const char* m16_symbol;
    const char* m32_symbol;
};
inline constexpr NativeProjectionManifest kNativeQ4_0{
    ffn_quant::kGgmlQ4_0,"Q4_0","STRATA_KFD_Q4_0_PROJECTION","STRATA_CUDA_SM86_Q4_0_FFN",
    nullptr,"glimmer_q4_0_projection_gfx1101.gfx1101.hsaco",
    "glimmer_repack_q4_0_tile16_kernel","glimmer_q4_0_tile16_m16_kernel","glimmer_q4_0_tile16_m32_kernel"};
inline constexpr NativeProjectionManifest kNativeQ8{
    ffn_quant::kGgmlQ8_0,"Q8_0","STRATA_KFD_Q8_PROJECTION","STRATA_CUDA_SM86_Q8_FFN",
    "glimmer_dflash2_gfx1101.gfx1101.hsaco","glimmer_q8_projection_gfx1101.gfx1101.hsaco",
    "29repack_q8_0_tile16_soa_kernel","df2_gemm_wmma_q8_0_tile16_kernel","glimmer_q8_tile16_m32_kernel"};

inline constexpr NativeProjectionManifest kNativeIq4Nl{
    ffn_quant::kGgmlIq4Nl,"IQ4_NL","STRATA_KFD_IQ4_NL_PROJECTION","STRATA_CUDA_SM86_IQ4_NL_FFN",
    nullptr,"glimmer_iq4_nl_projection_gfx1101.gfx1101.hsaco",
    "glimmer_repack_iq4_nl_tile16_kernel","glimmer_iq4_nl_tile16_m16_kernel","glimmer_iq4_nl_tile16_m32_kernel"};
inline constexpr NativeProjectionManifest kNativeQ4_1{
    ffn_quant::kGgmlQ4_1,"Q4_1","STRATA_KFD_Q4_1_PROJECTION","STRATA_CUDA_SM86_Q4_1_FFN",
    nullptr,"glimmer_q4_1_projection_gfx1101.gfx1101.hsaco",
    "glimmer_repack_q4_1_tile16_kernel","glimmer_q4_1_tile16_m16_kernel","glimmer_q4_1_tile16_m32_kernel"};

inline constexpr char kBlock32M1Flag[]="STRATA_KFD_BLOCK32_M1_DIRECT";
inline constexpr char kBlock32M1Hsaco[]="glimmer_block32_m1_gfx1101.gfx1101.hsaco";
inline constexpr char kQ8M1Direct[]="glimmer_q8_tile16_m1_direct_kernel";
inline constexpr char kQ4_0M1Direct[]="glimmer_q4_0_tile16_m1_direct_kernel";
inline constexpr char kIq4NlM1Direct[]="glimmer_iq4_nl_tile16_m1_direct_kernel";
inline constexpr char kQ4_1M1Direct[]="glimmer_q4_1_tile16_m1_direct_kernel";

inline void write_native_projection_capabilities(std::ostream& out,bool cuda_q4_0,bool cuda_q8,bool cuda_iq4_nl=false,bool cuda_q4_1=false) {
    const auto record=[&](const NativeProjectionManifest& f,bool cuda){
        out<<"{\"wire\":"<<f.wire<<",\"name\":\""<<f.name
            <<"\",\"compiled_adapter\":true,\"enable_env\":\""<<f.enable_env
            <<"\",\"enable_value\":\"1\",\"requires_repack\":true,\"required_hsaco\":[";
        if(f.dependency_hsaco)out<<'"'<<f.dependency_hsaco<<"\",";
        out<<'"'<<f.projection_hsaco<<"\"],\"required_symbols\":[\""<<f.repack_symbol
            <<"\",\""<<f.m16_symbol<<"\",\""<<f.m32_symbol
            <<"\"],\"cuda_ffn_compiled\":"<<(cuda?"true":"false")
            <<",\"cuda_enable_env\":\""<<f.cuda_enable_env<<"\"}";
    };
    // No filesystem, driver, artifact or environment query. The consumer
    // must check installed modules and actual admission before running.
    out<<"{\"schema\":1,\"scope\":\"compiled_native_projection_adapter\","
       <<"\"runtime_verified\":false,\"model_graph_verified\":false,\"formats\":[";
    record(kNativeQ4_0,cuda_q4_0);out<<',';record(kNativeQ8,cuda_q8);out<<',';
    record(kNativeIq4Nl,cuda_iq4_nl);out<<',';record(kNativeQ4_1,cuda_q4_1);out<<"]}\n";
}
} // namespace strata::kfd
