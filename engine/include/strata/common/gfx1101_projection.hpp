#pragma once
// Wire IDs identify the packed format, NOT the model or its file-level LF type.
// A registration is operation-specific: a layout converter need not have a dot kernel.
// Tile16 means the actual repacked kernel layout; raw GGUF bytes are not interchangeable.
#include "strata/quant/types.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace strata::gfx1101 {
enum class WeightLayout { RawGguf, Tile16 };
enum class RowFamily { None, KQuantF16, IQ3I8, Q6Wmma, Block32Wmma, Q8Wmma=Block32Wmma };
enum class KernelSlot { Missing, Q4K, Q5K, Q6K, IQ3XXS, IQ3S, Q8, Q4_0, IQ4_NL, Q4_1 };
struct QuantOp { KernelSlot slot; RowFamily row; bool repack; };
[[nodiscard]] constexpr QuantOp quant_op(uint32_t wire) noexcept {
    if (wire > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) return {};
    using strata::quant::Type;
    switch(static_cast<Type>(wire)) {
    case Type::Q4_K: return {KernelSlot::Q4K, RowFamily::KQuantF16, true};
    case Type::Q5_K: return {KernelSlot::Q5K, RowFamily::KQuantF16, true};
    case Type::Q6_K: return {KernelSlot::Q6K, RowFamily::Q6Wmma, true};
    case Type::IQ3_XXS: return {KernelSlot::IQ3XXS, RowFamily::IQ3I8, true};
    case Type::IQ3_S: return {KernelSlot::IQ3S, RowFamily::IQ3I8, true};
    case Type::Q8_0:  return {KernelSlot::Q8, RowFamily::None, true};
    case Type::Q4_0:  return {KernelSlot::Q4_0, RowFamily::None, true};
    case Type::IQ4_NL:return {KernelSlot::IQ4_NL, RowFamily::None, true};
    case Type::Q4_1:  return {KernelSlot::Q4_1, RowFamily::None, true};
    default: return {KernelSlot::Missing, RowFamily::None, false};
    }
}
// Separate storage recognition from native execution admission: each
// optional block32 codec needs its own resolved repacker and operator bank.
struct NativeBlock32Caps {
    bool q8_0{},q4_0{},iq4_nl{},q4_1{};
    // Preserve the previous Q8-only boolean caller contract.
    constexpr NativeBlock32Caps(bool q8=false,bool q4=false,bool iq4=false,bool affine=false) noexcept
        : q8_0(q8),q4_0(q4),iq4_nl(iq4),q4_1(affine) {}
    [[nodiscard]] constexpr bool allows(KernelSlot slot) const noexcept {
        return (slot==KernelSlot::Q8&&q8_0)||(slot==KernelSlot::Q4_0&&q4_0)||
            (slot==KernelSlot::IQ4_NL&&iq4_nl)||(slot==KernelSlot::Q4_1&&q4_1);
    }
};
[[nodiscard]] constexpr bool is_block32(KernelSlot slot) noexcept {
    return slot==KernelSlot::Q8||slot==KernelSlot::Q4_0||slot==KernelSlot::IQ4_NL||slot==KernelSlot::Q4_1;
}
// The driver supplies resolved handles. An absent symbol never falls back to another codec.
template<class T> struct KernelBank {
    T q4k{}, q5k{}, q6k{}, iq3xxs{}, iq3s{}, q8{}, q4_0{}, iq4_nl{}, q4_1{};
    [[nodiscard]] constexpr T get(KernelSlot slot) const noexcept {
        switch(slot) {
        case KernelSlot::Q4K: return q4k;
        case KernelSlot::Q5K: return q5k;
        case KernelSlot::Q6K: return q6k;
        case KernelSlot::IQ3XXS: return iq3xxs;
        case KernelSlot::IQ3S: return iq3s;
        case KernelSlot::Q8: return q8;
        case KernelSlot::Q4_0: return q4_0;
        case KernelSlot::IQ4_NL: return iq4_nl;
        case KernelSlot::Q4_1: return q4_1;
        default: return T{};
        }
    }
};
struct RowProjection { KernelSlot slot; RowFamily family; uint32_t gx, gy, threads; };
[[nodiscard]] constexpr std::optional<RowProjection> row_projection(
        uint32_t wire, WeightLayout layout, int32_t n, int32_t k, uint32_t m,NativeBlock32Caps caps={}) noexcept {
    const auto op=quant_op(wire);
    const bool block32=caps.allows(op.slot);
    if (layout!=WeightLayout::Tile16 || (op.row==RowFamily::None&&!block32) || n<=0 || k<=0 ||
        n%16 || k%256 || (m!=1 && m!=8 && m!=16 && m!=32 && m!=64)) return {};
    // Row-specialized GPU code uses signed 32-bit element indexes for X/Y.
    if (static_cast<uint64_t>(n)*m>std::numeric_limits<int32_t>::max() ||
        static_cast<uint64_t>(k)*m>std::numeric_limits<int32_t>::max()) return {};
    const auto N=static_cast<uint32_t>(n);
    if(block32)return RowProjection{op.slot,RowFamily::Block32Wmma,(N+63u)/64u,m<=16?1u:(m+31u)/32u,128};
    if (op.row==RowFamily::Q6Wmma) return RowProjection{op.slot,op.row,(N+63u)/64u,(m+15u)/16u,128};
    const auto groups=(op.row==RowFamily::IQ3I8)?(m+7u)/8u:m;
    return RowProjection{op.slot,op.row,((N+31u)/32u)*groups,1,64};
}
// M1 direct-A is an optional implementation of an already-admitted
// block32 row plan. It cannot admit a missing baseline codec/symbol, a
// padded multi-row operation or a different layout.
template<class T> [[nodiscard]] constexpr T select_block32_direct_m1(
    const RowProjection& plan,uint32_t rows,bool requested,T baseline,T direct,
    uint64_t weights,uint64_t activations,uint64_t output) noexcept {
    if(requested&&baseline&&direct&&plan.family==RowFamily::Block32Wmma&&
       is_block32(plan.slot)&&rows==1&&plan.gy==1&&plan.threads==128&&
       weights&&activations&&output&&!(weights&15u)&&!(activations&15u)&&!(output&3u))
        return direct;
    return baseline;
}
// A concrete executable row binding includes the resolved kernel and
// exact ABI family, not just a shape that *might* be supported. The same
// binding drives representation liveness and the PM4 emitter.
enum class RowRoute : uint8_t { Baseline, DirectBlock32M1 };
template<class T> struct BoundRowProjection {
    RowProjection dispatch;
    T kernel;
    int32_t m,n,k;
    RowRoute route;
};
template<class T>
[[nodiscard]] constexpr std::optional<BoundRowProjection<T>> bind_row_projection(
    uint32_t wire,WeightLayout layout,int32_t n,int32_t k,uint32_t m,NativeBlock32Caps caps,
    const KernelBank<T>& bank,const KernelBank<T>& direct_bank={},bool request_direct=false,
    uint64_t weights=0,uint64_t f16=0,uint64_t out=0) noexcept {
    const auto p=row_projection(wire,layout,n,k,m,caps);
    if(!p)return {};
    const auto baseline=bank.get(p->slot);
    if(!baseline)return {};
    const auto selected=select_block32_direct_m1(*p,m,request_direct,baseline,
        direct_bank.get(p->slot),weights,f16,out);
    return BoundRowProjection<T>{*p,selected,static_cast<int32_t>(m),n,k,
        selected!=baseline?RowRoute::DirectBlock32M1:RowRoute::Baseline};
}

// GGUF stores the contracting dimension first; transposed tensors with the
// same element count are not compatible. Repack input is not yet Tile16.
[[nodiscard]] constexpr bool repack_for_row(uint32_t wire, std::span<const uint64_t> dims,
        int32_t n, int32_t k,NativeBlock32Caps caps={}) noexcept {
    return dims.size()==2 && n>0 && k>0 && dims[0]==static_cast<uint64_t>(k) &&
           dims[1]==static_cast<uint64_t>(n) && quant_op(wire).repack &&
           row_projection(wire,WeightLayout::Tile16,n,k,1,caps).has_value();
}
// KFD WMMA operators use FP16 or signed I8 with block-major FP32 scales,
// never interchange them. Plan eligibility does not imply graph/model support.
enum class InputPrecision { F16, I8BlockScale };
enum class WmmaAbi { F16, Q4F16, IQ3XXSI8, IQ3SI8, Block32F16, Q8F16=Block32F16 };
template<class T> struct WmmaPrefillBank {
    T base{}, pf128_narrow{}, pf128_wide{}, xor256{};
};
template<class T> struct WmmaPlan {
    T kernel;
    WmmaAbi abi;
    uint32_t gx, gy, gz, threads, dynamic_lds;
    int32_t m,n,k;
};
[[nodiscard]] constexpr bool valid_wmma_shape(uint32_t wire, WeightLayout layout,
        int32_t n, int32_t k, uint32_t m, uint32_t split=1,NativeBlock32Caps caps={}) noexcept {
    const auto op=quant_op(wire);
    return layout==WeightLayout::Tile16 && (op.row!=RowFamily::None||caps.allows(op.slot)) &&
           n>0 && k>0 && n%16==0 && k%256==0 && m>0 &&
           split>0 && static_cast<uint64_t>(n)*m<=static_cast<uint64_t>(std::numeric_limits<int32_t>::max())/split &&
           static_cast<uint64_t>(k)*m<=std::numeric_limits<int32_t>::max();
}
template<class T> [[nodiscard]] constexpr std::optional<WmmaPlan<T>> prefill_projection(
        uint32_t wire, WeightLayout layout, InputPrecision input,
        int32_t n, int32_t k, uint32_t m, const WmmaPrefillBank<T>& kernels,NativeBlock32Caps caps={}) noexcept {
    if (!valid_wmma_shape(wire,layout,n,k,m,1,caps) || input!=InputPrecision::F16 ||
        (m!=64 && m!=128 && m!=256 && m!=384 && m!=512)) return {};
    const auto op=quant_op(wire);
    if(is_block32(op.slot)) {
        if(!kernels.base)return {};
        return WmmaPlan<T>{kernels.base,WmmaAbi::Block32F16,(static_cast<uint32_t>(n)+63u)/64u,(m+31u)/32u,1,128,0,static_cast<int32_t>(m),n,k};
    }
    bool iq=op.row==RowFamily::IQ3I8;
    const bool prefer_wide=m>=256 || (n>=16384 && m>=128);
    const bool long_batch=m>=128 && m%128==0 && n>=4096;
    T handle= kernels.base;
    uint32_t nn=64, mm=iq?64:32;
    bool perf128=false;
    // Preserve existing measured choices and optional-symbol fallback order:
    // XXS needs the wide variant at >=256 rows; S admits narrow fallback.
    if(long_batch) {
        if(op.slot==KernelSlot::IQ3XXS) {
            if(m>=256 && prefer_wide && kernels.pf128_wide) {
                handle=kernels.pf128_wide; nn=128; mm=128; perf128=true;
            }
        } else if (prefer_wide && kernels.pf128_wide) {
            handle=kernels.pf128_wide; nn=128; mm=128; perf128=true;
        } else if (kernels.pf128_narrow) {
            handle=kernels.pf128_narrow; mm=128; perf128=true;
        } else if (!iq && kernels.pf128_wide) {
            handle=kernels.pf128_wide; nn=128; mm=128; perf128=true;
        }
    }
    if(!perf128 && op.slot==KernelSlot::Q4K && prefer_wide && n>=4096 && kernels.xor256) {
        handle=kernels.xor256; nn=128;
    }
    if(!handle)return {};
    const auto abi=op.slot==KernelSlot::Q4K && !perf128 ? WmmaAbi::Q4F16 : WmmaAbi::F16;
    return WmmaPlan<T>{handle,abi,(static_cast<uint32_t>(n)+nn-1)/nn,(m+mm-1)/mm,1,
                       nn==128?256u:128u,0,static_cast<int32_t>(m),n,k};
}
// Static CU-tail proxy, not a measured occupancy or timing model. Compare
// equal-work PF128 variants with 64- or 128-column tiles on the actual card,
// including the incomplete final CU wave. The old choice wins ties.
template<class T> [[nodiscard]] constexpr uint64_t cu_tail_wave_work(
        const WmmaPlan<T>& plan,uint32_t cus) noexcept {
    if(!cus)return UINT64_MAX;
    const uint64_t groups=static_cast<uint64_t>(plan.gx)*plan.gy;
    return (groups/cus+(groups%cus!=0))*(plan.threads/32u);
}

template<class T> [[nodiscard]] constexpr WmmaPlan<T> tune_prefill_cu_tail(
        WmmaPlan<T> plan,const WmmaPrefillBank<T>& bank,uint32_t cus,
        bool narrow_available,bool wide_available) noexcept {
    if(!cus || !narrow_available || !wide_available || !bank.pf128_narrow || !bank.pf128_wide ||
        plan.abi!=WmmaAbi::F16 || plan.gz!=1 || plan.dynamic_lds ||
        plan.n<=0 || plan.n%128 || plan.m<128 || plan.m%128 ||
        (plan.kernel!=bank.pf128_narrow && plan.kernel!=bank.pf128_wide)) return plan;
    auto candidate=plan;
    const bool was_wide=plan.kernel==bank.pf128_wide;
    candidate.kernel=was_wide?bank.pf128_narrow:bank.pf128_wide;
    candidate.gx=static_cast<uint32_t>(plan.n)/(was_wide?64u:128u);
    candidate.threads=was_wide?128u:256u;
    // Equal total wave work is essential; don't rank a padding or a different
    // tile family against another based on block count alone.
    if(static_cast<uint64_t>(plan.gx)*plan.threads!=static_cast<uint64_t>(candidate.gx)*candidate.threads)return plan;
    return cu_tail_wave_work(candidate,cus)<cu_tail_wave_work(plan,cus)?candidate:plan;
}
template<class T> [[nodiscard]] constexpr std::optional<WmmaPlan<T>> verify_projection(
        uint32_t wire, WeightLayout layout, InputPrecision input,
        int32_t n, int32_t k, uint32_t m, uint32_t split, const KernelBank<T>& kernels,NativeBlock32Caps caps={}) noexcept {
    if ((m!=16 && m!=32) || (split!=1 && split!=2 && split!=4) ||
        !valid_wmma_shape(wire,layout,n,k,m,split,caps)) return {};
    const auto op=quant_op(wire);
    const bool iq=op.row==RowFamily::IQ3I8;
    if(input!=(iq?InputPrecision::I8BlockScale:InputPrecision::F16))return {};
    const auto handle=kernels.get(op.slot);
    if(!handle)return {};
    if(is_block32(op.slot))
        return WmmaPlan<T>{handle,WmmaAbi::Block32F16,(static_cast<uint32_t>(n)+63u)/64u,1,split,128,0,static_cast<int32_t>(m),n,k};
    const auto abi=op.slot==KernelSlot::IQ3XXS?WmmaAbi::IQ3XXSI8:
                   op.slot==KernelSlot::IQ3S?WmmaAbi::IQ3SI8:
                   op.slot==KernelSlot::Q4K?WmmaAbi::Q4F16:WmmaAbi::F16;
    return WmmaPlan<T>{handle,abi,(static_cast<uint32_t>(n)+63)/64,m/16,split,128,
                       abi==WmmaAbi::IQ3XXSI8?16384u:0u,static_cast<int32_t>(m),n,k};
}

// Exact explicit COv5 argument layouts shared by actual PM4 emitters.
struct alignas(8) WmmaIq3xxsI8Args {
    uint64_t d_w;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_grid;
    uint64_t d_y;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};
struct alignas(8) WmmaIq3sI8Args {
    uint64_t d_w;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_y;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};
struct alignas(8) GemmWmmaTile16Args {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};
struct alignas(8) GemmWmmaQ4kArgs {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    float    output_mult;
    float    softcap;
};
static_assert(sizeof(WmmaIq3xxsI8Args)==56 && sizeof(WmmaIq3sI8Args)==48 &&
              sizeof(GemmWmmaTile16Args)==40 && sizeof(GemmWmmaQ4kArgs)==48);
struct alignas(8) GemvTile16Iq3I8Args {
    uint64_t W0,W1,Xq,Xs,Y0,Y1;
    int32_t N,K;
};
struct alignas(8) GemvTile16KQuantArgs {
    uint64_t d_w,d_x_f16,d_y_f32;
    int32_t N,K;
    float output_mult,softcap;
};
static_assert(sizeof(GemvTile16Iq3I8Args)==56 && sizeof(GemvTile16KQuantArgs)==40);
template<class T,class Emit>
bool emit_row_arguments(const BoundRowProjection<T>& p,uint64_t w,uint64_t f16,uint64_t i8,
    uint64_t scales,uint64_t y,Emit&& emit) {
    if(!p.kernel||!w||!y)return false;
    switch(p.dispatch.family) {
    case RowFamily::KQuantF16: return f16&&emit(GemvTile16KQuantArgs{w,f16,y,p.n,p.k,1.f,0.f});
    case RowFamily::Q6Wmma: return f16&&emit(GemmWmmaTile16Args{w,f16,y,p.m,p.n,p.k});
    case RowFamily::Block32Wmma: return f16&&emit(GemmWmmaQ4kArgs{w,f16,y,p.m,p.n,p.k,1.f,0.f});
    case RowFamily::IQ3I8: return i8&&scales&&emit(GemvTile16Iq3I8Args{w,0,i8,scales,y,0,p.n,p.k});
    default:return false;
    }
}
// The callback can emit a PM4 command or inspect the exact arguments in a
// hardware-free fixture. All addresses are from the adapter's bound buffers.
template<class T, class Emit>
bool emit_wmma_arguments(const WmmaPlan<T>& p, uint64_t w, uint64_t f16,
        uint64_t i8, uint64_t scales, uint64_t y, Emit&& emit) {
    if(!p.kernel || !w || !y) return false;
    const auto m=p.m,n=p.n,k=p.k;
    switch(p.abi) {
    case WmmaAbi::IQ3XXSI8: return i8 && scales && emit(WmmaIq3xxsI8Args{w,i8,scales,0,y,m,n,k});
    case WmmaAbi::IQ3SI8: return i8 && scales && emit(WmmaIq3sI8Args{w,i8,scales,y,m,n,k});
    case WmmaAbi::Block32F16:
    case WmmaAbi::Q4F16: return f16 && emit(GemmWmmaQ4kArgs{w,f16,y,m,n,k,1.f,0.f});
    case WmmaAbi::F16: return f16 && emit(GemmWmmaTile16Args{w,f16,y,m,n,k});
    }
    return false;
}
} // namespace strata::gfx1101
