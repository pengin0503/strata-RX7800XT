// include/strata/quant/dot.hpp - one weight row times one quantized activation row, own-stack phase 2.
//
// The contract (isa.hpp): `dot_kernel(w, a, isa)->fn` returns the bits ggml-cpu's `vec_dot` of flavour `a` returns for the same row pair.
// `dot_ref` is the Generic scalar reference of every format.  A kernel is only returned when the CPU can run it.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

namespace strata::quant {

/// *s = dot(weight row w of n elements, activation row a of n elements).  n is a whole number of the weight type's blocks (and of the
/// activation type's: 32 for the 32-element formats, 256 for Q8_K).  The activation format is `TypeInfo::act` of the weight type.
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

/// 4-row shared-activation dot: computes out[r] = dot(w_base + r * row_bytes, a) for r in 0..3 with bit-exact Arith::Avx2 sums,
/// amortizing activation loads and bias sums 4x via AVX-512 VNNI VPDPBUSD.
using DotX4Fn = void (*)(int n, float out[4], const void* w_base, std::size_t row_bytes, const void* a);

struct DotKernel {
    DotFn fn = nullptr;
    Type weight = Type::F32;
    Type act = Type::Q8_0;
    Arith arith = Arith::Generic;
    Isa isa = Isa::Scalar;
    const char* name = "";
};

struct DotX4Kernel {
    DotX4Fn fn = nullptr;
    Type weight = Type::F32;
    Type act = Type::Q8_0;
    Arith arith = Arith::Generic;
    Isa isa = Isa::Scalar;
    const char* name = "";
};

/// The best kernel of contract `a` for weight type `w` that runs on a CPU of level `max_isa` (the second form: this CPU), or nullptr.
const DotKernel* dot_kernel(Type w, Arith a, Isa max_isa) noexcept;
const DotKernel* dot_kernel(Type w, Arith a) noexcept;

/// Best 4-row shared-activation kernel of contract `a` for weight type `w`, or nullptr if unavailable on this CPU.
const DotX4Kernel* dot_x4_kernel(Type w, Arith a, Isa max_isa) noexcept;
const DotX4Kernel* dot_x4_kernel(Type w, Arith a) noexcept;

/// Every kernel the layer has for (w, a), best first, whether or not this CPU can run it (tests, benches, the oracle tool).
int dot_kernels(Type w, Arith a, const DotKernel** out, int cap) noexcept;

struct ActKernel;
// Resolve the complete compatible CPU dot/activation contract before
// touching any buffers. Fallback selection has to use the *actual* dot
// arithmetic, not an independently selected preferred activation type.
// The optional x4 kernel must share that same contract.
struct QuantizedRowDotPlan {
    const DotKernel* dot = nullptr;
    const DotX4Kernel* dot_x4 = nullptr;
    const ActKernel* activation = nullptr;
    size_t weight_row_bytes = 0;
    size_t activation_row_bytes = 0;
    int elements = 0;
    explicit operator bool() const noexcept { return dot && activation; }
};
QuantizedRowDotPlan prepare_quantized_row_dot(Type weight, int64_t elements,
    Arith preferred, Isa max_isa, bool allow_same_type_act = true) noexcept;
inline QuantizedRowDotPlan prepare_quantized_row_dot(Type weight, int64_t elements,
    Arith preferred, bool allow_same_type_act = true) noexcept {
    return prepare_quantized_row_dot(weight, elements, preferred, best_isa(), allow_same_type_act);
}

/// The Generic scalar reference.  Aborts for a type without one.
void dot_ref(Type w, int n, float* s, const void* wrow, const void* act);

}  // namespace strata::quant
