// SPDX-License-Identifier: MIT
#pragma once
namespace strata::kernels {
// Exactly two causal taps. At input only: [anchor,mask,mask,...] becomes
// [anchor|zero, mask|anchor, mask|mask,...]. Do not reuse after RoPE/attention.
struct Df2MaskPrefix {
    static constexpr int unique=3;
    static constexpr int representative(int row) noexcept{return row<unique?row:unique-1;}
};
}
