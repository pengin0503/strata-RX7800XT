#pragma once
#include <cstdint>
#include "strata/quant/types.hpp"  // quant::Type is the named wire ID; no runtime dependency.

namespace strata {
// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
inline constexpr const char* ggml_type_name(uint32_t t) {
    switch (t) {
    case 0: return "F32";       case 1: return "F16";       case 2: return "Q4_0";      case 3: return "Q4_1";
    case 6: return "Q5_0";      case 7: return "Q5_1";      case 8: return "Q8_0";      case 9: return "Q8_1";
    case 10: return "Q2_K";     case 11: return "Q3_K";     case 12: return "Q4_K";     case 13: return "Q5_K";
    case 14: return "Q6_K";     case 15: return "Q8_K";     case 16: return "IQ2_XXS";  case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";  case 19: return "IQ1_S";    case 20: return "IQ4_NL";   case 21: return "IQ3_S";
    case 22: return "IQ2_S";    case 23: return "IQ4_XS";   case 24: return "I8";       case 29: return "IQ1_M";
    case 30: return "BF16";
    case 34: return "TQ1_0";    case 35: return "TQ2_0";    case 39: return "MXFP4";    case 40: return "NVFP4";
    case 41: return "Q1_0";     case 42: return "Q2_0";
    // Agention's llama.cpp fork: the APR trellis expert types (docs/GYRO.md)
    case 143: return "PTQ1_0";  case 144: return "TQ2_T";   case 145: return "TQK6";     case 146: return "TQK7";
    case 147: return "TQP5";    case 148: return "TQP6";    case 149: return "TQP7";
    default: return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18 - proven from this artifact's
// own offset brackets in P0.S6 and recorded in docs/q2_0-contract.md.
inline constexpr bool block_geometry(uint32_t t, int& elems, int& bytes) {
    auto set = [&](int e, int b) { elems = e; bytes = b; return true; };
    switch (t) {
    case 0: return set(1, 4);     case 1: case 30: return set(1, 2); case 2: return set(32, 18);   case 3: return set(32, 20);
    case 6: return set(32, 22);   case 7: return set(32, 24);        case 8: return set(32, 34);   case 9: return set(32, 36);
    case 10: return set(256, 84); case 11: return set(256, 110);     case 12: return set(256, 144); case 13: return set(256, 176);
    case 14: return set(256, 210); case 16: return set(256, 66);     case 17: return set(256, 74);  case 18: return set(256, 98);
    case 19: return set(256, 50); case 20: return set(32, 18);       case 21: return set(256, 110); case 22: return set(256, 82);
    case 23: return set(256, 136); case 24: return set(1, 1);        case 29: return set(256, 56);
    case 39: return set(32, 17);  case 40: return set(64, 36);       case 42: return set(64, 18);
    // APR trellis & Gyro-L pair trellis types (128 values/block)
    case 143: return set(128, 28); case 144: return set(128, 34);    case 145: return set(128, 26); case 146: return set(128, 30);
    case 147: return set(128, 42); case 148: return set(128, 50);    case 149: return set(128, 58);
    default: return false;
    }
}

} // namespace strata
