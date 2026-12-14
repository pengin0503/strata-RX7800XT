#pragma once

#include <cstdlib>

namespace strata::core {

// Mirror kv_q4.cu and qsa_decode_attn.cu exactly: only the literal "1" opts in.
inline bool hybrid_v_tq4_enabled() {
    const char* v = std::getenv("STRATA_KV_V_TQ4");
    return v && v[0] == '1' && v[1] == '\0';
}

// Only for persisted snapshots, not for the device block movers. Keep low
// nibble 3 (K8V4) and the rotation bit. Old 3/19 images stored either codec
// without saying which, so neither is safe to reinterpret across restarts.
constexpr int hybrid_snapshot_format(bool rotated, bool tq4) {
    return 3 | (rotated ? 16 : 0) | (tq4 ? 64 : 32);
}

} // namespace strata::core
