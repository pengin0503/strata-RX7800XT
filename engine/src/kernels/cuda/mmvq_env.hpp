#pragma once

#include <cstdlib>

namespace strata::kernels {

inline bool mmvq_env_disabled(const char* v) {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return true;
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A') &&
        (v[2] == 'l' || v[2] == 'L') && (v[3] == 's' || v[3] == 'S') &&
        (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return true;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F') &&
        (v[2] == 'f' || v[2] == 'F') && v[3] == '\0') return true;
    return false;
}

inline bool mmvq_env_enabled(const char* v) {
    if (!v || v[0] == '\0' || mmvq_env_disabled(v)) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if ((v[0] == 't' || v[0] == 'T') && (v[1] == 'r' || v[1] == 'R') &&
        (v[2] == 'u' || v[2] == 'U') && (v[3] == 'e' || v[3] == 'E') && v[4] == '\0') return true;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N') && v[2] == '\0') return true;
    return false;
}

inline bool mmvq_env_flag(const char* name, bool default_val = false) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    return mmvq_env_enabled(v);
}

}  // namespace strata::kernels
