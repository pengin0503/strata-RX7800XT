// Separate opt-in KFD code object so the measured attention module's
// existing kernel layout and PC-relative constant references do not change.
#include <hip/hip_runtime.h>
#define STRATA_ROTG4_PREPARED_ONLY 1
#include "glimmer_global_kv_2bit_gfx1101.hpp"
