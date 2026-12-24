
// src/core/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "strata/core/layer.hpp"
#include "strata/core/kv_elastic_rx7800xt.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/pr18_runtime_hooks.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "kv_disk_backing.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_flash_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include "strata/kernels/cpu/swift_layout.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/per_device_flag.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <memory>
#include <mutex>
#include <vector>
namespace strata::core {
inline uint32_t layer_swift_master_active_mask() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return ::strata::swift_master::master_active_mask();
#else
    return ::strata::swift_master::w8_w11_active_mask() << ::strata::swift_master::kW3W4ArmCount;
#endif
}
#include "layer_pr18_gdn_moe.inl"
#include "layer_qsa_kv.inl"
#include "layer_qsa_block_ple.inl"
}  // namespace strata::core
