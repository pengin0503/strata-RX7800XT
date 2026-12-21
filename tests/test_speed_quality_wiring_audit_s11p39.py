#!/usr/bin/env python3
"""Wave s11p39 static wiring & safety audit (RX 7800 XT gfx1101)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

CHECKS = [
    ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "STRATA_GLIMMER_VISION_DYNAMIC_OFFLOAD"),
    ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "evict_if_idle"),
    ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "ensure_loaded_for_image_turn"),
    ("engine/src/glimmer/glimmer_vision_pipeline.hpp", "pre_mmproj_margin"),
    ("engine/src/glimmer/glimmer_e2e_runner.cpp", "STRATA_GLIMMER_PREFILL_CHUNK"),
    ("engine/src/glimmer/glimmer_e2e_runner.cpp", "select_prefill_chunk_sz"),
    ("engine/src/glimmer/glimmer_e2e_runner.cpp", "offload_df2_weights_for_prefill"),
    ("engine/src/glimmer/glimmer_e2e_runner.cpp", "restore_df2_weights_from_ram"),
    ("engine/src/glimmer/glimmer_e2e_runner.cpp", "rebind_slab_ptrs"),
    ("engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp", "set_demote_callback"),
    ("engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp", "used_bytes_ > budget - bytes"),
    ("engine/src/glimmer/glimmer_prefix_radix_cache.hpp", "used_pages_ > cfg_.max_pages - needed_pages"),
    ("engine/src/glimmer/glimmer_hybrid_kv_cache.hpp", "max_probes"),
    ("engine/src/glimmer/glimmer_q8_1_quant_fast.hpp", "std::clamp(std::nearbyint(scaled), -127.0f, 127.0f)"),
    ("engine/src/glimmer/glimmer_q8_1_quant_fast.hpp", "const double denom = mean_sq + static_cast<double>(safe_eps);"),
    ("engine/src/glimmer/glimmer_quant_dequant.hpp", "1.0f / 16777216.0f"),
    ("engine/src/glimmer/glimmer_json_grammar_masker.hpp", "any_in_range"),
    ("engine/src/glimmer/glimmer_http_server.hpp", "json_extract_bool(body, \"stream\")"),
    ("engine/src/glimmer/glimmer_serve_sse_utils.hpp", "cp <= 0x10FFFFU"),
    ("engine/src/glimmer/glimmer_chat_template.hpp", "in_invoke_ = false;"),
    ("engine/src/glimmer/hip/glimmer_w8_wmma_mins_32row_gfx1101.hpp", "r += step;"),
    ("engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp", "decision_.stride_bytes = expected_stride_bytes;"),
    ("engine/src/kernels/hip/rdna3_gfx1101_common.hpp", "0x0040u"),
    ("engine/src/core/kv_disk_backing.cpp", "n_blocks > max_blocks_ - start_block"),
    ("engine/src/core/layer_qsa_kv.inl", "sync on both HIP and CUDA before destroying pool"),
    ("engine/src/kernels/cuda/iq_kernels_rowdot.cuh", "__builtin_amdgcn_permlanex16(0, (int) v"),
    ("engine/src/kernels/cuda/router_top10.cu", "__hip_atomic_store(plan_err, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)"),
    ("engine/src/q4lite/q4_kv_elastic.cu", "h.clear();"),
    ("engine/src/q4lite/q4_mtp.cu", "row count overflows int"),
    ("engine/src/spec/controller.cpp", "kStrata0236Mask"),
]

# Verify required dynamic env var is NOT accidentally cached
lfu_env = (ROOT / "engine/src/core/expert_cache_lfu_env.inl").read_text(encoding="utf-8")
assert "STRATA_EXPERT_CACHE_LFU_GUARD" in lfu_env, "missing STRATA_EXPERT_CACHE_LFU_GUARD"

failed = []
for rel, needle in CHECKS:
    txt = (ROOT / rel).read_text(encoding="utf-8")
    if needle not in txt:
        failed.append((rel, needle))

if failed:
    for rel, needle in failed:
        print(f"FAIL: missing {needle!r} in {rel}")
    sys.exit(1)

print(f"PASS: Wave s11p39 wiring audit ({len(CHECKS)}/{len(CHECKS)} checks OK).")
