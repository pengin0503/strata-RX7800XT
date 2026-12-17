#!/usr/bin/env python3
"""Swift Heretic IQ3_XXS, Linux ROCm (default display, 15360 MiB). One controlled contrast per run.

See docs/SWIFT_Q4LITE_AB.md. --dry-run validates assets and prints the plan without
launching strata. No discovery, profile writes or model defaults from the old suites.
"""
import argparse
import array
from collections import Counter
from contextlib import closing
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import time

if __package__:
    from .swift_vram_profile import (
        DISPLAY_CAP_MIB,
        HEADLESS_CAP_MIB,
        STRIPPED_ENV_KEYS,
        detect as detect_vram,
    )
    from . import swift_late_quality as late_quality
    from .verify_kld_gate import compute_row_kl
    from .swift_spec_depth import SPEC_ARMS, spec_settings, read_speculation, validate_counts
else:
    from swift_vram_profile import (
        DISPLAY_CAP_MIB,
        HEADLESS_CAP_MIB,
        STRIPPED_ENV_KEYS,
        detect as detect_vram,
    )
    import swift_late_quality as late_quality
    from verify_kld_gate import compute_row_kl
    from swift_spec_depth import SPEC_ARMS, spec_settings, read_speculation, validate_counts
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

PLAIN_SPEC = "plain-vs-spec"  # long suite: same build, no drafter vs MTP+suffix
VALID_CAP_MIBS = (DISPLAY_CAP_MIB, HEADLESS_CAP_MIB)
MALL_SAFE_CAP_MIB = 52
# Presence-only flags checked via `getenv(...) != nullptr` in the engine:
# baseline arm MUST leave them unset (None), never "=0".
PRESENCE_ONLY_FLAGS = frozenset({
    "RDNA_KQ_ALL",
    "KV_MAIN_OFF",
    "MOE_DECOUPLED_K1",
    "MOE_DECOUPLED_K2",
})

# (switch, A, B, common prerequisites). Do not assume "off" is the shipped
# default. In particular GDN_COMMIT_SPLIT/COMMIT_BATCH/MTP_MULTI_COPY and
# FUSED_SWIGLU_Q81 are default-on ablations. KQ_ALL tests getenv != nullptr.
DRAFT_PREFILL_ARMS = {"pf-draft-rows", "pf-draft-hc-view"}
MTP_R18_ARMS = {"mtp-kv-no-inject", "mtp-fuse-qkv"}
R18_FIXED_PLACEMENT = MTP_R18_ARMS | {"qsa-identity-rows", "qsa-merge-owner", "pf-qsa-page-wave", "pf-qsa-paged-wave"}
MMVF_TILE2_CONTROLS = {"MMVF_WAVE": "0", "MMVF_ROWS": "0", "MMVF_CHECK": "0"}
HC_EXACT_CONTROLS = {
    "GR_RDNA": "1", "RDNA_GR_STREAM": "0", "RDNA_GR_FINE_UP": "0", "RDNA_GR_UP_PAIR": "0",
    "HC_Q8": "0", "HC_REQ8": "0", "HC_EXACT_FP16": "0", "HC_PERSIST": "0", "QFUSE_HC": "0",
}
HC_R17_T1 = {"hc-input-down-pair", "hc-input-local-q8", "hc-input-down-q8"}
HC_R17_MULTI = {"hc-input-local-q8-multi"}
HC_EXACT_ARMS = HC_R17_T1 | {"hc-up-exact-q8", "hc-up-compact-q8", "hc-fold-once", "hc-input-once"}
HC_INPUT_CONTROLS = {**HC_EXACT_CONTROLS, "HC_EXACT_Q8": "0", "HC_EXACT_Q8_COMPACT": "0",
                     "RDNA_GR_DOWN_PAIR": "0", "RDNA_GR_DOWN_RW": "2",
                     "RDNA_GR_INPUT_DOWN_PAIR": "0", "RDNA_GR_INPUT_UP_Q8": "0"}
HC_R17_CONTROLS = {**HC_INPUT_CONTROLS, "RDNA_GR_INPUT_ONCE": "1"}
MOE_R17_CONTROLS = {
    "PF_DM16": "0", "PREFILL_CPU_SHARE": "0", "PREFILL_LAYER_MAJOR": "0",
    "KVA": "0", "PF_KV_AB_PROBE": "1",
}
MOE_R17_KINDS = {"moe-combine-reuse": ("combine reuse", " dm16=0"),
                 "moe-direct-ids": ("direct IDs", ""), "moe-group-copy-pair": ("group copy pair", "")}
GDN_R17_KINDS = {"gdn-rms-share": "RMS", "gdn-conv-norm-once": "conv norm", "gdn-v-half": "V half", "gdn-direct-out": "direct out", "gdn-causal-p": "causal P", "gdn-factors-once": "factors"}
QSA_R17_ARMS = {"qsa-rope-share", "qsa-index-tail", "qsa-index-wave", "qsa-identity-rows", "pf-qsa-page-wave", "pf-qsa-paged-wave"}
QSA_R17_CONTROLS = {
    "PREFILL_LAYER_MAJOR": "0", "PF_KV_AB_PROBE": "1", "SHELF_QSA_DENSE": "0",
    "PF_QSA_TERMINAL_STATE": "0", "PF_QSA_QUERY_SUFFIX": "0",
}
QSA_PAGE_WAVE_PF_CONTROLS = {
    **QSA_R17_CONTROLS, "KV_ROT": "0", "QSA_FUSE_GATE": "1",
    "HIP_WMMA": "1", "PA_FAST": "0", "PA_TRIM": "2", "PA_RPF": "1",
    "RDNA3_BF16_FA": "0", "PROMPT_ATTN_OLD": "0", "SHELF_QSA_DENSE": "1",
    "QSA_SEL_BATCH": "256", "PF_QSA_SCORE_COMPACT": "0", "KVA": "0", "SELECT_TWO_PASS": "0",
}
QSA_STAGE_ROWS_ARMS = {"pf-qsa-stage-rows": 1, "pf-qsa-stage-q": 2}
QSA_STAGE_ROWS_CONTROLS = {**QSA_PAGE_WAVE_PF_CONTROLS, "PF_KV_PAGED": "0", "KV_HOT_RECENT": "0"}
R18_FIXED_PLACEMENT |= QSA_STAGE_ROWS_ARMS.keys() | {"qsa-index-wave"}
SWIFT_LM_ARMS = {"pf-swift-lm-id8": "PF_SWIFT_ID8", "pf-swift-lm-gate": "PF_SWIFT_LM_GATE"}
LM_PREFILL_CONTROLS = {"PREFILL_LAYER_MAJOR": "1", "LM_HIP": "1", "PREFILL_LM_R": "vram",
                       "PREFILL_LM_TOKENS": "32768", "PREFILL_MMQ": "0", "PF_FUSED": "0"}
H11P_FOLD_ARMS = {"h11p-fold-gu": 2, "h11p-fold-down": 3}
GDN_COMPOSED_ARMS = {
    "gdn-gram-gate": ("Gram gate", ("Gram", "decay", "factors")),
    "gdn-conv-bundle-norm": ("conv bundle", ("conv norm",)),
    "gdn-bundle-inline-gate": ("Gram gate", ("Gram", "decay", "factors", "conv bundle", "conv norm")),
    "gdn-inline-gate-history": ("conv bundle", ("Gram", "decay", "factors", "Gram gate", "conv norm")),
}
H11P_SHORT_PREFIX = {
    "h11p-short-prefix": "narrow",
    "h11p-wide-prefix": "wide",
    "h11p-scale-prefix": "scale",
}
H11P_FOLD_CONTROLS = {
    "PF_FUSED": "1", "PF_MOE_FUSED_DEQUANT": "1", "PF_F16": "2", "PF_DM16": "0",
    "PF_H11P_B_SHORT": "1", "PF_H11P_IQ3_WIDE": "0", "PF_H11P_PAIR_PREFIX": "0",
    "PF_P1A": "0", "PREFILL_CPU_SHARE": "0", "PREFILL_LAYER_MAJOR": "0", "PF_KV_AB_PROBE": "1",
}
STRUCTURAL_PREFILL_ARMS = {*H11P_SHORT_PREFIX, "hc-up-compact-prefill", "lm-qsa-steps", "lm-kv-reuse", "qsa-score-stripe",
                           "qsa-query-suffix", "qsa-terminal-state", "gdn-gram-once", "gdn-decay-once", "ple-key-reuse",
                           "h11p-pair-prefix", *H11P_FOLD_ARMS, "gdn-conv-bundle", *GDN_COMPOSED_ARMS, "moe-route-wave8", *GDN_R17_KINDS, *MOE_R17_KINDS, *QSA_R17_ARMS, *QSA_STAGE_ROWS_ARMS}
GDN_H16_CONTROLS = {
    "GDN_CHUNKED": "1", "GDN_FUSE": "1", "GDN_FUSE_GFX11": "1", "GDN_CHUNKED_MIN": "2048",
    "GDN_MMA": "0", "GDN_CHUNKED_SPLIT": "0", "RDNA3_WMMA_SWIZZLE": "0",
    "PREFILL_LAYER_MAJOR": "0", "KVA": "0", "PF_KV_AB_PROBE": "1",
    "PF_GDN_RMS_SHARE": "0", "PF_GDN_CONV_NORM_ONCE": "0", "PF_GDN_V_HALF": "0", "PF_GDN_DIRECT_OUT": "0", "PF_GDN_CAUSAL_P": "0",
}
Q6_WIDE_ARMS = {"q6-head-wide": 1, "q6-head-wide-pair": 2}
MTP_R26_ARMS = {"mtp-compact-bind", "mtp-share-q81", "mtp-retain-tail"}
QSA_PAGE_WAVE_ARMS = {"qsa-page-wave": 0, "qsa-page-wave-dense": 1}
R26_DECODE_ARMS = Q6_WIDE_ARMS.keys() | MTP_R26_ARMS | QSA_PAGE_WAVE_ARMS.keys()
WIDE_MASK_ARM = "qsa-wide-masks"
MTP_LIVE_ARM = "mtp-attn-live-chunks"
MTP_LIVE_CAP = 32768
PACKED_IDS_ARM = "mtp-q4-packed-ids"
DF2_PREFIX_ARM = "df2-causal-prefix"
DF2_GRID_ARM = "df2-context-grid"
DF2_FINAL_ARM = "df2-final-writes"
DF2_PORT_FLAGS = {"df2-mask-reuse": "DF2_MASK_REUSE", "df2-warm-cap": "DF2_WARM_CAP",
                  DF2_GRID_ARM: "DF2_CONTEXT_GRID", DF2_FINAL_ARM: "DF2_FINAL_WRITES"}
DF2_GRID_CONTROLS = {"DF2_CTX_BATCH": "1", "DF2_CONTEXT_TAIL": "0", "DF2_RING_LOG": "0",
                     "PREFILL_LAYER_MAJOR": "0", "PREFILL_CPU_SHARE": "0", "KVA": "0"}
DF2_ARMS = {DF2_PREFIX_ARM, *DF2_PORT_FLAGS}
DF2_CONTROLS = {"AB_DECODE_PROBE": "1", "HIP_GRAPH": "1", "DF2_ATTN_MODE": "causal",
                "DF2_FORK": "0", "DF2_SELECTOR_REUSE": "0"}
T4_PROB_ARMS = {"mtp-unused-prob", PACKED_IDS_ARM}
PLE_WINDOW_ARM = "ple-window-dedup"
PLE_VERIFY_Q8_ARM = "swift-verify-ple-q8"
MTP_SERIAL_META_ARM = "mtp-serial-meta"
MTP_PREFILL_PACKET_ARMS = {"mtp-prefill-packet-mapped": 1, "mtp-prefill-packet-e4": 0}
PINNED_MTP_ARMS = MTP_R26_ARMS | {MTP_LIVE_ARM, PLE_WINDOW_ARM, MTP_SERIAL_META_ARM} | MTP_PREFILL_PACKET_ARMS.keys()
PINNED_DECODE_ARMS = R26_DECODE_ARMS | PINNED_MTP_ARMS | {WIDE_MASK_ARM, PACKED_IDS_ARM, PLE_VERIFY_Q8_ARM} | DF2_ARMS
Q6_WIDE_CONTROLS = {
    "AB_DECODE_PROBE": "1", "RDNA_Q6K": "1", "RDNA_Q6K_V2": "0",
    "RDNA3_Q6K_HEAD_W32": "0", "RDNA3_Q6K_HEAD_DPP": "0", "RDNA3_NT_MOE_LOAD": "1",
    "Q6_PACKED": "0", "Q6_HEAD_REDUCE": "0", "QFUSE": "0", "QFUSE_HC": "0",
    "NAN_GUARD": "1", "VHEAD_BITPLANE": "0", "VHEAD_BITPLANE_FAST": "0",
    "MMVQ_IL": "0", "HIP_MMVQ_IL": "0", "HIP_MMVQ_IL_RDNA3": "0", "DENSE_I8_TC_MIN_T": "9",
}
MTP_R26_CONTROLS = {
    "AB_DECODE_PROBE": "1", "MTP_DIRECT_ROWS": "0", "QFUSE_HC": "0",
    "MTP_SHARED_BRANCH": "0", "MTP_ROUND_CHAIN": "0", "MTP_ID_ONLY": "0", "MTP_TAIL_RELAY": "0",
    "SPEC_COUPLED": "0", "MTP_FULL_HEAD": "0", "MTP_Q4_PACKED": "0",
    "SHARED_Q8_SWIGLU": "0", "MTP_HIP_GRAPH": "1",
}
QSA_PAGE_WAVE_CONTROLS = {
    "AB_DECODE_PROBE": "1", "QSA_SPLIT_ATTN": "0", "ATTN_PRE75": "0", "ATTN_RDNA3_DPP": "0", "ATTN_LANECELL": "0",
    "UNIVERSAL_KV_MALL_HINT": "0", "QSA_PHOTON_HIP": "0", "ATTN_MERGE_V2": "1",
}
H11P_TAIL_ARM = "h11p-b-tail-zero"
H11P_SCALE_ARM = "h11p-iq3-scale-reuse"
PFG_ARMS = {"pf-shared-pfg": 0, "pf-shared-pfg-padded": 1}
STRUCTURAL_PREFILL_ARMS.update({H11P_TAIL_ARM, H11P_SCALE_ARM, *PFG_ARMS})
PFG_CONTROLS = {
    "PF_GEMM": "1", "PF_SWITCH_MIN_T": "4096", "PF_W16_CACHE_MIB": "0",
    "WMMA_GEMM_V2": "0", "WMMA_GEMM": "0", "RDNA3_WMMA_SWIZZLE": "0",
    "PREFILL_LAYER_MAJOR": "0", "PREFILL_CPU_SHARE": "0", "DEQUANT_SIDE": "0",
    "PF_F16": "0", "PF_KV_AB_PROBE": "1",
}
ARMS = {
    **{arm: (flag, "0", "1", {
        **LM_PREFILL_CONTROLS, "PF_KV_AB_PROBE": "1", "PREFILL_CPU_SHARE": "0", "KVA": "0",
        "PF_KV_PAGED": "0", "PF_LM_QSA_STEPS": "0", "PF_MOE_ROUTE_WAVE8": "0", "PREFILL_LM_TOKENS": "8192",
    }) for arm, flag in SWIFT_LM_ARMS.items()},
    DF2_PREFIX_ARM: ("DF2_CAUSAL_PREFIX", "0", "1", DF2_CONTROLS),
    PLE_VERIFY_Q8_ARM: ("SWIFT_VERIFY_PLE_Q8", "0", "1", {
        "PLE_RAM_DECODE": "0", "PLE_CHECK": "0", "PLE_FUSED_WAIT_COPY": "0",
    }),
    **{arm: (flag, "0", "1", {**DF2_CONTROLS, "DF2_CAUSAL_PREFIX": "0",
         **(DF2_GRID_CONTROLS if arm == DF2_GRID_ARM else {})}) for arm, flag in DF2_PORT_FLAGS.items()},
    **{arm: ("MTP_PREFILL_PACKET", "0", "1", {
        **MTP_R26_CONTROLS, "MTP_BATCH": "0", "MTP_CATCHUP_ALL": "0", "MTP_KV_ONLY_NO_INJECT": "0",
        "MTP_PREFILL_SYNC": str(mapped), "PREFILL_LAYER_MAJOR": "0", "PREFILL_CPU_SHARE": "0", "KVA": "0",
    }) for arm, mapped in MTP_PREFILL_PACKET_ARMS.items()},
    MTP_SERIAL_META_ARM: ("MTP_SERIAL_META", "0", "1", {
        **MTP_R26_CONTROLS, "MTP_DIRECT_ROWS": "1", "MTP_MULTI_COPY": "1", "MTP_BATCH": "0",
        "MTP_CATCHUP_ALL": "0", "MTP_COMPACT_BIND": "0", "MTP_SHARE_Q81": "0", "MTP_RETAIN_SERIAL_TAIL": "0",
    }),
    PACKED_IDS_ARM: ("MTP_SKIP_UNUSED_PROB", "0", "1", {
        **MTP_R26_CONTROLS, "MTP_Q4_PACKED": "1", "MTP_Q4_PACKED_IDS": "1",
        "MTP_Q4_FUSED_ARGMAX": "1", "MTP_Q4_ORDERED": "0", "MTP_CATCHUP_ALL": "0",
        "ARGMAX_ROWS": "1", "MTP_BATCH": "0", "MTP_COMPACT_BIND": "0",
        "MTP_SHARE_Q81": "0", "MTP_RETAIN_SERIAL_TAIL": "0",
    }),
    MTP_LIVE_ARM: ("MTP_ATTN_LIVE_CHUNKS", "0", "1", {
        **QSA_PAGE_WAVE_CONTROLS, **MTP_R26_CONTROLS, "MTP_BATCH": "0",
        "MTP_SHARE_Q81": "0", "MTP_COMPACT_BIND": "0", "MTP_RETAIN_SERIAL_TAIL": "0",
        "MTP_ATTN_LIVE_CHUNKS_TRACE": "0",
    }),
    WIDE_MASK_ARM: ("VERIFY_QSA_WIDE_MASKS", "0", "1", {
        **QSA_PAGE_WAVE_CONTROLS, "QSA_WIDE_MASKS": "0", "VERIFY_QSA_PAGE_WAVE": "0",
        "VERIFY_QSA_DENSE": "0", "TOPK_OLD": "0",
    }),
    **{arm: ("PF_SHARED_PFG", "0", "1", {**PFG_CONTROLS, "PF_PAD": str(pad)})
       for arm, pad in PFG_ARMS.items()},
    **{arm: ("RDNA3_Q6K_HEAD_WIDE", "0", str(mode), Q6_WIDE_CONTROLS) for arm, mode in Q6_WIDE_ARMS.items()},
    "mtp-compact-bind": ("MTP_COMPACT_BIND", "0", "1", {**MTP_R26_CONTROLS, "MTP_SHARE_Q81": "0", "MTP_RETAIN_SERIAL_TAIL": "0"}),
    "mtp-share-q81": ("MTP_SHARE_Q81", "0", "1", {**MTP_R26_CONTROLS, "MTP_COMPACT_BIND": "0", "MTP_RETAIN_SERIAL_TAIL": "0"}),
    "mtp-retain-tail": ("MTP_RETAIN_SERIAL_TAIL", "0", "1", {
        **MTP_R26_CONTROLS, "MTP_SHARE_Q81": "0", "MTP_COMPACT_BIND": "0", "MTP_CATCHUP_ALL": "0",
        "QWEN4_DRAFT_HEAD2": "0", "ARGMAX_ROWS": "1", "MULTI_BLOCK_ARGMAX": "1",
    }),
    **{arm: ("VERIFY_QSA_PAGE_WAVE", "0", "1", {**QSA_PAGE_WAVE_CONTROLS, "VERIFY_QSA_DENSE": str(dense)})
       for arm, dense in QSA_PAGE_WAVE_ARMS.items()},
    H11P_SCALE_ARM: ("PF_H11P_IQ3_SCALE_REUSE", "0", "1", {
        **H11P_FOLD_CONTROLS, "PF_H11P_FOLD": "0", "PF_H11P_IQ3_WIDE": "1", "PF_H11P_B_TAIL_ZERO": "0",
    }),
    H11P_TAIL_ARM: ("PF_H11P_B_TAIL_ZERO", "0", "1", {**H11P_FOLD_CONTROLS, "PF_H11P_FOLD": "0"}),
    **{arm: ("PF_H11P_FOLD", "0", str(mode), H11P_FOLD_CONTROLS) for arm, mode in H11P_FOLD_ARMS.items()},
    **{arm: (None, None, None, {}) for arm in SPEC_ARMS},
    "commit-split": ("GDN_COMMIT_SPLIT", "0", "1", {"GDN_SPLIT": "0", "COMMIT_BATCH": "0"}),
    "gdn-rolling": ("GDN_ROLLING_COMMIT", "0", "1",
                    {"GDN_SPLIT": "0", "GDN_COMMIT_SPLIT": "1", "COMMIT_BATCH": "1", "GDN_FUSE_HISTORY": "0"}),
    "gdn-history": ("GDN_FUSE_HISTORY", "0", "1",
                    {"GDN_SPLIT": "0", "GDN_COMMIT_SPLIT": "1", "COMMIT_BATCH": "1", "GDN_ROLLING_COMMIT": "1"}),
    "gdn-commit-factors": ("GDN_COMMIT_FACTORS", "0", "1",
                           {"GDN_ROLLING_COMMIT": "1", "GDN_FUSE_HISTORY": "1", "COMMIT_BATCH": "1"}),
    "gdn-replay-prefix": ("GDN_REPLAY_PREFIX", "0", "1", {
        "GDN_COMMIT_FACTORS": "1", "GDN_ROLLING_COMMIT": "1", "GDN_FUSE_HISTORY": "1",
        "GDN_COMMIT_SPLIT": "1", "COMMIT_BATCH": "1", "GDN_SPLIT": "0",
    }),
    "terminal-verify-commit": ("TERMINAL_VERIFY_COMMIT", "0", "1", {"GDN_COMMIT_FACTORS": "0"}),
    "shelf-qsa-dense": ("SHELF_QSA_DENSE", "0", "1", {"SHELF_QSA_PROBE": "1"}),
    "shelf-ngram": ("SHELF_NGRAM", "0", "1", {"SHELF_NGRAM_PROBE": "1"}),
    "shelf-periodic": ("SHELF_PERIODIC", "0", "1", {"SHELF_NGRAM_PROBE": "1"}),
    "qsa-prefix": ("QSA_PREFIX", "0", "1", {}),
    "qsa-compact": ("QSA_COMPACT", "0", "1", {"QSA_PREFIX": "1"}),
    "shelf-qsa-wave": ("SHELF_QSA_WAVE", "0", "1", {"QSA_PREFIX": "1"}),
    "qsa-wave-rank": ("QSA_WAVE_RANK", "0", "1", {"QSA_PREFIX": "1", "QSA_COMPACT": "1", "SHELF_QSA_WAVE": "0"}),
    "fetch-rebase": ("FETCH_REBASE", "0", "1", {}),
    "pf-draft-rows": ("PF_DRAFT_ROWS", "0", "1", {"MTP_BATCH": "1", "MTP_BATCH_F16": "1"}),
    "pf-draft-hc-view": ("PF_DRAFT_HC_VIEW", "0", "1", {"MTP_BATCH": "1", "MTP_BATCH_F16": "1"}),
    "mmvf-tile2": ("MMVF_TILE2", "0", "1", MMVF_TILE2_CONTROLS),
    "mmvf-tile2-plain": ("MMVF_TILE2", "0", "1", MMVF_TILE2_CONTROLS),
    "mmvf-index-kq": ("MMVF_INDEX_KQ", "0", "1", {
        "MMVF_WAVE": "0", "MMVF_ROWS": "0", "MMVF_CHECK": "0", "DF_BRANCH": "0",
        "VERIFY_QSA_DENSE": "0", "DEC_BATCH": "1",
    }),
    "guard": ("VERIFY_FUSED_GUARD", "0", "1", {"ARGMAX_ROWS": "1", "NAN_GUARD": "1"}),
    "commit-batch": ("COMMIT_BATCH", "0", "1", {"GDN_SPLIT": "0", "GDN_COMMIT_SPLIT": "1"}),
    "mtp-copy": ("MTP_MULTI_COPY", "0", "1", {}),
    "wait": ("FUSE_WAIT", "0", "1", {}),
    "hits": ("FUSE_HITS", "0", "1", {}),
    "one-token": ("ONE_TOKEN_COMMIT", "0", "1", {}),
    "early-ple": ("VERIFY_EARLY_PLE_FLAG", "1", "2", {"AB_TRACE_EARLY_PLE": "1"}),
    "shared": ("SH_STREAM", "0", "1", {}),
    "mixer": ("SIDE_MIXER", "0", "2", {}),
    "hc": ("QFUSE_HC", "0", "1", {}),
    "lt-warm": ("SWIFT_HIPBLASLT_WARM", "0", "1", {"SWIFT_HIPBLASLT_PROBE": "1"}),
    "q6-head-reduce": ("Q6_HEAD_REDUCE", "0", "1", {
        "RDNA_Q6K": "1", "RDNA_Q6K_V2": "0", "RDNA3_Q6K_HEAD_W32": "0",
        "RDNA3_Q6K_HEAD_DPP": "0", "RDNA3_NT_MOE_LOAD": "1", "Q6_PACKED": "0",
        "QFUSE": "0", "QFUSE_HC": "0", "ARGMAX_ROWS": "1", "MULTI_BLOCK_ARGMAX": "1",
        "NAN_GUARD": "1", "VERIFY_FUSED_GUARD": "1", "VHEAD_BITPLANE": "0", "VHEAD_BITPLANE_FAST": "0",
        "MMVQ_IL": "0", "HIP_MMVQ_IL": "0", "HIP_MMVQ_IL_RDNA3": "0", "DENSE_I8_TC_MIN_T": "9",
    }),
    "q6k": ("RDNA_Q6K", "0", "1", {}),
    "q6k-v2": ("RDNA_Q6K_V2", "0", "1", {"RDNA_Q6K": "1"}),
    "kquant-all": ("RDNA_KQ_ALL", None, "1", {"RDNA_Q6K": "1"}),
    "swiglu": ("FUSED_SWIGLU_Q81", "0", "1", {}),
    "dpp": ("ATTN_RDNA3_DPP", "0", "1", {}),
    # The Q8_0 PLE uses the generic upload branch, not the IQ4_NL compact layout.
    "ple-copy": ("PLE_COPY_STREAM_GENERIC", "0", "1", {"PLE_COMPACT": "0"}),
    "ple-compact-plan": ("PLE_COMPACT_PLAN", "0", "1", {"PLE_PAIR_PAGES": "1", "PLE_INDEXED_JOB_ORDER": "1"}),
    "ple-dense-read": ("PLE_DENSE_READ", "0", "1", {"PLE_COMPACT_PLAN": "1", "PLE_LAZY_COMPACT": "1",
                                                    "PLE_PAIR_PAGES": "1", "PLE_INDEXED_JOB_ORDER": "1"}),
    PLE_WINDOW_ARM: ("R21_PLE_WINDOW_DEDUP", "0", "1", {
        "PLE_BATCH_PREFETCH": "1", "PLE_PARTIAL_PREFETCH": "0", "PLE_RAM_DECODE": "0",
        "PLE_CHECK": "0", "MTP_BATCH": "0",
    }),
    "ple-flight-join": ("PLE_JOIN_INFLIGHT", "0", "1", {"PLE_BATCH_PREFETCH": "1",
                                                        "PLE_PARTIAL_PREFETCH": "1", "PLE_RETIRED_PAGES": "1"}),
    "mtp-lookup-handoff": ("MTP_LOOKUP_HANDOFF", "0", "1", {}),
    "mtp-id-only": ("MTP_ID_ONLY", "0", "1", {"MTP_CATCHUP_ALL": "0"}),
    "mtp-tail-relay": ("MTP_TAIL_RELAY", "0", "1", {"MTP_CATCHUP_ALL": "0"}),
    "ple-q8-transfer": ("PLE_Q8_TRANSFER", "0", "1", {"PLE_TRANSFER_PROBE": "1", "PLE_BATCH": "1",
                                                      "PLE_COPY_STREAM_GENERIC": "1", "PLE_COMPACT": "0"}),
    "ple-q8-image": ("PLE_Q8_IMAGE", "0", "1", {"PLE_Q8_TRANSFER": "1", "PLE_TRANSFER_PROBE": "1",
                                                "PLE_BATCH": "1", "PLE_COPY_STREAM_GENERIC": "1", "PLE_COMPACT": "0"}),
    "ple-q8-groups": ("PLE_Q8_GROUPS", "0", "1", {"PLE_Q8_TRANSFER": "1", "PLE_Q8_IMAGE": "1",
                                                  "PLE_TRANSFER_PROBE": "1", "PLE_BATCH": "1",
                                                  "PLE_COPY_STREAM_GENERIC": "1", "PLE_COMPACT": "0"}),
    "swizzle": ("RDNA3_WMMA_SWIZZLE", "0", "1", {}),
    "dense-fusion": ("FUSE_DENSE_PROJ", "0", "1", {}),
    "dense-t1-pair": ("FUSE_DENSE_T1", "0", "1", {
        "SIDE_MIXER": "0", "DF_BRANCH": "0", "NO_MMVQ_ROWS2": "0", "B6_MMVQ_ROWS": "0",
        "DENSE_I8_TC_MIN_T": "9", "HIP_MMVQ_IL": "0", "HIP_MMVQ_IL_RDNA3": "0", "RDNA_Q6K": "1",
    }),
    "mtp-q4-ordered": ("MTP_Q4_ORDERED", "0", "1",
                       {"MTP_Q4_PACKED": "1", "MTP_Q4_FUSED_ARGMAX": "1"}),
    **{arm: ("PF_H11P_PAIR_PREFIX", "0", "1", {
        **H11P_FOLD_CONTROLS, "PF_H11P_FOLD": "0", "PF_H11P_B_TAIL_ZERO": "0",
        "PF_ROUTE_LOCAL": "1", "PF_H11P_IQ3_WIDE": "0" if reader == "narrow" else "1",
        "PF_H11P_IQ3_SCALE_REUSE": "1" if reader == "scale" else "0",
    }) for arm, reader in H11P_SHORT_PREFIX.items()},
    "h11p-pair-prefix": ("PF_H11P_PAIR_PREFIX", "0", "1", {
        "PF_FUSED": "1", "PF_MOE_FUSED_DEQUANT": "1", "PF_F16": "2",
        "PF_H11P_B_SHORT": "0", "PF_H11P_IQ3_WIDE": "0", "PF_P1A": "0", "PF_DM16": "0",
        "PREFILL_CPU_SHARE": "0", "PREFILL_LAYER_MAJOR": "0", "PF_KV_AB_PROBE": "1",
    }),
    "h11p-iq3-wide": ("PF_H11P_IQ3_WIDE", "0", "1", {
        "PF_FUSED": "1", "PF_MOE_FUSED_DEQUANT": "1", "PF_H11P_B_SHORT": "1",
        "PF_P1A": "0", "PF_DM16": "0", "PREFILL_CPU_SHARE": "0", "PF_KV_AB_PROBE": "1",
    }),
    "hc-up-pair": ("RDNA_GR_UP_PAIR", "0", "1", {
        "GR_RDNA": "1", "RDNA_GR_STREAM": "0", "RDNA_GR_FINE_UP": "0",
        "HC_Q8": "0", "HC_REQ8": "0", "HC_PERSIST": "0", "QFUSE_HC": "0",
    }),
    "hc-up-exact-q8": ("HC_EXACT_Q8", "0", "1", HC_EXACT_CONTROLS),
    "hc-up-compact-q8": ("HC_EXACT_Q8_COMPACT", "0", "1",
                          {**HC_EXACT_CONTROLS, "HC_EXACT_Q8": "0", "RDNA_GR_DOWN_PAIR": "0"}),
    "hc-fold-once": ("RDNA_GR_FOLD_ONCE", "0", "1", {
        **HC_EXACT_CONTROLS, "HC_EXACT_Q8": "0", "HC_EXACT_Q8_COMPACT": "0", "RDNA_GR_DOWN_PAIR": "0",
    }),
    "hc-fold-multi": ("RDNA_GR_FOLD_MULTI", "0", "1", {
        **HC_EXACT_CONTROLS, "HC_EXACT_Q8": "0", "HC_EXACT_Q8_COMPACT": "0",
        "RDNA_GR_DOWN_PAIR": "0", "RDNA_GR_FOLD_ONCE": "0",
    }),
    "hc-input-once": ("RDNA_GR_INPUT_ONCE", "0", "1", {
        **HC_INPUT_CONTROLS, "RDNA_GR_FOLD_ONCE": "1", "RDNA_GR_FOLD_MULTI": "0",
    }),
    "hc-input-multi": ("RDNA_GR_INPUT_ONCE", "0", "1", {
        **HC_INPUT_CONTROLS, "RDNA_GR_FOLD_ONCE": "0", "RDNA_GR_FOLD_MULTI": "1",
    }),
    "hc-input-down-pair": ("RDNA_GR_INPUT_DOWN_PAIR", "0", "1", {
        **HC_R17_CONTROLS, "RDNA_GR_FOLD_ONCE": "1", "RDNA_GR_FOLD_MULTI": "0",
    }),
    "hc-input-down-q8": ("RDNA_GR_INPUT_DOWN_Q8", "0", "1", {
        **HC_R17_CONTROLS, "HC_DOWN_EXACT_LOAD": "1", "RDNA_GR_FOLD_ONCE": "1", "RDNA_GR_FOLD_MULTI": "0",
    }),
    "hc-input-local-q8": ("RDNA_GR_INPUT_UP_Q8", "0", "1", {
        **HC_R17_CONTROLS, "RDNA_GR_FOLD_ONCE": "1", "RDNA_GR_FOLD_MULTI": "0",
        "QFUSE": "1", "QFUSE_HC": "1",
    }),
    "hc-input-local-q8-multi": ("RDNA_GR_INPUT_UP_Q8", "0", "1", {
        **HC_R17_CONTROLS, "RDNA_GR_FOLD_ONCE": "0", "RDNA_GR_FOLD_MULTI": "1",
        "QFUSE": "1", "QFUSE_HC": "1",
    }),
    "hc-up-compact-prefill": ("PF_HC_UPMIX_Q8", "0", "1", {
        **HC_EXACT_CONTROLS, "HC_EXACT_Q8": "0", "HC_EXACT_Q8_COMPACT": "1", "RDNA_GR_DOWN_PAIR": "0",
        "PREFILL_LAYER_MAJOR": "0", "PREFILL_BF16X2": "0", "HC_UPMIX": "1", "HC_UPMIX_CHECK": "0",
        "PF_HC_FUSE": "0", "PF_SWITCH_MIN_T": "0", "PF_KV_AB_PROBE": "1",
    }),
    "lm-qsa-steps": ("PF_LM_QSA_STEPS", "0", "1", LM_PREFILL_CONTROLS),
    "lm-kv-reuse": ("PF_LM_KV_REUSE", "0", "1", {
        **LM_PREFILL_CONTROLS, "PF_KV_PAGED": "0", "KV_HOST_DMA": "1",
        "PF_LM_QSA_STEPS": "0", "SHELF_QSA_DENSE": "0",
    }),
    "qsa-score-stripe": ("PF_QSA_SCORE_STRIPE", "0", "1", {
        "PREFILL_LAYER_MAJOR": "0", "SCORES_THREAD": "0", "PF_KV_AB_PROBE": "1",
    }),
    "qsa-query-suffix": ("PF_QSA_QUERY_SUFFIX", "0", "1", {
        "SHELF_QSA_DENSE": "1", "PREFILL_LAYER_MAJOR": "0", "PREFILL_BF16X2": "0",
        "WMMA_GEMM": "1", "WMMA_BF16": "1", "WMMA_GEMM_V2": "0", "RDNA3_WMMA_SWIZZLE": "0",
        "WMMA_UNSLOTH": "0", "HIP_PROMPT_F16": "0", "QSA_SEL_BATCH": "256",
        "PF_QSA_SCORE_COMPACT": "0", "PF_KV_AB_PROBE": "1",
    }),
    "qsa-terminal-state": ("PF_QSA_TERMINAL_STATE", "0", "1", {
        "PREFILL_CPU_SHARE": "0", "PREFILL_LAYER_MAJOR": "0", "PF_KV_PAGED": "0",
        "PF_KV_AB_PROBE": "1", "KVA": "0", "SELECT_TWO_PASS": "0", "SHELF_QSA_DENSE": "0",
        "PREFILL_BF16X2": "0", "PF_W16_CACHE_MIB": "0",
    }),
    "gdn-gram-once": ("PF_GDN_GRAM_ONCE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0",
    }),
    "gdn-decay-once": ("PF_GDN_DECAY_ONCE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_GRAM_ONCE": "0",
    }),
    "qsa-rope-share": ("PF_QSA_ROPE_SHARE", "0", "1", {
        **QSA_R17_CONTROLS, "QSA_FUSE_NR": "1", "PF_QSA_PAIR_RELOAD": "0",
        "PF_QSA_INDEX_TAIL": "0", "ROPE_TABLE": "0",
    }),
    "qsa-index-wave": ("SWIFT_QSA_INDEX_WAVE", "0", "1", {
        **QSA_R17_CONTROLS, "PF_QSA_ROPE_SHARE": "0", "INDEXER_PER_TOKEN": "0",
        "KVA": "0", "ROPE_TABLE": "0",
    }),
    "qsa-index-tail": ("PF_QSA_INDEX_TAIL", "0", "1", {
        **QSA_R17_CONTROLS, "PF_QSA_ROPE_SHARE": "0",
    }),
    "qsa-merge-owner": ("QSA_MERGE_OWNER", "0", "1", {
        "ATTN_MERGE_V2": "1", "QSA_PHOTON_HIP": "0",
    }),
    **{arm: ("PA_STAGE_ROWS", str(mode - 1), str(mode), QSA_STAGE_ROWS_CONTROLS)
       for arm, mode in QSA_STAGE_ROWS_ARMS.items()},
    "pf-qsa-page-wave": ("PF_QSA_PAGE_WAVE", "0", "1", {**QSA_PAGE_WAVE_PF_CONTROLS, "PF_KV_PAGED": "0"}),
    "pf-qsa-paged-wave": ("PF_QSA_PAGE_WAVE", "0", "1", {
        **QSA_PAGE_WAVE_PF_CONTROLS, "PF_KV_PAGED": "1", "PF_KV_PAGE_CANDIDATES": "1", "KV_HOST_DMA": "1",
    }),
    "qsa-identity-rows": ("PF_QSA_IDENTITY_ROWS", "0", "1", {
        **QSA_R17_CONTROLS, "PF_KV_PAGED": "0", "KV_ROT": "0", "QSA_FUSE_GATE": "1",
        "HIP_WMMA": "1", "PA_FAST": "0", "PA_TRIM": "2", "PA_RPF": "1",
        "RDNA3_BF16_FA": "0", "PROMPT_ATTN_OLD": "0", "KV_HOT_RECENT": "0",
    }),
    "gdn-rms-share": ("PF_GDN_RMS_SHARE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "1", "PF_GDN_GRAM_ONCE": "0",
    }),
    "gdn-conv-norm-once": ("PF_GDN_CONV_NORM_ONCE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0", "PF_GDN_GRAM_ONCE": "0",
    }),
    "gdn-v-half": ("PF_GDN_V_HALF", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0", "PF_GDN_GRAM_ONCE": "0",
    }),
    "gdn-causal-p": ("PF_GDN_CAUSAL_P", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0", "PF_GDN_GRAM_ONCE": "1",
    }),
    "gdn-direct-out": ("PF_GDN_DIRECT_OUT", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0", "PF_GDN_GRAM_ONCE": "0",
    }),
    "gdn-factors-once": ("PF_GDN_FACTORS_ONCE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "1", "PF_GDN_GRAM_ONCE": "1",
    }),
    "gdn-gram-gate": ("PF_GDN_GRAM_GATE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_CONV_BUNDLE": "0", "PF_GDN_GRAM_ONCE": "1",
        "PF_GDN_DECAY_ONCE": "1", "PF_GDN_FACTORS_ONCE": "1",
    }),
    "gdn-conv-bundle-norm": ("PF_GDN_CONV_BUNDLE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_CONV_NORM_ONCE": "1", "PF_GDN_GRAM_GATE": "0",
        "PF_GDN_GRAM_ONCE": "0", "PF_GDN_DECAY_ONCE": "0", "PF_GDN_FACTORS_ONCE": "0",
    }),
    "gdn-bundle-inline-gate": ("PF_GDN_GRAM_GATE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_CONV_BUNDLE": "1", "PF_GDN_CONV_NORM_ONCE": "1",
        "PF_GDN_GRAM_ONCE": "1", "PF_GDN_DECAY_ONCE": "1", "PF_GDN_FACTORS_ONCE": "1",
    }),
    "gdn-inline-gate-history": ("PF_GDN_CONV_BUNDLE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_GRAM_GATE": "1", "PF_GDN_CONV_NORM_ONCE": "1",
        "PF_GDN_GRAM_ONCE": "1", "PF_GDN_DECAY_ONCE": "1", "PF_GDN_FACTORS_ONCE": "1",
    }),
    "gdn-conv-bundle": ("PF_GDN_CONV_BUNDLE", "0", "1", {
        **GDN_H16_CONTROLS, "PF_GDN_DECAY_ONCE": "0", "PF_GDN_GRAM_ONCE": "0",
    }),
    "moe-route-wave8": ("PF_MOE_ROUTE_WAVE8", "0", "1", {
        **MOE_R17_CONTROLS, "PF_MOE_COMBINE_REUSE": "0", "PF_MOE_DIRECT_IDS": "0",
        "PF_MOE_GROUP_COPY_PAIR": "0", "PF_FUSED": "0",
    }),
    "moe-group-copy-pair": ("PF_MOE_GROUP_COPY_PAIR", "0", "1", {
        **MOE_R17_CONTROLS, "PF_MOE_COMBINE_REUSE": "0", "PF_MOE_DIRECT_IDS": "0", "PF_FUSED": "0", "GROUP_COPY": "0",
    }),
    "moe-combine-reuse": ("PF_MOE_COMBINE_REUSE", "0", "1", {
        **MOE_R17_CONTROLS, "PF_MOE_DIRECT_IDS": "0",
    }),
    "moe-direct-ids": ("PF_MOE_DIRECT_IDS", "0", "1", {
        **MOE_R17_CONTROLS, "PF_MOE_COMBINE_REUSE": "0", "PF_FUSED": "0", "GROUP_COPY": "0",
    }),
    "ple-key-reuse": ("PF_PLE_KEY_REUSE", "0", "1", {
        "PREFILL_LAYER_MAJOR": "0", "PF_KV_AB_PROBE": "1",
    }),
    "mtp-direct-rows": ("MTP_DIRECT_ROWS", "0", "1", {"MTP_CATCHUP_ALL": "0"}),
    "mtp-round-chain": ("MTP_ROUND_CHAIN", "0", "1",
                        {"MTP_DIRECT_ROWS": "1", "MTP_CATCHUP_ALL": "0", "MTP_HIP_GRAPH": "1"}),
    "mtp-kv-no-inject": ("MTP_KV_ONLY_NO_INJECT", "0", "1", {
        **HC_EXACT_CONTROLS, "RDNA_GR_DOWN_PAIR": "0", "MTP_BATCH": "0", "MTP_PREFILL_SYNC": "1",
        "MTP_FUSE_QKV": "0",
    }),
    "mtp-fuse-qkv": ("MTP_FUSE_QKV", "0", "1", {
        "FUSE_DENSE_T1": "1", "RDNA_Q6K": "1", "MTP_KV_ONLY_NO_INJECT": "0",
        "Q8_WAVE": "0", "Q8_PACKED": "0", "MMVQ_NT_WEIGHTS": "0",
        "MTP_ID_ONLY": "0", "MTP_ROUND_CHAIN": "0", "MTP_TAIL_RELAY": "0", "MTP_SKIP_UNUSED_PROB": "0",
        "SIDE_MIXER": "0", "DF_BRANCH": "0", "DENSE_I8_TC_MIN_T": "9",
        "HIP_MMVQ_IL": "0", "HIP_MMVQ_IL_RDNA3": "0",
    }),
    "mtp-unused-prob": ("MTP_SKIP_UNUSED_PROB", "0", "1", {
        "MTP_ID_ONLY": "0", "MTP_TAIL_RELAY": "0", "MTP_ROUND_CHAIN": "0", "MTP_CATCHUP_ALL": "0",
        "ARGMAX_ROWS": "1",
    }),
    "gdn-register-l2": ("PF_GDN_REG_L2", "0", "1", {
        "GDN_CONVL2": "1", "GDN_FUSE": "0", "PF_KV_AB_PROBE": "1",
    }),
    "autosam": ("MTP_AUTOSAM", "0", "1", {"MTP_AUTOSAM_MIN_MATCH": "4"}),
    "topk-mid": ("SWIFT_TOPK_MID", None, "6", {"VERIFY_DEVICE_HITS": "1"}),
    "topk-mass": ("SWIFT_TOPK_MASS", None, "0.92", {"VERIFY_DEVICE_HITS": "1"}),
    "resident-router": ("SWIFT_RESIDENT_MARGIN", None, "0.125", {"VERIFY_DEVICE_HITS": "1"}),
    "nibble-layer": ("HIP_NIBBLE_LAYER", None, "0", {}),
    "kv-paged-prefill": ("PF_KV_PAGED", "0", "1", {"KV_HOST_DMA": "1", "PF_KV_AB_PROBE": "1"}),
    "kv-page-candidates": ("PF_KV_PAGE_CANDIDATES", "0", "1",
                           {"PF_KV_PAGED": "1", "KV_HOST_DMA": "1", "PF_KV_AB_PROBE": "1"}),
    "qsa-score-slab": ("PF_QSA_SCORE_COMPACT", "0", "1", {"PF_KV_AB_PROBE": "1"}),
    "qsa-pair-reload": ("PF_QSA_PAIR_RELOAD", "0", "1", {"QSA_FUSE_NR": "1"}),
    "kv-hot": ("KV_HOT_RECENT", None, "8192", {"KV_HOT_SINK": "16"}),
    "kv-cold-q4": ("KV_COLD_Q4", None, "1", {"KV_HOT_RECENT": "8192", "KV_HOT_SINK": "16"}),
    "compute-profile": (None, None, None, {}),
    "mall-cold": ("L2_PF", "0", "2", {
        "SWIFT_MALL_COLD": "1",
        "SWIFT_MALL_TRACE": "1",
        "VERIFY_DEVICE_HITS": "1",
        "L2_PF_MIB": str(MALL_SAFE_CAP_MIB),
    }),
    "q4-head": (None, None, None, {"MTP_Q4_PACKED": "0"}),
    "q4-packed": ("MTP_Q4_PACKED", "0", "1", {}),
    "profile": (None, None, None, {}),
}
# Keep the exact raw Q6 reducer active on *both* sides. Isolate the
# 27-owner loads first, then rows per Wave32, bias correction, and lane exchange.
Q6_LAYOUT_ARMS = {"q6-reduce-wide": 1, "q6-reduce-compact": 2, "q6-reduce-bias": 3,
                  "q6-reduce-permlane": 4}
for _arm, _layout in Q6_LAYOUT_ARMS.items():
    ARMS[_arm] = ("Q6_HEAD_REDUCE_LAYOUT", str(_layout - 1), str(_layout),
                  {**ARMS["q6-head-reduce"][3], "Q6_HEAD_REDUCE": "1"})
# Ordered baseline/candidate selectors. The plain selector emits no marker.
QSA_SELECTORS = {
    "qsa-prefix": (None, "prefix"),
    "qsa-compact": ("prefix", "compact"),
    "shelf-qsa-wave": ("prefix", "shelf-wave"),
    "qsa-wave-rank": ("compact", "wave-rank"),
}
PARTIAL_DEVICE_HITS_ARMS = {"topk-mid", "topk-mass", "resident-router", "mall-cold"}
PAGED_KV_ARMS = {"kv-paged-prefill", "kv-page-candidates", "pf-qsa-paged-wave"}
STREAMED_KV_ARMS = {"lm-kv-reuse", "kv-hot", "kv-cold-q4", "qsa-identity-rows"} | PAGED_KV_ARMS
PLAIN_ONLY_ARMS = {"qsa-merge-owner", "dense-t1-pair", "hc-up-pair", "mmvf-tile2-plain", "q6-head-reduce"} | Q6_LAYOUT_ARMS.keys() | HC_EXACT_ARMS | STRUCTURAL_PREFILL_ARMS | Q6_WIDE_ARMS.keys() | QSA_PAGE_WAVE_ARMS.keys() | {WIDE_MASK_ARM, PLE_VERIFY_Q8_ARM}
ISOLATED_MTP_ARMS = {"mtp-q4-ordered", "mtp-direct-rows", "mtp-round-chain",
                    "gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi",
                    "hc-input-multi", "mtp-unused-prob", *HC_R17_MULTI}
PREFILL_LAYOUT_ARMS = {"qsa-score-slab"} | PAGED_KV_ARMS
COMPUTE_WRAPPER = Path(__file__).with_name("RUN-WITH-GFX1101-COMPUTE-PROFILE.sh")
LIMIT = 0.006
FIXED_T3_ARMS = {"mtp-id-only", "mtp-tail-relay"}
ISOLATED_MTP_ARMS |= FIXED_T3_ARMS | MTP_R18_ARMS | PINNED_MTP_ARMS | T4_PROB_ARMS

_LT_LAUNCH_RE = re.compile(
    r"^prefill gemm: Swift Lt launch warmed=([01]) dtype=(b?f16) "
    r"T=([1-9]\d*) N=([1-9]\d*) K=([1-9]\d*) solution=(\d+)$",
    re.M,
)
_MIX_S_RE = re.compile(r"mix[-_. ]?s\b|mix[-_. ]?s_", re.I)
_MIX_S_META_RE = re.compile(r"mix[-_. ]?s\b", re.I)
_STRATA_MIX_RE = re.compile(r"strata[-_]mix", re.I)
_PLE_Q8_RE = re.compile(r"ple[-_]q8_0\.gguf$", re.I)
_PROMPT_SPLIT_RE = re.compile(r"[\s,]+")
_CARD_RE = re.compile(r"card\d+")
_GPU_PROFILE_RE = re.compile(r"^GPU profile (\d+) -> (\d+) -> \1", re.M)
_MALL_CTA_RE = re.compile(r"Swift MALL 128B CTAs: touched=(\d+) all_hits=(\d+) ready=(\d+) invalid=(\d+)")
_ROUTER_STATS = re.compile(
    r"^route-resident: margin=0\.125 ranks=7-8 windows T<=8 \(decode\): "
    r"tail_nonres=(\d+) swaps=(\d+) \([\d.]+%\) nonres_entries before=(\d+) after=(\d+)$",
    re.M,
)
SSD_SCOPE = ("No measured prefill expert file bytes or resident/decode file blobs, no system swap "
             "activity or endpoint usage. System pgmajfault is diagnostic only, including startup "
             "and other processes. Not physical I/O telemetry; deliberate PLE reads are not expert spill.")
_KV_STREAM_RE = re.compile(r"KV streaming: (\d+) of (\d+) cells per QSA layer in VRAM")
_KV_COLD_RE = re.compile(r"KV cold Q4_64: (\d+) bytes saved in this host layer, (\d+) bytes pinned")


def clean_env():
    return {k: v for k, v in os.environ.items()
            if not k.startswith("STRATA_") and k not in STRIPPED_ENV_KEYS}


def arm_env(arm, cap_mib=DISPLAY_CAP_MIB):
    require(not isinstance(cap_mib, bool) and cap_mib in VALID_CAP_MIBS,
            f"invalid VRAM cap: {cap_mib} (expected {DISPLAY_CAP_MIB} display or {HEADLESS_CAP_MIB} headless)")
    # Long-suite contrasts use the same controlled environment for both sides.
    flag, a, b, extra = (None, None, None, {}) if arm in {"binary", PLAIN_SPEC} else ARMS[arm]
    if flag in PRESENCE_ONLY_FLAGS:
        require(a is None, f"presence-only flag {flag} must be unset (None) in baseline arm A, not {a!r}")
    for key, val in extra.items():
        if key in PRESENCE_ONLY_FLAGS:
            require(val != "0", f"presence-only flag {key} must not be set to '0'")
    base = {"HIP_SAFE_CAP_MIB": str(cap_mib), "NATIVE_ROUTER_256": "1",
            "HC_Q8": "0", "KV_FP8": "0", **extra}
    envs = []
    for value in (a, b):
        merged = dict(base)
        if flag is not None:
            if value is None:
                merged.pop(flag, None)
            else:
                merged[flag] = value
        if merged.get("L2_PF_MIB") is not None:
            try:
                mall_mib = int(str(merged["L2_PF_MIB"]).strip())
            except ValueError as exc:
                raise ValueError(f"invalid STRATA_L2_PF_MIB: {merged['L2_PF_MIB']!r}") from exc
            require(0 <= mall_mib <= MALL_SAFE_CAP_MIB,
                    f"STRATA_L2_PF_MIB={mall_mib} exceeds safe MALL cap {MALL_SAFE_CAP_MIB} MiB")
        envs.append({"STRATA_" + k: v for k, v in merged.items() if v is not None})
    return envs


def plain_mode(a, side):
    return a.arm in PLAIN_ONLY_ARMS or (a.arm == PLAIN_SPEC and side == "A")


def pcie_fetch_rate(text, *, timed=True):
    value = counter(text, r"pcie experts +(\d+\.\d+) distinct experts per layer read over PCIe "
                          r"\(share 256/256 of the misses\)$")
    rate = float(value)
    require(math.isfinite(rate) and (not timed or rate > 0), "no measurable PCIe experts for fetch-rebase")
    return rate


def measured_candidate_dispatch(arm, side, diagnostic, draft):
    """Validate the arm's launch or completion evidence, not GPU parity."""
    if arm == PLE_VERIFY_Q8_ARM:
        gpu = native_gpu_evidence(diagnostic, required=True)
        prefix = "strata verify: Swift packed Q8_0 PLE active:"
        receipts = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        expected = [prefix + " 2176 bytes/token vs 8192 FP32"] if side == "B" else []
        require(receipts == expected, "missing or unexpected packed Swift verifier PLE route")
        return dict(gpu=gpu, bytes_per_row=2176 if side == "B" else 8192)
    if arm == "qsa-merge-owner":
        marker = "strata qsa decode: merge owner "
        lines = [line for line in diagnostic.splitlines() if line.startswith(marker)]
        require(lines == [marker + f"mode={int(side == 'B')} rows=1 heads=16 cap_chunks=33 min_live_chunks=32"],
                "unexpected or missing T1 long QSA merge launch")
        return True
    if arm == "mtp-fuse-qkv":
        prefix = "strata mtp: single-row QKV "
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(lines == [prefix + f"mode={int(side == 'B')} K=512 V=512 Q=8192"],
                "missing or unexpected completed single-row MTP QKV dispatch")
        return True
    if arm in {"hc-input-once", "hc-input-multi"} | HC_R17_T1 | HC_R17_MULTI:
        multi = arm == "hc-input-multi" or arm in HC_R17_MULTI
        r17 = arm in HC_R17_T1 | HC_R17_MULTI
        widths = (2, 3) if multi else (1,)
        def witnessed(prefix):
            valid = {f"{prefix} gfx1101 2048x256 T={t} layers=40 halves=80": t for t in widths}
            lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
            require(len(lines) == len(set(lines)) and all(line in valid for line in lines),
                    "unexpected HC input/fold geometry or duplicate evidence")
            return sorted(valid[line] for line in lines)
        folded = witnessed("strata HC fold multi:" if multi else "strata HC fold once:")
        shared = witnessed("strata HC input once:")
        require(widths[-1] in folded and shared == (folded if side == "B" or r17 else []),
                "HC input reuse did not match the executed fold widths")
        if r17:
            if arm == "hc-input-down-q8":
                require([line for line in diagnostic.splitlines() if line.startswith("strata HC Down exact Q8:")] ==
                        ["strata HC Down exact Q8: prepared 80 matrices, +178257920 bytes residency"],
                        "HC Down Q8 mirror or matched residency is missing")
            kind = {"hc-input-down-pair": "down pair", "hc-input-down-q8": "Down Q8"}.get(arm, "local Q8")
            require(witnessed(f"strata HC input {kind}:") == (shared if side == "B" else []),
                    "HC R17 candidate did not cover every shared-input width")
        return folded
    if arm == "hc-fold-multi":
        prefix = "strata HC fold multi:"
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        valid = {f"{prefix} gfx1101 2048x256 T={t} layers=40 halves=80": t for t in (2, 3)}
        require(len(lines) == len(set(lines)) and all(line in valid for line in lines),
                "unexpected HC fold multi window, geometry or duplicate evidence")
        widths = sorted(valid[line] for line in lines)
        require(not widths if side == "A" else 3 in widths, "missing or unexpected executed HC fold multi T3")
        return widths
    if arm == "hc-fold-once":
        prefix = "strata HC fold once:"
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        expected = prefix + " gfx1101 2048x256 T=1 layers=40 halves=80"
        require(lines == ([expected] if side == "B" else []), "missing or unexpected complete HC fold-once dispatch")
        return bool(lines)
    if arm in Q6_LAYOUT_ARMS:
        prefix = "strata Q6 head reduce:"
        mode = Q6_LAYOUT_ARMS[arm] - int(side == "A")
        marker = prefix + " gfx1101 2048x248320 T=1 rows=" + ("32", "32 layout=1", "160 layout=2", "160 layout=3", "160 layout=4")[mode]
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(lines == [marker], "missing, repeated or mismatched Q6 reduction layout")
        return True
    if arm == "q6-head-reduce":
        prefix = "strata Q6 head reduce:"
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(lines == ([prefix + " gfx1101 2048x248320 T=1 rows=32"] if side == "B" else []),
                "unexpected or missing Q6 head reduction")
        return bool(lines)
    if arm in HC_EXACT_ARMS:
        exact, compact = "strata HC Up exact Q8:", "strata HC Up compact Q8:"
        if arm == "hc-up-compact-q8":
            expected = [compact + " prepared 80 matrices, omitted 335544320 canonical bytes, "
                        "resident 178257920 bytes, prefill view 4194304 bytes",
                        compact + " prefill BF16 restore"]
        else:
            expected = [exact + " prepared 80 matrices, +178257920 bytes residency"]
        expected.append(exact + " gfx1101 2048x256 T=1")
        lines = [line for line in diagnostic.splitlines() if line.startswith((exact, compact))]
        # Graph capture may select a decode kernel before prefill has run.
        # Both execution paths are independently witnessed; preparation is first.
        good = not lines if side == "A" else (lines[:1] == expected[:1] and sorted(lines[1:]) == sorted(expected[1:]))
        require(good, "unexpected or missing exact HC Up residency, prefill or decode dispatch")
        return bool(lines)
    if arm == "dense-t1-pair":
        marker = "strata dense T1: fused 2048x(8192+4096) gfx1101"
        lines = [line for line in diagnostic.splitlines() if line.startswith("strata dense T1:")]
        require(lines == ([marker] if side == "B" else []), "unexpected or missing dense T1 dispatch")
        return bool(lines)
    if arm == "mtp-q4-ordered":
        mode = "ordered" if side == "B" else "fused"
        marker = f"strata mtp: packed Wave32 {mode} projection rows={draft}"
        lines = [line for line in diagnostic.splitlines()
                 if re.match(r"strata mtp: packed Wave32 (?:ordered|fused) projection", line)]
        require(lines == [marker], "unexpected or missing Q4 packed MTP projection dispatch")
        return mode
    if arm == "h11p-iq3-wide":
        lines = [line for line in diagnostic.splitlines() if line.startswith("strata prefill: h11p IQ3 wide")]
        require(bool(lines) == (side == "B"), "unexpected or missing H11P IQ3 wide dispatch")
        reached = []
        for line in lines:
            match = re.fullmatch(r"strata prefill: h11p IQ3 wide \((\d+) routed rows, gate/up (-?\d+), down (-?\d+)\)", line)
            require(match, "malformed H11P IQ3 wide dispatch")
            rows, gu, down = map(int, match.groups())
            require(rows >= 32768 and {gu, down} <= {-1, 18, 21} and {gu, down} != {-1},
                    "invalid H11P IQ3 wide workload or type")
            reached.append({"routed_rows": rows, "gate_up_type": gu, "down_type": down})
        return reached
    if arm in {"mmvf-tile2", "mmvf-tile2-plain", "mmvf-index-kq"}:
        prefix, geometry = (("strata mmvf index KQ:", "2048x(128+512)") if arm == "mmvf-index-kq"
                            else ("strata mmvf tile2:", "2048x256"))
        widths = (1,) if arm == "mmvf-tile2-plain" else (1, 3)
        expected = {f"{prefix} {geometry} T={t} gfx1101": t for t in widths}
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(bool(lines) == (side == "B") and len(lines) == len(set(lines))
                and all(line in expected for line in lines), f"unexpected or missing {arm} dispatch")
        return sorted(expected[line] for line in lines)
    if arm in DRAFT_PREFILL_ARMS:
        prefix = f"strata prefill: STRATA_{ARMS[arm][0]}="
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(lines, "missing draft row dispatch")
        schedule = []
        for line in lines:
            match = re.fullmatch(prefix + r"([01]) rows=(\d+) batches=(\d+)", line)
            require(match and int(match[1]) == (side == "B"), "unexpected draft row dispatch")
            rows, batches = int(match[2]), int(match[3])
            require(rows >= 64 and 1 <= batches <= (rows + 63) // 64, "invalid draft row geometry")
            schedule.append([rows, batches])
        return schedule
    if arm == "mtp-round-chain":
        lines = diagnostic.splitlines()
        require(lines.count("strata mtp: direct residual rows") == 1, "fixed pair requires direct residual rows")
        pairs = [line for line in lines if line.startswith("strata mtp: fixed pair")]
        marker = "strata mtp: fixed pair published drafts=2 graphs=1"
        require(pairs == ([marker] if side == "B" else []), "unexpected or missing fixed pair publication")
        return bool(pairs)
    if arm in {"hc-up-pair", "mtp-direct-rows", "fetch-rebase"}:
        marker = {"fetch-rebase": "strata fetch rebase: gfx1101 staged expert tiles",
                  "hc-up-pair": "strata HC Up pair: gfx1101 2048x256 UC32 T=1",
                  "mtp-direct-rows": "strata mtp: direct residual rows"}[arm]
        prefix = marker.rsplit(":", 1)[0] + ":" if arm != "mtp-direct-rows" else marker
        lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        require(lines == ([marker] if side == "B" else []), f"unexpected or missing {arm} dispatch")
        return bool(lines)
    if arm == "gdn-register-l2":
        active, width, channels, hk, hv = map(int, counter(
            diagnostic, r"strata prefill: gfx1101 GDN register L2 active=([01]) T=(\d+) C=(\d+) HK=(\d+) HV=(\d+)$"))
        require(active == (side == "B") and width >= 4096 and (channels, hk, hv) == (8192, 16, 32),
                "unexpected GDN register L2 path or geometry")
        return {"active": bool(active), "tokens": width, "geometry": [channels, hk, hv]}
    return None


def h11p_schedule(diagnostic, prompt_tokens):
    pattern = r"strata prefill: h11p short B staging \((\d+) routed rows, gate/up (\d+), down (\d+)\)"
    rows, gu, down = map(int, counter(diagnostic, pattern + "$"))
    require(rows > 0, "H11P short B reached no routed rows")
    return dict(first_short_b=[rows, gu, down], chunks=prefill_chunk_shape(diagnostic, prompt_tokens))


def _h11p_batch_receipts(text, prompt_tokens, *, kind, mode, gu_types, down_types, minimum, fp4=False):
    prefix = f"strata prefill: h11p {kind} "
    batches = []
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([0-3]) rows=(\d+) begin=(\d+) end=(\d+) gu=(\d+) down=(\d+)", line)
        require(m, f"malformed H11P {kind} receipt")
        actual, rows, begin, end, gu, down = map(int, m.groups())
        require(actual == mode and minimum <= rows <= 8 * (prompt_tokens - 1)
                and 0 <= begin < end <= 256 and end - begin <= 128
                and ((gu in gu_types and down in down_types) or (fp4 and gu == down == 40)),
                f"invalid H11P {kind} route or expert span")
        batches.append([rows, begin, end, gu, down])
    require(batches, f"no actual H11P {kind} batches")
    return dict(chunks=prefill_chunk_shape(text, prompt_tokens), batches=sorted(batches))


def h11p_pair_prefix_evidence(text, side, prompt_tokens):
    # Same supported pairs as h11p_takes_pair with fused dequant enabled.
    gu_types = {12, 13, 16, 17, 18, 21, 22, 23, 42}
    return _h11p_batch_receipts(text, prompt_tokens, kind="pair prefix", mode=int(side == "B"),
                                gu_types=gu_types, down_types=gu_types | {6, 7, 8, 20},
                                minimum=1, fp4=True)


def h11p_short_prefix_evidence(text, arm, side, prompt_tokens, pairs):
    reader = H11P_SHORT_PREFIX[arm]
    prefix = "strata prefill: h11p short prefix "
    require(all(line.startswith(prefix + reader + " ") for line in text.splitlines() if line.startswith(prefix)),
            "mixed or partial H11P short-prefix product dispatch")
    schedule = _h11p_batch_receipts(text, prompt_tokens, kind="short prefix " + reader, mode=int(side == "B"),
                                    gu_types={18, 21}, down_types={18, 21}, minimum=32768)
    eligible = [8 * rows for rows in schedule["chunks"] if rows >= 4096]
    entries, tiles = map(int, counter(text, r"strata prefill: CTA-local fused MoE routing "
                                     r"\((\d+) entries, 256 experts, (\d+) tiles\)$"))
    require(eligible and entries == eligible[0] and tiles == min(128, (entries + 1023) // 1024),
            "unexpected H11P short-prefix grouping workload")
    # Expert ranges may split at transfer boundaries. Match multiplicity
    # by chunk size, eligible tensor pair and expert, not just one marker.
    expected = Counter((n, gu, down, e) for n in eligible for gu, down in pairs for e in range(256))
    got = Counter((n, gu, down, e) for n, begin, end, gu, down in schedule["batches"] for e in range(begin, end))
    require(got == expected, "incomplete or repeated H11P short-prefix batches")
    return schedule


def h11p_fold_evidence(text, side, prompt_tokens, mode):
    return _h11p_batch_receipts(text, prompt_tokens, kind="fold", mode=mode if side == "B" else 0,
                                gu_types={18, 21}, down_types={18, 21}, minimum=32768)


def h11p_scale_evidence(text, side, prompt_tokens):
    return _h11p_batch_receipts(text, prompt_tokens, kind="IQ3 scale reuse", mode=int(side == "B"),
                                gu_types={18, 21}, down_types={18, 21}, minimum=32768)


def mtp_kv_injection_evidence(text, side, prompt_tokens):
    prefix = "strata mtp: K/V-only injection "
    rows, pos = [], 0
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) pos=(\d+) rows=(\d+)", line)
        require(m, "malformed MTP K/V-only injection receipt")
        mode, start, count = map(int, m.groups())
        require(mode == (side == "B") and start == pos and 0 < count <= prompt_tokens - 1 - pos,
                "MTP K/V-only comparison changed the live interval")
        rows.append(count)
        pos += count
    require(rows and pos == prompt_tokens - 1, "missing completed MTP fallback Prefill rows")
    return rows


def fixed_t3_evidence(arm, side, diagnostic, totals, *, timed):
    prefix = "strata mtp fixed T3: "
    lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
    windows = totals["rounds"] - 1
    require(totals["drafts"] == 2 * windows, "not a fixed-width T3 run")
    require(len(lines) == int(side == "B"), "unexpected or missing fixed T3 execution")
    if side == "A":
        return None
    mode = "ids" if arm == "mtp-id-only" else "relay"
    match = re.fullmatch(prefix + mode + r" rows=95324 neural=(\d+) probes=(\d+) relays=(\d+) accepted=(\d+)", lines[0])
    require(match, "invalid fixed T3 execution")
    neural, probes, relays, accepted = map(int, match.groups())
    require(neural + relays == totals["drafts"] and accepted <= relays <= probes <= windows
            and 2 * accepted <= totals["accepted"], "inconsistent fixed T3 evidence")
    require(probes == 0 if mode == "ids" else not timed or relays > 0, "no isolated fixed T3 work deletion")
    return dict(neural=neural, probes=probes, relays=relays, accepted=accepted)


def check_native_gpu(device):
    require(isinstance(device, str) and re.fullmatch(
        r"0: (?:AMD )?Radeon RX 7800 XT \(gfx1101(?::[a-z0-9_]+[+-])*\)", device, re.I),
        "expected a single native HIP GPU 0: Radeon RX 7800 XT (gfx1101)")
    return device


def native_gpu_evidence(diagnostic, *, required=False):
    # Stock diagnostics may include resource messages starting with GPU.
    # A native device declaration starts with its numbered slot.
    devices = re.findall(r"^strata generate: GPU ([-+0-9?].*)$", diagnostic, re.M)
    require(devices or not required, "missing native GPU dispatch evidence")
    if not devices:
        return None
    require(len(devices) == 1, "expected a single native HIP GPU 0: Radeon RX 7800 XT (gfx1101)")
    return check_native_gpu(devices[0])


def _one_receipt(text, prefix, fields):
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == 1, f"missing or duplicate {prefix.strip()} receipt")
    match = re.fullmatch(re.escape(prefix) + fields, lines[0])
    require(match, f"malformed {prefix.strip()} receipt")
    return match.groups()


def r26_decode_evidence(arm, side, diagnostic):
    treatment = side == "B"
    if arm in Q6_WIDE_ARMS:
        prefix = "strata Q6 head wide:"
        found = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
        mode = Q6_WIDE_ARMS[arm] if treatment else 0
        require(found and all(line == f"{prefix} mode={mode} rows=248320 T=1" for line in found),
                "missing or mixed raw Q6_K full-logit T1 route")
        return {"mode": mode, "rows": 248320, "width": 1}
    if arm in QSA_PAGE_WAVE_ARMS:
        mode, dense, rows, layers = map(int, _one_receipt(
            diagnostic, "strata verify: QSA page Wave32 ", r"mode=([01]) dense=([01]) rows=(\d+) layers=(\d+)"))
        require((mode, dense, rows, layers) == (int(treatment), QSA_PAGE_WAVE_ARMS[arm], 1, 10),
                "missing complete matched T1 page-Wave32 replay")
        return {"mode": mode, "dense": dense, "rows": rows, "layers": layers}
    if arm == "mtp-retain-tail":
        marker = "strata mtp: retained serial residual with fused publication"
        require([line for line in diagnostic.splitlines() if line.startswith("strata mtp: retained serial residual")]
                == ([marker] if treatment else []), "missing retained-tail fused publication or baseline used it")
        return {"fused_publication_observed": treatment}
    if arm == "mtp-compact-bind":
        mode, rows, size, borrowed = map(int, _one_receipt(
            diagnostic, "strata mtp: compact bind ", r"mode=([01]) rows=(\d+) logits=(\d+) borrowed_inverse=([01])"))
        require((mode, rows, size, borrowed) == (int(treatment), 95324, 1143888 if treatment else 2979840, 0),
                "missing compact MTP bind or unexpected full head, layout or owner")
        return {"mode": mode, "rows": rows, "logits": size, "borrowed_inverse": borrowed}
    if arm == "mtp-share-q81":
        mode, count, discarded = map(int, _one_receipt(
            diagnostic, "strata mtp: shared routed Q8_1 ", r"mode=([01]) rows=1 completed=(\d+) ineligible=(\d+)"))
        require(mode == int(treatment) and count > 0 and discarded == 0,
                "missing eligible completed serial MTP Q8_1 route")
        return {"mode": mode, "completed": count}
    raise ValueError(f"not an R26 decode arm: {arm}")


def qsa_wide_masks_evidence(diagnostic, side, context):
    mode, rows, layers, pitch = map(int, _one_receipt(
        diagnostic, "strata verify: QSA wide masks ", r"mode=([01]) rows=(\d+) layers=(\d+) pitch=(\d+)"))
    require((mode, rows, layers, pitch) == (int(side == "B"), 1, 10, context // 4 + 2)
            and 33792 < pitch <= 262146,
            "QSA wide masks did not replay the intended exact wide selector for all ten layers")
    return {"mode": mode, "rows": rows, "layers": layers, "pitch": pitch}


def mtp_live_attention_evidence(diagnostic, side, totals):
    mode, cap, groups, heads, completed, ineligible = map(int, _one_receipt(
        diagnostic, "strata mtp: live attention chunks ",
        r"mode=([01]) cap=(\d+) groups=(\d+) heads=(\d+) completed=(\d+) ineligible=(\d+)"))
    # groups is the candidate geometry on both sides, not a stock grid counter.
    require((mode, cap, groups, heads) == (int(side == "B"), MTP_LIVE_CAP, 120, 2)
            and totals["width"] == 3 and completed == totals["drafts"] == 2 * (totals["rounds"] - 1)
            and completed > 0 and ineligible == 0,
            "MTP live attention did not complete the intended serial capped-grid schedule")
    return {"mode": mode, "cap": cap, "groups": groups, "heads": heads, "completed": completed}


def mtp_serial_meta_evidence(diagnostic, side, totals):
    prefix = "strata mtp: serial metadata "
    lines = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
    require(lines and totals["width"] == 3 and totals["drafts"] == 2 * (totals["rounds"] - 1)
            and totals["drafts"] > 0, "serial metadata needs completed fixed two-draft MTP rounds")
    mode = int(side == "B")
    rows = set()
    for line in lines:
        m = re.fullmatch(re.escape(prefix) + r"mode=([01]) rows=([123]) neural=2 copy_nodes=([12])", line)
        require(m and int(m[1]) == mode and int(m[3]) == 2 - mode and int(m[2]) not in rows,
                "unexpected, missing or mixed serial-metadata route")
        rows.add(int(m[2]))
    return dict(front_rows=sorted(rows), copy_nodes=2 - mode, gpu=native_gpu_evidence(diagnostic, required=True))


def candidate_pair(arm, a, b):
    if arm in DF2_ARMS:
        require(all(a[k] == b[k] for k in ("speculation", "accepted_per_round", "df2_prefix_route")),
                "DFlash2 pair changed draft ID/probability digest, acceptance, placement or completed route")
    if arm == PLE_VERIFY_Q8_ARM:
        require(a["measured_candidate_dispatch"]["gpu"] == b["measured_candidate_dispatch"]["gpu"]
                and a["speculation"] == b["speculation"],
                "packed verifier PLE compared different GPUs or verify schedules")
    if arm in SWIFT_LM_ARMS:
        require(a["swift_lm"] == b["swift_lm"], "Swift LM compared different grids or devices")
    if arm == DF2_GRID_ARM:
        require(a["df2_context_grid"]["rows"] == b["df2_context_grid"]["rows"],
                "DFlash2 context grid compared different row counts")
    if arm in MTP_PREFILL_PACKET_ARMS:
        before, after = a["mtp_prefill_packet"], b["mtp_prefill_packet"]
        require(all(before[k] == after[k] for k in ("gpu", "mapped", "rows")),
                "MTP compact packet compared different prefill layouts")
    if arm == MTP_SERIAL_META_ARM:
        before, after = a["mtp_serial_meta"], b["mtp_serial_meta"]
        require(all(before[k] == after[k] for k in ("gpu", "front_rows")),
                "serial metadata compared different GPUs or accepted front widths")
    if arm == PLE_WINDOW_ARM:
        before, after = a["ple_window"], b["ple_window"]
        require(before["gpu"] == after["gpu"] and before["requests"] == after["requests"] + after["saved"],
                "R21 requires matched GPUs and saved rows accounting for the entire request delta")
    if arm == PACKED_IDS_ARM:
        require(a["unused_draft_probability"] == b["unused_draft_probability"],
                "packed Q4 IDs compared different GPU modes or draft schedules")
    if arm == MTP_LIVE_ARM:
        require(all(a["mtp_live_attention_route"][k] == b["mtp_live_attention_route"][k]
                    for k in ("gpu", "cap", "heads", "completed")),
                "MTP live attention compared different GPU modes or completed draft schedules")
    if arm == WIDE_MASK_ARM:
        require(a["qsa_wide_masks_route"]["gpu"] == b["qsa_wide_masks_route"]["gpu"],
                "wide selector compared different GPU modes")
    if arm in R26_DECODE_ARMS:
        require(a["r26_decode_route"]["gpu"] == b["r26_decode_route"]["gpu"],
                "R26 decode compared different GPU modes")
    if arm == "mtp-share-q81":
        require(a["r26_decode_route"]["completed"] == b["r26_decode_route"]["completed"],
                "MTP Q8_1 compared different completed routes")
    if arm == "mtp-kv-no-inject":
        require(a["mtp_kv_injection"] == b["mtp_kv_injection"], "MTP fallback grouping differs across A/B")
    if arm in DRAFT_PREFILL_ARMS:
        require(a["measured_candidate_dispatch"] == b["measured_candidate_dispatch"],
                "unmatched draft row schedule")
    if arm == "h11p-iq3-wide":
        require(a["h11p_schedule"] == b["h11p_schedule"], "unmatched H11P short-B route or prefill chunk shape")
    if arm == "gdn-register-l2":
        require(a["gdn_conv_schedule"] == b["gdn_conv_schedule"],
                "unmatched GDN register L2 geometry or prefill chunks")
    if arm == "gdn-replay-prefix":
        require(a["gdn_replay_prefix"]["commits"] == b["gdn_replay_prefix"]["commits"],
                "GDN replay changed the number of recorded commits")
    if arm in {"hc-input-once", "hc-input-multi"} | HC_R17_T1 | HC_R17_MULTI:
        require(a["measured_candidate_dispatch"] == b["measured_candidate_dispatch"],
                "HC input reuse comparison did not use the same fold widths")
    if arm == "terminal-verify-commit":
        require(a["terminal_verify_commit"] == b["terminal_verify_commit"],
                "terminal state comparison changed the last verified window")
    # Relay deliberately changes proposal 1; retain exact committed
    # logits and IDs but judge the actual new acceptance separately.
    if arm in ISOLATED_MTP_ARMS and arm != "mtp-tail-relay":
        require(all(a[k] == b[k] for k in ("speculation", "accepted_per_round", "draft_sources")),
                f"{arm} changed neural proposals or acceptance distribution")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    # Reuse the same storage even for multi-GiB assets. A short read can
    # occur before EOF; never hash the stale tail of the previous block.
    with path.open("rb", buffering=0) as stream:
        buf = memoryview(bytearray(min(256 << 10, max(1, os.fstat(stream.fileno()).st_size))))
        while n := stream.readinto(buf):
            digest.update(buf[:n])
    return digest.hexdigest()


def lt_launches(text, side):
    # A table load alone proves nothing: WMMA, workspace fallback or stale
    # calibration may bypass Lt. Require successful live calls with the same
    # algorithms in both processes. T is the actual token count, not a bucket.
    found = _LT_LAUNCH_RE.findall(text)
    require(found, "no successful Swift hipBLASLt dispatch: check calibration, device and WMMA overrides")
    if side == "A":
        require(all(w == "0" for w, *_ in found), "baseline used warm cache")
    else:
        require(any(w == "1" and n in ("2048", "8192", "512") for w, _, _, n, _, _ in found),
                "no warmed Swift target projection launched")
    return sorted({f"{dtype} {t} {n} {k} {solution}" for _, dtype, t, n, k, solution in found})


def ple_transfer(text, side, tokens, *, image=False, groups=False):
    """Verify the actual layouts submitted to the batched consumer, including short FP32 tails."""
    image = image or groups
    indexed = {}
    for line in text.splitlines():
        if "strata PLE groups:" not in line:
            continue
        marker = re.fullmatch(
            r"strata PLE groups: offset=(\d+) tokens=(\d+) distinct=(\d+) indexed=(\d+)", line)
        require(marker and groups and side == "B", "unexpected or malformed PLE group dispatch")
        start, count, distinct, calls = map(int, marker.groups())
        require(start not in indexed and count >= 4096 and 0 < distinct <= 2 * count * 7 // 8 and calls > 0,
                "invalid PLE group dictionary or duplicate dispatch")
        indexed[start] = count, distinct, calls
    require(not groups or side == "A" or indexed, "no PLE group reuse in eligible chunks")
    chunks = []
    offset = 0
    for line in text.splitlines():
        if "strata PLE transfer:" not in line:
            continue
        match = re.fullmatch(
            r"strata PLE transfer: offset=(\d+) tokens=(\d+) direct_q8=1 batch=1 side=1 "
            r"packed=([01]) bytes=(\d+) early=([01]) host_wait_us=(\d+)", line)
        require(match, "malformed or inactive Swift PLE transfer")
        start, count, packed, size, early, wait = map(int, match.groups())
        require(start == offset and 0 < count <= 16384 and offset + count <= tokens,
                "invalid PLE transfer chunk coverage")
        covered, distinct, calls = indexed.pop(start, (count, 0, 0))
        expected = 8 * count + distinct * 1088 if distinct else count * (2176 if packed else 8192)
        require(covered == count and packed == ((image or side == "B") and count >= 4096) and size == expected,
                "wrong PLE transfer layout or payload")
        chunks.append(dict(offset=start, tokens=count, packed=packed, bytes=size, early=early, host_wait_us=wait))
        if groups:
            chunks[-1].update(distinct=distinct, indexed=calls)
        offset += count
    require(not indexed and offset == tokens and any(c["tokens"] >= 4096 for c in chunks),
            "missing or incomplete eligible PLE transfer")
    if image:
        packed_chunks = [chunk for chunk in chunks if chunk["packed"]]
        markers = [line for line in text.splitlines() if "strata PLE image:" in line]
        require(len(markers) == len(packed_chunks), "missing or extra PLE image dispatch")
        for chunk, line in zip(packed_chunks, markers, strict=True):
            marker = re.fullmatch(
                r"strata PLE image: offset=(\d+) tokens=(\d+) native=([01]) f16=([01]) low=([01]) "
                r"expanded=(\d+) fused=(\d+)", line)
            require(marker, "malformed PLE image evidence")
            start, count, native, f16, low, expanded, fused = map(int, marker.groups())
            require(start == chunk["offset"] and count == chunk["tokens"] and not (f16 and low),
                    "inconsistent PLE image layout or coverage")
            require(0 < expanded + fused <= count and (expanded == 0 if groups or side == "B" else fused == 0),
                    "wrong PLE image dispatch")
            if groups and chunk["distinct"]:
                require(chunk["indexed"] == fused, "partial indexed PLE image coverage")
            chunk.update(native=native, f16=f16, low=low, expanded=expanded, fused=fused)
    return chunks


def ranking(path, *, learned=False):
    """Check the STRP v1 pairs and inverse table written by write_expert_profile."""
    N = 40 * 256
    require(path.is_file() and not path.is_symlink() and 24 <= path.stat().st_size <= 24 + 8 * N,
            f"missing or invalid profile: {path}")
    data = path.read_bytes()
    magic, version, layers, experts, slots, count = struct.unpack_from("<4s5I", data)
    require((magic, version, layers, experts) == (b"STRP", 1, 40, 256) and 0 < count <= slots <= N,
            "expected a Swift STRP v1 profile (40 layers x 256 experts)")
    require(not learned or count == N, "incomplete learned ranking")
    end = 24 + count * 4
    require(len(data) == end + N * 4 or (not learned and len(data) == end), "invalid STRP length")
    inverse = [-1] * N
    pairs = list(struct.iter_unpack("<HH", data[24:end]))
    for rank, (layer, expert) in enumerate(pairs):
        require(layer < 40 and expert < 256, "out-of-range STRP pair")
        i = layer * 256 + expert
        require(inverse[i] == -1, "duplicate STRP pair")
        inverse[i] = rank
    if len(data) > end:
        require(data[end:] == struct.pack(f"<{N}i", *inverse), "invalid STRP inverse table")
    return pairs


_STAMP_FULL_READ_LIMIT = 65536
_STAMP_SAMPLE_BYTES = 4096


def _stamp_content_digest(path, info):
    if not stat.S_ISREG(info.st_mode):
        return ""
    size = info.st_size
    if size == 0:
        return ""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as fh:
        if size <= _STAMP_FULL_READ_LIMIT:
            h.update(fh.read())
        else:
            h.update(fh.read(_STAMP_SAMPLE_BYTES))
            fh.seek(size // 2)
            h.update(fh.read(_STAMP_SAMPLE_BYTES))
            fh.seek(max(0, size - _STAMP_SAMPLE_BYTES))
            h.update(fh.read(_STAMP_SAMPLE_BYTES))
    return h.hexdigest()


def input_stamp(path):
    info = path.stat()
    return (
        info.st_size,
        info.st_mtime_ns,
        info.st_dev,
        info.st_ino,
        info.st_ctime_ns,
        _stamp_content_digest(path, info),
    )


def input_hash(path, stamp, cache):
    """Reuse only within one in-process suite with a pinned file identity."""
    if cache is not None and path in cache:
        original, digest = cache[path]
        require(stamp == original == input_stamp(path), f"input changed during suite: {path}")
        return digest
    digest = sha(path)
    if cache is not None:
        require(input_stamp(path) == stamp, f"input changed while hashing: {path}")
        cache[path] = stamp, digest
    return digest


def cached_projection(kind, path, stamp, cache, read):
    """Read a small validation result once per suite, never reuse across replacements."""
    if cache is None:
        return read()
    key = kind, path
    if key in cache:
        original, result = cache[key]
        require(stamp == original == input_stamp(path), f"input changed during suite: {path}")
        return result
    result = read()
    require(stamp == input_stamp(path), f"input changed while checking: {path}")
    cache[key] = stamp, result
    return result


def draft_count(path, vocab):
    data = path.read_bytes()
    require(0 < len(data) <= vocab * 4 and len(data) % 4 == 0, "invalid draft vocab length")
    ids = array.array("i", data)
    if sys.byteorder != "little":
        ids.byteswap()
    require(len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < vocab, "invalid draft vocab")
    return len(ids)


def gguf_header(path, stamp, cache):
    """Suite-local, read-only projection. No tokenizer arrays or tensor data."""
    if cache is not None and path in cache:
        original, header = cache[path]
        require(stamp == original == input_stamp(path), f"input changed during suite: {path}")
        return header
    header = GGUFFile(path, keep_metadata=lambda k:
                      k in ("general.name", "general.architecture", "qwen4exp.context_length")
                      or k.startswith("qwen4exp.rope.scaling."))
    if cache is not None:
        require(stamp == input_stamp(path), f"input changed while reading header: {path}")
        cache[path] = stamp, header
    return header


def inplace_assets(a):
    pack = Path(a.pack)
    df2 = getattr(a, "df2_pack", None)
    drafter = [df2] if df2 is not None else [Path(a.mtp) / f for f in ("dense.txt", "dense.bin", "experts.txt", "experts.bin")]
    return [a.native, a.ple, a.profile, a.vocab,
            *(pack / f for f in ("index.txt", "dense.bin", "native_experts.txt")), *drafter]


def no_packed_override(pack):
    packed = Path(pack) / "experts.bin"
    require(not packed.exists() and not packed.is_symlink(),
            "packed expert override: in-place A/B requires no pack/experts.bin")
    rotated = Path(pack) / "hadamard.txt"
    require(not rotated.exists() and not rotated.is_symlink(),
            "Hadamard expert overrides are not part of this single-shard receipt")


def native_expert_rows(path, stamp, cache):
    return cached_projection("native expert index", path, stamp, cache,
                             lambda: tuple(tuple(line.split()) for line in path.read_text().splitlines()
                                           if line and not line.startswith("#")))


def validate_inplace(a, target, rows, stamps, hash_cache, header_cache=None):
    no_packed_override(a.pack)
    root = a.receipt_root.resolve()
    receipt = a.inplace_receipt
    manifest = cached_projection("in-place receipt", receipt, stamps[receipt], header_cache,
                                 lambda: json.loads(receipt.read_text())["inputs_sha256"])
    require(isinstance(manifest, dict), "expected inputs_sha256 object in receipt")
    expected_hashes = {}
    for path in inplace_assets(a):
        real = path.resolve()
        require(real.is_relative_to(root), f"asset outside receipt root: {path}")
        key = real.relative_to(root).as_posix()
        expected = manifest.get(key)
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                f"missing receipt SHA-256: {key}")
        expected_hashes[path] = expected

    # Never interleave storage reads by default. On a sufficiently fast
    # source overlap only the two independent full-file SHA streams. The
    # worker owns no shared cache and is joined before any engine launches.
    if getattr(a, "parallel_input_hash", False) and not any(
            p in (hash_cache or {}) for p in (a.native, a.ple)):
        from concurrent.futures import ThreadPoolExecutor
        if hash_cache is None:
            hash_cache = {}
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(sha, a.ple)
            input_hash(a.native, stamps[a.native], hash_cache)
            ple_digest = future.result()
        require(input_stamp(a.ple) == stamps[a.ple], "input changed while hashing PLE")
        hash_cache[a.ple] = stamps[a.ple], ple_digest
    digests = {}
    for path, expected in expected_hashes.items():
        actual = input_hash(path, stamps[path], hash_cache)
        require(actual == expected, f"receipt digest mismatch: {path}")
        digests[path] = actual
    index = a.pack / "native_experts.txt"
    native_stamp = stamps[a.native]
    cached_projection(("in-place geometry", a.native, native_stamp), index, stamps[index], header_cache,
                      lambda: validate_expert_geometry(a.native, native_stamp[0], target, rows))
    return digests


def validate_expert_geometry(native, native_size, target, rows):
    tensors = {t.name: t for t in target.tensors}
    require(len(tensors) == len(target.tensors), "duplicate GGUF tensor name")
    used = []
    packed_off = 0
    expert_count = None
    for layer, row in enumerate(rows):
        require(len(row) == 8 or (len(row) == 9 and row[-1] == native.name),
                "in-place receipt accepts only a single native GGUF shard")
        require(int(row[3]) == packed_off, f"noncontiguous expert index at layer {layer}")
        sizes, shapes = [], []
        for role, type_col, off_col in (("gate", 1, 5), ("up", 1, 6), ("down", 2, 7)):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            t = tensors[name]
            require(len(t.shape) == 3 and all(dim > 0 for dim in t.shape), f"invalid expert shape: {name}")
            experts = t.shape[2]
            if expert_count is None:
                expert_count = experts
            require(experts == expert_count, f"expert count changed: {name}")
            n = t.expected_bytes()
            off = target.data_start + t.offset
            require(off == int(row[off_col]), f"index/offset mismatch: {name}")
            require(n is not None and n > 0 and n % experts == 0 and t.offset >= 0
                    and off + n <= native_size, f"invalid expert payload span: {name}")
            require(t.type_id == int(row[type_col]), f"index/type mismatch: {name}")
            used.append((off, off + n))
            sizes.append(n)
            shapes.append(t.shape)
        require(shapes[0] == shapes[1] and shapes[2][:2] == shapes[0][:2][::-1],
                f"gate/up/down shape mismatch at layer {layer}")
        require(sum(sizes) == int(row[4]) * expert_count, f"expert blob size mismatch at layer {layer}")
        packed_off += sum(sizes)
    used.sort()
    require(all(right <= next_left for (_, right), (next_left, _) in zip(used, used[1:])),
            "overlapping expert payload spans")


def input_files(a, prompts, candidate=None):
    """Declared assets for the runner and read-only campaign inspector."""
    if getattr(a, "inplace_receipt", None):
        files = [a.binary, *inplace_assets(a), a.inplace_receipt, *prompts]
    else:
        files = [a.binary, *inplace_assets(a), *prompts,
                 *(Path(a.pack) / f for f in ("experts.bin", "experts.bin.src.json", "conversions.json"))]
    if getattr(a, "candidate_binary", None):
        files.append(a.candidate_binary)
    if candidate:
        files.append(candidate)
    if getattr(a, "lt_tuning", None):
        files.append(a.lt_tuning)
    return files


def require_session3_controls(a, arm):
    if getattr(a, "session3_controls", False):
        require(arm not in PARTIAL_DEVICE_HITS_ARMS | set(SPEC_ARMS) | {"compute-profile", PLAIN_SPEC}
                and getattr(a, "expert_cache_slots", None) is None,
                "Session 3 controls conflict with this A/B arm/profile/cache policy")
        require(getattr(a, "mtp_expert_layout", "q4-0") == "q4-k"
                and getattr(a, "inplace_receipt", None),
                "Session 3 controls require a pinned in-place pack and Q4_K MTP")


def matched_env(a, cap):
    require_session3_controls(a, a.arm)
    envs = dict(zip("AB", arm_env(a.arm, cap)))
    if getattr(a, "decode_wall_receipt", False):
        for env in envs.values():
            env["STRATA_DECODE_WALL_RECEIPT"] = "1"
    if getattr(a, "session3_controls", False):
        for env in envs.values():
            env.update(STRATA_VRAM_FIT_MODE="cap", STRATA_HIP_GRAPH="1", STRATA_VERIFY_DEVICE_HITS="1",
                       STRATA_PREFILL_CPU_SHARE="0")
    return envs


def require_df2_q4_layout(path, size, *, grid=False, final_writes=False):
    # A pinned hash identifies the pack but not its tensor formats. The
    # runtime's summary can say Q4 if just one projection used Q4. Verify
    # the small DF2P v1 index; never read or unpack the tensor payload here.
    bad = "DF2P Q4_0 layout requires all Swift drafter projections and both Q4_0 codebooks"
    with path.open("rb") as stream:
        header = stream.read(12)
        require(len(header) == 12, bad)
        magic, version, length = struct.unpack("<4sII", header)
        require(magic == b"DF2P" and version == 1 and 0 < length <= 1 << 20 and 12 + length < size, bad)
        raw = stream.read(length)
    require(len(raw) == length and raw.isascii(), bad)
    config, tensors = {}, {}
    ended = False
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        if not fields:
            continue
        require(not ended, bad)
        if fields == ["end"]:
            ended = True
        elif fields[0] == "cfg":
            require(len(fields) == 3 and fields[1] not in config, bad)
            config[fields[1]] = fields[2]
        else:
            require(len(fields) == 7 and fields[0] == "t" and fields[1] not in tensors
                    and fields[2] in ("f32", "q4_0")
                    and all(re.fullmatch(r"[0-9]{1,20}", x) for x in fields[3:]), bad)
            rows, cols, start, nbytes = map(int, fields[3:])
            dtype = fields[2]
            expected = rows * cols * 4 if dtype == "f32" else rows * (cols // 32) * 18
            require(rows > 0 and cols > 0 and (dtype != "q4_0" or cols % 32 == 0)
                    and 0 < nbytes == expected and start % 256 == 0 and 12 + length + start + nbytes <= size, bad)
            tensors[fields[1]] = (dtype, cols)
    require(ended and config.get("layers") in set(map(str, range(1, 9)))
            and all(config.get(k) == v for k, v in (("hidden", "2048"), ("heads", "16"),
                                                   ("kv_heads", "2"), ("head_dim", "128"), ("rank", "256"))), bad)
    if grid or final_writes:
        taps = config.get("taps", "").split(",")
        require(config["layers"] == "5" and config.get("inter") == "6144" and config.get("vocab") == "248320"
                and len(taps) == 5 and len(set(taps)) == 5
                and all(re.fullmatch(r"[0-9]{1,2}", t) and 0 <= int(t) < 40 for t in taps),
                "this contrast needs the 5-layer Swift DFlash2 drafter and five target taps")
    if final_writes:
        require(config.get("conv_group", "16") == "16", "DFlash2 final writes needs conv_group 16")
    matrices = {"fc.weight", "candidate_selector.hidden_projection.weight"}
    for i in range(int(config["layers"])):
        matrices.update(f"layers.{i}.{name}.weight" for name in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            "attention_conv.kernel_projection", "mlp_conv.kernel_projection"))
    require(all(tensors.get(name, (None,))[0] == "q4_0" for name in matrices)
            and all(tensors.get(f"candidate_selector.{name}_codebook") == ("q4_0", 256)
                    for name in ("predecessor", "successor")), bad)


def validate_assets(a, prompts, arm=None, candidate=None, *, hash_cache=None, header_cache=None):
    require_session3_controls(a, arm)
    require(arm not in {"mtp-direct-rows", "mtp-round-chain"}
            or (getattr(a, "mtp_expert_layout", None) == "q4-k" and getattr(a, "inplace_receipt", None)),
            "direct MTP rows use the pinned Session 3 native Q4_K MTP and Swift pack")
    if arm in QSA_SELECTORS:
        require(8192 <= a.max_context // 4 + 2 <= 11264, f"{arm} needs register<11> stride 8192..11264")
    pack, mtp = a.pack, a.mtp
    df2_pack = getattr(a, "df2_pack", None)
    df2_cap = getattr(a, "df2_cap", None)
    df2 = arm in DF2_ARMS
    if df2:
        require(df2_pack is not None and df2_cap in (4, 6) and mtp is None
                and getattr(a, "inplace_receipt", None) and not getattr(a, "session3_controls", False),
                "DFlash2 contrast needs --df2-pack, --df2-cap 4|6, a pinned in-place pack and no --mtp/Session 3")
    else:
        require(mtp is not None and df2_pack is None and df2_cap is None,
                "MTP assets required outside the DFlash2 contrast; no DFlash2 overrides")
    candidate_binary = getattr(a, "candidate_binary", None)
    require((arm == "binary") == bool(candidate_binary), "binary comparison requires exactly two executables")
    binaries = [a.binary, candidate_binary] if candidate_binary else [a.binary]
    files = input_files(a, prompts, candidate)
    lt_tuning = getattr(a, "lt_tuning", None)
    inplace = getattr(a, "inplace_receipt", None)
    require(bool(inplace) == bool(getattr(a, "receipt_root", None)),
            "--inplace-receipt and --receipt-root are required together")
    require(not getattr(a, "parallel_input_hash", False) or inplace,
            "--parallel-input-hash requires --inplace-receipt")
    if inplace:
        no_packed_override(pack)
    for f in files:
        require(f.is_file() and f.stat().st_size, f"missing or empty: {f}")
        require((inplace and f == a.ple) or all(not _MIX_S_RE.search(str(p)) for p in (f, f.resolve())),
                f"not a Swift asset: {f}")
    stamps = {f: input_stamp(f) for f in files}

    def ranked(path):
        # A symlink to the original inode may preserve stat() identity.
        require(not path.is_symlink(), f"missing or invalid profile: {path}")
        return cached_projection("ranking", path, stamps[path], header_cache, lambda: ranking(path))

    prior = ranked(a.profile)
    if candidate:
        require(prior != ranked(candidate), "identical expert rankings")
    if lt_tuning:
        rows = [line.split() for line in lt_tuning.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        require(rows and len(rows[0]) == 3 and rows[0][0] in
                ("STRATA_HIPBLASLT_TUNING_V1", "STRATA_HIPBLASLT_TUNING_V2")
                and rows[0][1] == "gfx1101" and rows[0][2].isdigit(),
                "need a gfx1101 hipBLASLt calibration file")
        require(any(len(row) >= 6 and row[0] in ("bf16", "f16") and row[1] == row[3]
                    and row[1] in ("8192", "4096", "2048", "512") and row[2] == "2048"
                    for row in rows[1:]), "missing calibrated Swift N x 2048 projections")
    for binary in binaries:
        require(os.access(binary, os.X_OK), f"binary is not executable: {binary}")
        require(not any(_STRATA_MIX_RE.search(name) for name in (binary.name, binary.resolve().name)),
                "use the native Swift strata executable, not strata-mix")
    binary_hashes = {}
    if candidate_binary:
        binary_hashes = {b: input_hash(b, stamps[b], hash_cache) for b in binaries}
        require(len(set(binary_hashes.values())) == 2, "need two distinct executable SHA-256 digests")
    require(a.native.resolve() != a.ple.resolve(), "need separate native and PLE assets")
    require(inplace or "swift" in str(a.native).lower(), "use an explicitly Swift-named native path")
    require(_PLE_Q8_RE.search(a.ple.name), "expected PLE-Q8_0.gguf")
    ple = gguf_header(a.ple, stamps[a.ple], header_cache)
    tables = [t for t in ple.tensors if t.name == "per_layer_token_embd.weight"]
    require(len(tables) == 1 and tables[0].type_id == 8, "not a Q8_0 PLE table")
    table = tables[0]
    # Match PleTable::open for q4_lite: 2048 / 16 = 128 components, not
    # the older geometry's 160. A standalone table fills the data section.
    require(len(table.shape) == 2 and table.shape[0] == 128 and table.shape[1] > 0,
            "expected 128-wide Swift Q8_0 PLE rows")
    size = table.expected_bytes()
    available = a.ple.stat().st_size - ple.data_start
    require(size == table.shape[1] * 136 and table.offset + size <= available
            and (len(ple.tensors) > 1 or (table.offset == 0 and size == available)),
            "Swift Q8_0 PLE payload length mismatch")
    target = gguf_header(a.native, stamps[a.native], header_cache)
    require(not _MIX_S_META_RE.search(str(target.metadata.get("general.name", ""))),
            "unexpected mix-s metadata")
    target_types = cached_projection("target tensor types", a.native, stamps[a.native], header_cache,
                                     lambda: {t.name: t.type_id for t in target.tensors})
    if arm in Q6_WIDE_ARMS:
        require(target_types.get("output.weight") == 14, "head-wide contrast requires a raw Q6_K output.weight")
    if arm in ("q6k", "q6k-v2", "kquant-all"):
        kinds = (12, 13) if arm == "kquant-all" else (14,)
        require(any(t.type_id in kinds and "_exps." not in t.name for t in target.tensors),
                "target has no matching dense K-quant tensor")

    # iq_pack.py binds expert and dense outputs separately. Match both to the
    # single post-split trunk, not a source that still includes the MTP layer.
    index = pack / "native_experts.txt"
    rows = native_expert_rows(index, stamps[index], header_cache)
    require(len(rows) == 40 and all(row[0] == str(i) for i, row in enumerate(rows))
            and any("18" in row[1:3] for row in rows), "expected 40-layer IQ3_XXS (GGML 18)")
    for i, row in enumerate(rows):
        for role, col in (("gate", 1), ("up", 1), ("down", 2)):
            name = f"blk.{i}.ffn_{role}_exps.weight"
            require(target_types.get(name) == int(row[col]), f"index/type mismatch: {name}")
    if not df2:
        mtp_index = mtp / "experts.txt"
        def read_types():
            type_pairs = [line.split() for line in mtp_index.read_text().splitlines() if line.strip()]
            types = dict(type_pairs)
            require(len(types) == len(type_pairs), "duplicate MTP expert layout field")
            return types
        types = cached_projection("MTP expert types", mtp_index, stamps[mtp_index], header_cache, read_types)
        q4k = getattr(a, "mtp_expert_layout", "q4-0") == "q4-k"
        kind = "12" if q4k else "2"
        require(types["gu_type"] == types["d_type"] == kind and (not q4k or types.get("format") == "native"),
                "expected native Q4_K/Q4_K MTP" if q4k else "expected Q4_0/Q4_0 MTP")
    dense_index = pack / "index.txt"
    dims = cached_projection("packed output dimensions", dense_index, stamps[dense_index], header_cache,
                             lambda: [int(s.split()[8]) for s in dense_index.read_text().splitlines()
                                      if s.startswith("output.weight ")])
    require(len(dims) == 1 and dims[0] > 0 and dims ==
            [t.shape[1] for t in target.tensors if t.name == "output.weight"],
            "missing or mismatched output.weight vocab dimension")
    vocab = dims[0]
    draft = cached_projection(("draft", vocab), a.vocab, stamps[a.vocab], header_cache,
                              lambda: draft_count(a.vocab, vocab))
    # Both sidecars must bind actual bytes. A same-size GGUF replacement
    # (e.g. merged LoRA) must not be compared against a stale expert cache.
    # Hash each large file once before launching, never inside the timed loop.
    if inplace:
        digests = validate_inplace(a, target, rows, stamps, hash_cache, header_cache)
    else:
        source = [{"name": a.native.name, "size": a.native.stat().st_size}]
        metadata = json.loads((pack / "experts.bin.src.json").read_text())
        dense = json.loads((pack / "conversions.json").read_text())
        require(metadata.get("schema") == 2 and "source_sha256" in dense and "index_sha256" in dense,
                "need current iq_pack provenance: rerun iq_pack.py --experts-bin --compat-bf16")
        require(metadata["shards"] == dense["source_shards"] == source and dense["compat_bf16"] is True
                and metadata["bytes"] == (pack / "experts.bin").stat().st_size
                and metadata["source_sha256"] == dense["source_sha256"]
                and isinstance(metadata["source_sha256"], list) and len(metadata["source_sha256"]) == 1,
                "stale or mismatched iq_pack output")
        digests = {
            index: metadata["native_experts_sha256"],
            pack / "index.txt": dense["index_sha256"],
            a.native: metadata["source_sha256"][0],
            pack / "dense.bin": dense["dense_sha256"],
            pack / "experts.bin": metadata["experts_sha256"],
        }
        for path, expected in digests.items():
            require(input_hash(path, stamps[path], hash_cache) == expected, f"stale or mismatched iq_pack digest: {path}")
    if candidate_binary or arm == PLAIN_SPEC or getattr(a, "pin_all_inputs", False):
        # Pin even large PLE/MTP files to the exact bytes in this comparison.
        # These hashes identify inputs, not proof of upstream provenance.
        digests.update(binary_hashes)
        for path in stamps:
            if path not in digests:
                digests[path] = input_hash(path, stamps[path], hash_cache)
    if df2:
        require_df2_q4_layout(df2_pack, stamps[df2_pack][0], grid=arm == DF2_GRID_ARM,
                              final_writes=arm == DF2_FINAL_ARM)
    require(all(input_stamp(path) == stamp for path, stamp in stamps.items()), "input changed during preflight")
    return stamps, vocab, draft, digests


def read_prompt(path, vocab, max_new, max_context=32768, *, stamp=None, cache=None):
    if cache is not None and path in cache:
        original, original_vocab, prompt = cache[path]
        require(stamp == original == input_stamp(path), f"input changed during suite: {path}")
        require(vocab == original_vocab, "prompt vocabulary changed during suite")
    else:
        if cache is not None:
            require(stamp == input_stamp(path), f"input changed before parsing: {path}")
        prompt = [int(s) for s in _PROMPT_SPLIT_RE.split(path.read_text().strip()) if s]
        require(len(prompt) >= 2 and min(prompt) >= 0 and max(prompt) < vocab, "bad prompt IDs")
        if cache is not None:
            require(stamp == input_stamp(path), f"input changed while parsing: {path}")
            cache[path] = stamp, vocab, prompt
    # The cached IDs are read-only. Every generation budget is still checked.
    require(max_new >= 2 and len(prompt) + max_new <= max_context, "invalid generation/context length")
    return prompt


def _cold_bytes_per_layer(prompt_tokens):
    # kv_cold_q4.hpp: exclude the verification token, 16 sink cells and
    # 8192 recent cells. Round inward to whole four-cell pages. Both
    # 2 x 256 K and V pools save half their INT8 code bytes.
    pages = max(0, (prompt_tokens - 1 - 8192) // 4 - 16 // 4)
    return pages * 2048


def shelf_qsa_evidence(text, side):
    matches = re.findall(r"^prefill Shelf QSA dense: batches=(\d+) rows=(\d+)$", text, re.M)
    require(matches, "missing Shelf QSA prefill dispatch evidence")
    batches, rows = 0, 0
    for raw_b, raw_r in matches:
        b, r = int(raw_b), int(raw_r)
        require(0 <= b <= r and bool(b) == bool(r), "inconsistent Shelf QSA dense batch count")
        batches += b
        rows += r
    require(bool(batches) == (side == "B"), "wrong Shelf QSA dense path or no eligible scorer batch")
    return {"batches": batches, "rows": rows}


def shelf_ngram_evidence(text, side, arm):
    expected = (str(int(side == "B" and arm == "shelf-ngram")),
                str(int(side == "B" and arm == "shelf-periodic")))
    configured = re.findall(r"^strata Shelf ngram: index=([01]) periodic=([01])$", text, re.M)
    require(configured and all(pair == expected for pair in configured), "wrong Shelf n-gram configuration")
    repeated = bool(re.search(r"^strata Shelf ngram: periodic proposal produced$", text, re.M))
    require(not repeated or expected[1] == "1", "periodic proposal on disabled Shelf arm")
    return {"index": expected[0] == "1", "periodic": expected[1] == "1", "periodic_proposed": repeated}


def kv_evidence(text, arm, side, resident, context, prompt_tokens):
    actual = _KV_STREAM_RE.findall(text)
    rounded = (resident + 3) // 4 * 4
    require(actual == [(str(rounded), str(context))], "missing or different streamed Swift KV window")
    cold = _KV_COLD_RE.findall(text)
    saved = 0
    if arm == "kv-cold-q4" and side == "B":
        saved = _cold_bytes_per_layer(prompt_tokens)
        require(cold and saved > 0 and all(int(n) == saved and int(pinned) > 0 for n, pinned in cold),
                "missing or inconsistent Swift cold Q4_64 host evidence")
    else:
        require(not cold, "unexpected cold Q4_64 host storage")
    result = {"resident": rounded, "context": context, "cold_bytes_per_layer": saved}
    if arm in PAGED_KV_ARMS:
        rows = [line for line in text.splitlines() if line.startswith("strata prefill: paged KV ")]
        require(len(rows) == int(side == "B" or arm != "kv-paged-prefill"),
                "missing or unexpected paged KV prefill evidence")
        result["paged_prefill"] = None
        if rows:
            stats = re.fullmatch(r"strata prefill: paged KV \(no full-prefix staging\), "
                                 r"resident-map cumulative misses=(\d+) lookups=(\d+) calls=(\d+)", rows[0])
            require(stats, "malformed paged KV prefill evidence")
            misses, lookups, calls = map(int, stats.groups())
            require(0 < calls <= lookups and 0 < misses <= lookups, "paged KV prefill did not resolve pages")
            result["paged_prefill"] = dict(misses=misses, lookups=lookups, calls=calls)
    if arm == "kv-page-candidates":
        prefix = "strata prefill: exact QSA page candidates "
        lines = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
        result["page_candidates"] = None
        if side == "B":
            require(len(lines) == 2 and lines[0] == "(paged resolve)",
                    "the exact QSA page-candidate resolve or expanded group was not observed")
            expanded = re.fullmatch(r"expanded causal group (\d+)->(\d+)", lines[1])
            require(expanded, "malformed expanded QSA group evidence")
            before, after = map(int, expanded.groups())
            require(before == rounded // 4 // 514 and 0 < before < after <= 32,
                    "invalid expanded QSA group size")
            result["page_candidates"] = before, after
        else:
            require(not lines, "unexpected exact QSA page-candidate resolve")
    return result


def ple_compact_evidence(text, side):
    rows = [row for row in text.splitlines() if row.startswith("  ple io: ")]
    require(len(rows) == 1, "missing or duplicate Direct PLE report")
    plans = re.findall(r", compact plans=([1-9][0-9]*)(?=,|$)", rows[0])
    require(len(plans) == int(side == "B") and rows[0].count("compact plans=") == len(plans),
            "unexpected or inactive compact Direct PLE plan")
    return int(plans[0]) if plans else 0


def ple_dense_evidence(text, side):
    rows = [row for row in text.splitlines() if row.startswith("  ple io: ")]
    require(len(rows) == 1, "missing or duplicate Direct PLE report")
    counters = re.findall(r", dense elided=([1-9][0-9]*) extra=([0-9]+) B leased=([0-9]+)(?=,|$)", rows[0])
    require(len(counters) == int(side == "B") and rows[0].count("dense elided=") == len(counters),
            "unexpected or inactive dense Direct PLE plan")
    elided, extra, leased = map(int, counters[0]) if counters else (0, 0, 0)
    require(leased <= 128, "dense Direct PLE reported too many extra leased cells")
    return {"elided": elided, "extra_bytes": extra, "extra_cells_peak": leased}


def ple_window_evidence(text, side):
    # Fail closed even on the short quality pair. Repeating complete
    # token keys alone is free on A and must never qualify as a hit.
    rows = [row for row in text.splitlines() if row.startswith("  ple io: ")]
    require(len(rows) == 1, "missing or duplicate Direct PLE report")
    total = re.match(r"  ple io: ([1-9][0-9]*) rows,", rows[0])
    saved = re.findall(r", R21 saved=([1-9][0-9]*) rows(?=,|$)", rows[0])
    require(total and rows[0].count("R21") == len(saved) == int(side == "B"),
            "unexpected or inactive R21; use an early repeating n-gram with distinct token keys")
    return {"requests": int(total[1]), "saved": int(saved[0]) if saved else 0}


def ple_flight_join_evidence(text, side, timed):
    rows = [row for row in text.splitlines() if row.startswith("  ple io: ")]
    require(len(rows) == 1, "missing or duplicate Direct PLE report")
    total = re.match(r"  ple io: ([0-9]+) rows,", rows[0])
    hits = re.findall(r", in-flight joined rows=([1-9][0-9]*)(?=,|$)", rows[0])
    require(total and len(hits) <= 1 and rows[0].count("in-flight joined rows=") == len(hits),
            "unexpected in-flight PLE evidence")
    count = int(hits[0]) if hits else 0
    require(count <= int(total.group(1)), "joined PLE rows exceed total requests")
    require(count == 0 if side == "A" else not timed or count > 0,
            "unexpected or inactive in-flight PLE reuse")
    return count


def mtp_handoff_evidence(text, side, timed):
    lines = [row for row in text.splitlines() if row.startswith("strata MTP lookup: ")]
    require(len(lines) == int(side == "B"), "missing or unexpected native MTP lookup handoff")
    if not lines:
        return 0
    stat = re.fullmatch(r"strata MTP lookup: ([0-9]+) neural rounds bypassed \(generate\)", lines[0])
    require(stat, "malformed native MTP lookup handoff count")
    count = int(stat[1])
    require(not timed or count > 0, "timed prompt did not exercise the MTP lookup handoff")
    return count


def gdn_factor_evidence(text, side, timed, rounds):
    prefix = "strata GDN: recorded-factor multi-row decode commits="
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == int(side == "B"), "missing or unexpected GDN recorded-factor path")
    if not lines:
        return 0
    m = re.fullmatch(re.escape(prefix) + r"([0-9]+)", lines[0])
    require(m, "malformed GDN recorded-factor commit count")
    n = int(m[1])
    require(int(timed) <= n <= rounds, "inactive or impossible GDN recorded-factor commit count")
    return n


def gdn_replay_prefix_evidence(text, side, totals):
    commit_prefix = "strata GDN: recorded-factor multi-row decode commits="
    replay_prefix = "strata GDN: replayed-prefix multi-row decode windows="
    commits = [line for line in text.splitlines() if line.startswith(commit_prefix)]
    replay = [line for line in text.splitlines() if line.startswith(replay_prefix)]
    require(totals["width"] == 3 and len(commits) == 1,
            "missing, duplicate or non-T3 GDN recorded commits")
    match = re.fullmatch(re.escape(commit_prefix) + r"(\d+)", commits[0])
    require(match, "malformed GDN recorded-factor commit count")
    n = int(match[1])
    drafts = totals["drafts"]
    require(0 < n <= totals["rounds"] - 1 and n <= drafts <= 2 * n,
            "inconsistent GDN recorded-factor commit count")
    require(len(replay) == int(side == "B"), "incomplete or unexpected GDN replay coverage")
    windows = rows = 0
    if replay:
        match = re.fullmatch(re.escape(replay_prefix) + r"(\d+) rows=(\d+)", replay[0])
        require(match, "malformed GDN replay coverage")
        windows, rows = map(int, match.groups())
        # At T=2 or T=3, ceil(T/2) is exactly T-1. A partial
        # fallback can therefore never claim complete replay coverage.
        require(windows == n and rows == drafts, "GDN replay rows do not match recorded T2/T3 windows")
    return dict(commits=n, replayed_windows=windows, replayed_rows=rows)


def terminal_verify_commit_evidence(text, side, count, totals, *, allow_eos=False):
    prefix = "strata generate: terminal verify commit "
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == 1, "terminal comparison did not exercise exactly one deferred last commit")
    match = re.fullmatch(prefix + r"mode=([01]) reason=(budget|eos) rows=(\d+) keep=(\d+) before=(\d+) emitted=(\d+)", lines[0])
    require(match, "malformed terminal verify commit receipt")
    mode, reason, rows, keep, before, emitted = match.groups()
    rows, keep, before, emitted = map(int, (rows, keep, before, emitted))
    require(int(mode) == (side == "B") and (reason == "budget" or allow_eos)
            and 2 <= rows <= min(totals["width"], totals["drafts"] + 1)
            and 0 < emitted <= keep <= rows and 0 < before < count and before + emitted == count,
            "terminal verify commit does not match the exposed final window")
    return dict(reason=reason, rows=rows, keep=keep, before=before, emitted=emitted)



def qsa_score_slab_evidence(text, side, context):
    rows = [row for row in text.splitlines() if row.startswith("strata prefill: compact QSA score slab ")]
    require(len(rows) == int(side == "B"), "missing or unexpected compact QSA score prefill")
    if not rows:
        return None
    match = re.fullmatch(r"strata prefill: compact QSA score slab cells=([0-9]+) reference=([0-9]+) "
                         r"tiles=([0-9]+) peak_pitch=([0-9]+)", rows[0])
    require(match, "malformed QSA score allocation evidence")
    cells, reference, tiles, pitch = map(int, match.groups())
    blocks = context // 4 + 2
    require(cells == 64 * blocks and reference == 256 * blocks and tiles > 0 and 0 < pitch <= blocks,
            "incorrect QSA score allocation or inactive tile dispatch")
    return dict(cells=cells, reference=reference, tiles=tiles, peak_pitch=pitch)


def compact_prefill_upmix(text, side, prompt_tokens):
    mode, matrices, rows, restored, stock, direct = map(int, counter(
        text, r"strata prefill: compact Upmix mode=([01]) matrices=(\d+) rows=(\d+) "
              r"restored=(\d+) stock=(\d+) direct=(\d+)$"))
    compact = "strata HC Up compact Q8:"
    exact = "strata HC Up exact Q8: gfx1101 2048x256 T=1"
    expected = [compact + " prepared 80 matrices, omitted 335544320 canonical bytes, "
                "resident 178257920 bytes, prefill view 4194304 bytes", exact]
    if side == "A":
        expected.append(compact + " prefill BF16 restore")
    witnessed = [line for line in text.splitlines()
                 if line.startswith((compact, "strata HC Up exact Q8:"))]
    require(sorted(witnessed) == sorted(expected), "wrong compact setup or restore dispatch")
    chunks = prefill_chunk_shape(text, prompt_tokens)
    require(matrices == 80 * len(chunks) and rows == 80 * (prompt_tokens - 1),
            "compact Upmix did not cover every matrix of the matched prompt")
    want = (0, matrices, matrices, 0) if side == "A" else (1, 0, 0, matrices)
    require((mode, restored, stock, direct) == want, "unexpected stock or direct compact Upmix coverage")
    return dict(chunks=chunks, matrices=matrices, rows=rows)


def swift_lm_evidence(diagnostic, arm, side, prompt_tokens):
    rows, mode = prompt_tokens - 1, int(side == "B")
    require(rows == 8192, "expected one Swift LM 8192-row chunk")
    cap = int(counter(diagnostic,
        rf"strata prefill: layer-major \(layers 0\.\.40\): {rows} tokens in 1 super-chunk\(s\) of up to (\d+) "
        r"\(R in VRAM, \d+ MiB VRAM free before\), "))
    require(rows <= cap <= 32768, "wrong Swift LM arena")
    ids = arm == "pf-swift-lm-id8"
    prefix = "strata prefill: Swift ID8 " if ids else "strata prefill: Swift LM gate "
    nbytes = rows * 8 * (1 if mode else 4)
    expected = {prefix + (f"mode={mode} path=lm layer={layer} rows={rows} bytes={nbytes}" if ids else
                          f"mode={mode} layer={layer} pos=0 rows={rows}") for layer in range(40)}
    got = [line for line in diagnostic.splitlines() if line.startswith(prefix)]
    require(len(got) == 40 and set(got) == expected, "missing/mixed Swift LM route, layer or metadata bytes")
    return dict(rows=rows, layers=len(got), super_capacity=cap, gpu=native_gpu_evidence(diagnostic, required=True))


def lm_qsa_steps(text, side, prompt_tokens):
    mode, layers, supers, chunks, rows, writes, nbytes, cap, vram = map(int, counter(
        text, r"strata prefill: layer-major QSA steps reuse=([01]) layers=(\d+) supers=(\d+) chunks=(\d+) "
              r"rows=(\d+) writes=(\d+) bytes=(\d+) cap=(\d+) vram=([01])$"))
    require(mode == int(side == "B") and layers == 10 and 0 < supers <= chunks <= rows
            and rows == prompt_tokens - 1 and 0 < cap <= 32768 and rows <= supers * cap and vram == 1,
            "invalid layer-major QSA step scope")
    require((writes, nbytes) == ((supers, rows * 16) if side == "B" else (layers * chunks, layers * rows * 16)),
            "wrong layer-major QSA step upload totals")
    return dict(supers=supers, chunks=chunks, rows=rows, cap=cap)


def lm_kv_reuse_evidence(text, side, prompt_tokens):
    schedule = lm_qsa_steps(text, "A", prompt_tokens)
    require(schedule == {"supers": 1, "chunks": 2, "rows": 32767, "cap": 32768}
            and "strata prefill: paged KV " not in text and not _KV_COLD_RE.search(text),
            "need a fresh, staged 32K layer-major comparison")
    mode, copied, reused, page = map(int, counter(
        text, r"strata prefill: layer-major KV reuse=([01]) copied_pages=(\d+) reused_pages=(\d+) page_size=(\d+)$"))
    require((mode, copied, reused, page) == ((0, 40960, 0, 4) if side == "A" else (1, 0, 40960, 4)),
            "wrong layer-major KV prefix reuse or incomplete coverage")
    return schedule


def stripe_qsa_evidence(text, side):
    prefix = "qsa prefill: exact 4x128 score stripe "
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == int(side == "B"), "missing or unexpected QSA scorer stripe dispatch")
    if side == "A":
        return None
    match = re.fullmatch(prefix + r"arch=gfx1101 rows=(\d+) active=(\d+) pitch=(\d+)", lines[0])
    require(match, "malformed QSA scorer stripe receipt")
    rows, active, pitch = map(int, match.groups())
    require(32 <= rows <= 256 and 1025 <= active <= pitch, "invalid QSA scorer stripe extent")
    return dict(rows=rows, active=active, pitch=pitch)


def qsa_query_suffix_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    prefix = "strata prefill: QSA query suffix "
    rows = [row for row in text.splitlines() if row.startswith(prefix)]
    want_mode = int(side == "B")
    # Swift admits an identity selection through cell 2051. The controlled
    # scorer uses only whole 256-row tiles: exactly the first 2048 rows are dead.
    dense = 2048
    layers = 10
    require(len(rows) == layers and chunks[0] >= dense + 64,
            "missing or extra QSA query projection, or no mixed eligible first chunk")
    seen = set()
    for row in rows:
        match = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+) "
                             r"dead=(\d+) skipped=(\d+) projected=(\d+)", row)
        require(match, "malformed QSA query suffix receipt")
        mode, layer, pos, total, dead, skipped, projected = map(int, match.groups())
        require(0 <= layer < layers and layer not in seen, "duplicate or invalid QSA query layer")
        seen.add(layer)
        require((mode, pos, total, dead, skipped, projected) ==
                (want_mode, 0, chunks[0], dense, want_mode * dense, chunks[0] - want_mode * dense),
                "QSA query projection does not match the controlled mixed chunk")
    return dict(chunks=chunks, dense_rows=dense, layers=layers)


def qsa_terminal_state_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    prefix = "strata prefill: QSA terminal state "
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == len(chunks), "terminal QSA state did not cover the full fresh Prefill")
    position = 0
    mode = int(side == "B")
    for line, rows in zip(lines, chunks, strict=True):
        receipt = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+) "
                               r"kv=(\d+) indexer=(\d+) query=(\d+) moe=(\d+)", line)
        require(receipt, "malformed terminal QSA state receipt")
        live = 0 if mode else rows
        require(tuple(map(int, receipt.groups())) == (mode, 39, position, rows, rows, rows, live, live),
                "terminal QSA state changed live history or did not skip the whole terminal branch")
        position += rows
    return dict(chunks=chunks, layer=39)


def gdn_gram_once_evidence(text, side, prompt_tokens, *, kind="Gram"):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    start, eligible = 0, {}
    for n in chunks:
        if n >= 2048:
            eligible[start] = n
        start += n
    require(eligible, f"no eligible GDN {kind} prefill chunk")
    prefix = f"strata prefill: gfx1101 GDN {kind} once "
    seen = set()
    layers = {layer for layer in range(40) if layer % 4 != 3}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+) HK=16 HV=32 H16=1 BF16=0", line)
        require(m, f"GDN {kind} receipt is not the controlled H16 FP16 route")
        mode, layer, pos, rows = map(int, m.groups())
        require(mode == (side == "B") and eligible.get(pos) == rows and layer in layers
                and (pos, layer) not in seen, f"GDN {kind} receipt changed the scheduled layer/tile")
        seen.add((pos, layer))
    require(seen == {(pos, layer) for pos in eligible for layer in layers},
            f"GDN {kind} path fell back for at least one eligible layer or chunk")
    return dict(chunks=chunks, layers=len(layers))


def gdn_decay_once_evidence(text, side, prompt_tokens):
    return gdn_gram_once_evidence(text, side, prompt_tokens, kind="decay")



def gdn_bundle_evidence(text, side, prompt_tokens):
    return gdn_gram_once_evidence(text, side, prompt_tokens, kind="conv bundle")


def gdn_composed_evidence(text, arm, side, prompt_tokens):
    comparison, prerequisites = GDN_COMPOSED_ARMS[arm]
    for prerequisite in prerequisites:
        gdn_gram_once_evidence(text, "B", prompt_tokens, kind=prerequisite)
    return gdn_gram_once_evidence(text, side, prompt_tokens, kind=comparison)


def moe_wave8_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    expected = Counter(chunks * 40)
    prefix = "strata prefill: gfx1101 MoE route wave8 "
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) rows=(\d+) experts=256 topk=8", line)
        require(m, "malformed MoE Wave32 router receipt")
        mode, rows = map(int, m.groups())
        require(mode == (side == "B") and expected[rows] > 0, "unexpected MoE Wave32 router coverage")
        expected[rows] -= 1
    require(not any(expected.values()), "missing MoE Wave32 router calls")
    return dict(chunks=chunks, layers=40)


def gdn_r17_once_evidence(text, arm, side, prompt_tokens):
    if arm in {"gdn-rms-share", "gdn-factors-once"}:
        # RMS/factor sharing is conditional on the existing decay path. Prove
        # that prerequisite in both sides, rather than trusting the flag.
        gdn_decay_once_evidence(text, "B", prompt_tokens)
    if arm in {"gdn-causal-p", "gdn-factors-once"}:
        gdn_gram_once_evidence(text, "B", prompt_tokens)
    return gdn_gram_once_evidence(text, side, prompt_tokens, kind=GDN_R17_KINDS[arm])


def qsa_r17_rope_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    eligible = {}
    pos = 0
    for rows in chunks:
        if 256 <= rows <= 65536:
            eligible[pos] = rows
        pos += rows
    require(eligible, "no eligible dynamic QSA RoPE chunk")
    seen = set()
    prefix = "strata prefill: QSA RoPE share "
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) pos=(\d+) rows=(\d+) heads=(\d+) reused=(\d+) pairs=(\d+)", line)
        require(m, "malformed QSA RoPE share receipt")
        mode, pos, rows, heads, reuse, pairs = map(int, m.groups())
        require(mode == (side == "B") and eligible.get(pos) == rows and pos not in seen
                and heads == 220 * rows and reuse == mode * heads and pairs == mode * 32 * rows,
                "QSA RoPE comparison did not cover the same live heads")
        seen.add(pos)
    require(seen == set(eligible), "QSA RoPE reuse missed a planned chunk")
    return dict(chunks=chunks, layers=10)


def qsa_prefill_stage_rows_evidence(text, prompt_tokens, mode):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    require(256 <= chunks[0] <= 65535, "staged QSA needs an eligible materialized-ID chunk")
    prefix = "strata prefill: QSA staged rows "
    expected = set()
    pos = 0
    for rows in chunks:
        if 256 <= rows <= 65535:
            for layer in range(3, 40, 4):
                expected.add(f"{prefix}mode={mode} layer={layer} pos={pos} rows={rows} gated=1 fast=0")
        pos += rows
    actual = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(actual) == len(expected) and set(actual) == expected,
            "missing, duplicate or unmatched QSA staged-rows dispatch")
    return dict(chunks=chunks, layers=10)


def qsa_prefill_page_wave_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    # The pinned Shelf selector elides complete 256-row tiles only.
    require(2051 < chunks[0] <= 65535, "expected a mixed dense/sparse QSA page-wave chunk")
    mode = int(side == "B")
    prefix = "strata prefill: QSA page wave "
    expected = set()
    pos = 0
    for rows in chunks:
        dense = 2048 if pos == 0 else 0
        if 256 <= rows <= 65535:
            for layer in range(3, 40, 4):
                expected.add(f"{prefix}mode={mode} layer={layer} pos={pos} rows={rows} "
                             f"dense={dense} omitted={mode*dense} gated=1")
        pos += rows
    actual = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(actual) == len(expected) and set(actual) == expected,
            "missing, duplicate or unmatched QSA page-wave dispatch")
    return dict(chunks=chunks, layers=10, dense_rows=2048)


def qsa_prefill_paged_wave_evidence(text, side, prompt_tokens, resident):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    require(2051 < chunks[0] <= 65535, "expected a mixed dense/sparse paged QSA first chunk")
    require("strata prefill: exact QSA page candidates (paged resolve)" in text.splitlines(),
            "paged wave needs the strict ID-free dense resolver")
    mode = int(side == "B")
    prefix = "strata prefill: QSA paged wave "
    slots = (resident + 3) // 4
    disjoint = slots // 514
    require(disjoint > 0, "no room for a full sparse paged-QSA union")
    expected, schedule = set(), []
    pos = 0
    for count in chunks:
        groups = 0
        if 256 <= count <= 65535:
            # Exact original resident-map work-group count, with matched
            # causal expansion and without the MALL override. Partition
            # logical rows, not cap-padded or dry-run rows.
            end = pos + count
            at = pos
            if at < 2051:
                at = min(end, 2051)
                groups = 1
            while at < end:
                at += min(end - at, max(disjoint, min(32, slots * 4 - at)))
                groups += 1
            dense = 2048 if pos == 0 else 0
            for layer in range(3, 40, 4):
                expected.add(f"{prefix}mode={mode} layer={layer} pos={pos} rows={count} dense={dense} "
                             f"omitted={mode*dense} groups={groups} ran={groups} covered={count} gated=1")
        schedule.append(groups)
        pos += count
    actual = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(actual) == len(expected) and set(actual) == expected,
            "missing, partial or unmatched paged QSA page-wave group execution")
    return dict(chunks=chunks, groups=schedule, layers=10, dense_rows=2048)


def qsa_identity_rows_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    expected = set()
    pos = 0
    for rows in chunks:
        if 256 <= rows <= 65535:
            for layer in range(3, 40, 4):
                expected.add((pos, rows, layer))
        pos += rows
    require(expected, "no staged QSA identity-row chunks")
    prefix = "strata prefill: QSA identity rows "
    allocation = None
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+) pages=(\d+) gated=([01])", line)
        require(m, "malformed staged QSA identity-row receipt")
        mode, layer, pos, rows, pages, gated = map(int, m.groups())
        key = (pos, rows, layer)
        require(mode == (side == "B") and key in expected and gated == 1 and pages * 4 >= pos + rows
                and (allocation is None or pages == allocation), "staged identity-row route changed geometry")
        allocation = pages
        expected.remove(key)
    require(not expected, "staged QSA identity-row dispatch missing layers")
    return dict(chunks=chunks, layers=10, pages=allocation)


def swift_index_wave_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    prefix = "strata prefill: Swift QSA index wave"
    expected = []
    pos = 0
    for rows in chunks:
        blocks = (pos + rows) // 4 - pos // 4
        if blocks:
            expected.extend(f"{prefix} mode={int(side == 'B')} layer={layer} pos={pos} rows={rows} blocks={blocks}"
                            for layer in range(3, 40, 4))
        pos += rows
    got = [line for line in text.splitlines() if line.startswith(prefix)]
    require(expected and got == expected and "strata prefill: QSA indexer tail" not in text,
            "Swift indexer needs an exclusive, complete ten-layer reference or wave dispatch")
    return dict(chunks=chunks, layers=10, closed_blocks=pos // 4)


def qsa_r17_tail_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    expected = {}
    pos = 0
    for rows in chunks:
        end = pos + rows
        if end // 4 > pos // 4:
            owner = pos // 4 if pos % 4 else end // 4 - 1
            latest = (end - 1 - (end - 1 - slot) % 4 for slot in range(3))
            reused = sum(cell >= pos and cell // 4 == owner for cell in latest)
            for layer in range(3, 40, 4):
                expected[(pos, rows, layer)] = reused
        pos = end
    require(expected, "no QSA indexer block closed during Prefill")
    prefix = "strata prefill: QSA indexer tail "
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+) reuse=([0-3])", line)
        require(m, "malformed fused QSA indexer tail receipt")
        mode, layer, pos, rows, reuse = map(int, m.groups())
        key = (pos, rows, layer)
        require(mode == (side == "B") and key in expected and reuse == mode * expected[key],
                "QSA indexer tail changed layer, completed-block schedule or reusable keys")
        del expected[key]
    require(not expected, "QSA indexer tail is missing layer/chunk coverage")
    return dict(chunks=chunks, layers=10)


def moe_r17_evidence(text, arm, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    kind, suffix = MOE_R17_KINDS[arm]
    prefix = f"strata prefill: MoE {kind} "
    expected = set()
    pos = 0
    for rows in chunks:
        for layer in range(40):
            expected.add((pos, rows, layer))
        pos += rows
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        match = re.fullmatch(prefix + r"mode=([01]) layer=(\d+) pos=(\d+) rows=(\d+)" + suffix, line)
        require(match, f"unexpected MoE {kind} route")
        mode, layer, pos, rows = map(int, match.groups())
        key = (pos, rows, layer)
        require(mode == (side == "B") and key in expected, f"unexpected MoE {kind} coverage")
        expected.remove(key)
    require(not expected, f"missing MoE {kind} layers or chunks")
    return dict(chunks=chunks, layers=40)


def ple_key_reuse_evidence(text, side, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    expected = {}
    start = 0
    for rows in chunks:
        expected[start] = rows
        start += rows
    prefix = "strata prefill: PLE key reuse "
    seen, cache_rows, bigram, trigram, full = set(), 0, 0, 0, 0
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.fullmatch(prefix + r"mode=([01]) row0=(\d+) rows=(\d+) cache=(\d+) bigram=(\d+) trigram=(\d+)", line)
        require(m, "malformed PLE key reuse record")
        mode, row0, rows, cache, b, t = map(int, m.groups())
        require(mode == (side == "B") and expected.get(row0) == rows and row0 not in seen
                and ((cache == b == t == 0 and (not mode or rows < 1024))
                     or (mode and rows >= 1024 and 512 <= cache <= rows and (cache == rows or cache % 512 == 0)
                         and max(b, t) < cache and b + t >= ((cache - 1) // 512) * 359)),
                "invalid PLE key reuse coverage")
        seen.add(row0)
        cache_rows += cache
        full += int(cache == rows)
        bigram += b
        trigram += t
    require(seen == set(expected) and (side == "A" or full > 0),
            "missing PLE key chunks or no sustained reuse on any full chunk")
    return dict(chunks=chunks, cache_rows=cache_rows, bigram_hits=bigram, trigram_hits=trigram,
                saved_mod_reductions=8 * (bigram + trigram))



def prefill_chunk_shape(text, prompt_tokens):
    raw = counter(text, r"strata prefill: KV comparison chunks=([0-9]+(?:,[0-9]+)*)$")
    chunks = [int(n) for n in raw.split(",")]
    require(all(chunks) and sum(chunks) == prompt_tokens - 1,
            "prefill chunk evidence does not cover the fresh prompt")
    return chunks


def shared_pfg_evidence(text, side, padded, prompt_tokens):
    chunks = prefill_chunk_shape(text, prompt_tokens)
    require(chunks == [8192], "shared PFG needs one uncached 8192-row prefill chunk")
    prefix = "strata prefill: gfx1101 shared PFG"
    mode, stride = int(side == "B"), 2048 + 64 * padded
    expected = {f"{prefix} mode={mode} layer={i} pos=0 rows=8192 stride={stride}" for i in range(40)}
    got = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(got) == 40 and set(got) == expected,
            "shared PFG needs an executed S23 reference/candidate on all 40 layers with the same leading dimension")
    return chunks


def check_qsa_dispatch(diagnostic, arm, side, context):
    # Selection at launch/capture, not evidence of sparse work or GPU execution.
    kind = QSA_SELECTORS[arm][side == "B"]
    lines = [line for line in diagnostic.splitlines()
             if line.startswith("qsa topk: gfx1101 ")]
    expected = f"qsa topk: gfx1101 {kind} register<11> selected stride={context // 4 + 2}"
    require(not lines if kind is None else bool(lines) and all(line == expected for line in lines),
            f"{arm}: missing or unexpected register<11> dispatch")


def cap_route(diagnostic):
    room = re.findall(r"^strata generate: cap-aware cache room (\d+) MiB after (\d+) MiB pending$", diagnostic, re.M)
    require(len(room) == 1 and int(room[0][0]) > 0 and not any(marker in diagnostic for marker in (
        "trying a smaller expert cache", "shrinking the expert cache", " smaller tries - a bigger")),
        "matched cap-aware cache route did not run without fallback")
    return tuple(map(int, room[0]))


def expert_placement(text, slots):
    # Startup profiles and placement can differ without changing model bytes.
    # In this contrast, hold the real VRAM allocation and RAM complement fixed.
    actual, gpu_gib = counter(text, r"strata generate: expert cache (\d+) slots, ([\d.]+) GiB of VRAM; policy is$")
    fill_rows = [line for line in text.splitlines() if line.startswith("strata generate: pre-filled ")]
    require(len(fill_rows) == 1, "missing or duplicate expert profile fill")
    fill = re.fullmatch(r"strata generate: pre-filled (\d+) of (\d+) slots from the profile in "
                        r"\d+\.\d s \(\d+ MB/s\); slot 0 verified", fill_rows[0])
    require(fill, "missing or malformed read-back-verified expert profile fill")
    filled, capacity = fill.groups()
    automatic = slots is None
    if automatic:
        slots = int(actual)
        require(0 < slots <= 40 * 256 and slots % 40 == 0, "invalid per-layer expert cache")
    require(int(actual) == int(filled) == int(capacity) == slots and 0 < float(gpu_gib) < math.inf,
            "expert cache allocation or profile fill changed")
    ram_gib, lock, resident, swaps = counter(
        text, r"strata generate: resident RAM mode: ([\d.]+) GiB of experts in RAM "
              r"\((page-locked|locked|pageable)\), (\d+) in the GPU cache; adaptive swaps "
              r"(off|exchange them with the GPU cache \(no file reads\))$")
    require(automatic or swaps == "off", "adaptive swaps in a fixed placement contrast")
    # The complete 40 x 256 arena can prove an empty host complement.
    # Rounded zero is not a valid receipt for a partial placement.
    ram = float(ram_gib)
    zero_complement = ram == 0 and slots == 40 * 256 and swaps == "off" and lock == "pageable"
    require((0 < ram < math.inf or zero_complement) and int(resident) == slots, "resident expert complement changed")
    return dict(slots=slots, gpu_gib=float(gpu_gib), ram_gib=float(ram_gib), ram_mode=lock,
                adaptive_swaps=swaps != "off")


def validate(a, *, hash_cache=None, prompt_cache=None, header_cache=None):
    slots = getattr(a, "expert_cache_slots", None)
    budget = getattr(a, "uniform_slot_budget", None)
    if budget is not None:
        require(slots is not None and 0 < budget <= 40 * 256,
                "uniform slot budget requires a fixed actual expert slot count and a valid budget")
    if a.arm in PINNED_DECODE_ARMS:
        require(slots is not None and getattr(a, "inplace_receipt", None) and not a.decode_bin_tokens
                and getattr(a, "decode_wall_receipt", False),
                "pinned decode contrasts need pinned assets, fixed expert slots and untraced decode-wall receipt")
        require(a.arm not in PINNED_MTP_ARMS | {PACKED_IDS_ARM} or a.mtp_expert_layout == "q4-k",
                "pinned MTP contrasts require the native Q4_K/Q4_K Swift pack")
    if a.arm in PREFILL_LAYOUT_ARMS:
        require(slots is not None, "matched prefill arena comparison requires --expert-cache-slots")
    if a.arm in R18_FIXED_PLACEMENT:
        require(slots is not None and not a.decode_bin_tokens, f"{a.arm} needs fixed expert placement and clean timing")
    if a.arm in HC_EXACT_ARMS:
        require(slots is not None, "exact HC Up trial requires matched --expert-cache-slots")
    if a.arm in STRUCTURAL_PREFILL_ARMS:
        require(slots is not None, "structural Prefill trial requires matched --expert-cache-slots")
    if a.arm in QSA_STAGE_ROWS_ARMS:
        require(not a.kv_resident, "staged QSA trial needs the nonpaged resident KV control")
    if a.arm in PFG_ARMS:
        require(getattr(a, "inplace_receipt", None) and not a.decode_bin_tokens,
                "shared PFG needs content-pinned in-place assets and untraced timing")
    if a.arm in {"gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi", "hc-input-multi", "mtp-unused-prob"} | HC_R17_MULTI:
        require(slots is not None and not a.decode_bin_tokens,
                f"{a.arm} requires matched --expert-cache-slots and untraced timing")
    if a.arm == "qsa-score-slab":
        require(a.max_context >= 131072, "compact QSA score comparison needs at least 128K context capacity")
    if slots is not None:
        require(40 <= slots <= 40 * 256 and slots % 40 == 0,
                "--expert-cache-slots must give 1..256 slots per layer across all 40 layers")
    require((a.arm == "lt-warm") == bool(a.lt_tuning), "--lt-tuning is required only for --arm lt-warm")
    require((a.arm == "compute-profile") == bool(a.compute_card),
            "--compute-card is required only for --arm compute-profile")
    require(not a.compute_card or _CARD_RE.fullmatch(a.compute_card), "--compute-card must name a DRM card")
    require((a.arm == "nibble-layer") == (a.nibble_layer is not None),
            "--nibble-layer is required only for --arm nibble-layer")
    require(a.nibble_layer is None or 0 <= a.nibble_layer < 40, "--nibble-layer must be 0..39")
    require((a.arm == "profile") == bool(a.candidate_profile),
            "--candidate-profile is required only for --arm profile")
    needle_passed = getattr(a, "needle_passed", None)
    needle_total = getattr(a, "needle_total", None)
    require((needle_passed is None) == (needle_total is None),
            "--needle-passed and --needle-total must be provided together")
    if needle_passed is not None:
        require(needle_total > 0 and 0 <= needle_passed <= needle_total,
                "invalid --needle-passed / --needle-total counts")
    stamps, vocab, draft, digests = validate_assets(
        a, [a.tokens], a.arm, a.candidate_profile, hash_cache=hash_cache, header_cache=header_cache)
    require(4096 <= a.max_context <= 1048576, "context must be between 4096 and 1048576 cells")
    require(a.kv_resident == 0 or 4096 <= a.kv_resident < a.max_context, "invalid streamed KV window")
    prompt = read_prompt(a.tokens, vocab, a.max_new, a.max_context, stamp=stamps[a.tokens], cache=prompt_cache)
    require(a.arm not in STREAMED_KV_ARMS or (a.kv_resident >= 8192 and len(prompt) > a.kv_resident + 16),
            "streamed KV arm needs --kv-resident >=8192 and a longer prompt")
    require(a.arm != "kv-page-candidates" or (a.kv_resident + 3) // 4 < 32 * 514,
            "page-candidate prefill arm needs a resident window where groups can expand")
    require(a.arm != "kv-cold-q4" or _cold_bytes_per_layer(len(prompt)) > 0,
            "cold KV needs a whole page between the sink and recent window")
    require(a.arm != "ple-copy" or len(prompt) - 1 > 16384, "PLE overlap needs multiple prefill chunks")
    require(a.arm not in {"ple-compact-plan", "ple-dense-read"} or len(prompt) - 1 >= 256,
            "compact Direct PLE needs at least 4,096 rows")
    require(a.arm not in DRAFT_PREFILL_ARMS or len(prompt) - 1 >= 64, "batched draft needs >=64 prefill tokens")
    require(a.arm != "qsa-pair-reload" or len(prompt) - 1 >= 512, "QSA pair-reload needs batched prefill")
    require(a.arm != "mtp-kv-no-inject" or 8191 <= len(prompt) - 1 <= 32768,
            "MTP K/V-only fallback trial needs 8K to 32K conditioning without a pruned prefix")
    require(a.arm != "qsa-merge-owner" or len(prompt) >= 8192,
            "QSA merge owner trial needs at least 8K prompt tokens")
    require(a.arm != "qsa-identity-rows" or a.kv_resident >= 8192 and len(prompt) >= 32768,
            "staged QSA identity-row trial needs a 32K prompt and --kv-resident >=8192")
    require(a.arm != "h11p-iq3-wide" or len(prompt) - 1 >= 4096, "H11P IQ3 wide needs at least 4096 prefilled IDs")
    require(a.arm != "lm-kv-reuse" or (len(prompt) == 32768 and a.kv_resident == 8192
            and not a.decode_bin_tokens), "layer-major KV reuse needs a clean 32K prompt and --kv-resident 8192")
    if a.arm in PFG_ARMS:
        require(len(prompt) == 8193, "shared PFG needs exactly 8193 prompt IDs (8192 prefilled rows)")
    if a.arm in STRUCTURAL_PREFILL_ARMS:
        min_rows = {"hc-up-compact-prefill": 1024, "lm-qsa-steps": 32767, "lm-kv-reuse": 32767, "qsa-score-stripe": 8191,
                    "qsa-query-suffix": 8191, "qsa-terminal-state": 8191, "gdn-gram-once": 8191,
                    "ple-key-reuse": 8191, "gdn-decay-once": 8191, "h11p-pair-prefix": 8191,
                    **dict.fromkeys(H11P_SHORT_PREFIX, 8191),
                    "gdn-conv-bundle": 8191, "moe-route-wave8": 8191, H11P_TAIL_ARM: 8191, H11P_SCALE_ARM: 8191, **dict.fromkeys(H11P_FOLD_ARMS, 8191), **dict.fromkeys(PFG_ARMS, 8192), **dict.fromkeys(GDN_COMPOSED_ARMS, 8191),
                    **dict.fromkeys(GDN_R17_KINDS, 8191), **dict.fromkeys(MOE_R17_KINDS.keys() | QSA_R17_ARMS | QSA_STAGE_ROWS_ARMS.keys(), 8191)}[a.arm]
        require(len(prompt) - 1 >= min_rows, f"{a.arm} needs at least {min_rows} fresh Prefill rows")
    require(a.arm != "gdn-register-l2" or len(prompt) - 1 >= 4096,
            "GDN register L2 needs at least 4096 prefilled IDs")
    require(a.arm not in ISOLATED_MTP_ARMS or (a.max_new >= 8 and draft == 95324),
            "isolated MTP A/B needs 95,324 draft IDs and at least 8 new tokens")
    require(a.arm not in {"ple-q8-transfer", "ple-q8-image", "ple-q8-groups"} or len(prompt) - 1 >= 4096,
            "PLE transfer requires >=4096 prefill tokens")
    require(a.decode_bin_tokens == 0 or a.decode_bin_tokens >= 8, "--decode-bin-tokens must be 0 or >= 8")
    if a.arm in PINNED_MTP_ARMS:
        require(len(prompt) + a.max_new + 2 <= a.max_context, "pinned T3 needs final-window headroom")
    if a.arm == MTP_LIVE_ARM:
        require(a.max_context >= MTP_LIVE_CAP, "MTP live attention needs at least 32768 target context cells")
    if a.arm == WIDE_MASK_ARM:
        require(len(prompt) >= 131072 and not a.kv_resident and 33792 < a.max_context // 4 + 2 <= 262146,
                "QSA wide masks needs a prompt of at least 131072 IDs, resident INT8 and a genuinely wide selector pitch")
    if a.arm in QSA_PAGE_WAVE_ARMS:
        dense = QSA_PAGE_WAVE_ARMS[a.arm]
        require(not a.kv_resident and (len(prompt) + a.max_new <= 2051 if dense else len(prompt) >= 2052),
                "page-Wave32 needs resident INT8 with matched dense/sparse context")
    if a.arm in FIXED_T3_ARMS:
        require(getattr(a, "session3_controls", False) and not a.decode_bin_tokens,
                "fixed T3 requires Session 3 controls and untraced timing (no draft probabilities)")
        require(len(prompt) + a.max_new + 2 <= a.max_context, "fixed T3 needs final-window headroom")
    if a.arm in MTP_PREFILL_PACKET_ARMS.keys() | SWIFT_LM_ARMS.keys() | {DF2_GRID_ARM}:
        require(not a.kv_resident and not getattr(a, "campaign_proof", False),
                "case-specific prefill contrast needs nonpaged resident INT8 KV and no campaign projection")
    if a.arm in SWIFT_LM_ARMS:
        require(len(prompt) == 8193 and slots is not None and getattr(a, "inplace_receipt", None)
                and not a.decode_bin_tokens and getattr(a, "decode_wall_receipt", False)
                and not getattr(a, "session3_controls", False),
                "Swift LM needs in-place GGUF, fixed cache slots and one untraced 8192-row prefill")
    if a.arm in MTP_PREFILL_PACKET_ARMS:
        require(not getattr(a, "session3_controls", False) and 65 <= len(prompt) <= 8193,
                "MTP compact packet needs one fresh contiguous prompt (65..8193 IDs)")
    if a.arm == DF2_GRID_ARM:
        require(1025 <= len(prompt) <= 8193, "DFlash2 context grid needs a fresh 1025..8193 ID prompt")
    if a.arm in DF2_ARMS:
        require(a.max_new >= 8 and len(prompt) + a.max_new + a.df2_cap - 1 <= a.max_context,
                "DFlash2 cap trial needs at least 8 outputs and full last-window context headroom")
    if a.arm in T4_PROB_ARMS:
        require(not getattr(a, "session3_controls", False) and len(prompt) + a.max_new + 3 <= a.max_context,
                "isolated T4 needs final-window headroom and no Session 3 controls")
    require(a.arm not in SPEC_ARMS or not a.decode_bin_tokens,
            "spec-width arms require untraced timings; legacy bins assume width 3")
    require(a.repeats >= 3, "at least three timed pairs required")
    return stamps, prompt, vocab, draft, digests


def engine_command(a, profile, extra, *, spec=3, plain=False):
    if getattr(a, "arm", None) in DF2_ARMS:
        draft = ["--draft", "dflash2", "--draft-model", a.df2_pack, "--draft-fallback", "none",
                 "--mtp-draft-vocab", a.vocab, "--draft-tap", "block-input"]
    else:
        draft = [] if plain else ["--mtp", a.mtp, "--mtp-draft-vocab", a.vocab]
    cache = getattr(a, "uniform_slot_budget", None) or getattr(a, "expert_cache_slots", None) or "auto"
    resident = getattr(a, "kv_resident", 0)
    kv = ["--kv-resident", resident] if resident else []
    short_arena = {"gdn-conv-bundle", "gdn-conv-bundle-norm", "gdn-bundle-inline-gate", "gdn-inline-gate-history",
                   *PFG_ARMS, *QSA_STAGE_ROWS_ARMS, *SWIFT_LM_ARMS, *MTP_PREFILL_PACKET_ARMS, DF2_GRID_ARM}
    prefill = 8192 if getattr(a, "arm", None) in short_arena else 16384
    return list(map(str, (a.binary, "--pack", a.pack, "--native", a.native,
                          "--ple-gguf", a.ple, "--ple-io", "direct",
                          "--expert-profile", profile, "--expert-cache", cache,
                          "--expert-cache-per-layer", "--resident-experts", "--kv", "int8",
                          *draft, "--spec", spec, *extra,
                          "--prefill", prefill, "--max-context", getattr(a, "max_context", 32768), *kv, "--greedy")))


def command(a, side):
    profile = a.candidate_profile if side == "B" and a.arm == "profile" else a.profile
    spec, suffix = spec_settings(a.arm, side)
    plain = plain_mode(a, side)
    if a.arm in DF2_ARMS:
        spec, suffix = a.df2_cap, 0
    if a.arm in T4_PROB_ARMS:
        spec = 4
    # Native IQ rejects --spec 1. Keep the same five-row verifier capacity
    # while the plain path uses a single row and never loads a drafter.
    if plain:
        spec, suffix = 5, 0
    if getattr(a, "session3_controls", False):
        extra = ["--suffix-draft", 0, "--vram-reserve-mib", 64, "--pcie-frac", 1]
    else:
        extra = ["--suffix-draft", 0 if a.arm in ISOLATED_MTP_ARMS else suffix]
    if plain:
        extra += ["--mtp-max-t", 1]
    if a.arm in {"mtp-direct-rows", "mtp-round-chain", "gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi",
                 "hc-input-multi"} | HC_R17_MULTI | MTP_R18_ARMS | PINNED_MTP_ARMS:
        extra += ["--mtp-max-t", 3, "--lookup-max-t", 0]
    if a.arm == MTP_LIVE_ARM:
        extra += ["--mtp-window", MTP_LIVE_CAP]
    if a.arm in DF2_ARMS:
        extra += ["--draft-cap", spec, "--mtp-max-t", spec, "--draft-conf", 0, "--spec-min-p", 0,
                  "--lookup-chain", 0, "--lookup-max-t", 0, "--adapt-every", 0, "--adapt-swaps", 0,
                  "--no-prefill-borrow", "--pipeline-windows", 0]
    if a.arm in T4_PROB_ARMS:
        extra += ["--mtp-max-t", 4, "--lookup-max-t", 0, "--adapt-every", 0, "--adapt-swaps", 0,
                  "--no-prefill-borrow", "--pipeline-windows", 0]
    if a.arm in {"terminal-verify-commit", "hc-fold-multi", "hc-input-multi"} | HC_R17_MULTI | MTP_R18_ARMS | PINNED_MTP_ARMS:
        extra += ["--adapt-every", 0, "--adapt-swaps", 0, "--no-prefill-borrow", "--pipeline-windows", 0]
    elif a.arm == "gdn-replay-prefix":
        extra += ["--spec-split", "--adapt-every", 0, "--adapt-swaps", 0, "--no-prefill-borrow"]
    elif a.arm == "qsa-terminal-state":
        extra += ["--pipeline-windows", 0]
    if a.arm == PLAIN_SPEC or a.arm in PLAIN_ONLY_ARMS:
        extra += ["--lookup-max-t", 0, "--adapt-every", 0, "--adapt-swaps", 0, "--no-prefill-borrow"]
    if a.arm in FIXED_T3_ARMS:
        extra += ["--mtp-max-t", 3, "--lookup-max-t", 0]
    if a.arm in QSA_PAGE_WAVE_ARMS or a.arm in Q6_WIDE_ARMS or a.arm in {WIDE_MASK_ARM, PLE_VERIFY_Q8_ARM}:
        extra += ["--pipeline-windows", 0]
    if a.arm in {"q4-packed", "mtp-q4-ordered", PACKED_IDS_ARM} or (side == "B" and a.arm == "q4-head"):
        extra += ["--mtp-q4", "head"]
    if a.arm == "fetch-rebase" and not getattr(a, "session3_controls", False):
        extra += ["--pcie-frac", 1]
    if a.arm in PARTIAL_DEVICE_HITS_ARMS:
        extra += ["--pcie-frac", 0]
    if a.arm in {"ple-compact-plan", "ple-flight-join", "ple-dense-read", PLE_WINDOW_ARM}:
        extra += ["--stats"]
    if a.arm in SWIFT_LM_ARMS:
        extra += ["--adapt-every", 0, "--adapt-swaps", 0, "--no-prefill-borrow", "--pipeline-windows", 0]
    if a.arm in PREFILL_LAYOUT_ARMS:
        extra += ["--no-prefill-borrow"]
    cmd = engine_command(a, profile, extra, spec=spec, plain=plain) + ["--tokens-file", str(a.tokens), "--max-new", str(a.max_new)]
    if a.arm == "compute-profile" and side == "B":
        # Time-limit the engine inside the wrapper, not the wrapper itself.
        # subprocess.run(timeout=...) would SIGKILL the restoration trap.
        return ["bash", str(COMPUTE_WRAPPER), "--gpu-profile-only", "--card", a.compute_card, "--",
                "timeout", "--signal=TERM", "--kill-after=10s", "1800s", *cmd]
    if getattr(a, "stop_eos", False):
        cmd.insert(-2, "--stop-eos")  # keep --max-new COUNT last for the quality launch
    if a.arm == "binary" and side == "B":
        cmd[0] = str(a.candidate_binary)
    return cmd


def compute_profile_plan(card):
    p = subprocess.run(["bash", str(COMPUTE_WRAPPER), "--dry-run", "--gpu-profile-only", "--card", card],
                       text=True, capture_output=True, timeout=10)
    require(p.returncode == 0, f"unsafe or unavailable GPU power profile: {p.stderr.strip()}")
    ids = _GPU_PROFILE_RE.search(p.stdout)
    require(ids and ids[1] != ids[2] and "DPM auto -> manual -> auto" in p.stdout,
            "COMPUTE control must start in auto DPM, not already in COMPUTE")
    return ids.groups()


def swap(vmstat=Path("/proc/vmstat")):
    fields = {}
    keys = ("pswpin", "pswpout", "pgmajfault")
    for line in vmstat.read_text().splitlines():
        parts = line.split()
        if parts and parts[0] in keys:
            require(len(parts) == 2 and parts[0] not in fields, "invalid /proc/vmstat counters")
            fields[parts[0]] = parts[1]
    require(len(fields) == len(keys), "missing swap or major-fault counters in /proc/vmstat")
    counters = tuple(int(fields[k]) for k in keys)
    require(min(counters) >= 0, "negative VM counters in /proc/vmstat")
    return counters


def swap_used_kib(meminfo=Path("/proc/meminfo")):
    values = {}
    for line in meminfo.read_text().splitlines():
        if line.startswith(("SwapTotal:", "SwapFree:")):
            parts = line.split()
            key = parts[0].rstrip(":")
            require(len(parts) == 3 and parts[2] == "kB" and key not in values, "invalid swap fields")
            values[key] = int(parts[1])
    require("SwapTotal" in values and "SwapFree" in values, "missing SwapTotal/SwapFree in /proc/meminfo")
    require(values["SwapTotal"] >= 0 and values["SwapFree"] >= 0, "negative SwapTotal/SwapFree in /proc/meminfo")
    require(values["SwapFree"] <= values["SwapTotal"], "SwapFree exceeds SwapTotal in /proc/meminfo")
    return values["SwapTotal"] - values["SwapFree"]


def check_kld_gate(kl_values, limit=LIMIT):
    require(not isinstance(limit, bool) and isinstance(limit, (int, float))
            and math.isfinite(limit) and limit >= 0.0,
            f"invalid KL limit: {limit!r}")
    require(bool(kl_values), "empty quality KL list")
    numeric_kls = []
    for kl in kl_values:
        require(not isinstance(kl, bool) and isinstance(kl, (int, float)),
                f"non-numeric KL value: {kl!r}")
        kl_f = float(kl)
        require(math.isfinite(kl_f) and 0.0 <= kl_f <= limit,
                f"KL non-finite, negative, or > {limit}")
        numeric_kls.append(kl_f)
    return max(numeric_kls)


def needle_gate_report(passed, total):
    if passed is None:
        return {
            "required": "3/3",
            "passed": None,
            "total": None,
            "pass": None,
            "status": "not_run_in_ab_harness",
        }
    ok = passed == 3 and total == 3
    return {
        "required": "3/3",
        "passed": passed,
        "total": total,
        "pass": ok,
        "status": "pass" if ok else "fail",
    }


@functools.lru_cache(maxsize=256)
def _compile_counter_re(pattern):
    return re.compile("^" + pattern, re.M)


def counter(text, pattern):
    matches = _compile_counter_re(pattern).findall(text)
    require(len(matches) == 1, "missing, duplicate or invalid engine counter: " + pattern)
    return matches[0]


def check_rate(name, n, duration, speed):
    # The generator rounds milliseconds to 0.1 and rates to 0.01.
    require(math.isfinite(speed) and speed > 0, f"invalid {name} rate")
    require(math.isfinite(duration), f"invalid {name} duration")
    require((duration - 0.05) * (speed - 0.005) <= n * 1000 <=
            (duration + 0.05) * (speed + 0.005), f"inconsistent {name} duration and rate")


def prompt_identity(prompt, *, keep_echo=False):
    # The engine prints each ID with one leading ASCII space. Store the
    # same bounded chunks only when repeated stdout validation needs them;
    # strip the very first space for the existing receipt's canonical hash.
    digest, echo = hashlib.sha256(), []
    for start in range(0, len(prompt), 4096):
        text = " " + " ".join(map(str, prompt[start:start + 4096]))
        digest.update((text if start else text[1:]).encode("ascii"))
        if keep_echo:
            echo.append(text)
    return digest.hexdigest(), tuple(echo)


def cached_prompt_identity(path, stamp, prompt, keep_echo, cache):
    if cache is None:
        return prompt_identity(prompt, keep_echo=keep_echo)
    require(input_stamp(path) == stamp, f"input changed before formatting: {path}")
    cached_stamp, by_mode = cache.setdefault(path, (stamp, {}))
    require(cached_stamp == stamp, f"input changed across formatted prompts: {path}")
    if keep_echo not in by_mode:
        if not keep_echo and True in by_mode:
            # The digest is independent of whether canonical echo chunks were kept.
            by_mode[False] = by_mode[True][0], ()
        else:
            by_mode[keep_echo] = prompt_identity(prompt, keep_echo=keep_echo)
    return by_mode[keep_echo]


def prompt_digest(prompt):
    return prompt_identity(prompt)[0]


def canonical_echo_matches(line, start, echo, end=None):
    if end is None:
        end = len(line)
    for chunk in echo:
        if not line.startswith(chunk, start, end):
            return False
        start += len(chunk)
    return start == end or (end - start <= 2 and line[start:end] in ("\n", "\r\n"))


def prompt_echo_matches(line, start, prompt):
    # The runtime emits one line. Compare bounded groups without allocating
    # another prompt-sized list of strings and Python integers.
    n = 0
    while start < len(line):
        end = min(start + 65536, len(line))
        while end < len(line) and not line[end].isspace():
            end += 1
            # Native IDs have at most ten digits; reject a malformed numeral
            # instead of extending the scratch split without bound.
            if end - start > 65536 + 32:
                return False
        words = line[start:end].split()
        if n + len(words) > len(prompt):
            return False
        try:
            expected = prompt[n:n + len(words)]
            found = list(map(int, words))
            if found != (expected if isinstance(expected, list) else list(expected)):
                return False
        except ValueError:
            return False
        n += len(words)
        start = end
    return n == len(prompt)


_PROMPT_PREFIX_RE = re.compile(r"prompt +:")


def compact_prompt_log(source, dest, prompt, receipt, *, verify=True, echo=()):
    lines = []
    first_echo = None
    valid = False
    count = 0
    for line in source:
        match = _PROMPT_PREFIX_RE.match(line) if line.startswith("prompt") else None
        if not match:
            lines.append(line)
            continue
        count += 1
        if count == 1:
            first_echo = len(lines)
            valid = verify and ((echo and canonical_echo_matches(line, match.end(), echo))
                                or prompt_echo_matches(line, match.end(), prompt))
            lines.append("prompt echo omitted (not yet verified)\n")
    if count == 1 and valid:
        lines[first_echo] = receipt + "\n"
    # Do not keep the long echo in the diagnostic text used by subsequent
    # counter extraction. On failure, retain everything else for diagnosis.
    text = "".join(lines)
    if dest is not None:
        dest.write(text)
    if verify:
        require(count == 1 and valid, "prompt changed (missing, duplicate or mismatched engine echo)")
    return text


def parse(text, prompt, count, *, echo=()):
    matches = re.finditer(r"^prompt +: (.+)", text, re.M)
    row = next(matches, None)
    require(row is not None and next(matches, None) is None,
            "prompt changed (missing or duplicate engine echo)")
    require((echo and canonical_echo_matches(text, row.start(1) - 1, echo, row.end(1)))
            or list(map(int, row[1].split())) == prompt, "prompt changed")
    # The on-disk log is unchanged. Counter regexes no longer rescan its
    # potentially million-ID line after the complete echo has been verified.
    return parse_counters(text[:row.start()] + text[row.end():], len(prompt), count)


def parse_counters(text, prompt_tokens, count):
    ids = list(map(int, counter(text, r"output +: (.+)").split()))
    require(len(ids) == count, "short output")
    resident = counter(text, r"resident RAM +.*?, (\d+) blob reads from the file")
    reads, mb = counter(text, r"expert tiers +decode: RAM \d+ blobs, files (\d+) blobs, ([\d.]+) MB read from the files")
    require(int(resident) == int(reads) == 0 and float(mb) == 0, "expert spill (file reads)")
    metrics = {"expert_file_reads": int(resident), "expert_decode_file_reads": int(reads),
               "expert_decode_file_mb": float(mb)}
    # The older "prompt copies" field includes startup and is rounded to
    # 0.1 MB. Never count it as a measurement of the prompt interval.
    prefill_bytes = None
    if re.search(r"^prefill expert file bytes", text, re.M):
        prefill_bytes = int(counter(text, r"prefill expert file bytes: (\d+)$"))
        require(prefill_bytes == 0, "expert spill (prefill file bytes)")
    metrics["expert_prefill_file_bytes"] = prefill_bytes
    for name, n in (("decode", count), ("prefill", prompt_tokens - 1)):
        pattern = rf"{name} +(\d+) tokens in ([\d.]+) ms +-> +([\d.]+) tok/s"
        if name == "prefill":
            pattern += r" +\(time to first token ([\d.]+) ms\)"
        tokens, ms, rate, *ttft = counter(text, pattern + "$")
        require(int(tokens) == n, f"wrong {name} token count")
        duration, speed = float(ms), float(rate)
        check_rate(name, n, duration, speed)
        metrics[name] = speed
        metrics[name + "_ms"] = duration
        if ttft:
            require(math.isfinite(float(ttft[0])) and float(ttft[0]) >= duration, "invalid time to first token")
            metrics["ttft_ms"] = float(ttft[0])
    return ids, metrics


def decode_wall_evidence(text, metrics, count):
    """Native first round through final drain, not TTFT + sum of round timers."""
    lines = [line for line in text.splitlines() if line.startswith("native decode wall")]
    require(len(lines) == 1, "missing or duplicate native decode wall")
    receipt = re.fullmatch(r"native decode wall: committed=(\d+) rounds=(\d+) wall_us=(\d+) final_drain_us=(\d+)",
                           lines[0])
    require(receipt, "malformed native decode wall")
    committed, rounds, wall, drain = map(int, receipt.groups())
    # Legacy stdout timers round to 0.1 ms, the new wall truncates to us.
    # Prefill is disjoint. TTFT includes the first decode round; don't add it.
    require(committed == count and rounds == metrics["speculation"]["rounds"]
            and 0 <= drain < wall and metrics["decode_ms"] * 1000 <= wall - drain + 51
            and metrics["prefill_ms"] * 1000 + wall <= metrics["process_seconds"] * 1e6 + 51,
            "inconsistent native decode wall")
    return dict(decode_wall_us=wall, final_drain_us=drain, committed_per_wall_second=committed * 1e6 / wall)


def spec_totals(text, count, widths=(3, 5)):
    # generate.cpp expands --spec 3 to 5 with --suffix-draft enabled.
    # The first round is TTFT: it always verifies just one row, with no
    # drafts. The last one may accept more rows than --max-new emits.
    fields = counter(text, r"speculation +(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) ")
    rounds, width, accepted, drafts = map(int, fields)
    require(width in widths, "inconsistent speculation counters")
    validate_counts(rounds, width, accepted, drafts, count)
    return dict(rounds=rounds, width=width, accepted=accepted, drafts=drafts)


def unused_draft_probability_evidence(text, side, totals):
    prefix = "strata mtp: unused probability "
    lines = [line for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == 1, "missing or duplicate unused probability receipt")
    match = re.fullmatch(prefix + r"mode=([01]) rows=(\d+) neural=(\d+)", lines[0])
    require(match, "malformed unused probability receipt")
    mode, vocab, neural = map(int, match.groups())
    require(mode == (side == "B") and vocab == 95324 and totals["width"] == 4
            and neural == totals["drafts"] == 3 * (totals["rounds"] - 1) and neural > 0,
            "confidence elision did not cover the full native T4 draft schedule")
    return dict(vocab=vocab, neural=neural)



def packed_ids_evidence(diagnostic, side, totals):
    prob = unused_draft_probability_evidence(diagnostic, side, totals)
    mode, vocab, done = map(int, _one_receipt(
        diagnostic, "strata mtp: packed Wave32 IDs ", r"mode=([01]) rows=(\d+) completed=(\d+)"))
    require((mode, vocab, done) == (int(side == "B"), prob["vocab"], prob["neural"]),
            "packed Q4 IDs path and confidence-elision schedule disagree")
    return prob


def accepted_per_round(text, rounds, width, accepted):
    fields = counter(text, r"accepted per round +([^\n]+)$").split()
    hist = []
    for depth, entry in enumerate(fields):
        value = re.fullmatch(rf"{depth}:(\d+)", entry)
        require(value, "malformed accepted per round histogram")
        hist.append(int(value[1]))
    require(len(hist) == width and hist[0] >= 1 and sum(hist) == rounds
            and sum(d * v for d, v in enumerate(hist)) == accepted, "inconsistent accepted per round histogram")
    return hist


def df2_port_receipt(arm, diagnostic, side, cap):
    mode = int(side == "B")
    if arm == "df2-mask-reuse":
        got = tuple(map(int, _one_receipt(diagnostic, "strata dflash2: mask reuse=",
                                        r"([01]) width=(\d+) rows=(\d+)")))
        require(got == (mode, 2048, 2 if mode else 8), "DFlash2 mask reuse used a different embed path")
        return dict(mode=mode, width=got[1], embedding_rows=got[2])
    if arm == "df2-warm-cap":
        got = tuple(map(int, _one_receipt(diagnostic, "strata dflash2: warm cap=",
                                        r"([01]) prepared=(\d+) drafts=(\d+)")))
        require(got == (mode, cap if mode else 8, cap - 1), "DFlash2 warmup used a different cap")
        return dict(mode=mode, warmed=got[1], drafts=got[2])
    if arm == DF2_FINAL_ARM:
        got = tuple(map(int, _one_receipt(diagnostic, "strata dflash2: final writes ",
                                        r"mode=([01]) residual=([01]) planar=([01])")))
        require(got == (mode, 1 - mode, 1 - mode),
                "DFlash2 final writes used the wrong route or a reused selector")
        return dict(mode=mode, residual=got[1], planar=got[2])
    raise ValueError(f"unknown DFlash2 port arm: {arm}")


def mtp_prefill_packet_evidence(diagnostic, side, mapped, prompt_tokens):
    mode, sync, rows, words = map(int, _one_receipt(diagnostic, "strata mtp: prefill packet ",
        r"mode=([01]) mapped=([01]) rows=(\d+) words=(\d+)"))
    # The runner fixes max_t=3 and the Swift head count is 16. Every
    # conditioning row must reach the drafter (no floor/batch bypass).
    expected = rows + 2 * ((rows + 2) // 3) if mode else rows * (1 + 4 + 16)
    require(mode == int(side == "B") and sync == mapped and rows == prompt_tokens - 1
            and rows >= 64 and words == expected, "wrong MTP compact packet route or incomplete rows")
    return dict(mapped=mapped, rows=rows, words=words, gpu=native_gpu_evidence(diagnostic, required=True))


def df2_context_grid_evidence(diagnostic, side, prompt_tokens):
    mode, rows, fc, kv, fused, omitted = map(int, _one_receipt(diagnostic,
        "strata dflash2: context grid ",
        r"mode=([01]) rows=(\d+) fc=(\d+) kv=(\d+) fused_pos=(\d+) omitted_iota=(\d+)"))
    # Fresh generate(), one chunk: prefill ends at the penultimate token;
    # taps start at max(0, prompt_tokens-2047). The 2064-row ring keeps
    # every one of those rows. The <=8-row tail uses the old GEMM only.
    expected = min(prompt_tokens - 1, 2046)
    batches = (expected + 63) // 64
    grids = batches - int(0 < expected % 64 <= 8)
    require(rows == expected and rows >= 1024 and mode == int(side == "B") and omitted == 0
            and (fc, kv, fused) == (grids * mode, 5 * grids * mode, batches * mode),
            "DFlash2 context grid missing completed FC/KV tiles or wrong conditioning rows")
    return dict(rows=rows, fc_grids=fc, kv_grids=kv, fused_pos=fused, small_tail_fallback=bool(batches != grids))


def df2_prefix_evidence(output, diagnostic, side, cap, vocab, count):
    gpu = native_gpu_evidence(diagnostic, required=True)
    capture_ms = int(counter(diagnostic, r"strata generate: DFlash2 drafter on \(.+, graphs captured in (\d+) ms\), "
                                         r"no MTP layer is loaded \(--draft-fallback none\)$"))
    subset = int(counter(diagnostic, r"strata dflash2: (\d+)-token draft head \([\d.]+ MiB\), "
                                    r"drafter \d+ MiB of VRAM \(Q4_0 weights\)$"))
    require(subset == vocab and re.search(r"^strata dflash2: selector codebooks: Q4_0 rows ", diagnostic, re.M)
            and not re.search(r"^strata mtp:", diagnostic, re.M),
            "wrong DFlash2 subset, MTP fallback or Q4 selector layout")
    require(not re.search(r"^(suffix drafts|lookup chain|follow|probabilistic accept) +", output, re.M),
            "DFlash2 prefix compared a different draft or acceptance policy")
    spec = read_speculation(output, cap, count=count)
    totals = {k: spec[k] for k in ("rounds", "width", "accepted")}
    totals["drafts"] = spec["offered"]
    hist = accepted_per_round(output, totals["rounds"], cap, totals["accepted"])
    values = _one_receipt(diagnostic, "strata dflash2: causal prefix ",
                          r"mode=([01]) physical=(\d+) active=(\d+) drafts=(\d+) layers=(\d+) "
                          r"completed=(\d+) ineligible=(\d+) digest=([0-9a-f]{16})")
    mode, physical, active, drafts, layers, completed, ineligible = map(int, values[:-1])
    require((mode, physical, active, drafts, layers, ineligible) == (int(side == "B"), 8, cap, cap-1, 1, 0)
            and 0 < completed == totals["rounds"] - 1 and totals["drafts"] == completed * drafts,
            "DFlash2 prefix did not cover every final-layer graph replay at the requested cap")
    return dict(speculation=totals, accepted_per_round=hist, df2_capture_ms=capture_ms,
                df2_prefix_route=dict(gpu=gpu, completed=completed, active_rows=active, digest=values[-1]))


def mode_evidence(text, totals, count, plain, quality, *, suffix_disabled=False):
    rounds, width, offered, accepted = (totals[k] for k in ("rounds", "width", "drafts", "accepted"))
    metrics = {"accepted_per_round": accepted_per_round(text, rounds, width, accepted)}
    if plain:
        require(rounds == count and offered == accepted == 0
                and not re.search(r"^(suffix drafts|lookup chain|follow) +", text, re.M),
                "plain run did not use only single rows")
        return metrics
    if suffix_disabled:
        require(not re.search(r"^(suffix drafts|lookup chain|follow) +", text, re.M),
                "isolated MTP comparison must not use suffix/lookup chains")
        sfx_rounds = sfx_accepted = sfx_offered = 0
    else:
        sfx_rounds, sfx_accepted, sfx_offered = map(int, counter(
            text, r"suffix drafts +(\d+) windows, drafts accepted (\d+) of (\d+)$"))
    require(0 <= sfx_rounds < rounds and sfx_accepted <= min(sfx_offered, accepted)
            and sfx_offered <= min(sfx_rounds * (width - 1), offered), "inconsistent suffix drafts")
    mtp_offered, mtp_accepted = offered - sfx_offered, accepted - sfx_accepted
    # Width five includes suffix capacity, not four neural proposals.
    # The separate native T4 contrast disables suffix and requires three.
    neural_depth = 3 if width == 4 and suffix_disabled else 2
    require(mtp_accepted <= mtp_offered <= neural_depth * (rounds - 1 - sfx_rounds), "inconsistent MTP drafts")
    require(quality or mtp_offered > 0, "no MTP draft proposals in the speculative sample")
    metrics["draft_sources"] = {"suffix": {"rounds": sfx_rounds, "offered": sfx_offered, "accepted": sfx_accepted},
                               "mtp": {"offered": mtp_offered, "accepted": mtp_accepted}}
    return metrics


class ModeTrace:
    """Aggregate verified windows without retaining one record per decode round."""

    def __init__(self, width):
        self.hist = [1] + [0] * (width - 1)  # TTFT has no trace row.
        self.test_limits = [0] * width
        self.suffix = dict(rounds=0, offered=0, accepted=0)

    def add(self, rows, accepted, suffix):
        self.hist[accepted] += 1
        # Tested depths form the contiguous range [1, min(proposals, accept+1)].
        self.test_limits[min(rows - 1, accepted + 1)] += 1
        if suffix:
            self.suffix["rounds"] += 1
            self.suffix["offered"] += rows - 1
            self.suffix["accepted"] += accepted

    def check(self, metrics, plain):
        require(self.hist == metrics["accepted_per_round"]
                and (plain or self.suffix == metrics["draft_sources"]["suffix"]),
                "trace disagrees with accepted lengths or suffix drafts")
        tested, kept = 0, 0
        result = []
        for depth in range(len(self.hist) - 1, 0, -1):
            tested += self.test_limits[depth]
            kept += self.hist[depth]
            result.append(dict(depth=depth, prefix_tested=tested, prefix_accepted=kept,
                               conditional_acceptance=kept/tested if tested else None))
        return result[::-1]


def trace_round_us(duration):
    whole, dot, frac = duration.partition(".")
    if not (whole.isascii() and whole.isdecimal()
            and (not dot or (1 <= len(frac) <= 3 and frac.isascii() and frac.isdecimal()))):
        raise ValueError("invalid trace timing")
    us = int(whole) * 1000 + (int(frac.ljust(3, "0")) if dot else 0)
    if not us:
        raise ValueError("invalid trace timing")
    return us


def decode_bins(path, text, count, step, decode_ms, *, context_left=None, mode_metrics=None,
                windows=None, plain=False):
    """Single-run native STRATA_SPEC_TRACE, not --serve. Keep each round's full cost
    and emitted burst together, reporting actual 1-based boundaries instead of
    interpolating across them. Token 1 belongs to TTFT and has no trace record.
    """
    totals = spec_totals(text, count)
    width = totals["width"]
    mode = ModeTrace(width) if mode_metrics is not None else None
    emitted, rounds, accepted, drafts = 1, 1, 0, 0
    bins = []
    work = [None] * (2 * (width + 1))
    # generate.cpp prints %.3f milliseconds. Sum integer microseconds:
    # 10.100 + 20.200 must tie 10.000 + 20.300 even in a zero-tolerance
    # comparison. Only rounds after the first have trace entries.
    start, boundary, in_bin, bin_us, elapsed_us = 2, min(step, count), 0, 0, 0
    require(math.isfinite(decode_ms * 1000) and decode_ms > 0, "invalid reported decode time")
    max_us = round(decode_ms * 1000) + 50 + (totals["rounds"] - 1) * 0.5
    with path.open() as stream:
        for line in stream:
            t, a, sfx, duration, *probs = line.split()
            t, a = int(t), int(a)
            require(emitted < count and 0 <= a < t <= width and sfx in ("0", "1")
                    and (sfx == "1" or t <= 3), "invalid trace window")
            require(not plain or (t == 1 and sfx == "0"), "non-plain dispatch in single-row trace")
            us = trace_round_us(duration)
            require(len(probs) == width - 1 and all(0 <= float(p) <= 1 for p in probs),
                    "invalid trace timing/probability")
            # p = prompt_tokens - 1 + emitted. The last burst can exceed
            # --max-new but the entire verification window must fit.
            require(context_left is None or emitted - 1 + t <= context_left,
                    "trace window exceeds available context")
            suffix = sfx == "1"
            if mode is not None:
                mode.add(t, a, suffix)
            if windows is not None:
                # Timestamped profiler correlation still needs each round.
                windows.append((emitted, t, a, int(suffix)))
            rounds += 1
            accepted += a
            drafts += t - 1
            committed_now = min(a + 1, count - emitted)
            emitted += committed_now
            # A bounded index preserves (width, suffix) output order without
            # hashing a tuple or doing five string-key lookups per trace row.
            key = 2 * t + suffix
            group = work[key]
            if group is None:
                group = work[key] = [0, 0, 0, 0, 0]
            group[0] += 1
            group[1] += committed_now
            group[2] += t - a - 1
            group[3] += a + 1 - committed_now
            group[4] += us
            in_bin += 1
            bin_us += us
            elapsed_us += us
            require(elapsed_us <= max_us, "trace exceeds reported decode time")
            if emitted >= boundary:
                n = emitted - start + 1
                by_window = []
                verified = rejected = clipped = 0
                for key, g in enumerate(work):
                    if g is None:
                        continue
                    row_width, tag = divmod(key, 2)
                    work[key] = None
                    rows = row_width * g[0]
                    verified += rows
                    rejected += g[2]
                    clipped += g[3]
                    by_window.append(dict(width=row_width, suffix_tag=bool(tag), verified_rows=rows,
                                          rounds=g[0], committed=g[1], rejected_rows=g[2],
                                          clipped_rows=g[3], round_us=g[4]))
                require(verified == n + rejected + clipped, "inconsistent verifier row accounting")
                account = dict(verified_rows=verified, rejected_rows=rejected,
                               clipped_rows=clipped, by_window=by_window)
                bins.append(dict(first_token=start, last_token=emitted, tokens=n,
                                 rounds=in_bin, round_us=bin_us, round_ms=bin_us / 1000,
                                 tok_s=n * 1_000_000 / bin_us, verify_work=account))
                start, boundary, in_bin, bin_us = emitted + 1, min(boundary + step, count), 0, 0
    require(emitted == count and (rounds, accepted, drafts) ==
            (totals["rounds"], totals["accepted"], totals["drafts"]),
            "incomplete or inconsistent speculative trace")
    if mode is not None:
        mode_metrics["traced_acceptance_by_depth"] = mode.check(mode_metrics, plain)
    return bins


def committed(path, pos, count, vocab, totals, *, digest=None):
    with path.open("rb") as stream:
        yield from committed_stream(stream, pos, count, vocab, totals, digest=digest)


def committed_stream(stream, pos, count, vocab, totals, *, digest=None,
                     start=0, stop=None, first_seq=0):
    # The next header gives the accepted prefix + 1. Seek over rejected
    # rows instead of retaining windows. A serving request is a bounded view
    # of the original capture; preserve its sequence numbers.
    end, record, drafts, accepted = pos + count, 0, 0, 0
    offered = totals["drafts"] if "drafts" in totals else totals["offered"]
    initial = os.fstat(stream.fileno())
    size = initial.st_size if stop is None else stop
    require(0 <= start < size <= initial.st_size and first_seq >= 0, "missing or invalid LOGS range")
    stream.seek(start)

    def read_header():
        available = size - stream.tell()
        if available == 0:
            return b""
        require(available >= 24, "incomplete LOGS header")
        header = stream.read(24)
        require(len(header) == 24, "incomplete LOGS header")
        return header

    discard = memoryview(bytearray(256 * 1024)) if digest is not None else None
    header = read_header()
    require(header, "missing first verify record")
    while header:
        magic, t, v, seq, p = struct.unpack("<4iq", header)
        require(magic == 0x53474F4C and 1 <= t <= totals["width"] and v == vocab and seq == first_seq + record
                and (record or t == 1) and record < totals["rounds"]
                and pos <= p < end and (record or p == pos), "invalid LOGS header")
        if digest is not None:
            digest.update(header)
        offset = stream.tell()
        next_offset = offset + t * vocab * 4
        require(next_offset <= size, "incomplete verify window")
        stream.seek(next_offset)
        header = read_header()
        next_pos = struct.unpack("<4iq", header)[-1] if header else end
        require(0 < next_pos - p <= t and next_pos <= end, "gap or overlap in verify dump")
        drafts += t - 1
        if header:
            accepted += next_pos - p - 1
        else:
            # EOF alone cannot delimit the final committed prefix. If
            # a later dump vanished, its rows may appear to fit inside
            # this window's *rejected* suffix. Require independent totals.
            final_accepted = totals["accepted"] - accepted
            require(record + 1 == totals["rounds"] and drafts == offered
                    and end - p - 1 <= final_accepted < t, "LOGS window totals disagree with engine")
        stream.seek(offset)
        for _ in range(next_pos - p):
            row = array.array("f")
            row.fromfile(stream, vocab)
            if digest is not None:
                # Hash file-order bytes before converting on big-endian
                # hosts. The exact receipt also covers signed zero.
                digest.update(memoryview(row).cast("B"))
            if sys.byteorder != "little":
                row.byteswap()
            yield row
        if digest is not None:
            remaining = (t - (next_pos - p)) * vocab * 4
            while remaining:
                nread = stream.readinto(discard[:min(remaining, len(discard))])
                require(nread is not None and nread > 0, "incomplete rejected verifier rows")
                digest.update(discard[:nread])
                remaining -= nread
        stream.seek(next_offset + len(header))
        record += 1
    if digest is not None or stop is not None:
        final = os.fstat(stream.fileno())
        require((initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns)
                == (final.st_size, final.st_mtime_ns, final.st_ctime_ns),
                "LOGS changed during quality validation")


def quality_kl(x, y, exact):
    # Compare bytes, not floats: an exact path must even preserve signed zeros.
    # Use the byte comparison instead of memoryview's elementwise comparison.
    raw = memoryview(x).cast("B").tobytes()
    if raw == memoryview(y).cast("B").tobytes():
        normal = False
        if isinstance(x, array.array) and x.typecode == "f" and x.itemsize == 4:
            # Native FP32 sign/exponent byte: exponent 255 is impossible
            # unless the byte is 0x7f or 0xff. Rare large finite words can
            # also have these bytes, so resolve them with the scalar gate.
            exponent_high = raw[(3 if sys.byteorder == "little" else 0)::4]
            normal = b"\x7f" not in exponent_high and b"\xff" not in exponent_high
        require(normal or all(map(math.isfinite, x)), "non-finite committed logits")
        return 0.0
    require(not exact, "exact-path comparison changed committed logits")
    return compute_row_kl(x, y)


def quality_pair_logits(paths, stamps, pos, count, vocab, totals, *, exact, audit_all):
    """Validate both pinned dumps one row per side at a time."""
    def unchanged():
        require(all(input_stamp(p) == st for p, st in zip(paths, stamps, strict=True)),
                "LOGS changed before or during paired quality validation")

    unchanged()
    digests = [hashlib.sha256(), hashlib.sha256()] if audit_all else [None, None]
    readers = [committed(p, pos, count, vocab, spec, digest=digest)
               for p, spec, digest in zip(paths, totals, digests, strict=True)]
    with closing(readers[0]) as a, closing(readers[1]) as b:
        kl = [quality_kl(x, y, exact) for x, y in zip(a, b, strict=True)]
    unchanged()
    require(len(kl) == count, "incomplete verify prefix")
    if not audit_all:
        return kl, None
    a_sha, b_sha = (d.hexdigest() for d in digests)
    require(a_sha == b_sha, "exact-path comparison changed verifier window logits (including rejected rows)")
    return kl, a_sha


def late_quality_pair_logits(paths, stamps, pos, ids, vocab, totals, start, stop, *, exact, histograms=(None, None)):
    """Independent continuation quality screen; each row predicts its emitted ID."""
    def unchanged():
        require(all(input_stamp(p) == st for p, st in zip(paths, stamps, strict=True)),
                "SLOG changed during paired late quality validation")

    unchanged()
    readers = [late_quality.committed_rows(path, pos, len(ids), vocab, spec, start, stop, histogram=hist)
               for path, spec, hist in zip(paths, totals, histograms, strict=True)]
    kl = []
    with closing(readers[0]) as a, closing(readers[1]) as b:
        for (u, x), (v, y) in zip(a, b, strict=True):
            require(u == v == start + len(kl), "unmatched committed SLOG positions")
            value = quality_kl(x, y, exact)
            token = ids[u - pos]
            require(0 <= token < vocab and x[token] == max(x) and y[token] == max(y),
                    "late quality logits disagree with the emitted greedy token")
            kl.append(value)
    unchanged()
    require(len(kl) == stop - start, "incomplete late quality sample")
    return kl


def late_quality_interval(a, prompt_tokens, vocab):
    offset = getattr(a, "late_quality_start", None)
    if offset is None:
        return None
    span = late_quality.MAX_ROWS
    require(type(offset) is int and 8 <= offset <= a.max_new - span
            and prompt_tokens - 1 + a.max_new <= late_quality.MAX_POS,
            "--late-quality-start needs 8 sampled output slots after the original prefix and inside the full budget")
    require(vocab == late_quality.SWIFT_VOCAB and getattr(a, "inplace_receipt", None)
            and not getattr(a, "stop_eos", False) and not getattr(a, "campaign_proof", False),
            "late quality requires pinned native Swift GGUF and an independent full-budget A/B")
    return prompt_tokens - 1 + offset, prompt_tokens - 1 + offset + span


CAMPAIGN_FILTERS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def campaign_sample(ids, diagnostic, metrics, args, layout):
    """No post-EOS work or stale short quality prefix can count as throughput."""
    require(not {248044, 248046}.intersection(ids), "campaign: early Qwen4 EOS")
    require(metrics["zero_ssd_pass"] is True, "campaign: missing expert residency or swap proof")
    pack = counter(diagnostic, r"strata generate: native pack: (.*) experts \(largest blob ")
    ple = counter(diagnostic, r"strata generate: PLE on, table [1-9]\d* rows of (.+)$")
    require(pack == str(args.pack) and ple == str(args.ple), "campaign: wrong runtime pack or PLE")
    actual = counter(diagnostic, r"strata mtp: draft layer loaded \(native ([^)]+)\),")
    require(actual == layout, "campaign: wrong native MTP layout")
    require(not re.search(r"^strata generate: peer GPU ", diagnostic, re.M), "campaign: unexpected peer GPU")
    raw = struct.pack(f"<{len(ids)}i", *ids)
    metrics.update(native_gpu=native_gpu_evidence(diagnostic, required=True),
                   output_tokens=len(ids), eos_tokens=0,
                   output_sha256_le_i32=hashlib.sha256(raw).hexdigest(),
                   prefix8_sha256_le_i32=hashlib.sha256(raw[:32]).hexdigest())


def run(a, *, hash_cache=None, prompt_cache=None, header_cache=None, dump_dir=None, check_run=None,
        pinned_inputs=None, compact_stdout=False, check_spec_sources=False, prompt_identity_cache=None):
    """Return the report and verified output IDs. Suite-only scratch is caller-owned."""
    require(not check_spec_sources or getattr(a, "session3_controls", False) and a.arm not in SPEC_ARMS,
            "strict spec sources need matched Session 3 controls")
    stamps, prompt, vocab, draft, digests = validate(
        a, hash_cache=hash_cache, prompt_cache=prompt_cache, header_cache=header_cache)
    if a.arm in H11P_SHORT_PREFIX:
        # The index has just been checked against the GGUF and its digest.
        index = Path(a.pack) / "native_experts.txt"
        pairs = [tuple(map(int, row[1:3])) for row in native_expert_rows(index, stamps[index], header_cache)]
        h11p_pairs = [(gu, down) for gu, down in pairs if gu in (18, 21) and down in (18, 21)]
        require(h11p_pairs and input_stamp(index) == stamps[index], "no stable H11P short-prefix layer pairs")
    if pinned_inputs is not None:
        require(stamps.items() <= pinned_inputs.items(), "input changed during suite preflight")
    require(not compact_stdout or (dump_dir and dump_dir.resolve().is_relative_to(Path("/dev/shm"))),
            "compact stdout requires a private tmpfs directory")
    vram = detect_vram() if a.vram_profile == "auto" else {"cap_mib": DISPLAY_CAP_MIB, "reason": "display default"}
    require(vram["cap_mib"] in VALID_CAP_MIBS, f"invalid detected VRAM cap: {vram['cap_mib']}")
    headless = vram["cap_mib"] == HEADLESS_CAP_MIB
    prompt_hash, prompt_echo = cached_prompt_identity(a.tokens, stamps[a.tokens], prompt,
                                                       not a.dry_run, prompt_identity_cache)
    report = {
        "arm": a.arm, "repeats": a.repeats, "vram": vram,
        "profile": "Linux-ROCm10.2-headless" if headless else "Linux-ROCm10.2-display",
        "decode_bin_tokens": a.decode_bin_tokens,
        # The same IDs can be encoded with different commas and whitespace.
        "prompt_ids_sha256": prompt_hash,
        "draft_tokens": draft, "prompt_tokens": len(prompt), "target_vocab": vocab,
        "asset_layout": "native-gguf-in-place" if getattr(a, "inplace_receipt", None) else "packed-experts",
        "mtp_expert_layout": "Q4_K/Q4_K" if getattr(a, "mtp_expert_layout", "q4-0") == "q4-k" else "Q4_0/Q4_0",
        "session3_controls": bool(getattr(a, "session3_controls", False)),
        "inputs": {str(f): {"bytes": n, "mtime_ns": m, "sha256": digests.get(f)
                           or (input_hash(f, stamps[f], hash_cache) if f == a.binary or n < 128 << 20 else None)}
                   for f, (n, m, *_) in stamps.items()},
        "commands": {side: command(a, side) for side in "AB"},
        "env": matched_env(a, vram["cap_mib"]), "runs": [], "kl_limit": LIMIT,
        "gates": {
            "kld": {"max": None, "limit": LIMIT, "pass": False},
            "zero_ssd": {"pass": False, "max_swap_used_kib": None},
            "needle": needle_gate_report(getattr(a, "needle_passed", None), getattr(a, "needle_total", None)),
        },
        "status": "dry-run" if a.dry_run else "incomplete",
    }
    late_interval = late_quality_interval(a, len(prompt), vocab)
    if late_interval:
        report["late_quality"] = dict(first_output_index=a.late_quality_start,
                                      rows=late_quality.MAX_ROWS, timed=False, status="pending")
    campaign = getattr(a, "campaign_proof", False)
    if campaign:
        require(vocab == 248320 and draft == 95324 and a.max_new == 256 and not a.decode_bin_tokens
                and not report["session3_controls"] and a.arm not in DF2_ARMS,
                "campaign needs Swift 248320 / 95324 and 256 untraced outputs")
        report["campaign_proof"] = 1
        report["device_filters"] = {key: os.environ.get(key) for key in CAMPAIGN_FILTERS}
        if getattr(a, "inplace_receipt", None):
            report["inplace_receipt"] = str(a.inplace_receipt)
    if a.arm in DF2_ARMS:
        report.pop("mtp_expert_layout")
        report["df2_cap"] = a.df2_cap
    if getattr(a, "parallel_input_hash", False):
        report["parallel_input_hash"] = True
    if compact_stdout:
        report["stdout_capture"] = "tmpfs; prompt IDs verified before elision"
    if a.lt_tuning:
        for env in report["env"].values():
            env["STRATA_HIPBLASLT_TUNING"] = str(a.lt_tuning.resolve())
    if a.nibble_layer is not None:
        report["env"]["B"]["STRATA_HIP_NIBBLE_LAYER"] = str(a.nibble_layer)
    if a.dry_run:
        return report, []

    power = compute_profile_plan(a.compute_card) if a.compute_card else None
    if power:
        report["gpu_power_profile"] = {"card": a.compute_card, "A": power[0], "B": power[1]}
    a.out.mkdir(parents=True, exist_ok=False)
    dest = a.out / "report.json"

    def save():
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def check_inputs():
        if getattr(a, "inplace_receipt", None):
            no_packed_override(a.pack)
        # A multi-case suite also pins the other prompts across every launch.
        for f, stamp in (pinned_inputs or stamps).items():
            require(input_stamp(f) == stamp, f"input changed: {f}")

    first_swap = None

    def launch(label, side, count, dump=None, *, capture_range=None):
        nonlocal first_swap
        check_inputs()
        env = {**clean_env(), **report["env"][side]}
        require("STRATA_DRIVE_TEMP" not in env, "0-SSD violation: STRATA_DRIVE_TEMP must remain unset")
        trace = None
        if dump:
            env["STRATA_LOGITS_DUMP"] = str(dump)
            if capture_range is not None:
                env["STRATA_LOGITS_DUMP_RANGE"] = "%d:%d" % capture_range
        elif a.decode_bin_tokens:
            trace = a.out / (label + ".trace")
            env["STRATA_SPEC_TRACE"] = str(trace)
        log = a.out / (label + ".log")
        err = a.out / (label + ".stderr")
        if headless:
            require(detect_vram() == vram, f"{label}: headless evidence changed; restart with display cap")
        if power:
            require(compute_profile_plan(a.compute_card) == power, "starting power profile changed")
        before = swap()
        swap_used_before = swap_used_kib()
        if campaign:
            require(all(env.get(k) == v for k, v in report["device_filters"].items()),
                    "campaign: GPU visibility changed")
            if first_swap is None:
                first_swap = before[:2]
            require(swap_used_before == 0 and before[:2] == first_swap, "campaign: swap before launch")
        stdout_file = (tempfile.TemporaryFile(mode="w+", dir=dump_dir, encoding="utf-8")
                       if compact_stdout else log.open("w"))
        proc = parsed = None
        with stdout_file as stdout, err.open("w") as stderr:
            started = time.perf_counter()
            try:
                proc = subprocess.run(report["commands"][side][:-1] + [str(count)],
                                      stdout=stdout, stderr=stderr, env=env,
                                      timeout=None if power and side == "B" else 1800)
            finally:
                elapsed = time.perf_counter() - started
                after = swap()
                swap_used_after = swap_used_kib()
                if compact_stdout:
                    captured_bytes = os.fstat(stdout.fileno()).st_size
                    stdout.seek(0)
                    receipt = f"prompt receipt: {len(prompt)} IDs sha256={report['prompt_ids_sha256']}"
                    with log.open("w", encoding="utf-8") as condensed:
                        output = compact_prompt_log(stdout, condensed, prompt, receipt,
                                                    verify=proc is not None and proc.returncode == 0, echo=prompt_echo)
                    if proc is not None and proc.returncode == 0:
                        parsed = parse_counters(output, len(prompt), count)
        if power:
            require(compute_profile_plan(a.compute_card) == power, "GPU power profile was not restored")
        require(proc.returncode == 0, f"{label}: engine exited {proc.returncode}; see {err}")
        require(before[:2] == after[:2], f"{label}: swap changed: {before[:2]} -> {after[:2]}")
        require(after[2] >= before[2], f"{label}: system major-fault counter reset")
        require(swap_used_after <= swap_used_before,
                f"{label}: SwapUsed grew: {swap_used_before} KiB -> {swap_used_after} KiB")
        diagnostic = err.read_text(errors="replace")
        # The final speculation counter still prints the requested width
        # after a memory-driven reduction of the live verify window.
        require("not enough VRAM left for a " not in diagnostic,
                f"{label}: insufficient VRAM for requested verify window")
        if getattr(a, "inplace_receipt", None):
            check_inputs()
            require("the GGUF shards in place, no experts.bin" in diagnostic,
                    "GGUF-in-place expert route not confirmed")
        require("STRATA_LOGITS_DUMP copy failed" not in diagnostic
                and "STRATA_LOGITS_DUMP write failed" not in diagnostic
                and "STRATA_LOGITS_DUMP_RANGE capture failed" not in diagnostic,
                f"{label}: LOGS capture failed")
        late_gpu = native_gpu_evidence(diagnostic, required=True) if capture_range is not None else None
        plain = plain_mode(a, side)
        if plain:
            require(not re.search(r"^strata mtp:|^strata generate: DFlash2 drafter on", diagnostic, re.M),
                    "plain run loaded a drafter")
        elif a.arm not in DF2_ARMS:
            require(f"draft head over {draft} tokens " in diagnostic, "draft subset not confirmed")
            if report["mtp_expert_layout"] == "Q4_K/Q4_K":
                require(re.search(r"^strata mtp: draft layer loaded \(native Q4_K/Q4_K\),", diagnostic, re.M),
                        "MTP expert layout not confirmed (native Q4_K/Q4_K)")
        if "--mtp-q4" in report["commands"][side]:
            require("tokens as Q4_0" in diagnostic and ("Q4_0 packed Wave32" in diagnostic) ==
                    (a.arm in {"mtp-q4-ordered", PACKED_IDS_ARM} or (a.arm == "q4-packed" and side == "B")), "wrong draft head path")
        if side == "B" and a.arm == "dpp":
            require("RDNA3 Wave32 DPP NC=4 kernel active" in diagnostic, "DPP not active")
        if side == "B" and a.arm in {"topk-mid", "topk-mass"}:
            require("experimental Swift top-k layers 6..33" in diagnostic,
                    "Swift Top-K not active (requires partial residency and device-hit plan)")
        if side == "B" and a.arm == "resident-router":
            require("experimental Swift resident routing ranks 7..8" in diagnostic,
                    "Swift resident routing not active (requires partial residency and device-hit plan)")
        if a.arm in QSA_SELECTORS:
            check_qsa_dispatch(diagnostic, a.arm, side, a.max_context)
        if side == "B" and a.arm == "nibble-layer":
            require(f"Swift mirror layer {a.nibble_layer}: 276 MiB, 256 GGUF round trips" in diagnostic,
                    "Swift one-layer nibble mirror not initialized (requires the optional HIP build)")
        if side == "B" and a.arm == "mall-cold":
            counters = _MALL_CTA_RE.findall(diagnostic)
            require(counters and any(int(t) > 0 for t, _, _, _ in counters)
                    and all(int(i) == 0 for _, _, _, i in counters),
                    "no successful cold-wait MALL prefetch evidence")
        require("upload stream could not be created" not in diagnostic, "PLE stream unavailable")
        check_inputs()
        if compact_stdout:
            ids, metrics = parsed
            metrics.update(captured_stdout_bytes=captured_bytes, retained_stdout_bytes=log.stat().st_size)
        else:
            output = log.read_text()
            ids, metrics = parse(output, prompt, count, echo=prompt_echo)
        dispatch = measured_candidate_dispatch(a.arm, side, diagnostic, draft)
        if dispatch is not None:
            metrics["measured_candidate_dispatch"] = dispatch
        if a.arm == "fetch-rebase":
            metrics["pcie_experts_per_layer"] = pcie_fetch_rate(output, timed=dump is None)
        if a.arm in DRAFT_PREFILL_ARMS:
            require(sum(rows for rows, _ in dispatch) < len(prompt), "draft rows exceed fresh prefill")
            require(report.setdefault("draft_row_schedule", dispatch) == dispatch,
                    "draft row schedule differs across the comparison")
        if a.arm == "h11p-iq3-wide":
            metrics["h11p_schedule"] = h11p_schedule(diagnostic, len(prompt))
        if a.arm == "gdn-register-l2":
            chunks = prefill_chunk_shape(diagnostic, len(prompt))
            require(dispatch["tokens"] == next((t for t in chunks if t >= 4096), None),
                    "GDN dispatch does not match the first eligible fresh prefill chunk")
            metrics["gdn_conv_schedule"] = [dispatch["tokens"], *dispatch["geometry"], *chunks]
        if report["session3_controls"]:
            metrics["cap_cache_room_mib"], metrics["cap_cache_pending_mib"] = cap_route(diagnostic)
        if a.arm == "ple-compact-plan":
            metrics["compact_ple_plans"] = ple_compact_evidence(output, side)
        if a.arm == PLE_WINDOW_ARM:
            metrics["ple_window"] = ple_window_evidence(output, side)
            metrics["ple_window"]["gpu"] = native_gpu_evidence(diagnostic, required=True)
        if a.arm == "ple-flight-join":
            metrics["joined_ple_rows"] = ple_flight_join_evidence(output, side, timed=dump is None)
        if a.arm == "ple-dense-read":
            metrics["dense_ple_reads"] = ple_dense_evidence(output, side)
        if a.arm in DF2_ARMS:
            require(not getattr(a, "stop_eos", False), "DFlash2 cap trial requires the full generation budget")
            prefix_side = "A" if a.arm in DF2_PORT_FLAGS else side
            metrics.update(df2_prefix_evidence(output, diagnostic, prefix_side, a.df2_cap, draft, count))
            if a.arm == DF2_GRID_ARM:
                metrics["df2_context_grid"] = df2_context_grid_evidence(diagnostic, side, len(prompt))
            elif a.arm in DF2_PORT_FLAGS:
                metrics["df2_port_route"] = df2_port_receipt(a.arm, diagnostic, side, a.df2_cap)
        elif a.arm in SPEC_ARMS:
            metrics["speculation"] = read_speculation(output, spec_settings(a.arm, side)[0], count=count)
        else:
            totals = spec_totals(output, count, widths=(4,) if a.arm in T4_PROB_ARMS else (3, 5))
            width = 4 if a.arm in T4_PROB_ARMS else (
                3 if not plain and (report["session3_controls"] or a.arm in ISOLATED_MTP_ARMS) else 5)
            require(totals["width"] == width, f"expected {width}-row verifier for this --spec 3 comparison")
            metrics["speculation"] = totals
            if check_spec_sources or a.arm in {PLAIN_SPEC} | PLAIN_ONLY_ARMS | ISOLATED_MTP_ARMS:
                metrics.update(mode_evidence(output, totals, count, plain, quality=dump is not None,
                                             suffix_disabled=check_spec_sources or a.arm in ISOLATED_MTP_ARMS))
        if late_interval and (capture_range is not None or dump is None):
            spec = metrics["speculation"]
            metrics["accepted_per_round"] = accepted_per_round(output, spec["rounds"], spec["width"], spec["accepted"])
        if a.arm in FIXED_T3_ARMS:
            evidence = fixed_t3_evidence(a.arm, side, diagnostic, totals, timed=dump is None)
            if evidence:
                metrics["measured_candidate_dispatch"] = evidence
                if a.arm == "mtp-tail-relay":
                    sources = metrics["draft_sources"]
                    passed, used = evidence["accepted"], evidence["relays"]
                    full = metrics["accepted_per_round"][2]
                    require(passed <= full and used - passed <= totals["rounds"] - 1 - full,
                            "relay counts disagree with acceptance histogram")
                    sources["mtp"]["offered"] -= used
                    sources["mtp"]["accepted"] -= passed
                    sources["relay"] = dict(offered=used, accepted=passed)
        if a.arm == "gdn-commit-factors":
            metrics["recorded_gdn_commits"] = gdn_factor_evidence(diagnostic, side, not dump,
                                                                  metrics["speculation"]["rounds"])
        if a.arm == "gdn-replay-prefix":
            metrics["gdn_replay_prefix"] = gdn_replay_prefix_evidence(diagnostic, side, metrics["speculation"])
        if a.arm in SWIFT_LM_ARMS:
            metrics["swift_lm"] = swift_lm_evidence(diagnostic, a.arm, side, len(prompt))
        if a.arm in MTP_PREFILL_PACKET_ARMS:
            metrics["mtp_prefill_packet"] = mtp_prefill_packet_evidence(
                diagnostic, side, MTP_PREFILL_PACKET_ARMS[a.arm], len(prompt))
        if a.arm == MTP_SERIAL_META_ARM:
            metrics["mtp_serial_meta"] = mtp_serial_meta_evidence(diagnostic, side, metrics["speculation"])
        if a.arm == MTP_LIVE_ARM:
            metrics["mtp_live_attention_route"] = mtp_live_attention_evidence(diagnostic, side, metrics["speculation"])
            metrics["mtp_live_attention_route"]["gpu"] = native_gpu_evidence(diagnostic, required=True)
        if a.arm == WIDE_MASK_ARM:
            metrics["qsa_wide_masks_route"] = qsa_wide_masks_evidence(diagnostic, side, a.max_context)
            metrics["qsa_wide_masks_route"]["gpu"] = native_gpu_evidence(diagnostic, required=True)
        if a.arm in R26_DECODE_ARMS:
            metrics["r26_decode_route"] = r26_decode_evidence(a.arm, side, diagnostic)
            metrics["r26_decode_route"]["gpu"] = native_gpu_evidence(diagnostic, required=True)
        if a.arm == "mtp-kv-no-inject":
            metrics["mtp_kv_injection"] = mtp_kv_injection_evidence(diagnostic, side, len(prompt))
        if a.arm == PACKED_IDS_ARM:
            metrics["unused_draft_probability"] = packed_ids_evidence(diagnostic, side, metrics["speculation"])
            metrics["unused_draft_probability"]["gpu"] = native_gpu_evidence(diagnostic, required=True)
        elif a.arm in T4_PROB_ARMS:
            metrics["unused_draft_probability"] = unused_draft_probability_evidence(diagnostic, side, metrics["speculation"])
        if a.arm == "terminal-verify-commit":
            metrics["terminal_verify_commit"] = terminal_verify_commit_evidence(
                diagnostic, side, count, metrics["speculation"], allow_eos=getattr(a, "stop_eos", False))
        if a.arm == "mtp-lookup-handoff":
            n = mtp_handoff_evidence(diagnostic, side, not dump)
            require(n <= metrics["speculation"]["rounds"] - 1, "more MTP bypasses than possible rounds")
            metrics["mtp_lookup_bypasses"] = n
        if not dump and a.arm == "early-ple":
            mode = counter(diagnostic, r"strata verify: Swift early PLE graph mode=([12])$")
            require(mode == env["STRATA_VERIFY_EARLY_PLE_FLAG"], "wrong early PLE path")
            metrics["early_ple_graph_mode"] = int(mode)
        if not dump and side == "B" and a.arm == "resident-router":
            stats = _ROUTER_STATS.findall(diagnostic)
            require(len(stats) == 1, "missing or duplicate Swift decode routing statistics")
            tail, swaps, misses, remaining = map(int, stats[0])
            require(0 < swaps <= tail <= misses and remaining == misses - swaps,
                    "zero or inconsistent Swift decode swaps")
            metrics["resident_router"] = dict(tail_nonres=tail, swaps=swaps, before=misses, after=remaining)
        if a.arm == "shelf-qsa-dense":
            metrics["shelf_qsa_dense"] = shelf_qsa_evidence(diagnostic, side)
        if a.arm in {"shelf-ngram", "shelf-periodic"}:
            metrics["shelf_ngram"] = shelf_ngram_evidence(diagnostic, side, a.arm)
        if a.arm in STREAMED_KV_ARMS:
            metrics["kv"] = kv_evidence(diagnostic, a.arm, side, a.kv_resident, a.max_context, len(prompt))
        if a.arm in STRUCTURAL_PREFILL_ARMS:
            if a.arm in PFG_ARMS:
                native_gpu_evidence(diagnostic, required=True)
                schedule = shared_pfg_evidence(diagnostic, side, PFG_ARMS[a.arm], len(prompt))
            elif a.arm == "hc-up-compact-prefill":
                schedule = compact_prefill_upmix(diagnostic, side, len(prompt))
            elif a.arm == "lm-qsa-steps":
                schedule = lm_qsa_steps(diagnostic, side, len(prompt))
            elif a.arm == "lm-kv-reuse":
                schedule = lm_kv_reuse_evidence(diagnostic, side, len(prompt))
            elif a.arm == "qsa-query-suffix":
                schedule = qsa_query_suffix_evidence(diagnostic, side, len(prompt))
                metrics["qsa_query_suffix_skipped_rows"] = schedule["dense_rows"] * schedule["layers"] if side == "B" else 0
            elif a.arm == "qsa-terminal-state":
                schedule = qsa_terminal_state_evidence(diagnostic, side, len(prompt))
                metrics["qsa_terminal_skipped_rows"] = (len(prompt) - 1) if side == "B" else 0
            elif a.arm == "gdn-gram-once":
                schedule = gdn_gram_once_evidence(diagnostic, side, len(prompt))
            elif a.arm == "gdn-decay-once":
                schedule = gdn_decay_once_evidence(diagnostic, side, len(prompt))
            elif a.arm in GDN_COMPOSED_ARMS:
                native_gpu_evidence(diagnostic, required=True)
                schedule = gdn_composed_evidence(diagnostic, a.arm, side, len(prompt))
            elif a.arm == "gdn-conv-bundle":
                schedule = gdn_bundle_evidence(diagnostic, side, len(prompt))
            elif a.arm == "moe-route-wave8":
                schedule = moe_wave8_evidence(diagnostic, side, len(prompt))
            elif a.arm in GDN_R17_KINDS:
                schedule = gdn_r17_once_evidence(diagnostic, a.arm, side, len(prompt))
            elif a.arm == "qsa-rope-share":
                schedule = qsa_r17_rope_evidence(diagnostic, side, len(prompt))
            elif a.arm in H11P_SHORT_PREFIX:
                native_gpu_evidence(diagnostic, required=True)
                schedule = h11p_short_prefix_evidence(diagnostic, a.arm, side, len(prompt), h11p_pairs)
            elif a.arm == "h11p-pair-prefix":
                schedule = h11p_pair_prefix_evidence(diagnostic, side, len(prompt))
            elif a.arm in H11P_FOLD_ARMS:
                schedule = h11p_fold_evidence(diagnostic, side, len(prompt), H11P_FOLD_ARMS[a.arm])
            elif a.arm == H11P_SCALE_ARM:
                native_gpu_evidence(diagnostic, required=True)
                schedule = h11p_scale_evidence(diagnostic, side, len(prompt))
            elif a.arm == H11P_TAIL_ARM:
                schedule = _h11p_batch_receipts(diagnostic, len(prompt), kind="B tail zero",
                    mode=int(side == "B"), gu_types={18, 21}, down_types={18, 21}, minimum=32768)
            elif a.arm in QSA_STAGE_ROWS_ARMS:
                native_gpu_evidence(diagnostic, required=True)
                mode = QSA_STAGE_ROWS_ARMS[a.arm] - int(side == "A")
                schedule = qsa_prefill_stage_rows_evidence(diagnostic, len(prompt), mode)
            elif a.arm == "pf-qsa-page-wave":
                native_gpu_evidence(diagnostic, required=True)
                schedule = qsa_prefill_page_wave_evidence(diagnostic, side, len(prompt))
            elif a.arm == "pf-qsa-paged-wave":
                native_gpu_evidence(diagnostic, required=True)
                schedule = qsa_prefill_paged_wave_evidence(diagnostic, side, len(prompt), a.kv_resident)
            elif a.arm == "qsa-identity-rows":
                schedule = qsa_identity_rows_evidence(diagnostic, side, len(prompt))
            elif a.arm == "qsa-index-wave":
                native_gpu_evidence(diagnostic, required=True)
                schedule = swift_index_wave_evidence(diagnostic, side, len(prompt))
            elif a.arm == "qsa-index-tail":
                schedule = qsa_r17_tail_evidence(diagnostic, side, len(prompt))
            elif a.arm in MOE_R17_KINDS:
                schedule = moe_r17_evidence(diagnostic, a.arm, side, len(prompt))
            elif a.arm == "ple-key-reuse":
                evidence = ple_key_reuse_evidence(diagnostic, side, len(prompt))
                schedule = evidence["chunks"]
                metrics["ple_key_reuse"] = evidence
            else:
                schedule = prefill_chunk_shape(diagnostic, len(prompt))
                metrics["qsa_score_stripe"] = stripe_qsa_evidence(diagnostic, side)
            require(report.setdefault("structural_prefill_schedule", schedule) == schedule,
                    "structural Prefill comparison used a different schedule")
            metrics["structural_prefill_schedule"] = schedule
        if a.arm in PREFILL_LAYOUT_ARMS:
            require("strata generate: prompt path allocates its own buffers (no cache slots to borrow)" in diagnostic
                    and "strata generate: prompt path borrows" not in diagnostic,
                    "prefill borrowed resident experts in a matched arena comparison")
            chunks = prefill_chunk_shape(diagnostic, len(prompt))
            require(report.setdefault("prefill_chunk_tokens", chunks) == chunks,
                    "prefill arena comparison used different prompt chunks")
        if a.arm == "qsa-score-slab":
            metrics["qsa_score_slab"] = qsa_score_slab_evidence(diagnostic, side, a.max_context)
        if a.arm == "qsa-pair-reload":
            marker = "strata prefill: gfx1101 QSA RMS/RoPE pair reload"
            matched = [row for row in diagnostic.splitlines() if row == marker]
            require(len(matched) == int(side == "B"), "missing or unexpected QSA RMS/RoPE pair reload")
            metrics["qsa_pair_reload"] = bool(matched)
        if report["session3_controls"] or a.arm == "fetch-rebase" or getattr(a, "expert_cache_slots", None) is not None:
            placement = expert_placement(diagnostic, getattr(a, "expert_cache_slots", None))
            require(a.arm != "fetch-rebase" or placement["slots"] < 40 * 256,
                    "fetch-rebase requires partial expert residency")
            metrics["expert_placement"] = placement
            require(report.setdefault("expert_placement", placement) == placement,
                    "expert placement differs across the comparison")
        traced_control = dump is None and getattr(a, "long_trace_control", False)
        if traced_control and "accepted_per_round" not in metrics:
            cmd = report["commands"][side]
            suffix_off = cmd[cmd.index("--suffix-draft") + 1] == "0"
            metrics.update(mode_evidence(output, metrics["speculation"], count, plain,
                                         quality=False, suffix_disabled=suffix_off))
        if trace:
            trace_mode = traced_control or a.arm in {PLAIN_SPEC} | PLAIN_ONLY_ARMS | ISOLATED_MTP_ARMS
            metrics["decode_bins"] = decode_bins(
                trace, output, count, a.decode_bin_tokens, metrics["decode_ms"],
                context_left=a.max_context - len(prompt), mode_metrics=metrics if trace_mode else None,
                plain=plain)
        # Process wall time includes init and shutdown, unlike engine TTFT.
        require(math.isfinite(elapsed) and elapsed > 0, "invalid process elapsed seconds")
        metrics["process_seconds"] = elapsed
        if getattr(a, "decode_wall_receipt", False):
            metrics.update(decode_wall_evidence(output, metrics, count))
        if a.arm in {"ple-q8-transfer", "ple-q8-image", "ple-q8-groups"}:
            groups = a.arm == "ple-q8-groups"
            image = groups or a.arm == "ple-q8-image"
            chunks = ple_transfer(diagnostic, side, len(prompt) - 1, image=image, groups=groups)
            if groups and side == "B":
                group_plan = [c["distinct"] for c in chunks]
                require(report.setdefault("ple_group_plan", group_plan) == group_plan,
                        "PLE group plan changed across launches")
            if image:
                plan = [[c["native"], c["f16"], c["low"], c["expanded"] + c["fused"]]
                        for c in chunks if c["packed"]]
                require(report.setdefault("ple_image_plan", plan) == plan, "PLE image mode or subbatch count changed")
            shape = [c["tokens"] for c in chunks]
            require(report.setdefault("ple_chunk_tokens", shape) == shape, "PLE transfer chunk sizes changed")
            metrics["ple_transfer"] = chunks
        if a.arm == "lt-warm":
            keys = lt_launches(diagnostic, side)
            require(report.setdefault("lt_keys", keys) == keys, "Swift hipBLASLt shapes or solutions changed")
        require(min(ids) >= 0 and max(ids) < vocab, "out-of-range output ID")
        result = dict(
            metrics,
            side=side,
            label=label,
            swap_before=before[:2],
            swap_after=after[:2],
            pgmajfault_delta=after[2] - before[2],
            swap_used_kib_before=swap_used_before,
            swap_used_kib_after=swap_used_after,
            zero_ssd_pass=(metrics["expert_prefill_file_bytes"] == 0 and before[:2] == after[:2]
                           and swap_used_before == swap_used_after == 0),
        )
        if a.arm in PINNED_DECODE_ARMS or a.arm in SWIFT_LM_ARMS or a.arm in PFG_ARMS or a.arm in GDN_COMPOSED_ARMS or a.arm == H11P_SCALE_ARM or a.arm in H11P_SHORT_PREFIX:
            require(result["zero_ssd_pass"], f"{a.arm}: contrast used expert file I/O or swap")
        if late_gpu is not None:
            result["native_gpu"] = late_gpu
        if campaign:
            campaign_sample(ids, diagnostic, result, a, report["mtp_expert_layout"])
            require(report.setdefault("campaign_gpu", result["native_gpu"]) == result["native_gpu"],
                    "campaign: native GPU changed")
        if check_run:
            check_run(ids, diagnostic, result)
        return ids, result

    save()
    # Separate warm-up/quality pair: the dump synchronises and changes the head
    # path. A timed run must not inherit it. Bound the dump to eight tokens.
    n = min(8, a.max_new)
    dumps, dump_stamps, quality_runs = [], [], []
    audit_all = a.arm in {"gdn-replay-prefix", "terminal-verify-commit", "hc-fold-multi",
                          "hc-input-multi", "mtp-unused-prob"} | HC_R17_MULTI | MTP_R18_ARMS | PINNED_DECODE_ARMS | SWIFT_LM_ARMS.keys()
    for side in "AB":
        dump = (dump_dir or a.out) / (side + ".logs.bin")
        ids, q_metrics = launch("quality-" + side, side, n, dump)
        quality_runs.append(q_metrics)
        if side == "A":
            reference = ids
        require(ids == reference, "quality pair output mismatch")
        spec = q_metrics["speculation"]
        stamp = input_stamp(dump)
        offered = spec["drafts"] if "drafts" in spec else spec["offered"]
        require(stamp[0] == 24 * spec["rounds"] + 4 * vocab * (spec["rounds"] + offered),
                "incomplete or excess LOGS bytes")
        dumps.append(dump)
        dump_stamps.append(stamp)
    report["quality_runs"] = quality_runs
    candidate_pair(a.arm, *quality_runs)
    exact = a.arm in DRAFT_PREFILL_ARMS | DF2_ARMS | {"fetch-rebase", "mmvf-tile2", "mmvf-index-kq", "qsa-wave-rank",
                      "lt-warm", "ple-q8-transfer", "ple-q8-image", "ple-q8-groups", "shelf-qsa-dense", "shelf-qsa-wave", "qsa-compact",
                      "ple-compact-plan", "ple-flight-join", "ple-dense-read", "kv-paged-prefill", "kv-page-candidates",
                      "qsa-score-slab", "qsa-pair-reload", "gdn-commit-factors",
                      "h11p-iq3-wide", "gdn-register-l2"} | PLAIN_ONLY_ARMS | ISOLATED_MTP_ARMS | SWIFT_LM_ARMS.keys()
    report["quality_kl"], quality_digest = quality_pair_logits(
        dumps, dump_stamps, len(prompt) - 1, n, vocab,
        [r["speculation"] for r in quality_runs], exact=exact, audit_all=audit_all)
    if quality_digest is not None:
        report["quality_all_windows_sha256"] = quality_digest
    if dump_dir is not None:
        # Reclaim suite tmpfs pages before the measured runs.
        for side in "AB":
            (dump_dir / (side + ".logs.bin")).unlink()
    save()
    max_kl = check_kld_gate(report["quality_kl"], LIMIT)
    report["gates"]["kld"] = {"max": max_kl, "limit": LIMIT, "pass": True}
    save()
    late_ids = None
    if late_interval:
        late_paths = [(dump_dir or a.out) / f"late-{side}.slog.bin" for side in "AB"]
        try:
            late_runs = []
            for side, path in zip("AB", late_paths, strict=True):
                ids, run = launch("late-quality-" + side, side, a.max_new, path, capture_range=late_interval)
                require(ids[:n] == reference and {248044, 248046}.isdisjoint(ids),
                        "late quality replay changed the prefix or continued after EOS")
                if late_ids is None:
                    late_ids = ids
                require(ids == late_ids, "late quality replay greedy output mismatch")
                require(run["zero_ssd_pass"], "late quality replay used swap or expert file I/O")
                late_runs.append(run)
            require(late_runs[0]["native_gpu"] == late_runs[1]["native_gpu"],
                    "late quality replay changed native GPU")
            candidate_pair(a.arm, *late_runs)
            stamps_late = [input_stamp(path) for path in late_paths]
            values = late_quality_pair_logits(late_paths, stamps_late, len(prompt) - 1, late_ids, vocab,
                [r["speculation"] for r in late_runs], *late_interval, exact=exact or audit_all,
                histograms=[r["accepted_per_round"] for r in late_runs])
            maximum = check_kld_gate(values, LIMIT)
            report["late_quality"].update(status="sample matched", kld=values, max_kld=maximum,
                limit=LIMIT, exact=exact or audit_all, rows_start_pos=late_interval[0], native_gpu=late_runs[0]["native_gpu"],
                log_bytes=[st[0] for st in stamps_late], speculation={
                    r["side"]: {**r["speculation"], "accepted_per_round": r["accepted_per_round"]} for r in late_runs},
                output_sha256_le_i32=hashlib.sha256(struct.pack(f"<{len(late_ids)}i", *late_ids)).hexdigest())
            save()
        finally:
            if dump_dir is not None:
                for path in late_paths:
                    path.unlink(missing_ok=True)
    for pair in range(a.repeats):
        pair_metrics = {}
        for side in ("AB" if pair % 2 == 0 else "BA"):
            ids, metrics = launch(f"{pair + 1}-{side}", side, a.max_new)
            if not report["runs"]:
                expected = ids
            require(ids == expected and ids[:n] == reference, "greedy output mismatch")
            if late_ids is not None:
                require(ids == late_ids, "timed run differed from late quality replay")
                replay = late_runs[side == "B"]
                require(all(metrics[k] == replay[k] for k in ("speculation", "accepted_per_round")),
                        "timed speculation schedule differed from late quality replay")
            report["runs"].append(metrics)
            pair_metrics[side] = metrics
            save()
        candidate_pair(a.arm, pair_metrics["A"], pair_metrics["B"])
    all_runs = quality_runs + report["runs"]
    report["gates"]["zero_ssd"] = {
        "pass": all(r["zero_ssd_pass"] for r in all_runs),
        "max_swap_used_kib": max(max(r["swap_used_kib_before"], r["swap_used_kib_after"]) for r in all_runs),
        "prefill_measured": all(r["expert_prefill_file_bytes"] is not None for r in all_runs),
        "scope": SSD_SCOPE,
    }
    report["summary"] = {}
    for side in "AB":
        report["summary"][side] = {}
        metrics = ("prefill", "decode", "ttft_ms", "prefill_ms", "decode_ms")
        if getattr(a, "decode_wall_receipt", False):
            metrics += ("decode_wall_us", "final_drain_us", "committed_per_wall_second")
        if a.arm == "lt-warm" or a.arm in DF2_ARMS:
            metrics += ("process_seconds",)
        if a.arm in DF2_ARMS:
            metrics += ("df2_capture_ms",)
        for metric in metrics:
            values = [r[metric] for r in report["runs"] if r["side"] == side]
            report["summary"][side][metric] = {
                "median": statistics.median(values), "min": min(values), "max": max(values)}
        if a.arm in SPEC_ARMS:
            for key in ("rounds", "accepted", "offered", "acceptance", "tokens_per_round"):
                values = [r["speculation"][key] for r in report["runs"] if r["side"] == side]
                report["summary"][side]["spec_" + key] = {
                    "median": statistics.median(values), "min": min(values), "max": max(values)}
        if a.decode_bin_tokens and a.max_new >= 2 * a.decode_bin_tokens and a.max_new % a.decode_bin_tokens == 0:
            # Refuse a comparison of a bin with itself, or with a possibly
            # one-token final remainder. Retain all raw bins and exact spans.
            for key, index in (("first_bin_tok_s", 0), ("last_bin_tok_s", -1)):
                values = [r["decode_bins"][index]["tok_s"] for r in report["runs"] if r["side"] == side]
                report["summary"][side][key] = {
                    "median": statistics.median(values), "min": min(values), "max": max(values)}
    if a.arm == "shelf-periodic":
        report["gates"]["periodic_exercised"] = {"pass": any(
            r["shelf_ngram"]["periodic_proposed"] for r in report["runs"] if r["side"] == "B")}
    report["status"] = "measured; not a promotion gate"
    save()
    return report, expected


def add_asset_args(parser):
    parser.add_argument("--decode-wall-receipt", action="store_true",
                        help="require native committed-token time including final drain, on both sides")
    parser.add_argument("--parallel-input-hash", action="store_true",
                        help="overlap native and PLE SHA-256 before timing (in-place receipt only; default serial)")
    parser.add_argument("--inplace-receipt", type=Path,
                        help="opt in to a native single-GGUF expert pack with a pinned inputs_sha256 receipt")
    parser.add_argument("--receipt-root", type=Path, help="base directory for receipt paths")
    parser.add_argument("--mtp-expert-layout", choices=("q4-0", "q4-k"), default="q4-0",
                        help="checked MTP expert quantization (independent of --mtp-q4 draft head)")
    parser.add_argument("--session3-controls", action="store_true",
                        help="matched T=3/no-suffix/cap/reserve64/graph/device-hits/GPU prefill controls, not a speed preset")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "pack", "native", "ple", "profile", "vocab", "tokens", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mtp", type=Path, help="MTP pack; not used by the isolated DFlash2 contrast")
    parser.add_argument("--df2-pack", type=Path, help="pinned DFlash2 pack for the isolated prefix comparison")
    parser.add_argument("--df2-cap", type=int, choices=(4, 6), help="fixed total verification rows on both sides")
    parser.add_argument("--candidate-profile", type=Path)
    add_asset_args(parser)
    parser.add_argument("--decode-bin-tokens", type=int, default=0,
                        help="optional STRATA_SPEC_TRACE bins (e.g. 1024): timed runs only, excluding "
                             "token 1, whole rounds with actual boundaries; compare untraced speed separately")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--late-quality-start", type=int,
                        help="also compare 8 native Swift logits here (zero-based continuation index); "
                             "two separate full-length diagnostic runs, never counted as timing")
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--kv-resident", type=int, default=0, help="explicit K/V streaming window, in cells")
    parser.add_argument("--uniform-slot-budget", type=int,
                        help="pass this uniform --expert-cache budget while verifying --expert-cache-slots actual slots")
    parser.add_argument("--expert-cache-slots", type=int, help="verify identical per-layer allocation; required for fixed-layout prefill arms")
    parser.add_argument("--lt-tuning", type=Path, help="gfx1101 calibration shared by both lt-warm runs")
    parser.add_argument("--compute-card", help="explicit cardN for the compute-profile arm only (may require privileges)")
    parser.add_argument("--nibble-layer", type=int, help="explicit 0..39 for the optional Swift HIP nibble build")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--vram-profile", choices=("display", "auto"), default="display",
                        help="auto: 15872 MiB only with verified iGPU display and headless HIP 0; otherwise 15360")
    parser.add_argument("--needle-passed", type=int, help="optional Needle gate passed count (requires --needle-total)")
    parser.add_argument("--needle-total", type=int, help="optional Needle gate total count (requires --needle-passed)")
    parser.add_argument("--campaign-proof", action="store_true",
                        help="strict 256-token Swift screen: SHA all assets, RX 7800 XT, decode wall, no EOS/swap")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scratch-dir", type=Path,
                        help="use temporary quality LOGS under this directory; retain logs by default")
    args = parser.parse_args(argv)
    # Path("./strata") stringifies to a bare name; do not let PATH select
    # another engine after validating the bytes of the local executable.
    args.binary = args.binary.absolute()
    if args.campaign_proof:
        args.pin_all_inputs = args.decode_wall_receipt = True
    return args


def main(argv=None):
    try:
        args = parse_args(argv)
        if args.scratch_dir and not args.dry_run:
            with tempfile.TemporaryDirectory(dir=args.scratch_dir, prefix="swift-logs-") as tmp:
                report, _ = run(args, dump_dir=Path(tmp), compact_stdout=args.campaign_proof)
        else:
            report, _ = run(args)
        print(json.dumps(report if args.dry_run else report["summary"], indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError,
            struct.error, subprocess.TimeoutExpired) as exc:
        print(f"Swift A/B stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
