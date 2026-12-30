// src/program/generate_cli.hpp - CLI options struct, script-ban loader, and usage() extracted from generate.cpp.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/phase_sampling.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "../core/kv_disk_options.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

struct Options {
    std::string pack = "pack/full";
    std::vector<int64_t> tokens;      // pre-tokenized prompt
    int64_t max_new = 16;
    int64_t max_context = 4096;
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    float think_temp = -1.0f;         // --think-temp F (-1 = unset/off)
    float answer_temp = -1.0f;        // --answer-temp F (-1 = unset/off)
    bool think_temp_set = false;
    bool answer_temp_set = false;
    int32_t think_start_id = strata::core::kQwen4ThinkStartId;
    int32_t think_end_id = strata::core::kQwen4ThinkEndId;
    std::string dump_logits;
    int64_t logits_stride = 1;
    std::string ple_gguf;
    bool no_ple = false;
    bool stream_token = false;
    bool check_logits = false;
    bool gr_fp32_activations = false;
    bool gr_native_mmvf = false;
    bool native_bf16 = false;
    bool native_bf16_extra = false;
    bool native_ple_key = false;
    bool native_moe_combine = false;
    bool native_gdn = false;
    bool native_flash_attn_short = false;
    bool native_qsa_indexer = false;
    bool native_qsa = false;
    // RoPE context extension (explicit flag > model keys > struct defaults)
    std::string rope_scaling;         // --rope-scaling none|linear|yarn; empty = absent
    double rope_scale = 0;            // --rope-scale F; 0 = absent
    double rope_freq_base = 0;        // --rope-freq-base N; 0 = model default (1e7)
    double rope_freq_scale = 0;       // --rope-freq-scale F; 0 = 1/--rope-scale
    double yarn_orig_ctx = 0;         // --yarn-orig-ctx N; 0 = model's / 262144
    double yarn_ext_factor = -1.0;    // --yarn-ext-factor F; <0 = auto
    double yarn_attn_factor = 1.0;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;
    bool native_rope = false;
    bool native_ple_postops = false;
    bool native_router = false;
    bool cpu_oracle_q8_0 = false;
    std::string native_head_gguf;
    std::vector<std::string> native_dense_gguf;
    std::vector<std::string> native_shards, native_head_shards;
    std::string native_preset;
    std::string embd_gguf;
    std::string ple_io = "direct";    // direct|mmap|ram
    bool ple_io_explicit = false;
    int64_t ple_row_cache = 1 << 20;  // rows of 90 B; 0 disables
    int ple_inflight = 256;
    double ple_delay_us = 0;
    bool ple_sync_submit = false;
    std::string kv = "fp16";          // fp16|int8|q4_0|k8v4
    int64_t kv_resident = 0;          // resident cells per QSA layer (0 = all in VRAM)
    bool kv_grow = false;
    std::string kv_disk_dir;          // --kv-disk DIR (empty = off; fallback STRATA_KV_DISK_DIR)
    std::string kv_disk_mode = "k8v4-wht";  // --kv-disk-mode k8v4-wht|int8 (default k8v4-wht)
    bool kv_disk_crc = true;          // --kv-disk-crc 1|0 (CRC32C per-block integrity, default 1)
    bool kv_disk_lazy = true;         // --kv-disk-lazy 1|0 (lazy spill threshold, default 1)             // elastic K/V (--kv-grow, STRATA_KV_GROW=1)
    std::string dump_residual;
    std::string dump_mixed;
    std::string dump_layers;
    std::string dump_halves;
    std::string dump_routing;
    bool no_capture = false;
    bool no_pool = false;
    bool sync_every_layer = false;
    bool stage_timing = false;
    bool graph_only = false;
    bool gpu_only_full = false;
    int pool_workers = 0;             // 0 = all physical cores minus host
    int pool_tasks = 0;
    strata::kernels::cpu::PoolAffinity pool_affinity = strata::kernels::cpu::PoolAffinity::All;
    bool pool_measure = false;
    std::string host_core;            // first|last|sibling
    std::string pool_cores;           // logical CPU list
    std::string aux_cpus;             // off|auto|LIST
    bool no_host_worker = false;
    bool coupled_draft = strata::core::coupled_draft_env();
    bool mmap_experts = false;
    std::string shared_expert_arena;
    bool resident_cpu_experts = false;
    bool resident_pin = false;
    uint64_t resident_headroom = 8ull << 30;
    uint64_t ram_keep = 0;            // --ram-keep-gib W / STRATA_RAM_KEEP_GIB (bytes)
    bool resident_soft = false;
    bool resident_cpu_explicit = false;
    uint64_t resident_budget = 0;     // --resident-budget-gib N (0 = full complement)
    bool ssd_experts = false;
    int expert_cache = 0;             // VRAM expert slots (0 = off)
    std::array<int, 3> expert_cache_remote{};
    std::array<bool, 3> expert_cache_remote_auto{};
    bool remote_expert_opt = false;
    std::string expert_cache_remote_placement = "stripe";
    bool expert_cache_cpu_order = false;
    bool expert_cache_per_layer = false;
    int peer_device = -1;
    int peer_reserve_mib = 600;
    int64_t peer_slots = 0;
    int peer_adapt_swaps = -1;
    int64_t peer_prefill_rows = -1;
    bool no_ple_prefetch = false;
    std::string expert_profile;
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    std::string draft_costs, draft_costs_key;
    bool no_hit_poke = false;
    bool gpu_stages = false;
    bool stats = false;
    bool shared_late = false;
    bool keep_canonical = false;
    bool no_token_graph = false;
    bool no_fused_gr = false;
    bool no_fast_attn = false;
    bool no_publish_kernel = false;
    bool no_fused_gdn = false;
    bool no_fast_select = false;
    int vram_reserve_mib = 700;
    bool vram_reserve_given = false;
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    int vram_reserve_later_mib = -1;
    int64_t prefill_chunk = 0;
    bool prefill_auto = false;
    int64_t prefill_auto_max = 8192;
    int64_t prefill_auto_cap = 0;
    bool prefill_auto_bare = false;
    bool prefill_own_keep_chunk = false;
    std::string prefill_cap_warn;
    bool prefill_cap_warn_skip = false;
    bool prefill_gfx12_16k = false;
    const char* prefill_raise_who = "gfx12";
    double prefill_pipe = -1.0;       // <0: unset, 0: off, 1: equal cut, >1: b/a ratio
    bool no_split_rows = false;
    bool no_prefill_borrow = false;
    int64_t prefill_until = 0;
    std::string dump_final_r;
#if defined(STRATA_GPU_METAL)
    int spec = 2;
#else
    int spec = 0;
#endif
    int batch = 0;
    int batch_groups = 1;
    bool batch_groups_set = false;
    bool batch_groups_auto = false;
    bool batch_mtp = false;
    std::string spec_oracle;
    int spec_corrupt = 0;
    std::string spec_follow;
    std::string window_hashes;
    std::string mtp;
    int64_t mtp_window = 32768;
    double pcie_frac = -1.0;          // <0: model default
    bool pcie_frac_auto = false;
    double pcie_probe_gbps = 0.0;
    std::string pcie_mode = "auto";   // auto|dma|kernel|direct
    int adapt_every = 4;
    bool adapt_every_given = false;
    int adapt_warm_every = 0;
    int64_t adapt_warm_rounds = 0;
    int adapt_iv(int64_t rounds) const {
        return adapt_warm_every > 0 && rounds < adapt_warm_rounds ? adapt_warm_every : adapt_every;
    }
    float adapt_decay = 0.7f;
    bool adapt_decay_given = false;
    float adapt_min_gain = 1.5f;
    int adapt_async = 0;
    int adapt_async_given = -1;
    bool adapt_async_self = false;
    double spec_min_p = 0.0;
    bool stop_eos = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    bool spec_split = false;
    std::string layer_split;          // "K", "K1,K2,..", or "auto"
    std::string split_device;         // "D1,D2,.."
    bool split_skip_if_fits = false;
    bool serve = false;
    bool vision = false;
    int adapt_swaps = 96;
    bool adapt_swaps_given = false;
    int prompt_cache = 6;
    int64_t conversation_cache_mib = -1;
    int conversation_cache_slots = 4;
    int conversation_cache_swap_block_mib = strata::core::conversation_cache_swap_default_block_mib;
    int64_t conversation_cache_min_free_mib = 2560;
    int64_t conversation_cache_min_tokens = 0;
    int64_t conversation_cache_park_gain = 0;
    int64_t conversation_cache_rewind_keep = 0;
    int64_t memory_limit_mib = -1;
    int64_t session_min_free_mib = 4096;
    std::string conversation_spill_dir;
    bool conversation_spill_persist = false;
    int64_t conversation_spill_mib = -1;
    bool session_save_reclaim = false;
    int64_t prompt_cache_every = 16384;
    bool prompt_cache_tail = false;
    bool prompt_cache_spread = false;
    int64_t prompt_cache_root = 2048;
    int64_t turn_token = 248045;
    int64_t tail_role_token = -1;
    int64_t system_role_token = -1;   // X21: known system role id after --turn-token, -1: unknown
    int64_t short_read = 64;
    bool short_read_set = false;
    bool prefill_head_alias = false;
    int pipeline_windows = -1;
#if defined(STRATA_MIXED_SPLIT)
    // MIXED SPLIT (.ai/SEAM.md): the layers [0, front_layers) run in another process, the `front_exe` engine (a
    // build for the other make of card), which this one starts with --front-stage.
    std::string front_exe;                 ///< --front-exe: the other build's strata (absolute path)
    int front_layers = 0;                  ///< --front-layers K: the front stage runs layers [0, K)
    std::vector<std::string> front_args;   ///< --front-arg A (repeatable): appended to the front stage's arguments
    int front_stage = 0;                   ///< --front-stage K: THIS process is the front stage (set by the host)
#endif
    bool trim_stage_weights = true;
    int trim_stage_flag = -1;
    int suffix_draft = 3;
    int mtp_max_t = 0;
    int lookup_chain = 0;
    int lookup_chain_min = 3;
    int lookup_max_t = -1;
    std::string lookup_sizes;
    bool mtp_hnorm_stream = false;
    std::string mtp_q4;               // ""|all|proj|head
    std::string mtp_draft_vocab;
    std::string draft, draft_model;
    std::string draft_tap; // unset: pack/geometry default; explicit output|block-input
    std::string draft_fallback;       // ""|mtp|none
    double draft_conf = 0.0;
    bool draft_auto = false;
    std::string draft_rule = "df2";   // df2|mtp|learn
    int draft_mtp_spec = 4;
    bool draft_mtp_spec_set = false;
    double draft_mtp_min_p = -1.0;
    int draft_cap = 0;
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;
    int cvec_mode = 1;                // 0 = project, 1 = add
    int cvec_single = -1;
    std::string script_ban_file;

    // After suffix expansion: e.g. --spec 3 --suffix-draft 3 may emit
    // T=5. No width clamp or policy override to make compact storage fit.
    bool permits_compact_mtp_window() const {
        const bool mtp_ok = !mtp.empty() && (draft.empty() || draft == "mtp");
        const bool df2_ok = draft == "dflash2" && !draft_model.empty() && draft_cap >= 0 && draft_cap <= 8;
        return (mtp_ok || df2_ok) && !draft_auto && !spec_split && spec >= 2 && spec <= 8 &&
            (mtp_max_t == 0 || (mtp_max_t >= 2 && mtp_max_t <= spec)) &&
            lookup_chain == 0 && lookup_max_t <= 0 && pipeline_windows <= 0 &&
            spec_oracle.empty() && spec_follow.empty() && spec_corrupt == 0;
    }

    // A native one-shot's first verifier input is the final prompt ID.
    // All earlier rows are conditioning only, never logits or draft inputs.
    bool permits_state_only_prefill(int64_t rows) const {
        return !serve && !vision && batch == 0 && peer_device < 0 && !native_dense_gguf.empty() &&
            !keep_canonical && kv == "int8" && rows > 0 && rows == (int64_t) tokens.size() - 1 &&
            spec >= 2 && mtp_max_t == 1 && mtp.empty() && draft.empty() && suffix_draft == 0 &&
            lookup_chain == 0 && lookup_max_t <= 0 && spec_oracle.empty() && spec_follow.empty() &&
            spec_corrupt == 0 && pipeline_windows <= 0 && !stage_timing &&
            dump_layers.empty() && dump_halves.empty() && dump_routing.empty() && dump_mixed.empty() &&
            dump_residual.empty() && dump_final_r.empty() && dump_logits.empty();
    }
};

inline bool load_script_ban_file(const std::string& path, int64_t n_vocab, std::vector<float>& out,
                                 int64_t& banned_count, std::string& err) {
    out.clear();
    banned_count = 0;
    if (path.empty()) return true;
    if (n_vocab <= 0 || static_cast<uint64_t>(n_vocab) > std::vector<float>().max_size()) {
        err = "invalid vocabulary size";
        return false;
    }
    std::ifstream in(path);
    if (!in) {
        err = "cannot open '" + path + "'";
        return false;
    }
    std::vector<float> bias(static_cast<size_t>(n_vocab), 0.0f);
    std::string line;
    int64_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.find('\0') != std::string::npos) {
            err = "embedded NUL byte on line " + std::to_string(static_cast<long long>(lineno));
            return false;
        }
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        const char* p = line.c_str();
        if (lineno == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(p[0]) == 0xEF &&
            static_cast<unsigned char>(p[1]) == 0xBB &&
            static_cast<unsigned char>(p[2]) == 0xBF) {
            p += 3;  // Skip UTF-8 BOM without shifting the string buffer.
        }
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end = nullptr;
            errno = 0;
            const long long id = std::strtoll(p, &end, 10);
            if (errno == ERANGE || end == p ||
                (*end != '\0' && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n' && *end != ',') ||
                id < 0 || id >= n_vocab) {
                err = "invalid token ID at " + path + ":" + std::to_string(lineno);
                return false;
            }
            if (!std::isinf(bias[static_cast<size_t>(id)])) {
                bias[static_cast<size_t>(id)] = -std::numeric_limits<float>::infinity();
                ++banned_count;
            }
            p = end;
        }
    }
    if (in.bad()) {
        err = "read error while reading '" + path + "'";
        return false;
    }
    if (banned_count == n_vocab) {
        err = "script-ban-file bans the entire vocabulary";
        return false;
    }
    if (banned_count > 0) out = std::move(bias);
    return true;
}

inline void usage() {
    std::fprintf(stderr,
                 "strata generate --pack DIR --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --pack DIR           pack directory (default pack/full)\n"
                 "  --tokens LIST        prompt as comma-separated token IDs (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --gpu LIST           comma-separated GPU PCI indices (sets CUDA_VISIBLE_DEVICES)\n"
                 "  --ple-gguf PATH      PLE table GGUF shard (auto-resolved with --native when omitted)\n"
                 "  --no-ple             explicit diagnostic ablation of the PLE layer\n"
                 "  --ple-io direct|mmap|ram  n-gram table reads (default direct)\n"
                 "  --ple-row-cache N    bounded cache of fetched rows, 90 B each (default 1048576; 0 = off)\n"
                 "  --ple-inflight N     outstanding SSD reads (default 256)\n"
                 "  --ple-delay-us U     fault injection: minimum row read latency in us\n"
                 "  --ple-sync-submit    A/B: submit table reads on token thread (default: I/O thread)\n"
                 "  --kv fp16|int8|q4_0|k8v4  KV storage format (default fp16)\n"
                 "  --kv-resident N      KV streaming: keep N cells per QSA layer in VRAM (0 = all in VRAM)\n"
                 "  --kv-grow            elastic K/V allocation as context grows (STRATA_KV_GROW=1/0)\n"
                 "  --kv-disk DIR        disk-backed INT8 KV streaming: store committed K/V blocks in DIR instead of\n"
                 "                       holding the full K/V in RAM (requires --kv int8, explicit --kv-resident N,\n"
                 "                       single active conversation)\n"
                 "  --kv-disk-mode MODE  k8v4-wht (default: bit-exact K + WHT-16 asym V4, -25% SSD) or int8\n"
                 "  --kv-disk-crc 1|0    per-block CRC32C disk integrity verification (default 1)\n"
                 "  --kv-disk-lazy 1|0   defer SSD writes while context fits in hot budget (default 1)\n"
                 "  --stream-token       enqueue token work on session stream\n"
                 "  --check-logits       copy and finite-check all logits in stream-token path\n"
                 "  --gr-fp32-activations  CUDA-oracle GR activation precision\n"
                 "  --gr-native-mmvf     pinned GR norm/projections; implies FP32 activations\n"
                 "  --native-bf16        CUDA-oracle SSM/router/indexer BF16 projections\n"
                 "  --native-bf16-extra  CUDA-oracle PLE/shared gate BF16 projections\n"
                 "  --native-ple-key     native PLE key; requires --native-dense-gguf\n"
                 "  --native-moe-combine pinned CUDA routed/shared combination\n"
                 "  --native-gdn         pinned CUDA GDN norms/gates/recurrence\n"
                 "  --native-flash-attn-short  diagnostic pinned vector attention (--max-context <=256)\n"
                 "  --native-qsa-indexer pinned indexer key cache and pooling\n"
                 "  --native-qsa         pinned QSA normalization and output gate\n"
                 "  --native-rope        pinned text-only CUDA rotary arithmetic\n"
                 "  --native-ple-postops pinned PLE postprojection arithmetic\n"
                 "  --native-router      pinned CUDA 512-expert top-10 routing\n"
                 "  --cpu-oracle-q8-0    pinned CPU expert quantization and dot reduction\n"
                 "  --native SHARD1      enable full-context native path from model shard 1\n"
                 "  --native-head-gguf PATH  native output head GGUF shard; requires --stream-token\n"
                 "  --embd-gguf PATH     token embedding GGUF (mapped host memory, no VRAM)\n"
                 "  --native-dense-gguf PATH  native GDN/QSA/shared projection shards (repeatable)\n"
                 "  --expert-cache-cpu-order  GPU expert reduction matching CPU order\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default 4096)\n"
                 "  --rope-scaling T     context extension: none|linear|yarn (default: model keys)\n"
                 "  --rope-scale F       extension factor for linear/yarn (default: model's / 1)\n"
                 "  --rope-freq-base N   RoPE frequency base (0 = model default 1e7)\n"
                 "  --rope-freq-scale F  RoPE angle shrink (0 = 1/--rope-scale)\n"
                 "  --yarn-orig-ctx N    YaRN trained context (0 = 262144)\n"
                 "  --yarn-ext-factor F --yarn-attn-factor F --yarn-beta-fast F --yarn-beta-slow F\n"
                 "                       YaRN knobs (defaults: -1 auto, 1, 32, 1)\n"
                 "  --greedy             argmax (default)\n"
                 "  --seed S             enable sampling with Philox seed S\n"
                 "  --top-k N --top-p F --temperature F\n"
                 "  --think-temp F --answer-temp F  phase-aware temperatures inside/outside <think>\n"
                 "  --think-start-id N --think-end-id N  override <think>/</think> IDs (248068/248069)\n"
                 "  --dump-logits PATH   write raw logits per position\n"
                 "  --logits-stride N    store every Nth row plus final input (default 1; N>1 needs --max-new 1)\n"
                 "  --dump-residual PATH write final R (hc x n_embd, f32)\n"
                 "  --dump-mixed PATH    write post-attention residual (n_embd, f32)\n"
                 "  --dump-layers PATH   write R after every layer, per position\n"
                 "  --dump-halves PATH   write both halves' block_out and inject per layer\n"
                 "  --dump-routing PATH  write routed expert IDs and weights per layer/position\n"
                 "  --no-capture         run layers directly instead of replaying graphs\n"
                 "  --shared-late        A/B: shared expert after CPU pool\n"
                 "  --keep-canonical     A/B: also load canonical copies of natively served tensors\n"
                 "  --vision             --serve accepts GENI image requests\n"
                 "  --prompt-cache N     --serve: conversation checkpoints to keep (default 6; 0 = off)\n"
                 "  --conversation-cache-mib N  --serve: RAM budget for parked conversations (0 = off)\n"
                 "  --conversation-cache-slots N  --serve: max parked conversations (default 4)\n"
                 "  --conversation-cache-swap-block-mib N  --serve: host K/V exchange block 0..256 MiB\n"
                 "  --conversation-cache-min-free-mib N  --serve: RAM floor when parking/saving (default 2560)\n"
                 "  --memory-limit-mib N  --serve: container RAM limit in MiB (STRATA_MEMORY_LIMIT_MIB; 0 = none)\n"
                 "  --conversation-cache-min-tokens N  --serve: min tokens to park (default 0)\n"
                 "  --conversation-cache-park-gain N  --serve: min token advance before re-parking (default 0)\n"
                 "  --conversation-cache-rewind-keep N  --serve: skip park if <=N live tokens past resume (default 0)\n"
                 "  --session-min-free-mib N  --serve: free disk floor for SAVE (default 4096; 0 = off)\n"
                 "  --session-save-reclaim  --serve: reclaim unpinned host caches if SAVE needs RAM\n"
                 "  --vram-elastic       --serve: segmented expert cache (--vram-segment-mib, default 512)\n"
                 "  --batch N / --slots N  --serve: concurrent decode batch slots\n"
                 "  --batch-mtp          --batch: one MTP proposal per slot (STRATA_BATCH_MTP=1)\n"
                 "  --batch-groups G     --batch with layer split: G pipelined groups\n"
#if defined(STRATA_MIXED_SPLIT)
                 "  --front-exe PATH --front-layers K  experimental Swift CUDA prefix / HIP tail; see mixed native config guide\n"
                 "    One GPU per process, serial text (--serve --spec 1), identical explicit --prefill on both stages.\n"
#endif
                 "  --pipeline-windows N --serve with layer split: 0 off, 1 short reads, 2 decode overlap\n"
                 "  --trim-stage-weights layer split (default): load only each GPU's own layer dense weights\n"
                 "  --no-trim-stage-weights  layer split: keep all layers' dense weights on every GPU\n"
                 "  --prompt-cache-every N  --serve: checkpoint every N fresh prompt tokens (default 16384; 0 = off)\n"
                 "  --prompt-cache-tail  --serve: extra checkpoint near prompt tail\n"
                 "  --prompt-cache-spread  --serve: spread checkpoints back from conversation end\n"
                 "  --turn-token ID      --serve: chat turn opener token (default 248045)\n"
                 "  --tail-role-token ID --serve: exclude trailing role turn from checkpoint (-1 = off)\n"
                 "  --short-read N       --serve: max fresh tokens via decode windows (default 64; 0 = off)\n"
                 "  --prefill-head-alias --serve: unload native output head during prompt prefill\n"
                 "  --suffix-draft N     prompt lookup min match tokens (default 3; 0 = MTP only)\n"
                 "  --mtp-max-t M        cap MTP windows at M tokens (0 = --spec)\n"
                 "  --lookup-max-t N     prompt-lookup windows up to N (<=16; 0 = off)\n"
                 "  --lookup-sizes A,B   lookup window sizes past MTP's\n"
                 "  --spec N             verify width including short prompt reads (cap drafts with --mtp-max-t)\n"
                 "  --spec-min-p P       min draft probability to extend verify window\n"
                 "  --lookup-chain K     append lookup drafts after MTP (0 default; >7 needs wide solo greedy HIP)\n"
                 "  --lookup-chain-min M shortest match for --lookup-chain (default 3)\n"
                 "  --mtp-hnorm pooled|stream  MTP hidden-input norm mode (default pooled)\n"
                 "  --mtp-q4 all|proj|head  4-bit MTP projections and/or draft head\n"
                 "  --mtp-draft-vocab FILE  draft head token subset (default <mtp>/draft_vocab.bin)\n"
                 "  --draft mtp|dflash2|auto  draft source (default mtp; dflash2 needs --draft-model PACK)\n"
                 "  --draft-fallback mtp|none  fallback with --draft dflash2 (default none)\n"
                 "  --draft-conf P       DFlash2 selector probability product cutoff (0 = --spec-min-p)\n"
                 "  --draft-rule df2|mtp|learn  default drafter under --draft auto\n"
                 "  --draft-mtp-spec N --draft-mtp-min-p P  MTP settings under --draft auto\n"
                 "  --draft-cap N        widest verify window with --draft dflash2 (0 = auto)\n"
                 "  --control-vector-scaled FILE:SCALE[,...]  control vector GGUF (--control-vector = scale 1)\n"
                 "  --control-vector-layer-range A B  inclusive layer range (default 1..last)\n"
                 "  --cvec-mode add|project  control vector application mode (default add)\n"
                 "  --cvec-dir per-layer|single:L  control vector direction mode\n"
                 "  --script-ban-file PATH  token ID list (# comments) hard-banned via -inf logit_bias\n"
                 "  --no-token-graph     A/B: two graphs per layer instead of one per token\n"
                 "  --no-fused-gr        A/B: six-kernel GR read + separate write\n"
                 "  --prefill CHUNK      batched prefill chunk size or auto[:MAX] (needs --native)\n"
                 "  --prefill-pipe R     layer-split pipelined prefill ratio (0 = off; 1 = equal cut)\n"
                 "  --no-pool            skip CPU expert pool (GPU-only floor)\n"
                 "  --sync-every-layer   debug: synchronize after every layer\n"
                 "  --stage-timing       per-stage kernel-count shares (--no-capture only)\n"
                 "  --graph-only         measure: replay pre graphs only\n"
                 "  --gpu-only-full      measure: replay pre+post+head, no CPU pool\n"
                 "  --stats              print per-stage breakdown\n"
                 "  --spec-follow PATH   benchmarks: force continuation token IDs from PATH\n"
                 "  --window-hashes PATH write per-verify-window residual hashes and argmaxes\n"
                 "  --gpu-stages         measure: capture three graphs per layer and time outside capture\n"
                 "  --expert-profile P   pre-load VRAM tier from profile.bin\n"
                 "  --expert-profile-save P  --serve: save learned expert profile (--expert-profile-save-every MIN)\n"
                 "  --no-hit-poke        A/B: disable hit-path driver poke\n"
                 "  --no-ple-prefetch    A/B: disable batched PLE row prefetch\n"
                 "  --expert-cache N     VRAM-resident expert slots (default 0)\n"
                 "  --expert-cache-device1 N|auto  CUDA1 expert slots\n"
                 "  --expert-cache-device2 N|auto  CUDA2 expert slots\n"
                 "  --expert-cache-device3 N|auto  CUDA3 expert slots\n"
                 "  --remote-expert-opt  enable remote-expert decode optimizations (serve mode)\n"
                 "  --expert-cache-remote-placement stripe|layer  CUDA1..3 placement (default stripe)\n"
                 "  --peer-device N      second GPU adaptive expert-cache tier (-1 = off)\n"
                 "  --peer-reserve-mib N VRAM reserved on peer GPU (default 600)\n"
                 "  --peer-slots N       expert slots on peer (0 = what fits)\n"
                 "  --peer-adapt-swaps N peer swaps per adaptation step (default --adapt-swaps)\n"
                 "  --peer-prefill-rows N  prompt rows per layer on peer (-1 = half, 0 = primary only)\n"
                 "  --expert-cache-per-layer  per-layer expert cache slot partitioning\n"
                 "  --no-host-worker     A/B: exclude host thread from CPU pool drain\n"
                 "  --pool-workers N     CPU expert pool worker count (0 = auto)\n"
                 "  --pool-tasks N       batched CPU expert tasks per phase (0..4096; 0 = auto)\n"
                 "  --host-core WHERE    host thread core: first|last|sibling (STRATA_HOST_CORE)\n"
                 "  --pool-cores LIST    pin CPU workers to logical processors (STRATA_POOL_CORES)\n"
                 "  --aux-cpus SET       non-pool/non-host thread affinity: off|auto|LIST (STRATA_AUX_CPUS)\n"
                 "  --pool-affinity MODE worker CPU affinity: all|auto|p-cores|measure\n"
                 "  --coupled-draft / --no-coupled-draft  toggle coupled draft sampling (STRATA_SPEC_COUPLED)\n"
                 "  --mmap-experts       opt out of resident expert arena to mmap\n"
                 "  --shared-expert-arena FILE  Linux: MAP_SHARED backing file (use /dev/shm)\n"
                 "  --resident-cpu-experts  keep non-GPU experts in ordinary RAM\n"
                 "  --resident-experts   low-RAM resident mode (page-locked when possible, 4 GiB headroom)\n"
                 "  --ram-keep-gib W     RAM to leave free in GiB (default 0; STRATA_RAM_KEEP_GIB)\n"
                 "  --adapt-min-gain F   min decayed routing gain for adaptive swap (default 1.5)\n"
                 "  --adapt-async 0|1    async adaptive swaps between verify windows (STRATA_ADAPT_ASYNC)\n");
}

}  // namespace strata::program
