// SPDX-License-Identifier: MIT
// engine/src/plamo3/plamo3_runner.hpp
// Entry-point contract for PLaMo 3 Translate on Strata RX 7800 XT (gfx1101).
#pragma once

#include "plamo3_config.hpp"
#include "plamo3_swa_kv_cache.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace strata::plamo3 {

inline int run(int argc, char** argv) {
    const char* model_path = nullptr;
    int64_t n_ctx = kTrainedContext;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--model") == 0) {
            model_path = argv[i + 1];
        } else if (std::strcmp(argv[i], "--max-context") == 0 || std::strcmp(argv[i], "--ctx") == 0) {
            n_ctx = std::strtoll(argv[i + 1], nullptr, 10);
            if (n_ctx <= 0) n_ctx = kTrainedContext;
        }
    }
    if (!model_path) {
        std::fprintf(stderr, "strata-plamo3: missing --model / --native <path.gguf>\n");
        return 2;
    }
    strata::core::ModelGeometry geom;
    int64_t top_k = 0;
    std::string err;
    strata::core::AttentionSchedule schedule;
    try {
        const auto model = strata::GgufModel::headers(strata::gguf_split_paths(model_path));
        const bool geometry_ok = strata::core::geometry_from_gguf(model, geom, top_k, err);
        if (geometry_ok && !strata::core::read_attention_schedule(model.meta(), geom, schedule))
            err = "invalid per-layer sliding-window mask";
        if (!geometry_ok || !err.empty()) {
            std::fprintf(stderr, "strata-plamo3: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-plamo3: failed to open GGUF: %s\n", e.what());
        return 1;
    }
    const Plamo3Config cfg = Plamo3Config::from_geometry(geom);
    const int64_t full_layers = schedule.empty() ? cfg.count_full_layers() :
        std::count(schedule.begin(),schedule.end(),strata::common::AttentionKind::Gqa);
    const ModelKvBudget kv = estimate_kv_budget_by_count(cfg,n_ctx,full_layers,256,2);
    std::fprintf(stderr,
                 "strata-plamo3: loaded arch=plamo3 layers=%lld (full=%lld swa=%lld W=%lld) "
                 "H=%lld F=%lld Q=%lld KV=%lld D=%lld vocab=%lld tied=%d "
                 "kv_swa=%.1f MiB (saved %.1f%% vs full)\n",
                 static_cast<long long>(cfg.n_layers),
                 static_cast<long long>(kv.full_layers),
                 static_cast<long long>(kv.swa_layers),
                 static_cast<long long>(cfg.swa_window),
                 static_cast<long long>(cfg.hidden_size),
                 static_cast<long long>(cfg.intermediate_size),
                 static_cast<long long>(cfg.n_head),
                 static_cast<long long>(cfg.n_head_kv),
                 static_cast<long long>(cfg.head_dim),
                 static_cast<long long>(cfg.vocab_size),
                 cfg.tie_word_embeddings ? 1 : 0,
                 static_cast<double>(kv.swa_optimized_bytes) / (1024.0 * 1024.0),
                 kv.saved_pct());
    return 0;
}

}  // namespace strata::plamo3
