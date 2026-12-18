// engine/src/inkling2/ink_kvq_dump.h - default-OFF capture writer for the
// two-tier KV (kvq) Stage 0 offline codec evaluation.
//
// Gate: STRATA_INK_KVQ_DUMP=<path>.  When the variable is unset the CPU
// backend holds a null pointer and no allocation, copy or file I/O happens.
// The writer is a stream of self-describing records; see
// tools/kvq-codec-eval/CAPTURE_FORMAT.md.  It writes only the global-visit
// (full-attention) rows, the query rows sampled for the proxy evaluation,
// and the per-chunk K/V metric statistics the offline fit consumes.
//
// This header is self-contained (no engine headers) so it can be compiled
// on its own.  It is not part of the engine build's public surface.
//
// MIT License - Copyright (c) 2026 Strata contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#if __has_include("strata/platform/host_helpers.hpp")
#include "strata/platform/host_helpers.hpp"
#else
#include "../../include/strata/platform/host_helpers.hpp"
#endif

namespace ink2 {

class InkKvqDump {
public:
    enum RecordType : uint32_t {
        REC_META  = 1,
        REC_VISIT = 2,
        REC_ROW   = 3,
        REC_QACC  = 4,
        REC_GACC  = 5,
        REC_END   = 6,
    };

    static std::unique_ptr<InkKvqDump> from_env(int n_kv, int head_dim, int n_head,
                                               int n_global_visits, int chunk_rows,
                                               int max_ctx, int kv_dtype, const char * build) {
        const char * path = std::getenv("STRATA_INK_KVQ_DUMP");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        auto out = std::unique_ptr<InkKvqDump>(new InkKvqDump());
        out->n_kv_          = n_kv;
        out->head_dim_      = head_dim;
        out->n_head_        = n_head;
        out->n_global_      = n_global_visits;
        out->chunk_rows_    = std::max(1, chunk_rows);
        out->max_ctx_       = max_ctx > 0 ? max_ctx : 32768;
        out->q_stride_      = std::max(1, ::strata::platform::parse_env_int("STRATA_INK_KVQ_DUMP_QSTRIDE", 1024));
        out->f_ = std::fopen(path, "wb");
        if (out->f_ == nullptr) {
            std::fprintf(stderr, "[ink-kvq-dump] cannot open %s\n", path);
            return nullptr;
        }
        std::setvbuf(out->f_, nullptr, _IOFBF, 8u << 20);

        static const char magic[8] = { 'S', 'T', 'R', 'K', 'V', 'Q', '0', '1' };
        out->write_bytes(magic, 8);
        out->write_u32(1); // format version
        out->write_u32(0); // reserved

        const char * tag = std::getenv("STRATA_INK_KVQ_DUMP_TAG");
        const char * prompt = std::getenv("STRATA_INK_KVQ_DUMP_PROMPT");
        std::vector<std::pair<std::string, std::string>> meta;
        auto add = [&](const char * k, const std::string & v) { meta.emplace_back(k, v); };
        add("format", "strata-kvq-capture");
        add("format_version", "1");
        add("model", tag && *tag ? tag : "unknown");
        add("prompt", prompt && *prompt ? prompt : "unknown");
        add("build", build && *build ? build : "unknown");
        add("backend", "cpu");
        add("n_kv", std::to_string(n_kv));
        add("head_dim", std::to_string(head_dim));
        add("n_head", std::to_string(n_head));
        add("n_global_visits", std::to_string(n_global_visits));
        add("chunk_rows", std::to_string(chunk_rows));
        add("max_ctx", std::to_string(max_ctx));
        add("kv_dtype", std::to_string(kv_dtype));
        add("q_stride", std::to_string(out->q_stride_));
        add("kv_dim", std::to_string(n_kv * head_dim));
        add("q_dim", std::to_string(n_head * head_dim));
        add("endian", "little");
        add("note", "global visits only; K/V raw engine representation; qacc/gacc per chunk; q rows sampled");
        out->write_meta(meta);
        std::fprintf(stderr, "[ink-kvq-dump] capturing global-visit K/V to %s (q stride %d)\n",
                     path, out->q_stride_);
        return out;
    }

    ~InkKvqDump() {
        if (f_ == nullptr) {
            return;
        }
        for (auto & kv : acc_) {
            flush_chunk(kv.first.first, kv.first.second);
        }
        acc_.clear();
        write_header(REC_END, static_cast<uint64_t>(16));
        write_u64(rows_written_);
        write_u64(tokens_seen_);
        std::fclose(f_);
        f_ = nullptr;
        std::fprintf(stderr, "[ink-kvq-dump] closed: %llu rows, %llu token-visits\n",
                     static_cast<unsigned long long>(rows_written_),
                     static_cast<unsigned long long>(tokens_seen_));
    }

    bool active() const noexcept { return f_ != nullptr; }

    // Called once per global visit (per forward pass) before its token loop.
    void begin_visit(int visit, int layer, const float * wo, int wo_rows, int wo_cols,
                     int d_rel, int rel_extent, const float * rel_proj) {
        if (f_ == nullptr || visit < 0 || visit >= 256 || visit_seen_[visit]) {
            return;
        }
        visit_seen_[visit] = 1;
        const uint64_t wo_bytes = static_cast<uint64_t>(wo_rows) * static_cast<uint64_t>(wo_cols) * sizeof(float);
        const uint64_t rel_bytes = (rel_proj && d_rel > 0 && rel_extent > 0)
            ? static_cast<uint64_t>(d_rel) * static_cast<uint64_t>(rel_extent) * sizeof(float) : 0;
        write_header(REC_VISIT, 56u + wo_bytes + rel_bytes);
        write_u32(static_cast<uint32_t>(visit));
        write_u32(static_cast<uint32_t>(layer));
        write_u32(static_cast<uint32_t>(n_kv_));
        write_u32(static_cast<uint32_t>(head_dim_));
        write_u32(static_cast<uint32_t>(n_head_));
        write_u32(static_cast<uint32_t>(wo_rows));
        write_u32(static_cast<uint32_t>(wo_rows));
        write_u32(static_cast<uint32_t>(wo_cols));
        write_u32(static_cast<uint32_t>(d_rel));
        write_u32(static_cast<uint32_t>(rel_extent));
        write_u32(rel_bytes ? 1u : 0u);
        write_u32(0); // reserved
        write_u32(0);
        write_u32(0);
        if (wo && wo_bytes) {
            write_bytes(wo, wo_bytes);
        }
        if (rel_bytes) {
            write_bytes(rel_proj, rel_bytes);
        }
        pad8();
    }

    // One global-visit token: raw K/V page bytes (what the engine stores),
    // their scales, the post-clip/post-tau query row, the relative-position
    // projection and the learned sink score.  q/rb/sink are written only for
    // sampled positions; the per-chunk statistics always accumulate.
    void on_token(int visit, int pos, uint8_t kv_dtype, int kv_dim,
                  const uint8_t * k_raw, const uint8_t * v_raw, uint32_t k_bytes, uint32_t v_bytes,
                  const float * k_scales, uint32_t n_ks,
                  const float * v_scales, uint32_t n_vs,
                  const float * q, const float * rb, const float * sink,
                  const float * gate, int n_head, int n_kv, int head_dim, int d_rel) {
        if (f_ == nullptr || k_raw == nullptr || v_raw == nullptr) {
            return;
        }
        acc_stats(visit, pos, q, gate, n_head, n_kv, head_dim, d_rel);

        // Sample Q periodically and always at the final position of the run, so
        // the eval has at least one query with the full captured context.
        const bool emit_q = (q != nullptr) &&
            ((pos % q_stride_ == 0) || (max_ctx_ > 0 && pos == max_ctx_ - 1));
        const uint32_t n_q  = emit_q ? static_cast<uint32_t>(n_head * head_dim) : 0u;
        const uint32_t n_rb = (emit_q && rb) ? static_cast<uint32_t>(n_head * d_rel) : 0u;
        const uint32_t n_s  = (emit_q && sink) ? static_cast<uint32_t>(n_head) : 0u;

        uint64_t bytes = 44u;
        bytes += k_bytes + v_bytes;
        bytes += (static_cast<uint64_t>(n_ks) + n_vs) * sizeof(float);
        bytes += (static_cast<uint64_t>(n_q) + n_rb + n_s) * sizeof(float);
        write_header(REC_ROW, bytes);
        write_u32(static_cast<uint32_t>(visit));
        write_u32(static_cast<uint32_t>(pos));
        write_u8(kv_dtype);
        write_u8(static_cast<uint8_t>((emit_q ? 1u : 0u) | (n_rb ? 2u : 0u) | (n_s ? 4u : 0u)));
        write_u16(0);
        write_u32(static_cast<uint32_t>(kv_dim));
        write_u32(k_bytes);
        write_u32(v_bytes);
        write_u32(n_ks);
        write_u32(n_vs);
        write_u32(n_q);
        write_u32(n_rb);
        write_u32(n_s);
        write_bytes(k_raw, k_bytes);
        write_bytes(v_raw, v_bytes);
        if (n_ks) write_bytes(k_scales, static_cast<uint64_t>(n_ks) * sizeof(float));
        if (n_vs) write_bytes(v_scales, static_cast<uint64_t>(n_vs) * sizeof(float));
        if (n_q)  write_bytes(q, static_cast<uint64_t>(n_q) * sizeof(float));
        if (n_rb) write_bytes(rb, static_cast<uint64_t>(n_rb) * sizeof(float));
        if (n_s)  write_bytes(sink, static_cast<uint64_t>(n_s) * sizeof(float));
        pad8();
        ++rows_written_;
        ++tokens_seen_;
        if (pos > max_pos_) max_pos_ = pos;
    }

private:
    struct ChunkAcc {
        int n = 0;
        std::vector<double> qacc;   // [n_kv*head_dim*head_dim], lower triangle used
        std::vector<double> gsum;   // [q_dim]
    };

    FILE * f_ = nullptr;
    int n_kv_ = 8, head_dim_ = 128, n_head_ = 24;
    int n_global_ = 8, chunk_rows_ = 8192, q_stride_ = 1024, max_ctx_ = 32768;
    int max_pos_ = -1;
    uint64_t rows_written_ = 0, tokens_seen_ = 0;
    uint64_t off_ = 0;
    uint8_t visit_seen_[256] = { 0 };
    std::map<std::pair<int, int>, ChunkAcc> acc_;

    void write_header(uint32_t type, uint64_t bytes) {
        write_u32(type);
        write_u32(0);
        write_u64(bytes);
    }
    void write_u8(uint8_t v) { write_bytes(&v, 1); }
    void write_u16(uint16_t v) { write_bytes(&v, sizeof(v)); }
    void write_u32(uint32_t v) { write_bytes(&v, sizeof(v)); }
    void write_u64(uint64_t v) { write_bytes(&v, sizeof(v)); }
    void write_bytes(const void * p, uint64_t n) {
        if (p && n) std::fwrite(p, 1, static_cast<size_t>(n), f_);
        off_ += n;
    }
    void pad8() {
        static const uint8_t zero[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const size_t pad = static_cast<size_t>((8 - (off_ & 7)) & 7);
        if (pad) write_bytes(zero, pad);
    }

    void write_meta(const std::vector<std::pair<std::string, std::string>> & meta) {
        uint64_t bytes = 4;
        for (const auto & kv : meta) {
            bytes += 4 + kv.first.size() + kv.second.size();
        }
        write_header(REC_META, bytes);
        write_u32(static_cast<uint32_t>(meta.size()));
        for (const auto & kv : meta) {
            write_u16(static_cast<uint16_t>(kv.first.size()));
            write_u16(static_cast<uint16_t>(kv.second.size()));
            write_bytes(kv.first.data(), kv.first.size());
            write_bytes(kv.second.data(), kv.second.size());
        }
        pad8();
    }

    void acc_stats(int visit, int pos, const float * q, const float * gate,
                   int n_head, int n_kv, int head_dim, int d_rel) {
        (void) d_rel;
        if (q == nullptr || gate == nullptr || n_kv <= 0 || head_dim <= 0 || n_head <= 0) {
            return;
        }
        const int chunk = pos / chunk_rows_;
        auto key = std::make_pair(visit, chunk);
        auto it = acc_.find(key);
        if (it == acc_.end()) {
            ChunkAcc a;
            a.qacc.assign(static_cast<size_t>(n_kv) * head_dim * head_dim, 0.0);
            a.gsum.assign(static_cast<size_t>(n_head) * head_dim, 0.0);
            it = acc_.emplace(key, std::move(a)).first;
        }
        ChunkAcc & a = it->second;
        const int n_rep = std::max(1, n_head / n_kv);
        const size_t hd2 = static_cast<size_t>(head_dim) * head_dim;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = std::min(n_kv - 1, h / n_rep);
            const float * qh = q + static_cast<size_t>(h) * head_dim;
            double * qa = a.qacc.data() + static_cast<size_t>(kvh) * hd2;
            for (int i = 0; i < head_dim; ++i) {
                const double qi = qh[i];
                if (qi == 0.0) continue;
                for (int j = i; j < head_dim; ++j) {
                    qa[static_cast<size_t>(i) * head_dim + j] += qi * qh[j];
                }
            }
        }
        const int q_dim = n_head * head_dim;
        for (int j = 0; j < q_dim; ++j) {
            a.gsum[static_cast<size_t>(j)] += 1.0 / (1.0 + std::exp(-static_cast<double>(gate[j])));
        }
        ++a.n;
        if (a.n >= chunk_rows_) {
            flush_chunk(visit, chunk);
            acc_.erase(key);
        }
    }

    void flush_chunk(int visit, int chunk) {
        if (f_ == nullptr) return;
        auto it = acc_.find(std::make_pair(visit, chunk));
        if (it == acc_.end()) return;
        const ChunkAcc & a = it->second;
        const size_t hd = static_cast<size_t>(head_dim_);
        const size_t q_dim = static_cast<size_t>(n_head_) * head_dim_;

        // qacc, symmetric (the accumulator holds the lower triangle)
        write_header(REC_QACC, 20u + static_cast<uint64_t>(n_kv_) * hd * hd * sizeof(double));
        write_u32(static_cast<uint32_t>(visit));
        write_u32(static_cast<uint32_t>(chunk));
        write_u32(static_cast<uint32_t>(a.n));
        write_u32(static_cast<uint32_t>(n_kv_));
        write_u32(static_cast<uint32_t>(head_dim_));
        for (int kh = 0; kh < n_kv_; ++kh) {
            const double * qa = a.qacc.data() + static_cast<size_t>(kh) * hd * hd;
            for (size_t i = 0; i < hd; ++i) {
                for (size_t j = 0; j < hd; ++j) {
                    const double v = (j >= i) ? qa[i * hd + j] : qa[j * hd + i];
                    write_bytes(&v, sizeof(v));
                }
            }
        }
        pad8();

        write_header(REC_GACC, 16u + static_cast<uint64_t>(q_dim) * sizeof(double));
        write_u32(static_cast<uint32_t>(visit));
        write_u32(static_cast<uint32_t>(chunk));
        write_u32(static_cast<uint32_t>(a.n));
        write_u32(static_cast<uint32_t>(q_dim));
        write_bytes(a.gsum.data(), static_cast<uint64_t>(q_dim) * sizeof(double));
        pad8();
    }
};

} // namespace ink2
