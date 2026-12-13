// src/q4lite/q4_spec.hpp - the small device kernels of the graph-based speculative cycle (verify window -> accept -> commit -> drafter), launch-only (capturable).
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

// *keep = 1 + the number of leading j < N - 1 with am[j] == ids[j + 1]   (greedy acceptance of the drafts ids[1..N-1]; the token ids[0] is always kept)
void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s);

// PLE conv of a verify window: like ple_conv_add but the history is NOT advanced (ple_hist_commit does that for the kept rows)
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s);
// hist <- the last (K-1)*dil values of [hist, gvn rows 0 .. *keep - 1]; scratch: ch * (K-1) * dil floats
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s);

// drafter: token ids of the refresh rows of a window: row i < keep - 1 -> win[i + 1] (an accepted draft), row keep - 1 -> am[keep - 1] (the new token), the rest 0
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s);
// out[HD] = row (keep ? *keep - 1 : n - 1) of R [n][HD]
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s);
// drafter tail refresh (--mtp-tail T): the last T of the *keep kept rows of an N-row window: ids_out[T] (as build_refresh_ids), R_out[T][HD] (rows clamped to N - 1),
// aux[0] = *p0 + max(0, *keep - T) (position of the first tail row), aux[1] = *keep - max(0, *keep - T) (rows to keep among the T)
void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s);
// *dst = *a + *b + add
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s);
// report[0] = *keep, report[1 + i] = am[i] (i < 16), report[17 + j] = dr[j] (j < 8), report[25 + j] = float bits of conf[j]   (40 ints; am must hold 16 readable ints, dr 8)
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s);
// *out = the largest softmax probability of the logits row lg[n] (the draft head's confidence in its argmax)
void top1_prob(const float* lg, int n, float* out, cudaStream_t s);

constexpr int kLogitsFilterCap = 256;

struct alignas(64) FilteredLogitsRow {
    int ids[kLogitsFilterCap];      // 1024 B
    float vals[kLogitsFilterCap];   // 1024 B
    int count;                      // total surviving tokens (> kLogitsFilterCap => overflow)
    float max_val;                  // row maximum logit
};
static_assert(sizeof(FilteredLogitsRow) == 2112, "FilteredLogitsRow layout (8 rows = 16.5 KiB)");

void logits_filter_rows(const float* lg, int N, int V, float margin, FilteredLogitsRow* out, cudaStream_t s);

// Wave 8/11: coalesced scalar init kernels replacing tiny 4B host-to-device cudaMemcpyAsync calls
void spec_prime_init(float* d_conf, int* d_pn, int* d_dr, float conf0, int pn, int d1, cudaStream_t s);
void spec_commit_init(int* d_keep, int* d_next_tok_slot, int keep, int next_tok, cudaStream_t s);
void write_scalar_i32(int* dst, int val, cudaStream_t s);
// Wave 8: single-launch batched row gather for segmented logits (chunked up to 32 rows per kernarg packet, zero H2D alloc)
void gather_rows_f32(const float* src, float* dst, const int* h_row_idx, int n_rows, int D, cudaStream_t s);

// Round-6 Lane 4: Bounded-cost tree speculative greedy path acceptance (<= 64 nodes, Wave32/Warp32 graph-capturable).
// Traverses children_mask[N] from root (node 0), matching token_ids[child] == target_argmax[curr],
// and emits *keep (1 + accepted drafts), accepted_nodes[0..*keep-1], *accepted_mask (uint64_t for CoW KV commit),
// and *next_tok (target_argmax[deepest_accepted]).
bool swift_tree_spec_enabled() noexcept;
int  swift_tree_max_nodes(int fallback = 16) noexcept;
void spec_tree_accept(const int* target_argmax, const int* token_ids, const std::uint64_t* children_mask,
                      int N, int* keep, int* accepted_nodes, std::uint64_t* accepted_mask, int* next_tok,
                      cudaStream_t s);

}  // namespace strata::q4lite::gpu
