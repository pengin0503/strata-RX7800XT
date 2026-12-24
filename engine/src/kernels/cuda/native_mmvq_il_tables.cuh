// Split from native_mmvq.cu: per-architecture interleaved MMVQ row/PF tables and public IL dispatch.
#pragma once

#if !defined(STRATA_HIP_GFX906)
std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    const std::uintptr_t il_align = (ncols == 2) ? 7u : 15u;
    if ((reinterpret_cast<std::uintptr_t>(x_il) & il_align) != 0u)
        throw std::invalid_argument("native_quantize_q8_1_il: x_il must be 8/16-byte aligned");
    validate_stream(stream);
    const int cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int64_t n_total64 = static_cast<int64_t>(n_in) * ncols;
    if (n_total64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("native_quantize_q8_1_il: n_in * ncols overflows int");
    const int n_total = static_cast<int>(n_total64);
    native_quantize_q8_1_il_kernel<<<static_cast<unsigned>((n_total64 + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), n_in, n_total, cp);
    launch_check();
}

void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 8) throw std::invalid_argument("native_q8_1_interleave requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    const std::uintptr_t il_align = (ncols == 2) ? 7u : 15u;
    if ((reinterpret_cast<std::uintptr_t>(x_il) & il_align) != 0u)
        throw std::invalid_argument("native_q8_1_interleave: x_il must be 8/16-byte aligned");
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int64_t n_total64 = static_cast<int64_t>(nb) * 8 * ncols;
    if (n_total64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("native_q8_1_interleave: total elements overflow int");
    const int n_total = static_cast<int>(n_total64);
    native_q8_1_interleave_kernel<<<static_cast<unsigned>((n_total64 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), nb, n_total, cp);
    launch_check();
}

namespace {
// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has an opt-in table (kIlRows_89, below; STRATA_MMVQ_IL_89=1).  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_<cc>[]` and add {<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: STRATA_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean) and re-verified on a
// V100-SXM2-16GB (200W/1020MHz, two runs agree; Q3_K added), the same 3% rule. Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 4, 2}, {0, 2, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q3_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
// RTX 30-series (sm_86), 143-dense: read off mmvq_il_parity --bench --emit-table on an RTX A4000 with the engine's real
// shapes (the output projections have 6144 inputs, not 4096), per cell the rows count whose worst measured shape is under
// 0.97 of native_mmvq's time. The four older rows are the shared table's; Q3_K (the Q2_0 pack's main dense type) is new.
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
};
// RTX PRO 5000 Blackwell (sm_120), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 0, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 0, 2, 1, 1}, {0, 0, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
};
// Ada (sm_89): the cells where two cards agree.  mmvq_il_parity --bench --emit-table was run on an RTX 4070 (46 SMs,
// #3453) and on an RTX 4080 (48 SMs, same issue); a cell is kept only where both runs give the same rows count, else 0
// (the plain kernel), so a card that disagrees never gets a split it did not measure.  The 5-8 column table of that
// issue is not taken: the 4080 reproduced the 2-4 column table byte for byte in four runs, and the 5-8 column table
// changed in 10-14 of 20 entries between runs.  Bitwise equal to native_mmvq, so the table is only speed.
// mmvq_il_parity's check_tables rebuilds the table from the two source runs and compares.
constexpr IlRows kIlRows_89[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 0}, {0, 0, 1, 0, 0}}},   // Q5_K
    {14, {{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 1}}},   // Q6_K
    {11, {{0, 0, 1, 0, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q3_K
};
// sm_80: read off mmvq_il_parity --bench --emit-table on a CMP 170HX (GA100, 70 SMs, HBM2e 1.5 TB/s), the same 3% rule;
// bitwise equal to native_mmvq (the tool checks every case).
constexpr IlRows kIlRows_80[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 4, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q4_K
    {13, {{0, 0, 2, 2, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 4, 2, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// sm_80 P1/P2: the hoisted-load / exact-integer kernel variant and its rows a warp per cell, pf << 4 | rows
// (0x32 = variant 3 at 2 rows a warp; 0 = today's kernel with kIlRows_80), read off mmvq_il_parity --bench --emit-table
// --pf 0,3,4 on the CMP 170HX with the same 3% rule against native_mmvq; STRATA_MMVQ_IL_PF=1 takes it.  Every variant is
// bitwise native_mmvq (the tool checks every case, T 1-8, rows 1/2/4, each variant).
struct IlPf { int type; uint8_t v[3][5]; };
struct IlPf58 { int type; uint8_t v[4][5]; };
// Only Q6_K: the same variants are bitwise and measured for Q4_K / Q5_K / IQ4_XS too, but there they tie today's kernel
// within the run-to-run noise (their emitted cells flip between 0 and a variant), so those types keep kIlRows_80.
constexpr IlPf kIlPf_80[] = {
    {14, {{0x31, 0x42, 0x32, 0x42, 0x42}, {0x31, 0x41, 0x32, 0x32, 0x41}, {0x31, 0x41, 0x32, 0x32, 0x32}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_80[] = {   // (rows 4 runs as 2 at 5+ columns, so the emitted 0x34 cells are written 0x32)
    {14, {{0x31, 0x42, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x32, 0x02}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
};
// Volta (sm_70): V100-SXM2-16GB (200W/1020MHz), mmvq_il_parity --bench --emit-table --pf 0,3,4; cells take pf3/pf4 where
// it beats both native_mmvq and pf0, else pf0 (0x02). Opt-in via STRATA_MMVQ_IL_PF=1 (+ STRATA_SM70_TABLE=1).
constexpr IlPf kIlPf_70[] = {
    {14, {{0x31, 0x32, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x41, 0x41, 0x41}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_70[] = {
    {14, {{0x31, 0x32, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x31, 0x31, 0x31, 0x02, 0x02}}},   // Q6_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// RDNA3 (gfx1101): ported from ggml-org/llama.cpp PR #34732 (commit 10e2aca0: "HIP: use 2 rows per block in MMVQ
// for RDNA at 2-8 columns"). Opt-in via STRATA_HIP_MMVQ_IL_RDNA3=1 (default OFF); bitwise equal to native_mmvq.
constexpr int kIlCcRdna3 = 1101;
constexpr IlRows kIlRows_rdna3[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q3_K
};
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  STRATA_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {{0, 4, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 4, 1, 1}, {1, 4, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 2, 4, 4}}},   // Q4_K
    {13, {{0, 0, 4, 2, 2}, {0, 4, 2, 2, 2}, {0, 4, 4, 2, 4}, {0, 2, 4, 4, 2}}},   // Q5_K
    {14, {{0, 0, 4, 2, 4}, {0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 0, 4, 2, 4}}},   // Q6_K
    {11, {{0, 0, 4, 2, 4}, {0, 0, 4, 1, 4}, {0, 0, 1, 1, 1}, {1, 1, 1, 1, 1}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree; rows 4 runs as 2 at 5+ cols)
    {23, {{0, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 1, 1}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 1, 1, 1}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_rdna3[] = {   // RDNA3 (gfx1101): 2 rows per block at 5-8 columns (PR #34732)
    {23, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q3_K
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr Il58Arch kIl58Arch[] = {
    {70, kIlRows58_70, sizeof(kIlRows58_70) / sizeof(IlRows58)},
    {80, kIlRows58_80, sizeof(kIlRows58_80) / sizeof(IlRows58)},
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // a 12.0 card with 80+ SMs (il_cc)
    {kIlCcRdna3, kIlRows58_rdna3, sizeof(kIlRows58_rdna3) / sizeof(IlRows58)},   // RDNA3 opt-in (STRATA_HIP_MMVQ_IL_RDNA3=1)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels (STRATA_MMVQ_IL_T1=0 turns this off).
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
};
// Ada (sm_89): the RTX 4070 and the RTX 4080 runs gave the same one-column row (only Q3_K takes the interleaved kernel)
constexpr Il1Rows kIl1Rows_89[] = {
    {11, {0, 0, 1, 1, 1}},   // Q3_K
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {0, 0, 1, 4, 1}},   // IQ4_XS
    {12, {0, 0, 2, 2, 2}},   // Q4_K
    {13, {0, 0, 0, 4, 1}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree)
    {23, {1, 0, 4, 1, 1}},   // IQ4_XS
    {12, {0, 0, 4, 2, 2}},   // Q4_K
    {13, {0, 0, 4, 4, 4}},   // Q5_K
    {11, {0, 2, 2, 2, 2}},   // Q3_K
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {70, kIl1Rows_70, sizeof(kIl1Rows_70) / sizeof(Il1Rows)},
    {80, kIl1Rows_80, sizeof(kIl1Rows_80) / sizeof(Il1Rows)},
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
    {89, kIl1Rows_89, sizeof(kIl1Rows_89) / sizeof(Il1Rows)},   // Ada: the RTX 4070 and 4080 agree
};
bool il_env_on(const char* name) {
    return mmvq_env_flag(name, true);
}
bool il_t1_on() { return il_env_on("STRATA_MMVQ_IL_T1"); }
bool il_q3k_on() { return il_env_on("STRATA_MMVQ_IL_Q3K"); }
// #3453: sm_89's own tables (kIlRows_89 / kIl1Rows_89) are ON by default on compute capability 8.9 only.
// STRATA_MMVQ_IL_89=0 gives an Ada card the shared table (no one-column row), and so does STRATA_DEFAULTS=026;
// STRATA_MMVQ_IL_89=1 wins over that master switch (sm120_series.hpp mmvq_il_89_resolve). Read dynamically.
bool il_89_opt_in() {
    return strata::mmvq_il_89_resolve(std::getenv("STRATA_MMVQ_IL_89"), false, 89, strata::qwen_defaults_026());
}
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {80, kIlRows_80, sizeof(kIlRows_80) / sizeof(IlRows)},   // sm_80: measured on a CMP 170HX
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // 143-dense: RTX A4000 with the real shapes (Q3_K added)
    {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)},   // Ada: the cells where an RTX 4070 and an RTX 4080 agree
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  Only 12.0 cards with 80+ SMs (il_cc's 1201) take it: the shared table
    // was measured on an RTX 5070 (48 SMs) and stays that card's
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
    {kIlCcRdna3, kIlRows_rdna3, sizeof(kIlRows_rdna3) / sizeof(IlRows)},   // RDNA3 opt-in (STRATA_HIP_MMVQ_IL_RDNA3=1)
};
// STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 1-4, r* = rows a warp 0/1/2/4 for the five n_out classes). Read dynamically (fast-path when unset).
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
bool il_env_row_lookup(int type, int ncols, int cls, int& rows_out) {
    const char* e = std::getenv("STRATA_MMVQ_IL_ROWS");
    if (!e || !e[0]) return false;
    std::string str(e);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t end = str.find(';', pos);
        if (end == std::string::npos) end = str.size();
        int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
        if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                        &r[4], &used) >= 7 && n >= 1 && n <= 4) {
            bool ok = true;
            for (int i = 0; i < 5; ++i) ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4);
            if (ok && t == type && n == ncols) {
                rows_out = r[cls];
                return true;
            }
        }
        pos = end + 1;
    }
    return false;
}
}  // namespace
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
int native_mmvq_il_rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table
        const bool wide = il_env_on("STRATA_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc)
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
        return 0;
    }
    int env_rows = 0;
    if (il_env_row_lookup(type, ncols, cls, env_rows)) return env_rows;
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); STRATA_MMVQ_IL_T1=0 turns it off
        if (!il_t1_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc && (cc != 89 || il_89_opt_in()))
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // STRATA_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    const bool own120 = il_env_on("STRATA_MMVQ_IL_120");   // 147-verify: =0 gives a big 12.0 card the shared table again
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr && (cc != 1201 || own120) && (cc != 89 || il_89_opt_in())) { t = a.t; n = a.n; }
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}
namespace {
#if defined(__HIPCC__)
// Dynamic opt-in toggle for HIP Wave32 native_mmvq_il (default OFF when unset or 0; enabled when STRATA_HIP_MMVQ_IL=1).
bool hip_mmvq_il_enabled() {
    const char* v = std::getenv("STRATA_HIP_MMVQ_IL");
    if (!v || v[0] == '\0' || mmvq_env_disabled(v)) return false;
    return mmvq_env_enabled(v) || mmvq_parse_env_int(v, 0) != 0;
}
// Dynamic opt-in toggle for RDNA3 (gfx1101) 2-rows-per-block table at 2-8 columns (default OFF).
bool hip_mmvq_il_rdna3_enabled() {
    const char* v = std::getenv("STRATA_HIP_MMVQ_IL_RDNA3");
    return v && v[0] == '1' && v[1] == '\0';
}
#else
// Thread-safe immutable hardware attribute cache (major, minor, sms); dynamic STRATA_* env vars are evaluated live.
struct IlHwInfo {
    int major = 0;
    int minor = 0;
    int sms = 0;
    bool valid = false;
};
IlHwInfo il_hw_info() {
    static std::atomic<int> state[16]{};  // 0 = uninit, 1 = initializing, 2 = ready
    static IlHwInfo info[16]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
    for (;;) {
        int s = state[dev].load(std::memory_order_acquire);
        if (s == 2) return info[dev];
        if (s == 0 && state[dev].compare_exchange_strong(s, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            int maj = 0, mnr = 0, sms = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                state[dev].store(0, std::memory_order_release);
                return {};
            }
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                sms = 0;
            }
            info[dev] = IlHwInfo{maj, mnr, sms, true};
            state[dev].store(2, std::memory_order_release);
            return info[dev];
        }
    }
}
#endif
int il_cc() {
#if defined(__HIPCC__)
    if (hip_mmvq_il_rdna3_enabled()) return kIlCcRdna3;
    return hip_mmvq_il_enabled() ? 80 : 0;
#else
    const IlHwInfo hw = il_hw_info();
    if (!hw.valid) return 0;
    int cc = hw.major * 10 + hw.minor;
    // 147-verify: a 12.0 card with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) answers 1201, its own table's key;
    // a smaller one (RTX 5070: 48 SMs) keeps 120 and the shared table it was measured into
    if (cc == 120 && hw.sms >= 80) cc = 1201;
    // STRATA_MMVQ_IL_SM80=0: an sm_80 card takes the shared table as before kIlRows_80 (A/B)
    if (cc == 80 && !strata::sm80_default_on(std::getenv("STRATA_MMVQ_IL_SM80"), strata::qwen_defaults_026())) cc = 81;
    return cc;
#endif
}
int il_rows(int type, int ncols, int n_out) { return native_mmvq_il_rows_for(il_cc(), type, ncols, n_out); }
int il_pf_table(int type, int ncols, int n_out) {
    const int cc = il_cc();
    if ((cc != 80 && cc != 70) || ncols < 2 || ncols > 8) return 0;   // CMP 170HX (sm_80) and V100 (sm_70)
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        const IlPf* tbl = cc == 70 ? kIlPf_70 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 2][cls];
    } else {
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 5][cls];
    }
    return 0;
}
std::atomic<int> g_tune_rows{0};   // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table)
}  // namespace
void native_mmvq_il_tune(int rows) { g_tune_rows.store(rows, std::memory_order_relaxed); }
void native_mmvq_il_pf(int pf) { g_il_pf.store(pf, std::memory_order_relaxed); }

namespace {
#if !defined(__HIPCC__)
// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing keeps native_mmvq's kernels unless STRATA_SM75_PERF=1 (kIlRows_75)
// Volta (PR 1401): opt-in with STRATA_SM70_TABLE=1 until the author confirms on a V100 with the final code
bool sm70_opt_in() { return mmvq_env_flag("STRATA_SM70_TABLE", false); }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  STRATA_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// STRATA_SM75_IL=0 / 1 forces the table off / on; unset it follows STRATA_SM75_PERF=1 (Turing only)
bool sm75_il_on(int major, int minor) { return strata::sm75_switch("STRATA_SM75_IL", major, minor); }
bool sm60_table_on() { return mmvq_env_flag("STRATA_SM60_TABLE", true); }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  STRATA_SM61_TABLE=0 keeps native_mmvq's kernels.
bool sm61_table_on() { return mmvq_env_flag("STRATA_SM61_TABLE", true); }
#endif
bool il_arch_ok() {
#if defined(__HIPCC__)
    if (!hip_mmvq_il_enabled() && !hip_mmvq_il_rdna3_enabled()) return false;
    static std::atomic<int> ok[16]{};   // 0 = uninit, 1 = wave32, -1 = not wave32
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        v = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.warpSize == 32) ? 1 : -1;
        if (v < 0) (void) cudaGetLastError();
        ok[dev].store(v, std::memory_order_release);
    }
    return v > 0;
#else
    const IlHwInfo hw = il_hw_info();
    if (!hw.valid) return false;
    const int major = hw.major, minor = hw.minor;
    return major >= 8 || (major == 7 && minor == 0 && sm70_opt_in()) ||
           (major == 7 && minor == 5 && sm75_il_on(major, minor)) ||
           (major == 6 && minor == 0 && sm60_table_on()) ||
           (major == 6 && minor == 1 && sm61_table_on());
#endif
}
}  // namespace

bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8 || !g_multi_exact || !il_arch_ok()) return false;
    // When coalesced INT8 Tensor Core dense GEMM covers this shape (T >= min_t, n_out >= 1024), decline native_mmvq_il
    // so callers skip the redundant q8_1_interleave launch and dispatch straight into dense_i8_tc_mmvq via native_mmvq.
    if (g_tune_rows == 0 && n_out >= 1024 && ncols >= dense_i8_tc_min_t() &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled()) {
        return false;
    }
    const int tr = g_tune_rows.load(std::memory_order_relaxed);
    return (tr ? tr : il_rows(ggml_type, ncols, n_out)) != 0 &&
           (ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 11);
}

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
    if (!native_mmvq_il_supported(ggml_type, ncols, n_out) || has_swift_q6_rows(weights, ggml_type)) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const int tr = g_tune_rows.load(std::memory_order_relaxed);
    const int r = tr ? tr : il_rows(ggml_type, ncols, n_out);
    strata::dispatch::kernel(strata::dispatch::kDense, 10 + r, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the interleaved MMVQ, r rows a warp
    validate_shape(n_in, ncols, QK);
    validate_pointer(weights);
    if (ncols == 1) x_il = x_q8_1;   // one column: the plain blocks, no interleaved copy
    validate_pointer(x_il);
    if (ncols >= 2) {
        const std::uintptr_t il_align = (ncols == 2) ? 7u : 15u;
        if ((reinterpret_cast<std::uintptr_t>(x_il) & il_align) != 0u)
            throw std::invalid_argument("native_mmvq_il: x_il must be 8/16-byte aligned");
    }
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
    case 23: launch_il_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 12: launch_il_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 13: launch_il_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 14: launch_il_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 11: launch_il_rows<IlQ3K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    }
    launch_check();
}

#else  // STRATA_HIP_GFX906: no interleaved path, forward directly to native_mmvq
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
void native_mmvq_il_pf(int) {}
#endif  // !STRATA_HIP_GFX906

