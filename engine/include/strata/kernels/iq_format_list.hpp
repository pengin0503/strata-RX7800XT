#pragma once
// (wire, packed C++ struct, FP32/FP16 dequant implementation,
// grouped gate/up, grouped down, MMVQ, general dequant).  Q6 is gated by
// STRATA_Q6K_EXPERTS; all rows have embedding dequant support.
#define STRATA_IQ_FORMATS(M, X) \
    M(X, 16, block_iq2_xxs, dq_iq2_xxs, 1, 1, 1, 1) \
    M(X, 17, block_iq2_xs, dq_iq2_xs, 1, 1, 1, 1) \
    M(X, 18, block_iq3_xxs, dq_iq3_xxs, 1, 1, 1, 1) \
    M(X, 20, block_iq4_nl, dq_iq4_nl, 1, 1, 1, 1) \
    M(X, 21, block_iq3_s, dq_iq3_s, 1, 1, 1, 1) \
    M(X, 22, block_iq2_s, dq_iq2_s, 1, 1, 1, 1) \
    M(X, 29, block_iq1_m, dq_iq1_m, 1, 0, 1, 1) \
    M(X, 23, block_iq4_xs, dq_iq4_xs, 1, 1, 1, 1) \
    M(X, 10, block_q2_K, dq_q2_k, 1, 1, 1, 1) \
    M(X, 11, block_q3_K, dq_q3_k, 1, 1, 1, 1) \
    M(X, 42, block_q2_0, dq_q2_0, 1, 1, 1, 1) \
    M(X, 12, block_q4_K, dq_q4_k, 1, 1, 1, 1) \
    M(X, 13, block_q5_K, dq_q5_k, 1, 1, 1, 1) \
    M(X, 14, block_q6_K, dq_q6_k, Q6, Q6, 0, Q6) \
    M(X, 7, block_q5_1, dq_q5_1, 0, 1, 1, 1) \
    M(X, 6, block_q5_0, dq_q5_0, 1, 1, 1, 1) \
    M(X, 2, block_q4_0, dq_q4_0, 1, 1, 1, 1) \
    M(X, 3, block_q4_1, dq_q4_1, 1, 1, 1, 1) \
    M(X, 40, block_nvfp4, dq_nvfp4, 1, 1, 1, 1) \
    M(X, 8, block_q8_0, dq_q8_0, 1, 1, 1, 1) \
    M(X, 30, uint16_t, dq_bf16, 0, 0, 0, 0) \
    M(X, 144, block_tq2_t, dq_tq<144>, 1, 1, 1, 1) \
    M(X, 145, block_tqk6, dq_tq<145>, 1, 0, 1, 1) \
    M(X, 146, block_tqk7, dq_tq<146>, 0, 1, 1, 1) \
    M(X, 147, block_tqp5, dq_tqp<147>, 1, 1, 1, 1) \
    M(X, 148, block_tqp6, dq_tqp<148>, 1, 1, 1, 1) \
    M(X, 149, block_tqp7, dq_tqp<149>, 1, 1, 1, 1)
#define STRATA_IQ_SELECT_0(X, T)
#define STRATA_IQ_SELECT_1(X, T) X(T)
#ifdef STRATA_Q6K_EXPERTS
#define STRATA_IQ_SELECT_Q6(X, T) X(T)
#define STRATA_IQ_Q6_FLAG true
#else
#define STRATA_IQ_SELECT_Q6(X, T)
#define STRATA_IQ_Q6_FLAG false
#endif
#define STRATA_IQ_GU(X,T,B,F,G,D,V,Q) STRATA_IQ_SELECT_##G(X,T)
#define STRATA_IQ_DOWN(X,T,B,F,G,D,V,Q) STRATA_IQ_SELECT_##D(X,T)
#define STRATA_IQ_MMVQ(X,T,B,F,G,D,V,Q) STRATA_IQ_SELECT_##V(X,T)
#define STRATA_GU_FMTS(X) STRATA_IQ_FORMATS(STRATA_IQ_GU, X)
#define STRATA_D_FMTS(X) STRATA_IQ_FORMATS(STRATA_IQ_DOWN, X)
#define STRATA_MMVQ_FMTS(X) STRATA_IQ_FORMATS(STRATA_IQ_MMVQ, X)
