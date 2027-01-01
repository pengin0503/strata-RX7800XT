// Included in the GPU sampler and the hardware-free differential test.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__) || defined(__CUDA__)
#define STRATA_PENALTY_FN __device__ __forceinline__
#define STRATA_PENALTY_ISFINITE(x) isfinite(x)
STRATA_PENALTY_FN int penalty_bits(float x) { return __float_as_int(x); }
#else
#define STRATA_PENALTY_FN inline
#define STRATA_PENALTY_ISFINITE(x) std::isfinite(x)
STRATA_PENALTY_FN int penalty_bits(float x) {
    int bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}
#endif

STRATA_PENALTY_FN int history_count(const int* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

STRATA_PENALTY_FN float apply_penalties(float logit, int count, const SamplerParams& p) {
    // Wave s11p33: guard non-finite logits and repeat <= 0 (prevents -Inf*0=NaN and negative-logit boost).
    if (count <= 0 || !STRATA_PENALTY_ISFINITE(logit)) return logit;
    if (STRATA_PENALTY_ISFINITE(p.penalty_repeat) && p.penalty_repeat > 0.0f) {
        logit = (logit <= 0.0f) ? (logit * p.penalty_repeat) : (logit / p.penalty_repeat);
    }
    const float freq = STRATA_PENALTY_ISFINITE(p.penalty_freq) ? p.penalty_freq : 0.0f;
    const float pres = STRATA_PENALTY_ISFINITE(p.penalty_present) ? p.penalty_present : 0.0f;
    logit -= (float) count * freq + pres;
    return logit;
}

// Only for exact bitmap hits. A repeated ID receives the repeat and presence
// penalties once, regardless of count. Only frequency needs multiplicity.
// Check both signed zeros by bits so even a subnormal keeps the original scan.
STRATA_PENALTY_FN int known_hit_count(const int* hrow, int hlen, int v, float frequency) {
    if ((penalty_bits(frequency) & 0x7fffffff) == 0) return 1;
    return history_count(hrow, hlen, v);
}

STRATA_PENALTY_FN int bitmap_hit_count(bool use_bits, const unsigned int* penal_bits,
                                                const int* hrow, int hlen, int v, float frequency) {
    if (!use_bits || !(penal_bits[v >> 5] & (1u << (v & 31)))) return 0;
    return known_hit_count(hrow, hlen, v, frequency);
}

// A folded bitmap is a negative filter only: collisions must go back to
// the actual ID history even for repeat/presence-only sampling.
inline constexpr unsigned kFoldedPenaltyWords = 1024;
STRATA_PENALTY_FN unsigned folded_penalty_word(unsigned v) {
    return (v >> 5) & (kFoldedPenaltyWords - 1);
}
STRATA_PENALTY_FN int folded_hit_count(const unsigned* bits, const int* hrow, int hlen, int v, float freq) {
    if (!(bits[folded_penalty_word(unsigned(v))] & (1u << (v & 31)))) return 0;
    if ((penalty_bits(freq) & 0x7fffffff) != 0) return history_count(hrow, hlen, v);
    for (int i = 0; i < hlen; ++i) if (hrow[i] == v) return 1;
    return 0;
}

#undef STRATA_PENALTY_FN
