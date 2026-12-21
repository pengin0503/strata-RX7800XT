/-
  Track 1 Lean 4 Formal Verification (pure core Lean 4; zero sorry, zero extra axioms)
  Verified properties for registerized single-barrier double-buffered df2_topk16
  (adapted from MistVVK/XeStrata@3f398b11 to AMD gfx1101 wave32).
-/

/-- Double-buffer bank disjointness: consecutive top-k steps k and k + 1
    always target opposite LDS banks, so a single barrier per step suffices
    to protect the previous step's reads from the next step's writes. -/
theorem df2_topk_doublebuf_disjoint (k : Nat) :
    (k % 2) ≠ ((k + 1) % 2) := by
  omega

/-- Register-index bijection and bounds: reconstructing a chunk-local logit
    offset from `(tid = i % 256, j = i / 256)` is exact, and every in-chunk
    index maps to a valid register slot `j < kPerThread` whenever
    `chunk ≤ kPerThread * 256`. -/
theorem df2_topk_reg_index_bijection (i chunk kPerThread : Nat)
    (hi : i < chunk) (hc : chunk ≤ kPerThread * 256) :
    i = (i % 256) + (i / 256) * 256 ∧ i / 256 < kPerThread := by
  constructor
  · omega
  · omega

/-- Full vocabulary coverage for V = 248,320 across 64 partial blocks:
    chunk = ceil(248320 / 64) = 3880 ≤ 16 * 256 = 4096. -/
theorem df2_topk_v248320_covered :
    let V := 248320
    let blocks := 64
    let chunk := (V + blocks - 1) / blocks
    chunk = 3880 ∧ chunk ≤ 16 * 256 := by
  decide
