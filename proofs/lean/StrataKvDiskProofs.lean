-- Track 8 (s11p31): PR #2705 --kv-disk Port for RX 7800 XT
-- Core mathematical and safety invariants for disk-backed QSA KV cache.
-- Pure Lean 4 core (no Mathlib, 0 sorry, 0 warnings).

namespace StrataKvDiskProofs

/-! ## 1. Page Geometry & Alignment -/

/-- Number of tokens packed per KV-disk page/block. -/
def kKvDiskTokensPerBlock : Nat := 4

/-- Number of tensors stored per token (K and V). -/
def kKvDiskKvPlanes : Nat := 2

/-- Head/row width in elements per plane per token. -/
def kKvDiskHeadDim : Nat := 256

/-- Element width in bytes (FP16 / BF16 / quantized payload unit). -/
def kKvDiskElemBytes : Nat := 2

/-- Exact byte size of one KV-disk page: 4 * 2 * 256 * 2 = 4096 bytes. -/
def kKvDiskPageBytes : Nat :=
  kKvDiskTokensPerBlock * kKvDiskKvPlanes * kKvDiskHeadDim * kKvDiskElemBytes

/-- Number of blocks retained in the circular host-pinned ring per layer. -/
def kKvDiskRingBlocks : Nat := 512

/-- Number of QSA attention layers modeled for RX 7800 XT host RAM bounds. -/
def kQsaLayers : Nat := 10

/-- Decode flush batching threshold in blocks. -/
def kKvDiskFlushBatch : Nat := 64

/-- Conservative per-block scale overhead in bytes (4 tokens * 2 K/V * 4 bytes FP32). -/
def kKvDiskScaleBytesPerBlock : Nat := 32

/-- 1 GiB in bytes (1024 * 1024 * 1024). -/
def kGiB : Nat := 1024 * 1024 * 1024

/-- Theorem 1: Page geometry evaluates to exactly 4096 bytes. -/
theorem page_bytes_eq_4096 : kKvDiskPageBytes = 4096 := by
  decide

/-- Theorem 2: Page size is strictly positive. -/
theorem page_bytes_pos : 0 < kKvDiskPageBytes := by
  decide

/-- Theorem 3: A single page is 4 KiB-aligned (`4096 % 4096 = 0`). -/
theorem page_bytes_aligned_4k : kKvDiskPageBytes % 4096 = 0 := by
  decide

/-- Theorem 4: Any contiguous span of `n` blocks is 4 KiB-aligned. -/
theorem multi_block_offset_aligned (n : Nat) :
    (n * kKvDiskPageBytes) % 4096 = 0 := by
  rw [page_bytes_eq_4096]
  omega

/-- Theorem 5: Block-to-byte offset mapping is strictly monotone. -/
theorem block_offset_strict_mono {b1 b2 : Nat} (h : b1 < b2) :
    b1 * kKvDiskPageBytes < b2 * kKvDiskPageBytes := by
  rw [page_bytes_eq_4096]
  omega

/-! ## 2. Circular Ring Wrap Safety (`blk % 512`) -/

/-- Ring slot index for logical block `blk`. -/
def ringSlot (blk : Nat) : Nat :=
  blk % kKvDiskRingBlocks

/-- Theorem 6: Every logical block maps into `[0, 512)`. -/
theorem ring_slot_in_bounds (blk : Nat) :
    ringSlot blk < kKvDiskRingBlocks := by
  unfold ringSlot kKvDiskRingBlocks
  omega

/-- Theorem 7: Adding a full ring period wraps to the exact same slot. -/
theorem ring_slot_periodic (blk : Nat) :
    ringSlot (blk + kKvDiskRingBlocks) = ringSlot blk := by
  unfold ringSlot kKvDiskRingBlocks
  omega

/-- Theorem 8: Distinct blocks within the unflushed window `[flushed, flushed + 512)`
    never alias to the same circular ring slot. -/
theorem ring_wrap_injective
    {flushed b1 b2 : Nat}
    (h1_lo : flushed ≤ b1) (h1_hi : b1 < flushed + kKvDiskRingBlocks)
    (h2_lo : flushed ≤ b2) (h2_hi : b2 < flushed + kKvDiskRingBlocks)
    (heq : ringSlot b1 = ringSlot b2) :
    b1 = b2 := by
  unfold ringSlot kKvDiskRingBlocks at heq
  unfold kKvDiskRingBlocks at h1_hi h2_hi
  omega

/-- Theorem 9: Contrapositive form — distinct unflushed blocks occupy distinct ring slots. -/
theorem ring_wrap_distinct_slots
    {flushed b1 b2 : Nat}
    (h1_lo : flushed ≤ b1) (h1_hi : b1 < flushed + kKvDiskRingBlocks)
    (h2_lo : flushed ≤ b2) (h2_hi : b2 < flushed + kKvDiskRingBlocks)
    (hne : b1 ≠ b2) :
    ringSlot b1 ≠ ringSlot b2 := by
  intro heq
  exact hne (ring_wrap_injective h1_lo h1_hi h2_lo h2_hi heq)

/-- Theorem 10: One layer's pinned host ring occupies exactly 2 MiB (2,097,152 bytes). -/
theorem ring_bytes_per_layer_2mib :
    kKvDiskRingBlocks * kKvDiskPageBytes = 2097152 := by
  decide

/-! ## 3. Multi-Layer Backing File Offset Injectivity -/

/-- Byte offset within the multi-layer KV backing file for layer `l` and block `b`. -/
def fileOffset (maxBlocks l b : Nat) : Nat :=
  (l * maxBlocks + b) * kKvDiskPageBytes

/-- Theorem 11: Every backing-file offset is 4 KiB-aligned. -/
theorem file_offset_aligned (maxBlocks l b : Nat) :
    fileOffset maxBlocks l b % 4096 = 0 := by
  unfold fileOffset
  exact multi_block_offset_aligned (l * maxBlocks + b)

/-- Theorem 12: Helper — flattening `(l, b)` into `l * maxBlocks + b` is injective
    when `b < maxBlocks`. -/
theorem linear_index_injective
    {maxBlocks l1 b1 l2 b2 : Nat}
    (hb1 : b1 < maxBlocks) (hb2 : b2 < maxBlocks)
    (heq : l1 * maxBlocks + b1 = l2 * maxBlocks + b2) :
    l1 = l2 ∧ b1 = b2 := by
  have hmax : 0 < maxBlocks := Nat.lt_of_le_of_lt (Nat.zero_le b1) hb1
  have hl1 : (l1 * maxBlocks + b1) / maxBlocks = l1 := by
    rw [Nat.mul_comm, Nat.mul_add_div hmax, Nat.div_eq_of_lt hb1, Nat.add_zero]
  have hl2 : (l2 * maxBlocks + b2) / maxBlocks = l2 := by
    rw [Nat.mul_comm, Nat.mul_add_div hmax, Nat.div_eq_of_lt hb2, Nat.add_zero]
  have hl : l1 = l2 := by
    rw [← hl1, heq, hl2]
  have hb : b1 = b2 := by
    subst hl
    exact Nat.add_left_cancel heq
  exact ⟨hl, hb⟩

/-- Theorem 13: Backing-file offset is strictly injective across `(layer, block)`
    for `b < maxBlocks`, so neither blocks nor layers ever alias on disk. -/
theorem file_offset_injective
    {maxBlocks l1 b1 l2 b2 : Nat}
    (hb1 : b1 < maxBlocks) (hb2 : b2 < maxBlocks)
    (heq : fileOffset maxBlocks l1 b1 = fileOffset maxBlocks l2 b2) :
    l1 = l2 ∧ b1 = b2 := by
  unfold fileOffset at heq
  have hlin : l1 * maxBlocks + b1 = l2 * maxBlocks + b2 :=
    Nat.eq_of_mul_eq_mul_right page_bytes_pos heq
  exact linear_index_injective hb1 hb2 hlin

/-- Theorem 14: Distinct layers never share a backing-file offset. -/
theorem distinct_layers_never_alias
    {maxBlocks l1 b1 l2 b2 : Nat}
    (hb1 : b1 < maxBlocks) (hb2 : b2 < maxBlocks)
    (hne : l1 ≠ l2) :
    fileOffset maxBlocks l1 b1 ≠ fileOffset maxBlocks l2 b2 := by
  intro heq
  exact hne (file_offset_injective hb1 hb2 heq).1

/-- Theorem 15: Layer offsets are strictly ordered by layer index. -/
theorem file_offset_layer_strict_mono
    {maxBlocks l1 b1 l2 b2 : Nat}
    (hl : l1 < l2) (hb1 : b1 < maxBlocks) :
    fileOffset maxBlocks l1 b1 < fileOffset maxBlocks l2 b2 := by
  unfold fileOffset
  have hlin : l1 * maxBlocks + b1 < l2 * maxBlocks + b2 := by
    have hstep : l1 * maxBlocks + b1 < (l1 + 1) * maxBlocks := by
      rw [Nat.add_mul, Nat.one_mul]
      exact Nat.add_lt_add_left hb1 (l1 * maxBlocks)
    have hle : (l1 + 1) * maxBlocks ≤ l2 * maxBlocks :=
      Nat.mul_le_mul_right maxBlocks hl
    exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le hstep hle) (Nat.le_add_right _ _)
  exact block_offset_strict_mono hlin

/-- Theorem 16: Every valid `(l, b)` page lies completely within the allocated backing file. -/
theorem file_offset_within_total
    {numLayers maxBlocks l b : Nat}
    (hl : l < numLayers) (hb : b < maxBlocks) :
    fileOffset maxBlocks l b + kKvDiskPageBytes ≤ numLayers * maxBlocks * kKvDiskPageBytes := by
  unfold fileOffset
  have hlin : l * maxBlocks + b + 1 ≤ numLayers * maxBlocks := by
    have hstep : l * maxBlocks + b + 1 ≤ (l + 1) * maxBlocks := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have hle : (l + 1) * maxBlocks ≤ numLayers * maxBlocks :=
      Nat.mul_le_mul_right maxBlocks hl
    exact Nat.le_trans hstep hle
  calc
    (l * maxBlocks + b) * kKvDiskPageBytes + kKvDiskPageBytes
      = (l * maxBlocks + b + 1) * kKvDiskPageBytes := by
          simp only [Nat.add_mul, Nat.one_mul]
    _ ≤ numLayers * maxBlocks * kKvDiskPageBytes :=
          Nat.mul_le_mul_right kKvDiskPageBytes hlin

/-! ## 4. Miss Partitioning Completeness & Disjointness -/

inductive MissSource where
  | disk
  | hostRing
deriving DecidableEq, Repr

/-- Partition a missed block `b` relative to watermark `flushed`. -/
def classifyMiss (flushed b : Nat) : MissSource :=
  if b < flushed then MissSource.disk else MissSource.hostRing

/-- Theorem 17: Exhaustive — every missed block satisfies either `b < flushed` (disk)
    or `flushed ≤ b` (host ring). -/
theorem miss_partition_exhaustive (flushed b : Nat) :
    b < flushed ∨ flushed ≤ b := by
  omega

/-- Theorem 18: Disjoint — no block is simultaneously classified as disk and host ring. -/
theorem miss_partition_disjoint (flushed b : Nat) :
    ¬ (b < flushed ∧ flushed ≤ b) := by
  omega

/-- Theorem 19: `classifyMiss` returns `disk` iff `b < flushed`, and `hostRing` iff `flushed ≤ b`. -/
theorem classify_miss_iff (flushed b : Nat) :
    (classifyMiss flushed b = MissSource.disk ↔ b < flushed) ∧
    (classifyMiss flushed b = MissSource.hostRing ↔ flushed ≤ b) := by
  unfold classifyMiss
  by_cases h : b < flushed
  · simp [h, Nat.not_le_of_gt h]
  · simp [h, Nat.le_of_not_lt h]

/-- Theorem 20: Any committed block routed to the host ring lies inside the safe ring window
    whenever `committed - flushed < 512`. -/
theorem host_ring_miss_in_window
    {flushed committed b : Nat}
    (hmiss : flushed ≤ b)
    (hcomm : b < committed)
    (hwin : committed - flushed < kKvDiskRingBlocks) :
    flushed ≤ b ∧ b < flushed + kKvDiskRingBlocks := by
  unfold kKvDiskRingBlocks at hwin ⊢
  omega

/-! ## 5. Decode Flush Batching Bound -/

structure FlushState where
  flushed : Nat
  committed : Nat
deriving DecidableEq, Repr

/-- Invariant: committed watermark never precedes flushed, and unflushed span is `< 64`. -/
def flushWf (s : FlushState) : Prop :=
  s.flushed ≤ s.committed ∧ s.committed - s.flushed < kKvDiskFlushBatch

/-- Flush pending blocks once `committed - flushed >= 64`. -/
def maybeFlush (s : FlushState) : FlushState :=
  if s.committed - s.flushed ≥ kKvDiskFlushBatch then
    { flushed := s.committed, committed := s.committed }
  else
    s

/-- Commit one new decoded block and apply the batching flush rule. -/
def commitOneAndFlush (s : FlushState) : FlushState :=
  maybeFlush { flushed := s.flushed, committed := s.committed + 1 }

/-- Theorem 21: `commitOneAndFlush` preserves the strict `< 64` unflushed invariant. -/
theorem commit_one_preserves_flush_wf (s : FlushState) (hwf : flushWf s) :
    flushWf (commitOneAndFlush s) := by
  unfold flushWf kKvDiskFlushBatch at hwf ⊢
  unfold commitOneAndFlush maybeFlush kKvDiskFlushBatch
  by_cases h : s.committed + 1 - s.flushed ≥ 64
  · simp [h]
  · simp [h]
    omega

/-- Theorem 22: Any state satisfying the batching bound `committed - flushed < 64`
    has a strict safety margin below the 512-block circular ring capacity. -/
theorem flush_bound_implies_ring_safe (s : FlushState) (hwf : flushWf s) :
    s.committed - s.flushed < kKvDiskRingBlocks ∧
    kKvDiskRingBlocks - (s.committed - s.flushed) > 448 := by
  unfold flushWf kKvDiskFlushBatch at hwf
  unfold kKvDiskRingBlocks
  omega

/-! ## 6. Host RAM Savings Bounds (128k, 256k, 512k, 1M across 10 QSA layers) -/

/-- Full pinned host KV cache footprint in bytes across `layers` layers. -/
def fullPinnedKvBytes (layers maxBlocks : Nat) : Nat :=
  layers * maxBlocks * kKvDiskPageBytes

/-- Disk-backed pinned host footprint: fixed 512-block ring + per-block scales. -/
def diskBackedHostBytes (layers maxBlocks scaleBytesPerBlock : Nat) : Nat :=
  layers * (kKvDiskRingBlocks * kKvDiskPageBytes + maxBlocks * scaleBytesPerBlock)

/-- Theorem 23: At 128k (`32768` blocks), 10 QSA layers, disk-backed host RAM is strictly less
    than full pinned KV RAM (1.25 GiB full vs. 25 MiB disk-backed). -/
theorem ram_savings_128k :
    diskBackedHostBytes kQsaLayers 32768 kKvDiskScaleBytesPerBlock <
      fullPinnedKvBytes kQsaLayers 32768 := by
  decide

/-- Theorem 24: At 256k (`65536` blocks), 10 QSA layers, disk-backed host RAM is strictly less
    than full pinned KV RAM. -/
theorem ram_savings_256k :
    diskBackedHostBytes kQsaLayers 65536 kKvDiskScaleBytesPerBlock <
      fullPinnedKvBytes kQsaLayers 65536 := by
  decide

/-- Theorem 25: At 512k (`131072` blocks), 10 QSA layers, disk-backed host RAM is strictly less
    than full pinned KV RAM. -/
theorem ram_savings_512k :
    diskBackedHostBytes kQsaLayers 131072 kKvDiskScaleBytesPerBlock <
      fullPinnedKvBytes kQsaLayers 131072 := by
  decide

/-- Theorem 26: At 1M (`262144` blocks), 10 QSA layers, disk-backed host RAM is strictly less
    than full pinned KV RAM and saves strictly more than 9 GiB. -/
theorem ram_savings_1m_gt_9gib :
    diskBackedHostBytes kQsaLayers 262144 kKvDiskScaleBytesPerBlock <
      fullPinnedKvBytes kQsaLayers 262144 ∧
    fullPinnedKvBytes kQsaLayers 262144 -
      diskBackedHostBytes kQsaLayers 262144 kKvDiskScaleBytesPerBlock > 9 * kGiB := by
  decide

/-- Theorem 27: Parametric 1M bound — even with up to 256 bytes/block scale overhead,
    disk-backed mode across 10 QSA layers still saves strictly more than 9 GiB at 1M context. -/
theorem ram_savings_1m_parametric_gt_9gib
    {scaleBytes : Nat} (hs : scaleBytes ≤ 256) :
    fullPinnedKvBytes kQsaLayers 262144 -
      diskBackedHostBytes kQsaLayers 262144 scaleBytes > 9 * kGiB := by
  simp only [fullPinnedKvBytes, diskBackedHostBytes, kQsaLayers, kKvDiskRingBlocks, kGiB,
    page_bytes_eq_4096]
  omega

/-! ## 7. Fail-Closed Abort State Machine -/

structure KvDiskState where
  ioError : Bool
  latchedFailed : Bool
  waitAbort : Bool
  emittedTokens : Nat
deriving DecidableEq, Repr

/-- Fail-closed invariant chain:
    `ioError = true -> latchedFailed = true -> waitAbort = true -> emittedTokens = 0`. -/
def failClosedWf (st : KvDiskState) : Prop :=
  (st.ioError = true → st.latchedFailed = true) ∧
  (st.latchedFailed = true → st.waitAbort = true) ∧
  (st.waitAbort = true → st.emittedTokens = 0)

/-- Transition on I/O error: latch failure, abort pending waiters, drop emitted count to 0. -/
def onIoError (st : KvDiskState) : KvDiskState :=
  { st with ioError := true, latchedFailed := true, waitAbort := true, emittedTokens := 0 }

/-- Attempt to emit one token: strictly blocked once `latchedFailed` or `waitAbort` is set. -/
def tryEmitToken (st : KvDiskState) : KvDiskState :=
  if st.latchedFailed || st.waitAbort then st
  else { st with emittedTokens := st.emittedTokens + 1 }

/-- Theorem 28: Direct fail-closed chain implication from `failClosedWf`. -/
theorem fail_closed_chain (st : KvDiskState) (hwf : failClosedWf st)
    (hio : st.ioError = true) :
    st.latchedFailed = true ∧ st.waitAbort = true ∧ st.emittedTokens = 0 := by
  have hl := hwf.1 hio
  have hw := hwf.2.1 hl
  have he := hwf.2.2 hw
  exact ⟨hl, hw, he⟩

/-- Theorem 29: `onIoError` always establishes `failClosedWf` with zero emitted tokens. -/
theorem on_io_error_establishes_fail_closed (st : KvDiskState) :
    failClosedWf (onIoError st) ∧ (onIoError st).emittedTokens = 0 := by
  unfold failClosedWf onIoError
  simp

/-- Theorem 30: `tryEmitToken` preserves `failClosedWf`, and once latched failed
    it cannot emit tokens or clear the latch. -/
theorem try_emit_preserves_fail_closed_and_blocks (st : KvDiskState) (hwf : failClosedWf st) :
    failClosedWf (tryEmitToken st) ∧
    (st.latchedFailed = true → tryEmitToken st = st) := by
  constructor
  · unfold tryEmitToken
    by_cases h : (st.latchedFailed || st.waitAbort) = true
    · simpa [h] using hwf
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      have hlat : st.latchedFailed = false := by
        cases h1 : st.latchedFailed <;> simp_all
      have hwait : st.waitAbort = false := by
        cases h2 : st.waitAbort <;> simp_all
      have hio : st.ioError = false := by
        cases h3 : st.ioError with
        | false => rfl
        | true =>
          have := hwf.1 h3
          rw [hlat] at this
          contradiction
      unfold failClosedWf
      simp [hio, hlat, hwait]
  · intro hlat
    unfold tryEmitToken
    simp [hlat]

end StrataKvDiskProofs
