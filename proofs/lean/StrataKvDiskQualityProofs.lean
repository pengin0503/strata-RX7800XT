/-
  proofs/lean/StrataKvDiskQualityProofs.lean
  Formal Lean 4 verification for Wave s11p32 quality-first NVMe KV tier upgrades:
    1. K8V4-WHT-Asym 4-block -> 3x4096 B superpage exact O_DIRECT alignment & -25% footprint
    2. Attention-Sink lossless INT8 protection boundary (blocks [0, sink_blocks))
    3. Lazy Spill zero-write guarantee (committed <= threshold -> 0 B written)
    4. Exact WHT-4 integer involution (H * H = 4 * I) & Parseval energy conservation
    5. FP16 scale sanitizer finite-bound & positivity preservation

  Zero sorry, zero external imports (Lean 4 core stdlib only).
-/

namespace StrataKvDiskQuality

def pageBytes : Nat := 4096
def halfCodeBytes : Nat := 2048
def v4CodeBytes : Nat := 1024
def superpageBlocks : Nat := 4
def superpageRawBytes : Nat := 4 * pageBytes
def superpageK8V4Bytes : Nat := 3 * pageBytes
def sinkBlocksDefault : Nat := 4
def maxSafeFp16Scale : Nat := 0x6006
def qsaLayers : Nat := 10

def k8v4DiskBytes (nBlocks : Nat) : Nat :=
  ((nBlocks + superpageBlocks - 1) / superpageBlocks) * superpageK8V4Bytes

def rawDiskBytes (nBlocks : Nat) : Nat :=
  nBlocks * pageBytes

def lazyFlushTarget (committed threshold : Nat) (lazyEnabled : Bool) : Nat :=
  if !lazyEnabled || threshold == 0 then committed
  else if committed <= threshold then 0
  else committed - threshold

def isSinkBlock (blk sinkBlocks : Nat) : Bool :=
  blk < sinkBlocks

def sanitizeFp16Scale (bits : Nat) : Nat :=
  if (bits / 32768 != 0) || (bits % 32768 == 0) then 0x068E
  else if (bits / 1024) % 32 == 31 then maxSafeFp16Scale
  else if bits > maxSafeFp16Scale then maxSafeFp16Scale
  else bits

-- 1. Superpage geometry & exact -25% SSD footprint + 4096 B O_DIRECT alignment

theorem superpage_k8v4_exact_bytes :
    superpageBlocks * (halfCodeBytes + v4CodeBytes) = superpageK8V4Bytes := by
  decide

theorem superpage_k8v4_aligned_4096 :
    superpageK8V4Bytes % pageBytes = 0 := by
  decide

theorem superpage_k8v4_ratio_three_quarters :
    superpageK8V4Bytes * 4 = superpageRawBytes * 3 := by
  decide

theorem k8v4_disk_bytes_always_aligned (n : Nat) :
    k8v4DiskBytes n % pageBytes = 0 := by
  unfold k8v4DiskBytes superpageK8V4Bytes
  have h : ((n + superpageBlocks - 1) / superpageBlocks) * (3 * pageBytes) =
           pageBytes * (((n + superpageBlocks - 1) / superpageBlocks) * 3) := by
    rw [Nat.mul_comm 3 pageBytes, ← Nat.mul_assoc, Nat.mul_comm _ pageBytes, Nat.mul_assoc]
  rw [h]
  exact Nat.mul_mod_right pageBytes _

theorem k8v4_saves_25pct_at_128k :
    k8v4DiskBytes 32768 * 4 = rawDiskBytes 32768 * 3 := by
  decide

theorem k8v4_saves_25pct_at_1M :
    k8v4DiskBytes 262144 * 4 = rawDiskBytes 262144 * 3 := by
  decide

theorem k8v4_10layers_128k_exact_960MiB :
    qsaLayers * k8v4DiskBytes 32768 = 960 * 1024 * 1024 := by
  decide

theorem k8v4_10layers_1M_exact_7680MiB :
    qsaLayers * k8v4DiskBytes 262144 = 7680 * 1024 * 1024 := by
  decide

-- 2. Attention-Sink lossless protection invariants

theorem sink_block_zero_protected :
    isSinkBlock 0 sinkBlocksDefault = true := by
  decide

theorem sink_block_boundary_protected (b : Nat) (h : b < sinkBlocksDefault) :
    isSinkBlock b sinkBlocksDefault = true := by
  unfold isSinkBlock
  exact decide_eq_true h

theorem non_sink_block_above_boundary (b : Nat) (h : sinkBlocksDefault <= b) :
    isSinkBlock b sinkBlocksDefault = false := by
  unfold isSinkBlock
  have hnot : ¬ (b < sinkBlocksDefault) := Nat.not_lt.mpr h
  exact decide_eq_false hnot

-- 3. Lazy Spill zero-write and boundedness invariants

theorem lazy_spill_zero_below_threshold (committed threshold : Nat)
    (ht : 0 < threshold) (hc : committed <= threshold) :
    lazyFlushTarget committed threshold true = 0 := by
  unfold lazyFlushTarget
  have hne : (threshold == 0) = false := beq_false_of_ne (Nat.ne_of_gt ht)
  simp [hne, hc]

theorem lazy_spill_never_exceeds_committed (committed threshold : Nat) (en : Bool) :
    lazyFlushTarget committed threshold en <= committed := by
  unfold lazyFlushTarget
  split
  · exact Nat.le_refl committed
  · split
    · exact Nat.zero_le committed
    · exact Nat.sub_le committed threshold

theorem lazy_spill_disabled_flushes_all (committed threshold : Nat) :
    lazyFlushTarget committed threshold false = committed := by
  unfold lazyFlushTarget
  simp

-- 4. Exact WHT-4 integer involution (H_4 * H_4 = 4 * I) & Parseval energy conservation

def wht4 (a b c d : Int) : Int × Int × Int × Int :=
  let s0 := a + b
  let d0 := a - b
  let s1 := c + d
  let d1 := c - d
  (s0 + s1, d0 + d1, s0 - s1, d0 - d1)

theorem wht4_involution (a b c d : Int) :
    let (y0, y1, y2, y3) := wht4 a b c d
    wht4 y0 y1 y2 y3 = (4 * a, 4 * b, 4 * c, 4 * d) := by
  simp only [wht4, Prod.mk.injEq]
  exact ⟨by omega, by omega, by omega, by omega⟩

theorem wht4_parseval_energy (a b c d : Int) :
    let (y0, y1, y2, y3) := wht4 a b c d
    y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 = 4 * (a * a + b * b + c * c + d * d) := by
  simp only [wht4]
  have ha : ∀ x y : Int, (x + y) * (x + y) + (x - y) * (x - y) = 2 * (x * x + y * y) := by
    intro x y
    simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
    omega
  have htop := ha (a + b) (c + d)
  have hbot := ha (a - b) (c - d)
  have hl := ha a b
  have hr := ha c d
  omega

-- 5. FP16 scale sanitizer invariants

theorem sanitize_fp16_zero_safe :
    sanitizeFp16Scale 0 = 0x068E := by
  decide

theorem sanitize_fp16_nan_clamped :
    sanitizeFp16Scale 0x7E00 = maxSafeFp16Scale := by
  decide

theorem sanitize_fp16_inf_clamped :
    sanitizeFp16Scale 0x7C00 = maxSafeFp16Scale := by
  decide

theorem sanitize_fp16_neg_clamped :
    sanitizeFp16Scale 0xBC00 = 0x068E := by
  decide

theorem sanitize_fp16_bounded (bits : Nat) :
    sanitizeFp16Scale bits <= maxSafeFp16Scale := by
  unfold sanitizeFp16Scale maxSafeFp16Scale
  split
  · omega
  · split
    · omega
    · split
      · omega
      · omega

theorem sanitize_fp16_positive (bits : Nat) :
    0 < sanitizeFp16Scale bits := by
  unfold sanitizeFp16Scale maxSafeFp16Scale
  split
  · omega
  · split
    · omega
    · split
      · omega
      · rename_i h1 _ _
        have hnz : bits % 32768 ≠ 0 := by
          intro hz
          apply h1
          simp [hz]
        omega

end StrataKvDiskQuality
