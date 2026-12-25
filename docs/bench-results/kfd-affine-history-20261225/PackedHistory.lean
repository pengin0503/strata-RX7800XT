import Std.Tactic.BVDecide

namespace PackedHistory

/-- Each of the four bytes contains exactly its selected nibble and (Q5 only)
the corresponding fifth bit, with no carry between neighbors. -/
theorem packed_affine_codes (q h : BitVec 32) (p : BitVec 3) (lane : BitVec 2) (five : Bool) :
    let shift := ((p.zeroExtend 32) &&& 1#32) <<< 2
    let byte := (lane.zeroExtend 32) <<< 3
    let lo := (q >>> shift) &&& 0x0f0f0f0f#32
    let high := ((h >>> (p.zeroExtend 32)) &&& 0x01010101#32) <<< 4
    let val := lo ||| (if five then high else 0#32)
    let refLo := (q >>> (byte + shift)) &&& 15#32
    let refHi := ((h >>> (byte + p.zeroExtend 32)) &&& 1#32) <<< 4
    ((val >>> byte) &&& 255#32) = refLo + (if five then refHi else 0#32) := by
  bv_decide

/-- An injected suffix extends the current path by exactly its own new bit.
The parent prefix has no bit at or beyond the insertion point. -/
theorem graft_mask (ancestors : BitVec 16) (node : BitVec 4)
    (h : ancestors >>> (node.zeroExtend 16) = 0#16) :
    let bit := 1#16 <<< (node.zeroExtend 16)
    let mask := ancestors ||| bit
    mask &&& bit = bit ∧ mask ^^^ bit = ancestors ∧
      mask >>> (node.zeroExtend 16) = 1#16 := by
  bv_decide

end PackedHistory
