# T4-8: Swift draft-head self-distillation pilot

This is **scale-only fine-tuning of the draft output layer**, not training
the entire MTP transformer. In `terminal/tools/mtp_rt.py`, the Q4_0/Q4_0
pair describes the routed experts, **not** a stored output matrix. Those
experts, the dense projections, 4-bit codes, and verifier remain frozen.
The existing `--mtp-q4 head` build of the draft subset supplies the base;
only its signed FP16 scales are trainable (95,324 × 64 = 6,100,736 for Swift).
The resulting separate Q4_0 sidecar does not replace `experts.bin` or
`dense.bin`. No trained Swift weights are included.

## Reproduce

Use a local Linux gfx1101 q4_lite build and the existing Swift IQ3_XXS,
PLE Q8_0, native MTP Q4_0/Q4_0 pack, and JA+Code subset. Set the paths in
uppercase to the same files as the Swift benchmark. Choose different training,
validation and final test prompts. Captures contain model weights, token IDs,
activations and logits: keep them private. Create a fresh output directory
on an intentional dataset volume. A 95,324-row capture costs about 105 MiB
plus 375 KiB per example; intentional dataset writes are not a speed test.

```bash
set -euo pipefail
umask 077
mkdir -m 700 "$OUT"
unset STRATA_MTP_DISTILL_HEAD STRATA_MTP_DISTILL_CAPTURE
common=("$BINARY" --pack "$PACK" --native "$NATIVE" --ple-gguf "$PLE" --ple-io direct
        --expert-profile "$PROFILE" --expert-cache auto --expert-cache-per-layer
        --resident-experts --kv int8 --mtp "$MTP" --mtp-draft-vocab "$VOCAB"
        --mtp-q4 head --max-context 32768 --prefill 16384 --greedy)
# One process per serial sequence. Disable the default suffix extension.
for split in train validation; do
    STRATA_MTP_DISTILL_CAPTURE="$OUT/$split.cap" "${common[@]}" \
        --spec 2 --suffix-draft 0 --pipeline-windows 0 \
        --tokens-file "$PROMPTS/$split.ids" --max-new 512
done
python3 terminal/tools/mtp_distill.py "$OUT/train.cap" \
    --validation "$OUT/validation.cap" --out "$OUT/swift-head.q4" \
    --epochs 5 --batch 16 --tile 1024 --lr 0.01
# Restore the production window. Compare to the identical Q4_0 control
# without the sidecar and separately to the record's original Q6_K subset.
"${common[@]}" --spec 3 --tokens-file "$PROMPTS/test.ids" --max-new 256
STRATA_MTP_DISTILL_HEAD="$OUT/swift-head.q4" "${common[@]}" \
    --spec 3 --tokens-file "$PROMPTS/test.ids" --max-new 256
```

Look for `loaded distilled Q4_0 draft head`. T2-1's
`STRATA_MTP_Q4_PACKED=1` may be used in both arms; packing takes place
*after* base validation. Never set capture and deployment simultaneously.
Do not enable batch, split heads, DFlash, or pipeline capture. Do not time
capture: it synchronizes streams and copies logits to the CPU. Unsetting
both variables restores the previous path.

## What is measured

For a window at p that commits through row a, capture the MTP Q8_1 input
to the single draft projection. The next verifier window must have position
p+a+1 and start with the same anchor token. Use its **row 0** logits, whether
or not it accepted the proposal. Discard unpaired final drafts. The trainer
conditions the teacher distribution on the subset, including its exact ID order.
It minimizes KL(teacher || student), not target-model KLD. Per 32-weight block
it uses `scale * (dot(unsigned_nibbles, x_int8) * x_d - 8 * x_sum)`, including
the separately stored FP16 sum. CPU reduction order is not a GPU parity oracle.

NumPy and Python 3.10+ suffice. Training uses tiled Adam, bounded multiplicative
updates and FP16-rounded forward/validation passes. Lower batch and tile for
less scratch. Without a separate validation capture the final 20% is held out
for smoke testing. Only an improving checkpoint is exported; files are never
overwritten. CRC32 binds the ordered ID list and original Q4 rows and checks
the sidecar payload, not the entire model or MTP pack. Use only trusted files.
Keep the original model/pack fixed and test on unseen prompts. Require measured
acceptance and JA/Code throughput, exact target-token comparisons, KLD ≤0.006,
Needle 3/3, stability, ≤15360 MiB display profile and zero unintended spill
before considering adoption. No acceptance or speed gain follows from lower
training loss alone.

Offline cross-language test (C++17 compiler + NumPy, no GPU or model):

```bash
python3 terminal/tools/test_mtp_distill.py
```
