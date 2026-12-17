# Swift long prefill: make quality evidence trustworthy

Base: `3c29a00b8f525bfad2c8b9e3a906385016244029`. Run the same Qwen4 Swift
IQ3_XXS GGUF and gfx1101 build for both arms. No new GPU arithmetic, quantization,
environment setting, or default promotion is introduced here.

- A layer-major walk used to ignore several requested chunk-only diagnostics.
  It now prints that it declined the walk when one of those diagnostics (or
  KVA capture) is active. This is not a comparison of layer-major kernels:
  check the actual walk in stderr before labeling a run. Disable chunk-only
  diagnostics to benchmark layer-major, keeping the LM-specific receipts.
  Presence-only legacy flags such as `STRATA_IDX_FP16_CHECK` must be **unset**
  when disabled; others such as `STRATA_DBG_NAN` accept explicit zero.
- Layer-major had host-routed IDs but did not call its route observer. It now
  sends the completed router's IDs, rank order intact, in the same per-subchunk
  units as the normal walk. `STRATA_RAM_ADAPT2` counts are normalized by each
  subchunk's routed width, not by the entire super-chunk's width. An INT32
  observer reads directly from the already synchronized host buffer; ID8
  expands just the observed slice on CPU. Neither mode adds GPU submissions
  or PCIe transfers.
- A NaN report now identifies the real final residual row, including a warm
  first chunk or an early cooperative yield. GPU readback failures don't produce
  a successful finite row, GDN hash, or partial residual dump. An output path
  that cannot open, write, or finish flushing explicitly fails the diagnostic.
  On success the sampled FP32 and full BF16 dump binary encodings are unchanged.

## Tests

The existing `lm_walk_rule_test` exercises the actual host helpers against
narrow and normal IDs over 1–32K rows, ragged partitions and invalid spans
(before any observer can run), flag syntax, stale last-row and overflow
controls, file append ordering, open failure, and buffered `/dev/full` failure.
No physical GPU or model is needed for those tests.

On the RX 7800 XT compare the actual read shape and result for 8K and 32K
prompts with all probes unset; then run the opt-in controls separately. For a
tail diagnostic use `--prefill 4096` with `STRATA_PLE_WARM_CHUNK=2048` on an
8K prompt, and confirm the non-finite sample is at absolute position 8191
for a zero-origin prompt. If adding `STRATA_PF_SWIFT_ID8=1` and
`STRATA_RAM_ADAPT2=1` to an eligible layer-major run, trace the observer at each
subchunk rather than accepting a standalone end-of-run route receipt. These
checks do not establish a physical speedup or model-quality improvement.
