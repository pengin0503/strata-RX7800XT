# Swift verifier logit readback and diagnostics

Swift IQ3_XXS Q6_K head, Linux ROCm, RX 7800 XT (`gfx1101`). This pass changes
how the verifier serves **logit consumers**, not the default greedy sampling path.

- **Fail closed:** the head reports the first failed split expansion copy.
  Full/partial native projection and all host logit reads check their
  submissions and fences. A failed partial in-place expansion is never retried
  or exposed within that replay. A new verified window resets the latch. The
  existing split policy is unchanged; no CUDA-only optimization was enabled.
- **Optional Swift partial readback** (`STRATA_SWIFT_SPARSE_LOGIT_READBACK=1`,
  default off): a lazy single-device head serves a requested range from complete
  existing eight-row chunks only. It uses each original chunk's input offset,
  actual width, Q8_1 quantizer, Q6_K projection and full vocabulary. A full
  consumer later adds only untouched chunks. Sharded, batched, pipelined or
  LoRA reads keep the existing full path. A bitwise GPU comparison is still
  required: the cloud does not have this board.
- **Ordered host diagnostics:** no second accumulation if the masked score is
  not read; for existing masked records the two sums still add the same values
  in token-ID order. The top-k heap now retains only k token IDs, preserving
  exact logprob formatting and token-ID tie breaks. At vocab 248,320 and k=256,
  the ID workspace shrinks from 993,280 to 1,024 bytes.

At T=16, an eligible read in a single eight-row group can omit one complete
quantizer and one complete head projection. This eliminates 7,946,240 bytes
of logical logit writes plus 65,536 bytes of quantizer input and 18,432 bytes
of quantizer output. These are array sizes, not measured HBM traffic or
end-to-end token speed. T≤8, fully materialized graphs and calls that need
every row do not get that reduction.

## Physical gate

Hold model/draft and prompt IDs, seed, context, accepted rows, native Q6_K
head settings and graph shape fixed. Compare fresh processes with only
`STRATA_SWIFT_SPARSE_LOGIT_READBACK=0/1` changed. Use a genuine lazy-head
T=9–16 step and a consumer that reads one group, such as the optional follow
logprobs output over an accepted prefix. Do not enable
`STRATA_LOGITS_DUMP` to obtain a lazy receipt: dumping forces the eager graph.
Require `logit readback route=whole-chunks` on the candidate, compare the
first requested and later materialized rows bitwise, and confirm no change
in accepted IDs. Time the same logit-consumer workload separately from an
ordinary decode run. Do not promote a default on synthetic timings.
