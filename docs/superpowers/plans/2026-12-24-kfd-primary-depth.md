# KFD tree primary depth

Use a fixed 16-node budget. Predict the useful primary path length from the second longest primary match in the last eight neural rounds, plus two positions to probe past truncated paths. Ignore copy rounds. Spend spare nodes on the existing best-first frontier. Keep the target, greedy verifier and KV commit unchanged.

1. Test reserved chain structure, branch availability, outlier rejection and history expiry.
2. Compare the frozen prior tree and candidate in reversed order on fresh Japanese, code, reasoning and structured continuation prompts. Track rounds, decoded hashes, memory and swap.
3. Check full logits and short Needle before keeping a winner. Record regressions and retain the prior implementation if no benefit is measurable.

## Approved follow-up

- Keep fixed-length raw runs for timing. Add --chat with the shared direct-answer template, stop at EOS/EOT including mid-block, and test all decoding paths.
- Split prefill at the final KV write so intermediate tokens skip unused attention, FFN and vocabulary projection. Test 16-row causal prompt processing via the verify buffers. Limit parallel prefill to an explicit experiment until quality, wrap and resource gates pass.
