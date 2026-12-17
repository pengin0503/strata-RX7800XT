# Native Swift continuation quality screen

The normal Swift A/B compares the first eight committed FP32 logits and
the full greedy token sequence. Equal token IDs do not show whether a
late distribution has drifted while leaving the top ID unchanged.

For an existing pinned, solo RX 7800 XT Swift Heretic IQ3_XXS in-place
GGUF comparison, add this to the usual `tools/bench_swift_q4lite.py`
arguments:

```sh
--max-context 40968 --max-new 8192 --late-quality-start 8184
```

Choose a prompt that stays in the behavior you want to measure and does
not reach EOS in that budget. The index is zero-based **after** the prompt.
This example samples outputs 8185 through 8192. It does not impose a
shortened budget or replace the prefix-quality screen. For short text,
use the original test rather than adding an artificial continuation.
Use a build containing the SLOG writer on **both** sides. A build that
only implements LOGS is rejected, even when its token IDs are identical.

Each side runs a separate full-length greedy diagnostic once. The
selected eight positions must yield finite logits and argmax-compatible
emitted tokens, with the same A/B output and existing KL ceiling (or
byte-for-byte logits on an exact arm). The capture reader follows the next
verify position, skips rejected proposals, reconciles the final (possibly
clipped) window against independent totals, and verifies acceptance by
depth. Clean timed repetitions must reproduce the complete output and
each side's own acceptance summaries. The report records the selected
range, late-only KL and evidence, but never includes the diagnostic time
in the throughput comparison.

The bounded SLOG framing is internal to this A/B. It contains a 24-byte
preamble, a 24-byte header per verifier call, and FP32 rows only at the
selected positions. Strictly increasing window starts and widths up to
eight cap the logits at 64 rows (63,569,920 bytes per file); headers add
at most 24 bytes per round. A pure T1 capture uses eight logits rows;
at 8,192 outputs its full wire size is 8,142,872 bytes, not ~8 GB.
The range fails closed on non-native Swift, missing boards, unsupported
widths, or malformed, stale, or incomplete captures. Ordinary LOGS and
the runner are unchanged when the new option is omitted.

This is an opt-in diagnostic and **not** a speed or default-promotion
gate. The preexisting logit tap can materialize a head the fast path
otherwise avoids. Matching diagnostics and clean outputs do not prove
the fast device implementation ran with the diagnostic enabled. Keep
fresh standalone route receipts, separate untapped short/8K/32K+8K A/B,
late timing bins, semantic Needle/reasoning checks and stability
evidence. Test sampled quality at more than one offset in separate
reports if early and late behavior both matter.
