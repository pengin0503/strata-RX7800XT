# Native GGUF LoRA with MTP

This is an offline conversion for the native Strata executable. It needs NumPy and the reader bundled with Strata. Keep the original pack, expert offsets, native trunk, tokenizer, direct Q8_0 PLE and matched MTP files. No MIX file or MIX runtime is involved.

## Build and use

Run from the Strata checkout. Choose a new output filename per source, adapter and scale. The command refuses to overwrite an existing file.

```bash
s="$HOME/models/heretic-iq3xxs"
l="$HOME/models/qwen4-mix-s/lora"
base="$s/heretic-iq3xxs-trunk40.gguf"
side="$s/ja-fix-scale1.native.gguf"
OPENBLAS_NUM_THREADS=3 python3 tools/native_lora.py "$base" \
  "$l/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf" "$side" --scale 1
```

For the historical width-3 run, in a fresh process add these arguments to the [Swift T1 server command](RX7800XT_MEASURED_LEDGER.md#2026-12-16--swift-t1-reference-fidelity-and-task-latency). Replace the existing spec and mtp-max-t options. Keep the regular --native argument pointing at the original model.

```bash
--native-dense-gguf "$side" --native-head-gguf "$side" \
--mtp "$s/mtp-heretic" --mtp-draft-vocab "$s/draft_vocab_ja_code_95k.bin" \
--spec 3 --mtp-max-t 3
```

For matched short prompt reads, use `--spec 5 --mtp-max-t 3` with MTP and `--spec 5 --mtp-max-t 1` without it. Changing --spec also changes the serial prompt windows. The [base crossover](bench-results/swift-window-early-20261216.json) reproduced divergent outputs even without drafting. Validate each adapter separately.

For a dense-only adapter such as qwen4_stem_rft_v4.gguf, omit --native-head-gguf. The converted file contains just the native projections and metadata needed here. It cannot replace the primary model. Keep cache reuse off across adapter changes. The MTP draft model stays fixed and uses the selected target head for its vocabulary subset. Do not apply another copy of the adapter through the head LoRA environment variable.

## Coverage and measurement

- Accept unsplit little-endian GGUF models and matching GGUF LoRA pairs in the standard orientation. Confirm base revision and tokenizer compatibility separately. Architecture and shape checks alone cannot establish training provenance.
- Apply W + scale × (alpha / rank) × B A in float32, using a multiplier of one for absent or zero alpha. Preserve BF16 for dense matrices whose canonical pack entries require it (NativeDense converts these on load), encode other changed rows in Q8_0 and copy the remaining native projection bytes. Input support follows the bundled dequantizers. This trades conversion time and storage for no extra LoRA multiplications during inference. Requantization can change outputs and memory bandwidth.
- Supported targets are the dense attention projections, SSM output, shared expert gate/up/down and output head consumed by NativeDense and NativeHead. Unsupported targets including routed experts, SSM alpha/beta and per-layer scale metadata abort conversion. A partial adapter could change quality silently.
- Compare the original target, a separate --scale 0 conversion and the requested scale. The zero run isolates the new quantization layout. Check plain versus MTP for each candidate, then the fixed old target on fresh held-out tasks. Keep model startup and conversion outside request timings and report truncations alongside total tokens, time and correct answers. For adoption also check per-target KLD, Needle, stability, VRAM and spill.
- Run `python3 tools/test_native_lora.py` for shape, numeric and GGUF round-trip tests. See [per-request data](bench-results/native-lora-20261216.json) for the first experiments.

### Local experimental artifacts

The local build directory `build-linux-gfx1101-q4lite/native-lora/` holds the following outputs for the measured Swift trunk. These generated weights are excluded from Git. Each requires its matching base and pack.

| File | Scale | SHA-256 |
|---|---:|---|
| japanese-fix.gguf | 1 | 12baa8eafd58b625a77a3fa9b718db7b8cc78c156711588386476f1747319209 |
| stem-rft-v4.gguf | 1 | 835d75fd5afa236b4adc65d036880fa4acb306d7120e9934f749a528d599a8ca |
