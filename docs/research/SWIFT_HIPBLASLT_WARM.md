# T3-2 (software): Swift native prefill hipBLASLt warm cache

This is **off by default**. No changes to clocks, power profile, user files,
MIX or global tuning defaults. The GGUF engine uses `Gemm` and its per-handle
exact-key hipBLASLt cache, **not** the MIX `STRATA_HIPBLASLT_ALGO_CACHE` LRU.
The repository's six gfx1101 100500 example rows have 2560/10240/320
dimensions. They are not a Swift calibration.

`STRATA_SWIFT_HIPBLASLT_WARM=1` asks the normal resolver to prepare descriptors
for the configured chunk and one distinct actual chunk (e.g. a prompt tail),
at most 11 shapes apiece. This only applies to the native 2048-wide q4_lite
path on gfx1101 with a matching gfx1101 table and hipBLASLt version. It does
not serialize opaque algorithms or launch synthetic products. Only calibrated,
contiguous, beta=0 candidates are prepared. The resolver still checks the
actual T, data type, strides, algorithm and support. Speculative failures
are removed; ordinary lazy resolution, workspace policy, WMMA/MMQ, other
devices and the FP16-output path retain precedence. Repeated descriptors
are reused, not reallocated. This moves startup work; it need not make
the matrix products themselves faster.

## Reproduction on the target card

Start from the [Swift A/B runbook](../SWIFT_Q4LITE_AB.md) and its `common`
array. Use a fresh results directory. Generate the machine-specific table
with the same ROCm installation and no model loaded. Example minimal sweep
for a 16K chunk; for split 32K input the same table is reused, with any
tail checked against its actual T. Do not install over the bundled table.

```bash
build="$PWD/build-swift-gfx1101"
cmake --build "$build" --target tune_hipblaslt strata
mkdir -p results && mkdir results/swift-lt
"$build/tune_hipblaslt" --workspace-mib 32 \
  --case f16,16384,8192,2048,8192 --case f16,16384,4096,2048,4096 \
  --case f16,16384,2048,4096,2048 --case f16,16384,512,2048,512 \
  --case f16,16384,2048,512,2048 --case bf16,16384,512,2048,512 \
  --tuning-out results/swift-lt/measured.txt > results/swift-lt/calibration.log
python3 tools/bench_swift_q4lite.py "${common[@]}" --arm lt-warm \
  --lt-tuning results/swift-lt/measured.txt --tokens "$swift/16k.ids" \
  --out results/swift-lt/16k
```

Both processes load the **same** table. Probe output is emitted only after
a successful Lt submission, not a descriptor lookup. The runner stops on
zero real hits, no warmed target projection, mismatched shape/solution
sets, different greedy IDs or changed bytes in the quality pair's committed
logits. `lt_keys` lists dtype, T, N, K, solution. Check median process wall
time (including initialization) alongside prefill and decode. Compare the
calibrated baseline separately with the current record before adopting a new
table. Preserve the existing KLD, 32K Needle, display VRAM and no-spill gates.
A build or CPU test establishes neither GPU parity nor performance.
