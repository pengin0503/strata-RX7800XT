# Single-query shared-row attention trial

Independent implementation informed by hipEngine's [RDNA3 tuning guide](https://github.com/shisa-ai/hipEngine/blob/7731eb78f73bee0d00596c67685023d1da319ac9/docs/RDNA3-TUNING-GUIDE.md) and [roofline](https://github.com/shisa-ai/hipEngine/blob/7731eb78f73bee0d00596c67685023d1da319ac9/docs/ROOFLINE.md): wave-cooperative QK and GQA KV reuse, retaining exact reference order before qualifying an optimization. Source AGPLv3, ideas only, no code copied. Current Strata already stages QSA page address once; avoid duplicate port.

`STRATA_KFD_SHARED_ROW_M1=1`: native shared-row linear decode, M=1, same F32 query/F16 KV, 32Q/2KV/D128, gates, 16/64 split count and absolute ascending keys, unchanged combine. Existing wide batched kernel still used for all other rows. New specialization retains one scaled query vector per lane, not once per tile, carries only four output accumulators and two statistics rather than up to 16 rows, clips visible range before inner loop, shares padded LDS K/V across four waves. Invalid/empty split only publishes zero denominator; unchanged combine never reads its scores/vectors. No extra allocations or dispatch. Missing or incompatible HSACO falls back. Physical speed and exact GPU parity unknown; compare short/128K and long decoded IDs through the existing KFD benchmark before promotion. RotG4, tree and other formats unaffected.

Host oracle independently compared absolute split ownership, visible intervals, tails, ring wrap and empty splits across 78,880 split schedules and 27,806,252 visible key visits.

## Independent merge experiment

`STRATA_KFD_SHARED_ROW_WAVE4=1` replaces the last 128-thread combine with one Wave32, four contiguous output components per lane. The softmax statistics/exp coefficients are independent of output dimension: reuse them across four accumulators without changing each component's ascending split order or final gating. Producer, scratch layout, dispatch count and memory capacity unchanged. Logical per-output repeated coefficient calculations 128→32/head and launched combine waves 4→1/head; actual vector instruction count and latency depend on hardware. Opt-in, exact symbol ABI check and legacy fallback, supported for M1 or existing batched shared-row path. Host checks 262,144 scalar component and denominator bit comparisons over 16/64 splits (including entirely empty and NaN poison behind zero denominators). No GPU output parity or speed claim.

## Direct F16 combine output

`STRATA_KFD_SHARED_ROW_DIRECT_F16=1` (default OFF) uses the existing
shared-row combine binary16 output ABI, on the row decode/prefill route
only when the destination O projection is admitted by the common
Tile16 operator registry, its kernel exists, and the selected combine
symbol has the expected Wave32 ABI. The cold/global, legacy attention,
and unsupported/missing kernels retain the original FP32→F16 dispatch.
The deferred gate hook finishes before combine overwrites the no-longer
live projection input. No allocation size, split count, causal mask or
reduction is changed; both combine and standalone cast use
`__float2half` on the same finite FP32 result. IQ3 still gets its
unchanged subsequent FP16-to-INT8 quantization.

Per admitted layer and row, one launch and its barrier are removed, as
are 4096 FP32 result writes + 4096 FP32 reads (32 KiB logical traffic,
not necessarily DRAM). For 52 admitted layers this is 1.625 MiB per
token and 52 launches; compressed global layers are excluded. No
hardware throughput/parity claim. This is independent reuse of the
existing native prefill direct-output idea; no external code copied.

## Packed I8 combine output

`STRATA_KFD_SHARED_ROW_PACKED_I8=1` (independently OFF by default) selects
a 32-thread combine epilogue only for a supported shared-row route whose
common O-projection contract consumes blockwise I8+FP32 scales (IQ3_XXS or
IQ3_S). Its symbol has a separate 56-byte ABI, validated Wave32, no scratch
or LDS. It uses the same ordered combine/gate as Wave4, rounds FP32 to
binary16 then converts back in registers exactly as the old standalone
quantizer. Per lane four contiguous values share one local absolute
maximum; XOR 4,2,1 reduces eight lanes to the existing 32-cell maximum.
Scale uses the original block-major `blk*M+row` index. The output and
scale buffers are reused only after the previous Q/K/V and deferred gate
are complete; no extra allocation. Missing/unsupported paths retain
their selected original/F16 route.

Compared with the original shared-row producer, two launches/barriers
and FP32 and F16 temporary round trips disappear (48 KiB/row/layer
logical traffic, not DRAM). Compared with direct F16, the incremental
saving is one launch/barrier and 16 KiB/row/layer. A host differential
checks all finite or infinite half bit patterns, plus randomized inputs
(262,144 values), 8,192 scale positions, and packed ABI validation. Actual
gfx1101 attention HSACO metadata: 22 VGPR, 26 SGPR, Wave32, zero
VGPR/SGPR spills, no LDS/scratch, 56-byte kernarg. No physical GPU
throughput or output claim. The implementation extends the existing
native verify quantized epilogue and shares its rounding/scale contract;
no external source was copied.
