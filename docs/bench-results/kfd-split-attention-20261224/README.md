# Length-aware Split-K and wide FFN prefill

Stock RX 7800 XT (gfx1101, headless, 15872 MiB cap), Ubuntu 24.04, ROCm 10.2 offline compiler, native KFD. Base is 30e1e14e5 plus the KV budget, Q6_K repair and [ordered attention](../kfd-ordered-attention-20261224/README.md) in the working tree. [Base](base.json) and [candidate](final.json) include model and HSACO hashes. Same IQ3_S MCKP and Q4_K GGUFs, greedy tree16, shortlist 49152. Model loading and initial repacking are excluded. All times in this directory are local measurements, with no extrapolation to another GPU.

## Changes

For requests starting at 512 tokens or more the static IB uses a four-wave kernel. For shorter requests it stays one-wave through the entire decode. Each workgroup partitions the live prefix into contiguous ranges, respects ring boundaries and reduces the unnormalized online softmax states in LDS. Wave zero handles the masked tree or bidirectional draft suffix once. Short live prefixes inside a large launch stay ordered. The kernel name includes the number of waves to prevent the new runner launching an old one-wave blob with 128 threads. The two entry points use 0 B private scratch. The short kernels use 0 B LDS, long tree and draft kernels use 6144 and 2304 B. The merge respects natural versus base-2 score scaling. The crossover is a conservative scheduling choice, not an optimum found by exhaustive search.

At 256 or 512 rows and wide FFN dimensions the existing 128-row WMMA projections reuse each weight tile twice as far as the fused 64-row Gate+Up. Use separate Gate and Up projections with an activation pass when the wide kernels are available. This trades intermediate writes and launches for fewer repeated weight loads and dequantizations. The smaller tails keep fusion. No claim of measured physical DRAM traffic reduction.

## Matched timings

Automatic prefill width on both sides. [First pass](auto.json) and [reverse order](reverse.json) on repeated pairs. Throughput divides total tokens by total stage time. The last column averages the sum of both stages per request. All pairs matched full output hashes and committed tokens per round.

| Case | Pairs | Input / Decode | Prefill tok/s | Decode tok/s | Total ms |
|---|---:|---:|---:|---:|---:|
| 9 8K waybills | 2 | 8192 / 42 | 671.65 → 709.75 | 88.09 → 128.37 | 12673.52 → 11869.28 |
| 3 Japanese transcription | 2 | 2060 / 88 | 680.56 → 719.39 | 142.01 → 183.35 | 3646.59 → 3343.51 |
| 4 Python safe_ratio | 2 | 1840 / 23 | 632.38 → 665.36 | 145.51 → 193.08 | 3067.70 → 2884.53 |
| 5 Last record | 1 | 4483 / 9 | 666.11 → 701.84 | 51.39 → 73.62 | 6905.23 → 6509.75 |
| 6 Middle span | 1 | 984 / 35 | 596.92 → 621.55 | 193.96 → 233.36 | 1828.90 → 1733.11 |
| 7 Python last_or | 1 | 851 / 22 | 601.63 → 629.04 | 123.37 → 144.38 | 1592.80 → 1505.24 |
| 8 Inventory, incorrect | 1 | 1536 / 10 | 716.79 → 767.05 | 34.07 → 43.76 | 2436.38 → 2230.97 |

The 8192-token request used a 9216-token context. The exact three lines retrieved were 187–189, with 5, 12 and 19 boxes. In the first pair verify went from 92.51 to 62.71 ms/round at 8.4 committed tokens/round. Its 17-row peak KL was 8.2633e-7. Additional automatic-width probes matched top-1 on 80/80 rows including 8K. Overlapping rows in the initial checks are counted separately.

The 4K unified PF64 control matched 14/14 hashes and short Needle 3/3. Fixed-length decode was 121.895 → 120.924 tok/s, chat 89.496 → 88.705 tok/s. One pair does not establish a short-prompt gain. See the separate [PF64 timing repeat](pf64.json).

## Controls and rejected trials

- [Unconditional four waves](s4.json) changed c4 and c5. Its 97.427 tok/s chat aggregate includes a change in acceptance and is excluded from the speed claim.
- [Eight waves](eight.json) matched all 14 hashes. [Repeated timings](eight-long.json) reached 187.39 and 186.66 tok/s for the four-line transcription. The [additional KL check](results.json) reached 0.0078275325 on the inventory task, over the hard cap even though top-1 agreed. Splitting the short and long entry points reproduced the same failure. Retain four waves.
- [PM4 timestamp samples and FFN A/B](ffn.json) isolate the prefill experiment with the same eight-wave decode in both variants. The profile uses the EOP clock on full-width submissions, excluding the final layer on KV-only submissions. The QKV category includes preceding post-normalization and tap overhead. Tick shares among sampled stages on prompt 3 were 40.37% for Gate+Up and 10.41% for attention with PF64. With PF512 the corresponding shares were 49.68% and 5.55%. Down projection took 25.78% at PF512. The profiler perturbs timing. The uninstrumented order-reversed runs improved transcription prefill from 680.31 / 681.21 to 719.52 / 719.07 tok/s. Code editing went from 632.49 / 633.52 to 666.50 / 665.73 tok/s.
- [Reference patch](ref.patch) and [eight-wave patch](eight.patch) each transform the final source. The latter reconstructs the runtime-width pilot. Apply either [profile.patch](profile.patch) or [wide.patch](wide.patch) to its runner.cpp for the separate PM4 or width experiment. Use the previous s4.patch only on the ordered reference.

## Quality

The [PF64 forced rows](probe4-kl.json) compare 202048 logits per prediction against the ordered execution. Cases 0–8 reuse the previous probe inputs and reference arrays, including the deliberate post-EOT stress case. Additional rows use up to 16 actual reference IDs from code, transcription and arithmetic tasks. Padding beyond the available forced IDs is excluded. Top-1 matched on 216/216 rows, peak KL 0.003490899. The [first automatic-width checks](auto-kl.json) include the original 2060-token transcription. KL probes are separate from throughput runs, hence the null KL field in the unified timing files.

Output hashes cover the full decoded text. The standard runner prints only the first 24 token IDs. The Japanese records and edits were checked against the requested answers. Both runners wrote 175 for 17 × 12 + 9 − 35, which equals 178. The previous STONE-4057 failure also remains. The short Needle suite is separate from these tasks. There was no swap activity. No block I/O trace was taken. Compressed KV, full 256K/1M context and prolonged stability remain unqualified.

## Reproduce

Use the current checkout with the existing KFD builds. The replay script builds four separate directories and applies [logits.patch](logits.patch) only in the probe builds. Both the runner and HSACOs must match. The instrumented runners consume exactly 16 int32 IDs on stdin. Their extra logit storage covers 16 vocabulary rows plus the maximum LM scratch. Never use them for timing. The scripts use the runner's default local GGUF paths. The common suite verifies the file hashes.

```bash
set -eu
unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION
export STRATA_HIP_SAFE_CAP_MIB=15872 STRATA_HC_Q8=0 STRATA_KV_FP8=0
e=docs/bench-results/kfd-split-attention-20261224
tmp=$(mktemp -d)
v=$tmp/variants
ninja -C build-kfd-native strata-glimmer-kfd test_kfd_wave_abcd_ports test_kfd_native_cxx23
ninja -C build-kfd-native-hsaco glimmer_hsaco_offline
build-kfd-native/test_kfd_wave_abcd_ports
build-kfd-native/test_kfd_native_cxx23
bash "$e/variants.sh" "$v"
python3 tools/kfd_unified_bench.py --variant prefill64 --include-wrap \
  --model "$HOME/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf" \
  --draft-model "$HOME/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --baseline-json "$e/base.json" --output "$tmp/unified.json"
pair=("$v/ref-run" "$v/final-run")
probes=(--probes "$v/ref-probe" "$v/final-probe")
python3 "$e/check.py" "${pair[@]}" "$tmp/auto.json" --cases 9 3 4 6 7 8 --auto "${probes[@]}" --extra-only
python3 "$e/check.py" "${pair[@]}" "$tmp/reverse.json" --cases 3 9 5 4 --auto
python3 "$e/check.py" "${pair[@]}" "$tmp/pf64.json" --cases 3 4 6 7 8 "${probes[@]}"
grep pswp /proc/vmstat
```

The archived PF64 timing repeat covers cases 3 and 4. The replay command includes 6–8 to reconstruct their forced inputs. The replay script was compiled in isolation and the four source combinations were checked against the measurement sources. Filenames, absolute paths and rebuilds can affect binary hashes.

### Validation limits

The KFD C++23 suites, offline symbol/resource checks, unified benchmark self-test and quick CI passed. Offline compilation retained 16 occupancy warnings in existing PF64 pair kernels. Full CI failed on both a clean source archive of HEAD and the working tree. On the working tree, 16/18 gates passed. Python reported 47 failures and six errors out of 1656 tests and Node reported seven failures out of 204. The extracted baseline reported 48 Python failures, 15 errors and seven Node failures. The archive lacks Git metadata. These counts cannot establish exact failure parity. The working-tree change-allowlist assertion conflicts with in-place modifications and several tests still require older directory, gate-count and dual-OS assumptions.
