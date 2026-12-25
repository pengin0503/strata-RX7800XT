# Packed projections and indexed tree16 history

2026-12-25 · RX 7800 XT gfx1101 · Linux ROCm 10.2 headless · Muse Glimmer 1.5 KLDQ-v4 MCKP IQ3_S and Q4_K draft. Baseline 69a0389b1. PF64, 4096 context, greedy tree16. Single runs using total tokens divided by total stage time.

| Snapshot | Fixed decode tok/s | Chat decode tok/s | Peak board MiB |
|---|---:|---:|---:|
| [Base](base.json) | 125.218 | 91.290 | 15749.27 |
| [Packed arithmetic](exact.json) | 125.339 | 91.816 | 15749.23 |
| [16-link pilot](confirm.json) | 129.656 | 90.969 | 14697.16 |
| [Final, 512-link limit](final.json) | 129.032 | 90.742 | 14697.16 |

Fixed gained 3.05%, largely from r3 going from 16 to 14 rounds. Chat lost 0.60%. c0 rose from 4 to 6 rounds, c4 from 22 to 23 and c5 fell from 19 to 17. All 14 output hashes matched, short Needle passed 3/3, wrap passed and swap deltas were zero. The [guard](guard.json) combines these with separate [teacher forcing](exact-kl.json) on packed projections. All 216 full-vocabulary rows across 13 prompts were identical with head screening disabled. The probe covers the initial prediction and one forced block. Multi-round KL with history and compressed KV remains unmeasured.

The shared kernel unpacks four codes per word with FP32 FMA then FP16 rounding. [Profiles](profiles.txt) in packed/base/base/packed order averaged 41.719 → 41.341 ms for Verify16 medians, 1.475 → 1.247 ms for Q5_K Down and 5.157 → 5.027 ms for draft. [INT8](verify-kl.json) changed two argmax rows and peaked at 0.0104802. [Down plus draft](down-kl.json) kept argmax but reached 0.0074542 with little benefit over exact.

The online four-token index verifies up to 32 tokens. Tree16 shares a 15-token frontier with neural proposals on GPU. Confirmed continuations can skip draft while retaining target verification. Tile16 repacking uses at most 128 MiB temporary storage. The [first pilot](pilot.json) stopped after six pairs when a subsequent auto-width request reached 15995.6 MiB against the 15872 MiB cap. Use bounded repacking on both sides for long comparisons.

[Eight pairs](recheck.json) used the 16-link pilot against bounded base. All outputs matched. Six Japanese records took 9 → 7 rounds, edits 9 → 9, transcription 8 → 10 and the 8K waybill 5 → 6. The scheduling answer was correct. Both math outputs truncated before the final answer. [Final-policy diagnostics](deep-trace.txt) restored transcription to 8 rounds by looking farther past repeated headers. The [unshipped trial](trial-trace.txt) lowered strong match length to five, counted shared paths as confirmation and raised strong score/decay to 0.75/0.95. It recovered c0 but increased edit rounds to 10. Traces are diagnostics only.

## Replay from repository root

Save each build's runner as runner beside its five HSACOs under W/base or W/final. Use 69a0389b1 for base. The exact, verify and down-draft patches are independent alternatives against that source. Set T and D to GGUF paths matching base.json. Build probes from corresponding source roots with probe.sh. Profile the raw prompt “Explain why stable sorting preserves the order of equal keys and show an example with a list of pairs.” with --max-tokens 129 --prefill64 --dflash2 tree and either --profile-v16 or --profile-df2.

```bash
unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION
export STRATA_HIP_SAFE_CAP_MIB=15872 STRATA_HC_Q8=0 STRATA_KV_FP8=0
e=docs/bench-results/kfd-affine-history-20261225
ninja -C build-kfd-native-hsaco glimmer_hsaco_offline
ninja -C build-kfd-native strata-glimmer-kfd test_kfd_wave_abcd_ports test_kfd_native_cxx23
build-kfd-native/test_kfd_wave_abcd_ports
build-kfd-native/test_kfd_native_cxx23
lean proofs/lean/StrataKfdWavePortsProofs.lean
lean "$e/PackedHistory.lean"
python3 tools/kfd_unified_bench.py --model "$T" --draft-model "$D" --variant prefill64 --include-wrap --dflash2 tree --binary "$W/final/runner" --hsaco-dir "$W/final" --baseline-json "$e/base.json" --output "$W/replay.json"
bash "$e/bounded.sh" "$W/bounded" "$W/base"
python3 "$e/pairs.py" "$W/bounded" "$W/final" "$W/pairs.json" copy edit transcript waybill code ja math logic
bash "$e/probe.sh" "$W/final-probe"
python3 "$e/kl.py" "$W/base-probe" "$W/final-probe" "$W/forced.json"
```

Native C++ suites, Lean and quick CI passed. Full hardware-free CI failed before and after with Python 45 failures and 24 errors plus the Node ESM gate. The static checker allows an empty single-VGPR constraint and still rejects instruction strings and clobbers.
