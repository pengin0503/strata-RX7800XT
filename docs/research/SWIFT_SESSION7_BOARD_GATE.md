# Swift Session 7: RX 7800 XT カーネルの確認

GPU版を `gfx1101` 対象でビルドしたあと、以下を実行してください。モデル重みは不要です。

```bash
cmake --build /path/to/hip-build --target hip_pf_cover_test
STRATA_REQUIRE_RX7800XT=1 ctest --test-dir /path/to/hip-build --no-tests=error -V -R '^hip_swift_session7_ab$'
```

対象のgfx1101/Wave32がなければこのコマンドは失敗します。通常のCTestではGPUがない環境でスキップできます。アーキテクチャが合うデバイスを列挙から選ぶため、内蔵GPUが先頭でも誤ってそちらを検証しません。

- **BF16 PFG:** 3種類の列タイル、端数トークン・列、パディング付きストライド、上書きと加算を個別に確認。
- **FP16 PFG:** 同じデータでBK32/BK64を切り替え、両方をFP64参照と比較。
- **GDN A/B:** 従来のGSU3とBF16 WMMAをそれぞれ実行。WMMAは直接起動し、フォールバックで合格できないようにする。演算順が違うため、WMMAの判定はビット一致ではなくFP64参照に対する誤差。
- 結果が正常でも、実モデルのトークン一致・生成速度・品質は別途確認する。これは実測済みの記録ではなく、実機用の検査経路。

NanoのGPU選択・内蔵MTP・ローカル計測は [Desktopの手順](../NEMOCHONK_DESKTOP.md) を参照。

NanoのネイティブMoEでは、GPU上の格納先と転送完了が確認できない昇格を使いません。CPU上の挙動検査で成功しても、ネイティブH2D配線済みの証拠ではありません。

## Streamed QSA: test the verification-width boundary before changing the resolver

Only for single-session Swift sparse QSA with four cells per page and streamed
main KV. Dense selection already has a union fast path; fully resident KV does
not need the resolver. This is separate from NemoChonk.

The current planner allows `floor(VRAM slots / 514)` rows per resolver call
(the static bound for the 2,051-cell selector, including a partial boundary
page). Page-aligned settings sufficient for a single call:

| Actual verification rows | Pages | KV-resident cells |
| ---: | ---: | ---: |
| 3 | 1,542 | 6,168 |
| 6 | 3,084 | 12,336 |
| 8 | 4,112 | 16,448 |

For a route that actually verifies 8 rows at saturated width, A/B
`--kv-resident 16384` against `--kv-resident 16448`. This changes only the
window budget: for K8V4 at 816 bytes/cell over ten QSA layers, the 64-cell
difference adds 510 KiB of KV payload plus map bookkeeping. At 16,384, the
planner resolves 7+1 rows; at 16,448 it resolves all 8 together. The logical
map/copy graph nodes are 4 versus 2 per eligible QSA layer, not a measured gain
or a promise of fewer PCIe bytes. Confirm the actual negotiated window after
memory planning and recorded verification width, not just the CLI arguments.

Keep GGUF, model settings, prompt IDs, verification route and width, and seed
fixed. Use the same clean start for each arm and a prompt beyond the resident
window; compare exact committed IDs, continuation, late decode, first-token
latency, expert residency, map/copy GPU time, KV misses and peak VRAM/swap.
Record counters in a diagnostic pass, then time warm ABBA with counters off.
At 32,768 resident cells the existing planner already fits width 8, so there
is no split to remove. A dynamic sparse-union admission path is worth prototyping
only at tight windows that still split: prove fit before mutating the page map,
do not read candidate IDs back to the CPU, and preserve the existing overflow
fallback. No new runtime flags or defaults are introduced by this test plan.

## Opt-in block-prefix scan and exact certificates

`STRATA_SWIFT_VERIFY_QSA_PAGE_SCAN=1` replaces the generic cell/predecessor
walk only for the normal, single-session Swift IQ3_XXS selector on Linux HIP
gfx1101 Wave32, with streamed KV, full model on one device, width 1–8 and the
2,051-cell / four-cell-page geometry. It reuses the existing strict resolver.
No extra allocation, kernel launch, CPU transfer, grouping change or score
change is introduced. The old resolver remains the default. The receipt is
`verify: Swift streamed KV block-prefix page scan recorded`; it indicates
the route was recorded, not that a board A/B passed. The alternate long
selector (`STRATA_SELECT_LONG=1` when active), mixed/split and multisession
remain on their existing paths.

For a fully populated sparse row the source-level ID reads are
4,101 (cell plus predecessor) versus 1,026 (quad endpoints); the drop of
3,075 reads is logical, not DRAM bytes. Test separately from the serving-window
boundary: hold the KV budget fixed, capture the same selectors, verify all
committed IDs and resumed continuation, and account for KV misses/evictions
before comparing latency. The physical placement of pages can vary because
device threads request pages in a different order.

`proofs/lean/SwiftQsaProofs.lean` checks the arithmetic capacity boundary,
page-start shape including a partial page, endpoint coverage, exact page union,
and signed interval bounds for an exact-integer multihead ReLU score.
`tools/research/swift_qsa_certificates.py` is a CPU reference for two unshipped
GPU candidates: exact ordered prefix fit and groupwise score bounds. For exact
prefix fit the capacity test must precede any resolver mutation; for the score
bound no group with a bound equal to the cutoff may be skipped. FP32 GPU
reduction, rounding, cancellation, NaNs, score order, and the usefulness
of real group bounds remain separate gates. Neither prototype is wired to
live inference. Slot map/hash identity and the historical speed-candidate
ledger are separate work; no model download is required here.

Reproduce proof checks with the pinned toolchain from `lean-toolchain`:

```sh
python3 tools/check_lean_proofs.py proofs/lean/SwiftQsaProofs.lean
python3 -m unittest discover -s tests -p 'test_swift_qsa_*.py'
```

The twelve audited theorem statements depend only on a subset of Lean Core's
`propext`, `Classical.choice`, and `Quot.sound`; no new assumptions are
registered globally. The Lean model states the selector's input-layout
contract, not the behavior of every live selector or of the GPU memory system.
