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
