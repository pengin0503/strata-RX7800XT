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
