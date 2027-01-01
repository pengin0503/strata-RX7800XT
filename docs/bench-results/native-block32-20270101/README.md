# Block32 射影と FFN の実機照合

2027-01-01 JST、基準 `c7a475265`。[実行バイナリ](binaries.sha256) と [判定行の抜粋](receipt.txt)。Ubuntu、RX 7800 XT gfx1101 KFD 03:00.0、RTX 3060 sm_86 CUDA 07:00.0 を順次使用。モデル読込なし。swap 無効、pswpin/out は前後とも 0/0。SSD 書込みの追跡、速度、2GPU 同時推論、品質・採用判定は対象外。

## RX の最小反例

K=1024、N=80、M=1、split=1、係数1、softcap 無効。Q4_0 の全列で d=0.25、k=0 のコード7、X[0]=−0.5、残りの X はゼロ。従って全列の答えは 0.125。**X[1] を +0 から −0 に変えるだけで、全80列が 0x3e000000 とその直前の 0x3dffffff の間で入れ替わった。** M16 と M32 は相互にビット一致。重みと入力の実バイトを各回読み戻して照合した。[sign.csv](sign.csv) の各セルは FP32 ビット列。

|残りの X|CPU と異なる列 / 80|全 +0 との相違|
|---|---:|---:|
|全 +0（plus と再試行 flip0）|16|0|
|k=1 のみ −0（flip1）|64|80|
|k=2、15、16 のどれか1個だけ −0|各16|各0|
|k=1..15 のみ −0、または全 −0|各64|各80|

列 n に対して i=n%16。k>0 は基本コード8。n/16 の整数商が 0,1,2,3,4 の順に、1..i、16..15+i、32..31+i、1024−i..1023、k=i のみをコード7にした。i=0 はすべて空。従って n=0 では重みも k=0 以外はゼロ。n=1 では k=1 の重みも −0.25。両列で符号変更への反応が逆。これは端から端までの観測で、WMMA 命令そのものに原因を限定できない。元の失敗を全て説明したとも言えない。

## 既存試験と対照

通常ビルドは4形式すべて repack 照合後、最初の CPU 比較で終了コード1。M1 direct・融合 GU・後続の M と split は未到達。ホスト単体試験は各145,840値で成功。停止した比較の内訳を同じ HSACO とデバッグ用ホストで各2回取得した。[rx.csv](rx.csv) は各列の4出力が同一。表は1回分の各80値を集計した。

|形式|最初の n|GPU / CPU の FP32 ビット|不一致|最大絶対差|相対 L2|
|---|---:|---|---:|---:|---:|
|Q4_0|4|3ea00002 / 3ea00000|31|9.537e−7|9.041e−8|
|Q4_1|0|c07afffc / c07b0000|60|2.861e−6|2.272e−7|
|Q8_0|0|c3081bff / c3081c00|38|2.146e−5|6.606e−8|
|IQ4_NL|6|41c80003 / 41c80000|28|1.526e−5|8.154e−8|

[prefix.csv](prefix.csv) は元の X の先頭 1/16/32/256/512/1024 個を残し、以降を +0 にした24回。CPU は同じ入力で `Block32ProjectionReference::build` → `at(0,n,1,0)`。先頭1個でも順に29/14/3/24列に差。全長では元の出力を再現。[masked.csv](masked.csv) は X を先頭1個に固定し、元の Q4_0 重みの各行で指定範囲より後のコードだけ8にした6回。係数は維持。いずれも M16/M32 間は全列一致。

## RTX の数値試験

[cuda.csv](cuda.csv) の nv0〜nv56 は Gate、Up、Down それぞれに wire 2/3/8/20 を使う全64組。H=512、I=256。8組ずつ8回、全て rc=0、通常の `batch_receipts` で順序と UUID を照合。UUID はドライバの PCI 情報と一致し、保存時に省略。NVML はドライバとライブラリの版不整合で利用不能。CUDA は直接実行した。11通りの M × 3出力と Graph 2通りで計2,240行。最大相対 L2 は i8/f16 が 6.965e−5 未満、out-f16 が 2.269e−4 未満、graph が 2.137e−4 未満。

追加の4組では share、wide128、wide256 が各 rc=0。share は M1 が selected/eligible=52/76、MMA が32/48。対照を含むプロセス集計。wide は各15通りの M で幅64および同じ幅の compact 無効との出力照合を通過。エンジン内の割当差は幅128で299,008 B、256で598,016 B。実モデルのピーク差は不明。wide の出力は通常用の読み取り関数では両方とも None。

## 再現

リポジトリ直下で既存ビルドを使用。事前に [実機条件](../../../AGENTS.md) と空き状態を確認。失敗した形式も記録し、個別の終了コードを保持する。

```bash
cmake --build build-kfd-native --target bench_cuda_q8_ffn_sm86 bench_kfd_q8_projection test_kfd_q8_projection_fixture_ref -j 3
cmake --build build-kfd-native-hsaco --target glimmer_block32_m1_gfx1101_hsaco glimmer_block32_gu_gfx1101_hsaco glimmer_q4_0_projection_gfx1101_hsaco glimmer_q8_projection_gfx1101_hsaco glimmer_iq4_nl_projection_gfx1101_hsaco glimmer_q4_1_projection_gfx1101_hsaco glimmer_dflash2_gfx1101_hsaco -j 3
build-kfd-native/test_kfd_q8_projection_fixture_ref
for opt in --q4_0 --q4-1 '' --iq4-nl; do
  rc=0
  build-kfd-native/bench_kfd_q8_projection build-kfd-native-hsaco/hsaco $opt --m1-direct --fused-gu || rc=$?
  echo "RX ${opt:-Q8_0} rc=$rc"
done
python3 -B - <<'PY'
from tools import native_cuda_model_fixture as c
from itertools import product
from pathlib import Path
import subprocess,re,os
from tempfile import mkdtemp
d=Path(mkdtemp()); print(d)
comb=list(product(sorted(c.WIRES),repeat=3))
for start in range(0,len(comb),8):
 t=comb[start:start+8]
 proc=subprocess.run(c.triplet_argv('build-kfd-native/bench_cuda_q8_ffn_sm86',t),capture_output=True,text=True)
 log=proc.stdout+proc.stderr
 (d/f'nv{start}.log').write_text(log)
 uuid=re.search('uuid=(GPU-[0-9a-fA-F-]+)',log)
 success=proc.returncode==0 and uuid and c.batch_receipts(uuid[1],log)==t
 print(start,proc.returncode,bool(success),log.count('[PASS] SM86'),flush=True)
 if not success:
  raise SystemExit(1)
PY
for mode in '--share-x' '--relay-batch 128 --compact-wide' '--relay-batch 256 --compact-wide'; do
  STRATA_CUDA_SM86_RECEIPTS=1 build-kfd-native/bench_cuda_q8_ffn_sm86 --triplet 2 20 3 --triplet 20 2 8 --triplet 8 3 2 --triplet 3 8 20 $mode || exit 1
done
grep '^pswp' /proc/vmstat
```

最小反例のみを再取得する場合は次の手順を使う。基準リビジョンの115行目は CPU 参照構築直前、155行目は両カーネル終了後の最初の照合。独立した一時プロセス内の合成入力だけを差し替える。停止時に取得する80値を試験の合格には数えない。

```bash
D=$(mktemp -d)
export D
g++ -g -Og -DNDEBUG -std=gnu++23 -march=native -Iengine/include -Iengine/src/kfd_native engine/src/kfd_native/bench/bench_kfd_q8_projection.cpp -o "$D/bench-debug" || exit 1
python3 -B - <<'PY'
import struct
from pathlib import Path
import os
base=Path(os.environ['D'])
w=bytearray()
for n in range(80):
 for b in range(32):
  w.extend(struct.pack('<H',0x3400))
  def code(k):
   if k==0:return 7
   idx=n%16
   neg=[k<=idx,16<=k<16+idx,32<=k<32+idx,1024-idx<=k, k==idx][n//16]
   return 7 if neg else 8
  w.extend(code(b*32+i)+16*code(b*32+i+16) for i in range(16))
assert len(w)==46080
(base/'sign.bin').write_bytes(w)
for name,lim in [('plus',1),('minus16',16),('minus',1024)]:
 (base/f'{name}.bin').write_bytes(struct.pack('<1024e',-.5,*[-0.0 if j<lim else 0. for j in range(1,1024)]))
for k in (0,1,2,15,16):
 data=bytearray((base/'plus.bin').read_bytes())
 if k:data[2*k+1]=128
 (base/f'flip{k}.bin').write_bytes(data)
PY
for n in plus minus16 minus flip0 flip1 flip2 flip15 flip16; do
  gdb -q -nx -batch -ex 'set debuginfod enabled off' -ex 'set disable-randomization off' \
    -ex 'break bench_kfd_q8_projection.cpp:115' -ex 'break bench_kfd_q8_projection.cpp:155' -ex run \
    -ex "restore $D/sign.bin binary (long)w" -ex "restore $D/$n.bin binary (long)a" \
    -ex "dump binary memory $D/w-read.bin w w+46080" -ex "dump binary memory $D/a-read.bin a a+1024" \
    -ex continue -ex "dump binary memory $D/$n-16.bin old old+80" -ex "dump binary memory $D/$n-32.bin result result+80" \
    --args "$D/bench-debug" build-kfd-native-hsaco/hsaco --q4_0 || exit 1
  cmp "$D/sign.bin" "$D/w-read.bin" && cmp "$D/$n.bin" "$D/a-read.bin" && cmp "$D/$n-16.bin" "$D/$n-32.bin" || exit 1
done
python3 -B - <<'PY'
import os,struct
from pathlib import Path
d=Path(os.environ['D'])
read=lambda n: struct.unpack('<80I',(d/f'{n}-16.bin').read_bytes())
a=read('plus')
for name in ('plus','minus16','minus','flip0','flip1','flip2','flip15','flip16'):
 b=read(name)
 print(name, sum(i!=0x3e000000 for i in b),sum(i!=j for i,j in zip(a,b)))
PY
```
