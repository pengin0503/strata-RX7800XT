# RX 7800 XT Headless Linux 運用ガイド（Ryzen 7 9700X iGPU 表示分離）

> **対象環境**: AMD Ryzen 7 9700X (8C/16T Zen 5 CCD 4nm + 2-CU RDNA 2 iGPU 6nm IOD, 65W TDP / 88W PPT) + 32 GB DDR5-5600 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM)  
> **OS構成**: **Ubuntu 24.04.5 LTS 専用**（Linux-only · ROCm 10.2 KFD + RTX 3060 12 GB `sm_86` OCuLink Gen3 x4 `--gpu2` 2-GPU ヘテロ構成）  
> **目的**: Ubuntu の 2D デスクトップ表示を 9700X 内蔵 iGPU (`gfx1036`) へ移管し、RX 7800 XT を完全 Headless 化することで、Strata の VRAM 予算を `15360 MiB` (`15.00 GiB`) から **`15872 MiB` (`15.50 GiB`, `+512 MiB`)** へ引き上げる。

## 1. 発熱・寿命の安全性（9700X iGPU 2D表示）

「CPU 内蔵 GPU に画面出力を任せると CPU 温度が上がり、寿命が縮むのでは？」という懸念は、Ryzen 7 9700X のチップレット構造上 **実害レベルでは発生しません**。

### 物理アーキテクチャ上の分離（4nm CCD vs 6nm IOD）
- Ryzen 7 9700X の 2-CU RDNA 2 iGPU は、CPU コアが載る **4nm Zen 5 CCD** ではなく、メモリコントローラや PCIe I/O と同じ **6nm I/O Die (IOD)** 上に物理的に分離配置されています。
- 6nm IOD はチップ面積に余裕があり熱密度が低いため、2D デスクトップ描画（端末、ブラウザ、`agy` IDE 等の合成処理）による発熱が Zen 5 CPU コアのブースト温度やホットスポットを押し上げる影響は軽微です。

### 消費電力・寿命・システム全体へのメリット
| 観点 | Display 接続 RX 7800 XT (`15360 MiB`) | 9700X iGPU 2D 表示 + Headless RX 7800 XT (`15872 MiB`) |
| --- | --- | --- |
| **iGPU 追加消費電力** | 0 W（無効時） | **約 2〜5 W**（2D 合成・動画デコード軽負荷時） |
| **CPU / IOD 寿命への影響** | 基準 | **無視できる水準**（65W TDP / 88W PPT 枠内の極小負荷。定格 $T_{\text{jMax}} = 95\,^\circ\text{C}$ に対し十分低い温度域で動作） |
| **RX 7800 XT アイドル電力・発熱** | ディスプレイ出力維持のため GDDR6 クロック・アイドル電力が上昇しやすい | ディスプレイエンジン停止により **アイドル消費電力・温度が低下** |
| **Strata 利用可能 VRAM** | `15360 MiB` (`15.00 GiB`) | **`15872 MiB` (`15.50 GiB`, `+512 MiB`)** |
| **UI 応答性（LLM 推論中）** | RX 7800 XT 高負荷時に GNOME Wayland がカクつく場合あり | コンポジタが iGPU 側で独立動作し **Compositor Stutter ゼロ** |

結論として、システム全体の発熱収支はむしろ改善し、9700X の寿命に悪影響を与えることなく `+512 MiB` の VRAM 余裕と快適な IDE / 端末操作を両立できます。

## 2. デュアルブート配線＆BIOS設定（Win11ゲームとLinux LLMの両立）

Windows 11 では RX 7800 XT でゲームをプレイし、Ubuntu 24.04.5 LTS では 9700X iGPU 表示＋Headless RX 7800 XT を使うための配線と UEFI 設定です。

### 配線方式の選択

- **Option A（推奨）: モニタ 2 入力デュアルケーブル配線**
  - **Monitor Input 1 (DP / HDMI)** -> **RX 7800 XT**（Windows 11 ゲーム・通常利用）
  - **Monitor Input 2 (HDMI / DP)** -> **マザーボード映像出力（9700X iGPU）**（Ubuntu 24.04.5 LTS LLM 最適化）
  - ケーブル抜き差し不要。OS 切替時はモニタ側の入力切替（または自動入力検出）のみで完結します。
  - *補足*: Windows 11 側で「拡張ディスプレイ」として iGPU 側が仮想認識される場合は、Windows の「ディスプレイ設定」で RX 7800 XT 接続側のみ「1 のみに表示する」に固定してください。
- **Option B（代替）: シングルケーブル差し替え**
  - モニタ入力が 1 系統のみの場合、Ubuntu 起動前に電源オフ状態でケーブルを RX 7800 XT からマザーボード側へ差し替えます。コネクタ摩耗を避けるため、可能な限り Option A を推奨します。

### BIOS / UEFI 必須設定

マザーボードの UEFI 設定画面（AMD CBS / NBIO Common Options / GFX Configuration 等）で以下を設定します。

| 設定項目 | 推奨値 | 理由 |
| --- | --- | --- |
| **Integrated Graphics** | `Force`（または `Enabled`） | dGPU（RX 7800 XT）装着時に自動で iGPU が無効化される挙動を防ぎ、両方を常時認識させる。 |
| **UMA Mode** | `UMA_SPECIFIED` | UMA サイズを手動指定可能にする。 |
| **UMA Frame Buffer Size** | **`512M`**（最小限の固定値） | 2D デスクトップ表示には 512 MiB で十分。大きく確保しすぎると 32 GB DDR5 ホストメモリが減少し、**Strata `0-SSD` の host PLE / KV キャッシュ領域（約 31.5 GiB 確保が目標）**を圧迫するため必ず小さく保つ。 |
| **Primary Video Device** | `PCIe Video`（PEG）推奨 | BIOS 画面・GRUB・Windows 11 起動画面を RX 7800 XT 側へ出力したい場合に便利（Ubuntu 側で iGPU 出力へ切替）。Ubuntu 専用モニタ入力を主にする場合は `IGD Video` でも可。 |
| **Above 4G Decoding / Re-Size BAR** | `Enabled` | ROCm 10.2 での VRAM フルマッピングおよび Win11 ゲーム性能維持のため有効のまま維持。 |

## 3. Ubuntu 24.04.5 LTS Wayland/GNOME コンポジタを iGPU 固定にする手順

Ubuntu 起動後、DRM デバイス番号と PCI ID を確認し、GNOME Shell (Mutter) が RX 7800 XT の VRAM を一切掴んでいないことを検証します。

### 3.1 DRM カードと PCI ID の特定

以下のコマンドで `card0` / `card1` がどちらの GPU に対応するか確認します（ベンダー ID は AMD 共通で `0x1002`）。

```bash
for card in /sys/class/drm/card[0-9]; do
  dev="$card/device"
  echo "=== $(basename "$card") ==="
  echo "  PCI Slot : $(basename "$(readlink -f "$dev")")"
  echo "  Vendor   : $(cat "$dev/vendor")"
  echo "  Device   : $(cat "$dev/device")"
done
```

- **RX 7800 XT (`gfx1101`, Navi 32)**: `Device = 0x747e`
- **Ryzen 7 9700X iGPU (`gfx1036`, Raphael / Granite Ridge IOD)**: `Device = 0x164e`（一部リビジョンでは `0x13c0` 等、いずれにせよ `0x747e` 以外の AMD PCI ID）

`lspci -nn | grep -iE 'vga|display|3d'` でも同様に PCI スロットと `[1002:xxxx]` を確認できます。

### 3.2 RX 7800 XT のデスクトップ VRAM 使用量が `0 MiB` であることを確認

LLM プロセスを起動していない状態で、RX 7800 XT の VRAM 使用量を確認します。

```bash
# 1) sysfs で直接確認（RX 7800 XT 側の cardN を指定）
for card in /sys/class/drm/card[0-9]; do
  id=$(cat "$card/device/device" 2>/dev/null || continue)
  if [ "$id" = "0x747e" ]; then
    used=$(cat "$card/device/mem_info_vram_used")
    total=$(cat "$card/device/mem_info_vram_total")
    printf "RX 7800 XT (%s): used=%d MiB / total=%d MiB\n" \
      "$(basename "$card")" "$((used / 1024 / 1024))" "$((total / 1024 / 1024))"
  fi
done

# 2) amd-smi で VRAM とプロセスを確認
amd-smi monitor -v -p
amd-smi process
```

- **正常判定**: `amd-smi process` に `gnome-shell` / `Xwayland` / ブラウザ等のプロセスが一切表示されず、RX 7800 XT の `mem_info_vram_used` が実質 `0 MiB`（ドライバ最小管理領域の数 MiB〜数十 MiB 以内、コンポジタ占有なし）であれば Headless 化成功です。

### 3.3 GNOME (Mutter) が dGPU を掴む場合の udev ルール固定（任意）

通常、モニタが iGPU 側（Option A で Ubuntu 起動中に Input 2 がアクティブ）にのみ接続されていれば Mutter は自動的に iGPU をプライマリ選択します。もしデュアルケーブル環境で GNOME が RX 7800 XT (`0x747e`) 側をプライマリ GPU として掴み、数百 MiB の VRAM を消費してしまう場合は、以下の udev ルールで iGPU を明示固定します。

> **注意**: 以下の `ATTRS{device}=="0x164e"` は、手順 3.1 で確認した **9700X iGPU 側の実際の PCI Device ID** に置き換えてください（RX 7800 XT の `0x747e` を指定しないこと）。

```bash
sudo tee /etc/udev/rules.d/61-mutter-primary-gpu.rules > /dev/null <<'EOF'
SUBSYSTEM=="drm", ENV{DEVTYPE}=="drm_minor", ENV{DEVNAME}=="/dev/dri/card[0-9]", SUBSYSTEMS=="pci", ATTRS{vendor}=="0x1002", ATTRS{device}=="0x164e", TAG+="mutter-device-preferred-primary"
EOF

sudo udevadm control --reload-rules
sudo reboot
```

再起動後、`journalctl -b --no-pager | grep -i "primary"` で Mutter が iGPU 側の `/dev/dri/card*` を primary として選択していること、および手順 3.2 で RX 7800 XT のデスクトップ VRAM 使用量が解放されていることを確認します。

## 4. ROCm 10.2 デュアルGPU分離（`gfx1101` vs `gfx1036` iGPU）

9700X iGPU を有効化すると、ROCm ランタイム（`rocminfo` / HIP）は **dGPU (`gfx1101`) と iGPU (`gfx1036`) の両方を GPU エージェントとして列挙**します。

### 最重要ピットフォール
- デバイス列挙順（`GPU 0` / `GPU 1`）はカーネル初期化順や PCIe 列挙に依存し、環境やカーネル更新によって **iGPU (`gfx1036`) が index `0` に来るケース**があります。
- 可視デバイスを固定せずに Strata や ROCm ワークロードを起動すると、非対象かつ低性能な 2-CU iGPU (`gfx1036`) を掴んでクラッシュ・異常低速・メモリ不足を引き起こします。

### 必須対策: `tools/DETECT-GFX1101-HEADLESS-LINUX.sh --eval` による自動ピン留め

必ずリポジトリ同梱の検出スクリプトを使って `gfx1101` の実インデックスを動的判定し、`HIP_VISIBLE_DEVICES` および `ROCR_VISIBLE_DEVICES` を環境変数へエクスポートしてから実行してください。

```bash
# 現在の検出結果を確認（dry-run / 表示）
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh

# シェルへ HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES を安全に適用
eval "$(bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh --eval)"

# 適用結果の確認（gfx1101 単一のみが見えていること）
echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}"
rocminfo | grep -E "Name:|Marketing Name:"
```

- `rocminfo` の出力に `gfx1101`（Radeon RX 7800 XT）のみが GPU として現れ、`gfx1036` が除外されていれば分離完了です。
- Headless 判定が通った環境でのみ、Linux 側プロファイルの **`15872 MiB` (`15.50 GiB`)** 予算を適用します（Display 接続時や判定未確認時は安全側の `15360 MiB` を維持）。

## 5. 9700X IOD/iGPU + RX 7800 XT 同時温度監視コマンド

運用初期に「9700X iGPU の温度が本当に安全か」「Headless RX 7800 XT の温度・電力が適切か」を並べて確認するための監視コマンドです。

### 5.1 `lm-sensors` による CPU (`k10temp`) + GPU (`amdgpu-pci-*`) 一括監視

```bash
# 未導入の場合のみインストール
sudo apt-get update && sudo apt-get install -y lm-sensors

# 1秒間隔で 9700X (Tctl/Tccd1) と iGPU / dGPU (edge/junction/mem) を同時監視
watch -n 1 'sensors k10temp-pci-* amdgpu-pci-*'
```

- **`k10temp-pci-*`**: `Tctl`（CPU 制御温度）および `Tccd1`（Zen 5 CCD 温度）を表示します。
- **`amdgpu-pci-*`**: 2 つのブロックが出力されます。PCI アドレスが大きい方（CPU 内部バス側）が 9700X iGPU、`junction` / `mem` / ファン回転数を持つ方が RX 7800 XT です。

### 5.2 `amd-smi monitor` による GPU 電力・温度・VRAM リアルタイム監視

```bash
# 電力(-p)・温度(-t)・GFX使用率(-u)・メモリ使用率(-m)・VRAM使用量(-v) を 1 秒間隔で表示
amd-smi monitor -p -t -u -m -v -w 1
```

### 5.3 安全温度しきい値の目安

| センサー項目 | アイドル / 2D 表示時の目安 | 高負荷（LLM 推論）時の安全域 | 注意・見直しライン |
| --- | --- | --- | --- |
| **9700X `Tctl`** (`k10temp`) | $40\text{–}55\,^\circ\text{C}$ | $65\text{–}85\,^\circ\text{C}$ | $> 90\,^\circ\text{C}$ 連続（定格上限 $95\,^\circ\text{C}$） |
| **9700X iGPU `edge`** (`amdgpu-pci-*`) | $35\text{–}50\,^\circ\text{C}$ | $45\text{–}60\,^\circ\text{C}$ | $> 80\,^\circ\text{C}$ 連続 |
| **RX 7800 XT `edge`** | $30\text{–}45\,^\circ\text{C}$ | $60\text{–}78\,^\circ\text{C}$ | $> 85\,^\circ\text{C}$ |
| **RX 7800 XT `junction` (Hotspot)** | $35\text{–}50\,^\circ\text{C}$ | $75\text{–}95\,^\circ\text{C}$ | $> 105\,^\circ\text{C}$（仕様上限 $110\,^\circ\text{C}$） |
| **RX 7800 XT `mem` (GDDR6)** | $40\text{–}55\,^\circ\text{C}$ | $70\text{–}88\,^\circ\text{C}$ | $> 95\,^\circ\text{C}$ |

## 6. 関連ドキュメント

- [AGENTS.md](../AGENTS.md) — プロジェクト全体ルール・OS 別プロファイル分離・`0-SSD` 不変条件
- [NEXT_ACTION.md](NEXT_ACTION.md) — 現在の最優先タスクと実行順
- [AGY_LINUX_COLDSTART_PLAYBOOK.md](AGY_LINUX_COLDSTART_PLAYBOOK.md) — Ubuntu 24.04.5 LTS 環境のコールドスタート手順
- [RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md](ARCHIVE_RX7800XT_HISTORICAL_LOGS.md) — Windows 11 / Ubuntu 24.04.5 LTS デュアル OS ROCm 10.2 運用詳細
- [RX7800XT_MEASURED_LEDGER.md](RX7800XT_MEASURED_LEDGER.md) — RX 7800 XT 実測台帳（VRAM 予算・スループット計測記録）
