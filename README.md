# LED Audio Spectrogram (64×32 RGB LED Matrix)

64×32 RGB LEDマトリックスパネル（`ESP32-LEDPRO-R2`）と macOS ホストPCを Wi-Fi UDP で連携させる、リアルタイムオーディオビジュアライザ / スペクトログラムシステムです。

ホストPC側で音声取得・FFT解析・エフェクト描画を行い、RGB565 フレームを Wi-Fi UDP で ESP32 へ転送する構成のため、**一度 ESP32 に書き込めば、エフェクト追加や調整時にマイコンの再書き込みが不要**です。

---

## 主な特徴

- **5種類のビジュアライゼーションエフェクト**:
  - `Peak Hold Bars`: ピークホールド付き周波数バー（32 / 64 バンド）
  - `Waterfall Spectrogram`: 時間経過で上へスクロールするスペクトログラム
  - `Mirror Spectrum`: 中央から上下対称に伸びるミラーバー
  - `Oscilloscope Waveform`: 立ち上がりゼロクロストリガー＆残光付き波形表示
  - `Now Playing`: 再生中の曲名・アーティスト名（日本語対応・自動横スクロール）＋背景ミニスペクトラム
- **macOS 再生中の曲情報連携**:
  - Apple Music / Spotify / Chrome・Safari の YouTube タブから自動取得（`brew install media-control` 導入時は YouTube Music やその他アプリ全般にも対応）。
  - 曲切替時だけ数秒間 `Now Playing` を自動表示し、元のエフェクトへ戻る機能を搭載。
- **日本語 / English 切替 UI & アプリ内ガイド**:
  - デフォルト日本語 UI（右上のメニューから英語へ即時切替可能）。
  - アプリ内の「設定ガイド」ボタンから、Wi-Fi・BlackHole 2ch・トラブルシューティング手順を確認可能。
- **日常運用向けの便利機能**:
  - 設定の自動保存・復元（`~/Library/Application Support/led-audio-spectrogram/settings.json`）
  - ワンクリック一括開始（`すべて開始`）＆ 起動時自動スタート
  - メニューバー常駐（`QSystemTrayIcon`）＆ macOS `.app` ランチャー生成（`--install-app`）
- **ハードウェア安全設計**:
  - 過電流・発熱防止のため、ホスト側・ESP32 側の両方で輝度を **最大 50%（`128 / 255`）** にクランプ。
  - UDP パケットが **3 秒間** 途絶えると LED パネルを自動消灯。

---

## 必要なハードウェア

- **LED マトリックスパネル**: P4 64×32 RGB LED パネル（HUB75 1/16スキャン、`FM6124` 系ドライバでは `clkphase = false` 設定済み）
- **コントローラ**: MicroFan `ESP32-LEDPRO-R2`（ESP32-WROOM-32E / 16MB Flash）
- **外部電源**: DC 5V / 4A 電源アダプタ（USB 給電のみでは電流不足となるため必須）

---

## クイックスタート

### 1. ESP32 ファームウェアの書き込み

[PlatformIO CLI](https://platformio.org/) を使用します（例: `brew install platformio`）。

```bash
cd firmware
cp include/secrets.h.example include/secrets.h
```

`firmware/include/secrets.h` を開き、自宅の **2.4GHz 帯 Wi-Fi** の SSID とパスワードを記入してください（ESP32 は 5GHz 非対応です）。その後、USB-C で接続して書き込みます。

```bash
pio run -t upload
```

### 2. macOS ホストアプリのセットアップと起動

[uv](https://docs.astral.sh/uv/)（Python パッケージマネージャ）を使用します（例: `brew install uv`）。

```bash
cd host
uv sync
uv run python -m led_spectrogram.main
```

### 3. macOS `.app` ランチャーの作成（任意）

Finder / Spotlight / Dock から直接起動したい場合は以下を実行します（`~/Applications/LED Spectrogram.app` が生成されます）。

```bash
cd host
uv run python -m led_spectrogram.main --install-app
```

---

## Mac のシステム音を可視化する設定（BlackHole 2ch）

マイク入力だけでなく Mac で再生している音楽・動画を可視化するには、仮想オーディオデバイス [BlackHole 2ch](https://existential.audio/blackhole/) を使います。

1. `brew install blackhole-2ch` でインストールします。
2. macOS 標準の **Audio MIDI 設定** を開き、左下の「＋」→ **複数出力装置を作成** を選択します。
3. 普段使うスピーカー／イヤホンと **BlackHole 2ch** の両方にチェックを入れ、macOS のサウンド出力先に指定します。
4. 本アプリの「入力デバイス」で `BlackHole 2ch` を選び、「すべて開始」を押します。

---

## トラブルシューティング

- **`led-spec.local` に接続できない**:
  - ルーター設定により mDNS（マルチキャスト）が遮断されている場合があります。`cd firmware && pio device monitor -b 115200` で ESP32 の IP アドレスを確認し、アプリの「接続先 IP/ホスト」へ直接入力して「接続テスト」を押してください。
- **テストパターンだけをコマンドラインから送りたい**:
  ```bash
  cd host
  uv run python -m led_spectrogram.main --test-pattern --pattern color_bars --duration 5
  ```

---

## テスト・開発

```bash
# ESP32 ビルド確認
cd firmware && pio run

# ホスト単体テスト
cd host && QT_QPA_PLATFORM=offscreen uv run pytest -v
```

---

## ディレクトリ構成

- `firmware/`: ESP32-LEDPRO-R2 用 UDP フレームバッファレシーバ（PlatformIO / C++）
- `host/`: macOS 用 音声取得・FFT解析・エフェクト描画・PySide6 GUI（Python / uv）
- `docs/`: ハードウェアピン配置・UDP 通信プロトコル仕様書

## License

[MIT License](LICENSE)
