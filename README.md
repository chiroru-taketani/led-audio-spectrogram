# LED Audio Spectrogram (64×32 RGB LED Matrix)

64×32 RGB LEDマトリックスパネル（`ESP32-LEDPRO-R2`）と macOS ホストPCを Wi-Fi UDP で連携させる、リアルタイムオーディオビジュアライザ / スペクトログラムシステムです。

ホストPC側で音声取得・FFT解析・エフェクト描画を行い、RGB565 フレームを Wi-Fi UDP で ESP32 へ転送します。また、ESP32 上の温湿度センサー（`AHT20`）の計測値も UDP でホストPCへ返送する双方向構成のため、**一度 ESP32 に書き込めば、エフェクト追加や調整時にマイコンの再書き込みが不要**です。

---

## 主な特徴

- **9種類のビジュアライゼーションエフェクト**（切替時は滑らかなフェードアウト／フェードイン遷移に対応）:
  - `Peak Hold Bars`: ピークホールド付き周波数バー（32 / 64 バンド）
  - `Waterfall Spectrogram`: 時間経過で上へスクロールするスペクトログラム
  - `Mirror Spectrum`: 中央から上下対称に伸びるミラーバー
  - `Oscilloscope Waveform`: 立ち上がりゼロクロストリガー＆残光付き波形表示
  - `Now Playing`: 再生中の曲名・アーティスト名（12px 日本語ピクセルフォント同梱・自動横スクロール）＋背景ミニスペクトラム
  - `Beat Ripples`: 低音ビートで同心円リングが発火し、交差点が干渉発光する波紋エフェクト
  - `Synthwave Horizon`: 低音で脈動するスリット入り太陽と 3D 遠近グリッド＋地平線スペクトラム
  - `Beat Fireworks`: 重力・空気抵抗・残像トレイル付き放射花火＋中高音星屑スパーク
  - `Env Monitor`: デジタル時計＋ESP32 オンボード `AHT20` センサーの室温・湿度モニター
- **7種類のカラーマップ**:
  - `Neon Spectrum`, `Fire`, `Cyan-Magenta`, `Matrix Green`, `Aurora`, `Synthwave`, `Sunset Gold`
- **AHT20 温湿度センサー連携 & 無音時自動切替**:
  - ESP32 の `AHT20` から 2 秒ごとに温度・湿度を UDP 返送し、GUI および `Env Monitor` に表示。
  - 無音状態が 3 秒続くと自動で `Env Monitor` に切り替わり、再生再開で元のエフェクトへ即座に復帰（チェックボックスで ON/OFF 可能）。
- **macOS 再生中の曲情報連携**:
  - Apple Music / Spotify / Chrome・Safari の YouTube タブから自動取得（`brew install media-control` 導入時は YouTube Music やその他アプリ全般にも対応）。
  - 曲切替時だけ数秒間 `Now Playing` を自動表示し、元のエフェクトへ戻る機能を搭載。
- **日本語 / English 切替 UI & 日常運用向け機能**:
  - デフォルト日本語 UI（右上のメニューから英語へ即時切替可能）、アプリ内「設定ガイド」搭載。
  - 設定の自動保存・復元（`~/Library/Application Support/led-audio-spectrogram/settings.json`）。
  - ワンクリック一括開始（`すべて開始`）・起動時自動スタート・メニューバー常駐・macOS `.app` ランチャー生成（`--install-app`）。
- **ハードウェア安全設計**:
  - 過電流・発熱防止のため、ホスト側・ESP32 側の両方で輝度を **最大 50%（`128 / 255`）** にクランプ。
  - UDP パケットが **3 秒間** 途絶えると LED パネルを自動消灯。

---

## 必要なハードウェア

- **LED マトリックスパネル**: P4 64×32 RGB LED パネル（HUB75 1/16スキャン、`FM6124` 系ドライバでは `clkphase = false` 設定済み）
- **コントローラ**: MicroFan `ESP32-LEDPRO-R2`（ESP32-WROOM-32E / 16MB Flash、オンボード `AHT20` 搭載）
- **外部電源**: DC 5V / 4A 電源アダプタ（USB 給電のみでは電流不足となるため必須）
- **配線・ピン配置**: 詳細は [`docs/hardware_pinout.md`](docs/hardware_pinout.md) を参照してください。

---

## 他の端末（新しい Mac）での環境構築手順

### 1. 前提ツールとリポジトリの取得

macOS（Apple Silicon / Intel）に [Homebrew](https://brew.sh/) と Git が入っている状態で、リポジトリをクローンします。

```bash
git clone https://github.com/chiroru-taketani/led-audio-spectrogram.git
cd led-audio-spectrogram
```

続いて必要なパッケージをインストールします。

```bash
# 必須: Python 環境管理（uv sync 時に Python 3.12 も自動取得されます）
brew install uv

# 必須（システム音を拾う場合）: 仮想オーディオデバイス
brew install blackhole-2ch

# 任意（推奨）: YouTube Music 等の再生中トラック名取得用
brew install media-control

# ESP32 へ新規書き込み・更新する場合のみ必要（書き込み済み ESP32 に接続するだけなら不要）
brew install platformio
```

### 2. ESP32 ファームウェアの書き込み（初回・更新時のみ）

> **すでに書き込み済みの ESP32 を同じ自宅 Wi-Fi で使う別端末の場合**: この手順はスキップして「3. ホストアプリのセットアップと起動」へ進んでください。

1. Wi-Fi 認証情報ファイルを作成します（`.gitignore` 対象）。
   ```bash
   cd firmware
   cp include/secrets.h.example include/secrets.h
   ```
2. `firmware/include/secrets.h` を開き、自宅の **2.4GHz 帯 Wi-Fi** の SSID とパスワードを記入してください（ESP32 は 5GHz 非対応です）。
3. 基板の自己発熱による温度ズレを補正したい場合は、`firmware/include/config.h` の `kAht20TempOffsetC` を実測に合わせて調整できます（初期値 `0.0f`）。
4. ESP32 を USB-C（データ通信対応ケーブル）で接続し、書き込みます。
   ```bash
   pio run -t upload
   ```
   ※ 自動で書き込みモードに入らない場合は、基板上の `SW1`（BOOT）ボタンを押しながら `RST` ボタンを押してから再実行してください。

### 3. ホストアプリのセットアップと起動

`host/` ディレクトリで `uv sync` を実行すると、`.python-version`（Python 3.12）と依存パッケージ（PySide6, numpy, sounddevice 等）が仮想環境 `host/.venv` に自動構築されます。

```bash
cd host
uv sync
uv run python -m led_spectrogram.main
```

> **初回起動時の macOS 権限ダイアログについて**:
> 音声取得（マイク／BlackHole）やローカルネットワーク通信（`led-spec.local` / UDP）の許可を求められた場合は **許可** を選択してください。

### 4. macOS `.app` ランチャーの作成（任意）

Finder / Spotlight / Dock から直接起動したい場合は以下を実行します（`~/Applications/LED Spectrogram.app` が生成されます）。

```bash
cd host
uv run python -m led_spectrogram.main --install-app
```

---

## Mac のシステム音を可視化する設定（BlackHole 2ch）

マイク入力だけでなく Mac で再生している音楽・動画を可視化するには、仮想オーディオデバイス [BlackHole 2ch](https://existential.audio/blackhole/) を使います（各端末で初回のみ設定が必要です）。

1. macOS 標準の **Audio MIDI 設定** を開きます（Spotlight で「Audio MIDI」と検索）。
2. 左下の「＋」→ **複数出力装置を作成** を選択します。
3. 普段使うスピーカー／イヤホンと **BlackHole 2ch** の両方にチェックを入れます。
4. macOS のサウンド出力先（メニューバーの音量アイコン等）に作成した「複数出力装置」を指定します。
5. 本アプリの「入力デバイス」で `BlackHole 2ch` を選び、「すべて開始」を押します（一覧に出ない場合は「更新」を押してください）。

---

## トラブルシューティング

- **`led-spec.local` に接続できない**:
  - ルーター設定により mDNS（マルチキャスト）が遮断されている場合があります。USB-C 接続状態で `cd firmware && pio device monitor -b 115200` を実行して ESP32 の IP アドレスを確認し、アプリの「接続先 IP/ホスト」へ直接入力して「接続テスト」を押してください。
- **`BlackHole 2ch` から音が入らない**:
  - macOS の「システム設定 → プライバシーとセキュリティ → マイク」で、使用中のターミナルまたは `LED Spectrogram.app` が許可されているか確認してください。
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

- `firmware/`: ESP32-LEDPRO-R2 用 UDP フレームバッファレシーバ & AHT20 テレメトリ送信（PlatformIO / C++）
- `host/`: macOS 用 音声取得・FFT解析・エフェクト描画・PySide6 GUI（Python / uv）
- `docs/`: ハードウェアピン配置（[`hardware_pinout.md`](docs/hardware_pinout.md)）・UDP 通信プロトコル仕様書（[`udp_protocol.md`](docs/udp_protocol.md)）

## License

[MIT License](LICENSE)
