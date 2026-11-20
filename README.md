# led-audio-spectrogram

64×32 RGB LEDマトリックスパネル（`ESP32-LEDPRO-R2`）と macOS ホストPCを Wi-Fi UDP で連携させる、リアルタイムオーディオビジュアライザ / スペクトログラムシステムです。

## 構成
- `firmware/`: ESP32-LEDPRO-R2 用 UDP フレームバッファ表示レシーバ（PlatformIO / C++）
- `host/`: macOS 用 音声取得・FFT解析・エフェクト描画・UDP送信 GUI アプリ（Python / uv / PySide6）
- `docs/`: ハードウェアピン配置・UDP通信プロトコル仕様書