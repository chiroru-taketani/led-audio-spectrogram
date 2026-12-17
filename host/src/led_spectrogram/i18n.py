"""Bilingual (Japanese / English) UI strings and setup guide text."""

from __future__ import annotations

from typing import Final

SUPPORTED_LANGUAGES: Final[tuple[str, ...]] = ("ja", "en")
DEFAULT_LANGUAGE: Final[str] = "ja"

LANGUAGE_LABELS: Final[dict[str, str]] = {
    "ja": "日本語",
    "en": "English",
}

_TRANSLATIONS: Final[dict[str, dict[str, str]]] = {
    "ja": {
        "window_title": "LED Audio Spectrogram (64×32 RGB マトリックス)",
        "start_all": "すべて開始",
        "stop_all": "すべて停止",
        "start_all_tip": "音声キャプチャと LED への UDP 送信をまとめて開始／停止します",
        "auto_start": "起動時に自動開始",
        "auto_start_tip": "アプリ起動時に自動で音声キャプチャと UDP 送信を開始します",
        "auto_show_track": "曲切替時に曲名表示",
        "auto_show_track_tip": "曲が切り替わったとき、指定秒数だけ Now Playing を自動表示します",
        "auto_env_on_silence": "無音時に環境表示",
        "auto_env_on_silence_tip": "音楽が流れていない状態が3秒続くと自動的に Env Monitor（時計・温湿度）へ切り替えます",
        "tray_resident": "メニューバー常駐",
        "tray_resident_tip": "ウィンドウを閉じてもメニューバーから操作・終了できます",
        "setup_guide_btn": "設定ガイド",
        "setup_guide_tip": "ESP32 Wi-Fi・BlackHole 2ch・media-control の導入手順を表示します",
        "reset_btn": "初期化",
        "reset_tip": "現在の言語以外の設定を初期値へ戻します",
        "lang_tip": "表示言語を切り替えます（日本語 / English）",
        "group_audio": "音声入力・曲情報",
        "lbl_device": "入力デバイス:",
        "btn_refresh": "更新",
        "lbl_capture": "音声取得:",
        "btn_start_audio": "音声開始",
        "btn_stop_audio": "音声停止",
        "lbl_status": "状態:",
        "status_stopped": "停止中",
        "status_ready": "待機中 ({count} デバイス検出)",
        "status_running": "取得中 @ {rate} Hz",
        "status_no_devices": "入力デバイスが見つかりません",
        "item_audio_unavailable": "(音声バックエンド利用不可)",
        "item_no_devices": "(入力デバイスなし)",
        "lbl_now_playing": "再生中の曲:",
        "now_playing_none": "未検出",
        "now_playing_tip": "macOS の再生中アプリ（Music / Spotify / YouTube 等）から自動取得します",
        "now_playing_install_tip": "YouTube Music やその他アプリ全般からの取得には `brew install media-control` が推奨されます",
        "group_viz": "表示・安全設定",
        "lbl_effect": "エフェクト:",
        "lbl_bands": "バンド数:",
        "bands_32": "32 バンド",
        "bands_64": "64 バンド",
        "lbl_colormap": "カラー:",
        "lbl_gain": "感度 (ゲイン):",
        "lbl_brightness": "輝度 (上限50%):",
        "brightness_tip": "過電流・発熱防止のため最大輝度は 128/255 (50%) に制限されています",
        "lbl_scroll_speed": "スクロール速度:",
        "lbl_np_duration": "曲名表示時間:",
        "np_duration_tip": "曲切替時に自動で Now Playing を表示する秒数（2〜30秒）",
        "group_udp": "LED接続・テスト",
        "lbl_host": "接続先 IP/ホスト:",
        "host_placeholder": "led-spec.local または 192.168.x.x",
        "host_tip": "ESP32 の mDNS 名 (led-spec.local) または IP アドレスを入力してください",
        "lbl_port": "UDP ポート:",
        "lbl_transmit": "UDP 送信:",
        "chk_send_udp": "LEDパネルへ送信",
        "btn_test_conn": "接続テスト",
        "test_conn_tip": "指定した接続先へカラーバーを 1 フレーム送信して疎通を確認します",
        "lbl_connection": "接続状態:",
        "udp_idle": "待機中 (UDP OFF)",
        "udp_connecting": "{host}:{port} へ接続中...",
        "udp_tx": "送信中 -> {ip}:{port} (frame #{frame_id})",
        "udp_tx_error": "送信エラー",
        "udp_test_ok": "接続テスト成功 -> {ip}:{port} へテストフレームを送信しました",
        "udp_test_fail": "接続テスト失敗: {reason}（mDNS が引けない場合は ESP32 の IP アドレスを直接入力してください）",
        "lbl_test_mode": "テスト表示:",
        "chk_test_pattern": "テストパターン",
        "lbl_env_sensor": "環境センサー:",
        "env_sensor_waiting": "未受信 (AHT20)",
        "env_sensor_value": "{temp:.1f} °C / {hum:.0f} %",
        "env_sensor_tip": "ESP32 の AHT20 センサーから UDP で返送される室温・湿度を表示します",
        "tray_tooltip": "LED Audio Spectrogram",
        "tray_show_hide": "ウィンドウを表示 / 隠す",
        "tray_effect": "エフェクト",
        "tray_colormap": "カラー",
        "tray_quit": "終了",
        "guide_title": "セットアップガイド",
        "guide_close": "閉じる",
        "guide_body": """<h2>LED Audio Spectrogram セットアップガイド</h2>
<h3>1. ESP32-LEDPRO-R2 の Wi-Fi 設定と書き込み</h3>
<ol>
  <li><code>firmware/include/secrets.h.example</code> を同階層に <code>secrets.h</code> としてコピーします。</li>
  <li>自宅の <b>2.4GHz 帯 Wi-Fi</b> の SSID・パスワードを記入します（ESP32 は 5GHz 非対応）。</li>
  <li>USB-C ケーブルで接続し、<code>cd firmware &amp;&amp; pio run -t upload</code> で書き込みます。</li>
  <li>同じ Wi-Fi 内の Mac から <code>led-spec.local</code>（UDP ポート <code>5005</code>）へ自動接続できます。</li>
</ol>
<h3>2. Mac のシステム音を拾う設定（BlackHole 2ch）</h3>
<ol>
  <li>Homebrew 等で仮想オーディオデバイス <code>BlackHole 2ch</code> を導入します（<code>brew install blackhole-2ch</code>）。</li>
  <li>macOS 標準の「Audio MIDI 設定」を開き、左下の「＋」から<b>複数出力装置を作成</b>します。</li>
  <li>普段使うスピーカー／イヤホンと <code>BlackHole 2ch</code> の両方にチェックを入れ、Mac の出力先に指定します。</li>
  <li>本アプリの「入力デバイス」で <code>BlackHole 2ch</code> を選び、「更新」→「すべて開始」を押します。</li>
</ol>
<h3>3. 再生中の曲名・アーティスト名表示（任意）</h3>
<ul>
  <li>初期状態でも Apple Music / Spotify / Chrome・Safari の YouTube タブから曲名を取得できます。</li>
  <li>YouTube Music やその他アプリ全般からも確実に取得したい場合は、以下を導入してください：<br>
      <code>brew install media-control</code></li>
</ul>
<h3>4. トラブルシューティング</h3>
<ul>
  <li><b>led-spec.local に接続できない:</b> ルーターが mDNS を遮断している場合があります。シリアルモニタ（<code>pio device monitor -b 115200</code>）に表示される IP アドレス（例: <code>192.168.1.50</code>）を「接続先 IP/ホスト」へ直接入力して「接続テスト」を押してください。</li>
  <li><b>パネルが 3 秒後に消える:</b> 安全設計により、UDP 送信が 3 秒間途絶えると自動消灯します。</li>
</ul>""",
    },
    "en": {
        "window_title": "LED Audio Spectrogram (64x32 RGB Matrix)",
        "start_all": "Start All",
        "stop_all": "Stop All",
        "start_all_tip": "Start or stop both audio capture and UDP frame transmission",
        "auto_start": "Auto-start",
        "auto_start_tip": "Automatically start audio capture and UDP transmission on launch",
        "auto_show_track": "Auto-show Track",
        "auto_show_track_tip": "Temporarily switch to Now Playing when the track changes",
        "auto_env_on_silence": "Auto Env on Silence",
        "auto_env_on_silence_tip": "Automatically switch to Env Monitor (clock & temp/humidity) after 3s of silence",
        "tray_resident": "Menu Bar Resident",
        "tray_resident_tip": "Keep running in the macOS menu bar when closing the window",
        "setup_guide_btn": "Setup Guide",
        "setup_guide_tip": "View setup instructions for ESP32 Wi-Fi, BlackHole 2ch, and media-control",
        "reset_btn": "Reset",
        "reset_tip": "Reset settings (except language) back to safe defaults",
        "lang_tip": "Switch UI language (Japanese / English)",
        "group_audio": "Audio Input & Track Info",
        "lbl_device": "Device:",
        "btn_refresh": "Refresh",
        "lbl_capture": "Capture:",
        "btn_start_audio": "Start Audio",
        "btn_stop_audio": "Stop Audio",
        "lbl_status": "Status:",
        "status_stopped": "Stopped",
        "status_ready": "Ready ({count} device(s))",
        "status_running": "Running @ {rate} Hz",
        "status_no_devices": "No input devices detected",
        "item_audio_unavailable": "(Audio unavailable)",
        "item_no_devices": "(No input devices found)",
        "lbl_now_playing": "Now Playing:",
        "now_playing_none": "Not detected",
        "now_playing_tip": "Automatically reads track metadata from macOS media players",
        "now_playing_install_tip": "Tip: brew install media-control for YouTube Music and all macOS apps",
        "group_viz": "Visualizer & Safety",
        "lbl_effect": "Effect:",
        "lbl_bands": "Bands:",
        "bands_32": "32 Bands",
        "bands_64": "64 Bands",
        "lbl_colormap": "Colormap:",
        "lbl_gain": "Gain:",
        "lbl_brightness": "Brightness:",
        "brightness_tip": "Hard-clamped to 128/255 (50%) to prevent overcurrent and overheating",
        "lbl_scroll_speed": "Scroll Speed:",
        "lbl_np_duration": "Track Popup:",
        "np_duration_tip": "Seconds to auto-display Now Playing on track change (2-30s)",
        "group_udp": "UDP Output / Hardware Test",
        "lbl_host": "Host / IP:",
        "host_placeholder": "led-spec.local or 192.168.x.x",
        "host_tip": "Enter ESP32 mDNS hostname (led-spec.local) or direct IPv4 address",
        "lbl_port": "UDP Port:",
        "lbl_transmit": "Transmit:",
        "chk_send_udp": "Send UDP Frames",
        "btn_test_conn": "Test Connection",
        "test_conn_tip": "Send one color-bar test frame to verify UDP connectivity",
        "lbl_connection": "Connection:",
        "udp_idle": "Idle (UDP OFF)",
        "udp_connecting": "Connecting to {host}:{port}...",
        "udp_tx": "TX -> {ip}:{port} (frame #{frame_id})",
        "udp_tx_error": "TX error",
        "udp_test_ok": "Connection OK -> sent test frame to {ip}:{port}",
        "udp_test_fail": "Connection failed: {reason} (try entering the ESP32 IP directly)",
        "lbl_test_mode": "Test Mode:",
        "chk_test_pattern": "Test Pattern",
        "lbl_env_sensor": "Env Sensor:",
        "env_sensor_waiting": "Waiting (AHT20)",
        "env_sensor_value": "{temp:.1f} °C / {hum:.0f} %",
        "env_sensor_tip": "Temperature and humidity sent back over UDP from ESP32 AHT20 sensor",
        "tray_tooltip": "LED Audio Spectrogram",
        "tray_show_hide": "Show / Hide Window",
        "tray_effect": "Effect",
        "tray_colormap": "Colormap",
        "tray_quit": "Quit",
        "guide_title": "Setup Guide",
        "guide_close": "Close",
        "guide_body": """<h2>LED Audio Spectrogram Setup Guide</h2>
<h3>1. ESP32-LEDPRO-R2 Wi-Fi &amp; Firmware</h3>
<ol>
  <li>Copy <code>firmware/include/secrets.h.example</code> to <code>firmware/include/secrets.h</code>.</li>
  <li>Fill in your <b>2.4 GHz Wi-Fi</b> SSID and password (ESP32 does not support 5 GHz).</li>
  <li>Connect via USB-C and run <code>cd firmware &amp;&amp; pio run -t upload</code>.</li>
  <li>Your Mac on the same Wi-Fi can reach it via <code>led-spec.local</code> (UDP port <code>5005</code>).</li>
</ol>
<h3>2. System Audio Loopback on macOS (BlackHole 2ch)</h3>
<ol>
  <li>Install <code>BlackHole 2ch</code> (e.g., <code>brew install blackhole-2ch</code>).</li>
  <li>Open macOS <b>Audio MIDI Setup</b> and click <b>+ -&gt; Create Multi-Output Device</b>.</li>
  <li>Check both your speakers/headphones and <code>BlackHole 2ch</code>, then select it as macOS output.</li>
  <li>Select <code>BlackHole 2ch</code> in this app's Device list and click <b>Start All</b>.</li>
</ol>
<h3>3. Now Playing Metadata (Optional)</h3>
<ul>
  <li>Works out of the box with Apple Music, Spotify, and Chrome/Safari YouTube tabs.</li>
  <li>For YouTube Music and all macOS apps, install:<br>
      <code>brew install media-control</code></li>
</ul>
<h3>4. Troubleshooting</h3>
<ul>
  <li><b>Cannot resolve led-spec.local:</b> Your router may block mDNS. Check the ESP32 IP via <code>pio device monitor -b 115200</code>, enter it in <b>Host / IP</b>, and click <b>Test Connection</b>.</li>
  <li><b>Panel turns off after 3 seconds:</b> Built-in safety auto-off triggers when no UDP frames arrive for 3s.</li>
</ul>""",
    },
}


def normalize_language(lang: str) -> str:
    """Return 'en' if selected, otherwise default to 'ja'."""
    return "en" if str(lang).strip().lower() == "en" else DEFAULT_LANGUAGE


def tr(lang: str, key: str, **kwargs: object) -> str:
    """Translate a UI key in the given language, formatting optional placeholders."""
    norm = normalize_language(lang)
    table = _TRANSLATIONS.get(norm, _TRANSLATIONS[DEFAULT_LANGUAGE])
    template = table.get(key) or _TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    if kwargs:
        return template.format(**kwargs)
    return template


__all__ = [
    "DEFAULT_LANGUAGE",
    "LANGUAGE_LABELS",
    "SUPPORTED_LANGUAGES",
    "normalize_language",
    "tr",
]
