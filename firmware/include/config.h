#pragma once

#include <stddef.h>
#include <stdint.h>

namespace config {

// P4 RGB LEDマトリックスパネル解像度設定（64x32ドット、1/16スキャン、1枚構成）
constexpr uint16_t kPanelResX = 64;
constexpr uint16_t kPanelResY = 32;
constexpr uint16_t kPanelChain = 1;

// クロック位相設定（FM6124系ドライバでの右端1列回り込みを防ぐため false に固定）
constexpr bool kClkPhase = false;
// ダブルバッファ設定（Original ESP32 では flipDMABuffer() が V-Sync 待ちせず非同期反転し
// DMA 用内部 DRAM も倍増して表示がカタカタになるため、シングルバッファ false に固定）
constexpr bool kDoubleBuffer = false;

// ESP32-LEDPRO-R2 の HUB75 GPIOピン割り当て（実機検証済み）
constexpr int8_t kPinR1 = 25;
constexpr int8_t kPinG1 = 26;
constexpr int8_t kPinB1 = 27;
constexpr int8_t kPinR2 = 14;
constexpr int8_t kPinG2 = 12;
constexpr int8_t kPinB2 = 13;
constexpr int8_t kPinA = 23;
constexpr int8_t kPinB = 19;
constexpr int8_t kPinC = 5;
constexpr int8_t kPinD = 17;
constexpr int8_t kPinE = -1;
constexpr int8_t kPinLat = 4;
constexpr int8_t kPinOe = 15;
constexpr int8_t kPinClk = 16;

// ESP32-LEDPRO-R2 オンボードセンサーピン（参考定義）
constexpr uint8_t kPinPhotoSensor = 36;
constexpr uint8_t kPinI2cSda = 21;
constexpr uint8_t kPinI2cScl = 22;

// シリアルモニタ速度
constexpr uint32_t kSerialBaudRate = 115200;

// ネットワーク・UDP プロトコル設定（docs/udp_protocol.md と一致させる）
constexpr const char* kMdnsHostname = "led-spec";
constexpr uint16_t kUdpPort = 5005;
constexpr uint8_t kProtocolMagic0 = 'L';
constexpr uint8_t kProtocolMagic1 = 'S';
constexpr uint8_t kProtocolVersion = 1;
constexpr uint8_t kChunkCount = 4;
constexpr uint16_t kRowsPerChunk = kPanelResY / kChunkCount;  // 8行
constexpr size_t kHeaderSize = 8;
constexpr size_t kPayloadBytesPerChunk = kPanelResX * kRowsPerChunk * sizeof(uint16_t);  // 1024B
constexpr size_t kPacketSize = kHeaderSize + kPayloadBytesPerChunk;                      // 1032B

// 安全設計：過電流・発熱防止のため最大輝度を50%（128/255）に制限
constexpr uint8_t kMaxSafeBrightness = 128;
constexpr uint8_t kDefaultBrightness = 64;

// 無信号タイムアウト（最後の有効パケット受信から3秒で自動消灯）
constexpr uint32_t kSignalTimeoutMs = 3000;

// AHT20 温湿度センサー設定（I2C アドレス 0x38、2秒周期ポーリング）
constexpr uint8_t kAht20I2cAddr = 0x38;
constexpr uint32_t kAht20PollIntervalMs = 2000;
// LEDパネル・基板の自己発熱に応じた温度オフセット補正値（℃、実測に合わせて調整可能）
constexpr float kAht20TempOffsetC = 0.0f;

// センサーテレメトリ返送プロトコル設定（docs/udp_protocol.md §4 と一致させる）
constexpr uint8_t kTelemetryMagic0 = 'L';
constexpr uint8_t kTelemetryMagic1 = 'T';
constexpr uint8_t kTelemetryVersion = 1;
constexpr uint8_t kTelemetryFlagAht20Valid = 0x01;
constexpr size_t kTelemetryPacketSize = 16;
constexpr uint32_t kTelemetryIntervalMs = 2000;
constexpr int16_t kTelemetryInvalidI16 = -32768;

inline uint8_t ClampBrightness(uint8_t requested) {
    return (requested > kMaxSafeBrightness) ? kMaxSafeBrightness : requested;
}

}  // namespace config