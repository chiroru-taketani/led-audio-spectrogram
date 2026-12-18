#include <Arduino.h>
#include <ESP32-HUB75-MatrixPanel-I2S-DMA.h>
#include <math.h>
#include <memory>

#include "aht20_sensor.h"
#include "config.h"
#include "network_manager.h"
#include "udp_frame_receiver.h"

namespace {

constexpr uint8_t kMaxPacketsPerLoop = 16;

std::unique_ptr<MatrixPanel_I2S_DMA> g_display;
firmware::NetworkManager g_network;
firmware::UdpFrameReceiver g_receiver;
firmware::Aht20Sensor g_aht20;

uint8_t g_rx_buffer[config::kPacketSize] = {};
uint8_t g_current_brightness = config::ClampBrightness(config::kDefaultBrightness);
uint32_t g_last_valid_packet_ms = 0;
bool g_display_active = false;
IPAddress g_peer_ip;
uint16_t g_peer_port = 0;
bool g_has_peer = false;
uint32_t g_last_telemetry_tx_ms = 0;
uint16_t g_telemetry_seq = 0;

void WriteLe16(uint8_t* dst, uint16_t val) {
    dst[0] = static_cast<uint8_t>(val & 0xFFU);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
}

void WriteLe32(uint8_t* dst, uint32_t val) {
    dst[0] = static_cast<uint8_t>(val & 0xFFU);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
    dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFU);
    dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFU);
}

int16_t QuantizeCentiValue(float value) {
    const float scaled = roundf(value * 100.0f);
    if (scaled < -32767.0f) {
        return -32767;
    }
    if (scaled > 32767.0f) {
        return 32767;
    }
    return static_cast<int16_t>(scaled);
}

void PackTelemetryPacket(uint8_t* out_buf,
                         const firmware::Aht20Reading& reading,
                         uint16_t seq,
                         uint32_t uptime_ms) {
    out_buf[0] = config::kTelemetryMagic0;
    out_buf[1] = config::kTelemetryMagic1;
    out_buf[2] = config::kTelemetryVersion;
    out_buf[3] = reading.valid ? config::kTelemetryFlagAht20Valid : 0x00;

    const int16_t temp_centi =
        reading.valid ? QuantizeCentiValue(reading.temperature_c) : config::kTelemetryInvalidI16;
    const int16_t hum_centi =
        reading.valid ? QuantizeCentiValue(reading.humidity_pct) : config::kTelemetryInvalidI16;

    WriteLe16(out_buf + 4, static_cast<uint16_t>(temp_centi));
    WriteLe16(out_buf + 6, static_cast<uint16_t>(hum_centi));
    WriteLe16(out_buf + 8, seq);
    WriteLe16(out_buf + 10, 0);
    WriteLe32(out_buf + 12, uptime_ms);
}

void ApplyBrightnessIfChanged(uint8_t clamped_brightness) {
    if (g_display == nullptr || clamped_brightness == g_current_brightness) {
        return;
    }
    g_display->setBrightness8(clamped_brightness);
    g_current_brightness = clamped_brightness;
}

void ClearDisplay() {
    if (g_display == nullptr) {
        return;
    }
    g_display->clearScreen();
    if (config::kDoubleBuffer) {
        g_display->flipDMABuffer();
        g_display->clearScreen();
    }
}

void RenderFrameBuffer(const uint16_t* pixels) {
    if (g_display == nullptr || pixels == nullptr) {
        return;
    }
    for (uint16_t y = 0; y < config::kPanelResY; ++y) {
        const size_t row_offset = static_cast<size_t>(y) * config::kPanelResX;
        for (uint16_t x = 0; x < config::kPanelResX; ++x) {
            g_display->drawPixel(static_cast<int16_t>(x),
                                 static_cast<int16_t>(y),
                                 pixels[row_offset + x]);
        }
    }
    if (config::kDoubleBuffer) {
        g_display->flipDMABuffer();
    }
}

}  // namespace

void setup() {
    Serial.begin(config::kSerialBaudRate);
    delay(200);
    Serial.println("[boot] led-audio-spectrogram firmware starting...");

    const HUB75_I2S_CFG::i2s_pins pins = {
        config::kPinR1, config::kPinG1, config::kPinB1,
        config::kPinR2, config::kPinG2, config::kPinB2,
        config::kPinA,  config::kPinB,  config::kPinC, config::kPinD, config::kPinE,
        config::kPinLat, config::kPinOe, config::kPinClk,
    };

    HUB75_I2S_CFG mxconfig(config::kPanelResX, config::kPanelResY, config::kPanelChain, pins);
    mxconfig.clkphase = config::kClkPhase;
    mxconfig.double_buff = config::kDoubleBuffer;

    g_display.reset(new MatrixPanel_I2S_DMA(mxconfig));
    if (!g_display || !g_display->begin()) {
        Serial.println("[error] MatrixPanel_I2S_DMA initialization failed.");
        g_display.reset();
        return;
    }

    g_current_brightness = config::ClampBrightness(config::kDefaultBrightness);
    g_display->setBrightness8(g_current_brightness);
    ClearDisplay();
    g_display_active = false;
    g_last_valid_packet_ms = millis();
    Serial.printf("[boot] Display initialized (brightness=%u/%u, clkphase=%s, double_buff=%s).\n",
                  static_cast<unsigned int>(g_current_brightness),
                  static_cast<unsigned int>(config::kMaxSafeBrightness),
                  config::kClkPhase ? "true" : "false",
                  config::kDoubleBuffer ? "true" : "false");

    g_aht20.Begin(config::kPinI2cSda, config::kPinI2cScl);
    g_network.Begin();
}

void loop() {
    if (!g_display) {
        delay(1000);
        return;
    }

    const uint32_t now_ms = millis();
    g_network.Update(now_ms);
    g_aht20.Update(now_ms);

    bool peer_changed = false;
    bool frame_to_render = false;
    uint8_t latest_brightness = g_current_brightness;
    uint8_t packets_processed = 0;
    while (packets_processed < kMaxPacketsPerLoop) {
        const firmware::UdpReadStatus read_status =
            g_network.ReadExactPacket(g_rx_buffer, config::kPacketSize);
        if (read_status == firmware::UdpReadStatus::kNone) {
            break;
        }
        ++packets_processed;
        if (read_status != firmware::UdpReadStatus::kReceived) {
            continue;
        }

        const firmware::PacketResult result =
            g_receiver.ProcessPacket(g_rx_buffer, config::kPacketSize);
        if (!result.valid_packet) {
            continue;
        }

        const IPAddress remote_ip = g_network.LastRemoteIp();
        const uint16_t remote_port = g_network.LastRemotePort();
        if (remote_port != 0 &&
            (!g_has_peer || g_peer_ip != remote_ip || g_peer_port != remote_port)) {
            g_peer_ip = remote_ip;
            g_peer_port = remote_port;
            g_has_peer = true;
            peer_changed = true;
        }

        g_last_valid_packet_ms = now_ms;
        if (result.frame_ready) {
            latest_brightness = result.clamped_brightness;
            frame_to_render = true;
        }
    }

    if (frame_to_render) {
        ApplyBrightnessIfChanged(latest_brightness);
        RenderFrameBuffer(g_receiver.FrameBuffer());
        g_display_active = true;
    }

    if (g_has_peer && g_network.IsUdpReady() &&
        (now_ms - g_last_valid_packet_ms) < config::kSignalTimeoutMs &&
        (peer_changed || (now_ms - g_last_telemetry_tx_ms) >= config::kTelemetryIntervalMs)) {
        uint8_t telemetry_buf[config::kTelemetryPacketSize] = {};
        PackTelemetryPacket(telemetry_buf, g_aht20.Reading(), g_telemetry_seq, now_ms);
        if (g_network.SendPacket(g_peer_ip, g_peer_port, telemetry_buf, sizeof(telemetry_buf))) {
            ++g_telemetry_seq;
            g_last_telemetry_tx_ms = now_ms;
        }
    }

    if (g_display_active &&
        (now_ms - g_last_valid_packet_ms) >= config::kSignalTimeoutMs) {
        ClearDisplay();
        g_display_active = false;
        g_receiver.Reset();
        Serial.printf("[timeout] No valid packet for %lu ms. Display cleared.\n",
                      static_cast<unsigned long>(config::kSignalTimeoutMs));
    }

    if (packets_processed == 0) {
        delay(1);
    }
}
