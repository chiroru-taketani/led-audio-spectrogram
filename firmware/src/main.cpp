#include <Arduino.h>
#include <ESP32-HUB75-MatrixPanel-I2S-DMA.h>
#include <memory>

#include "config.h"
#include "network_manager.h"
#include "udp_frame_receiver.h"

namespace {

constexpr uint8_t kMaxPacketsPerLoop = 16;

std::unique_ptr<MatrixPanel_I2S_DMA> g_display;
firmware::NetworkManager g_network;
firmware::UdpFrameReceiver g_receiver;

uint8_t g_rx_buffer[config::kPacketSize] = {};
uint8_t g_current_brightness = config::ClampBrightness(config::kDefaultBrightness);
uint32_t g_last_valid_packet_ms = 0;
bool g_display_active = false;

void ApplyBrightnessIfChanged(uint8_t clamped_brightness) {
    if (g_display == nullptr || clamped_brightness == g_current_brightness) {
        return;
    }
    g_display->setBrightness8(clamped_brightness);
    g_current_brightness = clamped_brightness;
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

    g_display.reset(new MatrixPanel_I2S_DMA(mxconfig));
    if (!g_display || !g_display->begin()) {
        Serial.println("[error] MatrixPanel_I2S_DMA initialization failed.");
        g_display.reset();
        return;
    }

    g_current_brightness = config::ClampBrightness(config::kDefaultBrightness);
    g_display->setBrightness8(g_current_brightness);
    g_display->clearScreen();
    g_display_active = false;
    g_last_valid_packet_ms = millis();
    Serial.printf("[boot] Display initialized (brightness=%u/%u, clkphase=%s).\n",
                  static_cast<unsigned int>(g_current_brightness),
                  static_cast<unsigned int>(config::kMaxSafeBrightness),
                  config::kClkPhase ? "true" : "false");

    g_network.Begin();
}

void loop() {
    if (!g_display) {
        delay(1000);
        return;
    }

    const uint32_t now_ms = millis();
    g_network.Update(now_ms);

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

        g_last_valid_packet_ms = now_ms;
        if (result.frame_ready) {
            ApplyBrightnessIfChanged(result.clamped_brightness);
            RenderFrameBuffer(g_receiver.FrameBuffer());
            g_display_active = true;
        }
    }

    if (g_display_active &&
        (now_ms - g_last_valid_packet_ms) >= config::kSignalTimeoutMs) {
        g_display->clearScreen();
        g_display_active = false;
        g_receiver.Reset();
        Serial.printf("[timeout] No valid packet for %lu ms. Display cleared.\n",
                      static_cast<unsigned long>(config::kSignalTimeoutMs));
    }

    if (packets_processed == 0) {
        delay(1);
    }
}
