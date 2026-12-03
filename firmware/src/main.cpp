#include <Arduino.h>
#include <ESP32-HUB75-MatrixPanel-I2S-DMA.h>

#include "config.h"

namespace {

MatrixPanel_I2S_DMA* g_display = nullptr;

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

    g_display = new MatrixPanel_I2S_DMA(mxconfig);
    if (g_display == nullptr || !g_display->begin()) {
        Serial.println("[error] MatrixPanel_I2S_DMA initialization failed.");
        delete g_display;
        g_display = nullptr;
        return;
    }

    g_display->setBrightness8(config::ClampBrightness(config::kDefaultBrightness));
    g_display->clearScreen();
    Serial.println("[boot] Display initialized.");
}

void loop() {
    // Step 2 で UDP パケット受信と無信号タイムアウト処理を実装する
    delay(100);
}
