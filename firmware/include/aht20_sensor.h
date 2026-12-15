#pragma once

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "config.h"

namespace firmware {

struct Aht20Reading {
    float temperature_c = 0.0f;
    float humidity_pct = 0.0f;
    bool valid = false;
    uint32_t updated_ms = 0;
};

// AHT20 温湿度センサー用 非同期ステートマシン（delay() でメインループを止めない設計）
class Aht20Sensor {
public:
    static constexpr uint32_t kBootWaitMs = 40;
    static constexpr uint32_t kCalibrateWaitMs = 10;
    static constexpr uint32_t kMeasureWaitMs = 80;

    void Begin(uint8_t sda_pin, uint8_t scl_pin) {
        Wire.begin(sda_pin, scl_pin);
        Wire.setTimeOut(20);
        state_ = State::kInitWait;
        state_entered_ms_ = millis();
        reading_ = Aht20Reading{};
    }

    void Update(uint32_t now_ms) {
        switch (state_) {
            case State::kInitWait:
                if ((now_ms - state_entered_ms_) >= kBootWaitMs) {
                    Transition(State::kCalibrate, now_ms);
                }
                break;

            case State::kCalibrate:
                HandleCalibrate(now_ms);
                break;

            case State::kCalibrateWait:
                if ((now_ms - state_entered_ms_) >= kCalibrateWaitMs) {
                    Transition(State::kTrigger, now_ms);
                }
                break;

            case State::kIdle:
                if ((now_ms - state_entered_ms_) >= config::kAht20PollIntervalMs) {
                    Transition(State::kTrigger, now_ms);
                }
                break;

            case State::kTrigger:
                HandleTrigger(now_ms);
                break;

            case State::kMeasuring:
                if ((now_ms - state_entered_ms_) >= kMeasureWaitMs) {
                    HandleReadMeasurement(now_ms);
                }
                break;
        }
    }

    const Aht20Reading& Reading() const {
        return reading_;
    }

private:
    enum class State : uint8_t {
        kInitWait = 0,
        kCalibrate,
        kCalibrateWait,
        kIdle,
        kTrigger,
        kMeasuring,
    };

    void Transition(State next, uint32_t now_ms) {
        state_ = next;
        state_entered_ms_ = now_ms;
    }

    static uint8_t ComputeCrc8(const uint8_t* data, size_t len) {
        uint8_t crc = 0xFF;
        for (size_t i = 0; i < len; ++i) {
            crc ^= data[i];
            for (uint8_t bit = 0; bit < 8; ++bit) {
                if (crc & 0x80) {
                    crc = static_cast<uint8_t>((crc << 1) ^ 0x31);
                } else {
                    crc = static_cast<uint8_t>(crc << 1);
                }
            }
        }
        return crc;
    }

    void HandleCalibrate(uint32_t now_ms) {
        Wire.beginTransmission(config::kAht20I2cAddr);
        Wire.write(0x71);
        if (Wire.endTransmission() != 0) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        const uint8_t count = Wire.requestFrom(config::kAht20I2cAddr, static_cast<uint8_t>(1));
        if (count != 1) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        const uint8_t status = static_cast<uint8_t>(Wire.read());
        if ((status & 0x08) != 0) {
            Transition(State::kTrigger, now_ms);
            return;
        }

        // キャリブレーション有効化コマンド (0xBE, 0x08, 0x00)
        Wire.beginTransmission(config::kAht20I2cAddr);
        Wire.write(0xBE);
        Wire.write(0x08);
        Wire.write(0x00);
        if (Wire.endTransmission() != 0) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }
        Transition(State::kCalibrateWait, now_ms);
    }

    void HandleTrigger(uint32_t now_ms) {
        // 計測開始コマンド (0xAC, 0x33, 0x00)
        Wire.beginTransmission(config::kAht20I2cAddr);
        Wire.write(0xAC);
        Wire.write(0x33);
        Wire.write(0x00);
        if (Wire.endTransmission() != 0) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }
        Transition(State::kMeasuring, now_ms);
    }

    void HandleReadMeasurement(uint32_t now_ms) {
        const uint8_t count = Wire.requestFrom(config::kAht20I2cAddr, static_cast<uint8_t>(7));
        if (count != 7) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        uint8_t buf[7] = {};
        for (uint8_t i = 0; i < 7; ++i) {
            buf[i] = static_cast<uint8_t>(Wire.read());
        }

        // bit7 == 1 は計測中ビジー状態
        if ((buf[0] & 0x80) != 0) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        // CRC-8 検証 (先頭 6 バイトに対する CRC が buf[6])
        if (ComputeCrc8(buf, 6) != buf[6]) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        const uint32_t raw_hum = (static_cast<uint32_t>(buf[1]) << 12) |
                                 (static_cast<uint32_t>(buf[2]) << 4) |
                                 (static_cast<uint32_t>(buf[3]) >> 4);
        const uint32_t raw_temp = ((static_cast<uint32_t>(buf[3]) & 0x0FU) << 16) |
                                  (static_cast<uint32_t>(buf[4]) << 8) |
                                  static_cast<uint32_t>(buf[5]);

        const float humidity = (static_cast<float>(raw_hum) / 1048576.0f) * 100.0f;
        const float temperature =
            ((static_cast<float>(raw_temp) / 1048576.0f) * 200.0f) - 50.0f +
            config::kAht20TempOffsetC;

        if (!isfinite(humidity) || !isfinite(temperature)) {
            reading_.valid = false;
            Transition(State::kIdle, now_ms);
            return;
        }

        reading_.humidity_pct = (humidity < 0.0f) ? 0.0f : ((humidity > 100.0f) ? 100.0f : humidity);
        reading_.temperature_c = temperature;
        reading_.valid = true;
        reading_.updated_ms = now_ms;
        Transition(State::kIdle, now_ms);
    }

    State state_ = State::kInitWait;
    uint32_t state_entered_ms_ = 0;
    Aht20Reading reading_;
};

}  // namespace firmware
