#pragma once

#include <Arduino.h>
#include <ESPmDNS.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <stddef.h>
#include <stdint.h>

#include "config.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#include "secrets.h.example"
#endif

namespace firmware {

enum class UdpReadStatus : uint8_t {
    kNone = 0,
    kReceived,
    kInvalidSize,
};

// Wi-Fi STA 接続・自動再接続・mDNS・UDP ソケット管理クラス
class NetworkManager {
public:
    static constexpr uint32_t kReconnectIntervalMs = 10000;

    void Begin() {
        WiFi.mode(WIFI_STA);
        WiFi.setSleep(false);
        WiFi.setHostname(config::kMdnsHostname);
        WiFi.setAutoReconnect(true);

        Serial.printf("[wifi] Connecting to SSID: %s\n", secrets::kWifiSsid);
        WiFi.begin(secrets::kWifiSsid, secrets::kWifiPassword);
        last_reconnect_attempt_ms_ = millis();
    }

    void Update(uint32_t now_ms) {
        const bool connected_now = (WiFi.status() == WL_CONNECTED);

        if (connected_now && !wifi_connected_) {
            wifi_connected_ = true;
            Serial.printf("[wifi] Connected. IP: %s, RSSI: %d dBm\n",
                          WiFi.localIP().toString().c_str(),
                          WiFi.RSSI());
            StartServices();
            last_reconnect_attempt_ms_ = now_ms;
            return;
        }

        if (!connected_now && wifi_connected_) {
            wifi_connected_ = false;
            Serial.println("[wifi] Disconnected. Stopping UDP/mDNS services.");
            StopServices();
            last_reconnect_attempt_ms_ = now_ms;
            return;
        }

        if (!connected_now) {
            if ((now_ms - last_reconnect_attempt_ms_) >= kReconnectIntervalMs) {
                last_reconnect_attempt_ms_ = now_ms;
                Serial.printf("[wifi] Reconnecting to SSID: %s\n", secrets::kWifiSsid);
                WiFi.disconnect(false, false);
                WiFi.begin(secrets::kWifiSsid, secrets::kWifiPassword);
            }
            return;
        }

        // Wi-Fi 接続中だが UDP ソケット開始に失敗していた場合は定期リトライする
        if (!udp_started_ && (now_ms - last_reconnect_attempt_ms_) >= kReconnectIntervalMs) {
            last_reconnect_attempt_ms_ = now_ms;
            StartUdp();
        }
    }

    bool IsConnected() const {
        return wifi_connected_;
    }

    bool IsUdpReady() const {
        return wifi_connected_ && udp_started_;
    }

    UdpReadStatus ReadExactPacket(uint8_t* buffer, size_t expected_len) {
        if (!IsUdpReady() || buffer == nullptr) {
            return UdpReadStatus::kNone;
        }

        const int packet_size = udp_.parsePacket();
        if (packet_size <= 0) {
            return UdpReadStatus::kNone;
        }

        if (static_cast<size_t>(packet_size) != expected_len) {
            udp_.clear();
            return UdpReadStatus::kInvalidSize;
        }

        const int bytes_read = udp_.read(buffer, expected_len);
        if (bytes_read != static_cast<int>(expected_len)) {
            udp_.clear();
            return UdpReadStatus::kInvalidSize;
        }

        last_remote_ip_ = udp_.remoteIP();
        last_remote_port_ = udp_.remotePort();
        return UdpReadStatus::kReceived;
    }

    IPAddress LastRemoteIp() const {
        return last_remote_ip_;
    }

    uint16_t LastRemotePort() const {
        return last_remote_port_;
    }

    bool SendPacket(const IPAddress& ip, uint16_t port, const uint8_t* data, size_t len) {
        if (!IsUdpReady() || data == nullptr || len == 0 || port == 0) {
            return false;
        }
        if (udp_.beginPacket(ip, port) == 0) {
            return false;
        }
        const size_t written = udp_.write(data, len);
        if (written != len) {
            udp_.endPacket();
            return false;
        }
        return udp_.endPacket() == 1;
    }

private:
    void StartServices() {
        StartMdns();
        StartUdp();
    }

    void StopServices() {
        if (udp_started_) {
            udp_.stop();
            udp_started_ = false;
        }
        if (mdns_started_) {
            MDNS.end();
            mdns_started_ = false;
        }
    }

    void StartMdns() {
        MDNS.end();
        if (MDNS.begin(config::kMdnsHostname)) {
            MDNS.addService("led-spec", "udp", config::kUdpPort);
            mdns_started_ = true;
            Serial.printf("[mdns] Responder started: %s.local (UDP:%u)\n",
                          config::kMdnsHostname,
                          static_cast<unsigned int>(config::kUdpPort));
        } else {
            mdns_started_ = false;
            Serial.println("[mdns] Failed to start mDNS responder.");
        }
    }

    void StartUdp() {
        udp_.stop();
        if (udp_.begin(config::kUdpPort)) {
            udp_started_ = true;
            Serial.printf("[udp] Listening on port %u\n",
                          static_cast<unsigned int>(config::kUdpPort));
        } else {
            udp_started_ = false;
            Serial.printf("[udp] Failed to bind port %u\n",
                          static_cast<unsigned int>(config::kUdpPort));
        }
    }

    WiFiUDP udp_;
    bool wifi_connected_ = false;
    bool mdns_started_ = false;
    bool udp_started_ = false;
    uint32_t last_reconnect_attempt_ms_ = 0;
    IPAddress last_remote_ip_;
    uint16_t last_remote_port_ = 0;
};

}  // namespace firmware
