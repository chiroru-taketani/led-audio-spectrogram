#pragma once

#include <stddef.h>
#include <stdint.h>

#include "config.h"

namespace firmware {

struct PacketResult {
    bool valid_packet = false;
    bool frame_ready = false;
    uint16_t frame_id = 0;
    uint8_t clamped_brightness = config::kDefaultBrightness;
};

// docs/udp_protocol.md 準拠の UDP チャンク受信・フレーム再構成クラス
class UdpFrameReceiver {
public:
    static constexpr size_t kFramePixelCount =
        static_cast<size_t>(config::kPanelResX) * static_cast<size_t>(config::kPanelResY);
    static constexpr size_t kPixelsPerChunk =
        static_cast<size_t>(config::kPanelResX) * static_cast<size_t>(config::kRowsPerChunk);
    static constexpr uint8_t kFullChunkMask =
        static_cast<uint8_t>((1U << config::kChunkCount) - 1U);

    static_assert(config::kHeaderSize == 8, "UDP protocol header must be 8 bytes");
    static_assert(config::kChunkCount == 4, "UDP protocol must split a frame into 4 chunks");
    static_assert(config::kRowsPerChunk == 8, "Each chunk must carry 8 rows");
    static_assert(config::kPayloadBytesPerChunk == 1024, "Chunk payload must be 1024 bytes");
    static_assert(config::kPacketSize == 1032, "UDP packet size must be 1032 bytes");
    static_assert(kFullChunkMask == 0x0F, "Full chunk mask must be 0x0F");

    void Reset() {
        has_frame_ = false;
        current_frame_id_ = 0;
        chunk_mask_ = 0;
        frame_completed_ = false;
    }

    PacketResult ProcessPacket(const uint8_t* data, size_t len) {
        PacketResult result;
        if (data == nullptr || len != config::kPacketSize) {
            return result;
        }

        // ヘッダ検証: magic ('L', 'S'), version (1), chunk_index (0..3)
        if (data[0] != config::kProtocolMagic0 ||
            data[1] != config::kProtocolMagic1 ||
            data[2] != config::kProtocolVersion) {
            return result;
        }

        const uint8_t chunk_index = data[3];
        if (chunk_index >= config::kChunkCount) {
            return result;
        }

        // frame_id (uint16 little-endian), brightness (uint8), flags (uint8 reserved)
        const uint16_t frame_id =
            static_cast<uint16_t>(data[4]) |
            static_cast<uint16_t>(static_cast<uint16_t>(data[5]) << 8U);
        const uint8_t clamped_brightness = config::ClampBrightness(data[6]);
        const uint8_t flags = data[7];
        (void)flags;

        result.valid_packet = true;
        result.frame_id = frame_id;

        // frame_id が更新されたら受信マスクをリセットする
        if (!has_frame_ || frame_id != current_frame_id_) {
            has_frame_ = true;
            current_frame_id_ = frame_id;
            chunk_mask_ = 0;
            frame_completed_ = false;
        }

        latest_brightness_ = clamped_brightness;
        result.clamped_brightness = latest_brightness_;

        // 同一フレーム完了後の重複パケットは再描画せず無視する
        if (frame_completed_) {
            return result;
        }

        // RGB565 リトルエンディアン ペイロード（512px = 8行 x 64列）を展開
        const uint8_t* payload = data + config::kHeaderSize;
        const size_t base_pixel_idx = static_cast<size_t>(chunk_index) * kPixelsPerChunk;
        for (size_t i = 0; i < kPixelsPerChunk; ++i) {
            const size_t byte_offset = i * 2U;
            frame_buffer_[base_pixel_idx + i] =
                static_cast<uint16_t>(payload[byte_offset]) |
                static_cast<uint16_t>(static_cast<uint16_t>(payload[byte_offset + 1U]) << 8U);
        }

        chunk_mask_ |= static_cast<uint8_t>(1U << chunk_index);
        if (chunk_mask_ == kFullChunkMask) {
            frame_completed_ = true;
            result.frame_ready = true;
        }

        return result;
    }

    const uint16_t* FrameBuffer() const {
        return frame_buffer_;
    }

private:
    uint16_t frame_buffer_[kFramePixelCount] = {};
    bool has_frame_ = false;
    uint16_t current_frame_id_ = 0;
    uint8_t chunk_mask_ = 0;
    bool frame_completed_ = false;
    uint8_t latest_brightness_ = config::ClampBrightness(config::kDefaultBrightness);
};

}  // namespace firmware
