/*
 * Copyright (C) 2026 Geon Technologies, LLC
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Read-only overlay of an RFNoC CHDR packet (UHD 4.x / RFNoC spec). The 64-bit header word:
 *
 *   63:58 VC | 57 EOB | 56 EOV | 55:53 PktType | 52:48 NumMData | 47:32 SeqNum
 *   31:16 Length (bytes, whole packet) | 15:0 DstEPID
 *
 * followed, for a data-with-timestamp packet, by a 64-bit tick count. Everything after the
 * header is laid out in CHDR_W-bit lines, and CHDR_W is NOT carried on the wire:
 *
 *   CHDR_W == 64:  header | [timestamp] | NumMData x 8 bytes      | payload
 *   CHDR_W  > 64:  header + timestamp/padding share line 0 | NumMData x CHDR_W/8 bytes | payload
 *
 * Byte order is per 64-bit word and is a property of the link, not the packet, so the caller
 * supplies it. UHD 4 runs X3xx and MPM devices little-endian; UHD 3 ran X3xx Ethernet big-endian.
 */
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace overlay {

class chdr {
public:
    enum class packet_type : uint8_t {
        management = 0,
        stream_status = 1,
        stream_command = 2,
        control = 4,
        data_no_ts = 6,
        data_with_ts = 7,
    };

    /// Decode and validate the header against the datagram. Returns std::nullopt when the bytes
    /// do not describe a well-formed CHDR packet in `endianness`: a reserved packet type, a
    /// Length that does not account for the datagram (beyond up to one line of trailing
    /// padding), or a data packet whose timestamp/metadata run past Length.
    static auto decode(std::span<const uint8_t> data, std::endian endianness,
                       std::size_t width_bytes) -> std::optional<chdr>;

    auto type() const -> packet_type { return m_type; }
    auto is_data() const -> bool {
        return m_type == packet_type::data_no_ts || m_type == packet_type::data_with_ts;
    }
    auto eob() const -> bool { return m_eob; }
    auto eov() const -> bool { return m_eov; }
    auto seq_num() const -> uint16_t { return m_seq_num; }
    auto length() const -> uint16_t { return m_length; }
    auto dst_epid() const -> uint16_t { return m_dst_epid; }
    auto timestamp() const -> std::optional<uint64_t> { return m_timestamp; }
    /// Payload geometry within [0, length()); payload_size() is 0 for non-data packets.
    auto payload_start() const -> std::size_t { return m_payload_start; }
    auto payload_size() const -> std::size_t { return m_length - m_payload_start; }

private:
    chdr() = default;

    packet_type m_type{};
    bool m_eob{false};
    bool m_eov{false};
    uint16_t m_seq_num{0};
    uint16_t m_length{0};
    uint16_t m_dst_epid{0};
    std::optional<uint64_t> m_timestamp;
    std::size_t m_payload_start{0};

}; // class chdr

} // namespace overlay
