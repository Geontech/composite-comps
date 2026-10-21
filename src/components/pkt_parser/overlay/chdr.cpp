/*
 * Copyright (C) 2026 Geon Technologies, LLC
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "chdr.hpp"

#include <cstring>

namespace overlay {

namespace {
    constexpr std::size_t WORD_BYTES = sizeof(uint64_t);

    // memcpy, not reinterpret_cast: datagram bytes carry no alignment guarantee.
    auto load_u64(const uint8_t* p, std::endian endianness) -> uint64_t {
        uint64_t v{};
        std::memcpy(&v, p, sizeof(v));
        return endianness == std::endian::native ? v : std::byteswap(v);
    }
} // anonymous namespace

auto chdr::decode(std::span<const uint8_t> data, std::endian endianness,
                  std::size_t width_bytes) -> std::optional<chdr> {
    if (data.size() < WORD_BYTES) {
        return std::nullopt;
    }
    const auto hdr = load_u64(data.data(), endianness);

    chdr pkt;
    const auto type_val = static_cast<uint8_t>((hdr >> 53) & 0x7u);
    if (type_val == 3 || type_val == 5) {  // reserved: not CHDR (or not this byte order)
        return std::nullopt;
    }
    pkt.m_type = static_cast<packet_type>(type_val);
    pkt.m_eob = ((hdr >> 57) & 0x1u) != 0;
    pkt.m_eov = ((hdr >> 56) & 0x1u) != 0;
    const auto num_mdata = static_cast<std::size_t>((hdr >> 48) & 0x1Fu);
    pkt.m_seq_num = static_cast<uint16_t>(hdr >> 32);
    pkt.m_length = static_cast<uint16_t>(hdr >> 16);
    pkt.m_dst_epid = static_cast<uint16_t>(hdr);

    // Length is the only self-describing geometry CHDR has, so it is held to the datagram
    // tightly: it must fit, and anything past it may only be padding out to one CHDR line. This
    // is also what makes detection trustworthy -- an arbitrary 16-bit field rarely lands within
    // a line of the datagram size.
    if (pkt.m_length < WORD_BYTES || pkt.m_length > data.size()
        || data.size() - pkt.m_length >= width_bytes) {
        return std::nullopt;
    }

    if (!pkt.is_data()) {
        pkt.m_payload_start = pkt.m_length;
        return pkt;
    }

    // The timestamp is always the 64-bit word after the header; at CHDR_W > 64 it shares line 0
    // with the header (and that space is padding when there is no timestamp).
    const bool has_ts = pkt.m_type == packet_type::data_with_ts;
    const std::size_t first_line = width_bytes == WORD_BYTES
                                       ? WORD_BYTES * (has_ts ? 2 : 1)
                                       : width_bytes;
    const std::size_t payload_start = first_line + num_mdata * width_bytes;
    if (payload_start > pkt.m_length) {
        return std::nullopt;
    }
    if (has_ts) {
        pkt.m_timestamp = load_u64(data.data() + WORD_BYTES, endianness);
    }
    pkt.m_payload_start = payload_start;
    return pkt;
}

} // namespace overlay
