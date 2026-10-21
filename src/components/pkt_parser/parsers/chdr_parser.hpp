/*
 * Copyright (C) 2026 Geon Technologies, LLC
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#pragma once

#include "protocol_parser.hpp"
#include "config.hpp"

#include <composite/buffers/slab_pool.hpp>

#include <bit>
#include <cstdint>
#include <memory>
#include <optional>

namespace parsers {

/**
 * @brief RFNoC CHDR protocol parser (UHD 4.x streaming)
 *
 * Forwards the payload of CHDR data packets; management, stream status/command and control
 * packets sharing the link are consumed without being forwarded. CHDR carries no signal
 * description, so the published format defaults to UHD's default over-the-wire format (complex
 * 16-bit signed, sc16) and sample rate / frequency come from the signal overrides. Framing that
 * the wire does not carry -- CHDR_W and the timestamp tick rate -- comes from the `chdr`
 * options (config.hpp).
 *
 * The destination endpoint ID is published as the `chdr_dst_epid` annotation: it identifies the
 * stream (UHD assigns it per session, so it is not stable across sessions) and is constant
 * within one, so it costs a metadata rebuild only when the stream actually changes.
 *
 * Link byte order is detected (both occur in practice) and locked per activation. On a
 * little-endian link, sc16 items are 32-bit words with I in the upper half, i.e. Q first in
 * memory; those payloads are rewritten I-first so the published format means what it says.
 */
class chdr_parser : public protocol_parser {
public:
    explicit chdr_parser(const struct_props::signal_overrides& overrides);
    ~chdr_parser() override = default;

    auto can_parse(const composite::immutable_buffer<uint8_t>& data) const -> bool override;
    auto parse(
        const composite::immutable_buffer<uint8_t>& data,
        const composite::metadata& current_metadata
    ) -> parse_result override;
    auto name() const -> std::string_view override { return "chdr"; }
    auto on_activated() -> void override {
        m_emitted = false;
        m_link_endianness.reset();  // a new stream may come from a different device family
        m_seq_initialized = false;
        m_gap_warn = false;
        m_ts_warn = false;
    }

private:
    auto swap_iq_halves(const composite::immutable_buffer<uint8_t>& payload)
        -> composite::immutable_buffer<uint8_t>;

    struct_props::signal_overrides m_overrides;
    std::size_t m_width_bytes;
    std::optional<composite::data_type> m_ov_type;
    std::optional<std::endian> m_ov_endianness;
    std::optional<std::endian> m_link_endianness;  ///< locked by the first parsed packet
    uint16_t m_seq_num{0};
    uint16_t m_dst_epid{0};         ///< endpoint of the last data packet (sequence tracking)
    uint16_t m_published_epid{0};   ///< endpoint in the last published chdr_dst_epid annotation
    bool m_seq_initialized{false};  ///< false until a data packet has seeded m_seq_num
    bool m_gap_warn{false};  ///< one-shot: a sequence gap was seen (the counter carries the rate)
    bool m_ts_warn{false};   ///< one-shot: timestamped data arrived with no tick rate to convert it
    bool m_emitted{false};   ///< false until this parser has published metadata since (re)activation

    // Little-endian sc16 payloads are rewritten into a NEW buffer; pooled exactly as
    // vita49dot1_parser's PLRV byteswap (see there), with the same heap fallback.
    static constexpr std::size_t SWAP_POOL_BUFFERS{128};
    std::shared_ptr<composite::slab_pool<uint8_t>> m_swap_pool;
    std::size_t m_swap_pool_size{0};

}; // class chdr_parser

} // namespace parsers
