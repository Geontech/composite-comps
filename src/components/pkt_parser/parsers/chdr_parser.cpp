/*
 * Copyright (C) 2026 Geon Technologies, LLC
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "chdr_parser.hpp"
#include "overlay/chdr.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace parsers {

namespace {
    constexpr std::size_t DEFAULT_CHDR_WIDTH_BITS = 64;
    constexpr uint32_t DEFAULT_BIT_WIDTH = 16;  // sc16, UHD's default over-the-wire format

    // Little-endian first: it is what MPM devices (N3xx, E3xx, X4xx) run, and the order only
    // matters for the rare packet that validates both ways.
    constexpr std::endian PROBE_ORDER[] = {std::endian::little, std::endian::big};

    auto decode_any(std::span<const uint8_t> bytes, std::size_t width_bytes)
        -> std::optional<std::pair<overlay::chdr, std::endian>> {
        for (const auto e : PROBE_ORDER) {
            if (auto pkt = overlay::chdr::decode(bytes, e, width_bytes)) {
                return std::pair{*pkt, e};
            }
        }
        return std::nullopt;
    }

    // Tick count -> seconds + picoseconds. long double so a full 64-bit tick count converts
    // exactly; the remainder is taken in ticks before scaling so precision is not lost to the
    // magnitude of the seconds part.
    auto ticks_to_timestamp(uint64_t ticks, double tick_rate) -> composite::timestamp {
        const auto t = static_cast<long double>(ticks);
        const auto r = static_cast<long double>(tick_rate);
        const long double whole = std::floor(t / r);
        composite::timestamp ts;
        if (whole >= static_cast<long double>(std::numeric_limits<uint32_t>::max())) {
            ts.seconds = std::numeric_limits<uint32_t>::max();  // saturate; ~136 years at any real rate
            return ts;
        }
        ts.seconds = static_cast<uint32_t>(whole);
        const long double frac_ticks = std::max(0.0L, t - whole * r);
        ts.picoseconds = static_cast<uint64_t>(frac_ticks * 1e12L / r);
        ts.normalize();
        return ts;
    }
} // anonymous namespace

chdr_parser::chdr_parser(const struct_props::signal_overrides& overrides)
    : m_overrides(overrides),
      m_width_bytes((overrides.chdr.width == 0 ? DEFAULT_CHDR_WIDTH_BITS : overrides.chdr.width) / 8) {
    // Resolved once, off the per-packet path (validator-enforced values).
    if (m_overrides.data_format.type == "signed_integer") {
        m_ov_type = composite::data_type::signed_integer;
    } else if (m_overrides.data_format.type == "unsigned_integer") {
        m_ov_type = composite::data_type::unsigned_integer;
    } else if (m_overrides.data_format.type == "floating_point") {
        m_ov_type = composite::data_type::floating_point;
    }
    if (m_overrides.data_format.endianness == "big") {
        m_ov_endianness = std::endian::big;
    } else if (m_overrides.data_format.endianness == "little") {
        m_ov_endianness = std::endian::little;
    }
}

auto chdr_parser::can_parse(const composite::immutable_buffer<uint8_t>& data) const -> bool {
    // CHDR has no magic word, so detection leans on the Length field matching the datagram
    // (overlay::chdr::decode) and claims only DATA packets: a stream whose first packet is a
    // stream-status or control packet simply detects one packet later.
    const auto decoded = decode_any(std::span{data.data(), data.size()}, m_width_bytes);
    return decoded.has_value() && decoded->first.is_data();
}

auto chdr_parser::parse(
    const composite::immutable_buffer<uint8_t>& data,
    const composite::metadata& current_metadata
) -> parse_result {
    parse_result result;
    const auto bytes = std::span{data.data(), data.size()};

    // Protocol lock-in does NOT trust later packets: every packet is re-validated, and in the
    // byte order this activation locked -- a packet that only validates the other way is not
    // part of this stream. Failures throw, which the component counts toward re-detection.
    std::optional<overlay::chdr> pkt;
    if (m_link_endianness.has_value()) {
        pkt = overlay::chdr::decode(bytes, *m_link_endianness, m_width_bytes);
    } else if (auto decoded = decode_any(bytes, m_width_bytes)) {
        pkt = decoded->first;
        m_link_endianness = decoded->second;
    }
    if (!pkt.has_value()) {
        throw std::out_of_range(
            "chdr_parser: not a CHDR packet (reserved type, or Length does not match the datagram)");
    }

    // Management / stream status / stream command / control share the link with data (flow
    // control status rides the same UDP flow). Valid CHDR, so a successful parse -- they must not
    // count toward re-detection -- but nothing to forward.
    if (!pkt->is_data()) {
        result.should_send = false;
        return result;
    }

    // Sequence numbers count per stream; a different destination endpoint is a different stream,
    // so it re-seeds rather than reporting a gap. seq_gap feeds the component's counter on every
    // gap; the warning is one-shot per activation.
    if (m_seq_initialized && pkt->dst_epid() == m_dst_epid) [[likely]] {
        const auto expected = static_cast<uint16_t>(m_seq_num + 1);
        if (pkt->seq_num() != expected) [[unlikely]] {
            result.seq_gap = true;
            if (!m_gap_warn) {
                m_gap_warn = true;
                result.warning = std::format(
                    "dropped pkt(s) expected={}, got={} (warning once; see the sequence-gap counter)",
                    expected, pkt->seq_num());
            }
        }
    }
    m_seq_initialized = true;
    m_seq_num = pkt->seq_num();
    m_dst_epid = pkt->dst_epid();

    // Effective metadata: CHDR describes none of it, so it is the overrides over sc16 defaults.
    // The published endianness follows the link. CHDR sc16 (UHD's sc16_chdr) puts I in the low
    // 16 bits of each 32-bit item, so a little-endian payload is already I,Q pairs in memory.
    const bool eff_complex = m_overrides.data_format.is_complex.value_or(true);
    const auto eff_type = m_ov_type.value_or(composite::data_type::signed_integer);
    const uint32_t eff_bits = m_overrides.data_format.bit_width > 0
                                  ? m_overrides.data_format.bit_width : DEFAULT_BIT_WIDTH;
    const std::endian eff_endianness = m_ov_endianness.value_or(*m_link_endianness);
    const double eff_sr = m_overrides.sample_rate.value_or(current_metadata.sample_rate);

    bool changed = !m_emitted
        || pkt->dst_epid() != m_published_epid
        || current_metadata.format.is_complex != eff_complex
        || current_metadata.format.type != eff_type
        || current_metadata.format.bit_width != eff_bits
        || current_metadata.format.endianness != eff_endianness
        || current_metadata.sample_rate != eff_sr;
    if (m_overrides.center_frequency.has_value()) {
        changed = changed || current_metadata.center_frequency != *m_overrides.center_frequency;
    }
    if (m_overrides.bandwidth.has_value()) {
        changed = changed || current_metadata.bandwidth != *m_overrides.bandwidth;
    }
    if (changed) [[unlikely]] {
        result.metadata = current_metadata;
        result.metadata.format.is_complex = eff_complex;
        result.metadata.format.type = eff_type;
        result.metadata.format.bit_width = eff_bits;
        result.metadata.format.endianness = eff_endianness;
        result.metadata.sample_rate = eff_sr;
        if (m_overrides.center_frequency.has_value()) {
            result.metadata.center_frequency = *m_overrides.center_frequency;
        }
        if (m_overrides.bandwidth.has_value()) {
            result.metadata.bandwidth = *m_overrides.bandwidth;
        }
        result.metadata.annotations["protocol"] = "chdr";
        result.metadata.annotations["chdr_dst_epid"] = static_cast<std::int64_t>(pkt->dst_epid());
        m_published_epid = pkt->dst_epid();
        result.metadata_changed = true;
        m_emitted = true;
    }

    // Timestamps are device ticks. The tick rate is the radio's (master clock) rate, which
    // differs from the sample rate behind a DDC -- hence its own option, falling back to the
    // sample rate. With neither known the data is still forwarded, untimed: unlike a V49 context
    // stream, nothing later on the wire will ever supply the rate.
    if (auto ticks = pkt->timestamp()) {
        const double tick_rate = m_overrides.chdr.tick_rate.value_or(eff_sr);
        if (tick_rate > 0.0) [[likely]] {
            result.timestamp = ticks_to_timestamp(*ticks, tick_rate);
        } else if (!m_ts_warn) {
            m_ts_warn = true;
            result.warning = "CHDR timestamps cannot be converted: no chdr.tick_rate or sample_rate "
                             "configured; forwarding data untimed";
        }
    }

    // An empty data packet is legitimate CHDR (an end-of-burst marker carries no samples).
    if (pkt->payload_size() == 0) {
        result.should_send = false;
        return result;
    }
    // Forwarded as-is: CHDR sc16 is I first in memory on a little-endian link (measured on an
    // X300, FPGA compat 39, UHD 4.6: the NR PSS correlates at 0.8 unswapped, at noise swapped).
    result.payload = data.slice(pkt->payload_start(), pkt->payload_size());
    result.should_send = true;
    return result;
}

} // namespace parsers
