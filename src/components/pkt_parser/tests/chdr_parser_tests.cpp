/*
 * Copyright (C) 2026 Geon Technologies, LLC
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * RFNoC CHDR parser contract: both link byte orders (and the little-endian sc16 I/Q rewrite),
 * CHDR_W-dependent geometry, tick -> timestamp conversion, non-data packets consumed without
 * counting as failures, per-packet re-validation under lock-in, and sequence tracking.
 */

#include <catch2/catch_test_macros.hpp>

#include "parsers/chdr_parser.hpp"
#include "parsers/parser_table.hpp"
#include "config.hpp"

#include <composite/buffers/buffer.hpp>
#include <composite/core/metadata.hpp>

#include <bit>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace {

constexpr uint8_t TYPE_STRS = 1;
constexpr uint8_t TYPE_RESERVED = 3;
constexpr uint8_t TYPE_DATA = 6;
constexpr uint8_t TYPE_DATA_TS = 7;

struct chdr_spec {
    uint8_t type{TYPE_DATA_TS};
    uint16_t seq{0};
    uint16_t epid{1};
    uint8_t num_mdata{0};
    bool eob{false};
    uint64_t ticks{0};
    std::size_t width_bytes{8};
    std::vector<uint8_t> payload{};
    std::size_t trailing_pad{0};          ///< datagram bytes past Length
    std::optional<uint16_t> length_override{};
    std::optional<uint8_t> num_mdata_claim{};  ///< header NumMData without laying the words out
};

// Hand-rolled (the test must not build its input with the code under test).
auto store_u64(std::vector<uint8_t>& out, std::size_t off, uint64_t v, std::endian e) -> void {
    for (std::size_t i = 0; i < 8; ++i) {
        const auto shift = (e == std::endian::little ? i : 7 - i) * 8;
        out[off + i] = static_cast<uint8_t>(v >> shift);
    }
}

auto make_chdr(const chdr_spec& s, std::endian e) -> composite::immutable_buffer<uint8_t> {
    const bool has_ts = s.type == TYPE_DATA_TS;
    const std::size_t first_line = s.width_bytes == 8 ? (has_ts ? 16 : 8) : s.width_bytes;
    const bool is_data = s.type == TYPE_DATA || s.type == TYPE_DATA_TS;
    const std::size_t payload_start = is_data ? first_line + s.num_mdata * s.width_bytes : 8;
    const std::size_t len = payload_start + s.payload.size();
    const uint64_t length = s.length_override.value_or(static_cast<uint16_t>(len));

    auto out = std::make_shared<std::vector<uint8_t>>(len + s.trailing_pad, 0xEE);
    const uint64_t hdr = (uint64_t{s.eob} << 57) | (uint64_t{s.type} << 53)
                       | (uint64_t{s.num_mdata_claim.value_or(s.num_mdata)} << 48) | (uint64_t{s.seq} << 32)
                       | (length << 16) | uint64_t{s.epid};
    store_u64(*out, 0, hdr, e);
    if (has_ts) {
        store_u64(*out, 8, s.ticks, e);
    }
    std::copy(s.payload.begin(), s.payload.end(), out->begin() + static_cast<std::ptrdiff_t>(payload_start));
    return composite::immutable_buffer<uint8_t>{out};
}

auto bytes_of(const composite::immutable_buffer<uint8_t>& b) -> std::vector<uint8_t> {
    return {b.data(), b.data() + b.size()};
}

const std::vector<uint8_t> PAYLOAD{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};

auto overrides_with(auto&& fn) -> struct_props::signal_overrides {
    struct_props::signal_overrides ov{};
    fn(ov);
    return ov;
}

} // namespace

TEST_CASE("little-endian CHDR: detected, sc16 rewritten I-first, defaults published",
          "[pkt_parser][chdr]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    const auto pkt = make_chdr({.payload = PAYLOAD}, std::endian::little);

    REQUIRE(parser.can_parse(pkt));
    const auto r = parser.parse(pkt, composite::metadata{});

    REQUIRE(r.should_send);
    // Each LE item32 is {Q_lo, Q_hi, I_lo, I_hi}; the halves are exchanged.
    CHECK(bytes_of(r.payload) == std::vector<uint8_t>{0x03, 0x04, 0x01, 0x02, 0x07, 0x08, 0x05, 0x06});
    REQUIRE(r.metadata_changed);
    CHECK(r.metadata.format.is_complex);
    CHECK(r.metadata.format.type == composite::data_type::signed_integer);
    CHECK(r.metadata.format.bit_width == 16);
    CHECK(r.metadata.format.endianness == std::endian::little);
    CHECK(r.metadata.annotations.at("protocol").to_string() == "chdr");
}

TEST_CASE("big-endian CHDR: payload forwarded as-is, big-endian published",
          "[pkt_parser][chdr]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    const auto pkt = make_chdr({.payload = PAYLOAD}, std::endian::big);

    REQUIRE(parser.can_parse(pkt));
    const auto r = parser.parse(pkt, composite::metadata{});

    REQUIRE(r.should_send);
    CHECK(bytes_of(r.payload) == PAYLOAD);
    CHECK(r.payload.data() == pkt.data() + 16);  // zero-copy slice past header + timestamp
    CHECK(r.metadata.format.endianness == std::endian::big);
}

TEST_CASE("non-sc16 little-endian payloads are not rewritten", "[pkt_parser][chdr]") {
    parsers::chdr_parser parser{overrides_with([](auto& ov) {
        ov.data_format.type = "floating_point";
        ov.data_format.bit_width = 32;
    })};
    const auto r = parser.parse(make_chdr({.payload = PAYLOAD}, std::endian::little), composite::metadata{});
    CHECK(bytes_of(r.payload) == PAYLOAD);
}

TEST_CASE("CHDR tick timestamps convert with tick_rate, falling back to sample_rate",
          "[pkt_parser][chdr][timestamp]") {
    constexpr double rate = 200e6;
    const uint64_t ticks = 3 * 200'000'000ULL + 50'000'000ULL;  // 3.25 s

    SECTION("tick_rate") {
        parsers::chdr_parser parser{overrides_with([&](auto& ov) {
            ov.chdr.tick_rate = rate;
            ov.sample_rate = 1e6;  // must NOT be used for ticks
        })};
        const auto r = parser.parse(make_chdr({.ticks = ticks, .payload = PAYLOAD}, std::endian::big), {});
        CHECK(r.timestamp.seconds == 3);
        CHECK(r.timestamp.picoseconds == 250'000'000'000ULL);
    }
    SECTION("sample_rate fallback") {
        parsers::chdr_parser parser{overrides_with([&](auto& ov) { ov.sample_rate = rate; })};
        const auto r = parser.parse(make_chdr({.ticks = ticks, .payload = PAYLOAD}, std::endian::big), {});
        CHECK(r.timestamp.seconds == 3);
        CHECK(r.timestamp.picoseconds == 250'000'000'000ULL);
        CHECK(r.metadata.sample_rate == rate);
    }
    SECTION("no rate: forwarded untimed, warned once") {
        parsers::chdr_parser parser{struct_props::signal_overrides{}};
        const auto r1 = parser.parse(make_chdr({.seq = 0, .ticks = ticks, .payload = PAYLOAD}, std::endian::big), {});
        CHECK(r1.should_send);
        CHECK(r1.timestamp.seconds == 0);
        CHECK(r1.timestamp.picoseconds == 0);
        CHECK(r1.warning.has_value());
        const auto r2 = parser.parse(make_chdr({.seq = 1, .ticks = ticks, .payload = PAYLOAD}, std::endian::big), {});
        CHECK_FALSE(r2.warning.has_value());
    }
}

TEST_CASE("CHDR_W > 64: timestamp shares line 0, metadata words are CHDR_W wide",
          "[pkt_parser][chdr][width]") {
    parsers::chdr_parser parser{overrides_with([](auto& ov) {
        ov.chdr.width = 128;
        ov.chdr.tick_rate = 1e6;
    })};

    SECTION("timestamped, two metadata lines") {
        const auto pkt = make_chdr({.num_mdata = 2, .ticks = 1'500'000, .width_bytes = 16, .payload = PAYLOAD},
                                   std::endian::big);
        const auto r = parser.parse(pkt, {});
        CHECK(r.payload.data() == pkt.data() + 16 + 2 * 16);
        CHECK(bytes_of(r.payload) == PAYLOAD);
        CHECK(r.timestamp.seconds == 1);
    }
    SECTION("untimestamped: payload still starts after the full first line") {
        const auto pkt = make_chdr({.type = TYPE_DATA, .width_bytes = 16, .payload = PAYLOAD}, std::endian::big);
        const auto r = parser.parse(pkt, {});
        CHECK(r.payload.data() == pkt.data() + 16);
    }
}

TEST_CASE("CHDR Length must account for the datagram (up to one line of padding)",
          "[pkt_parser][chdr][hardening]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};

    CHECK(parser.can_parse(make_chdr({.payload = PAYLOAD, .trailing_pad = 7}, std::endian::big)));
    CHECK_FALSE(parser.can_parse(make_chdr({.payload = PAYLOAD, .trailing_pad = 8}, std::endian::big)));
    CHECK_FALSE(parser.can_parse(make_chdr({.payload = PAYLOAD, .length_override = 200}, std::endian::big)));
    CHECK_FALSE(parser.can_parse(make_chdr({.type = TYPE_RESERVED, .payload = PAYLOAD}, std::endian::big)));
    // Metadata words claimed past Length.
    CHECK_FALSE(parser.can_parse(make_chdr({.payload = PAYLOAD, .num_mdata_claim = 2}, std::endian::big)));
    // Detection claims data packets only.
    CHECK_FALSE(parser.can_parse(make_chdr({.type = TYPE_STRS}, std::endian::big)));

    // Under lock-in the same checks throw (counted drop -> re-detection pressure).
    (void)parser.parse(make_chdr({.payload = PAYLOAD}, std::endian::big), {});
    CHECK_THROWS_AS(parser.parse(make_chdr({.payload = PAYLOAD, .length_override = 200}, std::endian::big), {}),
                    std::out_of_range);
    std::vector<uint8_t> tiny(4, 0);
    CHECK_THROWS_AS(parser.parse(composite::immutable_buffer<uint8_t>{std::make_shared<std::vector<uint8_t>>(tiny)}, {}),
                    std::out_of_range);
}

TEST_CASE("CHDR link byte order is locked per activation", "[pkt_parser][chdr]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    (void)parser.parse(make_chdr({.payload = PAYLOAD}, std::endian::big), {});
    CHECK_THROWS_AS(parser.parse(make_chdr({.seq = 1, .payload = PAYLOAD}, std::endian::little), {}),
                    std::out_of_range);

    parser.on_activated();
    const auto r = parser.parse(make_chdr({.payload = PAYLOAD}, std::endian::little), {});
    CHECK(r.metadata.format.endianness == std::endian::little);
}

TEST_CASE("CHDR non-data packets and empty EOB packets are consumed, not failures",
          "[pkt_parser][chdr]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    (void)parser.parse(make_chdr({.seq = 0, .payload = PAYLOAD}, std::endian::little), {});

    const auto strs = parser.parse(make_chdr({.type = TYPE_STRS, .seq = 77}, std::endian::little), {});
    CHECK_FALSE(strs.should_send);
    CHECK_FALSE(strs.seq_gap);

    const auto eob = parser.parse(make_chdr({.seq = 1, .eob = true, .payload = {}}, std::endian::little), {});
    CHECK_FALSE(eob.should_send);
    CHECK_FALSE(eob.seq_gap);  // non-data seq numbers did not disturb data tracking
}

TEST_CASE("CHDR sequence tracking: per-gap flag, one-shot warning, wrap, endpoint re-seed",
          "[pkt_parser][chdr][seq]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    auto data = [&](uint16_t seq, uint16_t epid = 1) {
        return parser.parse(make_chdr({.seq = seq, .epid = epid, .payload = PAYLOAD}, std::endian::big), {});
    };

    (void)data(65534);
    CHECK_FALSE(data(65535).seq_gap);
    CHECK_FALSE(data(0).seq_gap);  // 16-bit wrap

    const auto gap1 = data(5);
    CHECK(gap1.seq_gap);
    CHECK(gap1.warning.has_value());
    const auto gap2 = data(9);
    CHECK(gap2.seq_gap);
    CHECK_FALSE(gap2.warning.has_value());

    CHECK_FALSE(data(1000, /*epid=*/2).seq_gap);  // a different endpoint is a different stream
    CHECK_FALSE(data(1001, /*epid=*/2).seq_gap);
}

TEST_CASE("CHDR destination endpoint is published, republishing only when it changes",
          "[pkt_parser][chdr][metadata]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    composite::metadata current{};
    // Mirror the component: the published metadata becomes the next packet's baseline.
    auto data = [&](uint16_t seq, uint16_t epid) {
        auto r = parser.parse(make_chdr({.seq = seq, .epid = epid, .payload = PAYLOAD}, std::endian::big), current);
        if (r.metadata_changed) { current = r.metadata; }
        return r;
    };
    auto epid_of = [](const composite::metadata& md) {
        const auto& v = md.annotations.at("chdr_dst_epid");
        REQUIRE(v.holds<std::int64_t>());
        return v.get<std::int64_t>();
    };

    const auto first = data(0, 0x0102);
    REQUIRE(first.metadata_changed);
    CHECK(epid_of(first.metadata) == 0x0102);

    CHECK_FALSE(data(1, 0x0102).metadata_changed);  // steady state: no rebuild

    const auto moved = data(0, 0x0007);
    REQUIRE(moved.metadata_changed);
    CHECK(epid_of(moved.metadata) == 0x0007);
    CHECK_FALSE(data(1, 0x0007).metadata_changed);
}

TEST_CASE("CHDR little-endian rewrite survives swap-pool exhaustion", "[pkt_parser][chdr][pool]") {
    parsers::chdr_parser parser{struct_props::signal_overrides{}};
    std::vector<composite::immutable_buffer<uint8_t>> held;  // downstream holding every buffer
    for (uint16_t i = 0; i < 200; ++i) {
        const std::vector<uint8_t> p{static_cast<uint8_t>(i), 0xA0, 0xB0, 0xC0};
        auto r = parser.parse(make_chdr({.seq = i, .payload = p}, std::endian::little), {});
        REQUIRE(r.should_send);
        held.push_back(std::move(r.payload));
    }
    for (uint16_t i = 0; i < 200; ++i) {
        CHECK(bytes_of(held[i]) == std::vector<uint8_t>{0xB0, 0xC0, static_cast<uint8_t>(i), 0xA0});
    }
}

TEST_CASE("table detection: CHDR packets go to chdr, other protocols are not claimed by it",
          "[pkt_parser][chdr][parser_table]") {
    const struct_props::signal_overrides ov{};
    std::vector<std::unique_ptr<parsers::protocol_parser>> parsers_in_order;
    for (const auto& entry : parsers::parser_table()) {
        parsers_in_order.push_back(entry.make(ov));
    }
    auto detect = [&](const composite::immutable_buffer<uint8_t>& pkt) -> std::string_view {
        for (const auto& p : parsers_in_order) {
            if (p->can_parse(pkt)) { return p->name(); }
        }
        return "";
    };

    // vita49 is probed after chdr and would otherwise claim these on its packet-type nibble.
    CHECK(detect(make_chdr({.epid = 0x0002, .payload = PAYLOAD}, std::endian::little)) == "chdr");
    CHECK(detect(make_chdr({.epid = 0x0002, .payload = PAYLOAD}, std::endian::big)) == "chdr");

    // A bare V49 signal-data packet (header word 0x1000'0004 + stream id + 8 bytes) stays vita49.
    auto v49 = std::make_shared<std::vector<uint8_t>>(16, 0);
    (*v49)[0] = 0x10;
    (*v49)[3] = 0x04;
    CHECK(detect(composite::immutable_buffer<uint8_t>{v49}) == "vita49");
}
