"""
Variable-length packets between image buffers (:mod:`mio.devices.stream.packets`)
"""

import json
import struct
import zlib

import numpy as np
import pytest

from mio.devices.stream import StreamDevConfig
from mio.devices.stream.packets import PACKET_PREAMBLE, PacketExtractor, _to_wire, find_packets

# Framed by the firmware's txPacketFrame() (MS_tx_packet.c):
# message_id 0xF0 (test packet), 13 data bytes (31 * i)
DUMMY_WORDS = [0xFF00CCCC] * 10
FIRMWARE_TEST_PACKET = DUMMY_WORDS + [
    0xF8552ED8, 0x00F0000D, 0x5D3E1F00, 0xD9BA9B7C, 0x553617F8, 0x00000074, 0x52FA9D88,
]  # fmt: skip
TEST_DATA = bytes((31 * i) & 0xFF for i in range(13))


def frame_packet(message_id: int, data: bytes) -> list[int]:
    """Same framing as the firmware, as MCU words"""
    n_words = (len(data) + 3) // 4
    body = struct.pack("<I", len(data) | (message_id << 16)) + data.ljust(4 * n_words, b"\0")
    words = list(np.frombuffer(body, dtype="<u4"))
    return [*DUMMY_WORDS, PACKET_PREAMBLE, *words, zlib.crc32(body)]


@pytest.fixture
def config() -> StreamDevConfig:
    return StreamDevConfig.from_id("test-wireless-200px")


def image_buffer_words(config: StreamDevConfig) -> list[int]:
    """preamble, header and pixels of one full buffer (contents don't matter here)"""
    n = config.header_len // 32 + max(config.buffer_npix) // 4
    return [int.from_bytes(config.preamble, "big")] + list(range(1, n))


def to_bits(words: list[int], config: StreamDevConfig, shift: int) -> bytes:
    """Wire bytes of the words, delayed by ``shift`` bits"""
    raw = _to_wire(words, config)
    if shift == 0:
        return raw
    bits = "1" * shift + "".join(f"{b:08b}" for b in raw)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def test_python_framing_matches_firmware():
    assert frame_packet(0xF0, TEST_DATA) == FIRMWARE_TEST_PACKET


@pytest.mark.parametrize("shift", [0, 3, 7])
def test_find_packets_after_pixels(config, shift):
    """Back-to-back packets behind the pixels of a buffer are found at any bit offset"""
    words = (
        image_buffer_words(config)
        + [int(w) for w in FIRMWARE_TEST_PACKET]
        + frame_packet(2, bytes(range(40)))
        + frame_packet(0x1234, b"any data")
    )
    packets = find_packets(
        to_bits(words, config, shift), config, start=4 * len(image_buffer_words(config)) - 16
    )

    assert [(p.message_id, p.data) for p in packets] == [
        (0xF0, TEST_DATA),
        (2, bytes(range(40))),
        (0x1234, b"any data"),
    ]
    assert all(p.crc_ok for p in packets)


def test_bad_crc_is_flagged(config):
    words = frame_packet(4, bytes(30))
    words[-2] ^= 1 << 7  # one data bit flipped on the link
    (packet,) = find_packets(to_bits(words, config, 0), config)
    assert not packet.crc_ok


def test_extractor_writes_packets(config, tmp_path):
    """Packets with a good CRC go to the JSON Lines file, data as hex"""
    out = tmp_path / "packets.jsonl"
    good = frame_packet(6, bytes([42, 0, 10]))
    bad = frame_packet(6, bytes([1]))
    bad[-1] ^= 1  # CRC damaged on the link
    node = PacketExtractor(id="packets", config=config, path=out)
    node.init()
    node.process(
        [
            to_bits(image_buffer_words(config) + good, config, 5),
            to_bits(image_buffer_words(config) + bad, config, 0),
        ]
    )
    node.deinit()
    (line,) = out.read_text().splitlines()
    record = json.loads(line)
    assert (record["message_id"], record["data_bytes"], record["data"]) == (6, 3, "2a000a")
