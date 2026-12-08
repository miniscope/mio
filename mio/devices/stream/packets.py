"""
Variable-length packets that the wireless firmware sends between image buffers.

Words: dummy words, preamble ``0xF8552ED8``, data_bytes (15:0) | message_id (31:16), data zero
padded to a word, CRC-32 (as :func:`zlib.crc32`) over the data_bytes/message_id word and data.
They arrive after the pixels of a buffer, where :func:`.trim_or_pad` drops them from the image.
This module finds them and checks the CRC; the data is passed on as it is.
"""

import json
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from noob import Node
from pydantic import PrivateAttr

from mio import init_logger
from mio.devices.stream.config import StreamDevConfig

PACKET_PREAMBLE = 0xF8552ED8
"""Preamble of a packet (not the image preamble), as the MCU stores it"""


@dataclass
class TxPacket:
    """One packet found in the stream"""

    message_id: int
    data_bytes: int
    crc_ok: bool
    data: bytes = field(repr=False)
    recv_unix_time: float = 0.0

    def to_record(self) -> dict[str, Any]:
        """JSON-serializable form, with the data as hex"""
        return {
            "message_id": self.message_id,
            "data_bytes": self.data_bytes,
            "data": self.data.hex(),
            "recv_unix_time": self.recv_unix_time,
        }


def _reverse_bits_table() -> np.ndarray:
    return np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)


_REV8 = _reverse_bits_table()


def _to_mcu_words(raw: bytes, config: StreamDevConfig) -> np.ndarray:
    """Undo the wire bit/byte order the same way as for header words"""
    words = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<u4")
    if config.reverse_header_bits:
        words = np.frombuffer(_REV8[words.view(np.uint8)].tobytes(), dtype="<u4").byteswap()
    if config.reverse_header_bytes:
        words = words.byteswap()
    return words


def _to_wire(words: list[int], config: StreamDevConfig) -> bytes:
    """MCU words as they appear in the raw stream (inverse of :func:`_to_mcu_words`)"""
    arr = np.asarray(words, dtype="<u4")
    if config.reverse_header_bytes:
        arr = arr.byteswap()
    if config.reverse_header_bits:
        arr = np.frombuffer(_REV8[arr.byteswap().view(np.uint8)].tobytes(), dtype="<u4")
    return arr.tobytes()


def _shifted(raw: np.ndarray, shift: int) -> bytes:
    """the bytes of ``raw`` starting ``shift`` bits later (MSB first, as :class:`bitstring.Bits`)"""
    if shift == 0:
        return raw.tobytes()
    x = raw.astype(np.uint16)
    return (((x[:-1] << shift) | (x[1:] >> (8 - shift))) & 0xFF).astype(np.uint8).tobytes()


def find_packets(
    buffer: bytes, config: StreamDevConfig, start: int = 0, max_data_bytes: int = 4096
) -> list[TxPacket]:
    """
    Find packets in one raw buffer from :class:`.SplitBuffers` at any bit offset.

    Parameters
    ----------
    buffer : bytes
        Raw bytes from one preamble to the next.
    config : StreamDevConfig
        For the bit/byte order of the link.
    start : int
        Byte offset to start searching from (packets follow the pixels).
    max_data_bytes : int
        data_bytes above this is treated as a false preamble match.
    """
    raw = np.frombuffer(buffer, dtype=np.uint8)[start:]
    preamble = _to_wire([PACKET_PREAMBLE], config)
    found = []
    for shift in range(8):
        data = _shifted(raw, shift)
        i = data.find(preamble)
        while i >= 0:
            found.append((i, shift, data))
            i = data.find(preamble, i + 1)
    packets = []
    for i, _shift, data in sorted(found, key=lambda f: (f[0], f[1])):
        head = data[i + 4 : i + 8]
        if len(head) < 4:
            continue
        word = int(_to_mcu_words(head, config)[0])
        data_bytes, message_id = word & 0xFFFF, word >> 16
        if data_bytes > max_data_bytes:
            continue
        n_words = (data_bytes + 3) // 4
        body = data[i + 4 : i + 4 + 4 * (n_words + 2)]
        if len(body) < 4 * (n_words + 2):
            continue
        mcu = _to_mcu_words(body, config).astype("<u4").tobytes()
        crc_ok = zlib.crc32(mcu[:-4]) == int.from_bytes(mcu[-4:], "little")
        packets.append(
            TxPacket(
                message_id=message_id,
                data_bytes=data_bytes,
                crc_ok=crc_ok,
                data=mcu[4 : 4 + data_bytes],
            )
        )
    return packets


class PacketExtractor(Node):
    """
    Find packets in the split buffers and optionally append every packet with a good CRC to a
    JSON Lines file.
    """

    config: StreamDevConfig
    path: Path | None = None

    _file: TextIO | None = PrivateAttr(default=None)
    _counts: dict[str, int] = PrivateAttr(default_factory=dict)

    def init(self) -> None:
        """Open the output file"""
        if self.path is not None:
            self._file = open(self.path, "a", buffering=1)  # noqa: SIM115 - kept open until deinit

    def process(self, chunks: list[bytes]) -> None:
        """Look for packets after the pixels of each buffer"""
        header_bytes = self.config.header_len // 8
        pixel_bytes = min(self.config.buffer_npix) * self.config.pix_depth // 8
        start = max(header_bytes + pixel_bytes - 16, 0)
        for chunk in chunks:
            if len(chunk) <= start + 12:
                continue
            for packet in find_packets(chunk, self.config, start=start):
                packet.recv_unix_time = time.time()
                key = f"message_id {packet.message_id}" if packet.crc_ok else "crc_error"
                self._counts[key] = self._counts.get(key, 0) + 1
                if packet.crc_ok and self._file is not None:
                    self._file.write(json.dumps(packet.to_record()) + "\n")

    def deinit(self) -> None:
        """Close the output file and log the counts"""
        if self._counts:
            init_logger("stream.packets").info("Packets received: %s", self._counts)
        if self._file is not None:
            self._file.close()
            self._file = None
