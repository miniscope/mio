"""
Update miniscope device configuration, such as LED, GAIN, etc.
"""

import json
import secrets
import struct
import time
from enum import IntEnum
from pathlib import Path
from typing import Literal

import serial
import serial.tools.list_ports

from mio.logging import init_logger
from mio.models.devupdate import DevUpdateCommand, UpdateCommandDefinitions

logger = init_logger(name="device_update")
FTDI_VENDOR_ID = 0x0403
FTDI_PRODUCT_ID = 0x6001


WAKE_SECONDS = 0.02
"""v2: time between the wake byte and the frame, so the firmware pauses its optical stream first"""

ACK_TIMEOUT_SECONDS = 2.0
"""v2 with ``ack``: wait this long for a CMD_ACK before resending (answers come within ~0.6 s)"""

NAK_GRACE_SECONDS = 0.3
"""After a NAK, keep looking this long for an OK of a later attempt before resending"""

CMD_ACK_MESSAGE_ID = 6
"""message_id of the firmware's answer to a v2 frame (TX_MESSAGE_ID_CMD_ACK)"""


class AckStatus(IntEnum):
    """Status in a CMD_ACK (IR_ACK_* in the firmware)"""

    OK = 0
    BAD_CRC = 1
    INCOMPLETE = 2
    UNKNOWN_TARGET = 3
    DUPLICATE = 4


V2_SEQ_COUNT = 63
"""v2 sequence numbers are 0-62, so the byte after MSB is never the v1 reset byte 0xFF"""


def crc12(payloads: bytes | list[int]) -> int:
    """CRC-16/CCITT-FALSE of the 6-bit payloads, low 12 bits (firmware ``irCommandCRC12``)"""
    crc = 0xFFFF
    for b in payloads:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc & 0xFFF


def encode_v2(device_id: int, key: int, value: int, seq: int) -> bytes:
    """
    IR command v2 frame, then the reset byte::

        00 1 ddddd | 11 tttttt | 01 vvvvvv | 10 vvvvvv | 11 ssssss | 11 crc[5:0] | 11 crc[11:6]

    followed by 0xFF.
    """
    if not 0 <= seq < V2_SEQ_COUNT:
        raise ValueError(f"v2 sequence numbers are 0-{V2_SEQ_COUNT - 1}")
    d = UpdateCommandDefinitions
    payloads = [
        d.id_v2_flag | (device_id & 0x1F),
        key & 0x3F,
        value & d.LSB_value_mask,
        (value & d.MSB_value_mask) >> 6,
        seq & 0x3F,
    ]
    check = crc12(payloads)
    headers = [d.id_header, d.key_header, d.LSB_header, d.MSB_header, d.key_header]
    frame = [h | p for h, p in zip(headers, payloads)]
    frame += [d.key_header | (check & 0x3F), d.key_header | (check >> 6), d.reset_byte]
    return bytes(frame)


def decode_ack(record: dict) -> dict | None:
    """
    The CMD_ACK in a packets.jsonl record (seq, status, target, value, CRC received and computed,
    little endian), or None for other packets
    """
    if record.get("message_id") != CMD_ACK_MESSAGE_ID:
        return None
    data = bytes.fromhex(record.get("data", ""))
    if len(data) < 9:
        return None
    seq, status, target, value, received, computed = struct.unpack_from("<3B3H", data)
    try:
        status_name = AckStatus(status).name
    except ValueError:
        status_name = str(status)
    return {
        "seq": seq,
        "status": status_name,
        "target": target,
        "value": value,
        "crc_received": received,
        "crc_computed": computed,
    }


def _wait_ack(ack: Path, offset: int, seq: int, timeout: float) -> dict | None:
    """
    Follow packets.jsonl from ``offset``: the first CMD_ACK for ``seq`` that is not a NAK, else the
    first NAK once :data:`NAK_GRACE_SECONDS` passed without one, else None at ``timeout``.
    """
    deadline = time.monotonic() + timeout
    pending = ""
    nak = None
    while True:
        with open(ack) as f:
            f.seek(offset)
            pending += f.read()
            offset = f.tell()
        *lines, pending = pending.split("\n")
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            answer = decode_ack(record)
            if answer is None:
                continue
            if answer["status"] in ("BAD_CRC", "INCOMPLETE"):
                if nak is None:
                    nak = answer
                    deadline = min(deadline, time.monotonic() + NAK_GRACE_SECONDS)
            elif answer["seq"] == seq:
                return answer
        if time.monotonic() >= deadline:
            return nak
        time.sleep(0.02)


def device_update(
    key: str,
    value: int,
    device_id: int,
    port: str | None = None,
    protocol: Literal["v1", "v2"] = "v2",
    ack: Path | None = None,
    retries: int = 3,
) -> dict | None:
    """
    Remote update of device configuration.

    Args:
        device_id: ID of the device. 0 will update all devices.
        port: Serial port to which the device is connected.
        key: What to update on the device (e.g., LED, GAIN).
        value: Value to which the key should be updated.
        protocol: ``"v2"`` (default): frame with a sequence number and CRC-12, applied only if the
            CRC matches and answered with a CMD_ACK packet. ``"v1"``: for older firmware.
        ack: v2: packets.jsonl of the running capture. The frame is resent on a NAK or when no
            answer arrives within :data:`ACK_TIMEOUT_SECONDS`, up to ``retries`` times.

    Returns:
        v2: ``{"seq", "attempts", "status", "answers"}`` (status None without an answer); v1: None.
    """

    if port:
        logger.debug(f"Using port {port}")
    else:
        ftdi_port_list = find_ftdi_device()
        if len(ftdi_port_list) == 0:
            raise ValueError("No FTDI devices found.")
        if len(ftdi_port_list) > 1:
            raise ValueError("Multiple FTDI devices found. Please specify the port.")
        if len(ftdi_port_list) == 1:
            port = ftdi_port_list[0]
            logger.debug(f"Using port {port}")

    command = DevUpdateCommand(device_id=device_id, port=port, key=key, value=value)
    logger.info(f"Updating device id {device_id} with {key}={value}")
    if protocol == "v2":
        return _update_v2(command, ack, retries)

    try:
        serial_port = serial.Serial(port=command.port, baudrate=2400, timeout=5, stopbits=2)
    except Exception as e:
        logger.exception(e)
        raise e
    logger.debug("Open serial port")

    try:
        id_command = (command.device_id + UpdateCommandDefinitions.id_header) & 0xFF
        serial_port.write(id_command.to_bytes(1, "big"))
        logger.debug(f"Command: {format(id_command, '08b')}; Device ID: {command.device_id}")
        time.sleep(0.1)

        key_command = (command.key.value + UpdateCommandDefinitions.key_header) & 0xFF
        serial_port.write(key_command.to_bytes(1, "big"))
        logger.debug(f"Command: {format(key_command, '08b')}; Key: {command.key.name}")
        time.sleep(0.1)

        value_LSB_command = (
            (command.value & UpdateCommandDefinitions.LSB_value_mask)
            + UpdateCommandDefinitions.LSB_header
        ) & 0xFF
        serial_port.write(value_LSB_command.to_bytes(1, "big"))
        logger.debug(f"Command: {format(value_LSB_command, '08b')}; Value: {command.value} (LSB)")
        time.sleep(0.1)

        value_MSB_command = (
            ((command.value & UpdateCommandDefinitions.MSB_value_mask) >> 6)
            + UpdateCommandDefinitions.MSB_header
        ) & 0xFF
        serial_port.write(value_MSB_command.to_bytes(1, "big"))
        logger.debug(f"Command: {format(value_MSB_command, '08b')}; Value: {command.value} (MSB)")
        time.sleep(0.1)

        serial_port.write(UpdateCommandDefinitions.reset_byte.to_bytes(1, "big"))

    finally:
        serial_port.close()
        logger.debug("Closed serial port")


def _update_v2(command: DevUpdateCommand, ack: Path | None, retries: int) -> dict:
    if command.device_id > 31:
        raise ValueError("IR command v2 supports device IDs 0-31")
    seq = secrets.randbelow(V2_SEQ_COUNT)
    frame = encode_v2(command.device_id, command.key.value, command.value, seq)
    result = {"seq": seq, "attempts": 0, "status": None, "answers": []}
    serial_port = serial.Serial(port=command.port, baudrate=2400, timeout=5, stopbits=2)
    try:
        for _ in range(1 + (retries if ack is not None else 0)):
            offset = ack.stat().st_size if ack is not None and ack.exists() else 0
            serial_port.write(UpdateCommandDefinitions.reset_byte.to_bytes(1, "big"))
            serial_port.flush()
            time.sleep(WAKE_SECONDS)
            serial_port.write(frame)
            serial_port.flush()
            result["attempts"] += 1
            logger.debug(f"v2 frame seq {seq}: {frame.hex(' ')} (attempt {result['attempts']})")
            if ack is None:
                break
            answer = _wait_ack(ack, offset, seq, ACK_TIMEOUT_SECONDS)
            status = answer["status"] if answer else None
            result["answers"].append(status)
            logger.info(f"seq {seq} attempt {result['attempts']}: {status or 'no answer'}")
            if status in ("OK", "DUPLICATE", "UNKNOWN_TARGET"):
                result["status"] = status
                break
    finally:
        serial_port.close()
    return result


def find_ftdi_device() -> list[str]:
    """
    Find FTDI devices connected to the computer.
    """
    ports = serial.tools.list_ports.comports()
    ftdi_ports = []

    for port in ports:
        if port.vid == FTDI_VENDOR_ID and port.pid == FTDI_PRODUCT_ID:
            ftdi_ports.append(port.device)

    return ftdi_ports
