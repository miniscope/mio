import json
import struct
from unittest.mock import MagicMock, call, patch

import pytest
import serial
from pydantic import ValidationError

from mio.device_update import (
    AckStatus,
    crc12,
    decode_ack,
    device_update,
    encode_v2,
    find_ftdi_device,
)
from mio.models.devupdate import DevUpdateCommand, UpdateCommandDefinitions, UpdateKey


def ack_record(seq: int, status: str) -> dict:
    """A CMD_ACK as PacketExtractor writes it to packets.jsonl"""
    data = struct.pack("<3B3H", seq, AckStatus[status], 10, 0x51, 0x00E, 0x00E)
    return {"message_id": 6, "data_bytes": len(data), "data": data.hex()}


@pytest.fixture
def mock_serial_fixture(request):
    device_list = request.param
    with (
        patch("serial.Serial") as mock_serial,
        patch("serial.tools.list_ports.comports") as mock_comports,
    ):
        mock_serial_instance = mock_serial.return_value
        mock_comports.return_value = [
            MagicMock(vid=device["vid"], pid=device["pid"], device=device["device"])
            for device in device_list
        ]
        yield mock_serial, mock_comports, mock_serial_instance


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [
            {"vid": 0x0403, "pid": 0x6001, "device": "COM3"},
            {"vid": 0x0111, "pid": 0x6111, "device": "COM2"},
        ],
    ],
    indirect=True,
)
def test_devupdate_with_device_connected(mock_serial_fixture):
    """
    Test device_update function with a device connected.
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture
    key = "LED"
    value = 2
    device_id = 1
    port = "COM3"

    device_update(key, value, device_id, port, protocol="v1")

    mock_serial.assert_called_once_with(port=port, baudrate=2400, timeout=5, stopbits=2)

    id_command = (device_id + UpdateCommandDefinitions.id_header) & 0xFF
    key_command = (UpdateKey.LED.value + UpdateCommandDefinitions.key_header) & 0xFF
    value_LSB_command = (
        (value & UpdateCommandDefinitions.LSB_value_mask) + UpdateCommandDefinitions.LSB_header
    ) & 0xFF
    value_MSB_command = (
        ((value & UpdateCommandDefinitions.MSB_value_mask) >> 6)
        + UpdateCommandDefinitions.MSB_header
    ) & 0xFF
    reset_command = UpdateCommandDefinitions.reset_byte

    expected_calls = [
        call(id_command.to_bytes(1, "big")),
        call(key_command.to_bytes(1, "big")),
        call(value_LSB_command.to_bytes(1, "big")),
        call(value_MSB_command.to_bytes(1, "big")),
        call(reset_command.to_bytes(1, "big")),
    ]

    assert mock_serial_instance.write.call_count == len(expected_calls)
    mock_serial_instance.write.assert_has_calls(expected_calls, any_order=False)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [],
    ],
    indirect=True,
)
def test_devupdate_without_device_connected(mock_serial_fixture):
    """
    Test device_update function without a device connected.
    """

    key = "GAIN"
    value = 2
    device_id = 0

    with pytest.raises(ValueError, match="No FTDI devices found."):
        device_update(key, value, device_id)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [
            {"vid": 0x0403, "pid": 0x6001, "device": "COM3"},
            {"vid": 0x0111, "pid": 0x6111, "device": "COM2"},
        ],
    ],
    indirect=True,
)
def test_find_ftdi_device(mock_serial_fixture):
    """
    Test find_ftdi_device function.
    """
    result = find_ftdi_device()

    assert result == ["COM3"]


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [
            {"vid": 0x0403, "pid": 0x6001, "device": "COM3"},
            {"vid": 0x0111, "pid": 0x6111, "device": "COM2"},
        ],
    ],
    indirect=True,
)
def test_invalid_key_raises_error(mock_serial_fixture):
    """
    Test that an invalid key raises an error.
    """

    key = "RANDOM_STRING"
    value = 50
    device_id = 1
    port = "COM3"

    with pytest.raises(ValidationError, match="Key RANDOM_STRING not found"):
        device_update(key, value, device_id, port)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [
            {"vid": 0x0403, "pid": 0x6001, "device": "COM3"},
            {"vid": 0x0111, "pid": 0x6111, "device": "COM2"},
        ],
    ],
    indirect=True,
)
def test_invalid_led_value_raises_error(mock_serial_fixture):
    """
    Test that an invalid LED value raises an error.
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture

    key = "LED"
    value = 150  # LED value should be between 0 and 100
    device_id = 1
    port = "COM3"

    with pytest.raises(ValidationError, match="For LED, value must be between 0 and 100"):
        device_update(key, value, device_id, port)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [
            {"vid": 0x0403, "pid": 0x6001, "device": "COM3"},
            {"vid": 0x0403, "pid": 0x6001, "device": "COM2"},
        ],
    ],
    indirect=True,
)
def test_devupdate_with_multiple_ftdi_devices(mock_serial_fixture):
    """
    Test that multiple FTDI devices raise an error.
    """

    key = "GAIN"
    value = 5
    device_id = 1

    with pytest.raises(ValueError, match="Multiple FTDI devices found. Please specify the port."):
        device_update(key, value, device_id)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}],
    ],
    indirect=True,
)
def test_devupdate_serial_exception_handling(mock_serial_fixture):
    """
    Test exception handling when serial port cannot be opened.
    Might be too obvious so it might be better to re-think this test.
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture

    mock_serial.side_effect = serial.SerialException("Serial port error")

    key = "LED"
    value = 50
    device_id = 1
    port = "COM3"

    with pytest.raises(serial.SerialException):
        device_update(key, value, device_id, port)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [
        [{"vid": 0x0413, "pid": 0x6111, "device": "COM2"}],
    ],
    indirect=True,
)
def test_specified_port_not_ftdi_device(mock_serial_fixture):
    """
    Test with a specified port not corresponding to an FTDI device.
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture

    key = "GAIN"
    value = 10
    device_id = 1

    with pytest.raises(ValueError, match="No FTDI devices found."):
        device_update(key, value, device_id)


def test_crc12_matches_firmware():
    """Values from the firmware's irCommandCRC12 (MS_tx_packet.c)"""
    assert crc12([0x20 | 5, 10, 0x11, 0x01, 42]) == 0x00E
    assert crc12([0x20, 0, 50, 0, 7]) == 0x29A


def test_encode_v2():
    frame = encode_v2(device_id=0, key=UpdateKey.LED.value, value=50, seq=7)
    assert frame == bytes(
        [0x20, 0xC0, 0x40 | 50, 0x80, 0xC0 | 7, 0xC0 | (0x29A & 0x3F), 0xC0 | (0x29A >> 6), 0xFF]
    )


def test_encode_v2_never_sends_reset_byte_as_sequence():
    """Sequence 63 would put 0xFF right after MSB, where v1 firmware applies a command"""
    for seq in range(63):
        assert encode_v2(device_id=0, key=UpdateKey.LED.value, value=50, seq=seq)[4] != 0xFF
    with pytest.raises(ValueError):
        encode_v2(device_id=0, key=UpdateKey.LED.value, value=50, seq=63)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [[{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}]],
    indirect=True,
)
def test_devupdate_v2_sequence_below_63(mock_serial_fixture):
    """The sequence is drawn from 0-62"""
    with patch("mio.device_update.secrets.randbelow", return_value=62) as randbelow:
        result = device_update(key="LED", value=50, device_id=0, port="COM3", protocol="v2")
    randbelow.assert_called_once_with(63)
    assert result["seq"] == 62


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [[{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}]],
    indirect=True,
)
@pytest.mark.parametrize("first_answer", ["BAD_CRC", None])
def test_devupdate_v2_resends_until_acknowledged(mock_serial_fixture, tmp_path, first_answer):
    """
    v2 with an ack file: a NAK or no answer makes it resend the same frame, an OK ends it
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture
    ack = tmp_path / "rec.packets.jsonl"
    ack.write_text('{"message_id": 240, "data_bytes": 1, "data": "00"}\n')
    frames = []

    def write(data: bytes) -> None:
        if len(data) > 1:  # the frame (the wake byte is 1 byte)
            frames.append(data)
            seq = data[4] & 0x3F
            if len(frames) == 1 and first_answer is not None:
                answer = ack_record(seq, first_answer)
            elif len(frames) == 1:
                return
            else:
                answer = ack_record(seq, "OK")
            with open(ack, "a") as f:
                f.write(json.dumps(answer) + "\n")

    mock_serial_instance.write.side_effect = write
    with (
        patch("mio.device_update.ACK_TIMEOUT_SECONDS", 0.2),
        patch("mio.device_update.NAK_GRACE_SECONDS", 0.05),
    ):
        result = device_update("LED", 50, 0, "COM3", protocol="v2", ack=ack)

    assert result["status"] == "OK"
    assert result["attempts"] == 2
    assert result["answers"] == [first_answer, "OK"]
    assert frames[0] == frames[1]


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [[{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}]],
    indirect=True,
)
def test_devupdate_v2_ok_wins_over_earlier_nak(mock_serial_fixture, tmp_path):
    """
    A NAK that comes out together with (or shortly before) the OK for our sequence does not cause a
    resend: the device sends queued answers in the same idle time of its stream, so the NAK of an
    earlier attempt and the OK of a later one can arrive together
    """
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture
    ack = tmp_path / "rec.packets.jsonl"
    ack.write_text("")
    frames = []

    def write(data: bytes) -> None:
        if len(data) > 1:
            frames.append(data)
            seq = data[4] & 0x3F
            with open(ack, "a") as f:
                f.write(json.dumps(ack_record((seq + 2) % 64, "BAD_CRC")) + "\n")
                f.write(json.dumps(ack_record(seq, "OK")) + "\n")

    mock_serial_instance.write.side_effect = write
    result = device_update("LED", 50, 0, "COM3", protocol="v2", ack=ack)

    assert result["status"] == "OK"
    assert result["attempts"] == 1
    assert len(frames) == 1


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [[{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}]],
    indirect=True,
)
def test_query_value_range(mock_serial_fixture):
    """QUERY values are kind | tag << 4, 12 bits"""
    DevUpdateCommand(device_id=0, port="COM3", key="QUERY", value=4095)
    with pytest.raises(ValidationError):
        DevUpdateCommand(device_id=0, port="COM3", key="QUERY", value=4096)


@pytest.mark.parametrize(
    "mock_serial_fixture",
    [[{"vid": 0x0403, "pid": 0x6001, "device": "COM3"}]],
    indirect=True,
)
def test_devupdate_defaults_to_v2(mock_serial_fixture):
    """Without a protocol: the wake byte, then one v2 frame"""
    mock_serial, mock_comports, mock_serial_instance = mock_serial_fixture
    with patch("mio.device_update.time.sleep"):
        result = device_update("LED", 50, 0, "COM3")
    writes = [c.args[0] for c in mock_serial_instance.write.call_args_list]
    assert writes[0] == b"\xff"
    assert writes[1][0] & UpdateCommandDefinitions.id_v2_flag
    assert result["attempts"] == 1 and result["status"] is None


def test_decode_ack():
    """CMD_ACK records are decoded, other packets are not"""
    assert decode_ack(ack_record(42, "DUPLICATE")) == {
        "seq": 42,
        "status": "DUPLICATE",
        "target": 10,
        "value": 0x51,
        "crc_received": 0x00E,
        "crc_computed": 0x00E,
    }
    assert decode_ack({"message_id": 240, "data_bytes": 1, "data": "00"}) is None
