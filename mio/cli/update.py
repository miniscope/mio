"""
CLI for updating device over IR or UART.
"""

import json
from pathlib import Path

import click

from mio.cli.common import ConfigIDOrPath
from mio.device_update import device_update
from mio.models.devupdate import DeviceCommand
from mio.models.update import UpdateBatch


@click.command()
@click.option(
    "-p",
    "--port",
    required=False,
    help="Serial port to connect to. Needed if multiple FTDI devices are connected.",
)
@click.option(
    "-i",
    "--device_id",
    required=False,
    default=0,
    type=int,
    help="ID of the device to update. 0 (default) will update all devices.",
)
@click.option(
    "-k",
    "--key",
    required=False,
    type=click.Choice(["LED", "GAIN", "ROI_X", "ROI_Y", "SUBSAMPLE", "QUERY"]),
    help="key to update. QUERY: value = kind (0 info, 1 status, 2 config) + 16 * tag.",
)
@click.option(
    "-v",
    "--value",
    required=False,
    type=int,
    help="Value to set. Must be used with --key and cannot be used with --restart.",
)
@click.option(
    "-b",
    "--batch",
    required=False,
    type=ConfigIDOrPath(),
    help=("Batch config (ID or YAML path). " "Provide a list of device entries."),
)
@click.option(
    "--protocol",
    type=click.Choice(["v1", "v2"]),
    default="v2",
    help="IR command protocol. v2 (default): sequence number, CRC and answer; v1: old firmware.",
)
@click.option(
    "--ack",
    type=click.Path(path_type=Path),
    required=False,
    help="v2: packets.jsonl of the running capture; resend until the device acknowledges.",
)
@click.option("--retries", type=int, default=3, help="With --ack: resends after a NAK or timeout.")
def update(
    port: str,
    key: str,
    value: int,
    device_id: int,
    batch: str,
    protocol: str,
    ack: Path | None,
    retries: int,
) -> None:
    """
    Update device configuration.
    """
    # Check mutual exclusivity
    if (key and value is None) or (value and not key):
        raise click.UsageError("Both --key and --value are required if one is specified.")

    if batch and (key or value):
        raise click.UsageError("Options --key/--value and --batch are mutually exclusive.")
    if key and value is not None:
        result = device_update(
            port=port,
            key=key,
            value=value,
            device_id=device_id,
            protocol=protocol,
            ack=ack,
            retries=retries,
        )
        if result is not None:
            click.echo(json.dumps(result))
            if ack is not None and result["status"] not in ("OK", "DUPLICATE"):
                raise click.ClickException(f"not acknowledged: {result['status'] or 'no answer'}")
    elif batch:
        batch_cfg = UpdateBatch.from_any(batch)
        for entry_port, entry_dev_id, k, v in batch_cfg.iter_updates(port):
            device_update(
                port=entry_port, key=k, value=v, device_id=entry_dev_id, protocol=protocol
            )
    else:
        raise click.UsageError("Either --key with --value or --restart must be specified.")


@click.command()
@click.option(
    "-p",
    "--port",
    required=False,
    help="Serial port to connect to. Needed if multiple FTDI devices are connected.",
)
@click.option(
    "-i",
    "--device_id",
    required=False,
    default=0,
    type=int,
    help="[EXPERIMENTAL FEATURE] ID of the device to update. 0 (default) will update all devices.",
)
@click.option(
    "--reboot",
    is_flag=True,
    type=bool,
    help="Restart the device.",
)
def device(port: str, device_id: int, reboot: bool) -> None:
    """
    Send device commands (e.g., reboot)
    """

    # Check mutual exclusivity
    if reboot:
        device_update(
            port=port, key="DEVICE", value=DeviceCommand.REBOOT.value, device_id=device_id
        )
    else:
        raise click.UsageError("Only --reboot is currently implemented.")
