"""What a client does with background runs, for the tests."""

import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from pydantic import JsonValue, TypeAdapter
from tests.mcp_long_step import STARTED

type Json = dict[str, JsonValue]

_JSON: Final[TypeAdapter[Json]] = TypeAdapter(Json)

PLANTED: Final = "fit_planted_batch_start"
"""The start tool of `tests.mcp_long_step.LongStep`."""
_PAUSE: Final = 0.02
_TRIES: Final = 3_000
"""With `_PAUSE` a minute, for a process that starts on a loaded machine."""


def planted_command(folder: Path) -> tuple[str, ...]:
    """Give the command of a run whose process knows the planted steps.

    Args:
        folder (Path): The folder of the run.

    Returns:
        tuple[str, ...]: The program and its arguments.
    """
    return (sys.executable, "-m", "tests.mcp_long_step", str(folder))


async def answer(client: Client[FastMCPTransport], tool: str, arguments: Json) -> Json:
    """Call a tool and give its structured content.

    Args:
        client (Client): The client.
        tool (str): The tool.
        arguments (Json): Its arguments.

    Returns:
        Json: The content.
    """
    return _JSON.validate_python((await client.call_tool(tool, arguments)).structured_content)


async def until(holds: Callable[[], bool]) -> None:
    """Wait until a condition holds, a minute at most.

    Args:
        holds (Callable[[], bool]): The condition.

    Raises:
        TimeoutError: It does not hold.
    """
    for _ in range(_TRIES):
        if holds():
            return
        await asyncio.sleep(_PAUSE)
    raise TimeoutError


async def ended(client: Client[FastMCPTransport], run_id: JsonValue, *, minutes: int = 1) -> Json:
    """Ask for a run until it no longer runs, for some minutes at most.

    Args:
        client (Client): The client.
        run_id (JsonValue): The run.
        minutes (int): How long to wait; a run over 1e6 points on a loaded machine needs more.

    Returns:
        Json: The last answer of ``run_status``; a summary for a large output.

    Raises:
        TimeoutError: It still runs.
    """
    for _ in range(minutes * _TRIES):
        found = await answer(client, "run_status", {"run_id": run_id})
        if found.get("state") != "running":
            return found
        await asyncio.sleep(_PAUSE)
    raise TimeoutError


async def started(client: Client[FastMCPTransport], folder: Path, **step: JsonValue) -> JsonValue:
    """Start the planted step and wait until it works.

    Args:
        client (Client): The client.
        folder (Path): The folder of the step.
        **step (JsonValue): Further fields of the step.

    Returns:
        JsonValue: The run id.
    """
    begun = await answer(client, PLANTED, {"step": {"folder": str(folder), **step}})
    assert (begun["state"], begun["tool"], begun["error"]) == ("running", PLANTED, None)
    await until((folder / STARTED).exists)
    return begun["run_id"]


async def is_still(ticks: Path) -> bool:
    """Tell whether nobody writes to a file for half a second.

    Args:
        ticks (Path): The file.

    Returns:
        bool: True when its size stays.
    """
    before = await asyncio.to_thread(ticks.read_bytes)
    await asyncio.sleep(0.5)
    return await asyncio.to_thread(ticks.read_bytes) == before
