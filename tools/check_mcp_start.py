"""Start the MCP server of an installed SpectraFit and ask it for its tools.

Usage:
    PYTHON -I check_mcp_start.py

It runs with the Python of the environment that is checked. It starts the `sf mcp` of that
environment as a client does, over standard input and output, with every unit switched on. A server
that cannot register its tools ends before it answers, so the list proves the start.

Exit code 1: the server did not answer, or a unit has no tool, or a tool has no description of its
arguments.
"""

import asyncio
import os
import shutil
import sys
import sysconfig
from typing import Final

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

UNITS: Final = ("read", "fit", "assess", "show", "report", "project")
SECONDS: Final = 120.0


async def tool_problems(program: str) -> tuple[int, tuple[str, ...]]:
    """List the tools of a server and say what is wrong with them.

    Args:
        program (str): The path of the `sf` program.

    Returns:
        tuple[int, tuple[str, ...]]: The number of tools, and one line per problem.
    """
    # the server gets the environment of this program, and the client adds nothing
    transport = StdioTransport(program, ["mcp", "--units", ",".join(UNITS)], env=dict(os.environ))
    async with Client(transport, timeout=SECONDS, init_timeout=SECONDS) as client:
        tools = await client.list_tools()
    problems = [
        f"the unit {unit} has no tool"
        for unit in UNITS
        if not any(tool.name.startswith(f"{unit}_") for tool in tools)
    ]
    problems += [
        f"{tool.name} does not describe its arguments"
        for tool in tools
        if not tool.input_schema.get("properties")
    ]
    return len(tools), tuple(problems)


def main() -> int:
    """Check the server of the environment this program runs in.

    Returns:
        int: The exit code.
    """
    program = shutil.which("sf", path=sysconfig.get_path("scripts"))
    if program is None:
        print("this environment has no program sf", file=sys.stderr)
        return 1
    count, problems = asyncio.run(tool_problems(program))
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"Python {sys.version.split()[0]}: the server started and has {count} tools")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
