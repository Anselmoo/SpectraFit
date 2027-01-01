"""The MCP door: a thin adapter over library types.

FastMCP reads its own settings, the transport among them, from a ``.env`` file of the folder the
server is started in. No setting may come from a file that nobody named, so this
package points FastMCP at an empty file before it is imported; a file the user names in
``FASTMCP_ENV_FILE`` is still read, and so is every ``FASTMCP_*`` variable.
"""

import os

os.environ.setdefault("FASTMCP_ENV_FILE", os.devnull)

from spectrafit.mcp._adapter import build_server, serve

__all__ = ["build_server", "serve"]
