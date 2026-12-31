"""Plain models of the MCP door; no framework imports."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

type Era = Literal["legacy", "modern"]


class HostInfo(BaseModel):
    """What the server knows about the connection and its own build.

    Attributes:
        protocol_version (str): MCP protocol version negotiated for this connection.
        era (Era): `modern` for versions without a server-to-client back-channel
            (2026-07-28 onwards), `legacy` for the initialize-handshake era.
        client_name (str | None): Name the client reported, when it reported one.
        client_version (str | None): Version the client reported, when it reported one.
        spectrafit_version (str): Installed SpectraFit version.
        fastmcp_version (str): Installed FastMCP version.
        core_version (str): Installed spectrafit-core version.
        cores (int | None): Logical CPUs this process may use; None when the system cannot
            tell (`os.process_cpu_count`).
        core_build_sha (str | None): Commit the spectrafit-core build came from; None while
            spectrafit-core does not expose it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol_version: str
    era: Era
    client_name: str | None
    client_version: str | None
    spectrafit_version: str
    fastmcp_version: str
    core_version: str
    cores: int | None
    core_build_sha: str | None


class HiddenToolStatus(BaseModel):
    """One hidden tool in the tool status.

    Attributes:
        tool (str): The tool name it would have.
        extra (str): The optional extra that is missing.
        next_step (str): How to make it appear.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str
    extra: str
    next_step: str


class HiddenPromptStatus(BaseModel):
    """One hidden prompt in the tool status.

    Attributes:
        prompt (str): The prompt name.
        missing_tools (tuple[str, ...]): The tools it needs that the server does not list.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str
    missing_tools: tuple[str, ...]


class ToolStatus(BaseModel):
    """What the server hides and why.

    Attributes:
        listed_tools (int): How many tools the server lists.
        missing_extras (tuple[str, ...]): Extras whose absence hides at least one tool, sorted.
        hidden_tools (tuple[HiddenToolStatus, ...]): Each hidden tool with its extra.
        hidden_prompts (tuple[HiddenPromptStatus, ...]): Each prompt not listed, with the tools
            it lacks.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    listed_tools: int
    missing_extras: tuple[str, ...]
    hidden_tools: tuple[HiddenToolStatus, ...]
    hidden_prompts: tuple[HiddenPromptStatus, ...] = ()
