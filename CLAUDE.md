# SpectraFit 2: rules for coding agents and contributors

A rewrite of SpectraFit on top of `spectrafit-core`, without compatibility with version 1. The
library holds the logic; the command line, the notebook and the MCP server are doors without logic
of their own, generated from the steps.

## Commands

`uv sync --locked`, `npm ci --ignore-scripts`, then once `uv run poe hooks`. `uv run poe lint` runs
the checks, `uv run pytest <files>` the tests of your change. The tasks stand in
`[tool.poe.tasks]`.

## Rules

- English only, in files, commits and code.
- **Explicit types only.** No `dict[str, Any]`, no bare `Any`, no untyped `**kwargs` passed
  through. Pydantic `BaseModel`, `Literal` and enums; no dataclass of any kind, neither stdlib
  `dataclasses` nor `pydantic.dataclasses`. The lint enforces it.
- **Library code never prints.** No `print()` outside the command-line adapter; diagnostics go
  through `logging`, silent by default, or come back as typed results and warnings.
- **Numbers need an independent check.** Compare a numerical method with an open-source reference
  and name its version and licence. Never change a tolerance, a threshold or a stored number to make
  a test pass.
- **Warn, never change silently.** A result that may mislead carries a warning that says why.
- A drop in coverage is answered with tests of behaviour for the new lines, never with a lower
  limit, an exclusion or a weaker assertion.
- Files that a tool generates say so in their first lines. Change the source and run the tool.
- A new test turns red when the fault it guards against is put in.
- No log, session record or local setting is committed.
