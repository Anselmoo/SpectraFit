"""The prepare unit: PrepSteps that turn a stored signal into a prepared one.

Every preparation a fit can depend on is a PrepStep. A PrepStep names its input by
content hash and applies a pure transform; steps of this unit declare `unit = "prepare"` and get
the MCP prefix `prep_`.
"""

#: The prepare unit exports no name at package level: its steps live in submodules and are
#: reached through the step registry. Declared explicitly so the public API is what this list
#: says.
__all__: list[str] = []
