"""The fresh replay process of code whose signal types have a migration chain.

The project registry holds no chain before 2.1.0b1. `chain_lookup` gives the raw and the
prepared signal one that writes down each call, so a test sees in which process a stored document
was migrated. Run as a script, this file is `spectrafit.project._replay` with those chains.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue

from spectrafit.project.replay import main
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.schema import Document, MigrationChain, MigrationStep, Registry

SCRIPT: Final = Path(__file__)
"""This file, for a test that starts it as the replay process."""


def _chain(model: type[Document], calls: Path) -> MigrationChain:
    """Make the chain that takes the first version of a type's MODEL to its version unchanged.

    Args:
        model (type[Document]): The type; its version must not be the first of its MODEL.
        calls (Path): File that gets one line, process id and document type, per call.

    Returns:
        MigrationChain: The chain; it starts at the first version of the MODEL.
    """
    code = model.SCHEMA_VERSION
    start = code.model_copy(update={"revision": 0, "addition": 0})

    def migrate(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        with calls.open("a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {model.DOC_TYPE}\n")
        return body

    return MigrationChain(
        start=start, steps=(MigrationStep(source=start, target=code, migrate=migrate),)
    )


def chain_lookup(calls: Path) -> Callable[[Registry, str], MigrationChain | None]:
    """Make a `Registry.migration_chain` that knows the two chains.

    Args:
        calls (Path): File that gets one line per migration call.

    Returns:
        Callable[[Registry, str], MigrationChain | None]: The method to put in its place.
    """
    chains = {model.DOC_TYPE: _chain(model, calls) for model in (RawSignal, PreparedSignal)}

    def migration_chain(_registry: Registry, doc_type: str) -> MigrationChain | None:
        return chains.get(doc_type)

    return migration_chain


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Registry, "migration_chain", chain_lookup(Path(sys.argv[1])))
        code, out, err = main(sys.stdin.buffer.read())
    sys.stdout.write(out)
    sys.stderr.write(err)
    sys.exit(code)
