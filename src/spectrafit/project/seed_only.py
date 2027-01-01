"""Signals that may seed a fit but never be fitted.

A step whose `Step.intent` is ``seed_only`` makes signals that `Fit` refuses, and so is every
signal derived from one. Two guards hold the line. The static one: `SeedOnlyId` is not a
string, so a type checker rejects it wherever a fit takes its source (a `ContentHash`). The
runtime one, for an id that arrives as plain text through the CLI, the MCP server or a replayed
recipe: `seed_only_origin` reads the lineage and `SeedOnlyInputError` refuses it. No stored
document changes: the intent is read from the registered step of each stored operation.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.project.hashing import ContentHash
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps import FetchDocument, intent_of_kind


class SeedOnlyInputError(SpectraFitError, ValueError):
    """A signal prepared for seeding only was given to a fit."""


class SeedOnlyId(BaseModel):
    """The content id of a signal a `seed_only` step prepared.

    Deliberately not a string: every fit door takes its input as a `ContentHash` (a string), so
    a type checker rejects this id wherever a fit input is expected. Read the id
    for seeding as ``.content_id``.

    Attributes:
        content_id (ContentHash): The id the seed-only signal is stored under.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash

    @classmethod
    def of(cls, content_id: ContentHash, signal: PreparedSignal) -> Self:
        """Wrap the id of a signal whose step has the intent `seed_only`.

        Args:
            content_id (ContentHash): The id the signal is stored under.
            signal (PreparedSignal): The signal.

        Returns:
            Self: The typed id.

        Raises:
            SeedOnlyInputError: The step that made the signal does not have the intent
                `seed_only`, so its id is a fit input.
        """
        kind = signal.operation.name
        if intent_of_kind(kind) != "seed_only":
            problem = f"{kind} does not make a seed-only signal, so its id is a fit input"
            raise SeedOnlyInputError(problem, "use the content id as it is")
        return cls(content_id=content_id)


def seed_only_origin(signal: RawSignal | PreparedSignal, fetch: FetchDocument) -> str | None:
    """Find the first step in a signal's lineage whose intent is `seed_only`.

    A signal is seed-only when it, or any signal it was derived from, was made by a
    `seed_only` step. A parent that is not a signal ends its branch of the walk.

    Args:
        signal (RawSignal | PreparedSignal): The signal to check.
        fetch (FetchDocument): Reads a parent by content id.

    Returns:
        str | None: The kind of the `seed_only` step nearest to the signal, or None if the
            lineage has none.
    """
    pending: list[RawSignal | PreparedSignal] = [signal]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, PreparedSignal):
            continue
        kind = current.operation.name
        if intent_of_kind(kind) == "seed_only":
            return kind
        for parent in current.parents:
            if parent not in seen:
                seen.add(parent)
                document = fetch(parent)
                if isinstance(document, RawSignal | PreparedSignal):
                    pending.append(document)
    return None
