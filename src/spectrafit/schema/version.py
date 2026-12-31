"""SchemaVer for stored documents: MODEL-REVISION-ADDITION."""

import contextlib
import re
from functools import total_ordering
from typing import ClassVar, Final, Literal, Self, assert_never, override

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SchemaError, shorten

type ChangeKind = Literal["NONE", "ADDITION", "REVISION", "MODEL"]

CHANGE_ORDER: Final[tuple[ChangeKind, ...]] = ("NONE", "ADDITION", "REVISION", "MODEL")
"""Change kinds from least to most breaking; a higher index is more breaking."""

_PATTERN: Final = re.compile(r"([1-9][0-9]*)-(0|[1-9][0-9]*)-(0|[1-9][0-9]*)")


@total_ordering
class SchemaVer(BaseModel):
    """A schema version in SchemaVer form, ``MODEL-REVISION-ADDITION``.

    MODEL breaks readers of earlier documents, REVISION may break some documents, and
    ADDITION is backward compatible: every previously valid document stays valid.

    Attributes:
        model (int): MODEL number, at least 1; a bump may invalidate any stored document.
        revision (int): REVISION number; a bump may invalidate some stored documents.
        addition (int): ADDITION number; a bump keeps every stored document valid.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid", strict=True)

    model: int = Field(ge=1)
    revision: int = Field(ge=0)
    addition: int = Field(ge=0)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read a version from its ``MODEL-REVISION-ADDITION`` text.

        Args:
            text (str): Three non-negative integers without leading zeros, joined by ``-``.

        Returns:
            Self: The parsed version.

        Raises:
            SchemaError: If ``text`` is not of that form, MODEL is 0, or a component has
                more digits than ``int`` converts.
        """
        match = _PATTERN.fullmatch(text)
        parts: tuple[int, ...] = ()
        if match is not None:
            with contextlib.suppress(ValueError):  # more digits than int() converts
                parts = tuple(int(part) for part in match.groups())
        if not parts:
            problem = (
                f"not a SchemaVer (expected MODEL-REVISION-ADDITION, e.g. 1-0-0): {shorten(text)}"
            )
            next_step = "write three integers without leading zeros, MODEL at least 1"
            raise SchemaError(problem, next_step)
        model, revision, addition = parts
        return cls(model=model, revision=revision, addition=addition)

    @override
    def __str__(self) -> str:
        """Return the ``MODEL-REVISION-ADDITION`` text.

        Returns:
            str: For example ``"1-0-0"``.
        """
        return f"{self.model}-{self.revision}-{self.addition}"

    def _key(self) -> tuple[int, int, int]:
        return (self.model, self.revision, self.addition)

    def __lt__(self, other: object) -> bool:
        """Order versions by MODEL, then REVISION, then ADDITION.

        ``total_ordering`` derives ``<=``, ``>`` and ``>=`` from this and equality.

        Args:
            other (object): The version to compare with.

        Returns:
            bool: True if this version is older than ``other``.
        """
        if not isinstance(other, SchemaVer):
            return NotImplemented
        return self._key() < other._key()

    def bump(self, kind: ChangeKind) -> Self:
        """Return the version after a change of the given kind.

        Args:
            kind (ChangeKind): MODEL resets REVISION and ADDITION, REVISION resets
                ADDITION, ADDITION only counts up, NONE changes nothing.

        Returns:
            Self: The new version; ``self`` for NONE.
        """
        match kind:
            case "MODEL":
                return type(self)(model=self.model + 1, revision=0, addition=0)
            case "REVISION":
                return type(self)(model=self.model, revision=self.revision + 1, addition=0)
            case "ADDITION":
                return type(self)(
                    model=self.model, revision=self.revision, addition=self.addition + 1
                )
            case "NONE":
                return self
            case _:
                assert_never(kind)

    def kind_to(self, newer: Self) -> ChangeKind:
        """Name the kind of change from this version to a newer or equal one.

        Args:
            newer (Self): The version reached from this one.

        Returns:
            ChangeKind: The largest component that increased, or NONE if equal.

        Raises:
            ValueError: If ``newer`` is older than this version.
        """
        if newer < self:
            message = f"{newer} is older than {self}"
            raise ValueError(message)
        if newer.model > self.model:
            return "MODEL"
        if newer.revision > self.revision:
            return "REVISION"
        if newer.addition > self.addition:
            return "ADDITION"
        return "NONE"
