"""Measurement conditions with an optional uncertainty, in typed metadata.

Temperature, potential, time and the like are not free text: a condition has a name, a value,
an optional standard uncertainty and a unit, so a report or an export can carry it with its sigma
instead of formatting it into a string. A condition known at read time, such as a logbook
temperature with its sigma, joins the raw signal through `spectrafit.project.tiers.with_conditions`
before it is stored, so it is hashed with the signal.
"""

import unicodedata
from collections.abc import Iterable
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectrafit.errors import shorten

ELASTIC_LINE: Final = "elastic_line"
"""Name of the `Condition` that holds the zero of a loss axis on the axis it was measured on."""

FORBIDDEN_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
"""Unicode categories of the characters that no name, unit or path segment may hold."""


class Condition(BaseModel):
    """One measurement condition.

    Attributes:
        name (str): What was set or measured, e.g. ``"temperature"``; unique within a document.
        value (float): The value; finite.
        sigma (float | None): Standard uncertainty, not negative; None if none is known.
        unit (str): Unit of value and sigma, e.g. ``"K"``.

    Examples:
        >>> Condition(name="temperature", value=295.0, sigma=0.5, unit="K").sigma
        0.5
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    name: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    unit: str

    @field_validator("value", "sigma")
    @classmethod
    def _positive_zero(cls, number: float | None) -> float | None:
        """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

        Args:
            number (float | None): The value or sigma as validated.

        Returns:
            float | None: The same number, with a negative zero made positive.
        """
        return None if number is None else number + 0.0


def require_unique_names(conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
    """Require that no two conditions share a name.

    Args:
        conditions (tuple[Condition, ...]): The conditions of one document.

    Returns:
        tuple[Condition, ...]: The same conditions.

    Raises:
        ValueError: If a name occurs twice.
    """
    names = [condition.name for condition in conditions]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        message = f"duplicate condition names: {duplicates}"
        raise ValueError(message)
    return conditions


def one_clean_line(text: str) -> bool:
    """Tell whether a text is one line without outer white space or control characters.

    Args:
        text (str): A name or a unit.

    Returns:
        bool: True if the text equals its stripped form and holds no character of the
            forbidden categories (control, format, surrogate, private use, unassigned, line
            and paragraph separators); the empty text is clean.
    """
    return text == text.strip() and not any(
        unicodedata.category(character) in FORBIDDEN_CATEGORIES for character in text
    )


def folded_name(name: str) -> str:
    """Return the identity of a condition name: NFKC, then case folded.

    Args:
        name (str): A condition name.

    Returns:
        str: The folded name; two names with the same folded name are the same condition.
    """
    return unicodedata.normalize("NFKC", name).casefold()


def name_clash(names: Iterable[str]) -> tuple[str, str] | None:
    """Find two names that count as the same one, and say so to the user.

    Args:
        names (Iterable[str]): The names of one document, in its order.

    Returns:
        tuple[str, str] | None: The problem, which gives the earlier name first, and the next
            step; None if all `folded_name` differ.
    """
    seen: dict[str, str] = {}
    for name in names:
        key = folded_name(name)
        if key in seen:
            problem = (
                "different names are needed, and upper and lower case do not count: "
                f"{shorten(seen[key])} and {shorten(name)} are the same"
            )
            return problem, "give each a full name of its own, such as temperature and time"
        seen[key] = name
    return None
