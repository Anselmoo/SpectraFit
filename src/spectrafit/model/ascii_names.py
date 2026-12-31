"""ASCII guard for expression strings and the ASCII name table.

Expression strings accept ASCII only. A non-ASCII character is rejected, never silently
normalised; the error names the character, its code point and column, and suggests the
ASCII replacement so a person or an agent can fix the expression directly.

The message points from the rejected character to its replacement with an arrow: "→" where the
target encoding can show it, "->" where it cannot. `arrow` is the one place that picks
it; the default target is UTF-8, which the MCP door, JSON and notebooks use, and `for_stream`
fits a finished message to a narrower stream.
"""

import unicodedata
from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import AfterValidator, BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError, terminal_line

type Kind = Literal["greek", "operator", "unsupported"]


class AsciiNameEntry(BaseModel):
    """One row of the ASCII name table.

    Attributes:
        characters (str): The non-ASCII character, or short character sequence, in the input.
        kind (Kind): Whether the row is a Greek letter, an operator or an unsupported symbol.
        replacement (str | None): ASCII text to use instead, or None when the symbol has no
            meaning in the expression language.
        explanation (str): One English sentence for the person or agent fixing the input.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    characters: str
    kind: Kind
    replacement: str | None
    explanation: str


class AsciiViolation(BaseModel):
    """One non-ASCII spot in an expression string.

    Attributes:
        characters (str): The offending character or sequence.
        character (str): Same as `characters`; the singular spelling used in messages.
        code_point (str): Unicode code point(s), for example `U+2212`.
        unicode_name (str): Unicode name of the first character, or an empty string.
        column (int): 1-based column of the first character in the expression.
        replacement (str | None): Suggested ASCII text, or None when none exists.
        message (str): One-line English description including the suggested fix.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    characters: str
    character: str
    code_point: str
    unicode_name: str
    column: int
    replacement: str | None
    message: str


_LISTED: Final = 20
"""Most violations one message spells out; the rest is counted."""


class NonAsciiExpressionError(SpectraFitError, ValueError):
    """An expression contains characters outside plain ASCII.

    Attributes:
        violations (tuple[AsciiViolation, ...]): Every offending spot, in input order.
    """

    own_lines: ClassVar[bool] = True

    def __init__(self, violations: tuple[AsciiViolation, ...]) -> None:
        """Build the English problem, one line for each of the first violations, and the next step.

        Args:
            violations (tuple[AsciiViolation, ...]): The offending spots; not empty.
        """
        self.violations: tuple[AsciiViolation, ...] = violations
        lines = [
            "The expression contains characters outside plain ASCII",
            *(f"- {terminal_line(violation.message)}" for violation in violations[:_LISTED]),
        ]
        if len(violations) > _LISTED:
            lines.append(f"- and {len(violations) - _LISTED} more")
        super().__init__("\n".join(lines), "resubmit it in plain ASCII")

    @override
    def __reduce__(
        self,
    ) -> tuple[type[Self], tuple[tuple[AsciiViolation, ...]]]:
        """Pickle by the violations, the only constructor argument.

        Returns:
            tuple[type[Self], tuple[tuple[AsciiViolation, ...]]]: The
                class and its arguments.
        """
        return type(self), (self.violations,)


def _greek(characters: str, name: str) -> AsciiNameEntry:
    return AsciiNameEntry(
        characters=characters,
        kind="greek",
        replacement=name,
        explanation=f"Write the Greek letter as the ASCII name '{name}'.",
    )


def _operator(characters: str, replacement: str, explanation: str) -> AsciiNameEntry:
    return AsciiNameEntry(
        characters=characters, kind="operator", replacement=replacement, explanation=explanation
    )


def _unsupported(characters: str, explanation: str) -> AsciiNameEntry:
    return AsciiNameEntry(
        characters=characters, kind="unsupported", replacement=None, explanation=explanation
    )


_PLUS_MINUS = (
    "PLUS-MINUS SIGN is not supported: it has no meaning in an expression; "
    "write the two cases as separate expressions."
)
_NOT_EQUAL = (
    "NOT EQUAL TO is not supported: comparisons exist only inside where(...), as >, >=, < or <=."
)
"""The parser refuses ``!=``, so the row names no ASCII spelling."""
_INFINITY = "INFINITY is not supported: constants are finite, and 'inf' is refused."
"""The parser refuses ``inf``, so the row names no ASCII spelling."""
_SUMMATION = (
    "N-ARY SUMMATION is not supported: expressions have no sum operator; "
    "write the terms out or use a model component."
)


def _build_table() -> tuple[AsciiNameEntry, ...]:
    greek: tuple[tuple[str, str], ...] = (
        ("α", "alpha"),
        ("β", "beta"),
        ("γ", "gamma"),
        ("Γ", "Gamma"),
        ("δ", "delta"),
        ("Δ", "Delta"),
        ("ε", "epsilon"),
        ("η", "eta"),
        ("θ", "theta"),
        ("κ", "kappa"),
        # lambda is a Python keyword and must work in the Python door too, hence the underscore.
        ("λ", "lambda_"),
        ("μ", "mu"),
        ("µ", "mu"),  # MICRO SIGN looks like mu
        ("ν", "nu"),
        ("π", "pi"),
        ("ρ", "rho"),
        ("σ", "sigma"),
        ("τ", "tau"),
        ("φ", "phi"),
        ("χ", "chi"),
        ("ω", "omega"),
        ("Ω", "Omega"),
    )
    operators: tuple[tuple[str, str, str], ...] = (
        ("×", "*", "Write multiplication as '*'."),
        ("·", "*", "Write multiplication as '*'."),
        ("⋅", "*", "Write multiplication as '*'."),
        ("÷", "/", "Write division as '/'."),
        ("−", "-", "Write minus as the ASCII hyphen '-'."),
        ("–", "-", "Write minus as the ASCII hyphen '-'."),
        ("√", "sqrt(x)", "Write the square root as 'sqrt(x)'."),
        # '^' is not exponentiation: power is spelled '**' only.
        ("²", "**2", "Write the power as '**2', for example 'x**2'."),
        ("³", "**3", "Write the power as '**3', for example 'x**3'."),
        ("⁻¹", "**(-1)", "Write the inverse as '**(-1)', for example 'x**(-1)'."),
        ("≤", "<=", "Write less-or-equal as '<='."),
        ("≥", ">=", "Write greater-or-equal as '>='."),
        (" ", " ", "Use a normal space instead of a non-breaking space."),
    )
    unsupported: tuple[tuple[str, str], ...] = (
        ("±", _PLUS_MINUS),
        ("∑", _SUMMATION),
        ("∫", "INTEGRAL is not supported: expressions have no integral operator."),
        ("≠", _NOT_EQUAL),
        ("∞", _INFINITY),
    )
    return (
        *(_greek(characters, name) for characters, name in greek),
        *(_operator(*row) for row in operators),
        *(_unsupported(characters, text) for characters, text in unsupported),
    )


NAME_TABLE: tuple[AsciiNameEntry, ...] = _build_table()
"""Every non-ASCII character or sequence with a known ASCII spelling or an explanation."""

_BY_CHARACTERS: dict[str, AsciiNameEntry] = {entry.characters: entry for entry in NAME_TABLE}
_LONGEST: int = max(len(entry.characters) for entry in NAME_TABLE)


_NOT_SUPPORTED = "not supported"


def _table_row(entry: AsciiNameEntry) -> str:
    """Write one row of the name table as Markdown.

    Args:
        entry (AsciiNameEntry): The table row.

    Returns:
        str: ``| U+03BC | `μ` | greek | `mu` | ... |``; the replacement is ``not supported``
            when the entry has none, and a single space replacement is kept inside its
            backticks so that the row reads back exactly.
    """
    code_point = " ".join(f"U+{ord(char):04X}" for char in entry.characters)
    replacement = _NOT_SUPPORTED if entry.replacement is None else f"`{entry.replacement}`"
    cells = (code_point, f"`{entry.characters}`", entry.kind, replacement, entry.explanation)
    return "| " + " | ".join(cells) + " |"


def name_table_markdown(table: tuple[AsciiNameEntry, ...] = NAME_TABLE) -> str:
    """Write the ASCII name table as a Markdown table.

    The expression docs embed this text between two markers and a test keeps the two equal,
    so the docs and the MCP resource come from one source.

    Args:
        table (tuple[AsciiNameEntry, ...]): The rows to write; defaults to `NAME_TABLE`.

    Returns:
        str: A header row, the separator row and one row per entry with the columns
            ``Code point | Character | Kind | ASCII | Explanation``; one line per row,
            without a trailing newline.
    """
    header = "| Code point | Character | Kind | ASCII | Explanation |"
    separator = "|---|---|---|---|---|"
    return "\n".join([header, separator, *(_table_row(entry) for entry in table)])


ARROW_UNICODE: Final = "\u2192"
"""RIGHTWARDS ARROW, the arrow of the message for a character outside ASCII."""

ARROW_ASCII: Final = "->"
"""The arrow for a target that cannot encode `ARROW_UNICODE`; a ligature font draws it as one."""

DEFAULT_ENCODING: Final = "utf-8"
"""Target encoding of a message when the caller names none: MCP, JSON and notebooks are UTF-8."""


def arrow(encoding: str) -> str:
    """Return the arrow a message shows in the target encoding.

    Args:
        encoding (str): Name of the encoding the message is written in, e.g. ``"utf-8"`` or a
            stream's ``encoding``.

    Returns:
        str: `ARROW_UNICODE` if the encoding can encode it, else `ARROW_ASCII`; an unknown
            encoding name gives `ARROW_ASCII`.

    Examples:
        >>> arrow("utf-8"), arrow("ascii"), arrow("cp1252")
        ('→', '->', '->')
    """
    try:
        ARROW_UNICODE.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return ARROW_ASCII
    return ARROW_UNICODE


def for_stream(text: str, encoding: str) -> str:
    """Return a message with its arrow fitted to the encoding a door writes it in.

    `AsciiExpression` validates with the default UTF-8 target, so a rejection always carries
    `ARROW_UNICODE`. A door that writes to a narrower stream (a console in ``cp1252`` or
    ``ascii``) passes the message, such as ``error.errors()[0]["msg"]`` of a validation error
    (``str(error)`` also echoes the rejected input), through this function first; every other
    character is left as it is.

    Args:
        text (str): The message, possibly with `ARROW_UNICODE`.
        encoding (str): Name of the encoding of the target stream.

    Returns:
        str: ``text`` unchanged when the encoding can show the arrow, else with each
            `ARROW_UNICODE` replaced by `ARROW_ASCII`.

    Examples:
        >>> for_stream("x \u2192 use 'mu'", "ascii")
        "x -> use 'mu'"
    """
    return text.replace(ARROW_UNICODE, arrow(encoding))


def _violation(
    characters: str, column: int, entry: AsciiNameEntry | None, encoding: str
) -> AsciiViolation:
    """Describe one non-ASCII spot.

    Args:
        characters (str): The offending character or table sequence.
        column (int): 1-based column of its first character.
        entry (AsciiNameEntry | None): Its table row, or None when the table has none.
        encoding (str): Target encoding of the message (see `arrow`).

    Returns:
        AsciiViolation: The spot with its message.
    """
    code_point = " ".join(f"U+{ord(char):04X}" for char in characters)
    name = unicodedata.name(characters[0], "")
    label = f"{code_point} {name}".strip()
    where = f"{label} at column {column}"
    if entry is None:
        message = f"{where}: no ASCII replacement is known; rewrite the expression in plain ASCII."
        replacement = None
    elif entry.replacement is None:
        message = f"{where}: {entry.explanation}"
        replacement = None
    else:
        replacement = entry.replacement
        message = f"{where} {arrow(encoding)} use '{replacement}'. {entry.explanation}"
    return AsciiViolation(
        characters=characters,
        character=characters,
        code_point=code_point,
        unicode_name=name,
        column=column,
        replacement=replacement,
        message=message,
    )


def _longest_match(expression: str, index: int) -> tuple[str, AsciiNameEntry | None]:
    """Return the longest table sequence starting at an index, or the single character there.

    Args:
        expression (str): The expression text.
        index (int): 0-based index of a non-ASCII character.

    Returns:
        tuple[str, AsciiNameEntry | None]: The characters and their table row, if any.
    """
    for length in range(min(_LONGEST, len(expression) - index), 1, -1):
        chunk = expression[index : index + length]
        if chunk in _BY_CHARACTERS:
            return chunk, _BY_CHARACTERS[chunk]
    single = expression[index]
    return single, _BY_CHARACTERS.get(single)


def find_violations(
    expression: str, *, encoding: str = DEFAULT_ENCODING
) -> tuple[AsciiViolation, ...]:
    """Find every non-ASCII spot in an expression string.

    Args:
        expression (str): The expression text to check.
        encoding (str): Target encoding of the messages; it picks the arrow.

    Returns:
        tuple[AsciiViolation, ...]: One entry per offending character or table sequence, in
            input order; empty when the expression is plain ASCII.
    """
    found: list[AsciiViolation] = []
    index = 0
    while index < len(expression):
        if expression[index].isascii():
            index += 1
            continue
        chunk, entry = _longest_match(expression, index)
        found.append(_violation(chunk, index + 1, entry, encoding))
        index += len(chunk)
    return tuple(found)


def require_ascii(expression: str, *, encoding: str = DEFAULT_ENCODING) -> str:
    """Return the expression unchanged if it is plain ASCII.

    Args:
        expression (str): The expression text to check.
        encoding (str): Target encoding of the error message; a door that writes to a
            narrower stream passes that stream's encoding.

    Returns:
        str: The same text.

    Raises:
        NonAsciiExpressionError: The text holds non-ASCII characters.
    """
    violations = find_violations(expression, encoding=encoding)
    if violations:
        raise NonAsciiExpressionError(violations)
    return expression


type AsciiExpression = Annotated[str, AfterValidator(require_ascii)]
"""An expression string that Pydantic rejects when it holds non-ASCII characters.

Its messages target UTF-8; a door writing to a narrower stream fits them with `for_stream`.
"""
