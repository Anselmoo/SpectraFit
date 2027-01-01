"""ASCII guard for expression strings and the table of ASCII replacements."""

import ast
import keyword
import re
from datetime import UTC, datetime

import pytest
from fastmcp import Client
from pydantic import BaseModel, ValidationError

from spectrafit.mcp import build_server
from spectrafit.model import ascii_names
from spectrafit.model.ascii_names import (
    ARROW_ASCII,
    NAME_TABLE,
    AsciiExpression,
    AsciiNameEntry,
    NonAsciiExpressionError,
    arrow,
    find_violations,
    for_stream,
    name_table_markdown,
    require_ascii,
)
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project.annotations import Annotation

SPEC_REPLACEMENTS: list[tuple[str, str]] = [
    ("μ", "mu"),
    ("σ", "sigma"),
    ("Γ", "Gamma"),
    ("π", "pi"),
    ("λ", "lambda_"),
    ("×", "*"),
    ("·", "*"),
    ("÷", "/"),
    ("−", "-"),
    ("√", "sqrt(x)"),
    ("²", "**2"),
    ("⁻¹", "**(-1)"),
    ("≤", "<="),
]


NAMES_URI = "spectrafit://expressions/ascii-names"
TABLE_ROW = re.compile(
    r"^\| (?P<code_point>U\+[0-9A-F]{4}(?: U\+[0-9A-F]{4})*)"
    r" \| `(?P<characters>[^`]+)`"
    r" \| (?P<kind>greek|operator|unsupported)"
    r" \| (?P<replacement>`[^`]+`|not supported)"
    r" \| (?P<explanation>.+) \|$"
)


class _Holder(BaseModel):
    expression: AsciiExpression


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_plain_ascii_passes_unchanged() -> None:
    assert find_violations("a*exp(-(x-mu)^2/(2*sigma^2))") == ()
    assert require_ascii("lambda_ + 1") == "lambda_ + 1"


@pytest.mark.parametrize(("char", "replacement"), SPEC_REPLACEMENTS)
def test_spec_characters_suggest_their_ascii_name(char: str, replacement: str) -> None:
    (violation,) = find_violations(f"a{char}b")
    assert violation.column == 2
    assert violation.replacement == replacement


def test_violation_names_character_code_point_and_column() -> None:
    (violation,) = find_violations("x − 1")
    assert violation.character == "−"
    assert violation.code_point == "U+2212"
    assert violation.column == 3
    assert violation.unicode_name == "MINUS SIGN"


def test_superscript_minus_one_is_one_violation_at_its_first_character() -> None:
    (violation,) = find_violations("x⁻¹")
    assert violation.column == 2
    assert violation.character == "⁻¹"
    assert violation.code_point == "U+207B U+00B9"


@pytest.mark.parametrize("char", ["±", "∑", "∫", "≠", "∞"])
def test_unsupported_symbols_are_named_and_explained(char: str) -> None:
    (violation,) = find_violations(char)
    assert violation.replacement is None
    assert "not supported" in violation.message


def test_unknown_character_has_no_replacement_but_a_message() -> None:
    (violation,) = find_violations("a€b")
    assert violation.replacement is None
    assert violation.unicode_name == "EURO SIGN"
    assert "plain ASCII" in violation.message


def test_error_message_is_english_and_lists_every_violation() -> None:
    with pytest.raises(NonAsciiExpressionError) as caught:
        require_ascii("μ − ±")
    text = str(caught.value)
    assert "resubmit" in text
    assert "plain ASCII" in text
    assert "U+03BC" in text
    assert "column 1" in text
    assert "use 'mu'" in text
    assert "U+2212" in text
    assert "use '-'" in text
    assert "U+00B1" in text
    assert len(caught.value.violations) == 3


def test_annotated_type_rejects_inside_a_pydantic_model() -> None:
    assert _Holder(expression="mu*x").expression == "mu*x"
    with pytest.raises(ValidationError, match=r"U\+03BC"):
        _Holder(expression="μ*x")


def test_table_is_unique_and_ascii_only_in_replacements() -> None:
    characters = [entry.characters for entry in NAME_TABLE]
    assert len(characters) == len(set(characters))
    for entry in NAME_TABLE:
        assert entry.replacement is None or entry.replacement.isascii()
        assert entry.explanation


# The golden table below is written out row by row (all four fields, in order) so that a changed
# character, kind, replacement, explanation or row order fails here. Non-ASCII
# characters are \u escapes with the Unicode name in the trailing comment.
EXPECTED_TABLE: tuple[AsciiNameEntry, ...] = (
    AsciiNameEntry(  # GREEK SMALL LETTER ALPHA
        characters="\u03b1",
        kind="greek",
        replacement="alpha",
        explanation="Write the Greek letter as the ASCII name 'alpha'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER BETA
        characters="\u03b2",
        kind="greek",
        replacement="beta",
        explanation="Write the Greek letter as the ASCII name 'beta'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER GAMMA
        characters="\u03b3",
        kind="greek",
        replacement="gamma",
        explanation="Write the Greek letter as the ASCII name 'gamma'.",
    ),
    AsciiNameEntry(  # GREEK CAPITAL LETTER GAMMA
        characters="\u0393",
        kind="greek",
        replacement="Gamma",
        explanation="Write the Greek letter as the ASCII name 'Gamma'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER DELTA
        characters="\u03b4",
        kind="greek",
        replacement="delta",
        explanation="Write the Greek letter as the ASCII name 'delta'.",
    ),
    AsciiNameEntry(  # GREEK CAPITAL LETTER DELTA
        characters="\u0394",
        kind="greek",
        replacement="Delta",
        explanation="Write the Greek letter as the ASCII name 'Delta'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER EPSILON
        characters="\u03b5",
        kind="greek",
        replacement="epsilon",
        explanation="Write the Greek letter as the ASCII name 'epsilon'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER ETA
        characters="\u03b7",
        kind="greek",
        replacement="eta",
        explanation="Write the Greek letter as the ASCII name 'eta'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER THETA
        characters="\u03b8",
        kind="greek",
        replacement="theta",
        explanation="Write the Greek letter as the ASCII name 'theta'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER KAPPA
        characters="\u03ba",
        kind="greek",
        replacement="kappa",
        explanation="Write the Greek letter as the ASCII name 'kappa'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER LAMDA
        characters="\u03bb",
        kind="greek",
        replacement="lambda_",
        explanation="Write the Greek letter as the ASCII name 'lambda_'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER MU
        characters="\u03bc",
        kind="greek",
        replacement="mu",
        explanation="Write the Greek letter as the ASCII name 'mu'.",
    ),
    AsciiNameEntry(  # MICRO SIGN
        characters="\u00b5",
        kind="greek",
        replacement="mu",
        explanation="Write the Greek letter as the ASCII name 'mu'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER NU
        characters="\u03bd",
        kind="greek",
        replacement="nu",
        explanation="Write the Greek letter as the ASCII name 'nu'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER PI
        characters="\u03c0",
        kind="greek",
        replacement="pi",
        explanation="Write the Greek letter as the ASCII name 'pi'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER RHO
        characters="\u03c1",
        kind="greek",
        replacement="rho",
        explanation="Write the Greek letter as the ASCII name 'rho'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER SIGMA
        characters="\u03c3",
        kind="greek",
        replacement="sigma",
        explanation="Write the Greek letter as the ASCII name 'sigma'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER TAU
        characters="\u03c4",
        kind="greek",
        replacement="tau",
        explanation="Write the Greek letter as the ASCII name 'tau'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER PHI
        characters="\u03c6",
        kind="greek",
        replacement="phi",
        explanation="Write the Greek letter as the ASCII name 'phi'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER CHI
        characters="\u03c7",
        kind="greek",
        replacement="chi",
        explanation="Write the Greek letter as the ASCII name 'chi'.",
    ),
    AsciiNameEntry(  # GREEK SMALL LETTER OMEGA
        characters="\u03c9",
        kind="greek",
        replacement="omega",
        explanation="Write the Greek letter as the ASCII name 'omega'.",
    ),
    AsciiNameEntry(  # GREEK CAPITAL LETTER OMEGA
        characters="\u03a9",
        kind="greek",
        replacement="Omega",
        explanation="Write the Greek letter as the ASCII name 'Omega'.",
    ),
    AsciiNameEntry(  # MULTIPLICATION SIGN
        characters="\u00d7",
        kind="operator",
        replacement="*",
        explanation="Write multiplication as '*'.",
    ),
    AsciiNameEntry(  # MIDDLE DOT
        characters="\u00b7",
        kind="operator",
        replacement="*",
        explanation="Write multiplication as '*'.",
    ),
    AsciiNameEntry(  # DOT OPERATOR
        characters="\u22c5",
        kind="operator",
        replacement="*",
        explanation="Write multiplication as '*'.",
    ),
    AsciiNameEntry(  # DIVISION SIGN
        characters="\u00f7",
        kind="operator",
        replacement="/",
        explanation="Write division as '/'.",
    ),
    AsciiNameEntry(  # MINUS SIGN
        characters="\u2212",
        kind="operator",
        replacement="-",
        explanation="Write minus as the ASCII hyphen '-'.",
    ),
    AsciiNameEntry(  # EN DASH
        characters="\u2013",
        kind="operator",
        replacement="-",
        explanation="Write minus as the ASCII hyphen '-'.",
    ),
    AsciiNameEntry(  # SQUARE ROOT
        characters="\u221a",
        kind="operator",
        replacement="sqrt(x)",
        explanation="Write the square root as 'sqrt(x)'.",
    ),
    AsciiNameEntry(  # SUPERSCRIPT TWO
        characters="\u00b2",
        kind="operator",
        replacement="**2",
        explanation="Write the power as '**2', for example 'x**2'.",
    ),
    AsciiNameEntry(  # SUPERSCRIPT THREE
        characters="\u00b3",
        kind="operator",
        replacement="**3",
        explanation="Write the power as '**3', for example 'x**3'.",
    ),
    AsciiNameEntry(  # SUPERSCRIPT MINUS + SUPERSCRIPT ONE
        characters="\u207b\u00b9",
        kind="operator",
        replacement="**(-1)",
        explanation="Write the inverse as '**(-1)', for example 'x**(-1)'.",
    ),
    AsciiNameEntry(  # LESS-THAN OR EQUAL TO
        characters="\u2264",
        kind="operator",
        replacement="<=",
        explanation="Write less-or-equal as '<='.",
    ),
    AsciiNameEntry(  # GREATER-THAN OR EQUAL TO
        characters="\u2265",
        kind="operator",
        replacement=">=",
        explanation="Write greater-or-equal as '>='.",
    ),
    AsciiNameEntry(  # NO-BREAK SPACE
        characters="\u00a0",
        kind="operator",
        replacement=" ",
        explanation="Use a normal space instead of a non-breaking space.",
    ),
    AsciiNameEntry(  # PLUS-MINUS SIGN
        characters="\u00b1",
        kind="unsupported",
        replacement=None,
        explanation=(
            "PLUS-MINUS SIGN is not supported: it has no meaning in an expression; "
            "write the two cases as separate expressions."
        ),
    ),
    AsciiNameEntry(  # N-ARY SUMMATION
        characters="\u2211",
        kind="unsupported",
        replacement=None,
        explanation=(
            "N-ARY SUMMATION is not supported: expressions have no sum operator; "
            "write the terms out or use a model component."
        ),
    ),
    AsciiNameEntry(  # INTEGRAL
        characters="\u222b",
        kind="unsupported",
        replacement=None,
        explanation="INTEGRAL is not supported: expressions have no integral operator.",
    ),
    AsciiNameEntry(  # NOT EQUAL TO
        characters="\u2260",
        kind="unsupported",
        replacement=None,
        explanation=(
            "NOT EQUAL TO is not supported: comparisons exist only inside where(...), "
            "as >, >=, < or <=."
        ),
    ),
    AsciiNameEntry(  # INFINITY
        characters="\u221e",
        kind="unsupported",
        replacement=None,
        explanation="INFINITY is not supported: constants are finite, and 'inf' is refused.",
    ),
)


def test_build_table_matches_golden() -> None:
    """The builder, called again at test time, returns exactly the golden rows."""
    assert ascii_names._build_table() == EXPECTED_TABLE  # noqa: SLF001


def test_name_table_matches_golden() -> None:
    """The import-time `NAME_TABLE` equals the golden rows."""
    assert EXPECTED_TABLE == NAME_TABLE


def test_the_table_holds_these_replacements() -> None:
    """The table must contain each of these replacements, with its kind.

    Power is spelled ``**`` only.

    Greek letters map to spelled names (lambda gets a trailing underscore because `lambda` is a
    Python keyword), operators to ASCII, and the characters without a meaning in the expression
    language (plus-minus, summation, integral) are unsupported and carry no replacement. So are
    not-equal and infinity: the parser refuses ``!=`` and ``inf``.
    """
    by_characters = {entry.characters: entry for entry in NAME_TABLE}
    greek = {
        "\u03bc": "mu",
        "\u03c3": "sigma",
        "\u0393": "Gamma",
        "\u03c0": "pi",
        "\u03bb": "lambda_",
    }
    for characters, name in greek.items():
        assert by_characters[characters].kind == "greek"
        assert by_characters[characters].replacement == name
    operators = {
        "\u00d7": "*",  # MULTIPLICATION SIGN
        "\u00b7": "*",  # MIDDLE DOT
        "\u00f7": "/",  # DIVISION SIGN
        "\u2212": "-",  # MINUS SIGN
        "\u221a": "sqrt(x)",  # SQUARE ROOT
        "\u00b2": "**2",  # SUPERSCRIPT TWO
        "\u207b\u00b9": "**(-1)",  # SUPERSCRIPT MINUS + SUPERSCRIPT ONE
        "\u2264": "<=",  # LESS-THAN OR EQUAL TO
    }
    for characters, replacement in operators.items():
        assert by_characters[characters].kind == "operator"
        assert by_characters[characters].replacement == replacement
    unsupported = ("\u00b1", "\u2211", "\u222b", "\u2260", "\u221e")
    for characters in unsupported:  # PLUS-MINUS, SUMMATION, INTEGRAL, NOT EQUAL TO, INFINITY
        assert by_characters[characters].kind == "unsupported"
        assert by_characters[characters].replacement is None


def test_error_text_is_exactly_the_header_and_one_line_per_violation() -> None:
    """The error text is part of the contract agents read."""
    with pytest.raises(NonAsciiExpressionError) as caught:
        require_ascii("\u03bc \u00b1")  # GREEK SMALL LETTER MU, PLUS-MINUS SIGN
    assert str(caught.value) == (
        "The expression contains characters outside plain ASCII\n"
        "- U+03BC GREEK SMALL LETTER MU at column 1 \u2192 use 'mu'. "  # RIGHTWARDS ARROW
        "Write the Greek letter as the ASCII name 'mu'.\n"
        "- U+00B1 PLUS-MINUS SIGN at column 3: PLUS-MINUS SIGN is not supported: "
        "it has no meaning in an expression; write the two cases as separate expressions. "
        "Next step: resubmit it in plain ASCII."
    )
    assert caught.value.next_step == "resubmit it in plain ASCII"
    assert caught.value.problem.endswith("write the two cases as separate expressions")


def test_character_without_a_unicode_name_has_an_empty_name_and_no_label_suffix() -> None:
    """U+0080 is a control character with no Unicode name and no table row."""
    (violation,) = find_violations("a\u0080")
    assert violation.unicode_name == ""
    assert violation.code_point == "U+0080"
    assert violation.replacement is None
    assert violation.message == (
        "U+0080 at column 2: no ASCII replacement is known; rewrite the expression in plain ASCII."
    )


def test_superscript_minus_one_at_the_end_of_an_expression_is_one_violation() -> None:
    """The two-character sequence is matched when it ends the string."""
    (violation,) = find_violations("x\u207b\u00b9")  # SUPERSCRIPT MINUS, SUPERSCRIPT ONE
    assert violation.characters == "\u207b\u00b9"
    assert violation.column == 2
    assert violation.replacement == "**(-1)"


def test_lone_superscript_minus_at_the_end_is_unknown() -> None:
    """Only the full sequence is a table row; the first half alone has no replacement."""
    (violation,) = find_violations("x\u207b")  # SUPERSCRIPT MINUS
    assert violation.characters == "\u207b"
    assert violation.replacement is None


def test_longest_match_tries_every_length_down_to_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a three-character row present, the two-character row is still found.

    The shipped table has sequences of at most two characters; this pins the descending scan so
    that a longer row added later does not make the scan skip the next shorter length.
    """
    triple = AsciiNameEntry(
        characters="\u207b\u00b9\u00b2", kind="operator", replacement="**(-1)**2", explanation="x"
    )
    by_characters = {**{entry.characters: entry for entry in NAME_TABLE}, triple.characters: triple}
    monkeypatch.setattr(ascii_names, "_BY_CHARACTERS", by_characters)
    monkeypatch.setattr(ascii_names, "_LONGEST", 3)
    (pair,) = find_violations("x\u207b\u00b9y")  # three characters remain
    assert pair.characters == "\u207b\u00b9"
    assert pair.replacement == "**(-1)"
    (full,) = find_violations("x\u207b\u00b9\u00b2")
    assert full.characters == "\u207b\u00b9\u00b2"
    assert full.replacement == "**(-1)**2"


def test_minus_sign_at_column_seven_gives_the_ascii_message() -> None:
    """U+2212 at column 7 yields the arrow message, word for word.

    UTF-8, the default target, shows the arrow (U+2192 RIGHTWARDS ARROW).
    """
    expression = "a * x \u2212 b"  # MINUS SIGN at index 6
    assert expression.index("\u2212") == 6
    (violation,) = find_violations(expression)
    assert violation.column == 7
    assert violation.code_point == "U+2212"
    expected = "U+2212 MINUS SIGN at column 7 \u2192 use '-'"
    assert violation.message.startswith(expected)
    with pytest.raises(NonAsciiExpressionError) as caught:
        require_ascii(expression)
    assert f"- {expected}" in str(caught.value)
    assert [v.column for v in caught.value.violations] == [7]


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "latin-1"])
def test_a_target_that_cannot_encode_the_arrow_gets_the_ascii_arrow(encoding: str) -> None:
    """Where the output cannot encode the arrow, the same message uses "->"."""
    (violation,) = find_violations("a * x \u2212 b", encoding=encoding)
    assert violation.message.startswith("U+2212 MINUS SIGN at column 7 -> use '-'")
    with pytest.raises(NonAsciiExpressionError) as caught:
        require_ascii("a * x \u2212 b", encoding=encoding)
    assert "- U+2212 MINUS SIGN at column 7 -> use '-'" in str(caught.value)
    str(caught.value).encode(encoding)  # the whole message fits the target


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("utf-8", "\u2192"), ("UTF-16", "\u2192"), ("ascii", "->"), ("cp1252", "->")],
)
def test_arrow_picks_the_glyph_the_encoding_can_show(encoding: str, expected: str) -> None:
    """One helper picks the arrow; both branches.

    Args:
        encoding (str): The target encoding.
        expected (str): The arrow it can show.
    """
    assert arrow(encoding) == expected


def test_an_unknown_encoding_name_gets_the_ascii_arrow() -> None:
    """A name Python does not know is no reason to fail the rejection message."""
    assert arrow("no-such-encoding") == ARROW_ASCII


def test_the_pydantic_type_uses_the_utf8_arrow() -> None:
    """`AsciiExpression` reports with the default target, UTF-8."""
    with pytest.raises(ValidationError, match="\u2192 use '-'"):
        _Holder(expression="x \u2212 1")


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("utf-8", "\u2192 use '-'"), ("ascii", "-> use '-'"), ("cp1252", "-> use '-'")],
)
def test_a_door_fits_the_type_message_to_its_stream(encoding: str, expected: str) -> None:
    """`AsciiExpression` always targets UTF-8; `for_stream` gives a narrow stream "->".

    The door shows the error's message, not ``str()`` of the validation error, which echoes
    the rejected input itself.

    Args:
        encoding (str): The stream encoding.
        expected (str): The arrow and replacement the stream shows.
    """
    with pytest.raises(ValidationError) as caught:
        _Holder(expression="x \u2212 1")
    text = for_stream(caught.value.errors()[0]["msg"], encoding)
    assert expected in text
    text.encode(encoding)  # the whole message fits the stream


def test_unicode_in_a_note_is_accepted_but_not_in_an_expression() -> None:
    """Notes may stay Unicode: the annotation keeps every character byte for byte."""
    text = "peak at 7.1 \u2212 0.2 eV, \u03bc and \u03c3 drift \U0001f600"
    note = Annotation(
        target="sha256:" + "11" * 32,
        author="morgan",
        created=datetime(2026, 11, 9, 10, 0, tzinfo=UTC),
        text=text,
    )
    assert note.text.encode("utf-8") == text.encode("utf-8")
    assert Annotation.model_validate_json(note.model_dump_json()).text == text
    with pytest.raises(NonAsciiExpressionError):
        require_ascii(text)


def test_lambda_and_greek_names_are_python_names() -> None:
    """Every Greek replacement is a usable Python name, and the string door lists `lambda_`.

    Lambda is spelled `lambda_` because `lambda` is a Python keyword and the name must work
    in the Python door too. The test checks that property: each name is a plain identifier,
    not a keyword, that parses as a keyword argument and as a parameter name.
    """
    names = {entry.replacement for entry in NAME_TABLE if entry.kind == "greek"}
    assert "lambda_" in names
    for name in names:
        assert name is not None
        assert name.isidentifier()
        assert not keyword.iskeyword(name)
        ast.parse(f"f({name}=1.0)")
        ast.parse(f"def f({name}): return {name}")
    assert ExpressionCheckStep(expression="lambda_*x").run().names == ("lambda_", "x")


def _parse_rows(table: str) -> tuple[AsciiNameEntry, ...]:
    """Read the rows of a Markdown name table back into entries.

    Args:
        table (str): The table as `name_table_markdown` writes it.

    Returns:
        tuple[AsciiNameEntry, ...]: One entry per row after the header and separator.
    """
    header, separator, *rows = table.split("\n")
    assert header == "| Code point | Character | Kind | ASCII | Explanation |"
    assert set(separator) <= set("|-")
    entries: list[AsciiNameEntry] = []
    for row in rows:
        match = TABLE_ROW.match(row)
        assert match is not None, row
        characters = match["characters"]
        assert match["code_point"] == " ".join(f"U+{ord(c):04X}" for c in characters)
        written = str(match["replacement"])
        replacement = None if written == "not supported" else written[1:-1]
        entries.append(
            AsciiNameEntry.model_validate(
                {
                    "characters": characters,
                    "kind": match["kind"],
                    "replacement": replacement,
                    "explanation": match["explanation"],
                }
            )
        )
    return tuple(entries)


def test_markdown_table_reads_back_to_the_table() -> None:
    """The writer's output parses back to `NAME_TABLE`, the no-break space row included."""
    rows = _parse_rows(name_table_markdown())
    assert rows == NAME_TABLE
    assert any(entry.replacement == " " for entry in rows)
    assert _parse_rows(name_table_markdown(NAME_TABLE[:2])) == NAME_TABLE[:2]


def test_step_summary_tells_agents_the_ascii_names_up_front() -> None:
    """The summary that becomes the MCP tool description names mu, sigma and lambda_."""
    summary = ExpressionCheckStep.summary
    assert "plain ASCII" in summary
    for name in ("mu", "sigma", "lambda_"):
        assert name in summary


@pytest.mark.anyio
async def test_mcp_tool_description_carries_the_summary() -> None:
    """The generated MCP tool shows the same up-front ASCII names to the agent."""
    async with Client(build_server()) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    description = tools["model_expression_check"].description or ""
    assert ExpressionCheckStep.summary in description
