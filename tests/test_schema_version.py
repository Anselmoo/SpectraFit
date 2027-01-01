"""SchemaVer: parsing, bumping, classifying and ordering."""

import pytest
from pydantic import ValidationError

from spectrafit.errors import shorten
from spectrafit.schema import CHANGE_ORDER, ChangeKind, SchemaError, SchemaVer


def test_parse_reads_three_components() -> None:
    assert SchemaVer.parse("2-1-0") == SchemaVer(model=2, revision=1, addition=0)


def test_str_round_trips_parse() -> None:
    assert str(SchemaVer.parse("2-1-0")) == "2-1-0"
    assert str(SchemaVer(model=10, revision=20, addition=30)) == "10-20-30"


@pytest.mark.parametrize(
    "text",
    [
        "1.0.0",
        "0-0-0",
        "1-0",
        "1-0-0-0",
        "-1-0-0",
        " 1-0-0",
        "1-0-0\n",
        "01-0-0",
        "1-00-0",
        "",
        "a-b-c",
    ],
)
def test_parse_rejects_malformed_text(text: str) -> None:
    with pytest.raises(SchemaError) as caught:
        SchemaVer.parse(text)
    assert str(caught.value) == (
        f"not a SchemaVer (expected MODEL-REVISION-ADDITION, e.g. 1-0-0): {text!r}. "
        "Next step: write three integers without leading zeros, MODEL at least 1."
    )


def test_parse_rejects_a_component_with_more_digits_than_int_converts() -> None:
    text = "9" * 5000 + "-0-0"
    with pytest.raises(SchemaError) as caught:
        SchemaVer.parse(text)
    assert caught.value.problem == (
        f"not a SchemaVer (expected MODEL-REVISION-ADDITION, e.g. 1-0-0): {shorten(text)}"
    )


def test_model_rejects_out_of_range_components() -> None:
    with pytest.raises(ValidationError):
        SchemaVer(model=0, revision=0, addition=0)
    with pytest.raises(ValidationError):
        SchemaVer(model=1, revision=-1, addition=0)
    with pytest.raises(ValidationError):
        SchemaVer(model=1, revision=0, addition=-1)


def test_model_is_frozen() -> None:
    version = SchemaVer.parse("1-0-0")
    with pytest.raises(ValidationError):
        version.model = 2  # ty: ignore[invalid-assignment]


def test_bump_resets_lower_components() -> None:
    start = SchemaVer.parse("1-2-3")
    assert start.bump("MODEL") == SchemaVer.parse("2-0-0")
    assert start.bump("REVISION") == SchemaVer.parse("1-3-0")
    assert start.bump("ADDITION") == SchemaVer.parse("1-2-4")
    assert start.bump("NONE") == start


def test_bump_rejects_an_unknown_kind() -> None:
    with pytest.raises(AssertionError):
        SchemaVer.parse("1-0-0").bump("model")  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_extra_keys_and_non_integer_components_are_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        SchemaVer.model_validate({"model": 1, "revision": 0, "addition": 0, "patch": 1})
    with pytest.raises(ValidationError, match="valid integer"):
        SchemaVer.model_validate({"model": "2", "revision": 0, "addition": 0})
    with pytest.raises(ValidationError):
        SchemaVer.model_validate({"model": 1.0, "revision": 0, "addition": 0})


def test_kind_to_names_the_largest_increase() -> None:
    base = SchemaVer.parse("1-0-0")
    assert base.kind_to(SchemaVer.parse("1-0-1")) == "ADDITION"
    assert base.kind_to(SchemaVer.parse("1-1-0")) == "REVISION"
    assert base.kind_to(SchemaVer.parse("2-0-0")) == "MODEL"
    assert base.kind_to(base) == "NONE"
    assert SchemaVer.parse("1-2-3").kind_to(SchemaVer.parse("2-0-0")) == "MODEL"
    assert SchemaVer.parse("1-2-3").kind_to(SchemaVer.parse("1-3-0")) == "REVISION"


def test_kind_to_rejects_an_older_version() -> None:
    with pytest.raises(ValueError, match="older"):
        SchemaVer.parse("1-1-0").kind_to(SchemaVer.parse("1-0-9"))


def test_ordering_compares_model_then_revision_then_addition() -> None:
    assert SchemaVer.parse("1-9-9") < SchemaVer.parse("2-0-0")
    assert SchemaVer.parse("1-0-9") < SchemaVer.parse("1-1-0")
    assert SchemaVer.parse("1-0-0") < SchemaVer.parse("1-0-1")
    assert not SchemaVer.parse("1-0-1") < SchemaVer.parse("1-0-1")
    assert sorted([SchemaVer.parse("2-0-0"), SchemaVer.parse("1-5-0")]) == [
        SchemaVer.parse("1-5-0"),
        SchemaVer.parse("2-0-0"),
    ]


def test_all_four_comparison_operators_work() -> None:
    low, high = SchemaVer.parse("1-0-9"), SchemaVer.parse("1-1-0")
    same = SchemaVer.parse("1-0-9")
    assert low < high
    assert low <= high
    assert high > low
    assert high >= low
    assert low <= same
    assert low >= same
    assert not low > same
    assert not low < same
    assert not high <= low
    assert not low >= high


def test_ordering_against_other_types_is_not_implemented() -> None:
    with pytest.raises(TypeError):
        SchemaVer.parse("1-0-0") <= "1-0-1"  # type: ignore[operator]  # noqa: B015


def test_change_order_runs_from_least_to_most_breaking() -> None:
    kinds: tuple[ChangeKind, ...] = ("NONE", "ADDITION", "REVISION", "MODEL")
    assert kinds == CHANGE_ORDER


def test_bump_of_an_unknown_kind_reports_the_kind() -> None:
    # the match is exhaustive for ChangeKind; a wrong kind from an untyped caller
    # reaches assert_never, which must name the value it was given.
    with pytest.raises(AssertionError, match="BOGUS"):
        SchemaVer.parse("1-0-0").bump("BOGUS")  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
