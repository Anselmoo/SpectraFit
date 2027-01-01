"""Value(sigma) formatting: digits justified by sigma, one rule for every renderer."""

import ast
import asyncio
import csv
import html
import io
import json
import math
import re
from decimal import Decimal
from pathlib import Path
from typing import ClassVar, Literal, cast, get_args, override

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, TypeAdapter, ValidationError
from tests.evidence_project import build_project, l2_l3, stored_documents
from tests.evidence_walk import PAIR_BASELINE, PAIR_CEILING, walk
from tests.report_facts import (
    facts_from_html,
    facts_from_markdown,
    facts_from_notebook,
    in_cell,
)
from tests.report_fit import UNITS, gaussian_fit

import spectrafit
from spectrafit.cli import _exit_codes as exit_codes
from spectrafit.cli import app as cli_app
from spectrafit.cli import build_cli, run_cli
from spectrafit.cli._adapter import _number_lines, _statistics_lines
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    IdentifiabilityWarning,
    fit_spectrum,
)
from spectrafit.fitting.background_level import background_levels
from spectrafit.fitting.dependency import dependency_text, parameter_dependencies
from spectrafit.fitting.derived import derived_text
from spectrafit.fitting.sigma_policy import parameter_text
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec, RatioTie
from spectrafit.notebook import mime_bundle
from spectrafit.project import ModelledResult, OperationRef, ParameterValue, export_parameters_csv
from spectrafit.project.conditions import Condition
from spectrafit.project.tiers import DerivedTable, ResultRow
from spectrafit.project.uncertainty import NoSigmaReason
from spectrafit.report import (
    FormatError,
    Formatted,
    NoSigma,
    Sigma,
    SigmaDigits,
    Style,
    Uncertainty,
    format_value,
    render,
)
from spectrafit.report.build import build_report
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import Report
from spectrafit.report.numbers import NotGiven, StatedSigma
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.tables import parameters_csv
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit

SRC = Path(spectrafit.__file__).parent
REPORT = SRC / "report"
METHOD: Literal["engine_covariance"] = "engine_covariance"
MICRO = "µ"
PREFIX_SHIFT = {
    "y": -24, "z": -21, "a": -18, "f": -15, "p": -12, "n": -9, MICRO: -6, "m": -3,
    "k": 3, "M": 6, "G": 9, "T": 12, "P": 15, "E": 18, "Z": 21, "Y": 24,
}  # fmt: skip
H0 = "sha256:" + "00" * 32


def _sigma(value: float) -> Sigma:
    return Sigma(value=value, method=METHOD)


def _paren(
    value: float,
    sigma: float,
    *,
    digits: Literal[1, 2] = 2,
    unit: str | None = None,
    window: tuple[int, int] = (-2, 4),
) -> str:
    f = format_value(
        value, _sigma(sigma), unit=unit, rule=SigmaDigits(digits=digits), exponent_window=window
    )
    return render(f, "paren")


def _plusminus(
    value: float,
    sigma: float,
    *,
    digits: Literal[1, 2] = 2,
    unit: str | None = None,
    window: tuple[int, int] = (-2, 4),
) -> str:
    f = format_value(
        value, _sigma(sigma), unit=unit, rule=SigmaDigits(digits=digits), exponent_window=window
    )
    return render(f, "plusminus")


# ---------------------------------------------------------------- the rule, as a table


@pytest.mark.parametrize(
    ("v", "s", "digits", "expected"),
    [
        (23.4567, 0.0987, 2, "23.457(99)"),
        (23.4567, 0.0987, 1, "23.5(1)"),
        (7113.2049, 0.0213, 2, "7113.205(21)"),
        (1.0, 0.0996, 2, "1.00(10)"),  # carry: 99.6 -> 100 -> one place up
        (1234.5, 12.0, 2, "1234(12)"),  # value half-even
        (5.5, 0.25, 1, "5.5(3)"),  # sigma half-up
    ],
)
def test_the_rows_of_the_issue_table(
    v: float, s: float, digits: Literal[1, 2], expected: str
) -> None:
    assert _paren(v, s, digits=digits, window=(-6, 6)) == expected


_ISSUE_ROWS: tuple[tuple[float, float, Literal[1, 2], str], ...] = (
    (23.4567, 0.0987, 2, "23.457(99)"),
    (23.4567, 0.0987, 1, "23.5(1)"),
    (7113.2049, 0.0213, 2, "7113.205(21)"),
    (1.0, 0.0996, 2, "1.00(10)"),
    (1234.5, 12.0, 2, "1234(12)"),
    (5.5, 0.25, 1, "5.5(3)"),
)


def _readme_rows() -> tuple[tuple[float, float, Literal[1, 2], str], ...]:
    """Parse the ``| value | sigma | digits | `paren` |`` rows of the report README.

    Returns:
        tuple[tuple[float, float, Literal[1, 2], str], ...]: Value, sigma, digits and the
            ``paren`` text of each table row, in file order.
    """
    rows: list[tuple[float, float, Literal[1, 2], str]] = []
    for line in (REPORT / "README.md").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\| ([0-9.]+) \| ([0-9.]+) \| ([12]) \| `([^`]+)` \|", line)
        if match is not None:
            value, sigma, digits, text = match.groups()
            rows.append((float(value), float(sigma), 1 if digits == "1" else 2, text))
    return tuple(rows)


def test_the_user_docs_show_the_rule_with_the_six_examples() -> None:
    """The report README states the rule and shows exactly the six rows."""
    assert _readme_rows() == _ISSUE_ROWS
    readme = (REPORT / "README.md").read_text(encoding="utf-8")
    assert "format_value" in readme
    assert "SigmaDigits(digits=2)" in readme
    for value, sigma, digits, shown in _readme_rows():
        assert _paren(value, sigma, digits=digits, window=(-6, 6)) == shown


def test_the_same_rows_in_the_default_window() -> None:
    assert _paren(23.4567, 0.0987) == "23.457(99)"
    assert _paren(1234.5, 12.0) == "1234(12)"


def test_two_digits_is_the_default_rule() -> None:
    f = format_value(23.4567, _sigma(0.0987))
    assert f.rule == SigmaDigits(digits=2)
    assert SigmaDigits().digits == 2


def test_the_rule_is_carried_for_provenance() -> None:
    f = format_value(23.4567, _sigma(0.0987), rule=SigmaDigits(digits=1))
    assert f.rule.digits == 1
    assert f.sigma == "0.1"


def test_the_style_columns_gives_value_and_sigma_apart() -> None:
    f = format_value(23.4567, _sigma(0.0987))
    assert (f.value, f.sigma) == ("23.457", "0.099")
    assert render(f, "columns") == "23.457\t0.099"


def test_the_style_plusminus() -> None:
    assert _plusminus(23.4567, 0.0987) == "23.457 ± 0.099"


def test_the_style_paren_keeps_the_digits_in_units_of_the_last_place() -> None:
    assert _paren(23.4567, 0.0987, digits=1) == "23.5(1)"
    assert _paren(23.4567, 0.0987, digits=2) == "23.457(99)"


def test_a_sigma_above_one_keeps_both_digits_in_the_bracket() -> None:
    # 2.5 has two digits, the last place is 0.1: the bracket holds 25, not 2.5.
    assert _paren(3.14, 2.5) == "3.1(25)"
    assert _plusminus(3.14, 2.5) == "3.1 ± 2.5"


# ---------------------------------------------------------------- rounding details


def test_decimal_text_not_binary_value_decides_a_tie() -> None:
    # 2.675 is 2.67499999999999982236431605997495353221893310546875 in binary; its shortest
    # repr is 2.675, a tie, which half-even sends to 2.68.
    assert _paren(2.675, 0.12) == "2.68(12)"
    # 2.65 is 2.649999... in binary; as text it is a tie and half-up sends sigma to 2.7.
    assert _paren(10.0, 2.65) == "10.0(27)"


def test_sigma_rounds_half_up_and_the_value_half_even() -> None:
    assert _paren(0.125, 0.5, digits=1) == "0.1(5)"  # value 0.125 at 0.1 is below the tie
    assert _paren(0.25, 0.5, digits=1) == "0.2(5)"  # tie, even digit 2
    assert _paren(0.35, 0.5, digits=1) == "0.4(5)"  # tie, even digit 4
    assert _paren(1.0, 0.25, digits=1) == "1.0(3)"  # sigma tie goes up
    assert _paren(1.0, 0.35, digits=1) == "1.0(4)"


def test_a_carry_in_sigma_moves_the_last_place_one_up_for_one_digit() -> None:
    assert _paren(1.0, 0.96, digits=1) == "1(1)"
    assert _paren(1.04, 0.96, digits=1) == "1(1)"


def test_a_carry_in_sigma_moves_the_last_place_one_up_for_two_digits() -> None:
    assert _paren(1.0, 0.0996, digits=2) == "1.00(10)"
    assert _paren(12.34, 0.996, digits=2) == "12.3(10)"
    assert _plusminus(12.34, 0.996, digits=2) == "12.3 ± 1.0"


def test_a_carry_in_the_value_is_kept() -> None:
    assert _paren(9.996, 0.05, digits=1) == "10.00(5)"


def test_the_value_is_rounded_where_sigma_ends_even_if_it_shows_trailing_zeros() -> None:
    assert _paren(7112.0, 0.05) == "7112.000(50)"


def test_a_negative_value_keeps_its_sign() -> None:
    assert _paren(-23.4567, 0.0987) == "-23.457(99)"


def test_a_value_that_rounds_to_zero_has_no_sign() -> None:
    assert _paren(-0.0001, 0.5) == "0.00(50)"
    assert _paren(-0.0, 0.5) == "0.00(50)"


def test_a_sigma_larger_than_the_value() -> None:
    assert _paren(0.5, 12.0) == "0(12)"


def test_extreme_magnitudes_do_not_overflow_the_decimal_context() -> None:
    f = format_value(1.7e308, _sigma(5e-324), exponent_window=(-400, 400))
    assert f.sigma == "0." + "0" * 323 + "50"
    assert f.value.startswith("17" + "0" * 307 + ".")
    assert _decimals(f.value) == 325


def test_the_precision_is_never_lost_in_a_scaling_step() -> None:
    f = format_value(1.2345678901234e10, _sigma(3.0), exponent_window=(-2, 4))
    assert f.exponent == 10
    assert f.value == "1.23456789012"
    assert f.sigma == "0.00000000030"


# ---------------------------------------------------------------- the exponent


def test_a_value_inside_the_window_gets_no_exponent() -> None:
    assert _paren(12345.6, 0.5, window=(-2, 4)) == "12345.60(50)"
    assert _paren(0.0123, 0.0005, window=(-2, 4)) == "0.01230(50)"


def test_just_outside_the_window_above_the_value_gets_a_shared_exponent() -> None:
    assert _paren(123456.7, 0.5, window=(-2, 4)) == "1.2345670(50)e5"
    f = format_value(123456.7, _sigma(0.5))
    assert f.exponent == 5


def test_just_outside_the_window_below_the_value_gets_a_shared_exponent() -> None:
    assert _paren(0.00123, 0.00005, window=(-2, 4)) == "1.230(50)e-3"
    assert _plusminus(0.00123, 0.00005, window=(-2, 4)) == "(1.230 ± 0.050)e-3"


def test_the_window_decides_by_the_larger_of_value_and_sigma() -> None:
    f = format_value(0.0001, _sigma(250000.0))
    assert (f.value, f.sigma, f.exponent) == ("0.0", "2.5", 5)
    assert _paren(0.0, 12345.6) == "0.0(12)e4"


def test_a_wider_window_keeps_plain_numbers() -> None:
    assert _paren(123456.7, 0.5, window=(-2, 5)) == "123456.70(50)"


def test_the_window_edges_are_inside() -> None:
    assert format_value(1e4, _sigma(1.0), exponent_window=(-2, 4)).exponent is None
    assert format_value(1e5, _sigma(1.0), exponent_window=(-2, 4)).exponent == 5
    assert format_value(1e-2, _sigma(1e-4), exponent_window=(-2, 4)).exponent is None
    assert format_value(1e-3, _sigma(1e-5), exponent_window=(-2, 4)).exponent == -3


def test_the_window_may_be_a_single_exponent() -> None:
    assert format_value(1.5, _sigma(0.1), exponent_window=(0, 0)).exponent is None


def test_a_window_with_its_low_end_above_its_high_end_is_refused() -> None:
    with pytest.raises(FormatError, match="Next step"):
        format_value(1.0, _sigma(0.1), exponent_window=(3, 2))


def test_when_the_last_place_is_above_the_units_the_exponent_is_forced() -> None:
    # 1000 +- 500: the last shown digit is the tens place; a plain "1000(50)" would be wrong.
    f = format_value(1000.0, _sigma(500.0))
    assert (f.value, f.sigma, f.exponent) == ("1.00", "0.50", 3)
    assert render(f, "paren") == "1.00(50)e3"
    assert render(f, "plusminus") == "(1.00 ± 0.50)e3"
    assert render(f, "columns") == "1.00e3\t0.50e3"


def test_the_forced_exponent_depends_on_the_value_not_on_the_style() -> None:
    f = format_value(123456.0, _sigma(1234.0))
    assert f.exponent == 5
    assert (f.value, f.sigma) == ("1.235", "0.012")


def test_a_last_place_equal_to_the_units_needs_no_exponent() -> None:
    f = format_value(1234.5, _sigma(12.0))
    assert f.exponent is None
    assert (f.value, f.sigma) == ("1234", "12")


# ---------------------------------------------------------------- units and SI prefixes


def test_a_unit_is_appended_after_a_blank() -> None:
    assert _paren(7113.2049, 0.0213, unit="eV") == "7113.205(21) eV"
    assert _plusminus(7113.2049, 0.0213, unit="eV") == "7113.205 ± 0.021 eV"


def test_no_unit_leaves_no_trailing_blank() -> None:
    f = format_value(7113.2049, _sigma(0.0213))
    for style in ("paren", "plusminus", "columns"):
        text = render(f, style)
        assert text == text.strip()
    assert render(format_value(3.2, NoSigma(reason="at_bound")), "paren").endswith(")")


def test_an_empty_unit_is_no_unit() -> None:
    f = format_value(7113.2049, _sigma(0.0213), unit="")
    assert f.unit is None
    assert render(f, "paren") == "7113.205(21)"


def test_si_prefix_with_unit() -> None:
    f = format_value(1.2345e-7, _sigma(2.1e-9), unit="s")
    assert render(f, "plusminus") == "123.4 ± 2.1 ns"  # 123.45 half-even at 0.1
    assert f.unit == "ns"
    assert f.exponent is None


@pytest.mark.parametrize(
    ("n", "prefix"),
    [
        (-24, "y"),
        (-21, "z"),
        (-18, "a"),
        (-15, "f"),
        (-12, "p"),
        (-9, "n"),
        (-6, MICRO),
        (-3, "m"),
        (3, "k"),
        (6, "M"),
        (9, "G"),
        (12, "T"),
        (15, "P"),
        (18, "E"),
        (21, "Z"),
        (24, "Y"),
    ],
)
def test_every_si_prefix(n: int, prefix: str) -> None:
    text = _plusminus(float(f"1.5e{n}"), float(f"1.0e{n - 1}"), unit="m", window=(0, 0))
    assert text == f"1.50 ± 0.10 {prefix}m"


def test_the_engineering_exponent_is_a_multiple_of_three() -> None:
    assert _plusminus(1.5e-4, 1.0e-5, unit="m", window=(0, 0)) == "150 ± 10 " + MICRO + "m"
    assert _plusminus(1.5e-5, 1.0e-6, unit="m", window=(0, 0)) == "15.0 ± 1.0 " + MICRO + "m"
    assert _plusminus(1.5e5, 1.0e3, unit="m", window=(0, 0)) == "150.0 ± 1.0 km"


def test_the_prefix_is_chosen_by_the_larger_of_value_and_sigma() -> None:
    # sigma = 150 ns has its last place at 10 ns: a plain "150" would hide that, so the
    # prefix goes up one step and the number shows as 0.15 us.
    f = format_value(1.0e-12, _sigma(1.5e-7), unit="s", exponent_window=(0, 0))
    assert (f.value, f.sigma, f.unit, f.exponent) == ("0.00", "0.15", MICRO + "s", None)


def test_a_value_inside_the_window_gets_no_prefix() -> None:
    f = format_value(1.5, _sigma(0.1), unit="eV")
    assert f.unit == "eV"
    assert f.exponent is None


def test_a_unit_that_does_not_take_a_prefix_gets_the_exponent() -> None:
    f = format_value(1.2345e-7, _sigma(2.1e-9), unit="a.u.")
    assert (f.unit, f.exponent) == ("a.u.", -7)
    assert render(f, "plusminus") == "(1.234 ± 0.021)e-7 a.u."
    assert _paren(1.2345e-7, 2.1e-9, unit="counts") == "1.234(21)e-7 counts"


def test_a_prefixed_unit_is_not_prefixed_twice() -> None:
    f = format_value(1.2345e-7, _sigma(2.1e-9), unit="meV")
    assert (f.unit, f.exponent) == ("meV", -7)


def test_a_power_outside_the_prefix_table_gets_the_exponent() -> None:
    f = format_value(1.5e27, _sigma(1.0e26), unit="m", exponent_window=(0, 0))
    assert (f.unit, f.exponent) == ("m", 27)
    f = format_value(1.5e-27, _sigma(1.0e-28), unit="m", exponent_window=(0, 0))
    assert (f.unit, f.exponent) == ("m", -27)


def test_the_exponent_with_unit_reads_after_the_bracket() -> None:
    assert _paren(123456.7, 0.5, unit="a.u.") == "1.2345670(50)e5 a.u."


def test_a_last_place_above_the_prefix_moves_to_the_next_prefix() -> None:
    f = format_value(123456.0, _sigma(51234.0), rule=SigmaDigits(digits=1), unit="eV")
    assert (f.value, f.sigma, f.unit, f.exponent) == ("0.12", "0.05", "MeV", None)


def test_a_last_place_above_the_units_inside_the_window_takes_a_prefix() -> None:
    f = format_value(1000.0, _sigma(500.0), unit="eV")
    assert render(f, "plusminus") == "1.00 ± 0.50 keV"


def test_a_last_place_above_the_units_without_a_prefix_takes_the_exponent() -> None:
    f = format_value(123456.0, _sigma(51234.0), rule=SigmaDigits(digits=1), unit="a.u.")
    assert (f.value, f.sigma, f.unit, f.exponent) == ("1.2", "0.5", "a.u.", 5)


# ---------------------------------------------------------------- NoSigma


def test_no_sigma_has_note() -> None:
    f = format_value(3.2, NoSigma(reason="at_bound"))
    assert f.sigma is None
    assert f.note == "σ not available: at_bound"
    assert f.value == "3.2"


@pytest.mark.parametrize("style", ["paren", "plusminus", "columns"])
def test_no_sigma_always_renders_its_reason(
    style: Literal["paren", "plusminus", "columns"],
) -> None:
    f = format_value(3.2, NoSigma(reason="at_bound"), unit="s")
    assert "σ not available: at_bound" in render(f, style)
    assert render(f, style).count("3.2") == 1


def test_no_sigma_text_in_each_style() -> None:
    f = format_value(3.2, NoSigma(reason="at_bound"), unit="s")
    assert render(f, "paren") == "3.2 s (σ not available: at_bound)"
    assert render(f, "plusminus") == "3.2 s (σ not available: at_bound)"
    assert render(f, "columns") == "3.2 s\tσ not available: at_bound"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3.2, "3.2"),
        (1234.5678, "1234.57"),
        (100.0, "100"),
        (123456.0, "123456"),
        (1234567.0, "1.23457e6"),
        (1.0e-7, "1e-7"),
        (-0.0, "0"),
        (0.0, "0"),
        (-2.5, "-2.5"),
        (0.000123456789, "0.000123457"),
        (999999.5, "1e6"),
        (1500000.0, "1.5e6"),
        (12345.6789, "12345.7"),
    ],
)
def test_no_sigma_shows_six_significant_digits(value: float, expected: str) -> None:
    f = format_value(value, NoSigma(reason="not_estimated"), exponent_window=(-4, 5))
    assert f.value + ("" if f.exponent is None else f"e{f.exponent}") == expected


def test_no_sigma_uses_the_si_prefix_too() -> None:
    f = format_value(1.2345e-7, NoSigma(reason="at_bound"), unit="s")
    assert render(f, "plusminus") == "123.45 ns (σ not available: at_bound)"


def test_no_sigma_reason_outside_the_closed_set_is_refused() -> None:
    for bad in ("", "At bound", "a" * 65, "1st", "at-bound", "at bound\n", "bound", "AT_BOUND"):
        with pytest.raises(ValidationError):
            NoSigma.model_validate({"reason": bad})


@pytest.mark.parametrize("style", ["paren", "plusminus", "columns"])
@pytest.mark.parametrize("reason", get_args(NoSigmaReason.__value__))
def test_every_no_sigma_reason_renders_in_every_style(reason: NoSigmaReason, style: Style) -> None:
    """A number without sigma always shows why."""
    text = render(format_value(12.5, NoSigma(reason=reason), unit="eV"), style)

    assert reason in text
    assert text.startswith("12.5")


# ---------------------------------------------------------------- what is refused


@pytest.mark.parametrize("bad", [0.0, -0.0, -1e-9, -1.0, float("nan"), float("inf"), float("-inf")])
def test_a_sigma_must_be_positive_and_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        Sigma(value=bad, method=METHOD)


def test_a_sigma_names_a_known_method() -> None:
    with pytest.raises(ValidationError):
        Sigma.model_validate({"value": 0.1, "method": "guess"})
    with pytest.raises(ValidationError):
        Sigma.model_validate({"value": 0.1})


def test_the_digits_are_one_or_two() -> None:
    for bad in (0, 3, -1):
        with pytest.raises(ValidationError):
            SigmaDigits.model_validate({"digits": bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_value_must_be_finite(bad: float) -> None:
    with pytest.raises(FormatError, match=r"Next step: .+\.$") as raised:
        format_value(bad, _sigma(0.1))
    assert isinstance(raised.value, SpectraFitError)
    with pytest.raises(FormatError):
        format_value(bad, NoSigma(reason="at_bound"))


def test_the_models_are_frozen_and_closed() -> None:
    f = format_value(1.0, _sigma(0.1))
    with pytest.raises(ValidationError):
        f.value = "2"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        Sigma.model_validate({"value": 0.1, "method": METHOD, "extra": 1})
    assert isinstance(f, Formatted)


def test_a_value_that_is_not_finite_is_refused_with_its_next_step() -> None:
    with pytest.raises(FormatError) as raised:
        format_value(float("nan"), _sigma(0.1))
    assert str(raised.value) == (
        "the value is not finite. Next step: give a finite value or leave the parameter out."
    )


def test_a_reversed_window_is_refused_with_its_next_step() -> None:
    with pytest.raises(FormatError) as raised:
        format_value(1.0, _sigma(0.1), exponent_window=(3, 2))
    assert str(raised.value) == (
        "the exponent window starts above its end. "
        "Next step: give the window as (lowest, highest) exponent."
    )


def test_the_uncertainty_union_is_tagged() -> None:
    adapter = TypeAdapter(Uncertainty)
    no_sigma = adapter.validate_python({"kind": "no_sigma", "reason": "at_bound"})
    assert no_sigma == NoSigma(reason="at_bound")
    sigma = adapter.validate_python({"kind": "sigma", "value": 0.1, "method": METHOD})
    assert sigma == _sigma(0.1)
    assert _sigma(0.1).model_dump()["kind"] == "sigma"
    assert NoSigma(reason="at_bound").model_dump()["kind"] == "no_sigma"
    assert SigmaDigits().model_dump()["kind"] == "sigma_digits"
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "other", "value": 0.1, "method": METHOD})


def test_a_formatted_value_has_a_sigma_or_the_note_why_not() -> None:
    rule = SigmaDigits()
    with pytest.raises(ValidationError, match="either a sigma or the note"):
        Formatted(value="1", sigma=None, exponent=None, unit=None, note=None, rule=rule)
    with pytest.raises(ValidationError, match="either a sigma or the note"):
        Formatted(value="1", sigma="0.1", exponent=None, unit=None, note="why", rule=rule)


def test_no_sigma_exponent_is_rendered() -> None:
    f = format_value(1.0e-7, NoSigma(reason="at_bound"))
    assert render(f, "paren") == "1e-7 (\u03c3 not available: at_bound)"
    assert render(f, "columns") == "1e-7\t\u03c3 not available: at_bound"


def test_no_sigma_rounds_the_seventh_digit_half_even_on_the_decimal_text() -> None:
    assert format_value(1.000025, NoSigma(reason="at_bound")).value == "1.00002"
    assert format_value(1.000035, NoSigma(reason="at_bound")).value == "1.00004"
    assert format_value(1.000015, NoSigma(reason="at_bound")).value == "1.00002"


def test_no_sigma_inside_a_wide_window_has_no_exponent_and_no_prefix() -> None:
    f = format_value(12345678.0, NoSigma(reason="at_bound"), unit="m", exponent_window=(-2, 8))
    assert (f.value, f.exponent, f.unit) == ("12345700", None, "m")


def test_no_sigma_outside_the_window_takes_the_prefix_below_it() -> None:
    f = format_value(1.0e-7, NoSigma(reason="at_bound"), unit="s")
    assert (f.value, f.unit, f.exponent) == ("100", "ns", None)


def test_a_last_place_above_the_units_inside_a_wide_window_takes_the_smallest_prefix() -> None:
    f = format_value(1.5e7, _sigma(150.0), unit="m", exponent_window=(-2, 10))
    assert render(f, "plusminus") == "15000.00 \u00b1 0.15 km"


def test_the_default_window_runs_from_minus_two_to_four() -> None:
    assert format_value(1.0e4, _sigma(1.0)).exponent is None
    assert format_value(1.0e5, _sigma(1.0)).exponent == 5
    assert format_value(1.0e-2, _sigma(1.0e-4)).exponent is None
    assert format_value(1.0e-3, _sigma(1.0e-5)).exponent == -3


@pytest.mark.parametrize(
    "unit",
    [
        *("m", "s", "g", "A", "K", "mol", "cd", "Hz", "N", "Pa", "J", "W", "C", "V", "F", "S"),
        *("T", "H", "Wb", "eV"),
    ],
)
def test_every_listed_unit_takes_a_prefix(unit: str) -> None:
    f = format_value(1.5e-6, _sigma(1.0e-7), unit=unit, exponent_window=(0, 0))
    assert (f.unit, f.exponent) == (MICRO + unit, None)


@pytest.mark.parametrize("unit", ["kg", "%", "cm-1", "counts", "mm", "keV", "a.u.", "1/s"])
def test_a_unit_that_is_not_listed_takes_the_exponent(unit: str) -> None:
    f = format_value(1.5e-6, _sigma(1.0e-7), unit=unit, exponent_window=(0, 0))
    assert (f.unit, f.exponent) == (unit, -6)


# ---------------------------------------------------------------- properties


def _decimals(text: str) -> int:
    return len(text.split(".", 1)[1]) if "." in text else 0


def _significant(text: str) -> int:
    return len(text.replace(".", "").lstrip("-0"))


@given(
    v=st.floats(-1e6, 1e6, allow_nan=False),
    s=st.floats(1e-9, 1e6),
    digits=st.sampled_from([1, 2]),
)
def test_last_digit_matches_sigma(v: float, s: float, digits: Literal[1, 2]) -> None:
    f = format_value(v, _sigma(s), rule=SigmaDigits(digits=digits))
    assert f.sigma is not None
    assert _decimals(f.value) == _decimals(f.sigma)  # same decimal place
    assert _significant(f.sigma) == digits  # also after a carry: "0.0996" -> "0.10"


@given(
    v=st.floats(-1e6, 1e6, allow_nan=False),
    s=st.floats(1e-9, 1e6),
    digits=st.sampled_from([1, 2]),
    unit=st.sampled_from([None, "m", "eV", "a.u."]),
)
def test_the_shown_digits_stay_within_half_a_place(
    v: float, s: float, digits: Literal[1, 2], unit: str | None
) -> None:
    f = format_value(v, _sigma(s), rule=SigmaDigits(digits=digits), unit=unit)
    assert f.sigma is not None
    shift = 0 if f.exponent is None else f.exponent
    if unit is not None and f.unit is not None and f.unit != unit:
        shift = PREFIX_SHIFT[f.unit[: len(f.unit) - len(unit)]]
    place = Decimal(1).scaleb(shift - _decimals(f.sigma))
    shown_v = Decimal(f.value).scaleb(shift)
    shown_s = Decimal(f.sigma).scaleb(shift)
    assert abs(shown_v - Decimal(repr(v))) <= place / 2
    assert abs(shown_s - Decimal(repr(s))) <= place / 2
    assert shown_s > 0


@given(v=st.floats(-1e6, 1e6, allow_nan=False), s=st.floats(1e-9, 1e6))
def test_the_bracket_holds_sigma_in_units_of_the_last_place(v: float, s: float) -> None:
    f = format_value(v, _sigma(s))
    assert f.sigma is not None
    text = render(f, "paren")
    match = re.fullmatch(r"(-?\d+(?:\.(\d+))?)\((\d+)\)(?:e(-?\d+))?", text)
    assert match is not None
    places = len(match.group(2) or "")
    assert Decimal(match.group(3)).scaleb(-places) == Decimal(f.sigma)
    assert match.group(1) == f.value


@given(v=st.floats(-1e300, 1e300, allow_nan=False), s=st.floats(1e-300, 1e300))
def test_every_magnitude_formats(v: float, s: float) -> None:
    f = format_value(v, _sigma(s))
    assert f.sigma is not None
    assert _decimals(f.value) == _decimals(f.sigma)


@given(v=st.floats(allow_nan=False, allow_infinity=False))
def test_no_sigma_formats_every_finite_value(v: float) -> None:
    f = format_value(v, NoSigma(reason="at_bound"))
    assert f.sigma is None
    assert f.note is not None
    assert _significant(f.value) <= 6


# ---------------------------------------------------------------- the grep gate


_PRECISION_SPEC = re.compile(r"\.(?:\d|\{\})")
_PERCENT_PRECISION = re.compile(r"%[#0\- +]*(?:\d+|\*)?\.(?:\d*|\*)[eEfFgG]")
_FORMAT_FIELD_PRECISION = re.compile(r"\{[^{}]*:[^{}]*\.(?:\d|\{\})")
_ROUNDING_CALLS = frozenset(
    {"round", "around", "rint", "format_float_positional", "format_float_scientific"}
)


def _spec_text(spec: ast.expr) -> str:
    if isinstance(spec, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "{}"
            for part in spec.values
        )
    return ""


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _fixed_precision_at(path: Path, root: Path) -> list[str]:
    """Return ``file:line: what`` for each fixed-precision float formatting in a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    where = f"{path.relative_to(root)}"
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FormattedValue)
            and node.format_spec is not None
            and _PRECISION_SPEC.search(_spec_text(node.format_spec))
        ):
            hits.append((node.lineno, f"{where}:{node.lineno}: f-string precision"))
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and _PERCENT_PRECISION.search(node.left.value)
        ):
            hits.append((node.lineno, f"{where}:{node.lineno}: percent precision"))
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in _ROUNDING_CALLS:
                hits.append((node.lineno, f"{where}:{node.lineno}: {name}"))
            elif (
                name == "format"
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Constant)
                and isinstance(node.func.value.value, str)
                and _FORMAT_FIELD_PRECISION.search(node.func.value.value)
            ):
                hits.append((node.lineno, f"{where}:{node.lineno}: str.format precision"))
            elif (
                name == "format"
                and isinstance(node.func, ast.Name)
                and len(node.args) == 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _PRECISION_SPEC.search(node.args[1].value)
            ):
                hits.append((node.lineno, f"{where}:{node.lineno}: format() precision"))
    return [text for _, text in sorted(hits)]


def test_no_fixed_precision_formatting_in_report() -> None:
    files = sorted(REPORT.rglob("*.py"))
    assert REPORT / "numbers.py" in files
    assert [hit for path in files for hit in _fixed_precision_at(path, SRC)] == []


def test_the_human_renderings_show_every_fitted_value_as_the_formatter_text() -> None:
    """Markdown, HTML and notebook show only `render(format_value())`, its unit in the column.

    Every parameter and condition cell of the three renderings equals the text the formatter
    makes from the stored number and sigma; none shows the full-precision number instead. The
    grep gate above keeps fixed-precision formatting out of `spectrafit/report`; MCP is checked
    with its doors.
    """
    fit = gaussian_fit()
    stated = Condition(name="temperature", value=295.15, sigma=0.5, unit="K")
    subject = build_report(
        fit,
        title="doors",
        units=UNITS,
        conditions=(stated,),
        result_hash="sha256:" + "ab" * 32,
    )
    expected: dict[str, str] = {}
    for i, parameter in enumerate(fit.outcome.parameters):
        assert parameter.engine_sigma is not None
        unit = UNITS.get(parameter.name)
        text = render(
            format_value(parameter.value, _sigma(parameter.engine_sigma), unit=unit), "plusminus"
        )
        cells = in_cell(text, unit or "")
        expected[f"Parameters/{i}/value"], expected[f"Parameters/{i}/unit"] = cells
        assert repr(parameter.value) not in text
    expected["Conditions/0/text"] = render(
        format_value(295.15, StatedSigma(value=0.5), unit="K"), "plusminus"
    )
    html_facts, _ = facts_from_html(render_html(subject))
    found = (
        facts_from_markdown(render_markdown(subject)),
        html_facts,
        facts_from_notebook(render_notebook(subject)),
    )
    for facts in found:
        assert {key: facts[key] for key in expected} == expected


def test_the_gate_sees_planted_fixed_precision(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(
        "a = f'{x:.2f}'\n"
        "b = f'{x:.3e}'\n"
        "c = f'{x:.2g}'\n"
        "d = f'{x:.6g}'\n"
        "e = '%.2f' % x\n"
        "f = '%8.3e' % x\n"
        "g = '{:.1f}'.format(x)\n"
        "h = '{0:>8.3f}'.format(x)\n"
        "i = format(x, '.3f')\n"
        "j = f'{x:.{n}f}'\n"
        "k = round(x, 2)\n"
        "l = np.around(x, 2)\n"
        "m = np.format_float_positional(x, precision=2)\n"
    )
    hits = [hit.split(": ", 1)[1] for hit in _fixed_precision_at(planted, tmp_path)]
    assert hits == [
        "f-string precision",
        "f-string precision",
        "f-string precision",
        "f-string precision",
        "percent precision",
        "percent precision",
        "str.format precision",
        "str.format precision",
        "format() precision",
        "f-string precision",
        "round",
        "around",
        "format_float_positional",
    ]


def test_the_gate_lets_precision_free_formatting_pass(tmp_path: Path) -> None:
    clean = tmp_path / "clean.py"
    clean.write_text(
        "a = f'{x}'\nb = f'{x:>8}'\nc = format(d, 'f')\nd = '%d' % n\n"
        "e = f'{x:,}'\nf = '{:>4}'.format(x)\n"
    )
    assert _fixed_precision_at(clean, tmp_path) == []


# ---------------------------------------------------------------- machine output keeps everything


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def test_the_csv_export_never_calls_the_formatter() -> None:
    source = SRC / "project" / "csv_export.py"
    assert not any(name.startswith("spectrafit.report") for name in _imports(source))


def test_the_csv_export_keeps_full_precision_and_the_sigma_method() -> None:
    parameter = ParameterValue(
        name="g1.center",
        value=7112.123456789012,
        sigma=0.021345678901234,
        unit="eV",
        sigma_method="engine_covariance",
    )
    result = ModelledResult(
        parents=("sha256:" + "11" * 32,),
        parameters=(parameter,),
        operation=OperationRef(name="fit", digest=H0),
    )
    text = export_parameters_csv(result)
    (row,) = csv.DictReader(io.StringIO(text, newline=""))
    assert row["value"] == repr(parameter.value)
    assert row["sigma"] == repr(parameter.sigma)
    assert row["sigma_method"] == "engine_covariance"
    assert float(row["value"]) == parameter.value
    assert float(row["sigma"]) == parameter.sigma
    # the renderer shows fewer digits from the same numbers
    assert parameter.sigma is not None
    f = format_value(
        parameter.value, _sigma(parameter.sigma), unit=parameter.unit, exponent_window=(-2, 4)
    )
    assert render(f, "paren") == "7112.123(21) eV"
    assert row["value"] not in render(f, "paren")
    assert "sigma_method" in text.splitlines()[0].split(",")


@pytest.mark.parametrize("scalar", [np.float64, np.float32])
@pytest.mark.parametrize(
    "uncertainty", [Sigma(value=0.0987, method=METHOD), NoSigma(reason="at_bound")]
)
def test_a_numpy_scalar_formats_like_the_python_float_of_the_same_value(
    scalar: type[np.floating], uncertainty: Uncertainty
) -> None:
    value = cast("float", scalar(23.4567))  # numpy scalar on purpose; float32 is no float
    assert format_value(value, uncertainty) == format_value(float(value), uncertainty)


def test_a_stated_sigma_formats_like_one_with_a_method() -> None:
    bare = StatedSigma(value=0.0987)
    stated = format_value(23.4567, bare)
    assert stated == format_value(23.4567, _sigma(0.0987))
    assert render(stated, "paren") == "23.457(99)"


@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf")])
def test_a_stated_sigma_refuses_zero_negative_and_non_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        StatedSigma(value=bad)


def test_a_missing_sigma_shows_the_not_given_reason_like_a_stored_one() -> None:
    shown = format_value(101325.0, NotGiven(), unit="Pa")
    assert shown.sigma is None
    assert shown.note == "\u03c3 not available: not_given"
    assert shown.value == format_value(101325.0, NoSigma(reason="at_bound"), unit="Pa").value


def _tied_doublet_request() -> FitRequest:
    """Build the fit request of two Gaussians whose second amplitude is half the first (a tie).

    Returns:
        FitRequest: Its fit gives the derived height and area of ``b`` no sigma
            (``tied_dependency``).
    """
    x = np.linspace(-6.0, 6.0, 241)
    rng = np.random.default_rng(3)
    y = np.exp(-0.5 * ((x - 1) / 0.5) ** 2) + 0.5 * np.exp(-0.5 * ((x + 1) / 0.5) ** 2)
    y = y + rng.normal(0.0, 0.01, x.size)
    a = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=0.9),
        center=ParameterSpec(value=0.9),
        sigma=ParameterSpec(value=0.6, min=0.05),
    )
    b = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=0.45, vary=False),
        center=ParameterSpec(value=-0.9),
        sigma=ParameterSpec(value=0.6, min=0.05),
    )
    tie = RatioTie(target=b.ref.amplitude, source=a.ref.amplitude, factor=0.5)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.01,) * x.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return FitRequest(model=FitModel(components=(a, b), ties=(tie,)), data=data)


def _tied_doublet_report() -> Report:
    """Build the report of the tied doublet (`_tied_doublet_request`).

    Returns:
        Report: Its derived height and area of ``b`` have no sigma (``tied_dependency``).
    """
    return build_report(fit_spectrum(_tied_doublet_request()), title="tied doublet")


def test_a_derived_no_sigma_renders_its_reason_in_every_door() -> None:
    """A derived quantity without sigma shows its reason next to its value in every rendering.

    The tied amplitude of ``b`` gives its height and area ``tied_dependency``:
    Markdown, HTML and notebook show the value with the reason, and the JSON keeps the typed
    `NoSigma` with the same reason; 0 omissions.
    """
    report = _tied_doublet_report()
    rows = {row.name: row for row in report.derived}
    tied = [rows["b.height"], rows["b.area"]]
    assert all(row.sigma == NoSigma(reason="tied_dependency") for row in tied)

    for facts in (
        facts_from_markdown(render_markdown(report)),
        facts_from_html(render_html(report))[0],
        facts_from_notebook(render_notebook(report)),
    ):
        cells = [
            (facts[f"Derived quantities/{i}/value"], facts[f"Derived quantities/{i}/unit"])
            for i in range(len(report.derived))
        ]
        for row in tied:
            assert in_cell(row.text, row.unit) in cells
            assert row.text.endswith("(σ not available: tied_dependency)")
    loaded = json.loads(render_json(report))
    reasons = {entry["name"]: entry["sigma"].get("reason") for entry in loaded["derived"]}
    assert reasons["b.height"] == reasons["b.area"] == "tied_dependency"


class _PlantedRow(ResultRow):
    """A result row with one bare float added, which the walker must refuse.

    Attributes:
        bias (float): A number without sigma, reason or exemption.
    """

    bias: float = 0.25


def test_every_number_in_a_project_has_evidence_or_a_reason(tmp_path: Path) -> None:
    """Every number of a project's stored L2/L3 documents and report has evidence.

    The synthetic project runs read, regrid, despike, smooth, commit, fit (with T0 and the
    derived quantities), stores the L2 result and an L3 table, and reports with filters and
    figures (`tests.evidence_project`). The type-driven walker (`tests.evidence_walk`) visits
    every numeric field of every stored L2/L3 document, read back from the store, and of the
    report as built and as its JSON rendering reads back: 0 violations; every leaf is
    evidence (`Sigma`/`NoSigma` or a value beside one), of a declared exempt kind, or a
    baselined value/sigma pair. The baseline only shrinks: the pairs found equal it, so a pair
    fixed leaves a stale entry that fails here, and it holds at most `PAIR_CEILING` entries.
    A planted bare float in a result model fails the walker.
    """
    project = build_project(tmp_path / "project")
    documents = l2_l3(stored_documents(project.root))
    assert sorted(type(d).__name__ for d in documents) == ["DerivedTable", "ModelledResult"]
    rendered = Report.model_validate_json(render_json(project.report))
    assert rendered == project.report
    findings = [f for model in (*documents, project.report, rendered) for f in walk(model)]

    assert [f.path for f in findings if f.verdict == "violation"] == []
    assert {f.key for f in findings if f.verdict == "pair"} == PAIR_BASELINE
    assert len(PAIR_BASELINE) <= PAIR_CEILING
    evidence = {f.key for f in findings if f.verdict == "evidence"}
    assert {
        ("spectrafit.report.model.DerivedRow", "value"),
        ("spectrafit.project.uncertainty.Sigma", "value"),
        ("spectrafit.project.uncertainty.ParameterUncertainty", "estimate"),
    } <= evidence
    assert all(f.kind is not None for f in findings if f.verdict == "exempt")
    assert len(project.report.derived) == 3

    table = next(d for d in documents if isinstance(d, DerivedTable))
    planted = table.model_copy(update={"rows": (_PlantedRow(**table.rows[0].model_dump()),)})
    assert [(f.key, f.path) for f in walk(planted) if f.verdict == "violation"] == [
        ((f"{__name__}._PlantedRow", "bias"), "rows[0].bias")
    ]


def _reasoned_fit(reason: NoSigmaReason) -> FitResult:
    """Give the golden fit whose derived height has no sigma for a reason.

    Args:
        reason (NoSigmaReason): The reason.

    Returns:
        FitResult: The golden fit, its height a `NoSigma` with ``reason``, unconditional, and one
            planted warning, since the fit itself has none.
    """
    fit = gaussian_fit()
    height = fit.derived[0].model_copy(
        update={"sigma": NoSigma(reason=reason), "conditional_on": (), "confirmed_by": None}
    )
    warned = IdentifiabilityWarning(
        kind="likely_at_bound", parameters=(fit.outcome.parameters[0].name,), message="planted"
    )
    return fit.model_copy(update={"derived": (height, *fit.derived[1:]), "warnings": (warned,)})


class _PlantedReasonFit(Step):
    """A planted view whose output is the golden fit with a reason, for the CLI's text."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "planted_reason_fit"
    summary: ClassVar[str] = "Show the golden fit with a reason."
    output_model: ClassVar[type[BaseModel]] = FitResult
    effect: ClassVar[Effect] = "view"

    reason: NoSigmaReason

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FitResult:
        return _reasoned_fit(self.reason)


class _PlantedReasonReport(Step):
    """A planted view whose output is the report of that fit, for the CLI's text."""

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "planted_reason_report"
    summary: ClassVar[str] = "Show the report of the golden fit with a reason."
    output_model: ClassVar[type[BaseModel]] = Report
    effect: ClassVar[Effect] = "view"

    reason: NoSigmaReason

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Report:
        return build_report(_reasoned_fit(self.reason), title="reasons", units=UNITS)


def _cli_text(command: str, reason: NoSigmaReason, capsys: pytest.CaptureFixture[str]) -> str:
    """Run a planted reason view through the real CLI without ``--json`` and read its text.

    Args:
        command (str): The planted command.
        reason (NoSigmaReason): The reason given to it.
        capsys (pytest.CaptureFixture[str]): Captures the CLI's output.

    Returns:
        str: What the CLI wrote to standard output.
    """
    app = build_cli([_PlantedReasonFit, _PlantedReasonReport])
    code = run_cli(app, ["report", command, "--reason", reason])
    captured = capsys.readouterr()
    assert (code, captured.err) == (exit_codes.OK, "")
    return captured.out


@pytest.mark.parametrize("reason", get_args(NoSigmaReason.__value__))
def test_every_no_sigma_reason_of_a_derived_quantity_reaches_the_cli_text_next_to_its_value(
    reason: NoSigmaReason, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI's plain text puts each derived quantity's `NoSigma` reason on its own line.

    The golden fit with the height's reason, and its report, through the real ``sf`` without
    ``--json``: after the porcelain line each parameter and derived quantity has one line
    ``<name>: <text>``, the level of the background follows its intercept in the fit's text, and
    the height's ends with ``(sigma not available: <reason>)``, sigma as
    the Greek letter: 0 omissions over the closed set of reasons (CLI text).
    """
    fit = _reasoned_fit(reason)
    report = build_report(fit, title="reasons", units=UNITS)
    note = f"(σ not available: {reason})"
    (level,) = background_levels(fit)
    assert fit.outcome.parameters[-1].name == level.intercept
    assert [w.kind for w in fit.shown_warnings] == ["likely_at_bound"]
    warnings = ["warnings", *(f"  {w.kind}: {w.message}" for w in fit.shown_warnings)]
    expected = {
        "planted-reason-report": [
            "parameters",
            *(
                f"  {row.name}: {row.text}; dependency: {row.dependency_text}"
                for row in report.parameters
            ),
            "derived",
            *(f"  {row.name}: {row.text}" for row in report.derived),
            *warnings,
        ],
        "planted-reason-fit": [
            "parameters",
            *(f"  {name}: {text}" for name, text in _fit_parameter_texts(fit)),
            f"  {level.label}: {level.text}",
            "derived",
            *(f"  {d.name}: {derived_text(d)}" for d in fit.derived),
            *_statistics_lines(fit),
            *warnings,
        ],
    }
    for command, lines in expected.items():
        out = _cli_text(command, reason, capsys).splitlines()
        assert out[0].startswith(f"report {command}: done"), command
        assert out[1:] == lines, command
        height = next(line for line in out if line.startswith(f"  {fit.derived[0].name}: "))
        assert height.endswith(note), command


@pytest.mark.parametrize("reason", get_args(NoSigmaReason.__value__))
def test_every_no_sigma_reason_of_a_parameter_reaches_the_cli_text_next_to_its_value(
    reason: NoSigmaReason,
) -> None:
    """The CLI text of a fit puts a parameter's `NoSigma` reason on that parameter's line.

    The golden fit's first parameter is given the reason in the fit's sigma policy; its line
    ``<name>: <text>`` ends with ``(sigma not available: <reason>)``, sigma as the Greek letter:
    0 omissions over the closed set of reasons (CLI text, parameters). A report's
    parameter lines are its own row texts, written as they are.
    """
    fit = gaussian_fit()
    first, *rest = fit.sigmas.parameters
    withheld = first.model_copy(update={"sigma": NoSigma(reason=reason), "conditional_on": ()})
    sigmas = fit.sigmas.model_copy(update={"parameters": (withheld, *rest), "held": ()})
    lines = _number_lines(fit.model_copy(update={"sigmas": sigmas}))
    line = next(line for line in lines if line.startswith(f"  {first.name}: "))
    note = f"(\u03c3 not available: {reason}); dependency: not available ({reason})"
    assert line.endswith(note)


def test_the_cli_text_names_the_held_parameters_a_derived_sigma_is_conditional_on() -> None:
    """A conditional derived sigma keeps its mark in the CLI text, as in the notebook view.

    The fit's and the report's line of the height end with ``(conditional on <amplitude>)``;
    the other quantities carry no mark, and an output that is neither a fit nor a report
    writes no number lines.
    """
    fit = gaussian_fit()
    amplitude = fit.outcome.parameters[0].name
    held = fit.derived[0].model_copy(update={"conditional_on": (amplitude,)})
    edited = fit.model_copy(update={"derived": (held, *fit.derived[1:])})
    report = build_report(edited, title="held", units=UNITS)
    for output in (edited, report):
        lines = _number_lines(output)
        derived = lines[lines.index("derived") + 1 :]
        assert derived[0].endswith(f" (conditional on {amplitude})")
        assert [line for line in derived if "conditional on" in line] == derived[:1]
    assert _number_lines(edited.outcome) == []


def _fit_parameter_texts(fit: FitResult) -> list[tuple[str, str]]:
    """Give each parameter of a fit with the text the command line and the notebook show for it.

    Args:
        fit (FitResult): The fit.

    Returns:
        list[tuple[str, str]]: Name and `parameter_text` of each parameter, as in the report, and
            how strongly it depends on the others, model order.
    """
    units = fit.parameter_units
    depends = parameter_dependencies(fit)
    texts: list[tuple[str, str]] = []
    for p, entry in zip(fit.outcome.parameters, depends, strict=True):
        text = parameter_text(p.value, fit.sigmas.of(p.name), units.get(p.name, ""))
        texts.append((p.name, f"{text}; dependency: {dependency_text(entry)}"))
    return texts


@pytest.mark.parametrize("reason", get_args(NoSigmaReason.__value__))
def test_every_no_sigma_reason_of_a_derived_quantity_renders_next_to_its_value_everywhere(
    reason: NoSigmaReason,
) -> None:
    """Each `NoSigma` reason of a derived quantity is shown next to its value in every rendering.

    The height of the golden peak is given the reason; Markdown, HTML, the notebook rendering
    of the report, the notebook views of the report and of the fit show the value with
    ``(sigma not available: <reason>)``, sigma as the Greek letter, the JSON keeps the typed
    `NoSigma`, and the report's ``parameters.csv`` states the reason in ``sigma_withheld`` with
    an empty sigma: 0 omissions for each of the closed set's reasons.
    """
    edited = _reasoned_fit(reason)
    height = edited.derived[0]
    report = build_report(edited, title="reasons", units=UNITS)
    row = report.derived[0]
    note = f"(σ not available: {reason})"
    assert row.text.endswith(note)
    assert row.value == height.value

    for facts in (
        facts_from_markdown(render_markdown(report)),
        facts_from_html(render_html(report))[0],
        facts_from_notebook(render_notebook(report)),
    ):
        cells = (facts["Derived quantities/0/value"], facts["Derived quantities/0/unit"])
        assert cells == in_cell(row.text, row.unit)
        assert cells[0].endswith(note)
    for shown in (mime_bundle(report), mime_bundle(edited)):
        assert shown is not None
        assert note in shown.plain
        assert html.escape(note) in shown.html
    loaded = json.loads(render_json(report))
    assert loaded["derived"][0]["sigma"]["reason"] == reason
    assert loaded["derived"][0]["text"] == row.text
    derived = next(
        r for r in csv.DictReader(io.StringIO(parameters_csv(report))) if r["record"] == "derived"
    )
    assert (derived["sigma"], derived["sigma_withheld"]) == ("", reason)


_DOOR_TITLE = "tied doublet"


def _door_reports(request_file: Path, capsys: pytest.CaptureFixture[str]) -> dict[str, Report]:
    """Build the report of one request through each door: library, CLI, MCP and notebook.

    The CLI runs the real ``sf`` application on the request as an ``@file`` and reads the report
    from standard output; the MCP door calls the generated view tool through the in-memory
    client; the notebook door calls the facade; the library runs the step itself.

    Args:
        request_file (Path): The request, written as JSON.
        capsys (pytest.CaptureFixture[str]): Captures the CLI's output.

    Returns:
        dict[str, Report]: The report of each door, by door name.
    """
    request = FitRequest.model_validate_json(request_file.read_text(encoding="utf-8"))
    args = ["report", "build-report", "--request", f"@{request_file}", "--title", _DOOR_TITLE]
    code = run_cli(cli_app, [*args, "--json"])
    captured = capsys.readouterr()
    assert (code, captured.err) == (exit_codes.OK, "")
    step = {"request": json.loads(request.model_dump_json()), "title": _DOOR_TITLE}

    async def call() -> Report:
        async with Client(build_server(), mode="auto") as client:
            result = await client.call_tool("report_build_report", {"step": step})
            return Report.model_validate(result.structured_content)

    return {
        "library": ReportBuild(request=request, title=_DOOR_TITLE).run(),
        "cli": Report.model_validate_json(captured.out),
        "mcp": asyncio.run(call()),
        "notebook": spectrafit.build_report(request=request, title=_DOOR_TITLE),
    }


def _door_text(request_file: Path, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Build the report of one request through the real ``sf`` and read its plain text.

    Args:
        request_file (Path): The request, written as JSON.
        capsys (pytest.CaptureFixture[str]): Captures the CLI's output.

    Returns:
        list[str]: The lines the CLI wrote to standard output without ``--json``.
    """
    args = ["report", "build-report", "--request", f"@{request_file}", "--title", _DOOR_TITLE]
    code = run_cli(cli_app, args)
    captured = capsys.readouterr()
    assert (code, captured.err) == (exit_codes.OK, "")
    return captured.out.splitlines()


def test_a_derived_no_sigma_reaches_the_library_cli_mcp_and_notebook_doors_with_its_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every door's report gives each derived number a `Sigma` or a `NoSigma` shown with its reason.

    The tied doublet through the library, the CLI, the MCP server and the notebook facade:
    each report records its door, holds the same six derived rows, 0 of them NaN or bare,
    and the two the tie withholds carry ``tied_dependency``, whose text ends with the reason
    in the report's Markdown and in the notebook view of it; the CLI's plain text, without
    ``--json``, ends with one ``<name>: <text>`` line per derived row and the line on the
    repeats from other starts.
    """
    request_file = tmp_path / "request.json"
    request_file.write_text(_tied_doublet_request().model_dump_json(), encoding="utf-8")
    reports = _door_reports(request_file, capsys)
    text = _door_text(request_file, capsys)
    assert text[text.index("derived") + 1 :] == [
        *(f"  {row.name}: {row.text}" for row in reports["cli"].derived),
        (
            "other starts: 8 other starts found nothing clearly better. "
            "In tests this missed about one wrong fit in six"
        ),
    ]
    assert {name: report.door.door for name, report in reports.items()} == {
        name: name for name in reports
    }
    first = reports["library"].derived
    assert len(first) == 6
    for door, report in reports.items():
        assert report.derived == first, door
        for row in report.derived:
            assert isinstance(row.sigma, Sigma | NoSigma), door
            assert row.value is None or math.isfinite(row.value), door
        withheld = [row for row in report.derived if isinstance(row.sigma, NoSigma)]
        assert sorted(row.quantity for row in withheld) == ["area", "height"], door
        bundle = mime_bundle(report)
        assert bundle is not None
        markdown = facts_from_markdown(render_markdown(report))
        for position, row in enumerate(report.derived):
            at = f"Derived quantities/{position}"
            cells = (markdown[f"{at}/value"], markdown[f"{at}/unit"])
            assert cells == in_cell(row.text, row.unit), door
        for row in withheld:
            assert row.sigma == NoSigma(reason="tied_dependency")
            assert row.text.endswith("(σ not available: tied_dependency)")
            assert row.text in bundle.plain, door
