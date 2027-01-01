"""The criterion functions of the coverage gate, called with hand-built inputs.

The coverage gate holds the bounds a release has to meet (`spectrafit.synthetic.gate`). A green run
of this file says nothing about its verdict.

`tests/test_coverage_gate.py` runs the whole gate. This file calls the private criterion
functions of `spectrafit.synthetic.gate` directly with small, exact inputs, so every edge of
a band, every rounding and every counting rule is pinned by one value:

- the integer coverage band and its argument checks (`coverage_count_band`);
- bias over SD, relative bias, coverage and pull SD of one bands row (`_bands_results`),
  with values that sit exactly on a bound;
- the wrong-minimum signal rate, the warn signal rate and the per-kind floors;
- the signal rates reported per kind, the interval cover test and the noise variance.

Oracles: hand arithmetic only. Where a value must sit exactly on a bound, the inputs are
binary-exact (for example five estimates ``truth + 0.5 +- 5`` have a bias of 0.5 and a sample SD
of 5, so ``bias / SD`` is the double 0.1). v1 SpectraFit is never an oracle.
"""

import logging
import math
from collections.abc import Sequence
from typing import Final, get_args

import numpy as np
import pytest

from spectrafit.synthetic import gate as gate_module
from spectrafit.synthetic import generate
from spectrafit.synthetic.gate import (
    CASES,
    GATE_LEVELS,
    METHOD_T0_CURRENT,
    CaseName,
    Criterion,
    CriterionResult,
    GateCase,
    GateError,
    GateIntervalEstimate,
    GateParameterInterval,
    MethodOutput,
    MethodRow,
    SignalKind,
    SignalRate,
    _bands_results,
    _bias_over_sd,
    _covers,
    _crit,
    _kinds_of,
    _nominal_kinds,
    _Record,
    _signal_rates,
    _variance,
    _warn_results,
    _wrong_minimum_results,
    case_spec,
    case_truth,
    coverage_count_band,
)
from spectrafit.synthetic.gate_cases import CaseInputs, _case_inputs

ROW: Final = MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute")
CASE_BY_NAME: Final[dict[CaseName, GateCase]] = {c.name: c for c in CASES}
N_BAND: Final = 100
G1_AMPLITUDE: Final = case_truth("G1")[1].name
G4_BACKGROUND: Final = case_truth("G4")[0].name
G5_BACKGROUND: Final = case_truth("G5")[0].name
D3_BOWL: Final = case_truth("D3")[0].name

type Levels = tuple[GateParameterInterval, GateParameterInterval]


def _iv(
    name: str,
    estimate: float,
    *,
    sigma: float | None = None,
    ends: tuple[float | None, float | None] = (None, None),
    at_bound: tuple[bool, bool] = (False, False),
) -> GateParameterInterval:
    """Build one parameter interval.

    Args:
        name (str): Qualified parameter name.
        estimate (float): The point estimate.
        sigma (float | None): The standard error.
        ends (tuple[float | None, float | None]): The lower and the upper end.
        at_bound (tuple[bool, bool]): Whether the lower and the upper end sit at a bound.

    Returns:
        GateParameterInterval: The interval.
    """
    return GateParameterInterval(
        name=name,
        estimate=estimate,
        sigma=sigma,
        lower=ends[0],
        upper=ends[1],
        lower_at_bound=at_bound[0],
        upper_at_bound=at_bound[1],
    )


def _output(levels: Levels | None = None, signals: tuple[SignalKind, ...] = ()) -> MethodOutput:
    """Build a method output with one parameter per level, or none.

    Args:
        levels (Levels | None): The parameter at the 68 % and the 95 % level; None gives
            outputs without any parameter.
        signals (tuple[SignalKind, ...]): The signals, sorted and unique.

    Returns:
        MethodOutput: The output.
    """
    parameters: tuple[tuple[GateParameterInterval, ...], tuple[GateParameterInterval, ...]] = (
        ((), ()) if levels is None else ((levels[0],), (levels[1],))
    )
    return MethodOutput(
        estimates=tuple(
            GateIntervalEstimate(method=METHOD_T0_CURRENT, level=level, parameters=found)
            for level, found in zip(GATE_LEVELS, parameters, strict=True)
        ),
        signals=signals,
    )


def _record(
    case: CaseName,
    output: MethodOutput | None,
    *,
    chi2_excess: float | None = None,
    delta_chi2: float | None = None,
) -> _Record:
    """Build the record of one replicate.

    Args:
        case (CaseName): The case.
        output (MethodOutput | None): The method output; None when the replicate raised.
        chi2_excess (float | None): Endpoint chi2 minus chi2 of the truth.
        delta_chi2 (float | None): Endpoint chi2 minus reference chi2.

    Returns:
        _Record: The record of replicate 0 on the absolute row.
    """
    return _Record(
        case=case,
        row=ROW,
        replicate=0,
        output=output,
        exception_type="RuntimeError" if output is None else None,
        chi2_excess=chi2_excess,
        delta_chi2=delta_chi2,
    )


def _bands(
    case: CaseName, target: str, replicates: Sequence[Levels | None]
) -> dict[tuple[str, Criterion], CriterionResult]:
    """Judge a bands case where only ``target`` has intervals.

    Args:
        case (CaseName): The case; its other parameters have no interval in any replicate.
        target (str): The qualified parameter name that the records carry.
        replicates (Sequence[Levels | None]): One entry per replicate; None is a replicate
            that raised.

    Returns:
        dict[tuple[str, Criterion], CriterionResult]: The results of ``target`` by criterion.
    """
    records = [_record(case, None if levels is None else _output(levels)) for levels in replicates]
    results, _ = _bands_results(CASE_BY_NAME[case], ROW, records)
    return {(r.parameter, r.criterion): r for r in results if r.parameter == target}


def _both_levels(
    name: str, estimate: float, *, sigma: float | None = None, shift: float = 0.0
) -> Levels:
    """Build a replicate whose interval at each level is ``estimate -+ 1``.

    Args:
        name (str): The parameter.
        estimate (float): The point estimate at the 68 % level.
        sigma (float | None): The standard error.
        shift (float): Added to the estimate and the ends at the 95 % level.

    Returns:
        Levels: The two intervals.
    """
    return (
        _iv(name, estimate, sigma=sigma, ends=(estimate - 1.0, estimate + 1.0)),
        _iv(
            name,
            estimate + shift,
            sigma=sigma,
            ends=(estimate + shift - 1.0, estimate + shift + 1.0),
        ),
    )


def _ends(truth: float, *, covering: bool) -> tuple[float, float]:
    """Return the ends of an interval that covers the truth, or one that lies above it.

    Args:
        truth (float): The true value.
        covering (bool): Whether the interval covers the truth.

    Returns:
        tuple[float, float]: ``truth -+ 1``, or ``truth + 1.5`` to ``truth + 3``.
    """
    return (truth - 1.0, truth + 1.0) if covering else (truth + 1.5, truth + 3.0)


def _covering_replicates(name: str, truth: float, cover68: int, cover95: int) -> list[Levels]:
    """Build `N_BAND` replicates of which the first ones cover the truth at each level.

    Args:
        name (str): The parameter.
        truth (float): The true value.
        cover68 (int): How many replicates cover the truth at the 68 % level.
        cover95 (int): How many cover it at the 95 % level.

    Returns:
        list[Levels]: The replicates; a covering interval is ``truth -+ 1``, a missing one
            ``truth + 2 -+ 1``.
    """
    return [
        (
            _iv(
                name,
                truth,
                ends=_ends(truth, covering=i < cover68),
            ),
            _iv(
                name,
                truth,
                ends=_ends(truth, covering=i < cover95),
            ),
        )
        for i in range(N_BAND)
    ]


@pytest.mark.parametrize(
    ("n", "low", "high", "expected"),
    [
        (10, 0.0, 0.5, (0, 5)),
        (10, 0.5, 0.5, (5, 5)),
        (10, 0.5, 1.0, (5, 10)),
        (10, 0.0, 1.0, (0, 10)),
        (1, 0.64, 0.73, (1, 0)),
        (500, 0.64, 0.73, (320, 365)),
        (500, 0.93, 0.97, (465, 485)),
    ],
)
def test_count_band_edges_and_closed_ends(
    n: int, low: float, high: float, expected: tuple[int, int]
) -> None:
    assert coverage_count_band(n, low, high) == expected


@pytest.mark.parametrize(
    ("n", "low", "high"),
    [
        (0, 0.64, 0.73),
        (-3, 0.64, 0.73),
        (10, 0.73, 0.64),
        (10, -0.1, 0.5),
        (10, 0.5, 1.5),
        (10, 0.5, 1.0000001),
        (10, 1.5, 2.0),
    ],
)
def test_count_band_rejects_each_bad_argument_with_a_stated_problem(
    n: int, low: float, high: float
) -> None:
    with pytest.raises(GateError) as caught:
        coverage_count_band(n, low, high)
    assert caught.value.problem == f"cannot band n = {n} with [{low}, {high}]"
    assert caught.value.next_step == "pass n >= 1 and 0 <= low <= high <= 1"
    assert str(caught.value) == (
        f"cannot band n = {n} with [{low}, {high}]. "
        "Next step: pass n >= 1 and 0 <= low <= high <= 1."
    )


@pytest.mark.parametrize(
    ("case", "read", "kinds"),
    [
        ("T1", "E1", {"arctan_step", "gaussian", "linear"}),
        ("E1", "E1", {"arctan_step", "gaussian", "linear"}),
        ("G1", "G1", {"constant", "gaussian"}),
        ("Q1", "Q1", {"lorentzian", "quadratic"}),
    ],
)
def test_nominal_kinds_read_the_inputs_of_the_case_and_t1_reads_e1(
    monkeypatch: pytest.MonkeyPatch, case: CaseName, read: CaseName, kinds: set[str]
) -> None:
    asked: list[CaseName] = []

    def spy(name: CaseName) -> CaseInputs:
        asked.append(name)
        return _case_inputs(name)

    monkeypatch.setattr(gate_module, "_case_inputs", spy)
    assert _nominal_kinds(case) == frozenset(kinds)
    assert asked == [read]


def test_the_t1_template_has_the_component_kinds_of_e1() -> None:
    """The shortcut of `_nominal_kinds` holds: T1's fitted template keeps E1's kinds."""
    assert _kinds_of(_case_inputs("T1")[1]) == _kinds_of(_case_inputs("E1")[1])


@pytest.mark.parametrize("criterion", get_args(Criterion.__value__))
def test_only_the_wrong_minimum_rate_is_marked_proposed(criterion: Criterion) -> None:
    result = _crit("row", "G1", "p", criterion, "bound", value=None, n=0, passed=True)
    expected = "proposed" if criterion == "wrong_minimum_signal_rate" else "stated"
    assert result.status == expected


def test_crit_carries_every_field_through() -> None:
    result = _crit(
        "t0_current/scaled",
        "D2",
        "*",
        "signal_kind_floor",
        "count >= 3",
        value=0.25,
        n=12,
        passed=False,
        count=3,
        kind="no_sigma",
        diagnostic=True,
        intervals=11,
        at_bound=2,
    )
    assert result == CriterionResult(
        method_row="t0_current/scaled",
        case="D2",
        parameter="*",
        criterion="signal_kind_floor",
        kind="no_sigma",
        value=0.25,
        count=3,
        n=12,
        bound="count >= 3",
        passed=False,
        diagnostic=True,
        status="stated",
        intervals=11,
        at_bound=2,
    )


def test_bias_over_sd_uses_the_sample_sd_and_the_signed_bias() -> None:
    value = _bias_over_sd(np.array([10.0, 12.0]), 10.0)
    assert value == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)
    below = _bias_over_sd(np.array([10.0, 12.0]), 12.0)
    assert below == pytest.approx(-1.0 / math.sqrt(2.0), rel=1e-12)


def test_bias_over_sd_of_identical_estimates_is_none() -> None:
    assert _bias_over_sd(np.array([3.0, 3.0, 3.0]), 1.0) is None
    assert _bias_over_sd(np.array([3.0, 3.0]), 3.0) is None


@pytest.mark.parametrize(
    ("truth", "lower", "upper", "covers"),
    [
        (1.0, 1.0, 2.0, True),
        (2.0, 1.0, 2.0, True),
        (1.5, 1.0, 2.0, True),
        (0.999, 1.0, 2.0, False),
        (2.001, 1.0, 2.0, False),
    ],
)
def test_an_interval_covers_its_closed_ends(
    truth: float, lower: float, upper: float, *, covers: bool
) -> None:
    assert _covers(_iv("p", 1.5, ends=(lower, upper)), truth) is covers


@pytest.mark.parametrize(("lower", "upper"), [(None, 2.0), (1.0, None), (None, None)])
def test_an_interval_with_a_missing_end_does_not_cover(
    lower: float | None, upper: float | None
) -> None:
    assert _covers(_iv("p", 1.5, ends=(lower, upper)), 1.5) is False


def test_bias_over_sd_is_read_from_the_68_percent_estimates() -> None:
    replicates = [_both_levels(G1_AMPLITUDE, e, shift=1000.0) for e in (100.0, 102.0)]
    results = _bands("G1", G1_AMPLITUDE, replicates)
    bias = results[G1_AMPLITUDE, "bias_over_sd"]
    assert bias.value == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)
    assert bias.n == 2
    assert bias.passed is False
    assert bias.bound == "|bias| <= 0.1 SD_emp"
    assert bias.status == "stated"
    assert bias.diagnostic is False
    assert bias.method_row == "t0_current/absolute"
    assert bias.case == "G1"


def test_bias_over_sd_sitting_exactly_on_its_bound_passes() -> None:
    estimates = (95.5, 95.5, 105.5, 105.5, 100.5)
    results = _bands("G1", G1_AMPLITUDE, [_both_levels(G1_AMPLITUDE, e) for e in estimates])
    bias = results[G1_AMPLITUDE, "bias_over_sd"]
    assert bias.value == 0.1
    assert bias.n == 5
    assert bias.passed is True


def test_bias_just_beyond_its_bound_fails() -> None:
    estimates = (96.0, 96.0, 106.0, 106.0, 101.0)
    results = _bands("G1", G1_AMPLITUDE, [_both_levels(G1_AMPLITUDE, e) for e in estimates])
    bias = results[G1_AMPLITUDE, "bias_over_sd"]
    assert bias.value is not None
    assert bias.value > 0.1
    assert bias.passed is False


def test_two_replicates_are_enough_for_bias_and_pull() -> None:
    replicates = [_both_levels(G1_AMPLITUDE, e, sigma=1.0) for e in (99.0, 102.0)]
    results = _bands("G1", G1_AMPLITUDE, replicates)
    bias = results[G1_AMPLITUDE, "bias_over_sd"]
    pull = results[G1_AMPLITUDE, "pull_sd"]
    assert bias.value == pytest.approx(0.5 / (3.0 / math.sqrt(2.0)), rel=1e-12)
    assert bias.n == 2
    assert pull.value == pytest.approx(3.0 / math.sqrt(2.0), rel=1e-12)
    assert pull.n == 2
    assert pull.bound == "[0.9, 1.1]"


def test_one_replicate_gives_no_bias_and_no_pull() -> None:
    results = _bands("G1", G1_AMPLITUDE, [_both_levels(G1_AMPLITUDE, 101.0, sigma=1.0)])
    bias = results[G1_AMPLITUDE, "bias_over_sd"]
    pull = results[G1_AMPLITUDE, "pull_sd"]
    assert (bias.value, bias.n, bias.passed) == (None, 1, False)
    assert (pull.value, pull.n, pull.passed) == (None, 1, False)
    relative = results[G1_AMPLITUDE, "relative_bias"]
    assert relative.value == pytest.approx(0.01, rel=1e-12)
    assert relative.n == 1


def test_a_replicate_without_a_sigma_is_left_out_of_the_pull() -> None:
    replicates = [
        _both_levels(G1_AMPLITUDE, 99.0, sigma=1.0),
        _both_levels(G1_AMPLITUDE, 101.0),
        _both_levels(G1_AMPLITUDE, 102.0, sigma=1.0),
    ]
    results = _bands("G1", G1_AMPLITUDE, replicates)
    assert results[G1_AMPLITUDE, "bias_over_sd"].n == 3
    assert results[G1_AMPLITUDE, "pull_sd"].n == 2


@pytest.mark.parametrize(
    ("edge", "passed"),
    [(0.9, True), (1.0, True), (1.1, True), (0.89, False), (1.11, False)],
)
def test_pull_sd_band_is_closed_at_both_ends(edge: float, *, passed: bool) -> None:
    estimates = (-edge, -edge, edge, edge, 0.0)
    replicates = [_both_levels(D3_BOWL, e, sigma=1.0) for e in estimates]
    pull = _bands("D3", D3_BOWL, replicates)[D3_BOWL, "pull_sd"]
    assert pull.n == 5
    assert pull.value == pytest.approx(edge, rel=1e-12)
    assert pull.passed is passed


def test_pull_sd_exactly_on_each_band_end_is_exact() -> None:
    for edge in (0.9, 1.1):
        estimates = (-edge, -edge, edge, edge, 0.0)
        replicates = [_both_levels(D3_BOWL, e, sigma=1.0) for e in estimates]
        pull = _bands("D3", D3_BOWL, replicates)[D3_BOWL, "pull_sd"]
        assert pull.value == edge


def test_relative_bias_sitting_exactly_on_its_bound_passes() -> None:
    replicates = [_both_levels(G1_AMPLITUDE, e) for e in (100.0, 102.0)]
    relative = _bands("G1", G1_AMPLITUDE, replicates)[G1_AMPLITUDE, "relative_bias"]
    assert relative.value == 0.01
    assert relative.n == 2
    assert relative.passed is True
    assert relative.bound == "|bias/truth| <= 0.01"
    assert relative.criterion == "relative_bias"


def test_relative_bias_beyond_its_bound_fails_and_keeps_its_sign() -> None:
    replicates = [_both_levels(G1_AMPLITUDE, e) for e in (98.0, 98.5)]
    relative = _bands("G1", G1_AMPLITUDE, replicates)[G1_AMPLITUDE, "relative_bias"]
    assert relative.value == pytest.approx(-0.0175, rel=1e-12)
    assert relative.passed is False


def test_no_relative_bias_at_a_signal_to_noise_of_exactly_50(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # the bias criterion applies above the S/N boundary; G4 sits exactly on it
    caplog.set_level(logging.INFO, logger="spectrafit.synthetic.gate")
    replicates = [_both_levels(G4_BACKGROUND, e) for e in (5.0, 5.2)]
    results = _bands("G4", G4_BACKGROUND, replicates)
    assert (G4_BACKGROUND, "relative_bias") not in results
    assert results[G4_BACKGROUND, "bias_over_sd"].n == 2
    messages = [r.getMessage() for r in caplog.records if r.name == "spectrafit.synthetic.gate"]
    assert f"t0_current/absolute G4 {G4_BACKGROUND}: no relative-bias clause (S/N 50, truth 5)" in (
        messages
    )


def test_no_relative_bias_below_a_signal_to_noise_of_50_and_the_log_says_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="spectrafit.synthetic.gate")
    replicates = [_both_levels(G5_BACKGROUND, e) for e in (2.0, 2.1)]
    results = _bands("G5", G5_BACKGROUND, replicates)
    assert (G5_BACKGROUND, "relative_bias") not in results
    messages = [r.getMessage() for r in caplog.records if r.name == "spectrafit.synthetic.gate"]
    expected = f"t0_current/absolute G5 {G5_BACKGROUND}: no relative-bias clause (S/N 4, truth 2)"
    assert expected in messages
    assert len(messages) == 4


def test_no_relative_bias_for_a_truth_of_zero() -> None:
    replicates = [_both_levels(D3_BOWL, e) for e in (0.1, 0.2)]
    results = _bands("D3", D3_BOWL, replicates)
    assert (D3_BOWL, "relative_bias") not in results
    assert results[D3_BOWL, "bias_over_sd"].n == 2


@pytest.mark.parametrize(("covering", "passed"), [(63, False), (64, True), (73, True), (74, False)])
def test_coverage_68_band_is_closed_at_both_integer_ends(covering: int, *, passed: bool) -> None:
    replicates = _covering_replicates(G1_AMPLITUDE, 100.0, covering, 0)
    result = _bands("G1", G1_AMPLITUDE, list(replicates))[G1_AMPLITUDE, "coverage_68"]
    assert result.count == covering
    assert result.value == covering / N_BAND
    assert result.n == N_BAND
    assert result.passed is passed
    assert result.bound == "[0.64, 0.73]"
    assert (result.intervals, result.at_bound) == (N_BAND, 0)


@pytest.mark.parametrize(("covering", "passed"), [(92, False), (93, True), (97, True), (98, False)])
def test_coverage_95_band_is_closed_at_both_integer_ends(covering: int, *, passed: bool) -> None:
    replicates = _covering_replicates(G1_AMPLITUDE, 100.0, 0, covering)
    result = _bands("G1", G1_AMPLITUDE, list(replicates))[G1_AMPLITUDE, "coverage_95"]
    assert result.count == covering
    assert result.value == covering / N_BAND
    assert result.n == N_BAND
    assert result.passed is passed
    assert result.bound == "[0.93, 0.97]"
    assert (result.intervals, result.at_bound) == (N_BAND, 0)


def test_coverage_keeps_every_replicate_in_the_denominator_and_counts_the_population() -> None:
    covering = _iv(G1_AMPLITUDE, 100.0, ends=(99.0, 101.0))
    at_bound = _iv(G1_AMPLITUDE, 100.0, ends=(99.0, 101.0), at_bound=(True, False))
    missing = _iv(G1_AMPLITUDE, 100.0, ends=(105.0, 106.0), at_bound=(False, True))
    open_end = _iv(G1_AMPLITUDE, 100.0, ends=(None, 101.0))
    replicates: list[Levels | None] = [
        (covering, covering),
        (at_bound, at_bound),
        (missing, missing),
        (open_end, open_end),
        None,
    ]
    records = [_record("G1", None if r is None else _output(r)) for r in replicates]
    results, counts = _bands_results(CASE_BY_NAME["G1"], ROW, records)
    for criterion in ("coverage_68", "coverage_95"):
        (result,) = [r for r in results if r.parameter == G1_AMPLITUDE and r.criterion == criterion]
        assert result.count == 2
        assert result.n == 5
        assert result.value == 0.4
        assert result.intervals == 3
        assert result.at_bound == 2
        assert result.passed is False
    kept = [c for c in counts if c.parameter == G1_AMPLITUDE]
    assert [(c.level, c.n_at_bound, c.n_covering) for c in kept] == [
        (GATE_LEVELS[0], 2, 1),
        (GATE_LEVELS[1], 2, 1),
    ]
    assert all(c.method_row == "t0_current/absolute" and c.case == "G1" for c in kept)


def test_a_bands_row_without_replicates_has_no_values_and_fails() -> None:
    results, counts = _bands_results(CASE_BY_NAME["G1"], ROW, [])
    assert len(counts) == 8
    assert all(c.n_at_bound == 0 and c.n_covering == 0 for c in counts)
    assert [r.criterion for r in results if r.parameter == G1_AMPLITUDE] == [
        "bias_over_sd",
        "relative_bias",
        "coverage_68",
        "coverage_95",
        "pull_sd",
    ]
    for result in results:
        assert result.value is None
        assert result.n == 0
        assert result.passed is False
        if result.criterion in {"coverage_68", "coverage_95"}:
            assert (result.count, result.intervals, result.at_bound) == (0, 0, 0)


def _coverage_with_bands(
    monkeypatch: pytest.MonkeyPatch, band: tuple[float, float], replicates: Sequence[Levels | None]
) -> list[CriterionResult]:
    """Judge the coverage of G1 under one band at both levels.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the gate's coverage bands.
        band (tuple[float, float]): The band used at both levels.
        replicates (Sequence[Levels | None]): The replicates of the amplitude.

    Returns:
        list[CriterionResult]: The 68 % and the 95 % coverage result of the amplitude.
    """
    monkeypatch.setattr(gate_module, "COVERAGE_BANDS", (band, band))
    results = _bands("G1", G1_AMPLITUDE, replicates)
    return [results[G1_AMPLITUDE, "coverage_68"], results[G1_AMPLITUDE, "coverage_95"]]


def test_no_replicate_never_passes_even_a_band_that_admits_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = _coverage_with_bands(monkeypatch, (0.0, 1.0), [])
    assert [(r.value, r.count, r.n, r.passed) for r in results] == [(None, 0, 0, False)] * 2


def test_one_replicate_passes_a_band_that_admits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    covering = _iv(G1_AMPLITUDE, 100.0, ends=(99.0, 101.0))
    results = _coverage_with_bands(monkeypatch, (0.0, 1.0), [(covering, covering)])
    assert [(r.value, r.count, r.n, r.passed) for r in results] == [(1.0, 1, 1, True)] * 2


def test_one_replicate_is_judged_against_a_band_of_one_replicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    covering = _iv(G1_AMPLITUDE, 100.0, ends=(99.0, 101.0))
    results = _coverage_with_bands(monkeypatch, (0.5, 0.5), [(covering, covering)])
    assert [(r.value, r.count, r.n, r.passed) for r in results] == [(1.0, 1, 1, False)] * 2


def test_the_diagnostic_flag_reaches_every_result() -> None:
    records = [_record("G1", _output(_both_levels(G1_AMPLITUDE, 100.0, sigma=1.0)))]
    marked, _ = _bands_results(CASE_BY_NAME["G1"], ROW, records, diagnostic=True)
    plain, _ = _bands_results(CASE_BY_NAME["G1"], ROW, records)
    assert all(r.diagnostic for r in marked)
    assert not any(r.diagnostic for r in plain)


def _signalled(case: CaseName, n_signalled: int, n_silent: int) -> list[_Record]:
    """Build wrong-minimum records, some of them with a signal.

    Args:
        case (CaseName): The case.
        n_signalled (int): Records with a ``no_sigma`` signal.
        n_silent (int): Records with no signal.

    Returns:
        list[_Record]: Every record has a chi2 excess of 5.
    """
    return [
        _record(case, _output(signals=("no_sigma",)), chi2_excess=5.0) for _ in range(n_signalled)
    ] + [_record(case, _output(), chi2_excess=5.0) for _ in range(n_silent)]


def test_wrong_minimum_counts_and_the_rate_at_exactly_99_percent_pass() -> None:
    records = [
        *_signalled("G1", 99, 1),
        _record("G1", _output(signals=("no_sigma",)), chi2_excess=1.0),
        _record("G1", _output(signals=("no_sigma",)), chi2_excess=0.5),
        _record("G1", None),
    ]
    count, criteria = _wrong_minimum_results(CASE_BY_NAME["G1"], ROW, records)
    assert (count.n_wrong, count.n_wrong_signalled, count.n) == (100, 99, 102)
    assert (count.method_row, count.case) == ("t0_current/absolute", "G1")
    (criterion,) = criteria
    assert criterion == CriterionResult(
        method_row="t0_current/absolute",
        case="G1",
        parameter="*",
        criterion="wrong_minimum_signal_rate",
        value=0.99,
        count=99,
        n=100,
        bound=">= 0.99",
        passed=True,
        status="proposed",
    )


def test_wrong_minimum_rate_just_below_99_percent_fails() -> None:
    _, (criterion,) = _wrong_minimum_results(CASE_BY_NAME["G1"], ROW, _signalled("G1", 59, 1))
    assert criterion.value == 59 / 60
    assert (criterion.count, criterion.n) == (59, 60)
    assert criterion.passed is False


def test_wrong_minimum_rate_of_all_signalled_passes() -> None:
    _, (criterion,) = _wrong_minimum_results(CASE_BY_NAME["G1"], ROW, _signalled("G1", 60, 0))
    assert criterion.value == 1.0
    assert criterion.passed is True


def test_a_wrong_minimum_that_raised_is_wrong_and_not_signalled() -> None:
    records = [*_signalled("G1", 1, 0), _record("G1", None, chi2_excess=5.0)]
    count, (criterion,) = _wrong_minimum_results(CASE_BY_NAME["G1"], ROW, records)
    assert (count.n_wrong, count.n_wrong_signalled) == (2, 1)
    assert criterion.value == 0.5
    assert criterion.passed is False


def test_no_wrong_minimum_gives_no_criterion() -> None:
    records = [_record("G1", _output(signals=("no_sigma",)), chi2_excess=1.0)]
    count, criteria = _wrong_minimum_results(CASE_BY_NAME["G1"], ROW, records)
    assert (count.n_wrong, count.n_wrong_signalled, count.n) == (0, 0, 1)
    assert criteria == []


def _signal_records(case: CaseName, signals: list[tuple[SignalKind, ...] | None]) -> list[_Record]:
    """Build one record per entry; None is a replicate that raised.

    Args:
        case (CaseName): The case.
        signals (list[tuple[SignalKind, ...] | None]): The signals of each replicate.

    Returns:
        list[_Record]: The records.
    """
    return [_record(case, None if s is None else _output(signals=s)) for s in signals]


def test_signal_rates_count_each_kind_that_has_a_floor_or_occurred() -> None:
    records = _signal_records(
        "D1",
        [("no_sigma",), ("ill_conditioned", "no_covariance"), (), ("no_sigma",), None],
    )
    rates = _signal_rates(CASE_BY_NAME["D1"], ROW, records, conditional=False)
    assert [(r.kind, r.count) for r in rates] == [
        (None, 3),
        ("non_stationary_endpoint", 0),
        ("engine_not_converged", 0),
        ("no_covariance", 1),
        ("no_sigma", 2),
        ("ill_conditioned", 1),
        ("rank_deficient", 0),
        ("parameter_at_bound", 0),
        ("component_not_significant", 0),
        ("component_not_required", 0),
    ]
    assert all(r.n == 5 and r.conditional is False for r in rates)
    assert all(r.method_row == "t0_current/absolute" and r.case == "D1" for r in rates)


def test_signal_rates_of_a_case_without_floors_list_only_the_kinds_that_occurred() -> None:
    records = _signal_records("G1", [("no_covariance",), ("no_covariance", "no_sigma"), ()])
    rates = _signal_rates(CASE_BY_NAME["G1"], ROW, records, conditional=True)
    assert rates == [
        SignalRate(
            method_row="t0_current/absolute", case="G1", kind=None, count=2, n=3, conditional=True
        ),
        SignalRate(
            method_row="t0_current/absolute",
            case="G1",
            kind="no_covariance",
            count=2,
            n=3,
            conditional=True,
        ),
        SignalRate(
            method_row="t0_current/absolute",
            case="G1",
            kind="no_sigma",
            count=1,
            n=3,
            conditional=True,
        ),
    ]


def test_signal_rates_of_no_replicate_list_the_floor_kinds_at_zero() -> None:
    rates = _signal_rates(CASE_BY_NAME["D2"], ROW, [], conditional=False)
    assert [(r.kind, r.count, r.n) for r in rates] == [
        (None, 0, 0),
        ("no_sigma", 0, 0),
        ("rank_deficient", 0, 0),
        ("component_not_required", 0, 0),
        ("stopped_on_plateau", 0, 0),
    ]


def _warn_records(n_signalled: int, n_silent: int) -> list[_Record]:
    """Build warn records with the four signals of the D2 floors, or none.

    Args:
        n_signalled (int): Records with ``no_sigma``, ``rank_deficient``,
            ``component_not_required`` and ``stopped_on_plateau``.
        n_silent (int): Records with no signal.

    Returns:
        list[_Record]: The records.
    """
    floors: tuple[SignalKind, ...] = (
        "component_not_required",
        "no_sigma",
        "rank_deficient",
        "stopped_on_plateau",
    )
    return _signal_records("D2", [floors] * n_signalled + [()] * n_silent)


def test_warn_rate_of_exactly_99_percent_passes_and_the_floors_are_judged_apart() -> None:
    results, rates = _warn_results(CASE_BY_NAME["D2"], ROW, _warn_records(99, 1))
    rate, sigma, unidentified, required, plateau = results
    assert rate == CriterionResult(
        method_row="t0_current/absolute",
        case="D2",
        parameter="*",
        criterion="signal_rate",
        value=0.99,
        count=99,
        n=100,
        bound=">= 0.99",
        passed=True,
    )
    floor_bound = "count >= 100 (Binomial(100, 1) lower 0.0001 quantile)"
    assert unidentified == CriterionResult(
        method_row="t0_current/absolute",
        case="D2",
        parameter="*",
        criterion="signal_kind_floor",
        kind="rank_deficient",
        value=0.99,
        count=99,
        n=100,
        bound=floor_bound,
        passed=False,
    )
    assert (sigma.kind, sigma.value, sigma.count, sigma.passed) == ("no_sigma", 0.99, 99, False)
    assert sigma.bound == floor_bound
    assert (required.kind, required.value, required.count, required.passed) == (
        "component_not_required",
        0.99,
        99,
        False,
    )
    assert required.bound == floor_bound
    assert (plateau.kind, plateau.count, plateau.passed) == ("stopped_on_plateau", 99, True)
    assert plateau.bound == "count >= 97 (Binomial(100, 0.998) lower 0.0001 quantile)"
    assert [(r.kind, r.count, r.n, r.conditional) for r in rates] == [
        (None, 99, 100, False),
        ("no_sigma", 99, 100, False),
        ("rank_deficient", 99, 100, False),
        ("component_not_required", 99, 100, False),
        ("stopped_on_plateau", 99, 100, False),
    ]


def test_warn_rate_just_below_99_percent_fails() -> None:
    results, _ = _warn_results(CASE_BY_NAME["D2"], ROW, _warn_records(59, 1))
    rate = results[0]
    assert rate.value == 59 / 60
    assert (rate.count, rate.n) == (59, 60)
    assert rate.passed is False


def test_warn_rate_of_all_signalled_replicates_passes_with_every_floor() -> None:
    results, _ = _warn_results(CASE_BY_NAME["D2"], ROW, _warn_records(60, 0))
    assert [r.passed for r in results] == [True] * 5
    assert [r.value for r in results] == [1.0] * 5


@pytest.mark.parametrize(("n_signalled", "passed"), [(1, True), (0, False)])
def test_warn_rate_of_a_single_replicate(n_signalled: int, *, passed: bool) -> None:
    results, _ = _warn_results(CASE_BY_NAME["D2"], ROW, _warn_records(n_signalled, 1 - n_signalled))
    assert results[0].n == 1
    assert results[0].passed is passed
    assert results[0].value == float(n_signalled)


def test_warn_rate_without_replicates_has_no_value_and_fails() -> None:
    results, rates = _warn_results(CASE_BY_NAME["D2"], ROW, [])
    rate, sigma, unidentified, required, plateau = results
    assert (rate.value, rate.count, rate.n, rate.passed) == (None, 0, 0, False)
    assert rate.bound == ">= 0.99"
    for floor in (sigma, unidentified, required):
        assert (floor.value, floor.count, floor.n, floor.passed) == (None, 0, 0, True)
        assert floor.parameter == "*"
        assert floor.bound == "count >= 0 (Binomial(0, 1) lower 0.0001 quantile)"
    assert (plateau.value, plateau.count, plateau.n, plateau.passed) == (None, 0, 0, True)
    assert [(r.kind, r.count, r.n) for r in rates] == [
        (None, 0, 0),
        ("no_sigma", 0, 0),
        ("rank_deficient", 0, 0),
        ("component_not_required", 0, 0),
        ("stopped_on_plateau", 0, 0),
    ]


def test_a_conditional_case_judges_only_its_replicates_and_reports_both_rates() -> None:
    case = CASE_BY_NAME["D4"]
    judged = _record("D4", _output(signals=("no_sigma",)), delta_chi2=2.0)
    on_the_edge = _record("D4", _output(), delta_chi2=1.0)
    unjudged = _record("D4", _output(signals=("no_sigma",)), delta_chi2=None)
    results, rates = _warn_results(case, ROW, [judged, on_the_edge, unjudged])
    assert (results[0].count, results[0].n, results[0].passed) == (1, 1, True)
    everyone = [r for r in rates if not r.conditional]
    only_judged = [r for r in rates if r.conditional]
    assert [(r.kind, r.count, r.n) for r in everyone if r.kind is None] == [(None, 2, 3)]
    assert [(r.kind, r.count, r.n) for r in only_judged if r.kind is None] == [(None, 1, 1)]


def test_variance_is_the_square_of_the_mean_sigma() -> None:
    signal = generate(case_spec("G1", 0))
    assert _variance(signal) == pytest.approx(float(np.mean(signal.sigma)) ** 2, rel=1e-12)
    rescaled = signal.model_copy(update={"sigma": tuple(3.0 for _ in signal.sigma)})
    assert _variance(rescaled) == pytest.approx(9.0, rel=1e-12)
    half = signal.model_copy(update={"sigma": tuple(1.5 for _ in signal.sigma)})
    assert _variance(half) == pytest.approx(2.25, rel=1e-12)
