"""Control charts over an ordered group key.

The oracles are numpy for the deviates and the individuals limits, `scipy.stats.chi2.sf` and
`scipy.stats.norm.cdf` for the probabilities, and hand-written numbers at every threshold. The
Monte Carlo counts are judged by the exact 99 % binomial band of `tests.binomial`, on 1000 seeds.
"""

import math
import sys
import unicodedata
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from itertools import pairwise
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.stats import chi2, norm
from tests.binomial import binomial_band

from spectrafit.assess.series import SeriesError, control_charts
from spectrafit.assess.series.control_charts import (
    ChartRow,
    ChartWarningKind,
    ConsistencyTest,
    ControlChart,
    IndividualsLimits,
    NoIndividualsLimits,
    beamtime_chart,
    control_chart,
    signal_rate,
)
from spectrafit.project.metadata import Metadata, MetaItem

type Vector = npt.NDArray[np.float64]
type Key = str | int | float | bool

SEEDS: Final = 1000
RTOL: Final = 1e-12
REFERENCE: Final = 7112.0
"""The K edge of an iron foil in eV, the usual reference quantity of a beamtime."""

HALF_CORRELATED: Final = (1, 0, 0, 2, -1, -2, 0, -1, -2, 1, 0, -2, -2, -2, -1, 1, 2, 2, 2, 2)
"""Twenty integers with mean 0, sum of squares 50 and neighbour products 25: r_1 is exactly 1/2."""


def _row(
    key: Key,
    value: float,
    sigma: float | None = 1.0,
    group_by: str = "run",
    unit: str | None = None,
) -> ChartRow:
    item = MetaItem(key=group_by, value=key, unit=unit, source="logbook")
    return ChartRow(value=value, sigma=sigma, metadata=Metadata.of(items=(item,)))


def _rows(values: Sequence[float] | Vector, sigma: float | None = 1.0) -> list[ChartRow]:
    return [_row(index, float(value), sigma) for index, value in enumerate(values)]


def _measured_rows(values: Vector, sigmas: Vector, group_by: str = "run") -> list[ChartRow]:
    return [
        _row(f"2026-{index:02d}", float(value), float(sigma), group_by)
        for index, (value, sigma) in enumerate(zip(values, sigmas, strict=True))
    ]


def _chart(values: Sequence[float] | Vector, sigma: float | None = 1.0) -> ControlChart:
    return control_chart(_rows(values, sigma), 0.0, group_by="run")


def _kinds(chart: ControlChart) -> list[ChartWarningKind]:
    return [warning.kind for warning in chart.warnings]


def _consistency(chart: ControlChart) -> ConsistencyTest:
    assert chart.consistency is not None
    return chart.consistency


def _limits(chart: ControlChart) -> IndividualsLimits:
    assert isinstance(chart.individuals, IndividualsLimits)
    return chart.individuals


def _in_band(count: int, rate: float) -> bool:
    low, high = binomial_band(SEEDS, rate, 0.99)
    return low <= count <= high


def _measured(seed: int, groups: int) -> tuple[Vector, Vector]:
    """Draw in-control results about the reference, each with its own sigma.

    Args:
        seed (int): The seed.
        groups (int): The number of groups.

    Returns:
        tuple[Vector, Vector]: The values and their sigmas.
    """
    rng = np.random.default_rng([20261220, 18, groups, seed])
    sigmas = rng.uniform(0.02, 0.2, groups)
    return REFERENCE + rng.normal(0.0, sigmas), sigmas


def test_the_deviates_equal_numpy_and_signal_beyond_three_sigma() -> None:
    for seed in range(50):
        values, sigmas = _measured(seed, 30)
        rows = _measured_rows(values, sigmas)
        chart = control_chart(rows, REFERENCE, group_by="run")
        z = [point.z for point in chart.points]
        np.testing.assert_allclose(np.array(z, float), (values - REFERENCE) / sigmas, rtol=RTOL)
        lower = np.array([point.lower for point in chart.points], float)
        upper = np.array([point.upper for point in chart.points], float)
        np.testing.assert_allclose(lower, REFERENCE - 3.0 * sigmas, rtol=RTOL)
        np.testing.assert_allclose(upper, REFERENCE + 3.0 * sigmas, rtol=RTOL)
    assert chart.limit == 3.0
    beyond = math.nextafter(3.0, 4.0)
    edge = _chart([3.0, beyond, -3.0, -beyond, 0.0])
    signals = [point.signals for point in edge.points]
    assert signals == [(), ("three_sigma",), (), ("three_sigma",), ()]


def test_the_consistency_test_equals_scipy_and_keeps_its_level() -> None:
    refused = 0
    for seed in range(SEEDS):
        values, sigmas = _measured(seed, 12)
        rows = _measured_rows(values, sigmas)
        test = _consistency(control_chart(rows, REFERENCE, group_by="run"))
        statistic = float(np.sum(((values - REFERENCE) / sigmas) ** 2))
        assert test.statistic == pytest.approx(statistic, rel=RTOL, abs=0.0)
        assert test.dof == 12
        assert test.p_value == pytest.approx(float(chi2.sf(test.statistic, 12)), rel=RTOL, abs=0.0)
        refused += not test.consistent
    assert _in_band(refused, 0.05)


@pytest.mark.parametrize("groups", [1, 2, 3, 19, 20, 101, 500])
@pytest.mark.parametrize("deviate", [0.0, 0.1, 1.0, 1.5])
def test_the_p_value_equals_scipy_for_any_number_of_groups(groups: int, deviate: float) -> None:
    test = _consistency(_chart([deviate] * groups))
    assert test.dof == groups
    expected = float(chi2.sf(test.statistic, groups))
    assert test.p_value == pytest.approx(expected, rel=RTOL, abs=0.0)


def test_warns_below_five_groups() -> None:
    few: list[ChartWarningKind] = ["too_few_groups"]
    for groups, expected in ((1, few), (4, few), (5, []), (6, []), (19, [])):
        assert _kinds(_chart([0.5] * groups)) == expected


def test_individuals_limits_need_twenty_groups_and_equal_numpy() -> None:
    for seed in range(50):
        values, _ = _measured(seed, 23)
        short = _chart(values[:19]).individuals
        assert short == NoIndividualsLimits(reason="baseline_too_short", groups=19, needed=20)
        for groups in (20, 21, 23):
            limits = _limits(_chart(values[:groups]))
            centre = np.mean(values[:20])
            spread = np.mean(np.abs(np.diff(values[:20])))
            assert limits.centre == pytest.approx(centre, rel=RTOL, abs=0.0)
            assert limits.mean_moving_range == pytest.approx(spread, rel=RTOL, abs=0.0)
            assert limits.lower == pytest.approx(centre - 2.66 * spread, rel=RTOL, abs=0.0)
            assert limits.upper == pytest.approx(centre + 2.66 * spread, rel=RTOL, abs=0.0)


def test_the_beamtime_preset_is_the_generic_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    for groups in (3, 19, 25):
        values, sigmas = _measured(groups, groups)
        rows = _measured_rows(values, sigmas, "beamtime")
        preset = beamtime_chart(rows, REFERENCE)
        generic = control_chart(rows, REFERENCE, group_by="beamtime")
        assert preset == generic
        assert preset.model_dump_json() == generic.model_dump_json()
        assert preset.group_by == "beamtime"
    calls: list[str] = []

    def spy(_rows: Sequence[ChartRow], _reference: float, /, *, group_by: str) -> ControlChart:
        calls.append(group_by)
        return generic

    monkeypatch.setattr(control_charts, "control_chart", spy)
    assert beamtime_chart(rows, REFERENCE) is generic
    assert calls == ["beamtime"]


def test_the_rates_follow_the_rule_and_the_chart_keeps_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for shift in (0.0, 1.0, 2.0, 3.0):
        alarms = detections = 0
        for seed in range(SEEDS):
            rng = np.random.default_rng([20261220, 186, int(shift), seed])
            values = rng.normal(0.0, 1.0, 15)
            values[10:] += shift
            signals = ["three_sigma" in point.signals for point in _chart(values).points]
            alarms += any(signals[:10])
            detections += any(signals[10:])
        inside = norm.cdf(3.0 - shift) - norm.cdf(-3.0 - shift)
        assert signal_rate(shift, 5) == pytest.approx(1.0 - inside**5, rel=1e-12)
        assert _in_band(alarms, signal_rate(0.0, 10))
        assert _in_band(detections, signal_rate(shift, 5))
    monkeypatch.setattr(control_charts, "RULE_LIMITS", {"three_sigma": 2.0})
    assert signal_rate(0.0, 1) == pytest.approx(2.0 * float(norm.sf(2.0)), rel=1e-12)
    assert _chart([2.5] * 5).points[0].signals == ("three_sigma",)


@given(shift=st.floats(-12.0, 12.0), points=st.integers(1, 200))
def test_the_signal_rate_is_the_closed_form_of_scipy(shift: float, points: int) -> None:
    beyond = float(norm.sf(3.0 - shift) + norm.cdf(-3.0 - shift))
    rate = signal_rate(shift, points)
    assert rate == pytest.approx(1.0 - (1.0 - beyond) ** points, rel=1e-9)
    assert signal_rate(-shift, points) == rate
    assert rate <= signal_rate(shift, points + 1) <= 1.0


def test_the_signal_rate_saturates_and_refuses_what_has_no_rate() -> None:
    assert signal_rate(50.0, 1) == 1.0
    for shift in (math.nan, math.inf, -math.inf):
        with pytest.raises(SeriesError, match="not a finite number"):
            signal_rate(shift, 5)
    with pytest.raises(SeriesError, match="within 0 points"):
        signal_rate(1.0, 0)


def _warns_unusable_sigma() -> None:
    for bad in (None, 0.0, -0.0, -0.1, math.nan, math.inf):
        rows = [_row(index, 0.5) for index in range(5)]
        chart = control_chart([*rows, _row(5, 40.0, bad)], 0.0, group_by="run")
        (warning,) = chart.warnings
        assert (warning.kind, warning.groups) == ("unusable_sigma", (5,))
        assert (chart.points[5].sigma, chart.points[5].z, chart.points[5].signals) == (
            None,
            None,
            (),
        )
        assert _consistency(chart) == _consistency(control_chart(rows, 0.0, group_by="run"))
    smallest = math.ulp(0.0)
    usable = control_chart([*_rows([0.0] * 5), _row(5, 0.0, smallest)], 0.0, group_by="run")
    assert not usable.warnings


def _warns_sigma_underestimated() -> None:
    at_three = [3.0, 2.0, 1.0, 1.0, 0.0]
    assert _consistency(_chart(at_three)).statistic == 15.0
    assert _kinds(_chart(at_three)) == []
    assert _kinds(_chart([math.nextafter(3.0, 4.0), *at_three[1:]])) == ["sigma_underestimated"]


def _warns_autocorrelated_baseline() -> None:
    at_half = [float(value) for value in HALF_CORRELATED]
    assert _limits(_chart(at_half, 2.0)).lag1 == 0.5
    assert _kinds(_chart(at_half, 2.0)) == []
    flipped = [(-1.0) ** index for index in range(20)]
    assert _limits(_chart(flipped)).lag1 == pytest.approx(-0.95, rel=1e-12)
    assert _kinds(_chart(flipped)) == ["autocorrelated_baseline"]
    ramp = [0.1 * index for index in range(20)]
    assert _kinds(_chart(ramp)) == ["autocorrelated_baseline"]
    assert _kinds(_chart(ramp[:19])) == []


def test_warns_of_unusable_sigma_underestimated_sigma_and_a_correlated_baseline() -> None:
    _warns_unusable_sigma()
    _warns_sigma_underestimated()
    _warns_autocorrelated_baseline()


def test_warns_about_the_groups_it_can_judge() -> None:
    """Six groups of which four have a sigma are too few, and none at all gives no test."""
    one = control_chart([_row(0, 0.0), _row(1, 0.0, None)], 0.0, group_by="run")
    assert [warning.message.partition(";")[0] for warning in one.warnings] == [
        "Groups with a usable sigma: 1",
        "Groups with a missing or non-positive sigma: 1",
    ]
    rows = [*_rows([0.0] * 4), _row(4, 0.0, None), _row(5, 0.0, None)]
    assert _kinds(control_chart(rows, 0.0, group_by="run")) == ["too_few_groups", "unusable_sigma"]
    blind = _chart([0.0] * 6, None)
    assert blind.consistency is None
    assert _kinds(blind) == ["too_few_groups", "unusable_sigma"]


@settings(max_examples=200)
@given(values=st.lists(st.floats(-100.0, 100.0), min_size=20, max_size=20))
def test_warns_of_autocorrelation_exactly_where_numpy_finds_it(values: list[float]) -> None:
    x = np.array(values)
    assume(np.ptp(x) > 1e-6)
    centred = x - x.mean()
    lag1 = float(centred[:-1] @ centred[1:] / (centred @ centred))
    assume(abs(abs(lag1) - 0.5) > 1e-6)
    chart = _chart(values, 1e3)
    assert _limits(chart).lag1 == pytest.approx(lag1, abs=1e-9)
    assert ("autocorrelated_baseline" in _kinds(chart)) == (abs(lag1) > 0.5)


def test_warns_of_a_constant_baseline_and_judges_nothing_by_it() -> None:
    for value in (0.1, 0.0, 1e-200):
        chart = _chart([value] * 20 + [1.0])
        assert _kinds(chart) == ["constant_baseline"]
        assert _limits(chart).lag1 is None
        assert all(point.signals == () for point in chart.points)
    tiny = _chart([1e-200 * (-1) ** index for index in range(20)])
    assert _kinds(tiny) == ["autocorrelated_baseline"]


def test_baseline_is_the_first_groups_frozen_and_independent_of_the_row_order() -> None:
    rng = np.random.default_rng([20261220, 188])
    values = rng.normal(0.0, 1.0, 40)
    values[20:] += 8.0
    rows = _rows(values)
    chart = control_chart(rows, 0.0, group_by="run")
    limits = _limits(chart)
    assert limits.baseline == tuple(range(20))
    spread = np.mean(np.abs(np.diff(values[:20])))
    assert limits.moving_range_upper == pytest.approx(3.267 * spread, rel=RTOL, abs=0.0)
    for groups in range(20, 41):
        assert _limits(control_chart(rows[:groups], 0.0, group_by="run")) == limits
    wider = _limits(control_chart(rows, 0.0, group_by="run", baseline_groups=25))
    assert wider.baseline == tuple(range(25))
    assert wider.centre == pytest.approx(np.mean(values[:25]), rel=RTOL)
    for _ in range(50):
        shuffled = [rows[index] for index in rng.permutation(40)]
        again = control_chart(shuffled, 0.0, group_by="run")
        assert again == chart
        assert again.model_dump_json() == chart.model_dump_json()
    for keys in ([1, 2, 1], [1, 1.0, 2], ["a", "b", "a"], [1, "a", 2], [True, 1, 2], ["9", "10"]):
        with pytest.raises(SeriesError):
            control_chart([_row(key, 0.0) for key in keys], 0.0, group_by="run")
    _baseline_refuses_a_key_in_two_units()
    _baseline_refuses_a_unit_inside_a_text_key()
    _baseline_refuses_typographic_signs_and_spaced_dates()


def _baseline_refuses_a_key_in_two_units() -> None:
    """Five late groups keyed in hours would sort first and enter the baseline of the minutes."""
    values = np.random.default_rng(5).normal(0.0, 1.0, 25)
    values[20:] += 6.0
    minutes = [_row(10 * n, float(x), unit="min") for n, x in enumerate(values, start=1)]
    assert _limits(control_chart(minutes, 0.0, group_by="run")).baseline == tuple(
        range(10, 201, 10)
    )
    late = zip((3.5, 3.667, 3.833, 4.0, 4.167), values[20:], strict=True)
    mixed = [*minutes[:20], *(_row(key, float(x), unit="h") for key, x in late)]
    with pytest.raises(SeriesError, match="different units: 'h', 'min'"):
        control_chart(mixed, 0.0, group_by="run")


def _baseline_refuses_a_unit_inside_a_text_key() -> None:
    """The same late groups with the unit written into the text must not enter the baseline."""
    values = np.random.default_rng(5).normal(0.0, 1.0, 25)
    values[20:] += 6.0
    minutes = [_row(f"{10 * n:03d} min", float(x)) for n, x in enumerate(values, start=1)]
    limits = _limits(control_chart(minutes, 0.0, group_by="run"))
    half_width = 2.66 * np.mean(np.abs(np.diff(values[:20])))
    centre = np.mean(values[:20])
    assert limits.lower == pytest.approx(centre - half_width, rel=RTOL)
    assert limits.upper == pytest.approx(centre + half_width, rel=RTOL)
    assert (limits.lower, limits.upper) == pytest.approx((-2.960, 2.573), abs=5e-4)
    late = [_row(f"00{n} h", float(x)) for n, x in enumerate(values[20:], start=4)]
    with pytest.raises(SeriesError, match=SHAPE):
        control_chart([*minutes[:20], *late], 0.0, group_by="run")


def _baseline_refuses_typographic_signs_and_spaced_dates() -> None:
    """Keys that sort the last groups first would move these limits by more than a unit."""
    values = np.random.default_rng(77).normal(3.0, 0.4, 24)
    values[20:] += 5.0
    days = [date(2026, 1, 5) + timedelta(days=9 * index) for index in range(24)]
    half_width = 2.66 * np.mean(np.abs(np.diff(values[:20])))
    centre = np.mean(values[:20])
    for keys in ([10 * index - 250 for index in range(24)], [day.isoformat() for day in days]):
        rows = [_row(key, float(x)) for key, x in zip(keys, values, strict=True)]
        limits = _limits(control_chart(rows, 0.0, group_by="run"))
        assert limits.lower == pytest.approx(centre - half_width, rel=RTOL)
        assert limits.upper == pytest.approx(centre + half_width, rel=RTOL)
        assert (limits.lower, limits.upper) == pytest.approx((1.281, 4.713), abs=5e-4)
    for texts in (
        [f"\u2013{250 - 10 * index:03d} K" for index in range(24)],
        [f"{day:%d.%m. %Y}" for day in days],
    ):
        rows = [_row(key, float(x)) for key, x in zip(texts, values, strict=True)]
        with pytest.raises(SeriesError, match=f"{SIGN}|{SEVERAL}"):
            control_chart(rows, 0.0, group_by="run")


def test_baseline_groups_signal_beyond_the_limits_and_not_at_them() -> None:
    """Alternating 0 and 1 has centre 0.5 and mean range 1: limits 0.5 -+ 2.66, range 3.267."""
    values = [float(index % 2) for index in range(20)]
    limits = _limits(_chart(values))
    upper, range_upper = limits.upper, limits.moving_range_upper
    assert (limits.lower, upper, range_upper) == pytest.approx((-2.16, 3.16, 3.267), rel=1e-12)

    def last_signals(*later: float) -> tuple[str, ...]:
        return _chart([*values, *later], 100.0).points[-1].signals

    assert last_signals(upper) == ()
    assert last_signals(math.nextafter(upper, 9.0)) == ("individuals_limits",)
    assert last_signals(limits.lower) == ()
    assert last_signals(math.nextafter(limits.lower, -9.0)) == ("individuals_limits",)
    assert last_signals(0.0, range_upper) == ("individuals_limits",)
    assert last_signals(0.0, math.nextafter(range_upper, 9.0)) == (
        "individuals_limits",
        "moving_range_limit",
    )
    assert _chart(values).points[0].moving_range is None
    assert _chart(values).points[1].moving_range == 1.0


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param(["2025-11", "2026-03", "2026-10"], id="iso-month"),
        pytest.param(["2025-11-30", "2025-12-01", "2026-01-15"], id="iso-date"),
        pytest.param(["2025/11/30", "2025/12/01", "2026/01/15"], id="year-first-slashes"),
        pytest.param(["2025\u201312", "2026\u201303"], id="year-first-typographic-dash"),
        pytest.param(["2025-120", "2026-009", "2026-074"], id="iso-ordinal"),
        pytest.param(["2025-W50", "2026-W05", "2026-W11"], id="iso-week"),
        pytest.param(["2025-W50-3", "2026-W05-1", "2026-W05-2"], id="iso-week-day"),
        pytest.param(["20251130", "20260315"], id="iso-basic"),
        pytest.param(["20260315T0930", "20260316T0800"], id="iso-basic-time"),
        pytest.param(["2026-03-15T09:30Z", "2026-03-16T07:00Z"], id="iso-time"),
        pytest.param(["2026-03-15T09:30:05.5", "2026-03-16T07:00:00.1"], id="iso-fraction"),
        pytest.param(["2026-03-15 08:00+01:00", "2026-03-15 09:30+01:00"], id="one-offset"),
        pytest.param(["2026-03-15 09:30-05:00", "2026-03-16 08:00-05:00"], id="one-minus-offset"),
        pytest.param(["2026-03-15-02", "2026-03-16-01"], id="date-and-run"),
        pytest.param(["bt 2025-12", "bt 2026-01"], id="name-and-date"),
        pytest.param(["2025-365T23:59Z", "2026-001T00:00Z"], id="iso-ordinal-time"),
        pytest.param(["2025-W52-7T23:59Z", "2026-W01-1T00:00Z"], id="iso-week-time"),
        pytest.param(["2026-03-15T23.5Z", "2026-03-16T00.1Z"], id="iso-fraction-of-hour"),
        pytest.param(["20260315T235959.5Z", "20260316T000000.1Z"], id="iso-basic-fraction"),
        pytest.param(["08:59.5", "09:00.1"], id="clock-fraction"),
        pytest.param(["bt-01-r-02", "bt-02-r-01"], id="labelled-numbers-with-hyphens"),
        pytest.param(["08:45", "09:30", "10:00"], id="clock"),
        pytest.param(["bt-09", "bt-10", "bt-11"], id="hyphen-after-letter-separates"),
        pytest.param(["bt\u201301", "bt\u201302"], id="dash-after-letter-separates"),
        pytest.param(["\u00e4-01", "\u00e4-02"], id="hyphen-after-any-letter"),
        pytest.param(["s01-r02", "s01-r03", "s02-r01"], id="labelled-numbers"),
        pytest.param(["7", "8", "9"], id="numbers"),
        pytest.param(["010 s", "090 s", "120 s"], id="one-unit"),
        pytest.param(["1.25 mT", "1.50 mT", "2.00 mT"], id="decimal-point"),
        pytest.param(["1,25", "1,50", "2,00"], id="decimal-comma"),
        pytest.param(["v1.10", "v1.20", "v2.05"], id="decimal-after-letter"),
        pytest.param(["15.03. 2026", "16.03. 2026"], id="one-number-differs"),
        pytest.param(["5x10^1", "5x10^3"], id="one-power-differs"),
        pytest.param(["1. run", "2. run"], id="point-after-digit"),
        pytest.param(["#1", "#2"], id="mark"),
        pytest.param(["(1)", "(2)"], id="brackets"),
        pytest.param(["1e", "2e"], id="e-without-exponent"),
        pytest.param(["e1", "e2"], id="e-without-mantissa"),
        pytest.param(["bt-01"], id="single-name"),
        pytest.param(["90 s"], id="single-number"),
        pytest.param(["a", "ab", "b-c"], id="no-digits"),
        pytest.param(["-a", "-b"], id="no-digits-after-hyphen"),
        pytest.param([-1.5, 2, 2.5, 10], id="number-keys"),
    ],
)
def test_keys_with_one_order_are_sorted(keys: list[Key]) -> None:
    rows = [_row(key, 0.0) for key in reversed(keys)]
    assert [point.key for point in control_chart(rows, 0.0, group_by="run").points] == keys


SHAPE: Final = "not have the same shape"
SIGN: Final = "a sign, a bare decimal point or an exponent"
SEVERAL: Final = "differ in several numbers"
DIGITS: Final = "digits other than 0 to 9"


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["a", 1], "mix text and numbers"),
        ([1, 1.0], "1 distinct"),
        ([False, 1], "no text or number"),
        (["bt-01", "bt-01"], "1 distinct"),
        (["bt-1", "bt-1 "], "1 distinct"),
        (["\u200bbt-1", "bt-1"], "1 distinct"),
        (["a", "a "], "1 distinct"),
        ([" b", "a"], "invisible characters or typographic dashes"),
        (["a\u2013b", "aab"], "invisible characters or typographic dashes"),
        (["bt-2", "bt-10"], SHAPE),
        (["bt-1", "bt-01"], SHAPE),
        (["1", "02", "003"], SHAPE),
        (["1.5", "1.25"], SHAPE),
        (["2.9", "2.10"], SHAPE),
        (["2 s", "2.0 s"], SHAPE),
        (["2s", "2.5s", "3s"], SHAPE),
        (["120 s", "90 s"], SHAPE),
        (["90 s", "2 min"], SHAPE),
        (["090 s", "120 min"], SHAPE),
        (["90", "91 s"], SHAPE),
        (["a-1", "ab"], SHAPE),
        (["2 min", "bt-01"], SHAPE),
        (["Mar 2026", "Apr 2025"], SHAPE),
        (["01:00 PM", "11:00 AM"], SHAPE),
        (["2025", "2025-11"], SHAPE),
        (["2026-120", "2026-12"], SHAPE),
        (["2026-03", "2026-W05"], SHAPE),
        (["2026-03-15T09:00", "2026-03-15 10:00"], SHAPE),
        (["2026\u201302", "2026-03"], SHAPE),
        (["2026-03-15T08:00+01:00", "2026-03-15T07:30-05:00"], SHAPE),
        ([" bt-2", "bt-1"], SHAPE),
        (["\u200bbt-01", "bt-02"], SHAPE),
        (["-250"], SIGN),
        (["-250", "-010"], SIGN),
        (["010", "-250"], SIGN),
        (["+1", "+2"], SIGN),
        ([" -250 K", "-010 K"], SIGN),
        (["- 250", "- 010"], SIGN),
        (["T -250", "T -010"], SIGN),
        (["T=-250", "T=-010"], SIGN),
        (["run_-250", "run_-010"], SIGN),
        (["\u2212250", "\u2212010"], SIGN),
        (["\u200b-250", "\ufeff-010"], SIGN),
        (["-\u200b250", "-\u200b010"], SIGN),
        (["(-250)", "(-010)"], SIGN),
        (["-.5", "-.1"], SIGN),
        ([".6", ".5"], SIGN),
        (["1e3"], SIGN),
        (["1e3", "2e3"], SIGN),
        (["5e1", "2e3"], SIGN),
        (["5E+1", "2E+3"], SIGN),
        (["5.0e-1", "2.5e-3"], SIGN),
        (["5e\u20131", "2e\u20133"], SIGN),
        (["5.e1", "2.e3"], SIGN),
        (["5 e1", "2 e3"], SIGN),
        (["5\u200be1", "2\u200be3"], SIGN),
        (["5D1", "2D3"], SIGN),
        (["T 5e1 s", "T 2e3 s"], SIGN),
        (["5x10^-1", "2x10^-3"], SIGN),
        (["5x10^1", "2x10^3"], SEVERAL),
        (["15.03.2026", "02.04.2026"], SEVERAL),
        (["15.03.2026", "15.04.2025"], SEVERAL),
        (["15.03. 2026", "02.04. 2026"], SEVERAL),
        (["15.03 (2026)", "02.04 (2026)"], SEVERAL),
        (["15.03.26", "02.04.26"], SEVERAL),
        (["15.03.", "02.04."], SEVERAL),
        (["03/2026", "11/2025"], SEVERAL),
        (["bt01-2026", "bt02-2025"], SEVERAL),
        (["10-20", "20-10"], SEVERAL),
        (["08:00-05:00", "07:30-01:00"], SEVERAL),
        (["2026-03-15T08:00-05:00", "2026-03-15T07:30-01:00"], SEVERAL),
        (["2026-03-15T08-05", "2026-03-15T07-01"], SEVERAL),
        (["2026-03-15-05:00", "2026-03-16-01:00"], SEVERAL),
        (["2026-03-15T08:00+01:00", "2026-03-15T08:00+02:00"], SIGN),
        (["2026-03-15T08:00+05:30", "2026-03-15T08:00+05:45"], SIGN),
        (["2026-03-15T08:00+0530", "2026-03-15T08:00+0545"], SIGN),
        (["T\u2212025 K", "T\u2212100 K"], SIGN),
        (["T\u2212\u200b025 K", "T\u2212\u200b100 K"], SIGN),
        (["15032026 08:00", "02042026 07:00"], SEVERAL),
        (["5\u04351", "2\u04353"], SEVERAL),
        (["\uff11 s", "\uff12 s"], DIGITS),
        (["\uff0d\uff12\uff15", "\uff0d\uff10\uff11"], DIGITS),
        (["\u0661", "\u0662"], DIGITS),
        (["10\u00b2", "10\u00b3"], DIGITS),
        (["run \u2460", "run \u2461"], DIGITS),
        (["1\u00bd", "2\u00bd"], DIGITS),
    ],
)
def test_keys_without_one_order_are_refused(keys: list[Key], message: str) -> None:
    rows = [_row(key, 0.0) for key in keys]
    for order in (rows, rows[::-1]):
        with pytest.raises(SeriesError, match=message):
            control_chart(order, 0.0, group_by="run")


@pytest.mark.parametrize("keys", [["bt-2", "bt-10"], ["1e3"], ["03/2026", "11/2025"], ["\uff11"]])
def test_a_refused_text_key_says_what_to_write_instead(keys: list[Key]) -> None:
    with pytest.raises(SeriesError, match=r"pad the numbers .*number keys"):
        control_chart([_row(key, 0.0) for key in keys], 0.0, group_by="run")


@given(
    numbers=st.lists(st.integers(0, 12000), min_size=1, max_size=12, unique=True),
    width=st.integers(1, 5),
    pattern=st.sampled_from(["{}", "bt-{}", "{} s", "2026-03 run {}", "#{}"]),
)
def test_text_keys_with_one_number_are_charted_exactly_when_padded(
    numbers: list[int], width: int, pattern: str
) -> None:
    """The oracle is the number itself: equal lengths are charted by size, others refused."""
    size = {pattern.format(f"{number:0{width}d}"): number for number in numbers}
    rows = [_row(key, 0.0) for key in size]
    if len({len(key) for key in size}) > 1:
        with pytest.raises(SeriesError, match=SHAPE):
            control_chart(rows, 0.0, group_by="run")
        return
    points = control_chart(rows, 0.0, group_by="run").points
    assert [point.key for point in points] == sorted(size, key=size.__getitem__)


@pytest.mark.parametrize("pattern", ["{}250 K", " {} 250", "\u200b{}250", "({}.5)"])
def test_every_dash_before_a_number_is_a_sign(pattern: str) -> None:
    """Enumerated: the dash punctuation of Unicode, and the signs outside that class."""
    every = map(chr, range(sys.maxunicode + 1))
    dashes = [char for char in every if unicodedata.category(char) == "Pd"]
    assert "\u2013" in dashes
    minuses = "\u00ad\u02d7\u2043\u207b\u208b\u2212\u2796"
    for sign in (*dashes, *minuses, *"+\u207a\u208a\u2795\ufe62\uff0b"):
        with pytest.raises(SeriesError, match=SIGN):
            control_chart([_row(pattern.format(sign), 0.0)], 0.0, group_by="run")


@given(
    days=st.one_of(
        st.lists(st.dates(date(2026, 3, 1), date(2026, 3, 31)), min_size=2, unique=True),
        st.lists(st.dates(date(2024, 1, 1), date(2027, 12, 31)), min_size=2, unique=True),
    ),
    form=st.sampled_from(["%d.%m.%Y", "%d.%m. %Y", "%d.%m %Y", "%d. %m. %Y", "%d/%m/%Y"]),
)
def test_dates_with_the_day_first_are_charted_only_when_one_field_differs(
    days: list[date], form: str
) -> None:
    """The oracle is the order of the standard library's dates."""
    rows = [_row(day.strftime(form), 0.0) for day in days]
    varying = [len({getattr(day, part) for day in days}) > 1 for part in ("day", "month", "year")]
    if sum(varying) > 1:
        with pytest.raises(SeriesError, match=SEVERAL):
            control_chart(rows, 0.0, group_by="run")
        return
    points = control_chart(rows, 0.0, group_by="run").points
    assert [point.key for point in points] == [day.strftime(form) for day in sorted(days)]


@pytest.mark.parametrize(
    ("first", "second", "units"),
    [
        ((90, "s"), (2, "min"), "'min', 's'"),
        ((1, "h"), (1, "min"), "'h', 'min'"),
        ((1, None), (2, "min"), "'min', none"),
        (("090", "s"), ("120", "min"), "'min', 's'"),
    ],
)
def test_keys_in_different_units_are_refused(
    first: tuple[Key, str | None], second: tuple[Key, str | None], units: str
) -> None:
    rows = [_row(key, 0.0, unit=unit) for key, unit in (first, second)]
    for order in (rows, rows[::-1]):
        with pytest.raises(SeriesError, match=f"different units: {units}"):
            control_chart(order, 0.0, group_by="run")


@given(
    keys=st.lists(st.integers(-1000, 1000), min_size=2, max_size=30, unique=True),
    units=st.lists(st.sampled_from([None, "s", "min"]), min_size=30, max_size=30),
)
def test_keys_are_charted_exactly_when_they_share_one_unit(
    keys: list[int], units: list[str | None]
) -> None:
    rows = [_row(key, 0.0, unit=unit) for key, unit in zip(keys, units, strict=False)]
    if len(set(units[: len(keys)])) > 1:
        with pytest.raises(SeriesError, match="different units"):
            control_chart(rows, 0.0, group_by="run")
    shared = [_row(key, 0.0, unit=units[0]) for key in keys]
    points = control_chart(shared, 0.0, group_by="run").points
    assert [point.key for point in points] == sorted(keys)


@given(
    amounts=st.lists(
        st.tuples(st.integers(0, 999), st.sampled_from(["s", "min", "h"])),
        min_size=2,
        max_size=12,
        unique=True,
    ),
    width=st.integers(1, 3),
)
def test_a_text_with_a_unit_is_charted_only_in_the_order_of_its_size(
    amounts: list[tuple[int, str]], width: int
) -> None:
    """The oracle is the size in seconds; one unit and full padding are always charted."""
    seconds = {"s": 1, "min": 60, "h": 3600}
    size = {f"{n:0{width}d} {unit}": n * seconds[unit] for n, unit in amounts}
    rows = [_row(key, 0.0) for key in size]
    if len({unit for _, unit in amounts}) > 1:
        with pytest.raises(SeriesError, match=SHAPE):
            control_chart(rows, 0.0, group_by="run")
        return
    if len({len(key) for key in size}) > 1:
        with pytest.raises(SeriesError, match=SHAPE):
            control_chart(rows, 0.0, group_by="run")
        return
    points = control_chart(rows, 0.0, group_by="run").points
    assert [point.key for point in points] == sorted(size, key=size.__getitem__)


@given(
    moments=st.lists(
        st.tuples(
            st.datetimes(datetime(1990, 1, 1), datetime(2090, 1, 1)),  # noqa: DTZ001  # naive bounds
            st.sampled_from([0, 60, 330, 345, -300]),
        ),
        min_size=2,
        max_size=12,
        unique_by=lambda moment: moment[0].replace(microsecond=0),
    ),
    separator=st.sampled_from(["T", " "]),
)
def test_iso_times_are_charted_in_time_order_exactly_when_they_share_one_offset(
    moments: list[tuple[datetime, int]], separator: str
) -> None:
    """The oracle is the order of the standard library's aware datetimes."""
    times = [
        moment.replace(microsecond=0, tzinfo=timezone(timedelta(minutes=offset)))
        for moment, offset in moments
    ]
    rows = [_row(time.isoformat(separator), 0.0) for time in times]
    if len({offset for _, offset in moments}) > 1:
        with pytest.raises(SeriesError, match=f"{SHAPE}|{SEVERAL}|{SIGN}"):
            control_chart(rows, 0.0, group_by="run")
        return
    points = control_chart(rows, 0.0, group_by="run").points
    assert [point.key for point in points] == [time.isoformat(separator) for time in sorted(times)]


def _no_rows() -> ControlChart:
    return control_chart([], 0.0, group_by="run")


def _no_key() -> ControlChart:
    return control_chart(_rows([0.0]), 0.0, group_by="beamtime")


def _reference_nan() -> ControlChart:
    return control_chart(_rows([0.0]), math.nan, group_by="run")


def _small_baseline() -> ControlChart:
    return control_chart(_rows([0.0]), 0.0, group_by="run", baseline_groups=19)


def _overflow_deviate() -> ControlChart:
    return _chart([1e300], 1e-300)


def _overflow_square() -> ControlChart:
    return _chart([1e200])


def _overflow_mean() -> ControlChart:
    return _chart([1.7e308, 1.6e308] * 10)


@pytest.mark.parametrize(
    ("refused", "message"),
    [
        (_no_rows, "at least one group"),
        (_no_key, "metadata key 'beamtime'"),
        (_reference_nan, "reference value is nan"),
        (_small_baseline, "baseline of 19 groups"),
        (_overflow_deviate, "orders of magnitude"),
        (_overflow_square, "orders of magnitude"),
        (_overflow_mean, "orders of magnitude"),
    ],
)
def test_an_input_without_a_defensible_chart_is_refused(
    refused: Callable[[], ControlChart], message: str
) -> None:
    with pytest.raises(SeriesError, match=message):
        refused()


def test_a_value_that_is_not_finite_makes_no_row() -> None:
    for value in (math.nan, math.inf):
        with pytest.raises(ValidationError, match="finite"):
            _row(1, value)


@settings(max_examples=100)
@given(
    values=st.lists(st.floats(-5.0, 5.0), min_size=20, max_size=30),
    scale=st.floats(0.01, 100.0),
    origin=st.floats(-100.0, 100.0),
)
def test_a_chart_ignores_unit_and_origin(values: list[float], scale: float, origin: float) -> None:
    """A new unit and a new zero for values, sigmas and reference leave z, chi^2 and p alone."""
    assume(np.ptp(values[:20]) > 1e-3)
    plain = _chart(values)
    moved_rows = _rows([scale * value + origin for value in values], scale)
    moved = control_chart(moved_rows, origin, group_by="run")
    z = [np.array([point.z for point in chart.points], float) for chart in (plain, moved)]
    np.testing.assert_allclose(z[1], z[0], atol=1e-9)
    before, after = _consistency(plain), _consistency(moved)
    assert after.p_value == pytest.approx(before.p_value, rel=1e-6, abs=1e-12)
    expected = [scale * edge + origin for edge in (_limits(plain).lower, _limits(plain).upper)]
    assert [_limits(moved).lower, _limits(moved).upper] == pytest.approx(expected, abs=1e-9)


def test_a_chart_survives_its_json() -> None:
    for values in ([0.0, 1.0], HALF_CORRELATED):
        chart = _chart(values)
        assert ControlChart.model_validate_json(chart.model_dump_json()) == chart


def test_the_autocorrelation_of_a_baseline_far_from_zero_keeps_its_digits() -> None:
    """Values one to 400 rounding steps above 1: only their distance from the mean has digits.

    The expected value is the definition in exact fractions.
    """
    steps = [0, 400, 3, 397, 9, 389, 17, 379, 27, 367, 39, 353, 53, 337, 69, 319, 87, 299, 107, 277]
    values = [1.0 + step * 2.0**-52 for step in steps]
    mean = Fraction(sum(steps), len(steps))
    off = [step - mean for step in steps]
    products = sum((a * b for a, b in pairwise(off)), Fraction(0))
    lag1 = float(products / sum((value * value for value in off), Fraction(0)))
    assert _limits(_chart(values)).lag1 == pytest.approx(lag1, rel=1e-6)
