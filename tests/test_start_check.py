"""The check that repeats a single fit from other start values.

The unit tests drive `check_starts` with a scripted engine where a count or a limit matters, and
with the real one where a wrong minimum has to be found. The door tests ask that the check changes
nothing that is stored, returned as JSON or hashed.
"""

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final, get_args, override

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from scipy.optimize import least_squares

import spectrafit as sf
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    BatchItem,
    FitData,
    FitRequest,
    FitResult,
    check_starts,
    fit_spectrum,
    run_batch,
    start_check,
    with_start_check,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.start_check import (
    CLEARLY_LOWER,
    OTHER_STARTS,
    SINGLE_FITS_ONLY,
    other_starts,
    shifted_positions,
    shifted_widths,
)
from spectrafit.fitting.types import (
    BETTER_START_FOUND,
    BetterStart,
    EngineInfo,
    EngineOutcome,
    FitError,
    NamedValue,
    StartCheck,
)
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    OffsetTie,
    ParameterSpec,
    TrueVoigtPeak,
    parameter_specs,
    qualified,
)
from spectrafit.notebook.views import mime_bundle
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.build import build_report, content_digest
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import Report
from spectrafit.report.renderers import render_html, render_markdown
from spectrafit.report.tables import statistics_csv
from spectrafit.steps.paths import PathPolicy, ProjectPath

P = ParameterSpec
X: Final = np.linspace(0.0, 100.0, 201)
NOISE: Final = 0.02
NOTHING: Final = "8 other starts found nothing clearly better"
MANY: Final = (
    ". With 10 free positions this says little: in tests it missed a third of the wrong "
    "fits or more"
)
MISSED: Final = ". In tests this missed about one wrong fit in six"
MISSED_MORE: Final = ". In tests this missed about one wrong fit in four"

LINE: Final = GaussianPeak(id="g", amplitude=P(value=0.5), center=P(value=48.0), sigma=P(value=1.5))
CENTER: Final = qualified(LINE, "center")
SIGMA: Final = qualified(LINE, "sigma")

KINDS: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "gaussian": (("center",), ("sigma",)),
    "lorentzian": (("center",), ("sigma",)),
    "pseudo_voigt": (("center",), ("sigma",)),
    "true_voigt": (("center",), ("sigma", "gamma")),
    "pearson7": (("center",), ("sigma",)),
    "split_pearson7": (("center",), ("sigma_l", "sigma_r")),
    "moffat": (("center",), ("sigma",)),
    "students_t": (("center",), ("sigma",)),
    "log_normal": (("center",), ("sigma",)),
    "split_gaussian": (("center",), ("sigma_l", "sigma_r")),
    "skewed_gaussian": (("center",), ("sigma",)),
    "exp_gaussian": (("center",), ("sigma",)),
    "fano": (("center",), ("gamma",)),
    "breit_wigner": (("center",), ("sigma",)),
    "doniach_sunjic": (("center",), ("sigma",)),
    "harmonic_ir": (("center",), ("sigma",)),
    "asym_ir": (("center",), ("sigma",)),
    "arctan_step": (("center",), ("sigma",)),
    "erfc_step": (("center",), ("sigma",)),
    "tanh_step": (("center",), ("sigma",)),
    # an onset has no width
    "tauc": (("e_gap",), ()),
    # its place is a pure number, shift over rate: neither is on the axis
    "generalised_logistic": ((), ()),
    # decays start at 0, their times and rates are no places
    "double_exponential": ((), ()),
    "kww": ((), ()),
    "exp_over_linear": ((), ()),
    # backgrounds: no line to put somewhere else
    "linear": ((), ()),
    "constant": ((), ()),
    "quadratic": ((), ()),
    "power_law_offset": ((), ()),
    "mgh09_rational": ((), ()),
    "rational_cubic": ((), ()),
    "power_saturation": ((), ()),
    "saturating_exponential": ((), ()),
    "cauchy_dispersion": ((), ()),
}
"""The shifted positions and widths of every kind."""


def _kind(component: type[ComponentModel]) -> str:
    return str(component.model_fields["kind"].default)


def _data(noise: float = NOISE, *, sigma: bool = True, seed: int = 0) -> FitData:
    """Make a high line at 40 and a low one at 48 on a constant.

    Args:
        noise (float): The standard deviation of the noise; 0 for none.
        sigma (bool): Whether the data state it.
        seed (int): The seed of the noise.

    Returns:
        FitData: The spectrum.
    """
    y = 0.1 + np.exp(-0.5 * ((X - 40.0) / 1.5) ** 2) + 0.3 * np.exp(-0.5 * ((X - 48.0) / 1.5) ** 2)
    y += np.random.default_rng(seed).normal(0.0, 1.0, X.size) * noise
    return FitData(
        x=tuple(X.tolist()),
        y=tuple(y.tolist()),
        sigma=(noise,) * X.size if sigma else None,
        axis_unit="eV",
        value_unit="counts",
    )


def _model(center: float) -> FitModel:
    return FitModel(
        components=(
            ConstantBackground(id="bg", c=P(value=0.1)),
            GaussianPeak(
                id="g", amplitude=P(value=0.5), center=P(value=center), sigma=P(value=1.5)
            ),
        )
    )


def _fit(center: float, data: FitData | None = None) -> FitResult:
    return fit_spectrum(FitRequest(model=_model(center), data=data or _data()))


@pytest.fixture(scope="module")
def wrong() -> FitResult:
    return _fit(48.0)


@pytest.fixture(scope="module")
def right() -> FitResult:
    return _fit(40.0)


class _Scripted:
    """An engine that ends each repeat as a script says."""

    def __init__(self, ends: list[EngineOutcome | Exception]) -> None:
        self.ends = ends
        self.asked: list[FitRequest] = []

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="scripted", version="1")

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        raise NotImplementedError

    def solve(self, request: FitRequest) -> EngineOutcome:
        self.asked.append(request)
        end = self.ends[len(self.asked) - 1]
        if isinstance(end, Exception):
            raise end
        return end


def _ended(fit: FitResult, rss: float, **values: float) -> EngineOutcome:
    parameters = tuple(
        p.model_copy(update={"value": values.get(p.name.replace(".", "_"), p.value)})
        for p in fit.outcome.parameters
    )
    return fit.outcome.model_copy(update={"rss": rss, "parameters": parameters})


def _values(outcome: EngineOutcome) -> dict[str, float]:
    return {p.name: p.value for p in outcome.parameters}


@pytest.mark.parametrize("component", get_args(ComponentModel.__value__), ids=_kind)
def test_every_kind_declares_what_is_shifted(component: type[ComponentModel]) -> None:
    spec = P(value=1.0)
    parameters = {name: spec for name, _ in component.DIMENSIONS}
    made = component.model_validate({"id": "a", **parameters})
    assert (shifted_positions(made), shifted_widths(made)) == KINDS[_kind(component)]


def test_the_table_of_kinds_is_complete() -> None:
    assert sorted(KINDS) == sorted(_kind(c) for c in get_args(ComponentModel.__value__))
    assert len(KINDS) == 34


def test_a_wrong_start_warns_with_a_start_that_gets_there(wrong: FitResult) -> None:
    assert wrong.outcome.success
    checked = with_start_check(wrong)
    check = checked.start_check
    assert check is not None
    assert check.better is not None
    assert (check.tried, check.not_made) == (OTHER_STARTS, None)
    assert [p.name for p in check.better.positions] == [CENTER]
    assert check.better.positions[0].value == pytest.approx(40.0, abs=0.1)
    assert [s.name for s in check.better.starts] == [CENTER, SIGMA]
    assert check.better.gain == check.better.chi2 - check.better.better_chi2
    assert check.better.chi2 == wrong.outcome.rss
    starts = {s.name: s.value for s in check.better.starts}
    again = fit_spectrum(
        FitRequest(
            model=_model(starts[CENTER]).model_copy(
                update={
                    "components": (
                        wrong.request.model.components[0],
                        GaussianPeak(
                            id="g",
                            amplitude=P(value=0.5),
                            center=P(value=starts[CENTER]),
                            sigma=P(value=starts[SIGMA]),
                        ),
                    )
                }
            ),
            data=wrong.request.data,
        )
    )
    assert again.outcome.rss == pytest.approx(check.better.better_chi2, rel=1e-9)
    last = checked.shown_warnings[-1]
    assert (last.kind, last.message) == (BETTER_START_FOUND, check.better.text)
    assert checked.shown_warnings[:-1] == wrong.shown_warnings


def test_a_right_start_does_not_warn(right: FitResult) -> None:
    checked = with_start_check(right)
    assert checked.start_check is not None
    assert checked.start_check.better is None
    assert checked.start_check.ended > 0
    assert checked.start_check.text.startswith("8 other starts found nothing clearly better")
    assert checked.shown_warnings == right.shown_warnings


def test_the_check_changes_no_field_no_bit_and_no_original(wrong: FitResult) -> None:
    before = wrong.model_dump_json()
    checked = with_start_check(wrong)
    assert wrong.start_check is None
    assert checked.model_dump_json() == before == wrong.model_dump_json()
    assert all(getattr(checked, name) == getattr(wrong, name) for name in FitResult.model_fields)
    assert FitResult.model_validate_json(before).start_check is None
    schema = FitResult.model_json_schema(mode="serialization")
    fields = {*FitResult.model_fields, *FitResult.model_computed_fields}
    assert set(schema["properties"]) == fields
    assert not {"StartCheck", "BetterStart", "NamedValue"} & set(schema["$defs"])


def test_a_repeat_of_the_check_gives_the_same_answer(wrong: FitResult) -> None:
    assert check_starts(wrong) == check_starts(wrong)


def _two_lines(first: str, second: str) -> FitModel:
    lines = {
        "a": GaussianPeak(id="a", amplitude=P(value=1.0), center=P(value=40.0), sigma=P(value=1.0)),
        "b": GaussianPeak(id="b", amplitude=P(value=0.3), center=P(value=48.0), sigma=P(value=2.0)),
    }
    return FitModel(components=(lines[first], lines[second]))


def test_the_order_of_the_components_does_not_matter() -> None:
    lines = _two_lines("a", "b").components
    one = other_starts(FitRequest(model=_two_lines("a", "b"), data=_data()))
    other = other_starts(FitRequest(model=_two_lines("b", "a"), data=_data()))
    assert one == other
    assert list(one[0]) == [
        *(qualified(line, "center") for line in lines),
        *(qualified(line, "sigma") for line in lines),
    ]


def test_the_shifts_are_the_additive_recurrence_of_the_golden_ratio_and_its_kin() -> None:
    """One dimension steps by 1 / 1.6180, two by 1 / 1.3247 and its square."""
    position = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=P(value=1.0),
                center=P(value=50.0),
                sigma=P(value=2.0, vary=False),
            ),
        )
    )
    golden, plastic = (1.0 + math.sqrt(5.0)) / 2.0, 1.324717957244746
    single = [s[CENTER] for s in other_starts(FitRequest(model=position, data=_data()))]
    assert single == pytest.approx(
        [50.0 + 10.0 * (2.0 * ((0.5 + k / golden) % 1.0) - 1.0) for k in range(1, 9)]
    )
    both = other_starts(FitRequest(model=_model(50.0), data=_data()))
    assert [s[CENTER] for s in both] == pytest.approx(
        [50.0 + 10.0 * (2.0 * ((0.5 + k / plastic) % 1.0) - 1.0) for k in range(1, 9)]
    )
    assert [s[SIGMA] for s in both] == pytest.approx(
        [1.5 * 2.0 ** (2.0 * ((0.5 + k / plastic**2) % 1.0) - 1.0) for k in range(1, 9)]
    )


@given(
    start=st.floats(1.0, 99.0),
    below=st.one_of(st.none(), st.floats(0.0, 50.0)),
    above=st.one_of(st.none(), st.floats(0.0, 50.0)),
    width=st.floats(0.5, 20.0),
)
@settings(max_examples=200, deadline=None)
def test_shifted_starts_are_strictly_inside_the_bounds_and_near(
    start: float, below: float | None, above: float | None, width: float
) -> None:
    low = None if below is None else start - below
    high = None if above is None else start + above
    if low is not None and high is not None and math.nextafter(low, math.inf) >= high:
        high = None
    line = GaussianPeak(
        id="g",
        amplitude=P(value=1.0),
        center=P(value=start, min=low, max=high),
        sigma=P(value=width, min=width / 1.5, max=width * 1.5),
    )
    sets = other_starts(FitRequest(model=FitModel(components=(line,)), data=_data()))
    assert len(sets) == OTHER_STARTS
    for moved in sets:
        assert (-math.inf if low is None else low) < moved[CENTER]
        assert moved[CENTER] < (math.inf if high is None else high)
        assert abs(moved[CENTER] - start) <= 10.0 * (1.0 + 1e-9)
        assert width / 1.5 < moved[SIGMA] < width * 1.5


def test_a_start_between_neighbouring_numbers_stays_and_one_on_a_huge_bound_moves() -> None:
    high = math.nextafter(50.0, math.inf)
    tight = GaussianPeak(
        id="g",
        amplitude=P(value=1.0),
        center=P(value=50.0, min=50.0, max=high),
        sigma=P(value=1e16, min=1e16),
    )
    request = FitRequest(model=FitModel(components=(tight,)), data=_data())
    for moved in other_starts(request):
        assert moved[CENTER] == 50.0
        assert moved[SIGMA] > 1e16


@pytest.mark.parametrize("bound", ["min", "max"])
def test_a_start_on_a_bound_too_large_for_the_margin_moves_to_the_next_number(bound: str) -> None:
    """At 1e16 the numbers are 2 apart, so the margin alone would leave the start on the bound."""
    place = P.model_validate({"value": 1e16, bound: 1e16})
    line = GaussianPeak(id="g", amplitude=P(value=1.0), center=place, sigma=P(value=1.0))
    moved = other_starts(FitRequest(model=FitModel(components=(line,)), data=_data()))
    assert all((s[CENTER] > 1e16) if bound == "min" else (s[CENTER] < 1e16) for s in moved)


def test_a_width_that_starts_at_zero_stays_there() -> None:
    line = TrueVoigtPeak(
        id="v",
        amplitude=P(value=1.0),
        center=P(value=40.0),
        sigma=P(value=1.0),
        gamma=P(value=0.0, min=0.0),
    )
    request = FitRequest(model=FitModel(components=(line,)), data=_data())
    assert {moved[qualified(line, "gamma")] for moved in other_starts(request)} == {0.0}


def test_only_free_positions_and_widths_move_and_ties_are_followed() -> None:
    """The fixed width, the heights, the background and the tie are what the user gave."""
    first = GaussianPeak(
        id="a", amplitude=P(value=0.5), center=P(value=48.0), sigma=P(value=1.5, vary=False)
    )
    second = GaussianPeak(
        id="b",
        amplitude=P(value=0.2),
        center=P(value=56.0, vary=False),
        sigma=P(value=1.5, min=0.3),
    )
    tie = OffsetTie(target=second.ref.center, source=first.ref.center, delta=8.0)
    background = LinearBackground(id="bg", slope=P(value=0.0), intercept=P(value=0.1))
    model = FitModel(components=(first, second, background), ties=(tie,))
    fit = fit_spectrum(FitRequest(model=model, data=_data()))
    given_specs = dict(parameter_specs(fit.request.model))
    core = CoreEngine()
    asked: list[EngineOutcome] = []

    class Seen(_Scripted):
        """Passes each repeat on and keeps it."""

        @override
        def solve(self, request: FitRequest) -> EngineOutcome:
            self.asked.append(request)
            asked.append(core.solve(request))
            return asked[-1]

    engine = Seen([])
    check = check_starts(fit, engine=engine)
    assert len(engine.asked) == OTHER_STARTS
    for request in engine.asked:
        FitRequest.model_validate(request.model_dump())
        assert request.model.ties == model.ties
        moved = {n for n, s in parameter_specs(request.model) if s != given_specs[n]}
        assert moved == {qualified(first, "center"), qualified(second, "sigma")}
        assert all(
            (s.min, s.max, s.vary) == (given_specs[n].min, given_specs[n].max, given_specs[n].vary)
            for n, s in parameter_specs(request.model)
        )
    for outcome in asked:
        ends = _values(outcome)
        assert ends[qualified(second, "center")] == pytest.approx(
            ends[qualified(first, "center")] + 8.0
        )
        assert ends[qualified(first, "sigma")] == 1.5
    assert check.better is not None
    assert [p.name for p in check.better.positions] == [qualified(first, "center")]
    assert check.free_positions == 1


def test_masked_points_do_not_widen_the_axis() -> None:
    data = _data()
    wide = data.model_copy(
        update={
            "x": (*data.x, 1e4),
            "y": (*data.y, math.nan),
            "sigma": (*(data.sigma or ()), 1.0),
            "masked": (len(data.x),),
        }
    )
    assert other_starts(FitRequest(model=_model(48.0), data=wide)) == other_starts(
        FitRequest(model=_model(48.0), data=data)
    )


@pytest.mark.parametrize(
    ("gain", "found"),
    [
        (CLEARLY_LOWER, False),
        (math.nextafter(CLEARLY_LOWER, 0.0), False),
        (math.nextafter(CLEARLY_LOWER, 20.0), True),
        (-5.0, False),
    ],
    ids=["at-the-limit", "just-below", "just-above", "worse"],
)
def test_only_more_than_ten_below_is_clearly_better(
    wrong: FitResult, gain: float, *, found: bool
) -> None:
    fit = wrong.model_copy(update={"outcome": wrong.outcome.model_copy(update={"rss": 16.0})})
    engine = _Scripted([_ended(fit, 16.0 - gain) for _ in range(OTHER_STARTS)])
    assert 16.0 - (16.0 - gain) == pytest.approx(gain)
    exact = 16.0 - (16.0 - gain) > CLEARLY_LOWER
    assert exact is found
    assert (check_starts(fit, engine=engine).better is not None) is found


def test_the_lowest_repeat_that_counts_is_the_one_shown(wrong: FitResult) -> None:
    """Refused, unsuccessful, mirrored and one-point ends are lower here and do not count."""
    top = wrong.outcome.rss
    failed = _ended(wrong, top - 900.0).model_copy(update={"success": False})
    ends: list[EngineOutcome | Exception] = [
        FitError("no", "no"),
        failed,
        _ended(wrong, top - 800.0, g_sigma=-1.0),
        _ended(wrong, top - 700.0, g_sigma=0.0),
        _ended(wrong, top - 600.0, g_sigma=0.2, g_center=44.0),
        _ended(wrong, top - 500.0, g_sigma=0.25, g_center=41.0),
        _ended(wrong, top - 400.0),
        ValueError("not finite"),
    ]
    engine = _Scripted(ends)
    check = check_starts(wrong, engine=engine)
    assert (check.tried, check.ended) == (8, 2)
    assert check.better is not None
    assert check.better.gain == pytest.approx(500.0)
    assert check.better.positions[0].value == 41.0
    assert {s.name: s.value for s in check.better.starts} == other_starts(wrong.request)[5]


def test_a_line_the_fit_itself_shows_on_one_point_does_not_disqualify_a_repeat(
    wrong: FitResult,
) -> None:
    narrow = wrong.model_copy(update={"outcome": _ended(wrong, wrong.outcome.rss, g_sigma=0.1)})
    end = _ended(wrong, wrong.outcome.rss - 50.0, g_sigma=0.1)
    check = check_starts(narrow, engine=_Scripted([end] * OTHER_STARTS))
    assert check.ended == OTHER_STARTS
    assert check.better is not None


def test_repeats_that_all_fail_say_nothing(wrong: FitResult) -> None:
    check = check_starts(wrong, engine=_Scripted([FitError("no", "no")] * OTHER_STARTS))
    assert (check.tried, check.ended, check.better) == (8, 0, None)
    assert check.text == (
        "8 other starts were tried and none of them gave a usable fit, so this check says nothing"
    )


def test_without_errors_the_noise_comes_from_the_better_fit() -> None:
    fit = _fit(48.0, _data(sigma=False))
    better = check_starts(fit).better
    assert better is not None
    assert better.noise_estimated
    variance = better.better_chi2 / fit.outcome.dof
    assert better.gain == pytest.approx((better.chi2 - better.better_chi2) / variance)
    assert "residual sum of squares" in better.text
    assert "times the noise variance estimated from it" in better.text
    assert check_starts(_fit(40.0, _data(sigma=False))).better is None


def test_exact_data_without_errors_give_no_false_alarm_and_no_miss() -> None:
    """Two ends of a fit without noise differ in the last digits, which is no finding."""
    x = tuple(X.tolist())
    y = tuple((0.1 + np.exp(-0.5 * ((X - 40.0) / 1.5) ** 2)).tolist())
    data = FitData(x=x, y=y, axis_unit="eV", value_unit="1")
    fit = _fit(40.2, data)
    lower = [_ended(fit, 0.0) for _ in range(OTHER_STARTS)]
    slightly = fit.model_copy(update={"outcome": fit.outcome.model_copy(update={"rss": 1e-13})})
    assert check_starts(slightly, engine=_Scripted(list(lower))).better is None
    clearly = fit.model_copy(update={"outcome": fit.outcome.model_copy(update={"rss": 1e-3})})
    assert check_starts(clearly, engine=_Scripted(list(lower))).better is not None


@pytest.mark.parametrize("level", [0.0, 1.0, 1e-160])
def test_data_that_are_all_equal_never_divide_by_zero(level: float, right: FitResult) -> None:
    data = right.request.data.model_copy(update={"y": (level,) * X.size, "sigma": None})
    fit = right.model_copy(
        update={
            "request": right.request.model_copy(update={"data": data}),
            "outcome": right.outcome.model_copy(update={"rss": 0.01}),
        }
    )
    check = check_starts(fit, engine=_Scripted([_ended(fit, 0.0)] * OTHER_STARTS))
    assert (check.better is not None) is (level == 1.0)
    assert check.better is None or check.better.gain <= sys.float_info.max


def test_a_model_without_position_or_width_is_not_checked() -> None:
    model = FitModel(
        components=(LinearBackground(id="bg", slope=P(value=0.0), intercept=P(value=0.0)),)
    )
    check = check_starts(fit_spectrum(FitRequest(model=model, data=_data())), engine=_Scripted([]))
    assert (check.tried, check.not_made) == (0, "nothing_to_shift")
    assert check.text == (
        "no other starts were tried: the model has no free position and no free width"
    )


def test_points_at_one_place_or_a_deviance_are_not_checked(right: FitResult) -> None:
    same = right.request.data.model_copy(update={"x": (1.0,) * X.size})
    flat = right.model_copy(update={"request": right.request.model_copy(update={"data": same})})
    assert check_starts(flat, engine=_Scripted([])).not_made == "no_axis_range"
    counted = right.stationarity.model_copy(update={"chi2": None, "deviance": 1.0})
    poisson = right.model_copy(update={"stationarity": counted})
    assert check_starts(poisson, engine=_Scripted([])).not_made == "no_chi2"


@pytest.mark.parametrize(
    ("positions", "ended", "text"),
    [
        (9, 8, NOTHING + MISSED_MORE),
        (9, 6, f"{NOTHING}; 2 of them gave no usable fit{MISSED_MORE}"),
        (4, 8, NOTHING + MISSED),
        (5, 8, NOTHING + MISSED_MORE),
        (10, 8, NOTHING + MANY),
    ],
)
def test_the_text_of_a_check_that_found_nothing(positions: int, ended: int, text: str) -> None:
    check = StartCheck(tried=8, ended=ended, free_positions=positions)
    assert check.text == text
    assert "best fit" not in check.text


def test_the_starts_in_the_warning_are_not_rounded() -> None:
    """On an axis far from zero eight digits would move a start by a good part of a line."""
    x = 712340.0 + np.linspace(0.0, 10.0, 201)
    line = GaussianPeak(
        id="g", amplitude=P(value=0.5), center=P(value=712344.9), sigma=P(value=0.05)
    )
    data = FitData(x=tuple(x), y=tuple(x), axis_unit="eV", value_unit="counts")
    model = FitModel(components=(line,))
    for starts in other_starts(FitRequest(model=model, data=data)):
        named = tuple(NamedValue(name=name, value=value, unit="") for name, value in starts.items())
        better = BetterStart(
            chi2=2.0,
            better_chi2=1.0,
            gain=1.0,
            noise_estimated=False,
            starts=named,
            positions=(),
        )
        told = better.text.partition("fit again from ")[2].partition(". The result")[0]
        read = {
            name: float(value) for name, _, value in (t.partition(" = ") for t in told.split(", "))
        }
        assert read == dict(starts)


def test_the_text_of_the_warning_word_for_word() -> None:
    edge = GaussianPeak(id="edge", amplitude=P(value=1.0), center=P(value=1.0), sigma=P(value=1.0))
    better = BetterStart(
        chi2=512.25,
        better_chi2=401.5,
        gain=110.75,
        noise_estimated=False,
        starts=(
            NamedValue(name=qualified(edge, "center"), value=7119.5, unit="eV"),
            NamedValue(name=qualified(edge, "sigma"), value=1.25),
        ),
        positions=(NamedValue(name=qualified(edge, "center"), value=7120.0, unit="eV"),),
    )
    assert better.text == (
        "another start gives a clearly better fit: its chi2 is 401.5 instead of 512.25, which is "
        "110.75 lower. It ends at edge.center = 7120 eV. To get it, fit again from edge.center = "
        "7119.5 eV, edge.sigma = 1.25. The result shown here is the one from your start values "
        "and was not changed"
    )
    check = StartCheck(tried=8, ended=8, free_positions=1, better=better)
    assert check.text == (
        "8 other starts tried, and one gives a clearly better fit; see the warning "
        "better_start_found"
    )
    guessed = better.model_copy(update={"noise_estimated": True, "gain": 95.0})
    assert "110.75 lower, 95 times the noise variance estimated from it. It" in guessed.text


@pytest.mark.parametrize(
    ("tried", "ended", "reason"),
    [(8, 9, None), (0, 0, None), (8, 8, "nothing_to_shift")],
)
def test_counts_that_contradict_each_other_are_refused(
    tried: int, ended: int, reason: str | None
) -> None:
    with pytest.raises(ValidationError):
        StartCheck.model_validate(
            {"tried": tried, "ended": ended, "free_positions": 1, "not_made": reason}
        )


def test_the_better_start_ends_in_the_minimum_scipy_finds(wrong: FitResult) -> None:
    better = check_starts(wrong).better
    assert better is not None
    y = np.asarray(wrong.request.data.y)

    def residuals(v: Vector) -> Vector:
        return (v[0] + v[1] * np.exp(-0.5 * ((X - v[2]) / v[3]) ** 2) - y) / NOISE

    starts = {s.name: s.value for s in better.starts}
    found = least_squares(residuals, [0.1, 0.5, starts[CENTER], starts[SIGMA]])
    assert 2.0 * found.cost == pytest.approx(better.better_chi2, rel=1e-8)
    assert found.x[2] == pytest.approx(better.positions[0].value, abs=1e-5)
    stuck = least_squares(residuals, [0.1, 0.5, 48.0, 1.5])
    assert 2.0 * stuck.cost == pytest.approx(better.chi2, rel=1e-6)


@given(
    seed=st.integers(0, 10_000),
    shift=st.sampled_from([-64.0, 32.0, 1024.0]),
    scale=st.sampled_from([2.0**-10, 0.25, 8.0, 1024.0]),
    center=st.sampled_from([40.0, 48.0]),
    sigma=st.booleans(),
)
@settings(max_examples=100, deadline=None)
def test_the_verdict_ignores_the_origin_of_the_axis_and_the_unit_of_the_values(
    seed: int, shift: float, scale: float, center: float, *, sigma: bool
) -> None:
    """Moving the axis, or values and errors by one factor, moves the starts and nothing else."""
    data = _data(seed=seed, sigma=sigma)
    moved = FitData(
        x=tuple(x + shift for x in data.x),
        y=tuple(y * scale for y in data.y),
        sigma=None if data.sigma is None else tuple(s * scale for s in data.sigma),
        axis_unit="eV",
        value_unit="counts",
    )
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=P(value=0.1 * scale)),
            GaussianPeak(
                id="g",
                amplitude=P(value=0.5 * scale),
                center=P(value=center + shift),
                sigma=P(value=1.5),
            ),
        )
    )
    one = check_starts(_fit(center, data))
    other = check_starts(fit_spectrum(FitRequest(model=model, data=moved)))
    assert (one.better is None) is (other.better is None) is (center == 40.0)
    if one.better is not None and other.better is not None:
        assert other.better.gain == pytest.approx(one.better.gain, rel=1e-4)
        assert other.better.positions[0].value - shift == pytest.approx(
            one.better.positions[0].value, abs=1e-3
        )
    before, after = (
        other_starts(FitRequest(model=_model(center), data=data)),
        other_starts(FitRequest(model=model, data=moved)),
    )
    for first, second in zip(before, after, strict=True):
        assert second[CENTER] - shift == pytest.approx(first[CENTER], abs=1e-9)
        assert second[SIGMA] == pytest.approx(first[SIGMA], rel=1e-12)


OPTIONS: Final = ColumnsOptions(
    axis_unit="eV",
    value_unit="counts",
    value_indices=(1,),
    sigma_indices=(2,),
    table=TableFormat(delimiter=",", header_rows=1),
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    init_project(tmp_path)
    data = _data()
    np.savetxt(
        tmp_path / "s.csv",
        np.column_stack([data.x, data.y, data.sigma or ()]),
        delimiter=",",
        header="energy,signal,error",
        comments="",
        fmt="%.17g",
    )
    return tmp_path


def _read(root: Path) -> tuple[ProjectSession, str]:
    session = sf.open_project(root)
    path = ProjectPath.model_validate("s.csv")
    (source,) = sf.read(path=path, options=OPTIONS, project=session).content_ids
    return session, source


def test_the_notebook_door_checks_and_stores_the_same_with_and_without(root: Path) -> None:
    session, source = _read(root)
    on = sf.fit(source=source, model=_model(48.0), project=session)
    off = sf.fit(source=source, model=_model(48.0), project=session, start_check=False)
    assert on.start_check is not None
    assert on.start_check.better is not None
    assert off.start_check is None
    assert on.model_dump_json() == off.model_dump_json()
    assert on.result_id == off.result_id
    assert on.result_id is not None
    _, first, second = session.operations.entries()
    assert first.model_copy(update={"operation_id": second.operation_id}) == second
    sf.commit(target=on.result_id, project=session)
    files = [p for p in root.rglob("*") if p.is_file()]
    assert files
    assert not [p for p in files if b"start_check" in p.read_bytes()]
    assert not [p for p in files if BETTER_START_FOUND.encode() in p.read_bytes()]


def _plain(shown: BaseModel) -> str:
    bundle = mime_bundle(shown)
    assert bundle is not None
    return " ".join(bundle.plain.split())


def test_the_notebook_shows_the_line_and_the_warning(wrong: FitResult, right: FitResult) -> None:
    assert "other starts" not in _plain(right)
    assert NOTHING in _plain(with_start_check(right))
    assert BETTER_START_FOUND in _plain(with_start_check(wrong))


def _cli(capsys: pytest.CaptureFixture[str], *words: str) -> tuple[str, str]:
    assert run_cli(app, list(words)) == 0
    said = capsys.readouterr()
    return said.out, said.err


def test_the_command_checks_unless_told_not_to(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, source = _read(root)
    fit = ("fit", "fit", "--project", str(root), "--source", source, "--yes", "--model")
    wrong, right = _model(48.0).model_dump_json(), _model(40.0).model_dump_json()
    out, _ = _cli(capsys, *fit, wrong)
    assert f"  {BETTER_START_FOUND}: another start gives a clearly better fit" in out
    assert "other starts: 8 other starts tried, and one gives a clearly better fit" in out
    out, _ = _cli(capsys, *fit, right)
    assert f"other starts: {NOTHING}" in out
    out, _ = _cli(capsys, *fit, wrong, "--no-start-check")
    assert "other start" not in out
    assert "another start" not in out
    on, warned = _cli(capsys, *fit, wrong, "--json")
    off, silent = _cli(capsys, *fit, wrong, "--json", "--no-start-check")
    assert on == off
    assert warned.startswith(f"warning: {BETTER_START_FOUND}: another start")
    assert BETTER_START_FOUND not in silent


@pytest.mark.anyio
async def test_the_tool_checks_unless_told_not_to(root: Path) -> None:
    _, source = _read(root)
    server = build_server(project=open_project(root, policy=PathPolicy.STRICT))

    def step(center: float) -> dict[str, object]:
        return {"source": source, "model": json.loads(_model(center).model_dump_json())}

    async with Client(server) as client:
        on = await client.call_tool("fit_fit", {"step": step(48.0)})
        off = await client.call_tool("fit_fit", {"step": step(48.0), "start_check": False})
        right = await client.call_tool("fit_fit", {"step": step(40.0)})
        (tool,) = [t for t in await client.list_tools() if t.name == "fit_fit"]
        (commit,) = [t for t in await client.list_tools() if t.name == "fit_fit_commit"]

    def notes(blocks: list[object]) -> list[str]:
        return [str(b.text) for b in blocks if hasattr(b, "text")]

    warning = [t for t in notes(list(on.content)) if t.startswith("warning: better_start_found: ")]
    assert len(warning) == 1
    assert "another start gives a clearly better fit" in warning[0]
    assert not [t for t in notes(list(off.content)) if "other start" in t]
    assert [t for t in notes(list(right.content)) if t.startswith(f"other starts: {NOTHING}")]
    assert on.structured_content == off.structured_content
    assert tool.input_schema["required"] == ["step"]
    assert "start_check" in tool.input_schema["properties"]
    assert "start_check" not in commit.input_schema["properties"]


def _forbid(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(fit: FitResult) -> StartCheck:
        message = f"checked a fit of {len(fit.request.data.x)} points"
        raise AssertionError(message)

    monkeypatch.setattr(start_check, "check_starts", refuse)


def test_the_unit_the_step_and_series_never_check(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, source = _read(root)
    _forbid(monkeypatch)
    with pytest.raises(AssertionError, match="checked a fit"):
        sf.fit(source=source, model=_model(40.0), project=session)
    assert _fit(48.0).start_check is None
    assert Fit(source=source, model=_model(40.0)).run(session.fetch).start_check is None
    table = run_batch([BatchItem(label="a", data=_data())], _model(40.0))
    assert SINGLE_FITS_ONLY in _plain(table)
    joint = sf.joint(sources=(source,), model=_model(40.0), project=session)
    assert SINGLE_FITS_ONLY in _plain(joint)


def test_a_fit_with_an_outcome_beside_it_equals_the_one_read_back() -> None:
    fit = _fit(40.0)
    checked = fit.with_start_check(check_starts(fit))
    assert checked.start_check is not None
    read = FitResult.model_validate_json(checked.model_dump_json())
    assert read.start_check is None
    assert checked == read == fit
    assert read == checked
    assert hash(checked) == hash(fit)
    assert checked != _fit(48.0)
    assert checked != "a fit"
    assert checked.start_check is not None


@pytest.mark.parametrize("field", sorted(FitResult.model_fields))
def test_every_field_of_a_checked_fit_counts_when_two_are_compared(
    right: FitResult, field: str
) -> None:
    checked = right.with_start_check(check_starts(right))
    other = right.model_copy(update={field: "another value"})
    assert checked != other
    assert other != checked


def test_a_report_with_the_line_beside_it_equals_the_one_read_back() -> None:
    report = ReportBuild(request=FitRequest(model=_model(40.0), data=_data()), title="t").run()
    line = report.other_starts
    assert line is not None
    read = Report.model_validate_json(report.model_dump_json())
    assert read.other_starts is None
    assert report == read
    assert read == report
    assert hash(report) == hash(read)
    assert report.other_starts == line
    assert report != "a report"
    for field in Report.model_fields:
        other = read.model_copy(update={field: "another value"})
        assert report != other, field
        assert other != report, field


def test_a_watch_never_checks_and_says_so(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "in").mkdir()
    (root / "s.csv").rename(root / "in" / "s.csv")
    _forbid(monkeypatch)
    words = (
        "watch",
        "--project",
        str(root),
        "--folder",
        "in",
        "--ticks",
        "3",
        "--interval",
        "0.01",
    )
    options = ("--options", OPTIONS.model_dump_json(), "--model", _model(40.0).model_dump_json())
    out, err = _cli(capsys, *words, *options)
    assert out.splitlines().count(f"fits of this watch: {SINGLE_FITS_ONLY}") == 1
    assert SINGLE_FITS_ONLY not in err


def test_a_joint_fit_says_that_it_is_not_checked(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, source = _read(root)
    model = _model(40.0).model_dump_json()
    words = ("fit", "joint", "--project", str(root), "--sources", json.dumps([source]))
    out, _ = _cli(capsys, *words, "--model", model, "--yes")
    assert f"other starts: {SINGLE_FITS_ONLY}" in out


@pytest.mark.parametrize(("center", "found"), [(48.0, True), (40.0, False)])
def test_the_report_says_it_in_one_line_and_keeps_its_form(center: float, *, found: bool) -> None:
    request = FitRequest(model=_model(center), data=_data())
    report = ReportBuild(request=request, title="t").run()
    plain = build_report(fit_spectrum(request), title="t")
    line = report.other_starts
    assert line is not None
    assert line.startswith("8 other starts tried" if found else NOTHING)
    kinds = [w.kind for w in report.warnings]
    assert kinds == [*(w.kind for w in plain.warnings), *([BETTER_START_FOUND] if found else [])]
    assert json.loads(report.model_dump_json()).keys() == json.loads(plain.model_dump_json()).keys()
    assert (content_digest(report) == content_digest(plain)) is not found
    assert plain.other_starts is None
    for text in (render_markdown(report), render_html(report), statistics_csv(report)):
        assert "other starts" in text
    assert "other starts" not in render_markdown(plain)
    assert "other starts" in _plain(report)
    assert Report.model_validate_json(report.model_dump_json()).warnings == report.warnings


def test_the_report_of_a_stored_result_works_it_out_again(root: Path) -> None:
    session, source = _read(root)
    fit = sf.fit(source=source, model=_model(48.0), project=session, start_check=False)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    report = sf.build_report(target=fit.result_id, title="t", project=session)
    assert report.warnings[-1].kind == BETTER_START_FOUND


def test_the_check_is_no_parameter_of_the_step() -> None:
    assert Fit.repeats_starts
    assert not {"start_check", "repeats_starts"} & Fit.model_fields.keys()
