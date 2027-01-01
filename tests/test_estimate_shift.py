"""A fit whose estimates the bend of the model shifts warns ``shifted_estimates``.

The expected shift never comes from the code under test. For ``exp`` of one level it is the closed
form ``-se / 2``; for a Gaussian the full second derivatives are written out and Box's formula is
summed as printed; and the mean of simulated fits, solved by Newton steps written here, is the shift
itself. The doors are asked one by one, as for the warning on correlated residuals.
"""

import asyncio
import functools
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from fastmcp import Client
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.longhand_project import make_project

import spectrafit as sf
from spectrafit.assess.covariance import t0_covariance
from spectrafit.assess.lenses.correlation import ensemble_from_table
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    BatchItem,
    EstimateShiftWarning,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    TrfSettings,
    default_engine,
    fit_spectrum,
    results_csv,
    run_batch,
)
from spectrafit.fitting import estimate_shift as unit
from spectrafit.fitting.autocorrelation import residual_correlation
from spectrafit.fitting.estimate_shift import estimate_shifts
from spectrafit.fitting.joint import fit_joint, stored_joint
from spectrafit.fitting.linearisation import Linearisation, linearise
from spectrafit.fitting.run import fit_data_from_signal, modelled_result
from spectrafit.fitting.stationarity import stationarity_from
from spectrafit.fitting.t0 import t0_from
from spectrafit.fitting.types import JointInput, JointRequest
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project import ModelledResult, content_hash, uncertainty
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import OperationRef, RawSignal
from spectrafit.project.uncertainty import Covariance, reason_message
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.verify import _without_new_reason
from spectrafit.steps.paths import PathPolicy, ProjectPath
from spectrafit.synthetic.gate import METHOD_T0_CURRENT, MethodRow, run_gate
from spectrafit.synthetic.gate_cases import CaseName, Scaling, case_request
from spectrafit.synthetic.scenarios import ScenarioName, scenario

type Vector = npt.NDArray[np.float64]

KIND: Final = "shifted_estimates"
SENTENCE: Final = "The estimates are probably shifted by more than a tenth of an error bar"
"""How the warning starts, whatever the size of the shift."""
LEVEL: Final = ConstantBackground(id="k", c=ParameterSpec(value=0.0))
THETA: Final = qualified(LEVEL, "c")
OPERATION: Final = OperationRef(name="fit", digest="sha256:" + "2" * 64)
CLOSEST: Final[tuple[CaseName, ...]] = ("G1", "P2", "X1", "G5")
"""A plain peak, and the three cases that must stay silent whose shifts are the largest."""


def _data(x: Vector, y: Vector, sigma: float | None, masked: tuple[int, ...] = ()) -> FitData:
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else (sigma,) * x.size,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )


def _shifts(lin: Linearisation) -> dict[str, float]:
    return estimate_shifts(lin, t0_from(lin, stationarity=stationarity_from(lin)))


def _of_fit(request: FitRequest) -> dict[str, float]:
    """Return the predicted shifts at the endpoint of a fit.

    Returns:
        dict[str, float]: By qualified name.
    """
    result, engine = fit_spectrum(request), default_engine()
    endpoint = {p.name: p.value for p in result.outcome.parameters}
    lin = linearise(
        lambda v: engine.evaluate(request.model, request.data, v),
        request.model,
        request.data,
        endpoint,
    )
    return estimate_shifts(lin, result.uncertainty)


@functools.cache
def _case(name: CaseName, replicate: int = 0, scaling: Scaling = "absolute") -> FitResult:
    return fit_spectrum(case_request(name, replicate, scaling))


def _warned(result: FitResult) -> bool:
    return [w.kind for w in result.warnings].count(KIND) == 1


def _exponential(theta: float, n: int, sigma: float) -> dict[str, float]:
    """Return the shift of ``theta`` in ``y = exp(theta)`` measured ``n`` times.

    Returns:
        dict[str, float]: The shift in error bars.
    """
    x = np.arange(float(n))

    def curve(values: Mapping[str, float]) -> Vector:
        return np.full(n, math.exp(values[THETA]))

    data = _data(x, np.full(n, math.exp(theta)), sigma)
    return _shifts(linearise(curve, FitModel(components=(LEVEL,)), data, {THETA: theta}))


@settings(deadline=None)
@given(theta=st.floats(-3.0, 3.0), n=st.integers(2, 40), relative=st.floats(1e-4, 0.5))
def test_the_shift_of_an_exponential_is_half_its_error_bar_downwards(
    theta: float, n: int, relative: float
) -> None:
    """``log`` of a mean of ``n`` values is low by ``se^2 / 2``, with ``se = sigma / (y sqrt(n))``.

    The step is a thousandth of the height of the curve, up to 20 here, which leaves 3e-5.
    """
    found = _exponential(theta, n, relative * math.exp(theta))
    assert found[THETA] == pytest.approx(-relative / math.sqrt(n) / 2.0, rel=1e-4)


def _written_out(p: Vector, x: Vector) -> tuple[Vector, Vector, Vector]:
    """Return a Gaussian with its first and second derivatives, by hand.

    Returns:
        tuple[Vector, Vector, Vector]: The curve ``(n,)``, ``(n, 3)`` and ``(n, 3, 3)`` for height,
            centre and width.
    """
    a, c, s = p
    z = (x - c) / s
    g = np.exp(-0.5 * z**2)
    first = np.stack([g, a * g * z / s, a * g * z**2 / s], axis=1)
    second = np.empty((x.size, 3, 3))
    second[:, 0, 0] = 0.0
    second[:, 0, 1] = second[:, 1, 0] = g * z / s
    second[:, 0, 2] = second[:, 2, 0] = g * z**2 / s
    second[:, 1, 1] = a * g * (z**2 - 1.0) / s**2
    second[:, 1, 2] = second[:, 2, 1] = a * g * (z**3 - 2.0 * z) / s**2
    second[:, 2, 2] = a * g * (z**4 - 3.0 * z**2) / s**2
    return a * g, first, second


GAUSS: Final = np.array([10.0, 0.3, 1.2])
AXIS: Final[Vector] = np.linspace(-0.5, 5.0, 41)
"""Cuts one flank off, so that height, centre and width are all shifted."""


def _box(noise: float) -> Vector:
    """Sum Box's formula as printed, over the full second derivatives of the Gaussian.

    Returns:
        Vector: The shift of height, centre and width in error bars.
    """
    _, first, second = _written_out(GAUSS, AXIS)
    c = np.linalg.inv(first.T @ first / noise**2)
    m = np.einsum("ijk,jk->i", second / noise, c)
    shift = -0.5 * c @ (first / noise).T @ m
    return np.asarray(shift / np.sqrt(np.diag(c)))


def _peak(**specs: ParameterSpec) -> GaussianPeak:
    start = {
        name: ParameterSpec(value=value)
        for name, value in zip(("amplitude", "center", "sigma"), GAUSS.tolist(), strict=True)
    }
    return GaussianPeak.model_validate({"id": "g", **start, **specs})


def _at_the_peak() -> dict[str, float]:
    names = [qualified(_peak(), name) for name in ("amplitude", "center", "sigma")]
    return dict(zip(names, GAUSS.tolist(), strict=True))


def _gauss_fit(noise: float | None, y: Vector, **specs: ParameterSpec) -> FitRequest:
    return FitRequest(model=FitModel(components=(_peak(**specs),)), data=_data(AXIS, y, noise))


@pytest.mark.parametrize("noise", [0.01, 1.0, 3.0])
def test_the_shift_is_boxs_sum_over_all_second_derivatives(noise: float) -> None:
    found = _of_fit(_gauss_fit(noise, _written_out(GAUSS, AXIS)[0]))
    assert list(found.values()) == pytest.approx(_box(noise).tolist(), rel=1e-4, abs=1e-9)


def test_the_shift_grows_with_the_noise_the_residuals_show() -> None:
    """Without a sigma the noise is ``sqrt(RSS / dof)``, and the shift in error bars is as large."""
    y = _written_out(GAUSS, AXIS)[0] + np.random.default_rng(5).normal(0.0, 1.0, AXIS.size)
    scaled = fit_spectrum(_gauss_fit(None, y))
    noise = math.sqrt(scaled.outcome.rss / (AXIS.size - 3))
    unit_noise = _of_fit(_gauss_fit(1.0, y))
    found = _of_fit(_gauss_fit(None, y))
    assert list(found.values()) == pytest.approx([noise * b for b in unit_noise.values()], rel=1e-6)


def test_the_mean_of_simulated_fits_is_shifted_as_predicted() -> None:
    """4000 pairs of data sets with noise ``e`` and ``-e``: the mean of their estimates.

    A pair cancels the linear part of the noise, so the mean of the pairs is known to a few per
    cent of itself; single fits would need 100 times as many. The noise is 1 on a height of 10.
    Terms of fourth order, left out of the formula, are allowed for by 10 %.
    """
    noise, pairs = 1.0, 4000
    draws = np.random.default_rng(20261107).normal(0.0, noise, (pairs, AXIS.size))
    curve, first, _ = _written_out(GAUSS, AXIS)
    bars = np.sqrt(np.diag(np.linalg.inv(first.T @ first))) * noise
    means = np.array(
        [0.5 * (_newton(curve + e) + _newton(curve - e)) - GAUSS for e in draws],
    )
    shift, spread = means.mean(axis=0) / bars, means.std(axis=0) / bars / math.sqrt(pairs)
    predicted = _box(noise)
    assert np.all(np.abs(predicted) > 0.02), predicted
    allowed = 4.0 * spread + 0.1 * np.abs(predicted)
    assert np.all(np.abs(shift - predicted) < allowed), (shift, predicted, allowed)


def _newton(y: Vector) -> Vector:
    """Fit the Gaussian by Gauss-Newton steps from the truth.

    Returns:
        Vector: Height, centre and width.
    """
    p = GAUSS.copy()
    for _ in range(30):
        curve, first, _ = _written_out(p, AXIS)
        step = np.linalg.lstsq(first, y - curve, rcond=None)[0]
        p = p + step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return p


@settings(deadline=None, max_examples=100)
@given(factor=st.floats(1e-6, 1e6), offset=st.floats(-1e4, 1e4))
def test_the_shift_ignores_the_unit_of_the_value_and_the_origin_of_the_axis(
    factor: float, offset: float
) -> None:
    """Value and sigma times a factor, and the axis moved, give the same shift in error bars."""
    a, c, s = GAUSS.tolist()
    model = FitModel(components=(_peak(),))
    x = AXIS + offset

    def curve(v: Mapping[str, float]) -> Vector:
        height, centre, width = v.values()
        return height * np.exp(-0.5 * ((x - centre) / width) ** 2)

    names = [qualified(model.components[0], n) for n in ("amplitude", "center", "sigma")]
    at = dict(zip(names, (a * factor, c + offset, s), strict=True))
    lin = linearise(curve, model, _data(x, curve(at), factor), at)
    assert list(_shifts(lin).values()) == pytest.approx(_box(1.0).tolist(), rel=1e-3, abs=1e-6)


@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e3])
def test_a_straight_model_shifts_nothing(sigma: float) -> None:
    line = LinearBackground(
        id="bg", slope=ParameterSpec(value=2.0), intercept=ParameterSpec(value=5.0)
    )
    data = _data(AXIS, 2.0 * AXIS + 5.0, sigma)
    found = _of_fit(FitRequest(model=FitModel(components=(line,)), data=data))
    assert len(found) == 2
    assert max(map(abs, found.values())) < 1e-6


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_every_fit_of_the_weak_shoulder_warns_and_blames_no_component(scaling: Scaling) -> None:
    for replicate in range(10):
        result = _case("G3", replicate, scaling)
        assert _warned(result)
        (found,) = (w for w in result.warnings if isinstance(w, EstimateShiftWarning))
        assert found.shift > unit.SHIFT_LIMIT
        assert set(found.parameters) <= set(result.sigmas.with_sigma)
        assert found.message.startswith(SENTENCE)
        sizes = {n: abs(b) for n, b in _of_fit(result.request).items() if n in found.parameters}
        worst = max(sizes, key=sizes.__getitem__)
        assert f"(most of all {worst}, by about {sizes[worst]:.2g} error bars)" in found.message
        assert "Look at the profile intervals before quoting them." in found.message
        for word in ("weak", "needed", "required", "remove"):
            assert word not in found.message


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
@pytest.mark.parametrize("name", CLOSEST)
def test_good_fits_stay_silent(name: CaseName, scaling: Scaling) -> None:
    for replicate in range(10):
        result = _case(name, replicate, scaling)
        assert not _warned(result)
        assert KIND not in result.uncertainty.verdict.reasons


@pytest.mark.parametrize(("ratio", "warns"), [(0.999, False), (1.001, True)])
def test_the_limit_is_a_tenth_of_an_error_bar(*, ratio: float, warns: bool) -> None:
    """``exp`` shifts by half its error bar, so an error bar of 0.2 stands at the limit."""
    x, theta = np.array([0.0, 1.0]), 0.7
    y = math.exp(theta)
    data = _data(x, np.full(2, y), 0.2 * math.sqrt(2.0) * ratio * y)
    lin = linearise(
        lambda v: np.full(2, math.exp(v[THETA])),
        FitModel(components=(LEVEL,)),
        data,
        {THETA: theta},
    )
    t0 = t0_from(lin, stationarity=stationarity_from(lin))
    found = unit.estimate_shift_warning(lin, t0, (THETA,))
    assert (found is not None) is warns
    assert unit.estimate_shift_warning(lin, t0, ()) is None


def test_a_shift_equal_to_the_limit_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _case("G1")
    lin = _lin(result.request, result)
    sizes = [abs(b) for b in estimate_shifts(lin, result.uncertainty).values()]
    judged = result.sigmas.with_sigma
    monkeypatch.setattr(unit, "SHIFT_LIMIT", max(sizes))
    assert unit.estimate_shift_warning(lin, result.uncertainty, judged) is None
    monkeypatch.setattr(unit, "SHIFT_LIMIT", math.nextafter(max(sizes), 0.0))
    assert unit.estimate_shift_warning(lin, result.uncertainty, judged) is not None


def _lin(request: FitRequest, result: FitResult) -> Linearisation:
    engine = default_engine()
    endpoint = {p.name: p.value for p in result.outcome.parameters}
    return linearise(
        lambda v: engine.evaluate(request.model, request.data, v),
        request.model,
        request.data,
        endpoint,
    )


def test_an_endpoint_that_is_no_minimum_is_left_to_the_warning_that_says_so() -> None:
    result = _case("D4")
    assert not result.stationarity.passed
    assert not _warned(result)
    assert estimate_shifts(_lin(result.request, result), result.uncertainty) == {}


def test_an_unchecked_endpoint_and_a_foreign_linearisation_have_no_shift() -> None:
    lin = _lin(_case("G3").request, _case("G3"))
    assert estimate_shifts(lin, t0_from(lin)) == {}
    checked = t0_from(lin, stationarity=stationarity_from(lin))
    assert estimate_shifts(lin.model_copy(update={"scales": ()}), checked) == {}


def test_a_rank_deficient_fit_has_no_shift() -> None:
    result = _case("D2")
    assert not isinstance(result.uncertainty.covariance, Covariance)
    assert not _warned(result)
    assert estimate_shifts(_lin(result.request, result), result.uncertainty) == {}


def test_a_fit_without_a_degree_of_freedom_is_judged_by_its_given_sigma() -> None:
    x = np.array([-1.0, 0.5, 2.0])
    curve, first, second = _written_out(GAUSS, x)
    request = FitRequest(model=FitModel(components=(_peak(),)), data=_data(x, curve, 0.01))
    assert fit_spectrum(request).stationarity.dof == 0
    c = np.linalg.inv(first.T @ first)
    shift = -0.5 * c @ first.T @ np.einsum("ijk,jk->i", second, c)
    expected = 0.01 * shift / np.sqrt(np.diag(c))
    found = _of_fit(request)
    assert list(found.values()) == pytest.approx(expected.tolist(), rel=1e-4, abs=1e-8)


def test_an_exact_fit_without_a_sigma_has_no_shift() -> None:
    result = fit_spectrum(_gauss_fit(None, _written_out(GAUSS, AXIS)[0]))
    assert not isinstance(result.uncertainty.covariance, Covariance)
    assert not _warned(result)


def test_a_fixed_parameter_is_not_judged_and_the_others_are() -> None:
    """A fixed width leaves Box's sum over height and centre."""
    y = _written_out(GAUSS, AXIS)[0]
    fixed = _of_fit(_gauss_fit(1.0, y, sigma=ParameterSpec(value=1.2, vary=False)))
    _, first, second = _written_out(GAUSS, AXIS)
    c = np.linalg.inv(first[:, :2].T @ first[:, :2])
    m = np.einsum("ijk,jk->i", second[:, :2, :2], c)
    expected = -0.5 * c @ first[:, :2].T @ m / np.sqrt(np.diag(c))
    assert list(fixed.values()) == pytest.approx(expected.tolist(), rel=1e-4, abs=1e-8)


def test_a_tied_parameter_is_not_judged_and_its_bend_counts_for_the_one_it_follows() -> None:
    """Two peaks with one width: Box's sum over both heights, both centres and the shared width."""
    width = ParameterSpec(value=1.2, vary=False)
    twin = _peak(center=ParameterSpec(value=20.3), sigma=width).model_copy(update={"id": "h"})
    x = np.linspace(-0.5, 25.0, 121)
    one, two = _written_out(GAUSS, x), _written_out(GAUSS + np.array([0.0, 20.0, 0.0]), x)
    tie = OffsetTie(
        target=ParamRef(kind="gaussian", id="h", param="sigma"),
        source=ParamRef(kind="gaussian", id="g", param="sigma"),
        delta=0.0,
    )
    model = FitModel(components=(_peak(), twin), ties=(tie,))
    tied = _of_fit(FitRequest(model=model, data=_data(x, one[0] + two[0], 1.0)))
    assert qualified(twin, "sigma") not in tied

    first, second = np.zeros((x.size, 5)), np.zeros((x.size, 5, 5))
    for (_, slope, bend), at in ((one, [0, 1, 2]), (two, [3, 4, 2])):
        first[:, at] += slope
        second[np.ix_(range(x.size), at, at)] += bend
    c = np.linalg.inv(first.T @ first)
    shift = -0.5 * c @ first.T @ np.einsum("ijk,jk->i", second, c) / np.sqrt(np.diag(c))
    assert list(tied.values()) == pytest.approx(shift.tolist(), rel=1e-3, abs=1e-6)


def test_a_parameter_held_at_a_bound_is_not_judged_and_the_others_are() -> None:
    y = _written_out(GAUSS, AXIS)[0]
    width = ParameterSpec(value=0.9, min=0.1, max=1.0)
    request = _gauss_fit(1.0, y, sigma=width)
    result = fit_spectrum(request)
    held = qualified(_peak(), "sigma")
    assert result.stationarity.held == (held,)
    found = estimate_shifts(_lin(request, result), result.uncertainty)
    assert held not in found
    assert len(found) == 2


def test_a_parameter_that_stands_on_its_bound_leaves_no_room_for_a_step() -> None:
    """The data want the bound itself: nothing holds the width, and no step fits both ways."""
    lin = linearise(
        lambda v: _written_out(np.array(list(v.values())), AXIS)[0],
        FitModel(components=(_peak(sigma=ParameterSpec(value=1.2, min=1.2)),)),
        _data(AXIS, _written_out(GAUSS, AXIS)[0], 1.0),
        _at_the_peak(),
    )
    t0 = t0_from(lin, stationarity=stationarity_from(lin))
    assert isinstance(t0.covariance, Covariance)
    assert len(t0.covariance.names) == 3
    assert estimate_shifts(lin, t0) == {}


@pytest.mark.parametrize("room", [1e-1, 1e-2])
def test_a_step_near_a_bound_stays_in_the_box(room: float) -> None:
    """The step shrinks to the room, and the shift stays right."""
    floor = 1.2 - room * unit.STEP
    seen: list[float] = []

    def curve(v: Mapping[str, float]) -> Vector:
        p = np.array(list(v.values()))
        seen.append(float(p[2]))
        return _written_out(p, AXIS)[0]

    lin = linearise(
        curve,
        FitModel(components=(_peak(sigma=ParameterSpec(value=1.2, min=floor)),)),
        _data(AXIS, _written_out(GAUSS, AXIS)[0], 1.0),
        _at_the_peak(),
    )
    found = _shifts(lin)
    assert min(seen) >= floor - 1e-15
    assert list(found.values()) == pytest.approx(_box(1.0).tolist(), rel=1e-2, abs=1e-4)


@pytest.mark.parametrize("broken", ["nan", "raises"])
def test_a_model_that_breaks_beside_the_endpoint_raises_nothing(broken: str) -> None:
    """The model gives the curve at the endpoint and none, or an error, beside it."""
    lin = linearise(
        lambda v: np.exp(np.full(AXIS.size, v[THETA])),
        FitModel(components=(LEVEL,)),
        _data(AXIS, np.full(AXIS.size, math.e), 1.0),
        {THETA: 1.0},
    )
    t0 = t0_from(lin, stationarity=stationarity_from(lin))
    assert estimate_shifts(lin, t0) != {}

    def breaks(_: Mapping[str, float]) -> Vector:
        if broken == "raises":
            problem = "the model is undefined here"
            raise FitError(problem, "bound the parameters")
        return np.full(AXIS.size, np.nan)

    assert estimate_shifts(lin.model_copy(update={"evaluate": breaks}), t0) == {}


def test_a_shift_lost_to_rounding_is_not_judged() -> None:
    """A curve on an offset of 1e14 keeps no digits for a second difference."""

    def curve(offset: float) -> dict[str, float]:
        def evaluate(v: Mapping[str, float]) -> Vector:
            return offset + _written_out(np.array(list(v.values())), AXIS)[0]

        at = _at_the_peak()
        lin = linearise(
            evaluate, FitModel(components=(_peak(),)), _data(AXIS, evaluate(at), 1.0), at
        )
        return _shifts(lin)

    assert list(curve(1e6).values()) == pytest.approx(_box(1.0).tolist(), rel=1e-2, abs=1e-3)
    assert curve(1e14) == {}


def test_a_masked_point_counts_as_a_deleted_one() -> None:
    y = _written_out(GAUSS, AXIS)[0] + np.random.default_rng(2).normal(0.0, 1.0, AXIS.size)
    spoiled = y.copy()
    spoiled[20] = 1e6
    model = FitModel(components=(_peak(),))
    keep = np.arange(AXIS.size) != 20
    masked = _of_fit(FitRequest(model=model, data=_data(AXIS, spoiled, 1.0, (20,))))
    deleted = _of_fit(FitRequest(model=model, data=_data(AXIS[keep], y[keep], 1.0)))
    assert list(masked.values()) == pytest.approx(list(deleted.values()), rel=1e-3, abs=1e-6)


def _off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unit, "SHIFT_LIMIT", math.inf)


def test_no_number_of_the_fit_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """With and without the rule: the same bytes but for the warning, the reason and the status."""
    for scaling in ("absolute", "scaled"):
        request = case_request("G3", 0, scaling)
        warned = fit_spectrum(request)
        with monkeypatch.context() as patch:
            _off(patch)
            silent = fit_spectrum(request)
        assert _warned(warned)
        assert not _warned(silent)
        about = {"warnings": True, "uncertainty": {"verdict"}}
        assert warned.model_dump_json(exclude=about) == silent.model_dump_json(exclude=about)
        assert [w for w in warned.warnings if w.kind != KIND] == list(silent.warnings)
        assert warned.uncertainty.verdict.passed == silent.uncertainty.verdict.passed
        assert {*silent.uncertainty.verdict.reasons, KIND} == {*warned.uncertainty.verdict.reasons}


def test_plant_a_disabled_rule_fails_the_99_per_cent_of_g3(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate counts the warning: G3 warns in all of 20 fits, and in few once the rule is off."""

    def rate() -> tuple[int | None, bool]:
        row = MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute")
        gate = run_gate(20, cases=("G3",), methods=(row,))
        (found,) = (c for c in gate.criteria if c.criterion == "signal_rate")
        return found.count, found.passed

    assert rate() == (20, True)
    _off(monkeypatch)
    count, passed = rate()
    assert count is not None
    assert count < 5
    assert not passed


def test_the_other_scaling_is_judged_with_its_own_error_bars() -> None:
    """A sigma stated ten times too small hides the shift; the size of the residuals shows it."""
    y = _written_out(GAUSS, AXIS)[0] + np.random.default_rng(5).normal(0.0, 3.0, AXIS.size)
    result = fit_spectrum(_gauss_fit(0.3, y))
    assert not _warned(result)
    assert KIND in t0_covariance(result, scaling="scaled").verdict.reasons
    assert KIND not in t0_covariance(result, scaling="absolute").verdict.reasons
    assert t0_covariance(result) == result.uncertainty


OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="1"
)


def _model(name: ScenarioName) -> FitModel:
    return scenario(name, replicate=0).spec.model


def _project(folder: Path, name: ScenarioName) -> tuple[ProjectSession, str]:
    """Make a project whose ``s.csv`` holds replicate 0 of a scenario, and read it.

    Returns:
        tuple[ProjectSession, str]: The session and the content id of the stored signal.
    """
    folder.mkdir()
    signal = scenario(name, replicate=0)
    lines = ["x,y", *(f"{a!r},{b!r}" for a, b in zip(signal.axis, signal.values, strict=True))]
    (folder / "s.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    session = sf.open_project(folder)
    read = sf.read(path=ProjectPath.model_validate("s.csv"), options=OPTIONS, project=session)
    return session, read.content_ids[0]


def _mcp(root: Path, tool: str, step: dict[str, object]) -> str:
    """Call one tool of the MCP server bound to the project.

    Returns:
        str: The structured content the client receives, as JSON.
    """

    async def call() -> str:
        session = open_project(root, policy=PathPolicy.STRICT)
        async with Client(build_server(project=session)) as client:
            result = await client.call_tool(tool, {"step": step})
            return json.dumps(result.structured_content)

    return asyncio.run(call())


def _kinds(document: str) -> list[str]:
    return [w["kind"] for w in json.loads(document)["warnings"]]


@pytest.mark.parametrize(("name", "expected"), [("G3", True), ("G1", False)])
def test_every_door_carries_the_warning_of_one_fit(  # one fit, every door
    *,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    name: ScenarioName,
    expected: bool,
) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    folder, model = tmp_path / name, _model(name)
    session, source = _project(folder, name)
    text = SENTENCE
    result = sf.fit(source=source, model=model, project=session)
    assert _warned(result) == expected
    assert (KIND in _kinds(result.model_dump_json())) == expected

    signal = session.fetch(source)
    assert isinstance(signal, RawSignal)
    table = run_batch([BatchItem(label="one", data=fit_data_from_signal(signal))], model)
    assert table.rows[0].status == ("warning" if expected else "ok")
    assert (text in (table.rows[0].reason or "")) == expected
    assert (text in results_csv(table)) == expected

    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    stored = sf.open_project(folder).fetch(result.result_id)
    assert isinstance(stored, ModelledResult)
    assert (KIND in stored.uncertainty[0].verdict.reasons) == expected

    argv = ["fit", "fit", "--project", str(folder), "--source", source]
    argv += ["--model", model.model_dump_json(), "--yes"]
    assert run_cli(app, argv) == codes.OK
    assert (f"  {KIND}: {text}" in capsys.readouterr().out) == expected
    assert run_cli(app, [*argv, "--json"]) == codes.OK
    assert (KIND in _kinds(capsys.readouterr().out)) == expected

    view = mime_bundle(result)
    assert view is not None
    assert (text in view.plain, text in view.html) == (expected, expected)

    report = build_report(result, title="t")
    assert [w.kind for w in report.warnings].count(KIND) == expected
    for shown in (render_markdown(report), render_html(report), render_notebook(report)):
        assert (KIND in shown) == expected
    assert (KIND in _kinds(render_json(report))) == expected

    step: dict[str, object] = {"source": source, "model": json.loads(model.model_dump_json())}
    assert (KIND in _kinds(_mcp(folder, "fit_fit", step))) == expected


def test_a_joint_fit_warns_once_in_the_names_of_its_result() -> None:
    model = _model("G3")
    centre = qualified(model.components[1], "center")
    spectra = []
    for place in range(2):
        signal = scenario("G3", replicate=place)
        data = _data(np.array(signal.axis), np.array(signal.values), signal.sigma[0])
        spectra.append(JointInput(signal="sha256:" + str(place) * 64, data=data))
    result = fit_joint(JointRequest(spectra=tuple(spectra), model=model, shared=(centre,)))
    (found,) = (w for w in result.warnings if isinstance(w, EstimateShiftWarning))
    names = [p.name for p in result.outcome.parameters]
    assert set(found.parameters) <= set(names)
    assert any(name in found.message for name in found.parameters)
    assert KIND in stored_joint(result, OPERATION).uncertainty[0].verdict.reasons
    body = json.loads(result.model_dump_json())
    body["warnings"] = [w for w in body["warnings"] if w["kind"] != KIND]
    with pytest.raises(ValidationError, match="shifted estimates need exactly one warning"):
        type(result).model_validate(body)
    alone = fit_joint(JointRequest(spectra=(spectra[0],), model=model))
    assert [w.kind for w in alone.warnings].count(KIND) == 1


def test_a_batch_ensemble_keeps_the_values_of_warned_rows() -> None:
    items = [
        BatchItem(label=f"r{k}", data=case_request("G3", k, "absolute").data) for k in range(5)
    ]
    table = run_batch(items, _model("G3"))
    assert [row.status for row in table.rows] == ["warning"] * 5
    assert ensemble_from_table(table).left_out == ()


def test_warning_and_reason_stand_together_or_not_at_all() -> None:
    result = _case("G3")
    body = json.loads(result.model_dump_json())
    assert FitResult.model_validate(body) == result
    without = {**body, "warnings": [w for w in body["warnings"] if w["kind"] != KIND]}
    with pytest.raises(ValidationError, match="shifted estimates need exactly one warning"):
        FitResult.model_validate(without)
    silent = json.loads(_case("G1").model_dump_json())
    mine = next(w for w in body["warnings"] if w["kind"] == KIND)
    with pytest.raises(ValidationError, match="shifted estimates need exactly one warning"):
        FitResult.model_validate({**silent, "warnings": [*silent["warnings"], mine]})


def _stored(result: FitResult) -> ModelledResult:
    parents = ("sha256:" + "1" * 64,)
    return modelled_result(result, parents=parents, operation=OPERATION, parent_conditions=((),))


def test_a_result_from_before_the_rule_reads_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its fit has neither warning nor reason; a close compares it without the new reason."""
    request = case_request("G3", 0, "absolute")
    now = _stored(fit_spectrum(request))
    with monkeypatch.context() as patch:
        _off(patch)
        earlier = fit_spectrum(request)
    read = FitResult.model_validate_json(earlier.model_dump_json())
    assert read == earlier
    before = _stored(earlier)
    assert now != before
    assert _without_new_reason(now, before) == before
    assert _without_new_reason(now, now) == now


def test_the_reason_alone_says_the_same_sentence() -> None:
    text = reason_message(KIND)
    assert "the estimates are probably shifted by more than a tenth of an error bar." in text
    assert "{" not in text


def test_the_chi_square_reason_says_what_is_off_and_what_to_check() -> None:
    text = reason_message("chi2_inconsistent_with_sigma")
    assert text == (
        "the reduced chi-square is too far from 1 for the stated errors: check the stated errors "
        "and the model"
    )


@pytest.mark.parametrize(
    ("value", "words"),
    [(0.101, "0.1"), (0.348, "0.35"), (1.26, "1.3"), (12.4, "12"), (168.0, "170")],
)
def test_the_size_of_the_shift_is_a_plain_number(value: float, words: str) -> None:
    assert uncertainty.plain_number(value) == words


def test_a_result_with_the_old_sentence_opens_and_keeps_its_content_id() -> None:
    """The sentence is free text of the fit and no part of what a project stores."""
    result = _case("G3")
    old = "The error bars describe this fit badly: an older sentence."
    body = json.loads(result.model_dump_json())
    (mine,) = (w for w in body["warnings"] if w["kind"] == KIND)
    mine["message"] = old
    read = FitResult.model_validate_json(json.dumps(body))
    assert [w.message for w in read.shown_warnings if w.kind == KIND] == [old]
    assert content_hash(_stored(read)) == content_hash(_stored(result))


def test_the_settings_and_other_checks_do_not_see_the_rule(tmp_path: Path) -> None:
    """A clean project fit keeps its verdict; the correlation verdict of G3 is what it was."""
    project = make_project(tmp_path)
    assert KIND not in project.fit_prepared.stored.uncertainty[0].verdict.reasons
    result = fit_spectrum(case_request("G3", 1, "absolute"))
    lin = _lin(result.request, result)
    assert residual_correlation(result.request.data, np.array(lin.f0))[0] == (
        result.residual_correlation
    )


def test_a_fit_stopped_early_is_not_judged() -> None:
    request = case_request("G3", 0, "absolute")
    far = request.model_copy(update={"settings": TrfSettings(iteration_limit=1)})
    result = fit_spectrum(far)
    assert _warned(result) == result.stationarity.passed
