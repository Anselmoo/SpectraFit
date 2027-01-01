"""A fit that stopped where a parameter no longer changes the curve says so.

The oracles are independent of the rule: the curve is written out here, so that a parameter has no
influence is seen by comparing the curve bit for bit, and the limit is the rounding of a difference
in 64-bit floating point, computed here from the numbers of the linearisation.
"""

import functools
import json
import math
import sys
from collections.abc import Mapping
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spectrafit.assess.lenses.correlation import ensemble_from_table
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import (
    BatchItem,
    FitData,
    FitRequest,
    FitResult,
    PlateauWarning,
    fit_spectrum,
    results_csv,
    run_batch,
)
from spectrafit.fitting import run as run_module
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.linearisation import Linearisation, linearise
from spectrafit.fitting.plateau import plateau_warning, vanished_parameters
from spectrafit.fitting.types import JointFitResult, JointInput, JointRequest
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    SaturatingExponential,
    parameter_specs,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_html, render_json, render_markdown
from spectrafit.synthetic import gate as gate_module
from spectrafit.synthetic.gate import METHOD_T0_CURRENT, MethodRow, run_gate

type Vector = npt.NDArray[np.float64]

KIND: Final = "stopped_on_plateau"
EPS: Final = sys.float_info.epsilon
RISE: Final = SaturatingExponential(
    id="k", amplitude=ParameterSpec(value=1.0), rate=ParameterSpec(value=1.0)
)
HEIGHT: Final = qualified(RISE, "amplitude")
RATE: Final = qualified(RISE, "rate")
LEVEL: Final = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
C: Final = qualified(LEVEL, "c")
X: Final = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
"""Six points that start at 1, so that a rate far above 1 has done all its work before them.
With `Y` they are the data of the NIST set BoxBOD (public domain)."""
Y: Final = np.array([109.0, 149.0, 149.0, 191.0, 213.0, 224.0])


def _rise(rate: float, *, height: float = 20.0) -> FitModel:
    component = SaturatingExponential(
        id="k", amplitude=ParameterSpec(value=height), rate=ParameterSpec(value=rate)
    )
    return FitModel(components=(component,))


def _data(x: Vector, y: Vector, masked: tuple[int, ...] = ()) -> FitData:
    return FitData(
        x=tuple(x.tolist()), y=tuple(y.tolist()), masked=masked, axis_unit="1", value_unit="1"
    )


def _curve(values: Mapping[str, float]) -> Vector:
    return np.asarray(values[HEIGHT] * (1.0 - np.exp(-values[RATE] * X)), dtype=np.float64)


def _at(rate: float, *, unit: float = 1.0) -> Linearisation:
    values = {HEIGHT: 20.0 * unit, RATE: rate}
    return linearise(_curve, _rise(rate, height=20.0 * unit), _data(X, Y * unit), values)


def _far() -> FitModel:
    """Return the start whose first steps throw the rate to about 115, where the curve is flat.

    Returns:
        FitModel: The first start of NIST for BoxBOD.
    """
    return _rise(1.0, height=1.0)


def _near() -> FitModel:
    return _rise(0.75, height=100.0)


@functools.cache
def _stopped() -> FitResult:
    return fit_spectrum(FitRequest(model=_far(), data=_data(X, Y)))


@functools.cache
def _found() -> FitResult:
    return fit_spectrum(FitRequest(model=_near(), data=_data(X, Y)))


def test_a_stopped_fit_names_the_parameter_and_a_better_fit_exists() -> None:
    """The engine reports success on both; only the flat one warns, and it fits far worse."""
    stopped, found = _stopped(), _found()
    (warning,) = (w for w in stopped.warnings if isinstance(w, PlateauWarning))
    assert warning.parameters == (RATE,)
    assert f"Convergence is not confirmed in {RATE}:" in warning.message
    values = {p.name: p.value for p in stopped.outcome.parameters}
    assert np.array_equal(_curve(values), _curve({**values, RATE: 1.01 * values[RATE]}))
    assert np.array_equal(_curve(values), _curve({**values, RATE: 0.99 * values[RATE]}))
    assert stopped.outcome.success
    assert stopped.stationarity.passed
    assert found.outcome.rss < 0.2 * stopped.outcome.rss
    assert KIND not in {w.kind for w in found.warnings}


def test_no_number_of_the_fit_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped = _stopped()  # before the patch: the result is shared with other tests
    monkeypatch.setattr(run_module, "plateau_warning", lambda _lin, _tau: None)
    without = fit_spectrum(stopped.request)
    assert KIND not in {w.kind for w in without.warnings}
    for field in ("outcome", "stationarity", "uncertainty", "sigmas", "derived"):
        assert getattr(without, field) == getattr(stopped, field), field


@pytest.mark.parametrize(
    ("rate", "vanished"), [(0.5, False), (5.0, False), (15.0, False), (40.0, True), (1e6, True)]
)
def test_a_small_influence_is_not_a_vanished_one(rate: float, *, vanished: bool) -> None:
    """At a rate of 15 the largest change left is 5e-6 of the curve: small, and well resolved."""
    assert vanished_parameters(_at(rate)) == ((RATE,) if vanished else ())


@settings(deadline=None)
@given(exponent=st.integers(min_value=-250, max_value=250), rate=st.sampled_from([0.5, 3.0, 60.0]))
def test_the_unit_of_the_value_does_not_matter(exponent: int, rate: float) -> None:
    assert vanished_parameters(_at(rate, unit=2.0**exponent)) == vanished_parameters(_at(rate))


@pytest.mark.parametrize(("offset", "vanished"), [(-1e-12, True), (1e-12, False)])
def test_the_limit_is_the_rounding_of_the_difference(offset: float, *, vanished: bool) -> None:
    """The column is set a part in 1e12 below and above the limit.

    Only one row is not zero, so its length is that number. The limit is written out:
    ``eps |f| / (2 h)`` with ``h`` the half step of the central difference.
    """
    lin = _at(0.5)
    (_, kind, step) = lin.plan[1]
    assert kind == "central"
    curve = np.array(lin.data.y) - lin.residual_array()
    limit = EPS * float(np.linalg.norm(curve)) / (2.0 * step)
    limit *= 1.0 + offset
    rows = tuple((row[0], limit if k == 0 else 0.0) for k, row in enumerate(lin.jacobian))
    edited = lin.model_copy(update={"jacobian": rows})
    assert vanished_parameters(edited) == ((RATE,) if vanished else ())


def test_a_column_that_is_not_a_number_is_no_plateau() -> None:
    lin = _at(0.5)
    rows = tuple((row[0], math.nan) for row in lin.jacobian)
    assert vanished_parameters(lin.model_copy(update={"jacobian": rows})) == ()


def test_a_refused_column_is_left_to_the_label_that_names_it() -> None:
    lin = _at(100.0)
    assert vanished_parameters(lin.model_copy(update={"refused": (RATE,)})) == ()


SHAPE: Final = ("amplitude", "center", "sigma")


def _peak(height: float, centre: float, *, low: float | None = None, vary: bool = True) -> FitModel:
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=height, min=low, vary=vary),
        center=ParameterSpec(value=centre),
        sigma=ParameterSpec(value=0.5, min=0.01),
    )
    return FitModel(components=(LEVEL, peak))


def _peak_at(model: FitModel, masked: tuple[int, ...] = ()) -> tuple[str, ...]:
    """Name what has vanished where the peak of ``model`` stands, by its bare names.

    Returns:
        tuple[str, ...]: The parameters of the peak without influence.
    """
    x = np.linspace(0.0, 10.0, 41)
    names = [qualified(model.components[1], n) for n in SHAPE]

    def curve(v: Mapping[str, float]) -> Vector:
        height, centre, width = (v[name] for name in names)
        bell = np.exp(-0.5 * ((x - centre) / width) ** 2)
        return np.asarray(v[C] + height * bell, dtype=np.float64)

    values = {name: spec.value for name, spec in parameter_specs(model)}
    y = curve(values) + 0.1 * np.cos(7.0 * x)
    found = vanished_parameters(linearise(curve, model, _data(x, y, masked), values))
    assert C not in found
    return tuple(n for n, name in zip(SHAPE, names, strict=True) if name in found)


def test_a_peak_the_data_cannot_see_has_vanished_and_an_absent_one_is_left_alone() -> None:
    """Off the axis or under the mask a peak changes no fitted point, whatever its height.

    A peak whose amplitude stands on its bound at 0 is absent: its shape is excluded and has that
    label, on the axis or off it. Without the bound its height still changes the curve and its
    shape does not.
    """
    under = tuple(k for k in range(41) if 0.25 * k > 5.0)
    assert _peak_at(_peak(1.0, 100.0)) == SHAPE
    assert _peak_at(_peak(1.0, 9.99)) == ()
    assert _peak_at(_peak(1.0, 30.0), under) == SHAPE
    assert _peak_at(_peak(0.0, 5.0, low=0.0)) == ()
    assert _peak_at(_peak(0.0, 100.0, low=0.0)) == ()
    assert _peak_at(_peak(0.0, 5.0)) == SHAPE[1:]


def test_a_model_without_a_free_parameter_has_none() -> None:
    fixed = ParameterSpec(value=1.0, vary=False)
    model = FitModel(components=(ConstantBackground(id="bg", c=fixed),))
    lin = linearise(lambda v: np.full(6, v[C]), model, _data(X, Y), {C: 1.0})
    assert vanished_parameters(lin) == ()
    assert plateau_warning(lin) is None


def _off_axis(count: int) -> tuple[tuple[GaussianPeak, ...], PlateauWarning]:
    """Warn about ``count`` peaks far off the axis, each with three vanished parameters.

    Returns:
        tuple[tuple[GaussianPeak, ...], PlateauWarning]: The peaks and the warning.
    """
    peaks = tuple(
        GaussianPeak(
            id=f"g{k}",
            amplitude=ParameterSpec(value=1.0),
            center=ParameterSpec(value=500.0),
            sigma=ParameterSpec(value=1.0),
        )
        for k in range(count)
    )
    model = FitModel(components=(LEVEL, *peaks))
    values = {name: spec.value for name, spec in parameter_specs(model)}
    lin = linearise(lambda v: np.full(6, v[C]), model, _data(X, Y), values)
    warning = plateau_warning(lin)
    assert warning is not None
    assert len(warning.parameters) == 3 * count
    return peaks, warning


def test_the_message_names_six_parameters_and_counts_the_rest() -> None:
    peaks, warning = _off_axis(2)
    assert f"{qualified(peaks[1], SHAPE[2])}: at" in warning.message
    assert "more" not in warning.message
    peaks, warning = _off_axis(3)
    assert f"{qualified(peaks[1], SHAPE[2])} and 3 more: at" in warning.message
    assert "g2" not in warning.message


def test_the_doors_do_not_call_it_an_ordinary_success() -> None:
    """The notebook says that this is not confirmed; report, batch and JSON carry the warning."""
    stopped = _stopped()
    assert KIND in {w.kind for w in stopped.shown_warnings}
    assert FitResult.model_validate_json(stopped.model_dump_json()) == stopped
    for result, said in ((stopped, True), (_found(), False)):
        view = mime_bundle(result)
        assert view is not None
        assert ("not confirmed: stopped on a plateau" in view.plain) is said
        assert ("not confirmed: stopped on a plateau" in view.html) is said
        report = build_report(result, title="t")
        for shown in (render_markdown(report), render_html(report), render_json(report)):
            assert (KIND in shown) is said

    items = [BatchItem(label="one", data=stopped.request.data)]
    table = run_batch(items, stopped.request.model)
    assert table.rows[0].status == "warning"
    assert f"Convergence is not confirmed in {RATE}" in (table.rows[0].reason or "")
    assert f"Convergence is not confirmed in {RATE}" in results_csv(table)


def test_a_batch_ensemble_leaves_the_values_of_a_stopped_fit_out() -> None:
    items = [BatchItem(label=f"r{k}", data=_data(X, Y + 0.1 * k)) for k in range(4)]
    kept = ensemble_from_table(run_batch(items, _near()))
    assert kept.left_out == ()
    with pytest.raises(SpectraFitError):
        ensemble_from_table(run_batch(items, _far()))


def test_a_joint_fit_warns_once_in_the_names_of_its_result() -> None:
    spectra = tuple(
        JointInput(signal="sha256:" + str(k) * 64, data=_data(X, Y + 0.1 * k)) for k in range(2)
    )
    result = fit_joint(JointRequest(spectra=spectra, model=_far(), shared=(RATE,)))
    (found,) = (w for w in result.warnings if isinstance(w, PlateauWarning))
    assert found.parameters == (RATE,)
    assert found.parameters[0] in {p.name for p in result.outcome.parameters}
    again = JointFitResult.model_validate(json.loads(result.model_dump_json()))
    assert found in again.warnings


def test_plant_i_a_disabled_plateau_rule_fails_the_d2_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planted fault: the product does not look for a vanished column.

    The other warnings of D2 still stand, so only the floor of this kind can see it.
    """
    row = MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute")

    def floor() -> tuple[int | None, bool]:
        gate = run_gate(5, cases=("D2",), methods=(row,))
        found = next(c for c in gate.criteria if c.kind == KIND)
        return found.count, found.passed

    assert gate_module.fit_spectrum is fit_spectrum
    assert floor() == (5, True)
    monkeypatch.setattr(run_module, "plateau_warning", lambda _lin, _tau: None)
    assert floor() == (0, False)
