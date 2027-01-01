r"""A series of spectra laid over each other and fitted together.

The synthetic RIXS series has an elastic line, two features at a fixed energy loss and one line at a
fixed emission energy, for five incident energies. All positions are invented. The noise is normal
with the known standard deviation :math:`\sqrt{\mu}` of counts with the mean :math:`\mu`.

Bounds, worked out before the code:

- *Recovery.* A Gaussian of width :math:`s` with heights :math:`A_i`, points :math:`d` apart and
  noise of at least :math:`\sigma` gives no unbiased position with a variance below
  :math:`2 s \sigma^2 d / (\sqrt\pi \sum_i A_i^2)`. For the two features here (``_bound``) that is
  1.4e-3 and 2.7e-3 eV, so a fixed tolerance below 4 times that could not be met. The test
  therefore judges each value by its own uncertainty, at 4 of them: 42 numbers leave it by chance in
  0.3 % of all seeds. It also asks that no uncertainty is below the bound and none is needlessly
  large.
- *Zeros.* The first-order response of the least-squares solution to a shift of one axis has a
  closed form. A step of 2 meV on lines at least 120 meV wide leaves a relative error of the order
  of 2 %, so 5 % can be met.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from pydantic import ValidationError

import spectrafit as sf
from spectrafit.fitting.types import FitError
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    PseudoVoigtPeak,
    UnknownComponentError,
    qualified,
)
from spectrafit.modules import stacked
from spectrafit.modules.loss_axis import find_elastic_line, loss_spectrum
from spectrafit.modules.stacked import (
    StackedError,
    StackedFit,
    StackedLine,
    StackedRequest,
    fit_stacked,
    fixed_emission,
    joint_request,
    own_name,
    stacked_step,
)
from spectrafit.project.conditions import ELASTIC_LINE, Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.session import init_project
from spectrafit.project.tiers import PreparedSignal, RawSignal, SourceFile
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.show import mpl
from spectrafit.show.build import FigureBuildError
from spectrafit.show.builders import stacked_figure
from spectrafit.show.palette import MIN_CONTRAST, contrast_ratio
from spectrafit.show.spec import Line, Points, Rule

type Array = np.ndarray

INCIDENT: Final = (400.0, 400.6, 401.2, 401.8, 402.4)
DETECTOR_SHIFT: Final = 0.15
ZERO_SIGMA: Final = 0.002
EMISSION: Final = 397.9
LOSSES: Final = (1.1, 3.2)
STEP: Final = 0.04
ELASTIC_WIDTH: Final = 0.12
WIDTHS: Final = (0.2, 0.3)
EMISSION_WIDTH: Final = 0.45
LEVEL: Final = 50.0
ELASTIC_HEIGHTS: Final = (900.0, 700.0, 500.0, 600.0, 800.0)
HEIGHTS: Final = (
    (300.0, 500.0, 800.0, 450.0, 200.0),
    (250.0, 350.0, 300.0, 500.0, 400.0),
)
EMISSION_HEIGHTS: Final = (100.0, 200.0, 300.0, 400.0, 500.0)


def _peak(name: str, height: float, center: float, width: float) -> GaussianPeak:
    return GaussianPeak(
        id=name,
        amplitude=ParameterSpec(value=height),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=width, min=0.03),
    )


ELASTIC: Final = _peak("elastic", 500.0, 0.0, 0.15)
FIRST: Final = _peak("first", 300.0, 1.2, 0.25)
SECOND: Final = _peak("second", 300.0, 3.1, 0.25)
LIGHT: Final = _peak("light", 200.0, -398.1, 0.4)
UNDER: Final = ConstantBackground(id="under", c=ParameterSpec(value=30.0))
MODEL: Final = FitModel(components=(ELASTIC, FIRST, SECOND, LIGHT, UNDER))
LINES: Final = (
    StackedLine(component="elastic", position="own"),
    StackedLine(component="first"),
    StackedLine(component="second"),
    fixed_emission("light"),
)


def _gauss(x: Array, height: float, center: float, width: float) -> Array:
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _signal(x: Array, y: Array, sigma: Array | None, *conditions: Condition) -> RawSignal:
    return RawSignal(
        axis=x,
        values=y,
        sigma=sigma,
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path="synthetic.txt", sha256="sha256:" + "0" * 64),
        conditions=conditions,
    )


def _rixs(
    seed: int | None, *, zero_sigma: float | None = ZERO_SIGMA, count: int = 5
) -> tuple[RawSignal, ...]:
    """Simulate the series on its loss axes.

    The detector reads every energy ``DETECTOR_SHIFT`` too high, so the zero of an axis is not the
    incident energy, and each zero is off by a normal error of ``zero_sigma``.

    Returns:
        tuple[RawSignal, ...]: The spectra by ascending incident energy; exact without a seed.
    """
    rng = None if seed is None else np.random.default_rng(seed)
    made: list[RawSignal] = []
    for i, incident in enumerate(INCIDENT[:count]):
        energy = np.arange(incident - 6.0, incident + 1.2, STEP)
        mean = LEVEL + _gauss(energy, ELASTIC_HEIGHTS[i], incident, ELASTIC_WIDTH)
        for loss, width, heights in zip(LOSSES, WIDTHS, HEIGHTS, strict=True):
            mean = mean + _gauss(energy, heights[i], incident - loss, width)
        mean = mean + _gauss(energy, EMISSION_HEIGHTS[i], EMISSION, EMISSION_WIDTH)
        noise = np.sqrt(mean)
        zero, values = incident + DETECTOR_SHIFT, mean
        if rng is not None:
            zero += (zero_sigma or 0.0) * rng.standard_normal()
            values = mean + noise * rng.standard_normal(mean.size)
        loss_axis = zero - (energy + DETECTOR_SHIFT)
        made.append(
            _signal(
                loss_axis[::-1],
                values[::-1],
                noise[::-1],
                Condition(name="incident_energy", value=incident, unit="eV"),
                Condition(name=ELASTIC_LINE, value=zero, sigma=zero_sigma, unit="eV"),
            )
        )
    return tuple(made)


def _request(signals: Sequence[RawSignal | PreparedSignal], **more: object) -> StackedRequest:
    fields = {"signals": tuple(signals), "model": MODEL, "lines": LINES, "elastic": "elastic"}
    return StackedRequest.model_validate(fields | more)


@pytest.fixture(scope="module")
def series() -> StackedFit:
    return fit_stacked(_request(_rixs(20261222)))


def test_the_chain_from_emitted_energy_to_the_joint_fit() -> None:
    """Spectra on the emitted energy get their loss axis here and are then fitted together."""
    made: list[PreparedSignal] = []
    for signal in _rixs(11):
        incident, zero = signal.conditions
        assert signal.sigma is not None
        measured = _signal(
            (zero.value - np.asarray(signal.axis))[::-1],
            np.asarray(signal.values)[::-1],
            np.asarray(signal.sigma)[::-1],
            incident,
        )
        made.append(loss_spectrum(measured, find_elastic_line(measured)).signal)
    fit = fit_stacked(_request(made))
    assert fit.warnings == ()
    pairs = (
        (fit.of(qualified(FIRST, "center")), LOSSES[0]),
        (fit.of(qualified(SECOND, "center")), LOSSES[1]),
        (fit.emission_energy("light"), EMISSION + DETECTOR_SHIFT),
    )
    for value, truth in pairs:
        assert value.sigma is not None
        assert abs(value.value - truth) < 4.0 * value.sigma


def _bound(width: float, heights: Sequence[float]) -> float:
    variance = 2.0 * width * LEVEL * STEP / (math.sqrt(math.pi) * sum(h * h for h in heights))
    return math.sqrt(variance)


def _truth(fit: StackedFit) -> dict[str, float]:
    """Name the true value of every parameter of the series.

    The centre of the elastic line is not 0 but the error of the zero, which is known here.

    Returns:
        dict[str, float]: The truth by the name in the fit.
    """
    truth: dict[str, float] = {
        qualified(ELASTIC, "sigma"): ELASTIC_WIDTH,
        qualified(LIGHT, "sigma"): EMISSION_WIDTH,
    }
    for component, loss, width in zip((FIRST, SECOND), LOSSES, WIDTHS, strict=True):
        truth[qualified(component, "center")] = loss
        truth[qualified(component, "sigma")] = width
    for place, spectrum in enumerate(fit.joint.request.spectra):
        conditions = {c.name: c.value for c in spectrum.conditions}
        i = INCIDENT.index(conditions["incident_energy"])
        zero = conditions[ELASTIC_LINE]
        own = {
            qualified(ELASTIC, "amplitude"): ELASTIC_HEIGHTS[i],
            qualified(ELASTIC, "center"): 0.0,
            qualified(FIRST, "amplitude"): HEIGHTS[0][i],
            qualified(SECOND, "amplitude"): HEIGHTS[1][i],
            qualified(LIGHT, "amplitude"): EMISSION_HEIGHTS[i],
            qualified(LIGHT, "center"): zero - EMISSION - DETECTOR_SHIFT,
            qualified(UNDER, "c"): LEVEL,
        }
        truth.update({own_name(MODEL, name, place): value for name, value in own.items()})
    return truth


def test_the_series_gives_back_what_was_put_in(series: StackedFit) -> None:
    assert series.joint.outcome.success
    assert series.joint.stationarity.passed
    assert series.warnings == ()
    truth = _truth(series)
    assert {value.name for value in series.parameters} == set(truth)
    for value in series.parameters:
        if value.sigma is None:
            assert value.name.startswith("light_s")
            assert value.name.endswith(".center")
            assert isinstance(value.fit_sigma, NoSigma)
            assert value.value == pytest.approx(truth[value.name], abs=0.03)
            continue
        assert abs(value.value - truth[value.name]) < 4.0 * value.sigma, value.name


def test_the_uncertainty_of_a_shared_position_respects_its_bound(series: StackedFit) -> None:
    for component, width, heights in zip((FIRST, SECOND), WIDTHS, HEIGHTS, strict=True):
        found = series.of(qualified(component, "center"))
        assert isinstance(found.fit_sigma, Sigma)
        bound = _bound(width, heights)
        assert bound < found.fit_sigma.value < 4.0 * bound


def test_the_line_at_fixed_emission_moves_on_the_loss_axis(series: StackedFit) -> None:
    """Its energy is one number on the axis of the detector, and its loss follows the zeros."""
    energy = series.emission_energy("light")
    assert energy.sigma is not None
    assert abs(energy.value - EMISSION - DETECTOR_SHIFT) < 4.0 * energy.sigma
    points = series.profile(qualified(LIGHT, "center"), ELASTIC_LINE)
    for point in points:
        assert point.value.value == pytest.approx(point.condition.value - energy.value, abs=1e-9)
    assert points[-1].value.value - points[0].value.value > 2.0


def test_a_profile_is_ordered_by_its_condition(series: StackedFit) -> None:
    """The heights over the incident energy are what tells a resonance."""
    points = series.profile(qualified(FIRST, "amplitude"), "incident_energy")
    assert tuple(point.condition.value for point in points) == INCIDENT
    for point, height in zip(points, HEIGHTS[0], strict=True):
        assert point.value.sigma is not None
        assert abs(point.value.value - height) < 4.0 * point.value.sigma


def _curves(theta: Array, zeros: Array, shifts: Array, energies: Array) -> Array:
    """Evaluate the series in NumPy, the zeros moved by ``shifts``.

    ``theta`` holds the elastic, first and second widths, the two losses, the emission width and
    energy, then six numbers per spectrum: elastic height and centre, three heights and the level.

    Returns:
        Array: All points, one spectrum after the other.
    """
    parts: list[Array] = []
    for i, zero in enumerate(zeros):
        x = zero + shifts[i] - energies[i]
        own = theta[7 + 6 * i : 13 + 6 * i]
        parts.append(
            _gauss(x, own[0], own[1], theta[0])
            + _gauss(x, own[2], theta[3], theta[1])
            + _gauss(x, own[3], theta[4], theta[2])
            + _gauss(x, own[4], zero + shifts[i] - theta[6], theta[5])
            + own[5]
        )
    return np.concatenate(parts)


def _slopes(theta: Array, zeros: Array, energies: Array) -> tuple[Array, Array]:
    """Differentiate the series by its parameters and by its zeros, by central differences.

    Returns:
        tuple[Array, Array]: One column per parameter and one per zero.
    """
    still = np.zeros(zeros.size)

    def slope(change: Array, move: Array, step: float) -> Array:
        up = _curves(theta + change, zeros, move, energies)
        return (up - _curves(theta - change, zeros, -move, energies)) / (2.0 * step)

    steps = 1e-5 * np.maximum(1e-2, np.abs(theta))
    by_theta = [slope(h * np.eye(theta.size)[k], still, h) for k, h in enumerate(steps)]
    by_zero = [slope(np.zeros(theta.size), 1e-6 * row, 1e-6) for row in np.eye(zeros.size)]
    return np.column_stack(by_theta), np.column_stack(by_zero)


def test_the_zeros_carry_their_uncertainty_as_the_closed_form_says() -> None:
    r"""Oracle: the solution moves by :math:`-(J^\top W J)^{-1} J^\top W\, \partial f/\partial z`.

    The data stay what they are when a zero is moved, so the curve has to follow with its
    parameters. The centre of an elastic line takes the whole error of its own zero. The emission
    energy alone does not depend on a zero, but it takes a part of its error from the features the
    line overlaps, whose shared losses no longer fit that spectrum.
    """
    signals = _rixs(None)
    fit = fit_stacked(_request(signals))
    zeros = np.array([s.conditions[1].value for s in signals])
    energies = np.array([z - s.axis for z, s in zip(zeros, signals, strict=True)])
    heads = [ELASTIC_WIDTH, *WIDTHS, *LOSSES, EMISSION_WIDTH, EMISSION + DETECTOR_SHIFT]
    for i in range(5):
        heights = (HEIGHTS[0][i], HEIGHTS[1][i], EMISSION_HEIGHTS[i])
        heads += [ELASTIC_HEIGHTS[i], 0.0, *heights, LEVEL]
    by_theta, by_zero = _slopes(np.array(heads), zeros, energies)
    weights = 1.0 / np.concatenate([np.asarray(s.sigma) for s in signals])
    moved, *_ = np.linalg.lstsq(by_theta * weights[:, None], -by_zero * weights[:, None])
    expected = ZERO_SIGMA * np.sqrt(np.sum(moved**2, axis=1))
    for component, row in ((FIRST, 3), (SECOND, 4)):
        found = fit.of(qualified(component, "center"))
        assert found.zero_sigma == pytest.approx(expected[row], rel=0.05)
        assert isinstance(found.fit_sigma, Sigma)
        assert found.sigma == math.hypot(found.fit_sigma.value, found.zero_sigma or 0.0)
        assert ZERO_SIGMA / math.sqrt(5.0) <= expected[row] < ZERO_SIGMA
    for place in range(5):
        found = fit.of(qualified(ELASTIC, "center"), place)
        assert found.zero_sigma == pytest.approx(ZERO_SIGMA, rel=0.05)
    assert fit.emission_energy("light").zero_sigma == pytest.approx(expected[6], rel=0.05)


def test_without_the_part_of_the_zeros_an_uncertainty_is_too_small() -> None:
    """Forty series whose zeros are off by 20 meV.

    The sum of the squared deviations in units of the full uncertainty follows a chi-squared
    distribution with 40 degrees of freedom, which lies in [16.9, 76.1] except in 1 of 1000 seed
    lists. With the error of the fit alone it is far outside.
    """
    line = _peak("first", 300.0, 1.2, 0.25)
    model = FitModel(components=(ELASTIC, line, UNDER))
    x = np.arange(-1.0, 3.0, STEP)
    full = alone = 0.0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        signals = []
        for incident in INCIDENT[:3]:
            off = 0.02 * rng.standard_normal()
            mean = LEVEL + _gauss(x, 800.0, off, ELASTIC_WIDTH) + _gauss(x, 400.0, 1.1 + off, 0.2)
            values = mean + np.sqrt(mean) * rng.standard_normal(x.size)
            zero = Condition(name=ELASTIC_LINE, value=incident + off, sigma=0.02, unit="eV")
            signals.append(_signal(x, values, np.sqrt(mean), zero))
        fit = fit_stacked(_request(signals, model=model, lines=LINES[:2]))
        found = fit.of(qualified(line, "center"))
        assert found.sigma is not None
        assert isinstance(found.fit_sigma, Sigma)
        full += ((found.value - 1.1) / found.sigma) ** 2
        alone += ((found.value - 1.1) / found.fit_sigma.value) ** 2
    assert 16.9 < full < 76.1
    assert alone > 200.0


def test_a_zero_without_a_sigma_is_said() -> None:
    fit = fit_stacked(_request(_rixs(1, zero_sigma=None, count=2)))
    assert [w.kind for w in fit.warnings] == ["zero_without_sigma"]
    assert {v.zero_sigma for v in fit.parameters} == {None}
    found = fit.of(qualified(FIRST, "center"))
    assert isinstance(found.fit_sigma, Sigma)
    assert found.sigma == found.fit_sigma.value


def test_an_exact_zero_adds_nothing() -> None:
    fit = fit_stacked(_request(_rixs(1, zero_sigma=0.0, count=2)))
    assert fit.warnings == ()
    assert {v.zero_sigma for v in fit.parameters} == {0.0}


@pytest.mark.parametrize("how", ["refused", "not converged", "not stationary"])
def test_a_failed_fit_with_a_moved_zero_is_said(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """The numbers of the joint fit stay, and a warning says that a part is missing."""
    request = _request(_rixs(1, count=2))
    first = joint_request(request)
    solve = stacked.fit_joint

    def only_the_first(asked: stacked.JointRequest) -> stacked.JointFitResult:
        if asked.spectra == first.spectra:
            return solve(asked)
        if how == "refused":
            problem = "no fit"
            raise FitError(problem, "none")
        fit = solve(asked)
        if how == "not converged":
            return fit.model_copy(
                update={"outcome": fit.outcome.model_copy(update={"success": False})}
            )
        return fit.model_copy(
            update={"stationarity": fit.stationarity.model_copy(update={"passed": False})}
        )

    monkeypatch.setattr(stacked, "fit_joint", only_the_first)
    fit = fit_stacked(request)
    assert [w.kind for w in fit.warnings] == ["zero_not_propagated"]
    assert {v.zero_sigma for v in fit.parameters} == {None}


def test_the_elastic_line_belongs_to_the_model() -> None:
    fit = fit_stacked(_request(_rixs(1, count=2), elastic=None))
    assert [w.kind for w in fit.warnings] == ["elastic_not_modelled"]


def test_a_position_can_stay_free_in_every_spectrum() -> None:
    """The line at fixed emission, left free, is found where the tie puts it."""
    model = FitModel(components=(ELASTIC, FIRST, SECOND, _peak("light", 200.0, 2.4, 0.4), UNDER))
    lines = (*LINES[:3], StackedLine(component="light", position="own"))
    fit = fit_stacked(_request(_rixs(5, count=3), model=model, lines=lines))
    found = fit.profile(qualified(LIGHT, "center"), ELASTIC_LINE)
    assert fit.offsets == ()
    for point in found:
        assert point.value.sigma is not None
        expected = point.condition.value - EMISSION - DETECTOR_SHIFT
        assert abs(point.value.value - expected) < 4.0 * point.value.sigma
    with pytest.raises(StackedError, match="fixed emission"):
        fit.emission_energy("light")


FIELDS: Final = (-6.0, -2.0, 1.0, 5.0)
BAND_HEIGHTS: Final = (-3.0, -1.1, 0.6, 2.6)
SPLIT: Final = 0.05


def _mcd(seed: int) -> tuple[RawSignal, ...]:
    """Simulate a field series: one band whose sign follows the field, and one that shifts with it.

    Returns:
        tuple[RawSignal, ...]: Four spectra with the condition ``field`` and no loss axis.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(10.0, 20.0, 201)
    made = []
    for field, height in zip(FIELDS, BAND_HEIGHTS, strict=True):
        mean = _gauss(x, height, 13.0, 0.6) + _gauss(x, 2.0, 17.0 + SPLIT * field, 0.5)
        condition = Condition(name="field", value=field, unit="T")
        values = mean + 0.05 * rng.standard_normal(x.size)
        made.append(_signal(x, values, np.full(x.size, 0.05), condition))
    return tuple(made)


MCD: Final = FitModel(components=(_peak("band", 0.5, 13.3, 0.8), _peak("shifted", 1.0, 17.1, 0.6)))
MCD_LINES: Final = (
    StackedLine(component="band"),
    StackedLine(component="shifted", position="follows", condition="field", factor=SPLIT),
)


def test_mcd_runs_without_an_elastic_line_and_a_loss_axis() -> None:
    fit = fit_stacked(StackedRequest(signals=_mcd(3), model=MCD, lines=MCD_LINES))
    assert fit.warnings == ()
    assert {v.zero_sigma for v in fit.parameters} == {None}
    position = fit.of(qualified(MCD.components[0], "center"))
    assert position.sigma is not None
    assert abs(position.value - 13.0) < 4.0 * position.sigma
    (offset,) = fit.offsets
    assert offset.name == "shifted"
    assert offset.sigma is not None
    assert abs(offset.value - 17.0) < 4.0 * offset.sigma
    points = fit.profile(qualified(MCD.components[0], "amplitude"), "field")
    assert tuple(p.condition.value for p in points) == FIELDS
    for point, height in zip(points, BAND_HEIGHTS, strict=True):
        assert point.value.sigma is not None
        assert abs(point.value.value - height) < 4.0 * point.value.sigma


def test_one_spectrum_keeps_the_plain_names() -> None:
    fit = fit_stacked(StackedRequest(signals=_mcd(3)[:1], model=MCD, lines=MCD_LINES))
    name = qualified(MCD.components[1], "center")
    assert fit.of(name) == fit.of(name, 0)
    assert fit.offsets[0].value == pytest.approx(fit.of(name).value - SPLIT * FIELDS[0])
    assert [w.kind for w in fit.warnings] == ["condition_does_not_vary"]


def test_the_step_of_a_series_stores_the_same_fit(tmp_path: Path) -> None:
    init_project(tmp_path)
    session = sf.open_project(tmp_path)
    signals = _mcd(3)
    for signal in signals:
        session.store.put(signal)
    request = StackedRequest(signals=signals, model=MCD, lines=MCD_LINES)
    result = stacked_step(request).run(session.fetch)
    assert result.outcome == fit_stacked(request).joint.outcome
    assert result.result_id is not None


def test_what_is_shared_follows_from_the_lines() -> None:
    voigt = PseudoVoigtPeak(
        id="wide",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=13.0),
        sigma=ParameterSpec(value=0.5),
        fraction=ParameterSpec(value=0.5, min=0.0, max=1.0),
    )
    band = MCD.components[0]
    request = StackedRequest(
        signals=_mcd(3),
        model=FitModel(components=(voigt, band, UNDER)),
        lines=(
            StackedLine(component="wide", position="own"),
            StackedLine(component="band", shape="own"),
        ),
        shared=(qualified(UNDER, "c"), qualified(band, "center")),
    )
    assert joint_request(request).shared == tuple(
        sorted(
            (
                qualified(voigt, "sigma"),
                qualified(voigt, "fraction"),
                qualified(band, "center"),
                qualified(UNDER, "c"),
            )
        )
    )


def test_a_line_names_its_condition_exactly_when_it_follows_one() -> None:
    with pytest.raises(ValidationError, match="names it"):
        StackedLine(component="a", position="follows")
    with pytest.raises(ValidationError, match="only a line that follows"):
        StackedLine(component="a", condition="field")
    with pytest.raises(ValidationError, match="only a line that follows"):
        StackedLine(component="a", position="own", factor=2.0)


def test_refusals_of_a_series() -> None:
    rixs, mcd = _rixs(None, count=2), _mcd(3)
    with pytest.raises(StackedError, match="only some spectra") as caught:
        fit_stacked(_request((rixs[0], mcd[0])))
    assert content_hash(mcd[0]) in str(caught.value)
    assert content_hash(rixs[0]) not in str(caught.value)
    with pytest.raises(StackedError, match="no energy-loss axis"):
        fit_stacked(_request(mcd))
    with pytest.raises(UnknownComponentError):
        fit_stacked(_request(rixs, elastic="absent"))
    with pytest.raises(StackedError, match="is no line"):
        fit_stacked(_request(rixs, lines=(StackedLine(component="under"),)))
    with pytest.raises(FitError, match="has no condition"):
        fit_stacked(StackedRequest(signals=mcd, model=MCD, lines=(fixed_emission("shifted"),)))
    with pytest.raises(ValidationError, match="one line"):
        _request(rixs, lines=(StackedLine(component="first"), fixed_emission("first")))
    zero = Condition(name=ELASTIC_LINE, value=400000.0, unit="meV")
    axis, values = np.asarray(rixs[0].axis), np.asarray(rixs[0].values)
    with pytest.raises(StackedError, match="another unit"):
        fit_stacked(_request((_signal(axis, values, None, zero),)))


def test_a_parameter_that_differs_needs_its_spectrum(series: StackedFit) -> None:
    with pytest.raises(StackedError, match="no parameter"):
        series.of(qualified(FIRST, "amplitude"))
    with pytest.raises(StackedError, match="no parameter"):
        series.of(qualified(FIRST, "amplitude"), 5)
    with pytest.raises(StackedError, match="no condition"):
        series.profile(qualified(FIRST, "amplitude"), "field")


def test_the_figure_lays_the_spectra_over_each_other(series: StackedFit) -> None:
    spec = stacked_figure(series.joint, order_by="incident_energy", x_label="energy loss")
    top, bottom = spec.panels
    lines = [layer for layer in top.layers if isinstance(layer, Line)]
    points = [layer for layer in top.layers if isinstance(layer, Points)]
    assert [line.label for line in lines] == [f"{energy:g} eV" for energy in INCIDENT]
    shifts = [line.offset for line in lines]
    assert shifts == [k * shifts[1] for k in range(5)]
    assert shifts == [layer.offset for layer in points]
    assert shifts[1] > 0.0
    assert {line.color for line in lines} == {"#000000"}
    assert len({layer.color for layer in points}) == 5
    assert all(contrast_ratio("#000000", layer.color) >= MIN_CONTRAST for layer in points)
    residuals = [layer for layer in bottom.layers if isinstance(layer, Points)]
    assert len(residuals) == 5
    assert [layer.color for layer in residuals] == [layer.color for layer in points]
    assert isinstance(bottom.layers[-1], Rule)
    squares = sorted(math.fsum(r * r for r in layer.y) for layer in residuals)
    assert squares == pytest.approx(sorted(s.rss for s in series.joint.spectra), rel=1e-9)
    assert mpl.render(spec, "svg")


def test_the_figure_states_three_digits_and_each_unit_once(series: StackedFit) -> None:
    unit = series.joint.request.spectra[0].data.axis_unit
    spec = stacked_figure(series.joint, offset=3.66481, x_label=f"energy loss ({unit})")
    assert (spec.panels[0].x.label, spec.panels[1].x.label) == ("energy loss", "energy loss")
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    value_unit = series.joint.request.spectra[0].data.value_unit
    assert lines[1].transform_label == f"offset 3.66 {value_unit}"
    assert lines[2].transform_label == f"offset 7.33 {value_unit}"
    assert (lines[1].offset, lines[2].offset) == (3.66481, 2 * 3.66481)
    assert "shifted by 3.66 " in spec.description


def test_the_figure_can_use_one_base_line(series: StackedFit) -> None:
    spec = stacked_figure(series.joint, offset=0.0)
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert [line.label for line in lines] == [f"spectrum {i}" for i in range(5)]
    assert {line.offset for line in lines} == {0.0}


@pytest.mark.parametrize("offset", [-1.0, math.nan, math.inf])
def test_the_figure_refuses_an_offset_that_is_none(series: StackedFit, offset: float) -> None:
    with pytest.raises(FigureBuildError, match="offset"):
        stacked_figure(series.joint, offset=offset)


def test_the_figure_needs_the_condition_it_orders_by(series: StackedFit) -> None:
    with pytest.raises(FigureBuildError, match="no condition"):
        stacked_figure(series.joint, order_by="field")
