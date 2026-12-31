"""Several spectra fitted together.

The oracle is `scipy.optimize.least_squares` on the joined residuals, with the Jacobian and the
closed form of the standard errors written in NumPy here, never taken from SpectraFit.

Bounds of the numeric checks, worked out before the code:

- *Values and errors.* The solver stops where a step lowers the residual sum by less than 1e-12 of
  it, so a value is off by at most ``sqrt(1e-12 * dof)`` of its standard error, 2e-5 for the 389
  degrees of freedom here. 1e-6 relative can then be met where the error is below 4e-2 of the value;
  it is at most 3e-2 here. The standard errors come from an analytic Jacobian at that point, so 1e-5
  can be met.
- *Coverage.* Over 500 seeds the bands of the coverage gate (`spectrafit.synthetic.gate`) take 320
  to 365 hits at 68 % and 465 to 485 at 95 %. An exact method misses the first with probability
  0.028
  and the second with 0.030, so over the four cells of two shared parameters a correct fit is red in
  up to 12 % of all seed lists. The seeds are fixed and were not chosen; a red cell is judged with
  that number, not by other seeds.
"""

import itertools
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.optimize import least_squares
from tests.binomial import binomial_band
from tests.selection_project import TEMPERATURES, add_spectrum, build_project

import spectrafit as sf
from spectrafit.fitting import joint
from spectrafit.fitting.counting import low_counts_warning
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.joint import fit_joint, stored_joint
from spectrafit.fitting.joint_step import Joint
from spectrafit.fitting.linearisation import Linearisation
from spectrafit.fitting.run import fit_spectrum, modelled_result
from spectrafit.fitting.types import (
    ConditionTie,
    FitData,
    FitError,
    FitRequest,
    JointFitResult,
    JointInput,
    JointNoise,
    JointRequest,
    LowCountsWarning,
)
from spectrafit.model.background import DeclaredSubtraction
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    PseudoVoigtPeak,
    RatioTie,
    UnknownComponentError,
    parameter_names,
    qualified,
)
from spectrafit.project import Metadata
from spectrafit.project.commit import commit_result
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.registry import REGISTRY
from spectrafit.project.selection import Equals, Selection, project_candidates, select
from spectrafit.project.session import ProjectSession, init_project
from spectrafit.project.tiers import (
    ModelledResult,
    OperationRef,
    RawSignal,
    SourceFile,
    SubtractionMismatchError,
    SubtractionRecord,
)
from spectrafit.project.uncertainty import (
    Covariance,
    Sigma,
    T0Diagnostics,
    as_interval_estimate,
)

type Array = np.ndarray

NOISE: Final = 0.02
CENTER: Final = 0.4
WIDTH: Final = 0.8
HEIGHTS: Final = (2.0, 1.4, 0.9, 3.1, 1.7)
LEVELS: Final = (0.5, 0.7, 0.4, 0.9, 0.6)
AXIS: Final = np.linspace(-4.0, 5.0, 81)
OPERATION: Final = OperationRef(name="joint", digest="sha256:" + "ab" * 32)

PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=0.1),
    sigma=ParameterSpec(value=1.0, min=0.05),
)
LEVEL: Final = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
MODEL: Final = FitModel(components=(PEAK, LEVEL))
POSITION: Final = qualified(PEAK, "center")
SPREAD: Final = qualified(PEAK, "sigma")
HEIGHT: Final = qualified(PEAK, "amplitude")
OFFSET: Final = qualified(LEVEL, "c")
SHARED: Final = (POSITION, SPREAD)


def _own(name: str, place: int) -> str:
    """Name a parameter of one spectrum alone, as the joint fit stores it.

    Returns:
        str: ``<component>_s<place>.<parameter>``.
    """
    component, _, parameter = name.partition(".")
    return f"{component}_s{place}.{parameter}"


def _signal(place: int) -> str:
    return "sha256:" + f"{place + 1:x}" * 64


def _gauss(x: Array, height: float, center: float, width: float) -> Array:
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _data(x: Array, y: Array, sigma: float | None = NOISE, **more: object) -> FitData:
    fields = {
        "x": tuple(x.tolist()),
        "y": tuple(y.tolist()),
        "sigma": None if sigma is None else (sigma,) * x.size,
        "axis_unit": "eV",
        "value_unit": "a.u.",
    }
    return FitData.model_validate(fields | more)


def _spectra(  # noqa: PLR0913  # one keyword per property of the synthetic series
    count: int = 5,
    *,
    seed: int = 20261222,
    sigma: float | None = NOISE,
    noises: tuple[float, ...] = (NOISE,) * 5,
    centers: tuple[float, ...] = (CENTER,) * 5,
    x: Array = AXIS,
) -> tuple[JointInput, ...]:
    """Simulate a series with one position and width, own heights and own levels.

    Returns:
        tuple[JointInput, ...]: The spectra, ascending by content id.
    """
    rng = np.random.default_rng(seed)
    return tuple(
        JointInput(
            signal=_signal(i),
            data=_data(
                x,
                _gauss(x, HEIGHTS[i], centers[i], WIDTH)
                + LEVELS[i]
                + rng.normal(0.0, noises[i], x.size),
                sigma,
            ),
        )
        for i in range(count)
    )


def _values(result: JointFitResult) -> dict[str, float]:
    return {p.name: p.value for p in result.outcome.parameters}


def _sigmas(result: JointFitResult) -> dict[str, float]:
    return {s.name: s.shown for s in result.sigmas.parameters if s.shown is not None}


class _Oracle:
    """The joined problem in NumPy: position, width, then height and level of each spectrum."""

    def __init__(self, spectra: tuple[JointInput, ...]) -> None:
        self.x = [np.array(s.data.x) for s in spectra]
        self.y = [np.array(s.data.y) for s in spectra]
        self.names = [POSITION, SPREAD]
        self.names += [_own(n, i) for i in range(len(spectra)) for n in (HEIGHT, OFFSET)]

    def residual(self, v: Array, scales: Array) -> Array:
        return np.concatenate(
            [
                (_gauss(x, v[2 + 2 * i], v[0], v[1]) + v[3 + 2 * i] - y) / scales[i]
                for i, (x, y) in enumerate(zip(self.x, self.y, strict=True))
            ]
        )

    def jacobian(self, v: Array, scales: Array) -> Array:
        blocks = []
        for i, x in enumerate(self.x):
            block = np.zeros((x.size, v.size))
            u = (x - v[0]) / v[1]
            shape = np.exp(-0.5 * u**2)
            block[:, 0] = v[2 + 2 * i] * shape * u / v[1]
            block[:, 1] = v[2 + 2 * i] * shape * u**2 / v[1]
            block[:, 2 + 2 * i] = shape
            block[:, 3 + 2 * i] = 1.0
            blocks.append(block / scales[i])
        return np.concatenate(blocks)

    def solve(self, scales: Array) -> Array:
        start = np.array([0.1, 1.0] + [1.0, 0.0] * len(self.x))
        fit = least_squares(
            self.residual, start, self.jacobian, args=(scales,), xtol=1e-15, ftol=1e-15, gtol=1e-15
        )
        return np.asarray(fit.x)

    def of(self, values: dict[str, float]) -> Array:
        return np.array([values[name] for name in self.names])

    def errors(self, v: Array, scales: Array, s2: float) -> Array:
        jacobian = self.jacobian(v, scales)
        return np.sqrt(s2 * np.diag(np.linalg.inv(jacobian.T @ jacobian)))


@pytest.mark.parametrize("sigma", [NOISE, None])
def test_oracle_values_and_errors_equal_scipy_and_the_closed_form(sigma: float | None) -> None:
    """Five spectra with a sigma, and without one where a common scale is asked for."""
    spectra = _spectra(sigma=sigma)
    result = fit_joint(
        JointRequest(spectra=spectra, model=MODEL, shared=SHARED, noise_model="common_scale")
    )
    oracle, scales = _Oracle(spectra), np.full(5, 1.0 if sigma is None else sigma)
    expected, found = oracle.solve(scales), oracle.of(_values(result))
    assert np.max(np.abs(found / expected - 1.0)) <= 1e-6

    residual = oracle.residual(found, scales)
    s2 = 1.0 if sigma is not None else float(residual @ residual) / (residual.size - found.size)
    errors = oracle.errors(found, scales, s2)
    assert np.max(errors / np.abs(found)) < 3e-2  # the bound of the module text rests on it
    assert np.max(np.abs(oracle.of(_sigmas(result)) / errors - 1.0)) <= 1e-5
    assert result.outcome.success
    assert result.stationarity.passed
    assert result.noise_model == ("given_sigma" if sigma is not None else "common_scale")
    assert result.outcome.dof == 5 * AXIS.size - 12


def test_oracle_of_a_noise_scale_for_each_spectrum() -> None:
    """Noise that differs by a factor of ten: SciPy, the scales iterated to their fixed point."""
    noises = (0.01, 0.1, 0.03, 0.02, 0.05)
    spectra = _spectra(sigma=None, noises=noises)
    result = fit_joint(
        JointRequest(spectra=spectra, model=MODEL, shared=SHARED, noise_model="scale_per_spectrum")
    )
    oracle, scales = _Oracle(spectra), np.ones(5)
    for _ in range(60):
        v = oracle.solve(scales)
        jacobian = oracle.jacobian(v, scales)
        leverage = np.einsum(
            "ij,jk,ik->i", jacobian, np.linalg.inv(jacobian.T @ jacobian), jacobian
        )
        spare = AXIS.size - leverage.reshape(5, -1).sum(axis=1)
        raw = oracle.residual(v, np.ones(5)).reshape(5, -1)
        scales = np.sqrt((raw**2).sum(axis=1) / spare)
    assert np.max(np.abs(oracle.of(_values(result)) / v - 1.0)) <= 1e-5
    assert oracle.of(_sigmas(result)) == pytest.approx(oracle.errors(v, scales, 1.0), rel=1e-4)
    assert [s.noise_level for s in result.spectra] == pytest.approx(scales.tolist(), rel=1e-4)
    assert [s.spare_points for s in result.spectra] == pytest.approx(spare.tolist(), rel=1e-4)
    assert result.stationarity.passed
    assert result.noise_model == "scale_per_spectrum"
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.quantile == "student_t"
    assert diagnostics.s2 == pytest.approx(1.0, rel=1e-4)


def _hits(n: int, first: int, noise_model: JointNoise | None) -> dict[tuple[str, float], int]:
    """Count how often the intervals of the shared parameters hold the truth.

    Returns:
        dict[tuple[str, float], int]: The hits by parameter and level.
    """
    truth, x = {POSITION: CENTER, SPREAD: WIDTH}, np.linspace(-3.0, 4.0, 41)
    hits = dict.fromkeys(itertools.product(truth, (0.682689, 0.95)), 0)
    for seed in range(first, first + n):
        request = JointRequest(
            spectra=_spectra(3, seed=seed, sigma=None if noise_model else NOISE, x=x),
            model=MODEL,
            shared=SHARED,
            noise_model=noise_model or "common_scale",
        )
        uncertainty = fit_joint(request).uncertainty
        for level in (0.682689, 0.95):
            for row in as_interval_estimate(uncertainty, level).parameters:
                if row.name in truth and row.lower is not None and row.upper is not None:
                    hits[row.name, level] += row.lower <= truth[row.name] <= row.upper
    return hits


@pytest.mark.parametrize("noise_model", [None, "common_scale", "scale_per_spectrum"])
def test_coverage_of_a_small_sample_is_inside_its_binomial_band(
    noise_model: JointNoise | None,
) -> None:
    """60 seeds against the exact 99.9 % band: a wrong covariance shows, a bad draw does not."""
    for (name, level), count in _hits(60, 1000, noise_model).items():
        low, high = binomial_band(60, level, 0.999)
        assert low <= count <= high, (name, level, count, (low, high))


def test_coverage_over_500_seeds_is_inside_the_bands_of_the_gate() -> None:
    for (name, level), count in _hits(500, 0, None).items():
        low, high = (0.64, 0.73) if level < 0.9 else (0.93, 0.97)
        assert low <= count / 500 <= high, (name, level, count)


@pytest.mark.parametrize("sigma", [NOISE, None])
@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
def test_single_spectrum_equals_the_single_fit_bit_for_bit(
    sigma: float | None, noise_model: JointNoise
) -> None:
    """One spectrum has one stored form, the single one: only the operation tells them apart."""
    (spectrum,) = _spectra(1, sigma=sigma)
    joint = fit_joint(
        JointRequest(spectra=(spectrum,), model=MODEL, shared=SHARED, noise_model=noise_model)
    )
    single = fit_spectrum(FitRequest(model=MODEL, data=spectrum.data))
    assert joint.outcome == single.outcome
    assert joint.sigmas == single.sigmas
    assert joint.uncertainty == single.uncertainty
    assert joint.derived == single.derived
    assert joint.warnings == single.warnings
    assert joint.spectra[0].spare_points == pytest.approx(single.outcome.dof, rel=1e-12)

    stored = stored_joint(joint, OPERATION)
    assert stored.spectra == ()
    assert stored == modelled_result(
        single, parents=(spectrum.signal,), operation=OPERATION, parent_conditions=((),)
    )


def _raw(place: int, spectrum: JointInput, energy: float = 0.0) -> RawSignal:
    data = spectrum.data
    return RawSignal(
        axis=np.array(data.x),
        values=np.array(data.y),
        sigma=None if data.sigma is None else np.array(data.sigma),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path=f"raw/{place}.dat", sha256="sha256:" + "22" * 32),
        metadata=Metadata.of(items=()),
        conditions=(
            Condition(name="incident_energy", value=energy, unit="eV"),
            Condition(name="temperature", value=20.0, unit="K"),
        ),
    )


@pytest.fixture
def session(tmp_path: Path) -> ProjectSession:
    """A project with the first three spectra of the series stored.

    Returns:
        ProjectSession: The bound project.
    """
    init_project(tmp_path)
    return sf.open_project(tmp_path)


def _stored(session: ProjectSession, count: int = 3) -> tuple[str, ...]:
    return tuple(
        session.store.put(_raw(i, spectrum, float(i))) for i, spectrum in enumerate(_spectra(count))
    )


def test_replay_and_order_change_neither_a_value_nor_the_content_id(
    session: ProjectSession,
) -> None:
    ids = _stored(session)
    made = {
        (result.result_id, result.model_dump_json())
        for sources in itertools.permutations(ids)
        for result in [Joint(sources=sources, model=MODEL, shared=SHARED).run(session.fetch)]
    }
    assert len(made) == 1
    step = Joint(sources=ids[::-1], model=MODEL, shared=SHARED[::-1])
    result = step.run(session.fetch)
    assert (result.result_id, result.model_dump_json()) in made
    assert result.result is not None
    assert result.result.parents == tuple(sorted(ids))

    again = Joint.model_validate_json(step.model_dump_json())
    assert again.sources == tuple(sorted(ids))
    assert again.run(session.fetch).result_id == result.result_id


def test_replay_in_a_fresh_process_stores_the_joint_fit(session: ProjectSession) -> None:
    """`sf.commit` replays the recorded step and stores the result only if the bytes match."""
    ids = _stored(session)
    result = sf.joint(sources=ids, model=MODEL, shared=SHARED, project=session)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    kept = session.fetch(result.result_id)
    assert kept == result.result


def test_commit_compares_each_copy_of_a_subtraction_with_its_own_signal(
    session: ProjectSession,
) -> None:
    """Spectra may declare different static subtractions; swapped copies are refused."""
    declared = SubtractionRecord(method="shirley", program="Athena", version="0.9.26")
    plain, other = (_raw(i, spectrum) for i, spectrum in enumerate(_spectra(2)))
    marked = RawSignal.model_validate(dict(other) | {"static_subtraction": declared})
    ids = tuple(session.store.put(signal) for signal in (plain, marked))
    result = sf.joint(sources=ids, model=MODEL, shared=SHARED, project=session)
    assert result.result_id is not None
    assert result.result is not None
    copies = {s.signal: s.static_subtraction for s in result.result.spectra}
    assert copies == {ids[0]: None, ids[1]: declared}

    first, second = result.result.spectra
    swapped = (
        first.model_copy(update={"static_subtraction": second.static_subtraction}),
        second.model_copy(update={"static_subtraction": first.static_subtraction}),
    )
    with pytest.raises(SubtractionMismatchError, match="lineage"):
        commit_result(
            result.result.model_copy(update={"spectra": swapped}), session.workspace, session.runs
        )

    sf.commit(target=result.result_id, project=session)
    assert session.store.get(ModelledResult, result.result_id, REGISTRY).document == result.result


def test_stored_form_names_every_spectrum_with_its_conditions(session: ProjectSession) -> None:
    ids = _stored(session)
    result = Joint(sources=ids, model=MODEL, shared=SHARED).run(session.fetch)
    stored = result.result
    assert stored is not None
    assert [s.signal for s in stored.spectra] == sorted(ids)
    assert [c.name for c in stored.conditions] == ["temperature"]
    energies = {s.signal: s.conditions[0].value for s in stored.spectra}
    assert energies == {signal: float(i) for i, signal in enumerate(ids)}
    assert stored.covariance is not None
    assert set(stored.covariance.names) == {p.name for p in stored.parameters}
    for place, spectrum in enumerate(stored.spectra):
        own = {_own(HEIGHT, place), _own(OFFSET, place)}
        assert set(spectrum.parameters) == {*SHARED, *own}
    spare = [s.spare_points for s in stored.spectra if s.spare_points is not None]
    assert math.fsum(spare) == pytest.approx(3 * AXIS.size - 8, rel=1e-12)


def test_mixed_sigma_is_refused_and_the_bare_spectra_are_named() -> None:
    spectra = _spectra(3)
    bare = spectra[1].model_copy(
        update={"data": spectra[1].data.model_copy(update={"sigma": None})}
    )
    request = JointRequest(spectra=(spectra[0], bare, spectra[2]), model=MODEL, shared=SHARED)
    with pytest.raises(FitError) as caught:
        fit_joint(request)
    assert _signal(1) in str(caught.value)
    assert _signal(0) not in str(caught.value)
    assert _signal(2) not in str(caught.value)


def test_selection_is_fitted_exactly_and_recorded(tmp_path: Path) -> None:
    """The filter keeps the 100 K spectra; one stored later with 100 K stays out of a replay."""
    session, _ = build_project(tmp_path, (0, 1, 5, 7, 10))
    chosen = select(project_candidates(session), Equals(field="temperature", value=TEMPERATURES[0]))
    assert len(chosen.content_ids) == 3
    step = Joint(selection=chosen, model=MODEL, shared=SHARED)
    result = step.run(session.fetch)
    assert result.selection == chosen
    assert step.sources == chosen.content_ids
    assert tuple(s.signal for s in result.spectra) == chosen.content_ids
    assert result.result is not None
    assert result.result.parents == chosen.content_ids

    later = add_spectrum(session, 2, like=0)
    now = select(project_candidates(session), chosen.filter)
    assert set(now.content_ids) == {*chosen.content_ids, later}
    recorded = Joint.model_validate_json(step.model_dump_json())
    assert recorded.selection == chosen
    assert recorded.run(session.fetch).result_id == result.result_id


def test_selection_stays_in_the_project_with_the_committed_fit(tmp_path: Path) -> None:
    """The stored result names the ids; the operation it points to names the filter beside them."""
    session, _ = build_project(tmp_path, (0, 1, 5))
    chosen = select(project_candidates(session), Equals(field="temperature", value=TEMPERATURES[0]))
    result = sf.joint(selection=chosen, model=MODEL, shared=SHARED, project=session)
    assert result.result_id is not None
    add_spectrum(session, 2, like=0)
    sf.commit(target=result.result_id, project=session)
    stored = session.store.get(ModelledResult, result.result_id, REGISTRY).document
    assert stored.parents == chosen.content_ids
    assert len(chosen.content_ids) == 2
    (line,) = [o for o in session.operations.entries() if o.kind == Joint.kind]
    assert line.plan_hash == stored.operation.digest
    assert Joint.model_validate_json(line.parameters_json).selection == chosen


def test_selection_that_disagrees_with_the_sources_is_refused() -> None:
    chosen = Selection(filter=Equals(field="sample", value="a"), content_ids=(_signal(0),))
    with pytest.raises(ValidationError, match="resolved to"):
        Joint(sources=(_signal(1),), selection=chosen, model=MODEL)
    with pytest.raises(ValidationError, match="needs the content ids"):
        Joint(model=MODEL)
    with pytest.raises(ValidationError, match="each signal once"):
        Joint(sources=(_signal(1), _signal(1)), model=MODEL)


def _with_condition(
    spectra: tuple[JointInput, ...], values: tuple[float, ...], unit: str
) -> tuple[JointInput, ...]:
    return tuple(
        s.model_copy(update={"conditions": (Condition(name="drive", value=v, unit=unit),)})
        for s, v in zip(spectra, values, strict=False)
    )


@pytest.mark.parametrize(("factor", "unit"), [(None, "eV"), (1.0, "eV"), (0.25, "T"), (-0.5, "T")])
def test_a_position_follows_an_outside_value(factor: float | None, unit: str) -> None:
    """A line at a constant distance from the incident energy, and one that moves with a field.

    Oracle: the same fit with each axis moved by the known shift and the position shared.
    """
    slope, drive = 1.0 if factor is None else factor, (0.5, -1.0, 1.5)
    centers = tuple(CENTER + slope * value for value in drive)
    spectra = _spectra(3, centers=centers)
    result = fit_joint(
        JointRequest(
            spectra=_with_condition(spectra, drive, unit),
            model=MODEL,
            shared=(SPREAD,),
            condition_ties=(ConditionTie(parameter=POSITION, condition="drive", factor=factor),),
        )
    )
    moved = tuple(
        s.model_copy(update={"data": _data(np.array(s.data.x) - slope * value, np.array(s.data.y))})
        for s, value in zip(spectra, drive, strict=True)
    )
    oracle = _Oracle(moved)
    scales = np.full(3, NOISE)
    expected = oracle.solve(scales)
    values = _values(result)
    for place, value in enumerate(drive):
        assert values[_own(POSITION, place)] == pytest.approx(expected[0] + slope * value, rel=1e-6)
    errors = oracle.errors(expected, scales, 1.0)
    assert _sigmas(result)[_own(POSITION, 0)] == pytest.approx(errors[0], rel=1e-5)
    assert values[SPREAD] == pytest.approx(expected[1], rel=1e-6)
    stored = stored_joint(result, OPERATION)
    assert _own(POSITION, 2) in stored.spectra[2].parameters


def test_a_position_fixed_to_the_outside_value_is_that_value() -> None:
    peak = PEAK.model_copy(update={"center": ParameterSpec(value=0.0, vary=False)})
    drive = (0.5, -1.0, 1.5)
    result = fit_joint(
        JointRequest(
            spectra=_with_condition(_spectra(3, centers=drive), drive, "eV"),
            model=FitModel(components=(peak, LEVEL)),
            shared=(SPREAD,),
            condition_ties=(ConditionTie(parameter=POSITION, condition="drive"),),
        )
    )
    assert tuple(_values(result)[_own(POSITION, i)] for i in range(3)) == drive


def test_one_spectrum_follows_its_condition_too() -> None:
    request = JointRequest(
        spectra=_with_condition(_spectra(1), (0.3,), "eV"),
        model=MODEL,
        condition_ties=(ConditionTie(parameter=POSITION, condition="drive"),),
    )
    peak = PEAK.model_copy(update={"center": ParameterSpec(value=0.1 + 0.3)})
    model = FitModel(components=(peak, LEVEL))
    single = fit_spectrum(FitRequest(model=model, data=request.spectra[0].data))
    assert fit_joint(request).outcome == single.outcome


def test_a_position_free_in_every_spectrum_is_found_in_each() -> None:
    centers = (0.2, 0.5, 0.9)
    result = fit_joint(
        JointRequest(spectra=_spectra(3, centers=centers), model=MODEL, shared=(SPREAD,))
    )
    values, sigmas = _values(result), _sigmas(result)
    for place, center in enumerate(centers):
        name = _own(POSITION, place)
        assert abs(values[name] - center) <= 4.0 * sigmas[name]


def test_nothing_shared_equals_the_single_fits() -> None:
    """Without a shared parameter the joint fit is the single fits side by side."""
    spectra = _spectra(3)
    joint = fit_joint(JointRequest(spectra=spectra, model=MODEL))
    values, sigmas = _values(joint), _sigmas(joint)
    for place, spectrum in enumerate(spectra):
        single = fit_spectrum(FitRequest(model=MODEL, data=spectrum.data))
        for parameter in single.outcome.parameters:
            name = _own(parameter.name, place)
            assert values[name] == pytest.approx(parameter.value, rel=1e-6)
            assert sigmas[name] == pytest.approx(single.sigmas.of(parameter.name).shown, rel=1e-5)


def test_a_component_shared_as_a_whole_keeps_its_plain_names() -> None:
    names = tuple(parameter_names(FitModel(components=(PEAK,))))
    spectra = _spectra(3)
    same = tuple(
        s.model_copy(update={"data": _data(AXIS, _gauss(AXIS, 2.0, CENTER, WIDTH) + 0.1 * i)})
        for i, s in enumerate(spectra)
    )
    result = fit_joint(JointRequest(spectra=same, model=MODEL, shared=names))
    assert [p.name for p in result.outcome.parameters] == [
        *names,
        *(_own(OFFSET, i) for i in range(3)),
    ]
    assert {q.component for q in result.derived} == {"p"}
    assert stored_joint(result, OPERATION).spectra[2].parameters == (*names, _own(OFFSET, 2))


def test_ties_inside_the_model_hold_in_every_spectrum() -> None:
    """A doublet: the second line keeps its distance and half the height, in each spectrum."""
    fixed = ParameterSpec(value=0.5, vary=False)
    second = GaussianPeak(id="q", amplitude=fixed, center=fixed, sigma=fixed)
    ties = (
        OffsetTie(target=second.ref.center, source=PEAK.ref.center, delta=2.0),
        RatioTie(target=second.ref.amplitude, source=PEAK.ref.amplitude, factor=0.5),
        RatioTie(target=second.ref.sigma, source=PEAK.ref.sigma, factor=1.0),
    )
    model = FitModel(components=(PEAK, second, LEVEL), ties=ties)
    spectra = tuple(
        s.model_copy(
            update={
                "data": _data(
                    AXIS,
                    np.array(s.data.y) + _gauss(AXIS, 0.5 * HEIGHTS[i], CENTER + 2.0, WIDTH),
                )
            }
        )
        for i, s in enumerate(_spectra(3))
    )
    result = fit_joint(JointRequest(spectra=spectra, model=model, shared=SHARED))
    values = _values(result)
    assert result.stationarity.passed
    assert values[POSITION] == pytest.approx(CENTER, abs=0.02)
    for place in range(3):
        assert values[_own(qualified(second, "center"), place)] == values[POSITION] + 2.0
        height = values[_own(HEIGHT, place)]
        assert values[_own(qualified(second, "amplitude"), place)] == 0.5 * height
    with pytest.raises(FitError, match="tied inside the model"):
        fit_joint(JointRequest(spectra=spectra, model=model, shared=(qualified(second, "center"),)))


@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
@pytest.mark.parametrize("line", [GaussianPeak, LorentzianPeak])
def test_every_spectrum_has_an_error_on_its_area_and_width(
    noise_model: JointNoise, line: type[GaussianPeak] | type[LorentzianPeak]
) -> None:
    """The area error is the delta method over the covariance, also where the width is a copy."""
    peak = line(id="p", amplitude=PEAK.amplitude, center=PEAK.center, sigma=PEAK.sigma)
    result = fit_joint(
        JointRequest(
            spectra=_spectra(3, sigma=None),
            model=FitModel(components=(peak, LEVEL)),
            shared=SHARED,
            noise_model=noise_model,
        )
    )
    values, covariance = _values(result), result.uncertainty.covariance
    assert isinstance(covariance, Covariance)
    found = {(q.component, q.quantity): q for q in result.derived}
    assert len(found) == 9
    for place in range(3):
        names = (_own(HEIGHT, place), SPREAD)
        area = found[f"p_s{place}", "area"]
        assert area.value is not None
        gradient = np.array([area.value / values[name] for name in names])
        at = [covariance.names.index(name) for name in names]
        block = np.array([[covariance.matrix[j][k] for k in at] for j in at], dtype=float)
        assert isinstance(area.sigma, Sigma)
        assert area.sigma.value == pytest.approx(math.sqrt(gradient @ block @ gradient), rel=1e-5)
        width, first = found[f"p_s{place}", "fwhm"], found["p_s0", "fwhm"]
        assert isinstance(width.sigma, Sigma)
        assert isinstance(first.sigma, Sigma)
        assert width.sigma.value == pytest.approx(first.sigma.value, rel=1e-5)


def test_a_masked_point_and_another_axis_leave_the_fit_as_if_deleted() -> None:
    first, second, third = _spectra(3)
    spoiled = list(second.data.y)
    spoiled[7] = 1e6
    masked = second.model_copy(
        update={"data": second.data.model_copy(update={"y": tuple(spoiled), "masked": (7,)})}
    )
    keep = [i for i in range(AXIS.size) if i != 7]
    y = np.array(second.data.y)
    deleted = second.model_copy(update={"data": _data(AXIS[keep], y[keep])})
    results = [
        fit_joint(JointRequest(spectra=(first, s, third), model=MODEL, shared=SHARED))
        for s in (masked, deleted)
    ]
    assert _values(results[0]) == _values(results[1])
    assert _sigmas(results[0]) == _sigmas(results[1])
    assert [s.n_points for s in results[0].spectra] == [81, 80, 81]
    assert results[0].spectra[1].rss == pytest.approx(results[1].spectra[1].rss, rel=1e-12)


def test_correlated_residuals_are_named_by_spectrum() -> None:
    spectra = _spectra(3)
    wavy = np.array(spectra[1].data.y) + 0.1 * np.sin(4.0 * AXIS)
    bent = spectra[1].model_copy(update={"data": _data(AXIS, wavy)})
    result = fit_joint(
        JointRequest(spectra=(spectra[0], bent, spectra[2]), model=MODEL, shared=SHARED)
    )
    assert result.residual_correlation.verdict == "correlated_residuals"
    messages = [w.message for w in result.warnings if w.kind == "correlated_residuals"]
    assert any(message.startswith("Spectrum s1 (content id ") for message in messages)
    assert result.spectra[1].residual_correlation.verdict == "correlated_residuals"


def _one_line_moved(by: float, shared: tuple[str, ...], *, sigma: bool = True) -> JointFitResult:
    """Fit three spectra of one line, which stands elsewhere in the first of them.

    Returns:
        JointFitResult: The joint fit.
    """
    axis, rng = np.linspace(0.0, 12.0, 241), np.random.default_rng(0)
    spectra = []
    for place, (height, noise) in enumerate(((1.0, 0.01), (1.6, 0.02), (0.7, 0.04))):
        y = _gauss(axis, height, 6.3 + (0.0 if place else by), 0.75) + rng.normal(0.0, noise, 241)
        data = _data(axis, y, sigma=noise if sigma else None)
        spectra.append(JointInput(signal=_signal(place), data=data))
    peak = PEAK.model_copy(
        update={"center": ParameterSpec(value=6.3), "sigma": ParameterSpec(value=0.75, min=0.05)}
    )
    model = FitModel(components=(peak,))
    return fit_joint(JointRequest(spectra=tuple(spectra), model=model, shared=shared))


def _correlated(result: JointFitResult) -> list[str]:
    return [w.message for w in result.warnings if w.kind == "correlated_residuals"]


NOT_EQUAL: Final = (
    "a shared parameter that is not equal in all spectra can cause it too",
    "the spectrum named here need not be the one that differs",
    "fit each spectrum alone and compare the values with their errors",
)
"""What the warning on correlated residuals adds where a parameter is shared."""


def test_a_shared_parameter_that_differs_is_named_as_a_cause_beside_the_spectra() -> None:
    """Only the first line is moved, yet an unmoved spectrum is named as well."""
    messages = _correlated(_one_line_moved(0.05, SHARED))
    assert [m.split(" (")[0] for m in messages] == ["Spectrum s0", "Spectrum s1"]
    for message in messages:
        assert all(words in message for words in NOT_EQUAL)
        assert "read them with noise" not in message
        assert "\n" not in message


@pytest.mark.parametrize("sigma", [True, False])
def test_without_a_shared_parameter_the_warning_does_not_speak_of_one(*, sigma: bool) -> None:
    """The same wavy spectrum with and without sharing; without errors the noise can be uneven."""
    given_sigma = NOISE if sigma else None
    spectra = _spectra(3, sigma=given_sigma)
    wavy = np.array(spectra[1].data.y) + 0.1 * np.sin(4.0 * AXIS)
    bent = spectra[1].model_copy(update={"data": _data(AXIS, wavy, sigma=given_sigma)})
    for shared in ((), SHARED):
        request = JointRequest(spectra=(spectra[0], bent, spectra[2]), model=MODEL, shared=shared)
        messages = _correlated(fit_joint(request))
        assert messages
        for message in messages:
            assert [words in message for words in NOT_EQUAL] == [bool(shared)] * 3
            assert ("uneven noise can cause it too" in message) is not sigma


def test_one_spectrum_alone_shares_nothing() -> None:
    wavy = np.array(_spectra(1)[0].data.y) + 0.1 * np.sin(4.0 * AXIS)
    alone = JointInput(signal=_signal(0), data=_data(AXIS, wavy))
    (message,) = _correlated(fit_joint(JointRequest(spectra=(alone,), model=MODEL, shared=SHARED)))
    assert "shared parameter" not in message


def test_several_backgrounds_over_the_limit_of_their_area_share_one_clause() -> None:
    """Three levels of their own read low: the text says it once and gives the largest shift."""
    spectra = tuple(_counted(place, noise="counts", top=40.0, level=5.0) for place in range(3))
    result = fit_joint(JointRequest(spectra=spectra, model=MODEL, shared=SHARED))
    (found,) = (w for w in result.warnings if w.kind == "low_counts")
    assert set(found.components) >= {"bg_s0", "bg_s1", "bg_s2"}
    assert (
        found.message.count("the backgrounds named here read up to about one count low, because")
        == 1
    )


def test_a_shared_width_on_its_bound_is_named_as_the_user_knows_it() -> None:
    peak = PEAK.model_copy(update={"sigma": ParameterSpec(value=0.5, min=0.05, max=0.6)})
    result = fit_joint(
        JointRequest(spectra=_spectra(3), model=FitModel(components=(peak, LEVEL)), shared=SHARED)
    )
    assert [bound.name for bound in result.outcome.at_bound] == [SPREAD]
    assert result.stationarity.held == (SPREAD,)
    assert result.sigmas.of(SPREAD).sigma_withheld == "at_bound"
    assert result.sigmas.of(POSITION).conditional_on == (SPREAD,)
    text = result.model_dump_json(include={"warnings", "outcome", "uncertainty", "sigmas"})
    assert _own(SPREAD, 0) not in text
    assert stored_joint(result, OPERATION).parameters[2].sigma_withheld == "at_bound"


def test_counts_in_every_spectrum_are_warned_about_when_low() -> None:
    rng = np.random.default_rng(3)
    spectra = []
    for i in range(2):
        y = rng.poisson(_gauss(AXIS, 3.0, CENTER, WIDTH) + 0.5).astype(float)
        sigma = tuple(np.sqrt(np.maximum(y, 1.0)).tolist())
        data = _data(AXIS, y, sigma=None, value_unit="counts")
        counts = FitData.model_validate(dict(data) | {"sigma": sigma, "noise": "counts"})
        spectra.append(JointInput(signal=_signal(i), data=counts))
    result = fit_joint(JointRequest(spectra=tuple(spectra), model=MODEL, shared=SHARED))
    assert "low_counts" in {w.kind for w in result.warnings}


def _counted(place: int, *, noise: str | None, top: float = 3.0, level: float = 0.5) -> JointInput:
    """Draw one spectrum of Poisson counts with the root of the count as its sigma.

    Returns:
        JointInput: The spectrum, declared as counts or not.
    """
    y = np.random.default_rng(place + 3).poisson(_gauss(AXIS, top, CENTER, WIDTH) + level)
    data = _data(AXIS, y.astype(float), sigma=None, value_unit="counts")
    sigma = tuple(np.sqrt(np.maximum(y, 1.0)).tolist())
    counts = FitData.model_validate(dict(data) | {"sigma": sigma, "noise": noise})
    return JointInput(signal=_signal(place), data=counts)


def _low_warnings(result: JointFitResult) -> list[LowCountsWarning]:
    return [w for w in result.warnings if isinstance(w, LowCountsWarning)]


GUESS: Final = "these values look like raw counts"


@pytest.mark.parametrize("count", [1, 2])
def test_undeclared_low_counts_warn_in_a_joint_fit_and_change_no_number(count: int) -> None:
    results = []
    for noise in ("counts", None):
        spectra = tuple(_counted(i, noise=noise) for i in range(count))
        results.append(fit_joint(JointRequest(spectra=spectra, model=MODEL, shared=SHARED)))
    declared, guessed = results
    (known,), (guess,) = _low_warnings(declared), _low_warnings(guessed)
    assert guess.message.startswith(GUESS)
    assert GUESS not in known.message
    assert (guess.components, guess.shift) == (known.components, known.shift)
    numbers = {"outcome", "uncertainty", "sigmas", "derived", "stationarity", "spectra"}
    assert guessed.model_dump_json(include=numbers) == declared.model_dump_json(include=numbers)


def test_undeclared_high_counts_do_not_warn_in_a_joint_fit() -> None:
    spectra = tuple(_counted(i, noise=None, top=2000.0, level=5000.0) for i in range(2))
    peak = PEAK.model_copy(update={"amplitude": ParameterSpec(value=1500.0)})
    level = LEVEL.model_copy(update={"c": ParameterSpec(value=4900.0)})
    model = FitModel(components=(peak, level))
    result = fit_joint(JointRequest(spectra=spectra, model=model, shared=SHARED))
    assert result.stationarity.passed
    assert _low_warnings(result) == []


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("declared", "declared", "statement"),
        ("declared", "root", "guess"),
        ("root", "root", "guess"),
        ("declared", "other", None),
        ("root", "other", None),
        ("other", "other", None),
    ],
)
def test_a_joint_fit_is_judged_only_where_every_spectrum_is_of_counts(
    first: str, second: str, expected: str | None
) -> None:
    """One row per pair; the order of the spectra does not matter.

    ``root`` is undeclared with the root of the count, ``other`` has a sigma of its own.
    """
    spectra = []
    for place, kind in enumerate((first, second)):
        made = _counted(place, noise="counts" if kind == "declared" else None)
        if kind == "other":
            sigma = tuple(1.1 * value for value in made.data.sigma or ())
            data = FitData.model_validate(dict(made.data) | {"sigma": sigma})
            made = made.model_copy(update={"data": data})
        spectra.append(made)
    for order in (tuple(spectra), tuple(reversed(spectra))):
        found = _low_warnings(fit_joint(JointRequest(spectra=order, model=MODEL, shared=SHARED)))
        kinds = ["guess" if w.message.startswith(GUESS) else "statement" for w in found]
        assert kinds == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    ("shared", "named"),
    [
        ((OFFSET,), ("p_s0", "bg", "p_s1", "p_s2")),
        ((HEIGHT, POSITION, SPREAD), ("p", "bg_s0", "bg_s1", "bg_s2")),
        (SHARED, ("p_s0", "bg_s0", "p_s1", "bg_s1", "p_s2", "bg_s2")),
    ],
    ids=["shared background", "shared peak", "peak shared in part"],
)
@pytest.mark.parametrize("noise", ["counts", None])
def test_a_shared_component_of_low_counts_is_named_once_and_in_order(
    shared: tuple[str, ...], named: tuple[str, ...], noise: str | None
) -> None:
    """A component shared as a whole has its own name, one shared in part one name per spectrum.

    All spectra hold the same counts, so a component is low in all or in none. The sentence names
    five and counts the rest.
    """
    drawn = _counted(0, noise=noise, top=6.0, level=3.0)
    spectra = tuple(drawn.model_copy(update={"signal": _signal(i)}) for i in range(3))
    model = FitModel(
        components=(
            PEAK.model_copy(update={"amplitude": ParameterSpec(value=5.0)}),
            LEVEL.model_copy(update={"c": ParameterSpec(value=3.0)}),
        )
    )
    result = fit_joint(JointRequest(spectra=spectra, model=model, shared=shared))
    (warning,) = _low_warnings(result)
    assert warning.components == named
    said = re.findall(r"\b(?:p|bg)(?:_s\d)?\b", warning.message)
    assert said == [*named[:5]]
    assert (" and 1 more by up to" in warning.message) == (len(named) > 5)
    assert re.search(r"\d+% of the area \(for a constant: of its value\)", warning.message)


@pytest.mark.parametrize(
    ("shared", "whole"),
    [
        ((), "bg_s0, bg_s1 by up to 31% of their values;"),
        ((OFFSET,), "bg by up to 31% of its value;"),
    ],
)
def test_the_shift_of_constants_alone_is_a_share_of_their_values(
    shared: tuple[str, ...], whole: str
) -> None:
    """Two levels of 3 counts; shared they are one constant with one value.

    The weighted mean of Poisson counts of mean 3 lies 31.3 % low by the closed form of scipy.
    """
    flat = np.full(AXIS.size, 3.0)
    data = _data(AXIS, flat, sigma=math.sqrt(3.0), value_unit="counts", noise="counts")
    spectra = tuple(JointInput(signal=_signal(place), data=data) for place in range(2))
    model = FitModel(components=(LEVEL.model_copy(update={"c": ParameterSpec(value=3.0)}),))
    (warning,) = _low_warnings(fit_joint(JointRequest(spectra=spectra, model=model, shared=shared)))
    assert f"expected to shift {whole}" in warning.message
    assert "area" not in warning.message


RISE: Final = LinearBackground(
    id="bg", slope=ParameterSpec(value=2.0), intercept=ParameterSpec(value=20.0)
)


@pytest.mark.parametrize(
    ("component", "expected", "ranges"),
    [
        (PEAK, lambda x: _gauss(x, 5.0, CENTER, WIDTH), ((0.4, 9.4), (-4.0, 5.0))),
        (RISE, lambda x: 20.0 + 2.0 * x, ((20.0, 28.0), (-8.0, 0.0))),
    ],
    ids=["two shifts", "an offset and a shift"],
)
def test_the_copies_of_a_shared_component_are_named_with_the_largest_shift(
    monkeypatch: pytest.MonkeyPatch,
    component: GaussianPeak | LinearBackground,
    expected: Callable[[Array], Array],
    ranges: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """The copies are off by different amounts on their own axes.

    The peak is off by more in the first spectrum; the background is over the limit of its error
    bar in the first and over that of the area in the second. The oracle is the warning of the same
    endpoint in the names of the copies.
    """
    copies: list[LowCountsWarning] = []

    def spy(
        solver: Engine,
        lin: Linearisation,
        model: FitModel,
        names: Mapping[str, str],
        points: Mapping[str, slice],
    ) -> LowCountsWarning | None:
        plain = low_counts_warning(solver, lin, model, points=points)
        copies.extend([] if plain is None else [plain])
        return low_counts_warning(solver, lin, model, names, points)

    monkeypatch.setattr(joint, "low_counts_warning", spy)
    spectra = []
    for place, (low, high) in enumerate(ranges):
        x = np.arange(low, high, 0.1)
        y = np.round(expected(x))
        data = _data(x, y, sigma=None, value_unit="counts")
        sigma = tuple(np.sqrt(np.maximum(y, 1.0)).tolist())
        counts = FitData.model_validate(dict(data) | {"sigma": sigma, "noise": "counts"})
        spectra.append(JointInput(signal=_signal(place), data=counts))
    model = FitModel(components=(component,))
    asked = JointRequest(spectra=tuple(spectra), model=model, shared=parameter_names(model))
    result = fit_joint(asked)
    (named,), (plain,) = _low_warnings(result), copies
    first, second = (f"{component.id}_s{place}" for place in range(2))
    assert plain.components == (first, second)
    assert named.components == (component.id,)
    assert named.shift == plain.shift
    (moved,) = re.findall(r"by up to \d+% of the area", plain.message)
    assert f"it is expected to shift {component.id} {moved}" in named.message
    assert len(re.findall(rf"\b{component.id}\b", named.message)) == 1


type Place = tuple[Array, float, float]
"""The axis, the height of the peak and the level of one spectrum of `_places`."""

FEW: Final = (3.0, 0.5)
MANY: Final = (2000.0, 5000.0)
WIDE: Final = np.linspace(-4.0, 9.0, 140)


def _places(places: tuple[Place, ...], *, masked: bool = False) -> tuple[JointInput, ...]:
    """Draw declared counts, one spectrum per place, with some points masked if asked.

    Returns:
        tuple[JointInput, ...]: The spectra in their order.
    """
    spectra = []
    for at, (x, top, level) in enumerate(places):
        middle = float(x.mean())
        y = np.random.default_rng(at + 3).poisson(_gauss(x, top, middle, WIDTH) + level)
        sigma = np.sqrt(np.maximum(y, 1.0))
        data = _data(x, y.astype(float), sigma=None, value_unit="counts")
        more = {"masked": (0, 5, x.size - 1)} if masked else {}
        fields = dict(data) | {"sigma": tuple(sigma.tolist()), "noise": "counts"} | more
        spectra.append(JointInput(signal=_signal(at), data=FitData.model_validate(fields)))
    return tuple(spectra)


def _started(places: tuple[Place, ...]) -> FitModel:
    """Return the model with starts between the spectra; axes far apart need a loose start.

    Returns:
        FitModel: The peak and the level.
    """
    middle = float(np.mean([x.mean() for x, _, _ in places]))
    top, level = (float(np.median([place[k] for place in places])) for k in (1, 2))
    peak = PEAK.model_copy(
        update={
            "amplitude": ParameterSpec(value=top),
            "center": ParameterSpec(value=middle + 0.1),
        }
    )
    return FitModel(components=(peak, LEVEL.model_copy(update={"c": ParameterSpec(value=level)})))


def _amounts(message: str) -> list[str]:
    found = re.finditer(
        r"by up to \d+%|(?<=reads )about .*? (?:low|high)|(?<=read )about .*? (?:low|high)", message
    )
    return [match[0] for match in found]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    ("axes", "low"),
    [
        ((AXIS,) * 5, (2,)),
        ((AXIS,) * 5, (0, 1, 2, 3, 4)),
        ((AXIS, WIDE, AXIS[::2], WIDE[3:], AXIS), (1,)),
        ((AXIS, WIDE, AXIS[::2], WIDE[3:], AXIS), (0, 1, 2, 3, 4)),
        ((AXIS, AXIS + 0.5, AXIS - 0.3), (1,)),
        ((AXIS, AXIS + 0.5, AXIS - 0.3), (0, 1, 2)),
    ],
    ids=["middle", "all", "lengths, one", "lengths, all", "overlapping, one", "overlapping, all"],
)
def test_every_spectrum_of_a_joint_fit_is_judged_on_its_own_axis(
    axes: tuple[Array, ...], low: tuple[int, ...], *, masked: bool
) -> None:
    """With nothing shared the joint fit names what the single fits name, and by as much.

    The oracle is the single fit of each spectrum: its components, its shift and its figures. The
    two solvers stop at slightly different points, so the shifts agree to 1e-4 only.
    """
    places = tuple((x, *(FEW if at in low else MANY)) for at, x in enumerate(axes))
    spectra = _places(places, masked=masked)
    model = _started(((axes[0], *FEW),) if len(low) > 1 else places)
    joined = fit_joint(JointRequest(spectra=spectra, model=model))
    alone = [_low_warnings(fit_joint(JointRequest(spectra=(s,), model=model))) for s in spectra]
    assert joined.stationarity.passed
    (warning,) = _low_warnings(joined)
    expected = [f"{c}_s{at}" for at, found in enumerate(alone) for w in found for c in w.components]
    assert {int(name.rpartition("_s")[2]) for name in expected} == set(low)
    assert list(warning.components) == expected
    singles = [w for found in alone for w in found]
    assert warning.shift == pytest.approx(max(w.shift for w in singles), rel=1e-4)
    said = _amounts(warning.message)
    assert said
    assert set(said) <= {amount for w in singles for amount in _amounts(w.message)}


@pytest.mark.parametrize("level", [0.3, 20.0, 200.0])
def test_a_background_alone_in_spectra_apart_is_judged_as_in_its_single_fit(level: float) -> None:
    """Three axes without a common point, no peak; the other spectra are no neighbours of a level.

    A level of 0.3 counts is over the limit of its own area. Beside a component of its own
    spectrum it would be compared with one count per point.
    """
    model = FitModel(components=(LEVEL.model_copy(update={"c": ParameterSpec(value=level)}),))
    spectra = _places(tuple((AXIS + 20.0 * at, 0.0, level) for at in (1, 0, 2)))
    joined = _low_warnings(fit_joint(JointRequest(spectra=spectra, model=model)))
    alone = [_low_warnings(fit_joint(JointRequest(spectra=(s,), model=model))) for s in spectra]
    assert all(alone)
    (warning,) = joined
    assert warning.components == ("bg_s0", "bg_s1", "bg_s2")
    singles = [w for found in alone for w in found]
    assert warning.shift == pytest.approx(max(w.shift for w in singles), rel=1e-4)
    assert set(_amounts(warning.message)) <= {a for w in singles for a in _amounts(w.message)}


@pytest.mark.parametrize("place", [FEW, (100.0, 20.0)])
def test_a_joint_fit_of_one_spectrum_has_the_message_of_the_single_fit(
    place: tuple[float, float],
) -> None:
    (spectrum,) = _places(((AXIS, *place),))
    model = _started(((AXIS, *place),))
    single = fit_spectrum(FitRequest(model=model, data=spectrum.data))
    joined = fit_joint(JointRequest(spectra=(spectrum,), model=model))
    assert _low_warnings(joined)
    assert joined.warnings == single.warnings


def test_many_low_spectra_are_all_in_components_and_five_in_the_sentence() -> None:
    spectra = _places(((AXIS, *FEW),) * 12)
    result = fit_joint(
        JointRequest(spectra=spectra, model=_started(((AXIS, *FEW),)), shared=(OFFSET, *SHARED))
    )
    (warning,) = _low_warnings(result)
    peaks = [f"p_s{at}" for at in range(12)]
    assert [name for name in warning.components if name != "bg"] == peaks
    assert "p_s0, p_s1, p_s2, p_s3, p_s4 and 7 more by up to" in warning.message
    assert "p_s5" not in warning.message


@pytest.mark.parametrize(
    ("count", "words"),
    [
        (1, "bg_s0 reads about one count low, more than its error bar allows for"),
        (2, "bg_s0, bg_s1 read about one count low, more than their error bars allow for"),
        (6, "bg_s4 and 1 more read about one count low, more than their error bars allow for"),
    ],
)
def test_the_verb_follows_the_number_of_low_backgrounds(count: int, words: str) -> None:
    place = (AXIS, 300.0, 20.0)
    others = ((AXIS, 3000.0, 20000.0),) if count == 1 else ()
    spectra = _places((place,) * count + others)
    model = _started((place,))
    (warning,) = _low_warnings(fit_joint(JointRequest(spectra=spectra, model=model)))
    assert words in warning.message


def test_the_declared_subtraction_is_kept_where_all_agree_and_per_spectrum() -> None:
    declared = DeclaredSubtraction(method="shirley", program="Athena", version="0.9.26")
    spectra = _spectra(2)
    marked = tuple(
        s.model_copy(update={"data": s.data.model_copy(update={"static_subtraction": declared})})
        for s in spectra
    )
    both = stored_joint(fit_joint(JointRequest(spectra=marked, model=MODEL)), OPERATION)
    assert both.static_subtraction is not None
    one = stored_joint(
        fit_joint(JointRequest(spectra=(marked[0], spectra[1]), model=MODEL)), OPERATION
    )
    assert one.static_subtraction is None
    assert [s.static_subtraction is None for s in one.spectra] == [False, True]


def _changed(place: int, **changes: object) -> tuple[JointInput, ...]:
    spectra = list(_spectra(3))
    data = FitData.model_validate(dict(spectra[place].data) | changes)
    spectra[place] = spectra[place].model_copy(update={"data": data})
    return tuple(spectra)


def _marked_id() -> FitModel:
    return FitModel(components=(PEAK.model_copy(update={"id": "p_s1"}), LEVEL))


@pytest.mark.parametrize(
    ("build", "words"),
    [
        (lambda: JointRequest(spectra=_changed(1, axis_unit="nm"), model=MODEL), "axis units"),
        (lambda: JointRequest(spectra=_changed(1, value_unit="cps"), model=MODEL), "value units"),
        (lambda: JointRequest(spectra=_spectra(2), model=_marked_id()), "mark of a spectrum"),
        (
            lambda: JointRequest(
                spectra=_spectra(2),
                model=MODEL,
                condition_ties=(ConditionTie(parameter=POSITION, condition="drive"),),
            ),
            r"^s0 \(content id [0-9a-f]{12}\) has no condition",
        ),
        (
            lambda: JointRequest(
                spectra=_with_condition(_spectra(2), (1.0, 2.0), "T"),
                model=MODEL,
                condition_ties=(ConditionTie(parameter=POSITION, condition="drive"),),
            ),
            r"of s0 \(content id [0-9a-f]{12}\) is in .*not in 'eV'",
        ),
        (
            lambda: JointRequest(
                spectra=_spectra(2, sigma=None, x=np.array([0.0, 1.0, 2.0])), model=MODEL
            ),
            "free parameters without sigma",
        ),
    ],
)
def test_a_set_without_a_defined_joint_fit_is_refused(
    build: Callable[[], JointRequest], words: str
) -> None:
    with pytest.raises(FitError, match=words):
        fit_joint(build())


def test_an_exact_spectrum_has_no_noise_scale_and_is_refused() -> None:
    spectra = _spectra(2, sigma=None, noises=(0.0, 0.01))
    request = JointRequest(
        spectra=spectra, model=MODEL, shared=SHARED, noise_model="scale_per_spectrum"
    )
    with pytest.raises(FitError, match="noise scale"):
        fit_joint(request)


def test_an_unknown_name_and_a_name_given_twice_are_refused() -> None:
    stranger = qualified(PEAK.model_copy(update={"id": "z"}), "center")
    with pytest.raises(UnknownComponentError):
        fit_joint(JointRequest(spectra=_spectra(2), model=MODEL, shared=(stranger,)))
    tie = ConditionTie(parameter=POSITION, condition="drive")
    with pytest.raises(ValidationError, match="not both or twice"):
        JointRequest(spectra=_spectra(2), model=MODEL, shared=SHARED, condition_ties=(tie,))
    with pytest.raises(ValidationError, match="each signal once"):
        JointRequest(spectra=_spectra(1) * 2, model=MODEL)


def test_a_line_shape_without_a_product_area_keeps_the_reason() -> None:
    """The engine's reason stays where the area is no constant times height and width."""
    peak = PseudoVoigtPeak(
        id="p",
        amplitude=PEAK.amplitude,
        center=PEAK.center,
        sigma=PEAK.sigma,
        fraction=ParameterSpec(value=0.2, min=0.0, max=1.0),
    )
    result = fit_joint(
        JointRequest(spectra=_spectra(2), model=FitModel(components=(peak, LEVEL)), shared=SHARED)
    )
    area = next(q for q in result.derived if q.name == "p_s1.area")
    assert not isinstance(area.sigma, Sigma)
    assert area.sigma.reason == "tied_dependency"


@settings(max_examples=30, deadline=None)
@given(order=st.permutations(range(5)), names=st.permutations((POSITION, SPREAD, HEIGHT)))
def test_a_request_has_one_order(order: list[int], names: list[str]) -> None:
    """Any order of spectra and names gives the same request, so the same fit and digest."""
    spectra = _spectra(5)
    given_ = JointRequest(
        spectra=tuple(spectra[i] for i in order), model=MODEL, shared=tuple(names)
    )
    assert given_ == JointRequest(
        spectra=spectra, model=MODEL, shared=tuple(sorted((POSITION, SPREAD, HEIGHT)))
    )


def test_the_result_is_read_back_from_its_json() -> None:
    result = fit_joint(JointRequest(spectra=_spectra(2), model=MODEL, shared=SHARED))
    assert JointFitResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError, match="result_id"):
        JointFitResult.model_validate(dict(result) | {"result_id": _signal(0)})
    with pytest.raises(ValidationError, match="in its order"):
        JointFitResult.model_validate(dict(result) | {"spectra": result.spectra[::-1]})


def test_the_single_step_and_the_joint_step_agree_on_one_signal(session: ProjectSession) -> None:
    (source,) = _stored(session, 1)
    single = Fit(source=source, model=MODEL).run(session.fetch).result
    joint = Joint(sources=(source,), model=MODEL, shared=SHARED).run(session.fetch).result
    assert single is not None
    assert joint is not None
    assert joint == single.model_copy(update={"operation": joint.operation})
    assert content_hash(joint) != content_hash(single)
