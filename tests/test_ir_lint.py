"""The identifiability lint on the sf-ir model before a fit.

The rate test fits every case of the coverage gate with 200 seeds and compares what the lint said
before each fit with how the fit ended, read off the engine's covariance with numpy. The rule tests
use closed forms: the correlation of slope and intercept of a straight line is ``-mean(x) /
rms(x)``, the standard error of a constant is ``noise / sqrt(n)``, and a Gaussian has a written-out
derivative.
"""

import itertools
import json
import math
import multiprocessing
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Final

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from spectrafit.expr import exp
from spectrafit.fitting import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    IdentifiabilityWarning,
    LmSettings,
    TrfSettings,
    Vector,
    default_engine,
    fit_spectrum,
)
from spectrafit.fitting import run as run_module
from spectrafit.fitting._shard import _verdict
from spectrafit.fitting.identifiability import (
    BOUND_REACH,
    CORRELATION_LIMIT,
    NOMINAL_SNR,
    IdentifiabilityLint,
    _rates,
    lint_expression,
    lint_model,
)
from spectrafit.fitting.types import Covariance, IdentifiabilityKind
from spectrafit.model.components import (
    AreaRatioTie,
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    OffsetTie,
    ParameterSpec,
    QuadraticBackground,
    RatioTie,
    SkewedGaussianPeak,
    Tie,
    apply_ties,
    parameter_specs,
    qualified,
)
from spectrafit.model.ir.text import parse
from spectrafit.model.ir.trace import Traced, trace
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_markdown
from spectrafit.synthetic.gate_cases import CASES, CaseName, Regime, case_request

SEEDS: Final = 200
"""Replicates per gate case in the rate test."""

_AXIS: Final = tuple(float(v) for v in np.linspace(0.0, 100.0, 201))


class _Ended(BaseModel):
    """One gate fit: what the lint said before it and how it ended.

    Attributes:
        case (CaseName): The gate case.
        checked (bool): Whether the lint could read the model.
        flagged (bool): Whether the lint predicted trouble.
        correlated (bool): Whether a parameter pair ended with a correlation above 0.9.
        at_bound (bool): Whether a parameter ended on a bound.
        measured (bool): Whether the engine states every correlation of the fit.
    """

    model_config = ConfigDict(frozen=True)

    case: CaseName
    checked: bool
    flagged: bool
    correlated: bool
    at_bound: bool
    measured: bool

    @property
    def ill(self) -> bool:
        """bool: Whether the fit ended as the lint is meant to foresee."""
        return self.correlated or self.at_bound

    @property
    def well(self) -> bool:
        """bool: Whether the fit is known to have ended without it; unknown is not well."""
        return self.measured and not self.ill


def _correlations(covariance: Covariance | None) -> np.ndarray:
    """Return the magnitude of every correlation the engine's covariance states.

    Args:
        covariance (Covariance | None): The covariance, None when the engine gave none.

    Returns:
        np.ndarray: ``|C_ij| / sqrt(C_ii C_jj)`` for each pair; NaN where it is not stated, and
            one NaN without a covariance.
    """
    if covariance is None:
        return np.array([math.nan])
    matrix = np.array([[math.nan if v is None else v for v in row] for row in covariance.matrix])
    with np.errstate(all="ignore"):
        sd = np.sqrt(np.diag(matrix))
        r = np.abs(matrix / np.outer(sd, sd))
    return np.where(np.isfinite(r), r, math.nan)[np.triu_indices(len(r), k=1)]


def _ended(
    case: CaseName,
    found: Sequence[IdentifiabilityWarning],
    correlations: np.ndarray,
    *,
    at_bound: bool,
) -> _Ended:
    """Set what the lint said beside how a fit ended.

    Args:
        case (CaseName): The gate case.
        found (Sequence[IdentifiabilityWarning]): The findings made before the fit.
        correlations (np.ndarray): The magnitudes of `_correlations`.
        at_bound (bool): Whether a parameter ended on a bound.

    Returns:
        _Ended: The fit; a finding that says only that nothing was checked predicts nothing.
    """
    kinds = {finding.kind for finding in found}
    return _Ended(
        case=case,
        checked="identifiability_not_checked" not in kinds,
        flagged=bool(kinds - {"identifiability_not_checked"}),
        correlated=bool(np.any(correlations > 0.9)),
        at_bound=at_bound,
        measured=not np.any(np.isnan(correlations)),
    )


def _gate_fit(job: tuple[CaseName, int]) -> _Ended:
    """Lint and fit one replicate of a gate case.

    Args:
        job (tuple[CaseName, int]): The case and the replicate.

    Returns:
        _Ended: The lint's answer and the end of the fit.
    """
    case, replicate = job
    request = case_request(case, replicate, "absolute")
    found = lint_model(request.model, request.data.x).findings
    outcome = default_engine().solve(request)
    return _ended(case, found, _correlations(outcome.covariance), at_bound=bool(outcome.at_bound))


def _share(fits: Sequence[_Ended]) -> float:
    """Return the share of fits the lint flagged.

    Args:
        fits (Sequence[_Ended]): The fits; at least one.

    Returns:
        float: Flagged fits over all.
    """
    assert fits
    return sum(fit.flagged for fit in fits) / len(fits)


def test_lint_recall_and_false_alarm_rate() -> None:
    """At least 80 % of the fits that end ill are flagged, at most 20 % of the well-conditioned.

    A well-conditioned gate case is a case of the ``bands`` regime most of whose fits end with
    every correlation at or below 0.9 and no parameter at a bound: 17 of the 39 ``bands`` cases
    end above 0.9 at every seed, so a flag on them is a hit, not a false alarm. The
    second figure takes every well-ended fit of every ``bands`` case, G3 with its mixed ends too.
    A fit whose correlations the engine does not state did not end well, and the lint must have
    read every model: a finding that says it did not is no prediction.
    """
    regimes: dict[CaseName, Regime] = {case.name: case.regime for case in CASES}
    jobs = [(name, replicate) for name in regimes for replicate in range(SEEDS)]
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        fits = list(pool.map(_gate_fit, jobs, chunksize=SEEDS // 2))
    assert len(fits) == SEEDS * len(CASES)
    assert all(fit.checked for fit in fits)

    assert _share([fit for fit in fits if fit.correlated]) >= 0.8
    assert _share([fit for fit in fits if fit.at_bound]) >= 0.8
    assert _share([fit for fit in fits if fit.ill]) >= 0.8

    by_case = {name: [fit for fit in fits if fit.case == name] for name in regimes}
    well = [
        name
        for name, ended in by_case.items()
        if regimes[name] == "bands" and 2 * sum(fit.well for fit in ended) > SEEDS
    ]
    assert len(well) >= 20
    assert _share([fit for name in well for fit in by_case[name]]) <= 0.2
    assert _share([fit for fit in fits if regimes[fit.case] == "bands" and fit.well]) <= 0.2


def test_the_rate_counts_only_predictions_and_measured_ends() -> None:
    def warning(kind: IdentifiabilityKind) -> IdentifiabilityWarning:
        return IdentifiabilityWarning(kind=kind, parameters=("p",), message="r")

    low, high, unstated = np.array([0.9]), np.array([0.2, 0.91]), _correlations(None)
    unread = _ended("E1", [warning("identifiability_not_checked")], low, at_bound=False)
    assert (unread.checked, unread.flagged, unread.ill, unread.well) == (False, False, False, True)
    for kind in ("likely_undetermined", "likely_correlated", "likely_at_bound"):
        assert _ended("E1", [warning(kind)], low, at_bound=False).flagged
    silent = _ended("E1", [], high, at_bound=False)
    assert (silent.checked, silent.flagged, silent.ill, silent.well) == (True, False, True, False)
    for correlations in (unstated, np.array([0.2, math.nan])):
        unknown = _ended("E1", [], correlations, at_bound=False)
        assert (unknown.ill, unknown.well) == (False, False)
        assert _ended("E1", [], correlations, at_bound=True).ill


def _gaussian(cid: str, center: float, *, amplitude: float = 10.0) -> GaussianPeak:
    """Build a free Gaussian of width 4 whose amplitude and width are bounded below.

    Args:
        cid (str): Component id.
        center (float): Start of the centre.
        amplitude (float): Start of the amplitude.

    Returns:
        GaussianPeak: The peak.
    """
    return GaussianPeak(
        id=cid,
        amplitude=ParameterSpec(value=amplitude, min=0.0),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=4.0, min=0.1),
    )


def _constant(
    cid: str, value: float = 1.0, *, low: float | None = None, high: float | None = None
) -> ConstantBackground:
    """Build a constant background with a free level.

    Args:
        cid (str): Component id.
        value (float): Start of the level.
        low (float | None): Lower bound.
        high (float | None): Upper bound.

    Returns:
        ConstantBackground: The background.
    """
    return ConstantBackground(id=cid, c=ParameterSpec(value=value, min=low, max=high))


_FAR = _gaussian("far", 500.0)
_LEFT, _RIGHT = _gaussian("left", 48.0), _gaussian("right", 49.0)
_LOW = GaussianPeak(
    id="low",
    amplitude=ParameterSpec(value=10.0),
    center=ParameterSpec(value=20.0),
    sigma=ParameterSpec(value=4.0, min=3.999),
)


def _three_troubles() -> FitModel:
    """Build a model with one trouble of each kind.

    Returns:
        FitModel: A peak off the axis, two peaks a quarter of a width apart whose amplitudes
            are free to fall to 0, and a peak whose width starts 0.001 above its bound.
    """
    return FitModel(components=(_FAR, _LEFT, _RIGHT, _LOW))


def _findings(result: FitResult) -> tuple[IdentifiabilityWarning, ...]:
    """Return the lint's findings among the warnings of a result.

    Args:
        result (FitResult): The fit.

    Returns:
        tuple[IdentifiabilityWarning, ...]: The findings, in order.
    """
    return tuple(w for w in result.warnings if isinstance(w, IdentifiabilityWarning))


def _data(*, seed: int, masked: tuple[int, ...] = (), weighted: bool = True) -> FitData:
    """Draw data for the model of `_three_troubles`.

    Args:
        seed (int): Seed of the noise; another seed is other data on the same axis.
        masked (tuple[int, ...]): The masked points.
        weighted (bool): Whether the data carry a sigma.

    Returns:
        FitData: The spectrum.
    """
    x = np.array(_AXIS)
    clean = 20.0 * np.exp(-((x - 48.5) ** 2) / 32.0) + 10.0 * np.exp(-((x - 20.0) ** 2) / 32.0)
    y = clean + np.random.default_rng(seed).normal(0.0, 0.1, x.size)
    sigma = (0.1,) * x.size if weighted else None
    return FitData(
        x=_AXIS, y=tuple(y), sigma=sigma, masked=masked, axis_unit="eV", value_unit="counts"
    )


class _SpyEngine:
    """The default engine, which writes down when it solves."""

    def __init__(self, calls: list[str]) -> None:
        """Keep the log the calls go to.

        Args:
            calls (list[str]): The log.
        """
        self._engine = default_engine()
        self._calls = calls

    @property
    def info(self) -> EngineInfo:
        """EngineInfo: Name and version of the default engine."""
        return self._engine.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the model with the default engine.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): The parameter values.

        Returns:
            Vector: The model at the points.
        """
        return self._engine.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Solve with the default engine and note it.

        Args:
            request (FitRequest): The request.

        Returns:
            EngineOutcome: The outcome.
        """
        self._calls.append("solve")
        return self._engine.solve(request)


def test_findings_are_warnings_in_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    seen: list[tuple[FitModel, tuple[float, ...]]] = []

    def spied(model: FitModel, axis: Sequence[float]) -> IdentifiabilityLint:
        calls.append("lint")
        seen.append((model, tuple(axis)))
        return lint_model(model, axis)

    monkeypatch.setattr(run_module, "lint_model", spied)
    model = _three_troubles()
    result = fit_spectrum(
        FitRequest(model=model, data=_data(seed=1, masked=(0, 7))), engine=_SpyEngine(calls)
    )

    # Before the solver, from the model with its bounds and the points the fit uses.
    assert calls[:2] == ["lint", "solve"]
    assert calls.count("lint") == 1
    assert seen == [(model, tuple(x for i, x in enumerate(_AXIS) if i not in {0, 7}))]

    # Other values, no sigma and other solver settings: the same findings.
    found = _findings(result)
    for data, settings in (
        (_data(seed=2, masked=(0, 7)), TrfSettings()),
        (_data(seed=1, masked=(0, 7), weighted=False), TrfSettings()),
        (_data(seed=1, masked=(0, 7)), LmSettings(iteration_limit=3)),
    ):
        other = fit_spectrum(FitRequest(model=model, data=data, settings=settings))
        assert _findings(other) == found

    # Typed warnings that name the parameters and the reason, and a fit that ran.
    pair = tuple(
        sorted(qualified(c, n) for c in (_LEFT, _RIGHT) for n in ("amplitude", "center", "sigma"))
    )
    named = [(w.kind, w.parameters) for w in found]
    predicted = [(w.kind, w.parameters) for w in lint_model(*seen[0]).findings]
    assert ("likely_correlated", pair) in predicted  # a finding, but no warning of the fit
    assert named == [entry for entry in predicted if entry[0] != "likely_correlated"]
    assert [entry for entry in named if entry[0] == "likely_undetermined"] == [
        ("likely_undetermined", (qualified(_FAR, n),)) for n in ("amplitude", "center", "sigma")
    ]
    assert ("likely_at_bound", (qualified(_LOW, "sigma"),)) in named
    assert ("likely_at_bound", (qualified(_LEFT, "amplitude"),)) in named
    assert {kind for kind, _ in named} == {
        "likely_undetermined",
        "likely_at_bound",
    }
    for finding in found:
        assert all(name in finding.message for name in finding.parameters)
    reasons = {
        "likely_undetermined": "no effect on the model",
        "likely_at_bound": "standard errors of its lower bound",
    }
    assert all(reasons[finding.kind] in finding.message for finding in found)
    assert result.outcome.n_iterations > 0

    # In the warnings of the result, after the engine's, in its JSON and in the fit report.
    assert result.warnings[-len(found) :] == found
    assert FitResult.model_validate_json(result.model_dump_json()).warnings == result.warnings
    report = build_report(result, title="lint")
    shown = [(w.kind, w.message) for w in report.warnings]
    assert [entry for entry in shown if entry[0].startswith("likely_")] == [
        (w.kind, w.message) for w in found
    ]
    assert {w["kind"] for w in json.loads(report.model_dump_json())["warnings"]} >= {*reasons}
    rows = re.sub(r"\\(.)", r"\1", render_markdown(report)).splitlines()
    assert [row for row in rows if row.startswith("| likely_")] == [
        f"| {w.kind} | {w.message} |" for w in found
    ]


def _tied_constants() -> FitModel:
    """Build a line whose level is three tied constants that cancel but for one.

    Returns:
        FitModel: ``a + 2**55 a - 2**55 a + d.slope x`` with ``a`` and ``d.slope`` free.
    """
    large = 2.0**55
    first = _constant("a")
    up, down = (
        ConstantBackground(id=cid, c=ParameterSpec(value=value, vary=False))
        for cid, value in (("b", large), ("c", -large))
    )
    line = LinearBackground(
        id="d", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0, vary=False)
    )
    return FitModel(
        components=(first, up, down, line),
        ties=(
            RatioTie(target=up.ref.c, source=first.ref.c, factor=large),
            RatioTie(target=down.ref.c, source=first.ref.c, factor=-large),
        ),
    )


def test_formatting_does_not_change_the_findings() -> None:
    model = _three_troubles()
    found = lint_model(model, _AXIS)
    kinds = {finding.kind for finding in found.findings}
    assert kinds == {"likely_undetermined", "likely_correlated", "likely_at_bound"}

    # The fit model: components in another order, JSON with other white space and numbers.
    models = [
        FitModel(components=model.components[::-1]),
        FitModel(components=(*model.components[2:], *model.components[:2])),
        FitModel.model_validate_json(json.dumps(model.model_dump(mode="json"), indent=3)),
        FitModel.model_validate_json(model.model_dump_json().replace("10.0", "1e1")),
    ]
    assert [lint_model(other, _AXIS) for other in models] == [found] * len(models)

    # Ties add up derivatives, here to 1 + 2**55 - 2**55: 1 in every order of the components.
    tied = _tied_constants()
    (finding,) = lint_model(tied, (9.0, 10.0)).findings
    free = tuple(name for name, spec in parameter_specs(tied) if spec.vary)
    assert (finding.kind, finding.parameters) == ("likely_correlated", free)
    for components in itertools.permutations(tied.components):
        for ties in (tied.ties, tied.ties[::-1]):
            other = FitModel(components=components, ties=ties)
            assert lint_model(other, (9.0, 10.0)) == lint_model(tied, (9.0, 10.0))

    # The text door: order, white space, parentheses and line breaks.
    kinds_of = {component.id: component.kind for component in model.components}
    specs = dict(parameter_specs(model))
    texts = (
        "far + left + right + low",
        "low+right+left+far",
        "  ( right   + (left) )\n + ((low) + far)  ",
        "far + (left + (right + low)) + 0",
    )
    for text in texts:
        root = parse(text, axes=("x",), components=kinds_of)
        assert lint_expression(root, specs, _AXIS) == found

    # The Python door.
    def written(x: Traced, low: Traced, left: Traced, far: Traced, right: Traced) -> Traced:
        assert x.node
        return low + (left + far) + right

    traced = trace(written, axes=("x",), components=kinds_of)
    assert lint_expression(traced, specs, _AXIS) == found

    # Where a sum is written matters to floating point: added up as written, the second text
    # loses the small peak in the large constant. The canonical form is what is linted.
    small = _gaussian("g", 50.0, amplitude=0.4).model_copy(
        update={"sigma": ParameterSpec(value=4.0, min=3.999)}
    )
    small_specs = dict(parameter_specs(FitModel(components=(small,))))
    plain, spread = (
        lint_expression(parse(text, axes=("x",), components={"g": "gaussian"}), small_specs, _AXIS)
        for text in ("g + (1e16 - 1e16)", "(g + 1e16) - 1e16")
    )
    assert [w.kind for w in plain.findings] == ["likely_at_bound"]
    assert spread == plain

    # A difference in meaning is another hash.
    other = FitModel(components=model.components[1:])
    assert lint_model(other, _AXIS).model_hash != found.model_hash


_LINE = LinearBackground(
    id="bg", slope=ParameterSpec(value=0.5), intercept=ParameterSpec(value=2.0)
)
_SLOPE, _INTERCEPT = qualified(_LINE, "slope"), qualified(_LINE, "intercept")


def _line_axis(correlation: float) -> tuple[float, float]:
    """Return two points at which a line's slope and intercept have a given correlation.

    Args:
        correlation (float): The magnitude ``mean / rms``, in (0, 1).

    Returns:
        tuple[float, float]: Points of mean 1.
    """
    half = math.sqrt(1.0 / correlation**2 - 1.0)
    return 1.0 - half, 1.0 + half


@pytest.mark.parametrize(
    ("correlation", "flagged"), [(0.8, False), (0.8999, False), (0.9001, True), (0.99, True)]
)
def test_a_pair_is_named_above_a_correlation_of_0_9(correlation: float, *, flagged: bool) -> None:
    found = lint_model(FitModel(components=(_LINE,)), _line_axis(correlation)).findings
    assert [(w.kind, w.parameters) for w in found] == (
        [("likely_correlated", (_INTERCEPT, _SLOPE))] if flagged else []
    )
    if flagged:
        assert f"r = {-correlation:.3f}" in found[0].message


@given(
    st.lists(st.integers(-1000, 1000), min_size=3, max_size=30, unique=True),
    st.floats(1e-3, 1e3),
)
def test_a_line_is_flagged_exactly_when_its_closed_form_correlation_is_above_the_limit(
    points: list[int], scale: float
) -> None:
    x = np.array(points) * scale
    r = abs(float(np.mean(x))) / float(np.sqrt(np.mean(x**2)))
    assume(abs(r - CORRELATION_LIMIT) > 1e-6)
    found = lint_model(FitModel(components=(_LINE,)), tuple(x)).findings
    assert bool(found) == (r > CORRELATION_LIMIT)


@given(st.floats(10.0, 90.0), st.floats(-40.0, 40.0), st.floats(1.0, 20.0), st.integers(-5, 30))
def test_the_findings_ignore_the_unit_of_the_values(
    center: float, distance: float, height: float, power: int
) -> None:
    """Counts in another unit scale every amplitude alike; a power of two scales exactly."""

    def named(unit: float) -> list[tuple[str, tuple[str, ...]]]:
        components = (
            _gaussian("a", center, amplitude=height * unit),
            _gaussian("b", center + distance, amplitude=5.0 * unit),
            _constant("c", unit),
        )
        found = lint_model(FitModel(components=components), _AXIS).findings
        return [(w.kind, w.parameters) for w in found]

    assert named(math.ldexp(1.0, power)) == named(1.0)


def test_the_stated_correlation_is_the_one_of_the_written_out_gaussian_derivatives() -> None:
    x = np.array(_AXIS)
    columns = []
    for height, center in ((10.0, 46.0), (6.0, 52.0)):
        bell = np.exp(-((x - center) ** 2) / 32.0)
        columns += [
            bell,
            height * bell * (x - center) / 16.0,
            height * bell * (x - center) ** 2 / 64.0,
        ]
    inverse = np.linalg.inv(np.column_stack(columns).T @ np.column_stack(columns))
    sd = np.sqrt(np.diag(inverse))
    r = inverse / np.outer(sd, sd) - np.eye(6)
    strongest = float(np.abs(r).max())
    assert strongest > CORRELATION_LIMIT
    peaks = (_gaussian("a", 46.0), _gaussian("b", 52.0, amplitude=6.0))
    names = [name for name, _ in parameter_specs(FitModel(components=peaks))]
    found = lint_model(FitModel(components=peaks), _AXIS).findings
    (finding,) = (w for w in found if w.kind == "likely_correlated")
    first, second = (names.index(finding.message.split()[k]) for k in (0, 2))
    assert abs(r[first, second]) == pytest.approx(strongest, rel=1e-6)
    assert f"(r = {r[first, second]:.3f} at the start values" in finding.message


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize(("errors", "flagged"), [(0.0, True), (1.99, True), (2.01, False)])
def test_a_bound_is_near_within_two_standard_errors(
    side: str, errors: float, *, flagged: bool
) -> None:
    level, points = 8.0, 25
    gap = errors * (level / NOMINAL_SNR) / math.sqrt(points)
    background = (
        _constant("c", level, low=level - gap, high=1e6)
        if side == "lower"
        else _constant("c", level, low=-1e6, high=level + gap)
    )
    found = lint_model(FitModel(components=(background,)), _AXIS[:points]).findings
    assert [(w.kind, w.parameters) for w in found] == (
        [("likely_at_bound", (qualified(background, "c"),))] if flagged else []
    )
    if flagged:
        assert f"within {BOUND_REACH:g} standard errors of its {side} bound" in found[0].message


def _named(*components: ComponentModel, axis: Sequence[float] = _AXIS) -> list[tuple[str, ...]]:
    """Lint components and return the parameters of each undetermined group.

    Args:
        *components (ComponentModel): The components.
        axis (Sequence[float]): The points.

    Returns:
        list[tuple[str, ...]]: The groups.
    """
    found = lint_model(FitModel(components=components), axis).findings
    return [w.parameters for w in found if w.kind == "likely_undetermined"]


def test_parameters_that_share_a_direction_are_one_undetermined_group() -> None:
    first, second = _constant("c1"), _constant("c2", 3.0)
    levels = (qualified(first, "c"), qualified(second, "c"))
    centred = tuple(v - 50.0 for v in _AXIS)
    assert _named(first, second) == [levels]
    assert _named(first, second, _LINE, axis=centred) == [(_INTERCEPT, *levels)]

    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=0.5),
        center=ParameterSpec(value=1.0),
        offset=ParameterSpec(value=3.0),
    )
    shared = tuple(
        sorted((_INTERCEPT, _SLOPE, qualified(bowl, "center"), qualified(bowl, "offset")))
    )
    assert _named(bowl, _LINE, axis=centred) == [shared]
    assert _named(bowl, axis=centred) == []


def test_fewer_points_than_parameters_leave_them_undetermined() -> None:
    assert _named(_LINE, axis=(1.0, 2.0)) == []
    assert _named(_LINE, axis=(1.0,)) == [(_INTERCEPT, _SLOPE)]


def test_a_masked_peak_is_undetermined() -> None:
    masked = tuple(i for i, x in enumerate(_AXIS) if x > 50.0)
    x = np.array(_AXIS)
    y = 1.0 + 10.0 * np.exp(-((x - 90.0) ** 2) / 32.0)
    data = FitData(x=_AXIS, y=tuple(y), masked=masked, axis_unit="1", value_unit="1")
    peak = _gaussian("g", 90.0)
    request = FitRequest(model=FitModel(components=(_constant("c"), peak)), data=data)
    assert _findings(fit_spectrum(request)) == lint_model(request.model, _AXIS[:101]).findings
    assert (qualified(peak, "amplitude"),) in _named(_constant("c"), peak, axis=_AXIS[:101])
    assert _named(_constant("c"), peak) == []


def test_a_tie_is_followed() -> None:
    """Two peaks at one place: free they cannot be told apart, tied they are one peak."""
    first, second = _gaussian("a", 50.0), _gaussian("b", 50.0)
    assert _named(first, second)
    fixed = {
        name: spec.model_copy(update={"vary": False, "min": None})
        for name, spec in (("amplitude", second.amplitude), ("center", second.center))
    }
    tied = second.model_copy(
        update={**fixed, "sigma": second.sigma.model_copy(update={"vary": False})}
    )
    ties = (
        RatioTie(target=tied.ref.amplitude, source=first.ref.amplitude, factor=1.0),
        OffsetTie(target=tied.ref.center, source=first.ref.center, delta=0.0),
        OffsetTie(target=tied.ref.sigma, source=first.ref.sigma, delta=0.0),
    )
    assert lint_model(FitModel(components=(first, tied), ties=ties), _AXIS).findings == ()

    # A peak off the axis whose tie moves a peak on it is seen through the tie only.
    far = GaussianPeak(
        id="far",
        amplitude=ParameterSpec(value=1.0, vary=False),
        center=ParameterSpec(value=500.0),
        sigma=ParameterSpec(value=4.0, vary=False),
    )
    here = GaussianPeak(
        id="here",
        amplitude=ParameterSpec(value=1.0, vary=False),
        center=ParameterSpec(value=50.0, vary=False),
        sigma=ParameterSpec(value=4.0, vary=False),
    )
    tie = OffsetTie(target=here.ref.center, source=far.ref.center, delta=-450.0)
    assert _named(far, here) == [(qualified(far, "center"),)]
    assert lint_model(FitModel(components=(far, here), ties=(tie,)), _AXIS).findings == ()


def test_a_fixed_parameter_is_never_named() -> None:
    fixed = LinearBackground(
        id="bg", slope=ParameterSpec(value=0.5, vary=False), intercept=ParameterSpec(value=2.0)
    )
    assert lint_model(FitModel(components=(fixed,)), _line_axis(0.99)).findings == ()
    held = ConstantBackground(id="c", c=ParameterSpec(value=0.0, min=0.0, vary=False))
    lint = lint_model(FitModel(components=(held,)), _AXIS)
    assert lint.findings == ()
    assert lint.model_hash is not None


def test_a_model_the_lint_cannot_read_is_fitted_and_says_so() -> None:
    """A component id that sf-ir reserves, and a start at which the model is not finite."""
    x = np.array(_AXIS)
    data = FitData(
        x=_AXIS,
        y=tuple(1.0 + 10.0 * np.exp(-((x - 50.0) ** 2) / 32.0)),
        axis_unit="1",
        value_unit="1",
    )
    reserved = _gaussian("exp", 50.0)
    model = FitModel(components=(reserved, _constant("c")))
    result = fit_spectrum(FitRequest(model=model, data=data))
    (finding,) = _findings(result)
    assert finding.kind == "identifiability_not_checked"
    assert finding.parameters == tuple(sorted(name for name, _ in parameter_specs(model)))
    assert "'exp' is a reserved" in finding.message or "reserved name" in finding.message
    assert result.outcome.success
    assert lint_model(model, _AXIS).model_hash is None

    flat = SkewedGaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=50.0),
        sigma=ParameterSpec(value=0.0),
        gamma=ParameterSpec(value=0.0),
    )
    (finding,) = lint_model(FitModel(components=(flat,)), _AXIS).findings
    assert finding.kind == "identifiability_not_checked"
    assert "not finite" in finding.message


def test_arithmetic_that_fails_is_a_finding_not_an_error() -> None:
    """An area tie that divides by a width of 0, a curve that overflows, and no point at all."""
    first = _gaussian("a", 50.0)
    second = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=1.0, vary=False),
        center=ParameterSpec(value=60.0),
        sigma=ParameterSpec(value=0.0, vary=False),
    )
    tie = AreaRatioTie(target_component="b", source_component="a", factor=0.5)
    huge = QuadraticBackground(
        id="q",
        amplitude=ParameterSpec(value=1e306),
        center=ParameterSpec(value=0.0),
        offset=ParameterSpec(value=0.0),
    )
    for model, axis in (
        (FitModel(components=(first, second), ties=(tie,)), _AXIS),
        (FitModel(components=(huge,)), _AXIS),
        (FitModel(components=(first,)), ()),
    ):
        (finding,) = lint_model(model, axis).findings
        assert finding.kind == "identifiability_not_checked"


def test_an_expression_without_a_component_is_linted_too() -> None:
    """The algebra above the kernels counts: ``a * exp(b)`` fixes only a product."""

    def product(x: Traced, s: Traced) -> Traced:
        return s.a * exp(s.b) + s.m * x

    names = ("s.a", "s.b", "s.m")  # an expression's own names, no component's parameters
    root = trace(product, axes=("x",), parameters=names)
    specs = {name: ParameterSpec(value=1.0) for name in names}
    centred = tuple(v - 50.0 for v in _AXIS)
    assert [w.parameters for w in lint_expression(root, specs, centred).findings] == [names[:2]]


def test_a_finding_does_not_judge_a_batch_row() -> None:
    """A prediction made before the fit turns no row of a batch from ok into a warning."""
    noise = 0.01
    y = 8.005 + np.random.default_rng(1).normal(0.0, noise, len(_AXIS))
    data = FitData(
        x=_AXIS, y=tuple(y), sigma=(noise,) * len(_AXIS), axis_unit="eV", value_unit="counts"
    )
    level = _constant("c", 8.0, low=7.995, high=1e6)
    result = fit_spectrum(FitRequest(model=FitModel(components=(level,)), data=data))
    assert _findings(result) == result.warnings
    assert [w.kind for w in result.warnings] == ["likely_at_bound"]
    assert _verdict(result) == ("ok", None)


def test_a_finding_names_its_parameters_sorted_and_once() -> None:
    for names in ((_SLOPE, _INTERCEPT), (_SLOPE, _SLOPE), ()):
        with pytest.raises(ValidationError):
            IdentifiabilityWarning(kind="likely_correlated", parameters=names, message="r")


def _all(
    *components: ComponentModel, axis: Sequence[float], ties: tuple[Tie, ...] = ()
) -> list[tuple[str, tuple[str, ...]]]:
    """Lint components and return the kind and the parameters of every finding.

    Args:
        *components (ComponentModel): The components.
        axis (Sequence[float]): The points.
        ties (tuple[Tie, ...]): The ties.

    Returns:
        list[tuple[str, tuple[str, ...]]]: The findings, in order.
    """
    found = lint_model(FitModel(components=components, ties=ties), axis).findings
    return [(w.kind, w.parameters) for w in found]


def _slope_only(slope: float, level: float) -> LinearBackground:
    """Build a line whose level is fixed.

    Args:
        slope (float): Start of the slope.
        level (float): The fixed intercept.

    Returns:
        LinearBackground: The line.
    """
    return LinearBackground(
        id="l",
        slope=ParameterSpec(value=slope),
        intercept=ParameterSpec(value=level, vary=False),
    )


def test_a_standard_error_beyond_the_floats_does_not_stop_the_fit() -> None:
    x = (1e-310, 2e-310, 3e-310)
    line = _slope_only(0.0, 0.0)
    model = FitModel(components=(line,))
    data = FitData(x=x, y=(0.0,) * 3, sigma=(1.0,) * 3, axis_unit="1", value_unit="1")
    (finding,) = _findings(fit_spectrum(FitRequest(model=model, data=data)))
    assert finding.kind == "identifiability_not_checked"
    assert finding.parameters == (qualified(line, "slope"),)
    assert "standard error" in finding.message


@pytest.mark.parametrize(
    ("value", "low", "high", "side"),
    [
        (0.0, 0.0, None, "lower"),
        (0.0, None, 0.0, "upper"),
        (0.0, -5e-324, 1.0, None),
        (0.0, None, None, None),
        (3.0, 3.0, None, "lower"),
    ],
)
def test_a_start_on_a_bound_is_named_also_when_the_model_is_zero(
    value: float, low: float | None, high: float | None, side: str | None
) -> None:
    model = FitModel(components=(_constant("c", value, low=low, high=high),))
    found = lint_model(model, (0.0, 1.0)).findings
    assert [w.kind for w in found] == ([] if side is None else ["likely_at_bound"])
    assert all(f"its {side} bound {value:g} " in w.message for w in found)


def test_a_small_parameter_is_named_with_the_one_it_is_confounded_with() -> None:
    small = _constant("a")
    for size in (1.0, 1e7, 1e9, 1e15):
        large = _constant("b", size)
        pair = (qualified(small, "c"), qualified(large, "c"))
        assert _all(small, large, axis=(0.0, 1.0)) == [("likely_undetermined", pair)]


@given(st.floats(-9.0, -0.1), st.sampled_from([-1.0, 1.0]))
def test_every_parameter_of_a_null_direction_is_named(exponent: float, sign: float) -> None:
    """Two points, a parabola, its centre between them: the centre has a share of its own size."""
    bowl = QuadraticBackground(
        id="q",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=sign * 10.0**exponent),
        offset=ParameterSpec(value=1.0),
    )
    names = tuple(qualified(bowl, name) for name in ("amplitude", "center", "offset"))
    assert _all(bowl, axis=(-1.0, 1.0)) == [("likely_undetermined", names)]


def test_a_determined_parameter_stays_out_of_a_direction_that_is_only_nearly_null() -> None:
    """``s.b`` leaves ``s.a`` by 5e-9 of a third shape and 1e-9 of the one ``s.m`` fixes."""

    def nearly(x: Traced, s: Traced) -> Traced:
        third = 3.0 * x * x - 2.0
        return s.a + s.b * (1.0 + 5e-9 * third + 1e-9 * x) + s.m * x

    names = ("s.a", "s.b", "s.m")  # an expression's own names, no component's parameters
    root = trace(nearly, axes=("x",), parameters=names)
    specs = {name: ParameterSpec(value=1.0) for name in names}
    found = lint_expression(root, specs, (-1.0, 0.0, 1.0)).findings
    assert [(w.kind, w.parameters) for w in found] == [("likely_undetermined", names[:2])]


@pytest.mark.parametrize(
    ("slope", "flagged"), [(0.0, False), (0.99e-8, True), (1.02e-8, False), (1e-12, True)]
)
@pytest.mark.parametrize("unit", [2.0**-40, 1.0, 2.0**40], ids=["2^-40", "1", "2^40"])
def test_no_effect_is_a_share_of_the_model_in_any_unit_of_the_axis(
    slope: float, unit: float, *, flagged: bool
) -> None:
    """The limit is 1e-8 of the model; a slope of exactly 0 has no size to compare."""
    line = _slope_only(slope / unit, 1.0)
    expected = [("likely_undetermined", (qualified(line, "slope"),))] if flagged else []
    assert _all(line, axis=(-unit, unit)) == expected


def test_a_large_offset_of_a_tie_does_not_hide_its_derivative() -> None:
    """``a + (a + 2**40) - 2**40`` is ``2 a``: one standard error is 0.005, not 0.01."""
    offset = 2.0**40
    held = ConstantBackground(id="c", c=ParameterSpec(value=-offset, vary=False))
    tied = ConstantBackground(id="b", c=ParameterSpec(value=offset + 1.0, vary=False))
    for high, near in ((1.0101, False), (1.0099, True)):
        first = _constant("a", high=high)
        expected = [("likely_at_bound", (qualified(first, "c"),))] if near else []
        tie = OffsetTie(target=tied.ref.c, source=first.ref.c, delta=offset)
        assert _all(first, tied, held, axis=(0.0, 1.0, 2.0, 3.0), ties=(tie,)) == expected


@given(st.floats(0.5, 5.0), st.floats(0.5, 5.0), st.floats(0.5, 5.0), st.floats(0.1, 3.0))
def test_the_derivative_of_a_chain_of_ties_is_that_of_the_tied_values(
    amplitude: float, width: float, other_width: float, factor: float
) -> None:
    """An area tie that reads a free amplitude, a free width and a width tied to a free one."""
    first, second, third = _gaussian("a", 40.0), _gaussian("b", 60.0), _gaussian("w", 80.0)
    first = first.model_copy(
        update={
            "amplitude": ParameterSpec(value=amplitude),
            "sigma": ParameterSpec(value=width),
        }
    )
    third = third.model_copy(update={"sigma": ParameterSpec(value=other_width)})
    held = ParameterSpec(value=1.0, vary=False)
    second = second.model_copy(update={"amplitude": held, "sigma": held})
    model = FitModel(
        components=(first, second, third),
        ties=(
            AreaRatioTie(target_component="b", source_component="a", factor=factor),
            RatioTie(target=second.ref.sigma, source=third.ref.sigma, factor=2.0),
        ),
    )
    start = apply_ties(model, {name: spec.value for name, spec in parameter_specs(model)})
    for name in (
        qualified(first, "amplitude"),
        qualified(first, "sigma"),
        qualified(third, "sigma"),
        qualified(second, "center"),
    ):
        step = 1e-5 * start[name]
        up, down = (apply_ties(model, {**start, name: start[name] + d}) for d in (step, -step))
        expected = {k: (up[k] - down[k]) / (2.0 * step) for k in start if up[k] != down[k]}
        assert _rates(model, start, name) == pytest.approx(expected, rel=1e-8)
