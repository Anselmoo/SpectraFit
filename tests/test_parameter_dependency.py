r"""How strongly each parameter of a fit depends on the others, against other ways to the number.

The dependency of a parameter is the square of its multiple correlation with the others,
:math:`1 - 1 / (C_{ii} (C^{-1})_{ii})`. It is checked by hand for two parameters, where it is the
square of their correlation; against exact rational arithmetic for any correlation matrix; and for
a real fit against a regression of each column of the weighted derivative matrix, written out for
the Gaussian, on the other columns. What is compared is the free share, 1 less the dependency:
near 1 it holds the digits. The doors show the number beside the error, the stored forms never.
"""

import json
import math
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import assume, given
from hypothesis import strategies as st

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    BatchItem,
    FitData,
    FitRequest,
    FitResult,
    Vector,
    fit_spectrum,
    run_batch,
)
from spectrafit.fitting._shard import Shard, run_shard, work_item
from spectrafit.fitting.dependency import (
    ERROR_LIMIT,
    dependency_text,
    free_shares,
    parameter_dependencies,
    shown_dependency,
)
from spectrafit.fitting.difference_steps import truncation_errors
from spectrafit.fitting.joint import fit_joint, name_in_spectrum
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.types import (
    ActiveBound,
    ColumnStatus,
    DifferenceKind,
    DifferenceRule,
    JointFitResult,
    JointInput,
    JointRequest,
    ParameterDependency,
    ParameterSigma,
    ParameterSigmas,
    StationarityCheck,
    TrfSettings,
)
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    RatioTie,
    TaucEdge,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project.identities import new_run_id
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.project.uncertainty import Covariance, NoCovariance, NoSigma
from spectrafit.steps.paths import PathPolicy

EPS: Final = float(np.finfo(np.float64).eps)
CENTRES: Final = (-1.5, 0.0, 1.5)
NOISE: Final = 1e-3
AXIS: Final = np.linspace(-8.0, 8.0, 81)


def _model(centres: tuple[float, ...] = CENTRES, *, height: float = 1.0) -> FitModel:
    return FitModel(
        components=tuple(
            GaussianPeak(
                id=f"p{place}",
                amplitude=ParameterSpec(value=1.05 * height),
                center=ParameterSpec(value=centre * 1.05),
                sigma=ParameterSpec(value=1.05, min=0.05),
            )
            for place, centre in enumerate(centres)
        )
    )


def _data(
    centres: tuple[float, ...] = CENTRES, *, sigma: float = NOISE, height: float = 1.0
) -> FitData:
    clean = sum(np.exp(-0.5 * (AXIS - centre) ** 2) for centre in centres)
    y = height * (clean + np.random.default_rng(1).normal(0.0, NOISE, AXIS.size))
    return FitData(
        x=tuple(AXIS.tolist()),
        y=tuple(y.tolist()),
        sigma=(sigma,) * AXIS.size,
        axis_unit="eV",
        value_unit="counts",
    )


def _signal(seed: int = 1) -> RawSignal:
    clean = sum(np.exp(-0.5 * (AXIS - centre) ** 2) for centre in CENTRES)
    return RawSignal(
        axis=AXIS,
        values=clean + np.random.default_rng(seed).normal(0.0, NOISE, AXIS.size),
        sigma=np.full(AXIS.size, NOISE),
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path=f"run{seed}.csv", sha256="sha256:" + f"{seed}" * 64),
    )


def _of(result: FitResult) -> dict[str, ParameterDependency]:
    found = parameter_dependencies(result)
    assert [entry.name for entry in found] == [p.name for p in result.outcome.parameters]
    return {entry.name: entry for entry in found}


def _with_own_errors[F: (FitResult, JointFitResult)](
    fit: F, only: frozenset[str] | None = None
) -> F:
    """Return a fit that shows its own errors, or shows them for some parameters only."""
    entries = tuple(
        ParameterSigma(name=p.name, sigma=p.sigma)
        if only is None or p.name in only
        else fit.sigmas.of(p.name)
        for p in fit.uncertainty.parameters
    )
    return fit.model_copy(update={"sigmas": ParameterSigmas(factor=None, parameters=entries)})


@pytest.fixture(scope="module")
def three() -> FitResult:
    return fit_spectrum(FitRequest(model=_model(), data=_data()))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectSession:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    init_project(tmp_path)
    return open_project(tmp_path, policy=PathPolicy.STRICT)


def _exact_free_shares(matrix: Vector) -> list[Fraction]:
    """Invert a matrix of floats without rounding, by Gauss-Jordan elimination.

    Args:
        matrix (Vector): Square, symmetric and positive definite.

    Returns:
        list[Fraction]: ``1 / (M_ii (M^-1)_ii)`` of each row, exact.
    """
    size = len(matrix)
    rows = [
        [Fraction(float(v)) for v in matrix[i]] + [Fraction(int(i == j)) for j in range(size)]
        for i in range(size)
    ]
    for i in range(size):
        pivot = rows[i][i]
        rows[i] = [v / pivot for v in rows[i]]
        for j in range(size):
            if j != i:
                factor = rows[j][i]
                rows[j] = [a - factor * b for a, b in zip(rows[j], rows[i], strict=True)]
    return [1 / (Fraction(float(matrix[i][i])) * rows[i][size + i]) for i in range(size)]


def _regressed_free_shares(columns: Vector) -> list[float]:
    """Regress every column on the others and return the part of it they do not explain.

    Args:
        columns (Vector): The derivative matrix, points by parameters.

    Returns:
        list[float]: The residual sum of squares over the sum of squares, per column.
    """
    shares: list[float] = []
    for i in range(columns.shape[1]):
        others = np.delete(columns, i, axis=1)
        others /= np.linalg.norm(others, axis=0)
        own = columns[:, i] / np.linalg.norm(columns[:, i])
        rest = own - others @ np.linalg.lstsq(others, own, rcond=None)[0]
        shares.append(float(rest @ rest))
    return shares


def _derivatives(result: FitResult) -> Vector:
    """Write out the derivatives of Gaussian peaks at the end of a fit, over sigma.

    Args:
        result (FitResult): A fit of Gaussians, each with amplitude, centre and width in order.

    Returns:
        Vector: Points by parameters.
    """
    data = result.request.data
    x, sigma = np.array(data.x), np.array(data.sigma)
    values = [p.value for p in result.outcome.parameters]
    columns: list[Vector] = []
    for k in range(0, len(values), 3):
        height, centre, width = values[k : k + 3]
        t = (x - centre) / width
        bell = np.exp(-0.5 * t**2)
        columns += [bell, height * bell * t / width, height * bell * t**2 / width]
    return np.column_stack(columns) / sigma[:, None]


@given(st.floats(-0.999, 0.999), st.floats(1e-6, 1e6), st.floats(1e-6, 1e6))
def test_for_two_parameters_it_is_the_square_of_their_correlation(
    r: float, first: float, second: float
) -> None:
    covariance = np.array([[first**2, r * first * second], [r * first * second, second**2]])
    shares = free_shares(covariance)
    assert shares is not None
    assert shares == pytest.approx([1.0 - r * r] * 2, rel=1e-10)


@given(st.integers(1, 6), st.integers(0, 2**32 - 1), st.floats(0.0, 7.0))
def test_a_number_that_is_shown_is_right_to_its_last_digit(
    size: int, seed: int, closeness: float
) -> None:
    """Exact arithmetic on the same floats; the closer the columns, the fewer digits are left."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(12, 1))
    columns = common + 10.0**-closeness * rng.normal(size=(12, size))
    covariance = np.linalg.inv(columns.T @ columns)
    covariance = (covariance + covariance.T) / 2.0
    assume(bool(np.all(np.linalg.eigvalsh(covariance) > 0.0)))
    shares = free_shares(covariance)
    if shares is None:
        assert closeness > 5.0  # never refused where the digits are there
        return
    spread = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(spread, spread)
    np.fill_diagonal(correlation, 1.0)
    for share, exact in zip(shares, _exact_free_shares(correlation), strict=True):
        assert abs(Fraction(float(share)) / exact - 1) <= Fraction(ERROR_LIMIT)
        assert 0.0 <= shown_dependency(float(share)) < 1.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_two_parameters_that_come_ever_closer_are_refused_and_never_read_one(sign: float) -> None:
    given_up = []
    for k in range(1, 54):
        r = sign * (1.0 - 2.0**-k)
        shares = free_shares(np.array([[1.0, r], [r, 1.0]]))
        given_up.append(shares is None)
        if shares is not None:
            assert shares == pytest.approx([(1.0 - abs(r)) * (1.0 + abs(r))] * 2, rel=ERROR_LIMIT)
            assert shown_dependency(float(shares[0])) < 1.0
    assert given_up == sorted(given_up)  # once refused, always refused
    assert (given_up[0], given_up[-1]) == (False, True)


@pytest.mark.parametrize(("side", "shown"), [(0.99, True), (1.01, False)])
def test_the_number_is_refused_where_half_a_percent_of_the_free_share_is_rounding(
    side: float, *, shown: bool
) -> None:
    """For a correlation r of two parameters the condition number is (1 + r) / (1 - r)."""
    condition = 0.005 / (2.0 * EPS)
    derivative = 2.0 * math.sqrt(2.0 * condition) * EPS ** (2.0 / 3.0)
    condition *= side * (1.0 - derivative / 0.005)
    r = (condition - 1.0) / (condition + 1.0)
    assert (free_shares(np.array([[1.0, r], [r, 1.0]])) is not None) is shown


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 1.0], [1.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
        [[1.0, math.nan], [math.nan, 1.0]],
        [[math.inf, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[1e-310, 0.0], [0.0, 1.0]],
        [[1.0, 0.5], [0.5 + 2e-3, 1.0]],
    ],
    ids=["singular", "not a covariance", "nan", "infinite", "zero", "subnormal", "asymmetric"],
)
def test_a_matrix_without_an_inverse_gives_no_number(matrix: list[list[float]]) -> None:
    assert free_shares(np.array(matrix)) is None


def test_rounding_never_shows_less_than_no_dependency() -> None:
    """With a correlation of 1e-9 the sum of the eigenvalues puts the free share above 1."""
    shares = free_shares(np.array([[1.0, 1e-9], [1e-9, 1.0]]))
    assert shares is not None
    assert shares.tolist() == [1.0, 1.0]
    shown = ParameterDependency(name="p", dependency=shown_dependency(float(shares[0])))
    assert dependency_text(shown) == "0.00"


@given(
    st.integers(0, 2**32 - 1),
    st.lists(st.integers(-30, 30), min_size=4, max_size=4),
    st.integers(-20, 20),
)
def test_a_unit_or_the_size_of_the_noise_changes_nothing(
    seed: int, units: list[int], noise: int
) -> None:
    """Powers of two scale exactly, so the numbers are the same to the last bit."""
    columns = np.random.default_rng(seed).normal(size=(9, 4))
    covariance = np.linalg.inv(columns.T @ columns)
    covariance = (covariance + covariance.T) / 2.0
    scale = 2.0 ** np.array(units)
    scaled = covariance * np.outer(scale, scale) * 4.0**noise
    shares, same = free_shares(covariance), free_shares(scaled)
    assert shares is not None
    assert same is not None
    assert np.array_equal(same, shares)


@pytest.mark.parametrize("distance", [3.0, 2.0, 1.5, 1.2, 1.0])
def test_a_fit_shows_what_a_regression_of_its_derivatives_gives(distance: float) -> None:
    """The closer the peaks, the more digits of the free share go to the finite difference."""
    centres = (-distance, 0.0, distance)
    result = fit_spectrum(FitRequest(model=_model(centres), data=_data(centres)))
    expected = _regressed_free_shares(_derivatives(result))
    covariance = result.outcome.covariance
    assert covariance is not None
    shares = free_shares(np.array(covariance.matrix, dtype=np.float64))
    assert shares is not None
    assert shares == pytest.approx(expected, rel=1e-5)
    assert covariance.names == tuple(p.name for p in result.outcome.parameters)
    shown = [entry.dependency for entry in _of(result).values()]
    assert shown == [shown_dependency(share) for share in expected]


def test_a_precise_fit_of_close_peaks_depends_strongly() -> None:
    """The dependency is no fault: every error is below 5 % of a width, and one is above 0.999.

    The peaks are 1.75 widths apart. Over 30 draws of the noise the largest error was 2.6 to 3.1 %.
    """
    centres = (-1.75, 0.0, 1.75)
    result = fit_spectrum(FitRequest(model=_model(centres), data=_data(centres)))
    found = _of(result)
    for p in result.outcome.parameters:
        decided = result.sigmas.of(p.name)
        assert decided.shown is not None
        assert decided.shown < 0.05
    assert max(entry.dependency or 0.0 for entry in found.values()) > 0.999


@pytest.mark.parametrize("factor", [0.25, 8.0])
def test_other_noise_or_another_unit_of_a_fit_shows_the_same(
    three: FitResult, factor: float
) -> None:
    noisier = fit_spectrum(FitRequest(model=_model(), data=_data(sigma=NOISE * factor)))
    taller = fit_spectrum(
        FitRequest(model=_model(height=factor), data=_data(sigma=NOISE * factor, height=factor))
    )
    first = [entry.dependency for entry in _of(three).values()]
    for other in (noisier, taller):
        assert [entry.dependency for entry in _of(other).values()] == pytest.approx(first, abs=1e-5)


def test_one_free_parameter_depends_on_nothing() -> None:
    assert free_shares(np.array([[4.0]])) == pytest.approx([1.0], abs=0.0)
    assert shown_dependency(1.0) == 0.0


@pytest.mark.parametrize(
    ("share", "value", "text"),
    [
        (1.0, 0.0, "0.00"),
        (0.996, 0.0, "0.00"),
        (0.994, 0.01, "0.01"),
        (0.5, 0.5, "0.50"),
        (0.1, 0.9, "0.90"),
        (0.0996, 0.9, "0.90"),
        (0.0994, 0.901, "0.901"),
        (0.037, 0.963, "0.963"),
        (0.00040, 0.9996, "0.99960"),
        (0.00036512, 0.99963, "0.99963"),
        pytest.param(1.8e-13, 0.99999999999982, "0.99999999999982", id="fourteen digits"),
    ],
)
def test_two_digits_of_the_free_share_are_shown(share: float, value: float, text: str) -> None:
    assert shown_dependency(share) == value
    assert dependency_text(ParameterDependency(name="p", dependency=value)) == text


def test_the_text_without_a_number_gives_the_reason() -> None:
    held = ParameterDependency(name="p", dependency_withheld="at_bound")
    assert dependency_text(held) == "not available (at_bound)"
    follows = ParameterDependency(name="p", dependency_withheld="tied")
    assert dependency_text(follows, tied_to="q") == "not available (tied to q)"
    assert dependency_text(follows) == "not available (tied)"
    assert dependency_text(held, tied_to="q") == "not available (at_bound)"


@pytest.mark.parametrize(("value", "withheld"), [(None, None), (0.5, "fixed"), (1.0, None)])
def test_an_entry_has_a_number_below_one_or_a_reason(
    value: float | None, withheld: str | None
) -> None:
    with pytest.raises(ValueError, match=r"dependency|less than 1"):
        ParameterDependency.model_validate(
            {"name": "p", "dependency": value, "dependency_withheld": withheld}
        )


def test_a_parameter_without_an_error_gives_the_reason_of_the_error() -> None:
    """A fixed, a tied and a held parameter; the others depend only on those with an error."""
    first, second, third = _model().components
    assert isinstance(first, GaussianPeak)
    assert isinstance(second, GaussianPeak)
    assert isinstance(third, GaussianPeak)
    fixed = first.model_copy(update={"sigma": ParameterSpec(value=1.0, vary=False)})
    held = third.model_copy(update={"amplitude": ParameterSpec(value=0.8, max=0.9)})
    tie = RatioTie(target=second.ref.sigma, source=third.ref.sigma, factor=1.0)
    second = second.model_copy(update={"sigma": ParameterSpec(value=1.0, vary=False)})
    model = FitModel(components=(fixed, second, held), ties=(tie,))
    result = fit_spectrum(FitRequest(model=model, data=_data()))
    found = _of(result)
    reasons = {
        name: entry.dependency_withheld for name, entry in found.items() if entry.dependency is None
    }
    assert reasons == {
        qualified(fixed, "sigma"): "fixed",
        qualified(second, "sigma"): "tied",
        qualified(held, "amplitude"): "at_bound",
    }
    for name, entry in found.items():
        assert entry.dependency_withheld == result.sigmas.of(name).sigma_withheld
    covariance = result.outcome.covariance
    assert covariance is not None
    places = [k for k, name in enumerate(covariance.names) if found[name].dependency is not None]
    kept = np.array(covariance.matrix, dtype=np.float64)[np.ix_(places, places)]
    exact = _exact_free_shares(kept)
    assert [found[covariance.names[k]].dependency for k in places] == [
        shown_dependency(float(share)) for share in exact
    ]


def _without_the_first(covariance: Covariance) -> Covariance:
    return Covariance(
        names=covariance.names[1:], matrix=tuple(row[1:] for row in covariance.matrix[1:])
    )


def _with_a_gap(covariance: Covariance) -> Covariance:
    rows = [list(row) for row in covariance.matrix]
    rows[0][1] = rows[1][0] = None
    return Covariance(names=covariance.names, matrix=tuple(tuple(row) for row in rows))


def _of_other_errors(covariance: Covariance) -> Covariance:
    scaled = tuple(tuple(None if v is None else 1.01 * v for v in row) for row in covariance.matrix)
    return Covariance(names=covariance.names, matrix=scaled)


def _singular(covariance: Covariance) -> Covariance:
    spread = [math.sqrt(covariance.matrix[k][k] or 0.0) for k in range(len(covariance.names))]
    return Covariance(
        names=covariance.names, matrix=tuple(tuple(a * b for b in spread) for a in spread)
    )


@pytest.mark.parametrize("source", ["engine", "own"])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (None, "no_covariance"),
        (_without_the_first, "no_covariance"),
        (_with_a_gap, "no_covariance"),
        (_of_other_errors, "no_covariance"),
        (_singular, "not_resolved"),
    ],
    ids=["none", "parameter missing", "gap", "another error", "singular"],
)
def test_the_covariance_behind_the_shown_error_decides(
    three: FitResult, source: str, change: Callable[[Covariance], Covariance] | None, reason: str
) -> None:
    """The engine's covariance for the engine's error, the fit's own for its own, never the other.

    | covariance of the shown error | the other one | effect |
    | --- | --- | --- |
    | whole | damaged | the numbers |
    | missing, or not that of the error | whole | ``no_covariance`` |
    | singular | whole | ``not_resolved`` |
    """
    fit = three if source == "engine" else _with_own_errors(three)
    outcome, own = fit.outcome, fit.uncertainty
    engine_covariance = outcome.covariance
    own_covariance = own.covariance
    assert engine_covariance is not None
    assert isinstance(own_covariance, Covariance)

    def damaged(covariance: Covariance) -> Covariance | None:
        return None if change is None else change(covariance)

    bad_outcome = outcome.model_copy(update={"covariance": damaged(engine_covariance)})
    bad = damaged(own_covariance)
    bad_own = own.model_copy(
        update={"covariance": NoCovariance(reason="rank_deficient") if bad is None else bad}
    )
    engine_bad = fit.model_copy(update={"outcome": bad_outcome})
    own_bad = fit.model_copy(update={"uncertainty": bad_own})
    whole = parameter_dependencies(fit)
    assert all(entry.dependency is not None for entry in whole)
    shown, other = (engine_bad, own_bad) if source == "engine" else (own_bad, engine_bad)
    assert parameter_dependencies(other) == whole
    found = parameter_dependencies(shown)
    assert {(entry.dependency, entry.dependency_withheld) for entry in found} == {(None, reason)}


def test_errors_of_both_kinds_give_no_number(three: FitResult) -> None:
    """No covariance holds all of them, and a group alone would leave the others out unsaid."""
    first = three.outcome.parameters[0].name
    mixed = _with_own_errors(three, only=frozenset({first}))
    methods = [entry.method for entry in mixed.sigmas.parameters]
    assert methods[0] != "engine_covariance"
    assert set(methods[1:]) == {"engine_covariance"}
    for entry in parameter_dependencies(mixed):
        assert (entry.dependency, entry.dependency_withheld) == (None, "no_covariance")


def _beside(room: float, height: float) -> FitResult:
    """Fit close peaks with their own errors, the centre of the middle one above its lower bound.

    Args:
        room (float): The distance of the centre from the bound.
        height (float): The height of the background.

    Returns:
        FitResult: The fit, one parameter more than `_model` for the background.
    """
    centres = (-1.0, 0.0, 1.0)
    data = _data(centres)
    data = data.model_copy(update={"y": tuple(y + height for y in data.y)})
    level = ConstantBackground(id="bg", c=ParameterSpec(value=height))
    free = FitModel(components=(*_model(centres).components, level))
    best = fit_spectrum(FitRequest(model=free, data=data)).outcome.parameters
    at = next(p.value for p in best if p.name == qualified(free.components[1], "center"))
    middle = free.components[1].model_copy(
        update={"center": ParameterSpec(value=at + 0.01, min=at - room)}
    )
    bounded = FitModel(components=(free.components[0], middle, *free.components[2:]))
    return _with_own_errors(fit_spectrum(FitRequest(model=bounded, data=data)))


@pytest.mark.parametrize(
    ("room", "height", "kind", "real"),
    [
        (1.0, 1.0, "central", True),
        (1.0, 200.0, "central", True),
        (5e-5, 1.0, "one_sided_lower", False),
        (1.0, 1e4, "central", False),
    ],
    ids=["central", "background still below the limit", "at a bound", "high background"],
)
def test_the_error_of_the_differences_decides_whether_there_is_a_number(
    room: float, height: float, kind: str, *, real: bool
) -> None:
    """The same peaks, one width apart; only how the columns were differenced is another.

    A difference from a bound is a thousand times less exact than a central one, and the rounding
    of a high background enters the column of a small peak.
    """
    fit = _beside(room, height)
    rule = next(r for r in fit.stationarity.rules if r.name == fit.outcome.parameters[4].name)
    assert rule.kind == kind
    found = parameter_dependencies(fit)
    if real:
        assert all(entry.dependency is not None for entry in found)
    else:
        assert {entry.dependency_withheld for entry in found} == {"not_resolved"}


@pytest.mark.parametrize(("height", "real"), [(1.0, True), (1e4, False)])
@pytest.mark.parametrize(
    "weights", ["given_sigma", "none", "scale_per_spectrum", "common_scale", "joint_given_sigma"]
)
def test_the_rounding_of_a_background_counts_in_every_way_to_weigh(
    weights: str, height: float, *, real: bool
) -> None:
    """The curve is weighed as the columns are: by the sigma, the estimated noise or not at all."""
    centres = (-1.0, 0.0, 1.0)
    data = _data(centres)
    y = tuple(value + height for value in data.y)
    sigma = data.sigma if weights.endswith("given_sigma") else None
    data = data.model_copy(update={"y": y, "sigma": sigma})
    level = ConstantBackground(id="bg", c=ParameterSpec(value=height))
    model = FitModel(components=(*_model(centres).components, level))
    fit: FitResult | JointFitResult
    if weights in {"given_sigma", "none"}:
        fit = _with_own_errors(fit_spectrum(FitRequest(model=model, data=data)))
    else:
        spectra = tuple(
            JointInput(signal=f"sha256:{place}" + "0" * 63, data=data) for place in range(2)
        )
        estimate = "common_scale" if weights == "common_scale" else "scale_per_spectrum"
        request = JointRequest(
            model=model,
            spectra=spectra,
            shared=(qualified(model.components[0], "sigma"),),
            noise_model=estimate,
        )
        fit = _with_own_errors(fit_joint(request))
    found = parameter_dependencies(fit)
    if real:
        assert all(entry.dependency is not None for entry in found)
    else:
        assert {entry.dependency_withheld for entry in found} == {"not_resolved"}


@pytest.mark.parametrize("distance", [1.75, 1.5])
def test_a_number_from_a_difference_at_a_bound_is_right(distance: float) -> None:
    """The bound of the error is above the error of the exact derivative, and the number stands."""
    centres = (-distance, 0.0, distance)
    start = fit_spectrum(FitRequest(model=_model(centres), data=_data(centres)))
    at = start.outcome.parameters[4].value
    model = _model(centres)
    middle = model.components[1].model_copy(
        update={"center": ParameterSpec(value=at + 0.01, min=at - 5e-5)}
    )
    bounded = FitModel(components=(model.components[0], middle, model.components[2]))
    fit = _with_own_errors(fit_spectrum(FitRequest(model=bounded, data=_data(centres))))
    assert [bound.name for bound in fit.stationarity.active] == [qualified(middle, "center")]
    exact = _regressed_free_shares(_derivatives(fit))
    assert [e.dependency for e in parameter_dependencies(fit)] == [
        shown_dependency(share) for share in exact
    ]


def test_a_parameter_without_an_error_still_counts_in_the_error_of_the_others() -> None:
    """Its column is part of the covariance; here it is the inexact one, taken from its bound."""
    fit = _beside(5e-5, 1.0)
    held = fit.stationarity.active[0].name
    entries = tuple(
        e.model_copy(update={"sigma": NoSigma(reason="at_bound")}) if e.name == held else e
        for e in fit.sigmas.parameters
    )
    fit = fit.model_copy(update={"sigmas": ParameterSigmas(factor=None, parameters=entries)})
    found = _of(fit)
    assert found.pop(held).dependency_withheld == "at_bound"
    assert {entry.dependency_withheld for entry in found.values()} == {"not_resolved"}


def test_a_masked_point_does_not_count_in_the_rounding_of_the_curve() -> None:
    data = _data()
    spoiled = data.model_copy(update={"y": (1e9, *data.y[1:]), "masked": (0,)})
    fit = _with_own_errors(fit_spectrum(FitRequest(model=_model(), data=spoiled)))
    assert all(entry.dependency is not None for entry in parameter_dependencies(fit))


def test_a_fit_that_does_not_say_how_it_differenced_gives_no_number(three: FitResult) -> None:
    own = _with_own_errors(three)
    silent = own.stationarity.model_copy(update={"rules": own.stationarity.rules[1:]})
    found = parameter_dependencies(own.model_copy(update={"stationarity": silent}))
    assert {entry.dependency_withheld for entry in found} == {"not_resolved"}


def test_the_error_of_a_column_follows_from_how_it_was_taken(three: FitResult) -> None:
    """One row per kind of step; a refused, unsettled or excluded column has no error stated.

    | kind | bound active | column | error |
    | --- | --- | --- | --- |
    | central | no | used | eps^(2/3) |
    | one-sided | yes | used | eps^(1/2) |
    | one-sided | no | used | eps^(1/3) |
    | central | no | unresolved | none |
    | one-sided | yes | refused | none |
    | excluded | yes | used | none |
    | central, name not in the model | no | used | none |
    """
    names = [p.name for p in three.outcome.parameters][:7]
    rows: list[tuple[DifferenceKind, bool, ColumnStatus]] = [
        ("central", False, "used"),
        ("one_sided_lower", True, "used"),
        ("one_sided_upper", False, "used"),
        ("central", False, "unresolved"),
        ("one_sided_lower", True, "refused"),
        ("excluded", True, "used"),
        ("central", False, "used"),
    ]
    check = three.stationarity.model_copy(
        update={
            "rules": tuple(
                DifferenceRule(name=name, kind=kind, step=1e-6, column=column)
                for name, (kind, _, column) in zip(names, rows, strict=True)
            ),
            "active": tuple(
                ActiveBound(name=name, side="lower")
                for name, (_, active, _) in zip(names, rows, strict=True)
                if active
            ),
        }
    )
    errors = truncation_errors(check, _model(), {name: name for name in names[:6]})
    assert list(errors) == names[:3]
    assert list(errors.values()) == pytest.approx([EPS ** (2 / 3), EPS**0.5, EPS ** (1 / 3)])


def test_a_parameter_without_a_length_of_its_own_is_known_to_a_ten_thousandth() -> None:
    """The gap of a power-law edge, and a parameter that ties carry into it over another."""
    spec = ParameterSpec(value=1.0)
    fixed = ParameterSpec(value=1.0, vary=False)
    first = TaucEdge(id="a", amplitude=spec, e_gap=spec, exponent=fixed)
    second = TaucEdge(id="b", amplitude=spec, e_gap=fixed, exponent=spec)
    third = TaucEdge(id="c", amplitude=spec, e_gap=spec, exponent=spec)
    follow = OffsetTie(target=second.ref.e_gap, source=first.ref.exponent, delta=0.0)
    again = OffsetTie(target=first.ref.exponent, source=third.ref.amplitude, delta=0.0)
    model = FitModel(components=(first, second, third), ties=(again, follow))
    rules = tuple(
        DifferenceRule(name=name, kind="central", step=1e-6)
        for name in (
            qualified(first, "e_gap"),
            qualified(first, "exponent"),
            qualified(third, "amplitude"),
            qualified(first, "amplitude"),
        )
    )
    check = StationarityCheck(
        chi2=1.0,
        dof=1,
        decrease_kind="delta_chi2",
        predicted_decrease=0.0,
        gn_rel=0.0,
        realised_decrease=0.0,
        tau=1e-3,
        passed=True,
        rules=rules,
    )
    errors = truncation_errors(check, model, {rule.name: rule.name for rule in rules})
    assert list(errors.values()) == pytest.approx([1e-4, 1e-4, 1e-4, EPS ** (2 / 3)])


@pytest.mark.parametrize("noise", ["scale_per_spectrum", "common_scale", "given_sigma"])
def test_a_joint_fit_that_shows_its_own_errors_has_the_same_numbers(noise: str) -> None:
    """The columns of a joint fit are named by spectrum, and its weights may be estimated."""
    signals = [_signal(seed) for seed in (1, 2)]
    spectra = tuple(
        JointInput(
            signal=f"sha256:{place}" + "0" * 63,
            data=FitData(
                x=tuple(np.asarray(signal.axis).tolist()),
                y=tuple(np.asarray(signal.values).tolist()),
                sigma=(NOISE,) * AXIS.size if noise == "given_sigma" else None,
                axis_unit="eV",
                value_unit="counts",
            ),
        )
        for place, signal in enumerate(signals)
    )
    model = _model()
    estimate = "common_scale" if noise == "common_scale" else "scale_per_spectrum"
    shared = (qualified(model.components[0], "sigma"),)
    fit = fit_joint(JointRequest(model=model, spectra=spectra, shared=shared, noise_model=estimate))
    engine = parameter_dependencies(fit)
    own = parameter_dependencies(_with_own_errors(fit))
    assert all(entry.dependency is not None for entry in own)
    assert [e.dependency for e in own] == pytest.approx([e.dependency for e in engine], abs=1e-5)


@given(st.floats(1e-14, 1.0))
def test_the_shown_number_is_the_one_that_rounding_gives(share: float) -> None:
    decimals = max(2, 1 - math.floor(math.log10(share)))
    assert shown_dependency(share) == round(1.0 - share, decimals)


@pytest.mark.anyio
async def test_every_door_shows_it_and_the_json_explains_it(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    source = session.store.put(_signal())
    fit = sf.fit(source=source, model=_model(), project=session)
    found = _of(fit)
    texts = [f"dependency: {dependency_text(entry)}" for entry in found.values()]
    call = ["fit", "fit", "--dry-run", "--project", str(session.project.root)]
    call += ["--source", source, "--model", _model().model_dump_json()]
    assert run_cli(app, call) == codes.OK
    plain = capsys.readouterr().out
    bundle = mime_bundle(fit)
    assert bundle is not None
    for shown in (plain, bundle.plain):
        rows = [row for row in shown.splitlines() if "; dependency: " in row]
        assert [row.split("; ")[-1].strip() for row in rows] == texts
        assert all(name in row for name, row in zip(found, rows, strict=True))
    expected = [entry.model_dump(mode="json") for entry in found.values()]
    assert run_cli(app, [*call, "--json"]) == codes.OK
    assert json.loads(capsys.readouterr().out)["dependencies"] == expected
    step = {"source": source, "model": _model().model_dump(mode="json")}
    async with Client(build_server(project=session)) as client:
        content = (await client.call_tool("fit_fit", {"step": step})).structured_content
    assert content is not None
    assert content["dependencies"] == expected
    for model in (FitResult, JointFitResult):
        schema = model.model_json_schema(mode="serialization")
        assert "square of its multiple" in schema["properties"]["dependencies"]["description"]
        assert "dependencies" not in schema["required"]  # a fit without a stored form has none


def test_a_joint_fit_shows_it_for_shared_and_own_parameters(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = tuple(session.store.put(_signal(seed)) for seed in (1, 2))
    shared = [qualified(peak, "center") for peak in _model().components]
    joint = sf.joint(sources=sources, model=_model(), shared=tuple(shared), project=session)
    found = joint.dependencies
    assert found is not None
    names = [p.name for p in joint.outcome.parameters]
    assert [entry.name for entry in found] == names
    peak = _model().components[0]
    own = {name_in_spectrum(peak, "amplitude", place) for place in (0, 1)}
    assert {qualified(peak, "center"), *own} <= set(names)
    assert all(entry.dependency is not None for entry in found)
    read = JointFitResult.model_validate_json(joint.model_dump_json())
    assert read == joint
    assert read.dependencies == found
    bundle = mime_bundle(joint)
    assert bundle is not None
    rows = [row for row in bundle.plain.splitlines() if row.strip().startswith("p")]
    assert sum("; dependency: 0." in row for row in rows) >= 5  # a long view is cut
    call = ["fit", "joint", "--dry-run", "--project", str(session.project.root)]
    call += ["--sources", json.dumps(sources), "--model", _model().model_dump_json()]
    assert run_cli(app, [*call, "--shared", json.dumps(shared)]) == codes.OK
    assert capsys.readouterr().out.count("; dependency: 0.") == len(names)


def test_a_fit_read_back_works_its_numbers_out_again(session: ProjectSession) -> None:
    fit = sf.fit(source=session.store.put(_signal()), model=_model(), project=session)
    tree = json.loads(fit.model_dump_json())
    tree["dependencies"] = [{"name": "p", "dependency": 0.0}]
    read = FitResult.model_validate(tree)
    assert read == fit
    assert read.dependencies == fit.dependencies


@pytest.mark.parametrize("joint", [False, True], ids=["single", "joint"])
def test_a_stored_result_shows_the_numbers_of_its_fit(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], *, joint: bool
) -> None:
    """The JSON of a shown result has the same field, in Python and on the command line."""
    sources = tuple(session.store.put(_signal(seed)) for seed in (1, 2))
    if joint:
        fit = sf.joint(sources=sources, model=_model(), project=session)
    else:
        fit = sf.fit(source=sources[0], model=_model(), project=session)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    shown = sf.result(target=fit.result_id, project=session)
    assert shown.dependencies == fit.dependencies
    assert shown.dependencies
    capsys.readouterr()
    call = ["show", "result", "--project", str(session.project.root), "--json"]
    assert run_cli(app, [*call, "--target", fit.result_id]) == codes.OK
    written = json.loads(capsys.readouterr().out)["dependencies"]
    assert written == [entry.model_dump(mode="json") for entry in shown.dependencies]
    schema = type(shown).model_json_schema(mode="serialization")["properties"]["dependencies"]
    assert "square of its multiple" in schema["description"]


def test_no_stored_form_holds_it(session: ProjectSession, three: FitResult) -> None:
    """A shard, a batch and a stored result are the bytes they were before there was a number."""
    fit = sf.fit(source=session.store.put(_signal()), model=_model(), project=session)
    assert '"dependencies"' in fit.model_dump_json()
    assert fit.result is not None
    data = three.request.data
    shard = Shard(
        models=(_model(),),
        items=(work_item(0, "a", new_run_id(), 0, data),),
        settings=TrfSettings(),
        tau=TAU_DEFAULT,
    )
    batch = run_batch((BatchItem(label="a", data=data),), _model())
    for stored in (fit.result, three, run_shard(shard, engine=None), batch):
        assert "dependenc" not in stored.model_dump_json()
