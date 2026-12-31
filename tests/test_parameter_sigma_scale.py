"""Report and batch parameter rows put the engine's standard error on T0's degrees of freedom.

Without sigma, spectrafit-core scales its covariance by ``RSS / (n - held - rank)``, T0 by
``RSS / (n - k)`` with ``k`` the varied parameters (`spectrafit.fitting.derived`). A held amplitude
(the absent peak at 16, pressed onto 0 by a dip) beside two null directions gives 156 against
154: the raw engine sigma is ``sqrt(154/156)`` of the right one, 0.64 % too small in the variance.
The oracle is independent of the library: an analytic Jacobian of the retained parameters in
NumPy, ``inv(J^T J) * RSS / (n - k)``.
"""

import math

import numpy as np
import pytest

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting.batch import BatchItem, ResultsTable, run_batch
from spectrafit.fitting.derived import engine_dof, noise_factor, scaled_sigma
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.project.numbers import format_value, render
from spectrafit.project.uncertainty import Sigma, T0Diagnostics
from spectrafit.report.build import build_report

_BG = ConstantBackground(id="bg", c=ParameterSpec(value=2.1))
_PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=45.0, min=0.0),
    center=ParameterSpec(value=6.2),
    sigma=ParameterSpec(value=1.6, min=0.1),
)
_ABSENT = GaussianPeak(
    id="absent",
    amplitude=ParameterSpec(value=0.0, min=0.0, max=1e3),
    center=ParameterSpec(value=16.0),
    sigma=ParameterSpec(value=1.0, min=0.1),
)
_RETAINED = (
    qualified(_BG, "c"),
    *(qualified(_PEAK, name) for name in ("amplitude", "center", "sigma")),
)
_HELD = qualified(_ABSENT, "amplitude")
_ABSENT_NAMES = tuple(qualified(_ABSENT, name) for name in ("amplitude", "center", "sigma"))
_AMPLITUDE = _RETAINED[1]
_N_POINTS = 161
_N_VARIED = 7


def _model() -> FitModel:
    """Return a background, a clear Gaussian and a Gaussian at 16 the data do not hold.

    Returns:
        FitModel: Seven varied parameters; the absent amplitude ends on its lower bound.
    """
    return FitModel(components=(_BG, _PEAK, _ABSENT))


def _data(*, weighted: bool) -> FitData:
    """Return one Gaussian at 6 on a background of 2 with unit noise and a dip at 16, seed 2.

    Core cuts bound-crossing steps, so an absent peak overlapping the signal ends inside
    its bounds; the dip at 16 keeps its amplitude, started on the bound, held at 0 for every seed.

    Args:
        weighted (bool): Give sigma 1 at every point; without it the covariance is scaled.

    Returns:
        FitData: 161 points on [0, 20].
    """
    x = np.linspace(0.0, 20.0, _N_POINTS)
    rng = np.random.default_rng(2)
    y = 2.0 + 50.0 * np.exp(-0.5 * ((x - 6.0) / 1.5) ** 2) + rng.normal(0.0, 1.0, x.size)
    # a dip that presses the absent amplitude onto 0
    y = y - 20.0 * np.exp(-0.5 * ((x - 16.0) / 1.0) ** 2)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _fit(*, weighted: bool = False) -> FitResult:
    """Fit `_model` to `_data`.

    Args:
        weighted (bool): As in `_data`.

    Returns:
        FitResult: The fit.
    """
    request = FitRequest(model=_model(), data=_data(weighted=weighted), settings=TrfSettings())
    return fit_spectrum(request)


def _oracle(result: FitResult) -> dict[str, float]:
    """Return the T0-scaled standard error of each retained parameter, in NumPy only.

    The absent amplitude is held at 0, so the model is the background and the clear peak; the
    Jacobian of those four parameters is analytic.

    Args:
        result (FitResult): An unweighted fit of `_model`.

    Returns:
        dict[str, float]: ``sqrt(diag(inv(J^T J)) * RSS / (n - k))`` with ``k`` = 7.
    """
    x = np.asarray(result.request.data.x)
    y = np.asarray(result.request.data.y)
    v = {p.name: p.value for p in result.outcome.parameters}
    c, a, m, s = (v[name] for name in _RETAINED)
    g = np.exp(-0.5 * ((x - m) / s) ** 2)
    jac = np.column_stack([np.ones_like(x), g, a * g * (x - m) / s**2, a * g * (x - m) ** 2 / s**3])
    rss = float(np.sum((y - c - a * g) ** 2))
    variance = np.diag(np.linalg.inv(jac.T @ jac)) * rss / (_N_POINTS - _N_VARIED)
    return {name: float(math.sqrt(var)) for name, var in zip(_RETAINED, variance, strict=True)}


@pytest.fixture(scope="module")
def unweighted() -> FitResult:
    """Return the unweighted fit with one held and two excluded parameters.

    Returns:
        FitResult: The fit.
    """
    return _fit()


def test_the_fixture_has_the_154_156_split(unweighted: FitResult) -> None:
    """T0 divides by n - k = 154, the engine by n - held - rank = 156; the raw sigma is short."""
    diagnostics = unweighted.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert (diagnostics.scaling, diagnostics.dof, unweighted.outcome.covariance_dof) == (
        "scaled",
        154,
        156,
    )
    assert [b.name for b in unweighted.outcome.at_bound] == [_HELD]
    oracle = _oracle(unweighted)
    raw = {p.name: p.engine_sigma for p in unweighted.outcome.parameters}
    for name in _RETAINED:
        stderr = raw[name]
        assert stderr is not None
        assert (stderr / oracle[name]) ** 2 == pytest.approx(154 / 156, rel=1e-9), name


def test_the_report_rows_equal_the_numpy_oracle(unweighted: FitResult) -> None:
    """Row sigma and the Sigma behind its text both carry ``sqrt(156/154)`` times core's error."""
    oracle = _oracle(unweighted)
    rows = {row.name: row for row in build_report(unweighted, title="t").parameters}
    for name in _RETAINED:
        assert rows[name].sigma == pytest.approx(oracle[name], rel=1e-9), name
        assert rows[name].sigma_method == "engine_covariance"
    for name in _ABSENT_NAMES:
        assert rows[name].sigma is None, name
    amplitude = rows[_AMPLITUDE]
    assert amplitude.sigma is not None
    shown = Sigma(value=amplitude.sigma, method="engine_covariance")
    text = render(format_value(amplitude.value, shown, unit=None), "plusminus")
    assert amplitude.text == f"{text} (conditional on {_HELD})"


def test_the_batch_rows_equal_the_numpy_oracle(unweighted: FitResult) -> None:
    """The long view of a one-item batch carries the same scaled standard errors."""
    table = run_batch((BatchItem(label="a", data=unweighted.request.data),), _model())
    assert isinstance(table, ResultsTable)
    oracle = _oracle(unweighted)
    rows = {row.name: row for row in table.parameter_rows()}
    for name in _RETAINED:
        assert rows[name].sigma == pytest.approx(oracle[name], rel=1e-9), name
        assert rows[name].sigma_method == "engine_covariance"
    assert rows[_HELD].sigma is None


def test_a_weighted_fit_keeps_the_engine_error_bit_for_bit() -> None:
    """With sigma both take it as the truth: factor 1, the engine's number unchanged."""
    result = _fit(weighted=True)
    assert noise_factor(result.outcome, result.uncertainty) == 1.0
    raw = {p.name: p.engine_sigma for p in result.outcome.parameters}
    for row in build_report(result, title="t").parameters:
        assert row.sigma == raw[row.name], row.name


def test_without_the_engine_dof_an_unweighted_row_shows_t0s_own_sigma(
    unweighted: FitResult,
) -> None:
    """The scales cannot be matched: the report shows T0's sigma, labelled with T0's method."""
    outcome = unweighted.outcome.model_copy(update={"covariance_dof": None})
    bare = unweighted.model_copy(
        update={"outcome": outcome, "sigmas": parameter_sigmas(outcome, unweighted.uncertainty)}
    )
    assert noise_factor(bare.outcome, bare.uncertainty) is None
    t0 = {p.name: p.sigma for p in bare.uncertainty.parameters}
    rows = {row.name: row for row in build_report(bare, title="t").parameters}
    for name in _RETAINED:
        row = rows[name]
        sigma = t0[name]
        assert isinstance(sigma, Sigma)
        assert (row.sigma, row.sigma_method) == (sigma.value, "t0_covariance_scaled"), name
        assert row.text.startswith(render(format_value(row.value, sigma, unit=None), "plusminus"))
        assert row.conditional_on == bare.sigmas.of(name).conditional_on, name


def test_scaled_stderr_multiplies_or_gives_none() -> None:
    """No error or no factor gives None; otherwise the product."""
    assert scaled_sigma(None, 2.0) is None
    assert scaled_sigma(3.0, None) is None
    assert scaled_sigma(3.0, 2.0) == 6.0


_PAIR_BG = ConstantBackground(id="bg", c=ParameterSpec(value=1.5))
_PAIR = tuple(
    GaussianPeak(
        id=name,
        amplitude=ParameterSpec(value=start),
        center=ParameterSpec(value=10.0, vary=False),
        sigma=ParameterSpec(value=1.5, vary=False),
    )
    for name, start in (("a", 10.0), ("b", 12.0))
)
_PAIR_POINTS = 121


def _pair_data(*, weighted: bool = False) -> FitData:
    """Return one Gaussian at 10 of height 30 on a background of 2 with unit noise, seed 0.

    Args:
        weighted (bool): Give sigma 1 at every point.

    Returns:
        FitData: 121 points on [0, 20].
    """
    x = np.linspace(0.0, 20.0, _PAIR_POINTS)
    rng = np.random.default_rng(0)
    y = 2.0 + 30.0 * np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2) + rng.normal(0.0, 1.0, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _pair_model() -> FitModel:
    """Return a background and two Gaussians of one fixed shape: their amplitudes are one.

    Returns:
        FitModel: Three varied parameters, rank 2; the null direction mixes both amplitudes.
    """
    return FitModel(components=(_PAIR_BG, *_PAIR))


def _pair_background_oracle(result: FitResult, *, dof: int) -> float:
    """Return the background standard error of the pair fit with one amplitude column dropped.

    The two amplitude columns are equal, so the identifiable part is the reduced Jacobian
    ``[1, g]``; the background row of its inverse is the pseudo-inverse's, independent of the
    library's SVD.

    Args:
        result (FitResult): A fit of `_pair_model`.
        dof (int): The degrees of freedom the residual sum of squares is divided by; 0 takes sigma
            as the truth.

    Returns:
        float: ``sqrt(inv(J^T J)[0, 0] * RSS / dof)``, or ``sqrt(inv(J^T J)[0, 0])`` for 0.
    """
    x = np.asarray(result.request.data.x)
    y = np.asarray(result.request.data.y)
    v = {p.name: p.value for p in result.outcome.parameters}
    g = np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    height = sum(v[qualified(peak, "amplitude")] for peak in _PAIR)
    rss = float(np.sum((y - v[qualified(_PAIR_BG, "c")] - height * g) ** 2))
    jac = np.column_stack([np.ones_like(x), g])
    unit = float(np.linalg.inv(jac.T @ jac)[0, 0])
    return math.sqrt(unit if dof == 0 else unit * rss / dof)


def test_a_mixed_null_direction_counts_in_the_engine_rank() -> None:
    """Core divides by n - rank = 119 although only the background keeps a variance.

    The two amplitudes form one null direction, so the positive diagonal of core's covariance
    counts one kept direction where core kept two. The batch row must still equal the oracle at
    T0's n - k = 118 (0.10217), not 0.10260 from a rank counted off the diagonal.
    """
    data = _pair_data()
    table = run_batch((BatchItem(label="pair", data=data),), _pair_model())
    assert isinstance(table, ResultsTable)
    result = table.rows[0].result
    assert result is not None
    background = qualified(_PAIR_BG, "c")
    raw = next(p.engine_sigma for p in result.outcome.parameters if p.name == background)
    assert raw == pytest.approx(_pair_background_oracle(result, dof=119), rel=1e-9)
    rows = {row.name: row for row in table.parameter_rows()}
    oracle = _pair_background_oracle(result, dof=_PAIR_POINTS - 3)
    assert rows[background].sigma == pytest.approx(oracle, rel=1e-9)


@pytest.fixture(scope="module")
def pair() -> FitResult:
    """Return the unweighted fit of the degenerate pair.

    Returns:
        FitResult: The fit.
    """
    return fit_spectrum(FitRequest(model=_pair_model(), data=_pair_data(), settings=TrfSettings()))


def _diagnostics(result: FitResult) -> T0Diagnostics:
    """Return T0's diagnostics of a fit.

    Args:
        result (FitResult): The fit.

    Returns:
        T0Diagnostics: The block.
    """
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    return diagnostics


def test_the_engine_rank_of_the_pair_is_t0s(pair: FitResult) -> None:
    """Diagonal bound 1, two kept parameters without a variance: T0's rank 2 decides, 119."""
    diagnostics = _diagnostics(pair)
    assert (pair.outcome.covariance_dof, diagnostics.rank) == (120, 2)
    assert engine_dof(pair.outcome, diagnostics) == _PAIR_POINTS - 2


def test_an_ambiguous_engine_rank_is_not_matched(pair: FitResult) -> None:
    """T0 ranks other columns, or a rank outside [bound, kept - 1]: no factor at all."""
    diagnostics = _diagnostics(pair)
    other_held = diagnostics.model_copy(update={"at_bound": (qualified(_PAIR_BG, "c"),)})
    assert engine_dof(pair.outcome, other_held) is None
    for rank in (0, 3):
        assert engine_dof(pair.outcome, diagnostics.model_copy(update={"rank": rank})) is None
    assert engine_dof(pair.outcome, diagnostics.model_copy(update={"rank": 1})) == 120
    bare = pair.model_copy(
        update={"outcome": pair.outcome.model_copy(update={"covariance_dof": None})}
    )
    assert engine_dof(bare.outcome, diagnostics) is None
    blind = pair.outcome.model_copy(update={"covariance_dof": None})
    assert noise_factor(blind, pair.uncertainty) is None


def test_one_kept_parameter_without_variance_is_its_own_null_direction(pair: FitResult) -> None:
    """The bound is exact for a single parameter without variance; T0's rank is not consulted.

    T0's held set is consulted: one that differs from the engine's gives no degrees of
    freedom even here, where the bound alone would be exact.
    """
    single = pair.outcome.model_copy(update={"covariance_dof": _PAIR_POINTS - 2})
    shifted = _diagnostics(pair).model_copy(update={"rank": 0})
    assert engine_dof(single, shifted) == _PAIR_POINTS - 2
    other_held = shifted.model_copy(update={"at_bound": ("x.y",)})
    assert engine_dof(single, other_held) is None


def test_the_absent_peak_takes_t0s_rank_where_both_hold_the_same(unweighted: FitResult) -> None:
    """Two shape parameters without variance: T0 holds the same amplitude, its rank 4 gives 156."""
    diagnostics = _diagnostics(unweighted)
    assert engine_dof(unweighted.outcome, diagnostics) == 156
    assert engine_dof(unweighted.outcome, diagnostics.model_copy(update={"at_bound": ()})) is None


def test_a_weighted_pair_background_equals_the_absolute_oracle() -> None:
    """With sigma no degrees of freedom enter: the row is core's number, the oracle's."""
    data = _pair_data(weighted=True)
    table = run_batch((BatchItem(label="pair", data=data),), _pair_model())
    assert isinstance(table, ResultsTable)
    result = table.rows[0].result
    assert result is not None
    rows = {row.name: row for row in table.parameter_rows()}
    background = qualified(_PAIR_BG, "c")
    assert rows[background].sigma == pytest.approx(_pair_background_oracle(result, dof=0), rel=1e-9)
