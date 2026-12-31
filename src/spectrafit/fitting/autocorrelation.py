"""Correlated residuals of a fit: the Ljung-Box statistic, its level and the warning.

A least-squares fit takes its standard errors from the assumption that the noise of neighbouring
points is independent. `residual_correlation` tests that on the residuals of a finished fit: the
normalised residuals at the unmasked points, in ascending ``x`` order, enter the Ljung-Box
statistic, and a p-value below `AUTOCORRELATION_ALPHA` is the verdict ``correlated_residuals``
with one `CorrelatedResidualsWarning`. The warning changes no value, withholds no sigma and
says nothing about ``success``.

The residual lens (`spectrafit.assess.lenses.residuals`) reads the same functions and
the same constants, so the ``AUTOCORRELATED`` flag of a report and the verdict of the fit cannot
differ under one `LEVEL_VERSION`. A changed level is a new version; a fit keeps the version it
was judged under (`ResidualCorrelation`), and a report names its own.

Three cases have no verdict (``not_tested``): fewer than `MIN_POINTS` unmasked points, residuals
that are all equal, and an exact fit, whose residuals are only the rounding of the data and the
model and the solver's last step, so they hold no noise to test. A fit is exact if a few more
steps from its endpoint leave at most `ROUNDING_RTOL` (8 epsilons) of the size of the data, the
model and its parameter terms (`_are_rounding`). Noise above that is tested however large the
offset under it: noise of 1 on an offset of 1e13 is tested, on one of 1e15 it is not.
A noise-free curve fitted to a wrong minimum keeps a misfit and is tested. `untested_text` says in
words that the test was skipped.

Measured on 500 seeded weighted fits per scenario (replicates 0 to 499): AR(1) noise with rho 0.5
(G7) warns in 500, white noise in 5 (G1), 4 (G2) and 8 (G3). The chi-squared tail is asymptotic:
with seven free parameters on 20 to 30 points of white noise about 7 % of 1000 fits warn.

The tail is a closed form in `math`; scipy is a test oracle only.
"""

import math
from collections.abc import Callable
from typing import ClassVar, Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.fitting.stable_algebra import dot, gram, norm, thin_svd, times
from spectrafit.fitting.types import CorrelatedResidualsWarning, FitData, FitError
from spectrafit.project.tiers import ResidualCorrelation
from spectrafit.signal.zero import EPS, is_zero

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Matrix = npt.NDArray[np.float64]
"""A 2-D float64 array."""

MIN_POINTS: Final = 3
"""Fewest unmasked points residuals are tested from."""

LEVEL_VERSION: Final = "residual-diagnostics-1"
"""Version of `AUTOCORRELATION_ALPHA`, `MAX_LAGS` and the normality level of the lens."""

AUTOCORRELATION_ALPHA: Final = 0.005
"""Residuals count as correlated when the Ljung-Box p-value is below it."""

MAX_LAGS: Final = 10
"""Most lags of the Ljung-Box statistic; fewer when the fit has fewer than 50 points."""

ROUNDING_RTOL: Final = 8.0 * EPS
"""Residuals are rounding up to this part of the terms they come from (measured at most 0.4 eps)."""

SOLVER_RTOL: Final = 1e-6
"""A solver stops on exact data with a misfit below this part of them (measured: 4e-8 at 1e6)."""

STEP_FACTOR: Final = 4.0
"""Factor by which the search for a difference step shrinks it."""

MOST_STEPS: Final = 40
"""Most difference steps tried for one parameter: from a tenth of it down by 23 decades."""

COLUMN_RTOL: Final = 1e-3
"""A column that changes by less is resolved: a change that grows again is then rounding."""

MINIMUM_RTOL: Final = 1e-2
"""The search for an exact fit is at a minimum where a step removes less of the residual."""

MOST_MOVES: Final = 20
"""Most Gauss-Newton steps from the endpoint of a fit that may be exact."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


def chi2_tail(statistic: float, dof: int) -> float:
    """Return the upper tail of the chi-squared distribution for an integer number of dof.

    Even ``dof = 2 m``: ``exp(-x / 2) * sum_{k < m} (x / 2)**k / k!``. Odd ``dof = 2 m + 1``:
    ``erfc(sqrt(x / 2)) + exp(-x / 2) * sum_{1 <= k <= m} (x / 2)**(k - 1/2) / Gamma(k + 1/2)``.
    Each term is formed in logs, so a large statistic underflows to zero rather than overflow.

    Args:
        statistic (float): ``x``, not negative and finite.
        dof (int): Degrees of freedom, at least one.

    Returns:
        float: ``P(chi2_dof >= x)`` in ``[0, 1]``.
    """
    half = statistic / 2.0
    if half == 0.0:
        return 1.0
    log_half = math.log(half)
    if dof % 2 == 0:
        total = sum(math.exp(-half + k * log_half - math.lgamma(k + 1.0)) for k in range(dof // 2))
    else:
        series = sum(
            math.exp(-half + (k - 0.5) * log_half - math.lgamma(k + 0.5))
            for k in range(1, dof // 2 + 1)
        )
        total = math.erfc(math.sqrt(half)) + series
    return min(1.0, max(0.0, total))


class LjungBox(BaseModel):
    """The Ljung-Box portmanteau statistic of a residual sequence in axis order.

    With the autocorrelation ``r_k = sum_t (e_t - mean)(e_{t+k} - mean) / sum_t (e_t - mean)**2``
    of ``n`` values, ``Q = n (n + 2) sum_{k=1}^{lags} r_k**2 / (n - k)``; under independence it is
    asymptotically chi-squared with ``lags`` degrees of freedom.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        lags (int): Lags summed.
        lag1 (float): ``r_1``, the lag-1 autocorrelation.
        statistic (float): ``Q``, not negative.
        p_value (float): The chi-squared tail of ``Q`` with ``lags`` degrees of freedom.
    """

    METHOD_ID: ClassVar[str] = "ljung-box-autocorrelation"

    model_config = _FROZEN

    lags: int = Field(ge=1)
    lag1: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    statistic: float = Field(ge=0.0, allow_inf_nan=False)
    p_value: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


def lag_count(n: int, max_lags: int = MAX_LAGS) -> int:
    """Return the number of Ljung-Box lags for ``n`` points: ``min(max_lags, n // 5)``, at least 1.

    Args:
        n (int): Points.
        max_lags (int): The cap.

    Returns:
        int: The lag count.
    """
    return max(1, min(max_lags, n // 5))


def ljung_box(values: npt.ArrayLike, lags: int) -> LjungBox:
    """Compute the Ljung-Box statistic of a sequence with spread, in the given order.

    Args:
        values (npt.ArrayLike): Finite values, not all equal, more than ``lags`` of them.
        lags (int): Lags to sum, at least one.

    Returns:
        LjungBox: Lag-1 autocorrelation, statistic and p-value.
    """
    x = np.asarray(values, dtype=np.float64)
    centred = x - x.mean()
    n = x.size
    denominator = float(np.sum(centred**2))
    r = [dot(centred[:-k], centred[k:]) / denominator for k in range(1, lags + 1)]
    statistic = n * (n + 2.0) * sum(rk**2 / (n - k) for k, rk in enumerate(r, start=1))
    return LjungBox(
        lags=lags,
        lag1=max(-1.0, min(1.0, r[0])),
        statistic=statistic,
        p_value=chi2_tail(statistic, lags),
    )


def used_points(data: FitData) -> npt.NDArray[np.intp]:
    """Return the indices of the unmasked points in ascending ``x`` order (stable).

    Args:
        data (FitData): The fitted data.

    Returns:
        npt.NDArray[np.intp]: The indices; empty when every point is masked.
    """
    kept = np.ones(len(data.x), dtype=bool)
    kept[list(data.masked)] = False
    order = np.argsort(np.asarray(data.x, dtype=np.float64), kind="stable")
    return order[kept[order]]


def normalised_residuals(
    data: FitData, model: Vector, used: npt.NDArray[np.intp]
) -> tuple[Vector, Vector, float | None]:
    """Form the residuals at the used points and normalise them.

    Args:
        data (FitData): The fitted data.
        model (Vector): The fitted model, one value per point of ``data``.
        used (npt.NDArray[np.intp]): The points, as `used_points` orders them.

    Returns:
        tuple[Vector, Vector, float | None]: ``y - model``; the same divided by sigma, or by its
            root mean square for data without a sigma (as it is where that is zero); and that
            root mean square, None with a sigma.
    """
    raw = np.asarray(data.y, dtype=np.float64)[used] - model[used]
    if data.sigma is not None:
        return raw, raw / np.asarray(data.sigma, dtype=np.float64)[used], None
    rms = float(np.sqrt(np.mean(raw**2)))
    return raw, raw if rms == 0.0 else raw / rms, rms


class VariedParameters(BaseModel):
    """The varied parameters of a fit at its endpoint and the curve they give.

    Attributes:
        curve (Callable[[Vector], Vector]): The model at every point of the data for a value of
            each varied parameter, in the order of ``values``; `FitError` where it is undefined.
        values (tuple[float, ...]): The endpoint.
        lower (tuple[float, ...]): The lower bound of each, ``-inf`` for none.
        upper (tuple[float, ...]): The upper bound of each, ``inf`` for none.
    """

    model_config = _FROZEN

    curve: Callable[[Vector], Vector]
    values: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


class Misfit(BaseModel):
    """The misfit of an endpoint as a function of the varied parameters, at the used points.

    Attributes:
        y (Vector): The data, divided by sigma where given.
        unit (Vector): Sigma at those points, 1 without one.
        used (npt.NDArray[np.intp]): The points.
        parameters (VariedParameters): The varied parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    y: Vector
    unit: Vector
    used: npt.NDArray[np.intp]
    parameters: VariedParameters

    def model(self, at: Vector) -> Vector | None:
        """Evaluate the model in the unit of ``y``.

        Args:
            at (Vector): A value of each varied parameter.

        Returns:
            Vector | None: The model at the used points; None where it is undefined or infinite.
        """
        try:
            found = self.parameters.curve(at)[self.used] / self.unit
        except FitError:
            return None
        return found if bool(np.all(np.isfinite(found))) else None

    def _slope(self, at: Vector, here: Vector, j: int, step: float) -> Vector | None:
        """Difference the model by one parameter, inside its bounds.

        Args:
            at (Vector): The parameters.
            here (Vector): The model there.
            j (int): The parameter.
            step (float): The step.

        Returns:
            Vector | None: The central difference, or the second-order one-sided difference
                towards the larger room where a bound is nearer than the step; None where
                neither fits or the model is undefined.
        """

        def moved(by: float) -> tuple[float, Vector | None]:
            to = at.copy()
            to[j] += by
            return float(to[j] - at[j]), self.model(to)

        down, up = at[j] - self.parameters.lower[j], self.parameters.upper[j] - at[j]
        if min(down, up) >= step:
            (a, below), (b, above) = moved(-step), moved(step)
            return None if below is None or above is None or a == b else (above - below) / (b - a)
        if max(down, up) < 2.0 * step:
            return None
        way = step if up >= down else -step
        (a, near), (b, far) = moved(way), moved(2.0 * way)
        if near is None or far is None or a in (0.0, b):
            return None
        return ((near - here) / a * b - (far - here) / b * a) / (b - a)

    def column(self, at: Vector, here: Vector, j: int) -> Vector:
        r"""Differentiate the model by one parameter with a step the curve itself sets.

        The size of a parameter does not tell the scale it acts on: a centre of 7112 may belong
        to a peak of width 0.2. The step therefore starts at a tenth of the size and shrinks by
        `STEP_FACTOR`; the column is the difference that changes least, relative to its length,
        when the step shrinks once more. Too long a step changes it by the curvature, too short
        a one by rounding. The search ends when a change below `COLUMN_RTOL` grows again.

        Args:
            at (Vector): The parameters.
            here (Vector): The model there.
            j (int): The parameter.

        Returns:
            Vector: The derivative at the used points; zeros where no difference can be formed.
        """
        step = 0.1 * max(abs(float(at[j])), 1.0)
        best, least = np.zeros_like(here), math.inf
        before: Vector | None = None
        for _ in range(MOST_STEPS):
            slope = self._slope(at, here, j, step)
            if slope is not None and before is not None:
                length = norm(slope)
                change = norm(slope - before) / length if length else math.inf
                if change < least:
                    best, least = slope, change
                elif least < COLUMN_RTOL:
                    break
            before = slope
            step /= STEP_FACTOR
        return best


def _split(residual: Vector, jacobian: Matrix) -> tuple[Vector, Vector]:
    """Split a residual into the best linear step of the parameters and what it leaves.

    Args:
        residual (Vector): The residual at ``n`` points.
        jacobian (Matrix): ``(n, m)``, the model's derivative by each parameter, in the same units.

    Returns:
        tuple[Vector, Vector]: The step of each parameter, 0 for a column of zeros; and
            ``residual`` minus its projection on the columns, scaled to unit length first.
    """
    lengths = np.linalg.norm(jacobian, axis=0)
    seen = lengths > 0.0
    step = np.zeros(lengths.size)
    if not bool(np.any(seen)):
        return step, residual
    u, s, vt = thin_svd(jacobian[:, seen] / lengths[seen])
    kept = s > EPS * residual.size * s[0]
    u, s, vt = u[:, kept], s[kept], vt[kept]
    along = gram(u, residual)
    step[seen] = vt.T @ (along / s) / lengths[seen]
    left = residual - times(u, along)
    return step, left - times(u, gram(u, left))


def _are_rounding(misfit: Misfit, model: Vector) -> bool:
    r"""Tell whether the residuals hold only rounding and the solver's last step (an exact fit).

    At most `MOST_MOVES` Gauss-Newton steps from the endpoint must reach parameters where what no
    further step removes is at most `ROUNDING_RTOL` of the size of the terms,
    :math:`\lVert r_\perp \rVert \le 8 \varepsilon \lVert t \rVert` with
    :math:`t = |y| + |f| + |J||p|` at the endpoint. No parameters reproduce noise, so there the
    search ends at a minimum that keeps a residual, where a step removes at most `MINIMUM_RTOL`
    of it. A residual above `SOLVER_RTOL` of the data is not the last step of a solver: there the
    search ends, or does not begin, which spares almost every fit of measured data the extra
    evaluations.

    The derivatives are formed here, not taken from the stationarity check: they are needed at
    every step of the search, not at the endpoint alone.

    Args:
        misfit (Misfit): The data and the model, in one unit.
        model (Vector): The model at the endpoint, in the same unit.

    Returns:
        bool: True if the residuals hold no noise to test.
    """
    y, at = misfit.y, np.asarray(misfit.parameters.values, dtype=np.float64)
    searched = SOLVER_RTOL * norm(y)
    terms: float | None = None
    for _ in range(MOST_MOVES):
        residual = y - model
        if not norm(residual) <= searched:
            return False
        columns = [misfit.column(at, model, j) for j in range(at.size)]
        jacobian = np.column_stack(columns) if columns else np.empty((y.size, 0))
        step, left = _split(residual, jacobian)
        if terms is None:
            sizes = np.abs(y) + np.abs(model) + times(np.abs(jacobian), np.abs(at))
            terms = norm(sizes)
        if is_zero(norm(left), terms, ROUNDING_RTOL):
            return True
        if norm(residual - left) <= MINIMUM_RTOL * norm(residual):
            return False
        at = np.clip(at + step, misfit.parameters.lower, misfit.parameters.upper)
        moved = misfit.model(at)
        if moved is None:
            return False
        model = moved
    return False


def residual_correlation(
    data: FitData,
    model: Vector,
    *,
    parameters: VariedParameters | None = None,
    noise_estimated: bool = False,
    shared: bool = False,
) -> tuple[ResidualCorrelation, CorrelatedResidualsWarning | None]:
    """Judge whether the residuals of a fit are correlated.

    The varied parameters only tell an exact fit from one with noise (`_are_rounding`): they say
    which misfit the solver's last step can leave, and how large the terms of the model are. The
    model is evaluated again only where the residuals are zero to the stationarity check.

    ``noise_estimated`` and ``shared`` add causes to the sentence of the warning (`_message`); they
    change neither the verdict nor its numbers.

    Args:
        data (FitData): The fitted data.
        model (Vector): The fitted model at the endpoint, one finite value per point.
        parameters (VariedParameters | None): The varied parameters at the endpoint; None for a
            model without one.
        noise_estimated (bool): Whether a sigma in ``data`` is one the fit estimated, equal at all
            points, and not one the user gave.
        shared (bool): Whether the fit shares a parameter between several spectra.

    Returns:
        tuple[ResidualCorrelation, CorrelatedResidualsWarning | None]: The verdict with the
            version of its level, and the warning exactly for ``correlated_residuals``.

    Examples:
        >>> import numpy as np
        >>> x = np.linspace(0.0, 1.0, 60)
        >>> y = np.sin(12.0 * x)
        >>> data = FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1")
        >>> record, warning = residual_correlation(data, np.zeros(60))
        >>> record.verdict, record.level_version
        ('correlated_residuals', 'residual-diagnostics-1')
        >>> warning.kind, round(warning.lag1, 2)
        ('correlated_residuals', 0.98)
        >>> residual_correlation(data, y)[0].verdict
        'not_tested'
    """
    used = used_points(data)
    untested = ResidualCorrelation(verdict="not_tested", level_version=LEVEL_VERSION)
    if used.size < MIN_POINTS:
        return untested, None
    _, normalised, _ = normalised_residuals(data, model, used)
    if float(np.ptp(normalised)) == 0.0:
        return untested, None
    unit = np.ones(used.size) if data.sigma is None else np.asarray(data.sigma)[used]
    y, fitted = np.asarray(data.y, dtype=np.float64)[used] / unit, model[used] / unit
    if parameters is None:
        parameters = VariedParameters(curve=lambda _: model, values=(), lower=(), upper=())
    if _are_rounding(Misfit(y=y, unit=unit, used=used, parameters=parameters), fitted):
        return untested, None
    found = ljung_box(normalised, lag_count(normalised.size))
    if not is_correlated(found, AUTOCORRELATION_ALPHA):
        return ResidualCorrelation(verdict="none_found", level_version=LEVEL_VERSION), None
    warning = CorrelatedResidualsWarning(
        level_version=LEVEL_VERSION,
        lags=found.lags,
        lag1=found.lag1,
        statistic=found.statistic,
        p_value=found.p_value,
        message=_message(found, uneven=data.sigma is None or noise_estimated, shared=shared),
    )
    record = ResidualCorrelation(verdict="correlated_residuals", level_version=LEVEL_VERSION)
    return record, warning


def untested_text(record: ResidualCorrelation | None) -> str | None:
    """Say in words that the residuals of a fit were not tested, for the doors that print text.

    Args:
        record (ResidualCorrelation | None): The verdict of the fit; None for a stored fit
            that holds no result of this test.

    Returns:
        str | None: ``not tested`` with the cases it stands for; None for a tested fit.

    Examples:
        >>> untested_text(ResidualCorrelation(verdict="none_found", level_version="1")) is None
        True
        >>> untested_text(None)
        'not tested (the stored fit holds no result of this test)'
    """
    if record is None:
        return "not tested (the stored fit holds no result of this test)"
    if record.verdict != "not_tested":
        return None
    return f"not tested (fewer than {MIN_POINTS} points, or residuals without noise)"


def is_correlated(found: LjungBox, alpha: float) -> bool:
    """Tell whether a Ljung-Box statistic says correlated: the one rule of the fit and the report.

    Args:
        found (LjungBox): The statistic.
        alpha (float): The level.

    Returns:
        bool: True if the p-value is below ``alpha``.
    """
    return found.p_value < alpha


_UNEVEN: Final = (
    "; uneven noise can cause it too, for example that of raw counts read without errors: if the "
    'values are raw counts, read them with noise="counts" and without a sigma column'
)
"""The cause that is added for data without errors.

The statistic takes the residuals as equally wide. Where a peak has much more noise than the
background, few points make up most of the statistic, and independent noise can exceed its level."""

_NOT_EQUAL: Final = (
    "; a shared parameter that is not equal in all spectra can cause it too, and then the spectrum "
    "named here need not be the one that differs: fit each spectrum alone and compare the values "
    "with their errors"
)
"""The cause that is added where spectra share a parameter.

The shared value lies between those of the spectra, nearest to the one that weighs most, so the
curve misses spectra that agree with each other as well as the one that differs."""


def _message(found: LjungBox, *, uneven: bool, shared: bool) -> str:
    """Write the warning: what was measured, what it puts in doubt and what can cause it.

    Args:
        found (LjungBox): The statistic.
        uneven (bool): Whether the user gave no errors, so the noise may differ between points.
        shared (bool): Whether the spectrum shares a parameter with others.

    Returns:
        str: One line.
    """
    return (
        f"Correlated residuals: neighbouring residuals do not look independent (lag-1 correlation "
        f"{found.lag1:.2f}, Ljung-Box p = {found.p_value:.1e}, level {LEVEL_VERSION}); the error "
        "bars assume independent noise, so they can be wrong; correlated noise or a wrong or "
        f"incomplete model can cause this pattern{_UNEVEN if uneven else ''}"
        f"{_NOT_EQUAL if shared else ''}."
    )
