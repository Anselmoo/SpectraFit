"""Residual diagnostics of a fit: Q-Q numbers, normality, autocorrelation, flags.

`residual_diagnostics` reads a stored `FitResult`, forms its normalised residuals
(`residual_vector`) and returns a `ResidualDiagnostics`: the normal Q-Q pairs, the Jarque-Bera
normality statistic, the Ljung-Box autocorrelation statistic with the lag-1 autocorrelation, and
the flags the versioned `DiagnosticThresholds` give. Every fit gets the section, converged or
not: when the residuals cannot be formed or tested the section says ``not_available`` with a
typed reason instead of numbers.

The lens stores no verdict. A flag is recomputed from the stored result at every call, so a new
threshold version re-evaluates a stored run without rewriting it. The Ljung-Box
statistic, its level and the version are those of `spectrafit.fitting.autocorrelation`, which
judges every fit and warns `correlated_residuals`, so flag and warning agree under one
version. The Jarque-Bera tail is a closed form in `math` (scipy is a test oracle only):
``p = exp(-JB / 2)``, the chi-squared tail with two degrees of freedom.

The significance levels 0.005, the lag rule ``min(10, n // 5)`` and the 21 Q-Q pairs are defaults.
The tests ask for at most 3 % false alarms on fits with white noise and for at least 90 % of the
fits with correlated noise to be found.
"""

import math
from statistics import NormalDist
from typing import ClassVar, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.assess.lenses._residuals import (
    MIN_POINTS,
    ModelNotFiniteError,
    Normalisation,
    NoScaleError,
    TooFewPointsError,
    residual_vector,
)
from spectrafit.errors import SpectraFitError
from spectrafit.fitting.autocorrelation import (
    AUTOCORRELATION_ALPHA,
    LEVEL_VERSION,
    MAX_LAGS,
    LjungBox,
    is_correlated,
    lag_count,
    ljung_box,
)
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.types import FitResult

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type ResidualFlag = Literal["UNWEIGHTED", "NON_NORMAL", "AUTOCORRELATED"]
"""A diagnostic flag: no sigma, a normality test below its level, or autocorrelation."""

type NotAvailableReason = Literal[
    "too_few_points",
    "model_not_finite",
    "no_scale",
    "evaluation_refused",
    "constant_residuals",
    "rounding_residuals",
]
"""Why a fit has no residual statistics."""

NORMALITY_ALPHA: Final = 0.005
"""``NON_NORMAL`` is raised when the Jarque-Bera p-value is below it."""

QQ_PAIRS: Final = 21
"""Most Q-Q pairs a section keeps; the maximum deviation is taken over every point."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class DiagnosticThresholds(BaseModel):
    """The versioned levels the residual flags are judged at.

    A changed level is a new ``version``; the stored run is never rewritten, the section is
    recomputed under the version given.

    Attributes:
        version (str): Identifies this set of levels; recorded in every section.
        normality_alpha (float): ``NON_NORMAL`` when the Jarque-Bera p-value is below it.
        autocorrelation_alpha (float): ``AUTOCORRELATED`` when the Ljung-Box p-value is below
            it.
        max_lags (int): Most lags of the Ljung-Box statistic.
        status (Literal['provisional']): The levels may change with a new version.
    """

    model_config = _FROZEN

    version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$", max_length=64)
    normality_alpha: float = Field(gt=0.0, lt=1.0)
    autocorrelation_alpha: float = Field(gt=0.0, lt=1.0)
    max_lags: int = Field(default=MAX_LAGS, ge=1, le=100)
    status: Literal["provisional"] = "provisional"

    @model_validator(mode="after")
    def _version_names_its_levels(self) -> Self:
        """Refuse other levels under the version every fit is judged at.

        A fit stores its verdict with the version of its level, so one version with
        two levels would let a report contradict the fit under the same name.

        Returns:
            Self: The unchanged levels.

        Raises:
            ValueError: If ``version`` is `LEVEL_VERSION` and a level is not its own.
        """
        levels = (self.normality_alpha, self.autocorrelation_alpha, self.max_lags)
        if self.version == LEVEL_VERSION and levels != (
            NORMALITY_ALPHA,
            AUTOCORRELATION_ALPHA,
            MAX_LAGS,
        ):
            message = f"{LEVEL_VERSION} has its own levels: give other levels another version"
            raise ValueError(message)
        return self


DEFAULT_THRESHOLDS: Final = DiagnosticThresholds(
    version=LEVEL_VERSION,
    normality_alpha=NORMALITY_ALPHA,
    autocorrelation_alpha=AUTOCORRELATION_ALPHA,
)
"""The current levels: 0.5 % for both tests, at most ten lags."""


class JarqueBera(BaseModel):
    """The Jarque-Bera normality statistic of a residual sequence.

    With the biased sample skewness ``S`` and excess kurtosis ``K`` of ``n`` values,
    ``JB = n / 6 * (S**2 + K**2 / 4)``; under normality it is asymptotically chi-squared with two
    degrees of freedom, whose tail is ``exp(-JB / 2)``.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        statistic (float): ``JB``, not negative.
        skewness (float): ``S``.
        excess_kurtosis (float): ``K``.
        p_value (float): ``exp(-JB / 2)``.
    """

    METHOD_ID: ClassVar[str] = "jarque-bera-normality"

    model_config = _FROZEN

    statistic: float = Field(ge=0.0, allow_inf_nan=False)
    skewness: float = Field(allow_inf_nan=False)
    excess_kurtosis: float = Field(allow_inf_nan=False)
    p_value: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


def jarque_bera(values: npt.ArrayLike) -> JarqueBera:
    """Compute the Jarque-Bera statistic of a sequence with spread.

    Args:
        values (npt.ArrayLike): At least `MIN_POINTS` finite values, not all equal.

    Returns:
        JarqueBera: Statistic, moments and p-value.
    """
    x = np.asarray(values, dtype=np.float64)
    centred = x - x.mean()
    m2 = float(np.mean(centred**2))
    skewness = float(np.mean(centred**3)) / m2**1.5
    excess = float(np.mean(centred**4)) / m2**2 - 3.0
    statistic = x.size / 6.0 * (skewness**2 + excess**2 / 4.0)
    return JarqueBera(
        statistic=statistic,
        skewness=skewness,
        excess_kurtosis=excess,
        p_value=math.exp(-statistic / 2.0),
    )


class QQPair(BaseModel):
    """One point of a normal Q-Q plot.

    Attributes:
        theoretical (float): Standard normal quantile at ``(i - 0.5) / n``.
        sample (float): The ``i``-th smallest normalised residual.
    """

    model_config = _FROZEN

    theoretical: float = Field(allow_inf_nan=False)
    sample: float = Field(allow_inf_nan=False)


class ResidualDiagnostics(BaseModel):
    """The residual section of every fit report.

    Attributes:
        status (Literal['computed', 'not_available']): Whether there are statistics.
        reason (NotAvailableReason | None): Why not, for ``not_available``; else None.
        normalised (Normalisation): ``sigma``, or ``by_rms`` for a fit without sigma.
        n_points (int): Residuals tested; 0 when not available.
        qq (tuple[QQPair, ...]): Up to `QQ_PAIRS` Q-Q pairs at evenly spaced ranks, both ends
            included, in rank order; empty when not available.
        qq_max_deviation (float | None): Largest ``|sample - theoretical|`` over every point.
        normality (JarqueBera | None): The normality test.
        autocorrelation (LjungBox | None): The autocorrelation test.
        thresholds (DiagnosticThresholds): The levels the flags were judged at.
        flags (tuple[ResidualFlag, ...]): Raised flags in the order ``UNWEIGHTED``,
            ``NON_NORMAL``, ``AUTOCORRELATED``.
    """

    model_config = _FROZEN

    status: Literal["computed", "not_available"]
    reason: NotAvailableReason | None = None
    normalised: Normalisation
    n_points: int = Field(ge=0)
    qq: tuple[QQPair, ...] = ()
    qq_max_deviation: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    normality: JarqueBera | None = None
    autocorrelation: LjungBox | None = None
    thresholds: DiagnosticThresholds
    flags: tuple[ResidualFlag, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require numbers exactly when computed, and the flags the numbers and levels give.

        Returns:
            Self: The unchanged section.

        Raises:
            ValueError: If a rule is broken.
        """
        computed = self.status == "computed"
        parts = (self.normality, self.autocorrelation, self.qq_max_deviation)
        if computed != all(part is not None for part in parts) or computed == bool(
            self.reason is not None
        ):
            message = "a computed section has every statistic and no reason, else a reason only"
            raise ValueError(message)
        if computed != bool(self.qq) or (computed and self.n_points < MIN_POINTS):
            message = "Q-Q pairs and points are given exactly when the section is computed"
            raise ValueError(message)
        expected = flags_of(self.normalised, self.normality, self.autocorrelation, self.thresholds)
        if self.flags != expected:
            message = f"flags {self.flags} do not follow from the statistics and thresholds"
            raise ValueError(message)
        return self


def flags_of(
    normalised: Normalisation,
    normality: JarqueBera | None,
    autocorrelation: LjungBox | None,
    thresholds: DiagnosticThresholds,
) -> tuple[ResidualFlag, ...]:
    """Derive the flags from the statistics and the levels; the one rule of every section.

    Args:
        normalised (Normalisation): ``by_rms`` raises ``UNWEIGHTED``.
        normality (JarqueBera | None): ``NON_NORMAL`` when its p-value is below the level.
        autocorrelation (LjungBox | None): ``AUTOCORRELATED`` when its p-value is below the level.
        thresholds (DiagnosticThresholds): The levels.

    Returns:
        tuple[ResidualFlag, ...]: The raised flags in their fixed order.
    """
    raised: list[ResidualFlag] = []
    if normalised == "by_rms":
        raised.append("UNWEIGHTED")
    if normality is not None and normality.p_value < thresholds.normality_alpha:
        raised.append("NON_NORMAL")
    if autocorrelation is not None and is_correlated(
        autocorrelation, thresholds.autocorrelation_alpha
    ):
        raised.append("AUTOCORRELATED")
    return tuple(raised)


def _ranks(n: int, kept: int) -> list[int]:
    """Return ``kept`` ranks of ``n`` evenly spaced, both ends included, in integer arithmetic.

    Args:
        n (int): Points, at least `MIN_POINTS`.
        kept (int): Ranks to keep, 2 to ``n``.

    Returns:
        list[int]: Rank ``j`` is ``j (n - 1) / (kept - 1)`` rounded half up; ascending, distinct.
    """
    span = kept - 1
    return [(j * (n - 1) + span // 2) // span for j in range(kept)]


def _qq(values: Vector) -> tuple[tuple[QQPair, ...], float]:
    """Return the kept Q-Q pairs and the largest deviation over every point.

    Args:
        values (Vector): The normalised residuals.

    Returns:
        tuple[tuple[QQPair, ...], float]: Up to `QQ_PAIRS` pairs and ``max |sample - theory|``.
    """
    ordered = np.sort(values)
    n = ordered.size
    normal = NormalDist()
    theory = np.asarray([normal.inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
    ranks = _ranks(n, min(n, QQ_PAIRS))
    pairs = tuple(QQPair(theoretical=float(theory[i]), sample=float(ordered[i])) for i in ranks)
    return pairs, float(np.max(np.abs(ordered - theory)))


def _not_available(
    reason: NotAvailableReason, normalised: Normalisation, thresholds: DiagnosticThresholds
) -> ResidualDiagnostics:
    """Build the section of a fit whose residuals cannot be tested.

    Args:
        reason (NotAvailableReason): Why.
        normalised (Normalisation): How the residuals would have been scaled.
        thresholds (DiagnosticThresholds): The levels.

    Returns:
        ResidualDiagnostics: A ``not_available`` section; ``UNWEIGHTED`` still raised without
            sigma.
    """
    return ResidualDiagnostics(
        status="not_available",
        reason=reason,
        normalised=normalised,
        n_points=0,
        thresholds=thresholds,
        flags=flags_of(normalised, None, None, thresholds),
    )


def _without_noise(result: FitResult, values: Vector) -> NotAvailableReason | None:
    """Tell why residuals that could be formed hold no noise to test.

    Args:
        result (FitResult): The fit, with the verdict it was stored with.
        values (Vector): Its normalised residuals.

    Returns:
        NotAvailableReason | None: ``constant_residuals`` if they are all equal,
            ``rounding_residuals`` if the fit found itself exact (``not_tested``); None if they
            can be tested, as for a fit without a verdict.
    """
    if float(np.ptp(values)) == 0.0:
        return "constant_residuals"
    judged = result.residual_correlation
    if judged is not None and judged.verdict == "not_tested":
        return "rounding_residuals"
    return None


def residual_diagnostics(
    result: FitResult,
    *,
    engine: Engine | None = None,
    thresholds: DiagnosticThresholds = DEFAULT_THRESHOLDS,
) -> ResidualDiagnostics:
    """Diagnose the residuals of a stored fit; the stored result is not changed.

    Args:
        result (FitResult): The fit, converged or not.
        engine (Engine | None): Evaluates the model; None uses spectrafit-core.
        thresholds (DiagnosticThresholds): The versioned levels of the flags.

    Returns:
        ResidualDiagnostics: The computed section, or ``not_available`` with the reason when
            fewer than `MIN_POINTS` points are unmasked, the model is not finite or cannot be
            evaluated for the stored values, a fit without sigma has no residual at all, the
            residuals are all equal (``constant_residuals``), or the fit is exact, so that they
            are only rounding (``rounding_residuals``, the fit's own ``not_tested``).
    """
    normalised: Normalisation = "sigma" if result.request.data.sigma is not None else "by_rms"
    try:
        vector = residual_vector(result, engine=engine)
    except TooFewPointsError:
        return _not_available("too_few_points", normalised, thresholds)
    except ModelNotFiniteError:
        return _not_available("model_not_finite", normalised, thresholds)
    except NoScaleError:
        return _not_available("no_scale", normalised, thresholds)
    except SpectraFitError:
        return _not_available("evaluation_refused", normalised, thresholds)
    values = vector.array()
    untested = _without_noise(result, values)
    if untested is not None:
        return _not_available(untested, normalised, thresholds)
    pairs, deviation = _qq(values)
    normality = jarque_bera(values)
    autocorrelation = ljung_box(values, lag_count(vector.n, thresholds.max_lags))
    return ResidualDiagnostics(
        status="computed",
        normalised=vector.normalised,
        n_points=vector.n,
        qq=pairs,
        qq_max_deviation=deviation,
        normality=normality,
        autocorrelation=autocorrelation,
        thresholds=thresholds,
        flags=flags_of(vector.normalised, normality, autocorrelation, thresholds),
    )
