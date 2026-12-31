"""Parameter correlation lens: ensembles and single fits.

Two views of how fitted parameters move together.

- An ensemble (`ParameterEnsemble`) is a set of parameter vectors of one model: the rows of
  a batch (`ensemble_from_table`). `ensemble_correlation` gives the Pearson correlation matrix and
  one marginal per parameter with Sarle's bimodality coefficient; a bimodal marginal is flagged,
  since a label switch between two peaks shows as two modes. The corner figure is drawn by
  `spectrafit.show.corner` from this value.
- A single fit (`fit_correlation`) reads the covariance its `FitResult` carries (the T0
  covariance) and gives the correlation matrix and one 1-sigma ellipse per pair of parameters
  with a sigma. A parameter with `NoSigma` gets no ellipse; unless it was fixed it raises the
  ``NO_SIGMA`` flag. No covariance at all raises ``NO_COVARIANCE`` and gives no matrix.

Nothing is refitted and nothing is stored. The bimodality threshold is 5/9 by default.
"""

import math
from typing import ClassVar, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.batch import ResultsTable
from spectrafit.fitting.types import (
    CorrelatedResidualsWarning,
    EstimateShiftWarning,
    FitResult,
    IdentifiabilityWarning,
    LowCountsWarning,
)
from spectrafit.project.uncertainty import (
    NOT_VARIED,
    Covariance,
    NoCovarianceReason,
    NoSigma,
    NoSigmaReason,
    corr,
    usable_variance,
)
from spectrafit.signal.zero import SPREAD_RTOL, Flags, Vector, zero_flags

type EnsembleSource = Literal["batch", "multistart", "mcmc"]
"""Where the members of an ensemble come from."""

type CorrelationFlag = Literal["NO_COVARIANCE", "NO_SIGMA"]
"""A flag of a single-fit correlation."""

type Matrix = tuple[tuple[float | None, ...], ...]
"""A square matrix by parameter order; None where an entry is not defined."""

BIMODALITY_THRESHOLD: Final = 5.0 / 9.0
"""Sarle's coefficient of a uniform distribution; above it a marginal is flagged bimodal."""

MIN_MEMBERS: Final = 4
"""Fewest members of an ensemble: the bimodality coefficient needs four."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class CorrelationLensError(SpectraFitError, ValueError):
    """An ensemble cannot be formed: too few members, or a member without a parameter."""


class ParameterEnsemble(BaseModel):
    """Parameter vectors of one model, one per member.

    Attributes:
        source (EnsembleSource): ``batch``, ``multistart`` or ``mcmc``.
        names (tuple[str, ...]): Qualified parameter names, unique; the column order.
        labels (tuple[str, ...]): One label per member, such as the batch row label.
        samples (tuple[tuple[float, ...], ...]): One row per member, one finite value per name.
        left_out (tuple[str, ...]): Labels of the batch rows that were not taken, such as failed
            or warned rows.
    """

    model_config = _FROZEN

    source: EnsembleSource
    names: tuple[str, ...] = Field(min_length=1)
    labels: tuple[str, ...] = Field(min_length=MIN_MEMBERS)
    samples: tuple[tuple[float, ...], ...] = Field(min_length=MIN_MEMBERS)
    left_out: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _rectangular(self) -> Self:
        """Require unique names, one label per row and one finite value per name in each row.

        Returns:
            Self: The unchanged ensemble.

        Raises:
            ValueError: If a rule is broken.
        """
        if len(set(self.names)) != len(self.names):
            message = "ensemble names must be unique"
            raise ValueError(message)
        if len(self.labels) != len(self.samples):
            message = "an ensemble needs one label per member"
            raise ValueError(message)
        width = len(self.names)
        if any(len(row) != width or not all(map(math.isfinite, row)) for row in self.samples):
            message = f"every member needs {width} finite values"
            raise ValueError(message)
        return self

    def array(self) -> npt.NDArray[np.float64]:
        """Return the samples as a members-by-parameters float64 array.

        Returns:
            npt.NDArray[np.float64]: Shape ``(len(labels), len(names))``.
        """
        return np.asarray(self.samples, dtype=np.float64)


def _is_fitted(result: FitResult) -> bool:
    """Tell whether the values of a batch row's result are fitted values.

    Args:
        result (FitResult): The row's result.

    Returns:
        bool: True if the engine reports success and no warning says more than that the
            residuals are correlated, that the estimates are shifted by a part of an error bar,
            or what the lint predicted before the fit.
    """
    harmless = CorrelatedResidualsWarning | EstimateShiftWarning | IdentifiabilityWarning
    return result.outcome.success and all(isinstance(w, harmless) for w in result.warnings)


def _has_low_counts(result: FitResult | None) -> bool:
    """Tell whether a row's fit warns that its counts are too low for their weighting.

    Args:
        result (FitResult | None): The row's result; None for a row without a fit.

    Returns:
        bool: True with a `LowCountsWarning`.
    """
    return result is not None and any(isinstance(w, LowCountsWarning) for w in result.warnings)


def ensemble_from_table(
    table: ResultsTable, *, names: tuple[str, ...] | None = None
) -> ParameterEnsemble:
    """Take the fitted values of the sound rows of a batch as an ensemble.

    A row is sound when it is ``ok``, or ``warning`` for nothing but correlated residuals or
    shifted estimates: the first puts the error bars in doubt, not the fitted values,
    and the second speaks of a shift all rows of one model share. Every other
    ``warning`` row (such as a non-stationary endpoint) and the ``failed``, ``cancelled`` and
    ``lost`` rows are left out and named in ``left_out``: their values are not fitted values.

    Args:
        table (ResultsTable): The batch.
        names (tuple[str, ...] | None): The parameters to take; None takes every parameter the
            template varies, in model order.

    Returns:
        ParameterEnsemble: Source ``batch``, one member per sound row in row order.

    Raises:
        CorrelationLensError: If fewer than `MIN_MEMBERS` rows are sound, or a name is not a
            parameter of a row.
    """
    members = [
        (row.label, result)
        for row in table.rows
        if (result := row.result) is not None and _is_fitted(result)
    ]
    taken = {label for label, _ in members}
    left_out = tuple(row.label for row in table.rows if row.label not in taken)
    if len(members) < MIN_MEMBERS:
        low = sum(_has_low_counts(row.result) for row in table.rows if row.label not in taken)
        problem = f"only {len(members)} row(s) of the batch are ok"
        problem += f"; {low} left out for low counts (low_counts)" if low else ""
        advice = "count longer or sum neighbouring points, then " if low else ""
        step = f"{advice}run a batch with at least {MIN_MEMBERS} ok rows"
        raise CorrelationLensError(problem, step)
    first = members[0][1]
    chosen = names or tuple(p.name for p in first.outcome.parameters if p.vary)
    samples: list[tuple[float, ...]] = []
    for label, result in members:
        values = {p.name: p.value for p in result.outcome.parameters}
        missing = [name for name in chosen if name not in values]
        if missing:
            problem = f"the row {label!r} has no parameter {missing[0]!r}"
            raise CorrelationLensError(problem, "name parameters of the batch template")
        samples.append(tuple(values[name] for name in chosen))
    return ParameterEnsemble(
        source="batch",
        names=chosen,
        labels=tuple(label for label, _ in members),
        samples=tuple(samples),
        left_out=left_out,
    )


class BimodalityCoefficient(BaseModel):
    """Sarle's bimodality coefficient of one marginal.

    With the sample skewness ``g`` and sample excess kurtosis ``k`` (both bias-corrected) of
    ``n`` values, ``b = (g**2 + 1) / (k + 3 (n - 1)**2 / ((n - 2)(n - 3)))``. A normal sample
    gives about 1/3, a uniform 5/9, two separated modes approach 1.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        value (float): ``b``.
        skewness (float): ``g``.
        excess_kurtosis (float): ``k``.
        threshold (float): The level the flag is judged at.
        bimodal (bool): ``value > threshold``.
    """

    METHOD_ID: ClassVar[str] = "sarle-bimodality-coefficient"

    model_config = _FROZEN

    value: float = Field(allow_inf_nan=False)
    skewness: float = Field(allow_inf_nan=False)
    excess_kurtosis: float = Field(allow_inf_nan=False)
    threshold: float = Field(gt=0.0, lt=1.0)
    bimodal: bool

    @model_validator(mode="after")
    def _flag(self) -> Self:
        """Require the flag the value and threshold give.

        Returns:
            Self: The unchanged coefficient.

        Raises:
            ValueError: If ``bimodal`` is not ``value > threshold``.
        """
        if self.bimodal != (self.value > self.threshold):
            message = "bimodal must equal value > threshold"
            raise ValueError(message)
        return self


def _without_spread(centred: Vector, values: Vector) -> Flags:
    r"""Tell which columns have no spread to rounding.

    A constant column such as 0.1 repeated has a mean that rounds, so its centred values are a
    few ulp, not exactly 0: measured, the root-mean-square :math:`r` of the centred values of a
    constant :math:`c` is at most :math:`3.8\,\varepsilon |c|` for 4 to :math:`10^6` members.
    A column has no spread when :math:`r \le 16\,\varepsilon \max_i |x_i|` (`zero_flags` with
    `SPREAD_RTOL`): the largest magnitude bounds the rounding of the mean and of each
    difference, and :math:`16\,\varepsilon` lies above the measured bound and far below any
    spread of fitted parameters. An exact ``== 0`` gave such a column a correlation and a
    bimodality coefficient of rounding noise.

    Args:
        centred (Vector): The values minus their column mean; 1-D for one
            column.
        values (Vector): The values, same shape.

    Returns:
        Flags: One flag per column (a 0-d array for 1-D input); True where the
            column has no spread. A centred square that underflows counts as no spread.
    """
    rms = np.sqrt(np.mean(centred**2, axis=0))
    return zero_flags(rms, np.max(np.abs(values), axis=0), SPREAD_RTOL)


def bimodality_coefficient(
    values: npt.ArrayLike, *, threshold: float = BIMODALITY_THRESHOLD
) -> BimodalityCoefficient | None:
    """Compute Sarle's bimodality coefficient of a sample.

    Args:
        values (npt.ArrayLike): At least `MIN_MEMBERS` finite values.
        threshold (float): The flag level; 5/9 by default.

    Returns:
        BimodalityCoefficient | None: The coefficient; None for a sample without spread.
    """
    x = np.asarray(values, dtype=np.float64)
    n = float(x.size)
    centred = x - x.mean()
    if _without_spread(centred, x):
        return None
    m2 = float(np.mean(centred**2))
    g1 = float(np.mean(centred**3)) / m2**1.5
    g2 = float(np.mean(centred**4)) / m2**2 - 3.0
    skewness = g1 * math.sqrt(n * (n - 1.0)) / (n - 2.0)
    excess = (n - 1.0) / ((n - 2.0) * (n - 3.0)) * ((n + 1.0) * g2 + 6.0)
    value = (skewness**2 + 1.0) / (excess + 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0)))
    return BimodalityCoefficient(
        value=value,
        skewness=skewness,
        excess_kurtosis=excess,
        threshold=threshold,
        bimodal=value > threshold,
    )


class Marginal(BaseModel):
    """One parameter of an ensemble on its own.

    Attributes:
        name (str): Qualified parameter name.
        mean (float): Sample mean.
        sd (float): Sample standard deviation (n - 1).
        bimodality (BimodalityCoefficient | None): None when the values have no spread.
    """

    model_config = _FROZEN

    name: str
    mean: float = Field(allow_inf_nan=False)
    sd: float = Field(ge=0.0, allow_inf_nan=False)
    bimodality: BimodalityCoefficient | None = None


class EnsembleCorrelation(BaseModel):
    """The correlation lens of an ensemble.

    Attributes:
        source (EnsembleSource): Where the members came from.
        names (tuple[str, ...]): The parameter order of the matrix.
        n_members (int): Members used.
        matrix (Matrix): Pearson correlation; None in the row and column of a parameter without
            spread (the diagonal stays 1.0 only for parameters with spread).
        marginals (tuple[Marginal, ...]): One per name, same order.
        bimodal (tuple[str, ...]): Names of the marginals flagged bimodal, in name order.
    """

    model_config = _FROZEN

    source: EnsembleSource
    names: tuple[str, ...]
    n_members: int = Field(ge=MIN_MEMBERS)
    matrix: Matrix
    marginals: tuple[Marginal, ...]
    bimodal: tuple[str, ...] = ()


def _pearson(samples: npt.NDArray[np.float64]) -> Matrix:
    """Return the Pearson correlation of the columns; None where a column has no spread.

    Args:
        samples (npt.NDArray[np.float64]): Members by parameters.

    Returns:
        Matrix: The correlation, entries clamped to [-1, 1].
    """
    centred = samples - samples.mean(axis=0)
    norms = np.sqrt(np.sum(centred**2, axis=0))
    flat = _without_spread(centred, samples)
    size = samples.shape[1]
    rows: list[tuple[float | None, ...]] = []
    for i in range(size):
        row: list[float | None] = []
        for j in range(size):
            if flat[i] or flat[j]:
                row.append(None)
                continue
            r = float(np.dot(centred[:, i], centred[:, j]) / (norms[i] * norms[j]))
            row.append(1.0 if i == j else max(-1.0, min(1.0, r)))
        rows.append(tuple(row))
    return tuple(rows)


def ensemble_correlation(
    ensemble: ParameterEnsemble, *, threshold: float = BIMODALITY_THRESHOLD
) -> EnsembleCorrelation:
    """Correlate the parameters of an ensemble and flag bimodal marginals.

    Args:
        ensemble (ParameterEnsemble): The members.
        threshold (float): The bimodality flag level; 5/9 by default.

    Returns:
        EnsembleCorrelation: Matrix, marginals and the names flagged bimodal.
    """
    samples = ensemble.array()
    marginals = tuple(
        Marginal(
            name=name,
            mean=float(samples[:, j].mean()),
            sd=float(samples[:, j].std(ddof=1)),
            bimodality=bimodality_coefficient(samples[:, j], threshold=threshold),
        )
        for j, name in enumerate(ensemble.names)
    )
    return EnsembleCorrelation(
        source=ensemble.source,
        names=ensemble.names,
        n_members=samples.shape[0],
        matrix=_pearson(samples),
        marginals=marginals,
        bimodal=tuple(
            m.name for m in marginals if m.bimodality is not None and m.bimodality.bimodal
        ),
    )


class CovarianceEllipse(BaseModel):
    """The 1-sigma ellipse of two parameters from their 2 x 2 covariance block.

    The ellipse is ``{c + v : v^T S^-1 v = 1}``: its shadow on each axis is the estimate plus or
    minus one sigma (it holds 39.3 % of a bivariate normal). ``semi_major`` and ``semi_minor`` are
    the square roots of the eigenvalues of ``S``; ``angle`` is the direction of the major axis
    from the ``x`` axis, in radians in ``(-pi/2, pi/2]``.

    Attributes:
        x_name (str): Parameter on the horizontal axis.
        y_name (str): Parameter on the vertical axis.
        x_centre (float): Fitted value of ``x_name``.
        y_centre (float): Fitted value of ``y_name``.
        var_x (float): Variance of ``x_name``, positive.
        var_y (float): Variance of ``y_name``, positive.
        cov_xy (float): Covariance of the two.
        correlation (float): ``cov_xy / (sqrt(var_x) sqrt(var_y))``, by `corr`.
        semi_major (float): Longer semi-axis.
        semi_minor (float): Shorter semi-axis, not negative.
        angle (float): Direction of the major axis.
    """

    model_config = _FROZEN

    x_name: str
    y_name: str
    x_centre: float = Field(allow_inf_nan=False)
    y_centre: float = Field(allow_inf_nan=False)
    var_x: float = Field(gt=0.0, allow_inf_nan=False)
    var_y: float = Field(gt=0.0, allow_inf_nan=False)
    cov_xy: float = Field(allow_inf_nan=False)
    correlation: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    semi_major: float = Field(gt=0.0, allow_inf_nan=False)
    semi_minor: float = Field(ge=0.0, allow_inf_nan=False)
    angle: float = Field(allow_inf_nan=False)

    def outline(self, points: int = 73) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return points on the ellipse, first and last equal.

        Args:
            points (int): Number of vertices, at least 4.

        Returns:
            tuple[tuple[float, ...], tuple[float, ...]]: ``x`` and ``y`` of the vertices.
        """
        t = np.linspace(0.0, 2.0 * math.pi, max(4, points))
        cos_a, sin_a = math.cos(self.angle), math.sin(self.angle)
        u = self.semi_major * np.cos(t)
        v = self.semi_minor * np.sin(t)
        x = self.x_centre + u * cos_a - v * sin_a
        y = self.y_centre + u * sin_a + v * cos_a
        return tuple(float(p) for p in x), tuple(float(p) for p in y)


def ellipse(
    x_name: str,
    y_name: str,
    x_centre: float,
    y_centre: float,
    block: tuple[float, float, float],
) -> CovarianceEllipse:
    """Build the 1-sigma ellipse of a 2 x 2 covariance block.

    The correlation comes from `corr`, so a variance that is not a normal positive float, or a
    block whose correlation is beyond ±1 by more than rounding (not a covariance), raises its
    `CorrelationError`.

    Args:
        x_name (str): Horizontal parameter.
        y_name (str): Vertical parameter.
        x_centre (float): Its fitted value.
        y_centre (float): Its fitted value.
        block (tuple[float, float, float]): ``(var_x, var_y, cov_xy)``, variances normal
            positive floats (`usable_variance`).

    Returns:
        CovarianceEllipse: Semi-axes from the closed-form eigenvalues of the block; the
            correlation by `corr` of the block.
    """
    var_x, var_y, cov_xy = block
    pair = Covariance(names=(x_name, y_name), matrix=((var_x, cov_xy), (cov_xy, var_y)))
    correlation = corr(pair, x_name, y_name)
    mean = (var_x + var_y) / 2.0
    radius = math.hypot((var_x - var_y) / 2.0, cov_xy)
    angle = 0.5 * math.atan2(2.0 * cov_xy, var_x - var_y)
    return CovarianceEllipse(
        x_name=x_name,
        y_name=y_name,
        x_centre=x_centre,
        y_centre=y_centre,
        var_x=var_x,
        var_y=var_y,
        cov_xy=cov_xy,
        correlation=correlation,
        semi_major=math.sqrt(mean + radius),
        semi_minor=math.sqrt(max(0.0, mean - radius)),
        angle=angle,
    )


class NoSigmaEntry(BaseModel):
    """A parameter of a single fit without a sigma, and why.

    Attributes:
        name (str): Qualified parameter name.
        reason (NoSigmaReason): The typed reason, such as ``fixed``, ``tied`` or ``at_bound``.
    """

    model_config = _FROZEN

    name: str
    reason: NoSigmaReason


class FitCorrelation(BaseModel):
    """The correlation lens of one fit, from the covariance it carries.

    Attributes:
        names (tuple[str, ...]): Parameters with a sigma, in the covariance's order; the
            matrix order.
        matrix (Matrix): Correlation by `corr`; None where the covariance has a gap or a
            variance that `usable_variance` refuses (zero or subnormal).
        ellipses (tuple[CovarianceEllipse, ...]): One per pair ``i < j`` of ``names`` whose
            block is complete, row-major.
        no_sigma (tuple[NoSigmaEntry, ...]): Parameters without a sigma, model order; never in
            an ellipse.
        no_covariance (NoCovarianceReason | None): Why the fit has no covariance, if it has
            none.
        flags (tuple[CorrelationFlag, ...]): ``NO_COVARIANCE``, then ``NO_SIGMA`` when a
            parameter that was not fixed has no sigma.
    """

    model_config = _FROZEN

    names: tuple[str, ...] = ()
    matrix: Matrix = ()
    ellipses: tuple[CovarianceEllipse, ...] = ()
    no_sigma: tuple[NoSigmaEntry, ...] = ()
    no_covariance: NoCovarianceReason | None = None
    flags: tuple[CorrelationFlag, ...] = ()


def _entry(cov: Covariance, i: int, j: int) -> float | None:
    """Return a covariance entry, the mirrored one where it is a gap.

    Args:
        cov (Covariance): The covariance.
        i (int): Row.
        j (int): Column.

    Returns:
        float | None: The entry; None if both are gaps.
    """
    entry = cov.matrix[i][j]
    return cov.matrix[j][i] if entry is None else entry


def _correlation_matrix(cov: Covariance) -> Matrix:
    """Return the correlation of a covariance with `corr`; None where it cannot be formed.

    Args:
        cov (Covariance): The covariance.

    Returns:
        Matrix: Square, in ``cov.names`` order.
    """
    rows: list[tuple[float | None, ...]] = []
    for i, a in enumerate(cov.names):
        row: list[float | None] = []
        for j, b in enumerate(cov.names):
            usable = all(usable_variance(_entry(cov, k, k)) for k in (i, j))
            row.append(corr(cov, a, b) if usable and _entry(cov, i, j) is not None else None)
        rows.append(tuple(row))
    return tuple(rows)


def _ellipses(cov: Covariance, estimates: dict[str, float]) -> tuple[CovarianceEllipse, ...]:
    """Return the 1-sigma ellipse of every pair with a complete block of usable variances.

    Args:
        cov (Covariance): The covariance.
        estimates (dict[str, float]): Fitted value by name.

    Returns:
        tuple[CovarianceEllipse, ...]: Row-major over ``i < j``.
    """
    found: list[CovarianceEllipse] = []
    size = len(cov.names)
    for i in range(size):
        for j in range(i + 1, size):
            var_x, var_y, cov_xy = _entry(cov, i, i), _entry(cov, j, j), _entry(cov, i, j)
            if not (usable_variance(var_x) and usable_variance(var_y)) or cov_xy is None:
                continue
            a, b = cov.names[i], cov.names[j]
            found.append(ellipse(a, b, estimates[a], estimates[b], (var_x, var_y, cov_xy)))
    return tuple(found)


def fit_correlation(result: FitResult) -> FitCorrelation:
    """Read the correlation and the covariance ellipses of one fit.

    Args:
        result (FitResult): The fit; its T0 uncertainty is read, nothing is recomputed.

    Returns:
        FitCorrelation: The matrix and ellipses of the parameters with a sigma, the parameters
            without one, and the flags.
    """
    uncertainty = result.uncertainty
    no_sigma = tuple(
        NoSigmaEntry(name=p.name, reason=p.sigma.reason)
        for p in uncertainty.parameters
        if isinstance(p.sigma, NoSigma)
    )
    flags: list[CorrelationFlag] = []
    cov = uncertainty.covariance
    if not isinstance(cov, Covariance):
        flags.append("NO_COVARIANCE")
    if any(entry.reason not in NOT_VARIED for entry in no_sigma):
        flags.append("NO_SIGMA")
    if not isinstance(cov, Covariance):
        return FitCorrelation(no_sigma=no_sigma, no_covariance=cov.reason, flags=tuple(flags))
    estimates = {p.name: p.estimate for p in uncertainty.parameters}
    without = {entry.name for entry in no_sigma}
    names = tuple(name for name in cov.names if name not in without)
    if not names:
        return FitCorrelation(no_sigma=no_sigma, flags=tuple(flags))
    kept = [cov.names.index(name) for name in names]
    sub = Covariance(names=names, matrix=tuple(tuple(cov.matrix[i][j] for j in kept) for i in kept))
    return FitCorrelation(
        names=names,
        matrix=_correlation_matrix(sub),
        ellipses=_ellipses(sub, estimates),
        no_sigma=no_sigma,
        flags=tuple(flags),
    )
