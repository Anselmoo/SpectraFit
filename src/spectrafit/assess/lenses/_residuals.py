"""Residuals of a fit, shared by the residual lenses.

`residual_vector` evaluates the fitted model with an `Engine` (spectrafit-core by default) and
returns data minus model at the points the fit used: masked points are left out, as the engine
left them out of the residual sum. The points are put in ascending ``x`` order (stable), so a
lag of one is the neighbouring point on the axis whatever order the data were given in; two
points either side of a masked gap become neighbours.

Normalisation. A fit with sigma gives ``(y - model) / sigma``, labelled ``normalised="sigma"``;
their sum of squares is the engine's weighted χ². A fit without sigma has no noise scale of its
own: its residuals are divided by their root mean square ``sqrt(mean(r**2))`` and labelled
``normalised="by_rms"``, so their mean square is exactly one.

`runs_test` is the Wald-Wolfowitz runs test on the signs of a residual sequence: too few runs
mean neighbouring residuals share a sign (a structured or correlated misfit). No statistic here
stores anything: every number is recomputed from the stored `FitResult`.
"""

import math
from typing import ClassVar, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.autocorrelation import MIN_POINTS, normalised_residuals, used_points
from spectrafit.fitting.engine import Engine, default_engine
from spectrafit.fitting.types import FitResult

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Normalisation = Literal["sigma", "by_rms"]
"""How residuals were scaled: by the data's sigma, or by their own root mean square."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class ResidualError(SpectraFitError, ValueError):
    """A sequence cannot be tested.

    Raised by the runs test for a value that is not finite, fewer than two non-zero values or
    only one sign.
    """


class TooFewPointsError(SpectraFitError, ValueError):
    """Fewer than `MIN_POINTS` points of the fit are unmasked, so there are no residuals."""


class ModelNotFiniteError(SpectraFitError, ValueError):
    """The fitted model is not finite at a point the fit used, so there are no residuals."""


class NoScaleError(SpectraFitError, ValueError):
    """Every residual of a fit without sigma is zero, so there is no scale to normalise by."""


class ResidualVector(BaseModel):
    """Residuals of one fit at the points it used, in ascending ``x`` order.

    Attributes:
        indices (tuple[NonNegativeInt, ...]): Index of each point in the fit's data.
        x (tuple[float, ...]): Abscissa of each point, ascending.
        raw (tuple[float, ...]): ``y - model`` in the units of ``y``.
        values (tuple[float, ...]): The normalised residuals: ``raw / sigma`` or ``raw / rms``.
        normalised (Normalisation): ``sigma`` when the data had sigma, else ``by_rms``.
        rms (float | None): The root mean square ``raw`` was divided by; None with sigma.
    """

    model_config = _FROZEN

    indices: tuple[NonNegativeInt, ...] = Field(min_length=MIN_POINTS)
    x: tuple[float, ...] = Field(min_length=MIN_POINTS)
    raw: tuple[float, ...] = Field(min_length=MIN_POINTS)
    values: tuple[float, ...] = Field(min_length=MIN_POINTS)
    normalised: Normalisation
    rms: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require equal lengths, finite numbers and an ``rms`` exactly for ``by_rms``.

        Returns:
            Self: The unchanged vector.

        Raises:
            ValueError: If a rule is broken.
        """
        size = len(self.indices)
        if any(len(part) != size for part in (self.x, self.raw, self.values)):
            message = "indices, x, raw and values must have one entry per point"
            raise ValueError(message)
        if not all(math.isfinite(v) for part in (self.x, self.raw, self.values) for v in part):
            message = "residuals must be finite"
            raise ValueError(message)
        if (self.rms is None) != (self.normalised == "sigma"):
            message = "rms is given exactly when the residuals are normalised by_rms"
            raise ValueError(message)
        return self

    @property
    def n(self) -> int:
        """Number of points.

        Returns:
            int: The length of the vector.
        """
        return len(self.values)

    def array(self) -> Vector:
        """Return the normalised residuals as a float64 array.

        Returns:
            Vector: ``values`` in point order.
        """
        return np.asarray(self.values, dtype=np.float64)


def _used(result: FitResult) -> npt.NDArray[np.intp]:
    """Return the indices of the unmasked points in ascending ``x`` order (`used_points`).

    Args:
        result (FitResult): The fit.

    Returns:
        npt.NDArray[np.intp]: The indices.

    Raises:
        TooFewPointsError: If fewer than `MIN_POINTS` points are unmasked.
    """
    used = used_points(result.request.data)
    if used.size < MIN_POINTS:
        problem = f"only {used.size} unmasked point(s) are left in the fit"
        raise TooFewPointsError(problem, f"unmask points: residuals need at least {MIN_POINTS}")
    return used


def residual_vector(result: FitResult, *, engine: Engine | None = None) -> ResidualVector:
    """Form the residuals of a fit from its stored request and fitted values.

    Args:
        result (FitResult): The fit; nothing in it is changed.
        engine (Engine | None): Evaluates the model at the fitted values; None uses
            spectrafit-core.

    Returns:
        ResidualVector: Data minus model at the unmasked points in ascending ``x`` order,
            normalised by sigma when the data have it and by the root mean square otherwise.

    Raises:
        TooFewPointsError: If fewer than `MIN_POINTS` points are unmasked.
        ModelNotFiniteError: If the model is not finite at a used point.
        NoScaleError: If there is no sigma and every residual is zero.
    """  # noqa: DOC502  # TooFewPointsError is raised by _used
    used = _used(result)
    request = result.request
    values = {parameter.name: parameter.value for parameter in result.outcome.parameters}
    evaluator = default_engine() if engine is None else engine
    model = np.asarray(evaluator.evaluate(request.model, request.data, values), dtype=np.float64)
    fitted = model[used]
    if not bool(np.all(np.isfinite(fitted))):
        problem = "the fitted model is not finite at a point the fit used"
        raise ModelNotFiniteError(problem, "refit with bounds that keep the model finite")
    raw, scaled, rms = normalised_residuals(request.data, model, used)
    if rms == 0.0:
        problem = "every residual is zero and the data have no sigma, so there is no scale"
        raise NoScaleError(problem, "give the data a sigma, or check that the fit is not exact")
    return _vector(
        result,
        used,
        raw=raw,
        scaled=scaled,
        normalised="sigma" if rms is None else "by_rms",
        rms=rms,
    )


def _vector(  # noqa: PLR0913  # the parts of one vector, one argument each
    result: FitResult,
    used: npt.NDArray[np.intp],
    *,
    raw: Vector,
    scaled: Vector,
    normalised: Normalisation,
    rms: float | None,
) -> ResidualVector:
    """Assemble a `ResidualVector`.

    Args:
        result (FitResult): The fit, for the abscissa.
        used (npt.NDArray[np.intp]): Indices of the used points, ascending ``x``.
        raw (Vector): ``y - model`` at those points.
        scaled (Vector): The normalised residuals.
        normalised (Normalisation): The label of the scaling.
        rms (float | None): The root mean square for ``by_rms``.

    Returns:
        ResidualVector: The vector.
    """
    x = np.asarray(result.request.data.x, dtype=np.float64)[used]
    return ResidualVector(
        indices=tuple(int(i) for i in used),
        x=tuple(float(v) for v in x),
        raw=tuple(float(v) for v in raw),
        values=tuple(float(v) for v in scaled),
        normalised=normalised,
        rms=rms,
    )


class RunsTest(BaseModel):
    """The Wald-Wolfowitz runs test on the signs of a sequence (zeros left out).

    With ``n_positive`` and ``n_negative`` signs and ``n = n_positive + n_negative``, the
    expected number of runs of a random order is ``2 n+ n- / n + 1`` with variance
    ``2 n+ n- (2 n+ n- - n) / (n**2 (n - 1))``; ``z`` is the standardised run count (no
    continuity correction) and ``p_value`` its two-sided normal tail. A negative ``z`` means too
    few runs: neighbours share a sign.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        n_positive (int): Values above zero.
        n_negative (int): Values below zero.
        runs (int): Maximal blocks of one sign.
        expected (float): Expected number of runs of a random order.
        z (float): ``(runs - expected) / sd``.
        p_value (float): ``erfc(|z| / sqrt(2))``.
    """

    METHOD_ID: ClassVar[str] = "wald-wolfowitz-runs-test"

    model_config = _FROZEN

    n_positive: int = Field(ge=1)
    n_negative: int = Field(ge=1)
    runs: int = Field(ge=1)
    expected: float = Field(gt=0.0, allow_inf_nan=False)
    z: float = Field(allow_inf_nan=False)
    p_value: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


def runs_test(values: npt.ArrayLike) -> RunsTest:
    """Run the Wald-Wolfowitz runs test on the signs of a sequence, in the given order.

    Args:
        values (npt.ArrayLike): The sequence, such as `ResidualVector.values`; exact zeros are
            left out.

    Returns:
        RunsTest: Counts, the standardised run count and its two-sided p-value.

    Raises:
        ResidualError: If fewer than two non-zero values or only one sign remain, or a value
            is not finite.
    """
    sequence = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(sequence))):
        problem = "the sequence has a value that is not finite"
        raise ResidualError(problem, "pass finite residuals")
    signs = np.sign(sequence[sequence != 0.0])
    n_positive = int(np.sum(signs > 0))
    n_negative = int(np.sum(signs < 0))
    if n_positive == 0 or n_negative == 0:
        problem = f"the sequence has {n_positive} positive and {n_negative} negative values"
        raise ResidualError(problem, "a runs test needs values of both signs")
    runs = 1 + int(np.count_nonzero(signs[1:] != signs[:-1]))
    n = n_positive + n_negative
    product = 2.0 * n_positive * n_negative
    expected = product / n + 1.0
    variance = product * (product - n) / (n * n * (n - 1.0))
    z = (runs - expected) / math.sqrt(variance) if variance > 0.0 else 0.0
    return RunsTest(
        n_positive=n_positive,
        n_negative=n_negative,
        runs=runs,
        expected=expected,
        z=z,
        p_value=min(1.0, math.erfc(abs(z) / math.sqrt(2.0))),
    )
