"""Stored covariance and the frozen uncertainty contract.

The covariance is stored next to the parameters it belongs to, so a correlation
``corr(q1, q2)`` can be computed on demand instead of being formatted into a table. An entry
is None where the engine gave no value (a parameter it held fixed or could not estimate).

Every uncertainty method returns one `UncertaintyResult`: per parameter a `Sigma` or the typed
reason there is none (`NoSigma`), intervals, the method's diagnostics and a persisted `Verdict`.
An `IntervalEstimate` at any level follows from a result by `as_interval_estimate`.

Every union here is read by a callable discriminator: the stored form leaves default values
out (`dump_body`), so a defaulted ``kind`` tag is not written, and the branch is inferred from
the field that only it has. An explicit ``kind`` is honoured.
"""

import difflib
import functools
import itertools
import math
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from statistics import NormalDist
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self, TypeGuard, assert_never

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_validator,
    model_validator,
)

from spectrafit.errors import SpectraFitError, close_names, shorten
from spectrafit.project.metadata import MAX_SAFE_INTEGER

METHOD_ID: Final = "student-t-quantile"
"""Identifier of the method `coverage_quantile`."""

_ROUNDING: Final = 1e-9
"""Most that a computed correlation may exceed one in magnitude before it is refused."""


SMALLEST_NORMAL_VARIANCE: Final = sys.float_info.min
r"""Least variance `corr` takes: the smallest normal float64, :math:`2^{-1022}`.

Below it a float is subnormal: its spacing is a fixed :math:`2^{-1074}`, so a stored entry
:math:`v` carries a relative rounding up to :math:`2^{-1075} / v`, not :math:`2^{-53}`. A
covariance whose products underflowed is then not positive semi-definite in floating point:
measured, factors 4.8e-161 and 8.3e-159 store the variance 2.28e-321 and give
:math:`r^2 = 1.00089` exactly from the stored entries. Such a variance is refused like a zero
one. With both variances at least this value, :math:`\sqrt{v_i}\sqrt{v_j}` neither underflows
nor overflows, and each product that underflowed while the entries were computed adds at most
:math:`2^{-1075}`, that is :math:`2^{-53}` relative to :math:`\sqrt{v_i v_j} \ge 2^{-1022}`;
for a covariance of :math:`n` terms `corr` stays within about :math:`n\,\varepsilon` of the
correlation the stored entries stand for, far inside the 1e-9 it clamps.
"""


def usable_variance(variance: float | None) -> TypeGuard[float]:
    """Tell whether a stored variance can enter a correlation.

    Args:
        variance (float | None): A diagonal entry of a covariance; None for a gap.

    Returns:
        TypeGuard[float]: True when it is at least `SMALLEST_NORMAL_VARIANCE`; False for a
            gap, zero, a negative or a subnormal value.

    Examples:
        >>> usable_variance(1.0), usable_variance(0.0), usable_variance(1e-320)
        (True, False, False)
    """
    return variance is not None and variance >= SMALLEST_NORMAL_VARIANCE


class CorrelationError(SpectraFitError):
    """An entry of a stored covariance, or a correlation from it, cannot be given."""


SYMMETRY_REL: Final = 1e-9
"""Relative tolerance of mirrored entries; asymmetry would make `corr` depend on the order."""


class Covariance(BaseModel):
    """Covariance matrix of named parameters, row and column order given by ``names``.

    Attributes:
        names (tuple[str, ...]): Qualified parameter names; unique; the matrix order.
        matrix (tuple[tuple[float | None, ...], ...]): Square, ``len(names)`` rows; finite
            entries or None; diagonal entries not negative.

    Examples:
        >>> Covariance(names=("a",), matrix=((4.0,),)).matrix[0][0]
        4.0
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    names: tuple[str, ...] = Field(min_length=1)
    matrix: tuple[tuple[float | None, ...], ...]

    @field_validator("matrix")
    @classmethod
    def _positive_zero(
        cls, matrix: tuple[tuple[float | None, ...], ...]
    ) -> tuple[tuple[float | None, ...], ...]:
        """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

        Args:
            matrix (tuple[tuple[float | None, ...], ...]): The matrix as validated.

        Returns:
            tuple[tuple[float | None, ...], ...]: The same entries, negative zeros made positive.
        """
        return tuple(tuple(None if v is None else v + 0.0 for v in row) for row in matrix)

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        """Require unique names, a square, finite, symmetric matrix with no negative diagonal.

        Two mirrored entries that are both given must agree to `SYMMETRY_REL`; None stays a gap.

        Returns:
            Self: The unchanged covariance.

        Raises:
            ValueError: If a rule is broken.
        """
        if len(set(self.names)) != len(self.names):
            message = "covariance names must be unique"
            raise ValueError(message)
        size = len(self.names)
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            message = f"covariance matrix must be {size} x {size}"
            raise ValueError(message)
        for i, row in enumerate(self.matrix):
            for j, entry in enumerate(row):
                if entry is not None and not math.isfinite(entry):
                    message = f"covariance entry ({i}, {j}) is not finite"
                    raise ValueError(message)
            diagonal = row[i]
            if diagonal is not None and diagonal < 0:
                message = f"covariance diagonal entry {i} is negative"
                raise ValueError(message)
        for i in range(size):
            for j in range(i + 1, size):
                a, b = self.matrix[i][j], self.matrix[j][i]
                if (
                    a is not None
                    and b is not None
                    and abs(a - b) > SYMMETRY_REL * max(abs(a), abs(b))
                ):
                    message = f"covariance entries ({i}, {j}) and ({j}, {i}) differ: {a} != {b}"
                    raise ValueError(message)
        return self

    def entry(self, q1: str, q2: str) -> float | None:
        """Return the covariance of two quantities, or the variance of one, by name.

        The matrix has the order of ``names``, which need not be the order of the parameters
        beside it, so a read by position can take the wrong entry.

        Args:
            q1 (str): First quantity, a name in ``names``.
            q2 (str): Second quantity, a name in ``names``; the same one gives its variance.

        Returns:
            float | None: The entry in row ``q1`` and column ``q2``, or the mirrored one where that
                is a gap; None where both are, so the method gave no value for the pair. None too
                where the variance of either is exactly zero: such a parameter was held on a
                bound or the method found no scatter, and its stored zeros do not say that it
                is known exactly. ``sigmas.of(name)`` of the fit gives the reason.

        Raises:
            CorrelationError: If a name is not in the covariance, as that of a fixed or tied
                parameter; a name that may be mistyped is answered with the ones close to it.

        Examples:
            >>> Covariance(names=("a", "b"), matrix=((4.0, 1.0), (1.0, 9.0))).entry("b", "a")
            1.0
        """  # noqa: DOC502  # raised by _position
        i, j = _position(self, q1), _position(self, q2)
        if 0.0 in {self.matrix[i][i], self.matrix[j][j]}:
            return None
        given = self.matrix[i][j]
        return self.matrix[j][i] if given is None else given


_TYPO_RATIO: Final = 0.75
"""How alike two parameter names of one component are when one may be a typo of the other.

``sigm`` and ``sigma`` reach 0.89, ``gamma`` and ``sigma``, both right, only 0.6."""


def _instead_of(name: str, known: Sequence[str]) -> str:
    """Give the next step for a name that is not in a covariance.

    A covariance does not know the model, so a name ``<component>.<parameter>`` may be right and
    belong to a fixed or tied parameter. The parameter of another component is never offered for
    it, and one of the same component only if the parameter name looks mistyped.

    Args:
        name (str): The name as the caller wrote it.
        known (Sequence[str]): The names in the covariance.

    Returns:
        str: The next step, true whether the name exists in the model or not.
    """
    component, dot, parameter = name.rpartition(".")
    if not dot:
        plain = "use one of the parameter names the covariance was stored with"
        return close_names(name, known, otherwise=plain)
    step = (
        "only free parameters have a covariance; sigmas.of(name) of the fit says why one has none"
    )
    parts = [each.rpartition(".") for each in known]
    if parameter in {part[2] for part in parts}:
        return step
    own = {part[2]: each for each, part in zip(known, parts, strict=True) if part[0] == component}
    close = difflib.get_close_matches(parameter, own, n=1, cutoff=_TYPO_RATIO)
    return f"{step}. If the name is mistyped, use {shorten(own[close[0]])}" if close else step


def _position(cov: Covariance, name: str) -> int:
    """Return the row and column of a quantity.

    Args:
        cov (Covariance): The covariance.
        name (str): The quantity name.

    Returns:
        int: Index of ``name`` in ``cov.names``.

    Raises:
        CorrelationError: If the name is not in the covariance.
    """
    if name not in cov.names:
        problem = f"{shorten(name)} is not in the covariance"
        raise CorrelationError(problem, _instead_of(name, cov.names))
    return cov.names.index(name)


def _variance(cov: Covariance, index: int, name: str) -> float:
    """Return the variance of one quantity.

    Args:
        cov (Covariance): The covariance.
        index (int): Position of the quantity in ``cov.names``.
        name (str): The quantity name, for the message.

    Returns:
        float: The diagonal entry, a normal positive float.

    Raises:
        CorrelationError: If the entry is missing, not positive, or subnormal
            (`SMALLEST_NORMAL_VARIANCE`).
    """
    variance = cov.matrix[index][index]
    if variance is None or variance <= 0.0:
        problem = f"the variance of {shorten(name)} is missing or not positive"
        raise CorrelationError(problem, "fit with that parameter free, or leave it out")
    if not usable_variance(variance):
        problem = (
            f"the variance of {shorten(name)} is below the smallest normal float "
            "and has lost its relative precision"
        )
        raise CorrelationError(
            problem, "rescale the parameter, for example fit it in a smaller unit"
        )
    return variance


def corr(cov: Covariance, q1: str, q2: str) -> float:
    """Return the correlation of two quantities from a stored covariance.

    The correlation is ``cov(q1, q2) / (sd(q1) * sd(q2))``. The entry in row ``q1`` and column
    ``q2`` is used; if it is None, the mirrored entry is (both agree: `Covariance` refuses
    asymmetry). A quantity with itself is exactly 1.
    A result within rounding of ±1 is clamped to ±1. A subnormal variance is refused: it has
    lost the relative precision that bounds the rounding (`SMALLEST_NORMAL_VARIANCE`).

    Args:
        cov (Covariance): The covariance stored with a result.
        q1 (str): First quantity, a name in ``cov.names``.
        q2 (str): Second quantity, a name in ``cov.names``.

    Returns:
        float: The correlation, in [-1, 1].

    Raises:
        CorrelationError: If a name is unknown, a variance is missing, not positive or
            subnormal, the
            covariance entry is missing, or the result is beyond ±1 by more than rounding
            (the stored matrix is then not a covariance).
    """
    i, j = _position(cov, q1), _position(cov, q2)
    var_i, var_j = _variance(cov, i, q1), _variance(cov, j, q2)
    if i == j:
        return 1.0
    covariance = cov.entry(q1, q2)
    if covariance is None:
        problem = f"the covariance of {shorten(q1)} and {shorten(q2)} is missing"
        raise CorrelationError(problem, "fit with both parameters free, or leave one out")
    r = covariance / (math.sqrt(var_i) * math.sqrt(var_j))
    if abs(r) > 1.0 + _ROUNDING:
        problem = f"the stored covariance gives a correlation of {r:.6g}, beyond +-1"
        raise CorrelationError(problem, "store the covariance the engine returned, unchanged")
    return max(-1.0, min(1.0, r))


GATE_LEVELS: Final = (0.682689492137086, 0.95)
"""The two coverage levels of `spectrafit.synthetic.gate`: one sigma and 95 %."""

CHI2_1_95: Final = 3.841458820694126
"""The 95 % quantile of chi-squared with one degree of freedom; the least profile range.

A literal, the float nearest to ``z**2`` with ``z = 1.959963984540054...`` (the 97.5 % normal
quantile), not computed at import: the stored schema carries it as a bound, and
``NormalDist().inv_cdf(0.975) ** 2`` differs in the last bits between platforms.
"""

_LEVEL_TOLERANCE: Final = 1e-12
"""How near a requested level must be to a stored one for the stored interval to be used."""

_THRESHOLD_SLACK: Final = 1e-12
"""Relative slack when a level's threshold is compared with a profile's largest one."""

type UncertaintyMethod = Literal[
    "t0_covariance",
    "t1_profile_likelihood",
    "t0_correlated_noise",
    "t2b_parametric_bootstrap",
    "t2b_residual_bootstrap",
    "t2b_block_bootstrap",
]
"""The uncertainty methods that return an `UncertaintyResult`.

The last four have a stored form before they have code: a covariance corrected for
correlated noise and the bootstrap. The block bootstrap is the second form for correlated noise.
"""

type CovarianceScaling = Literal["absolute", "scaled"]
"""Whether the covariance takes the given sigma as the truth or is scaled by the residuals."""

type QuantileFamily = Literal["normal", "student_t"]
"""The distribution of ``(estimate - truth) / sigma`` an interval is read from: normal where sigma
is given, Student t with the fit's degrees of freedom where it is estimated from the residuals."""

type ScalingRule = Literal["absolute_with_sigma_scaled_without", "explicit"]
"""Where the scaling came from: the default rule (absolute with sigma, else scaled) or a choice."""

type CorrelationEstimator = Literal["autoregressive", "kernel"]
"""How a covariance takes correlated noise into account: from an autoregressive model of the
residuals, or from their autocorrelation, damped with the distance (kernel)."""

type BootstrapInterval = Literal["percentile", "basic"]
"""How an interval is read from bootstrap resamples: their quantiles, or those mirrored at the
estimate (basic)."""

type VerdictStatus = Literal["defensible", "unflagged", "warning", "not_defensible"]
"""The verdict, from best to worst: ``defensible`` needs a passed check that measures coverage
(`COVERAGE_CHECKS`), ``unflagged`` has no reason against it and no such check for it.
No tier reaches ``defensible`` yet: T0 and T1 top out at ``unflagged``; the status waits for a
coverage-measuring check (a T2b bootstrap, or a calibrated component test)."""

type PositiveCheck = Literal["chi2_consistent_with_sigma"]
"""A check that ran and passed, recorded in the verdict.

``chi2_consistent_with_sigma``: under absolute scaling, the Wilson-Hilferty statistic of
``chi2`` against its ``dof`` stays within `CHI2_Z_LIMIT`, so the residuals do not contradict the
given sigma. A scaled fit estimates sigma from the residuals and has nothing to test it against.
The check has little power (a sigma understated by a factor of 2 passes about 65 % of the time at
dof 5), so it is recorded but does not earn ``defensible``.
"""

COVERAGE_CHECKS: Final[frozenset[PositiveCheck]] = frozenset()
"""The positive checks that measure coverage and so earn ``defensible``.

Empty: no check of T0 or T1 measures whether its intervals cover. A T2b bootstrap or
a calibrated component test adds one here.
"""

CHI2_Z_LIMIT: Final = 3.2905
"""Two-sided 0.1 % limit of the standard normal for the Wilson-Hilferty chi-squared statistic."""

SIGNIFICANCE_LEVEL: Final = 0.95
"""A component is significant when the Wald interval of its amplitude at this level excludes 0.

The level of the gate's wider interval (`GATE_LEVELS`): an amplitude within
``coverage_quantile(0.95)`` sigmas of zero is a component the data do not show to exist, such as
a stray peak fitted to noise.
"""

NOT_REQUIRED_THRESHOLD: Final = 20.65
"""The drop-one chi-squared rise below which a component is not required.

Removing a component with a free centre and refitting the rest must worsen chi-squared (in
units of ``s^2``) by at least this much for the data to show the component is needed. The
value is the chi-squared quantile with 3 degrees of freedom at ``1 - 0.05 / 401``; it is held
constant over the number of points.
"""


VERTEX_LEVEL: Final = 0.999
"""The level at which the Wald interval of a quadratic background's curvature must exclude 0.

The two-sided 99.9 % level: 3.2905 standard errors when sigma is given, the Student t
quantile at the fit's dof when the noise is estimated. A truly flat background falls inside the
interval at a rate equal to the level, so a level below 99 % could not warn in the 99 % of
degenerate fits that `spectrafit.synthetic.gate` asks for.
"""


def not_required(dchi2: float) -> bool:
    """Tell whether a drop-one chi-squared rise leaves a component not required.

    Args:
        dchi2 (float): ``(chi2 without the component - chi2 at the endpoint) / s^2``.

    Returns:
        bool: True when ``dchi2`` is below `NOT_REQUIRED_THRESHOLD`, strictly; a rise of
            exactly the threshold shows the component is needed. NaN is never below it.

    Examples:
        >>> not_required(20.64), not_required(20.65)
        (True, False)
    """
    return dchi2 < NOT_REQUIRED_THRESHOLD


type VerdictReason = Literal[
    "ill_conditioned",
    "rank_deficient",
    "parameter_at_bound",
    "non_stationary_endpoint",
    "chi2_inconsistent_with_sigma",
    "no_covariance",
    "profile_not_closed",
    "profile_refit_failed",
    "component_not_significant",
    "component_not_required",
    "stationarity_not_checked",
    "vertex_undefined",
    "bootstrap_refit_failed",
    "derivative_unresolved",
    "shifted_estimates",
]
"""Why a result is less than defensible."""

SEVERITY: Final[Mapping[VerdictReason, VerdictStatus]] = MappingProxyType(
    {
        "ill_conditioned": "warning",
        "rank_deficient": "not_defensible",
        "parameter_at_bound": "warning",
        "non_stationary_endpoint": "warning",
        "chi2_inconsistent_with_sigma": "warning",
        "no_covariance": "not_defensible",
        "profile_not_closed": "warning",
        "profile_refit_failed": "warning",
        "component_not_significant": "warning",
        "component_not_required": "warning",
        "stationarity_not_checked": "warning",
        "vertex_undefined": "warning",
        "bootstrap_refit_failed": "warning",
        "derivative_unresolved": "warning",
        "shifted_estimates": "warning",
    }
)
"""The status each reason alone gives; a verdict takes the worst of its reasons."""

_RANK: Final[Mapping[VerdictStatus, int]] = MappingProxyType(
    {"defensible": 0, "unflagged": 1, "warning": 2, "not_defensible": 3}
)

_VERTEX_FINDING: Final = (
    "the 99.9 % interval of the curvature, from its standard error, includes zero, "
    "so the position and value of its vertex may be poorly determined or undefined, and the "
    "standard errors shown for them should not be relied on; consider a linear background"
)
"""What the curvature test shows, what may follow and the next step (``vertex_undefined``).

It speaks of the Wald interval only. That interval can include zero where the data still limit the
position (a fixed offset) and where the model fixes the sign of the curvature (a tie to a parameter
bounded above zero).
"""

ESTIMATE_SHIFT_TEXT: Final = (
    "the estimates are probably shifted by more than a tenth of an error bar{most}. The curve "
    "bends within the error bars; the larger the shift, the less they hold. Look at the profile "
    "intervals before quoting them."
)
"""What the shift test predicts and the next step (``shifted_estimates``).

It blames no component: a shoulder that the data clearly need can shift the estimates. ``most``
takes the parameter that is shifted most and by how much, or nothing where only the stored reason
is known."""

_REASON_TEXT: Final[Mapping[VerdictReason, str]] = MappingProxyType(
    {
        "ill_conditioned": "the covariance is ill-conditioned; some sigmas are not reliable",
        "rank_deficient": "the data do not determine some parameters; they have no sigma",
        "parameter_at_bound": "a parameter ends on its bound; its sigma is not a Wald interval",
        "non_stationary_endpoint": ("not at rest: chi-squared can still fall noticeably from here"),
        "chi2_inconsistent_with_sigma": (
            "the reduced chi-square is too far from 1 for the stated errors: check the stated "
            "errors and the model"
        ),
        "no_covariance": "there is no covariance; no parameter has a sigma",
        "profile_not_closed": "a profile-likelihood interval did not close",
        "profile_refit_failed": "a profile-likelihood refit failed",
        "component_not_significant": (
            "a component is not significant: its amplitude is within about two sigma of zero"
        ),
        "component_not_required": (
            "a component is not required: removing it and refitting worsens chi2 by less than "
            f"{NOT_REQUIRED_THRESHOLD}, which a noise feature can do"
        ),
        "stationarity_not_checked": "the endpoint was not checked for stationarity",
        "vertex_undefined": (f"for a quadratic background, {_VERTEX_FINDING}"),
        "bootstrap_refit_failed": "a refit of the bootstrap failed; its resample is left out",
        "derivative_unresolved": (
            "the derivative of the curve by a parameter depends on the step or is lost to "
            "rounding; its sigma, and those of parameters correlated with it, may be wrong"
        ),
        "shifted_estimates": ESTIMATE_SHIFT_TEXT.format(most=""),
    }
)


type NoCovarianceReason = Literal[
    "no_free_parameters",
    "no_dof",
    "zero_residual",
    "rank_deficient",
    "all_at_bound",
    "model_not_finite",
    "absolute_without_sigma",
    "not_a_covariance_method",
]
"""Why there is no covariance; ``zero_residual`` is a scaled fit with a zero residual sum."""

type NoSigmaReason = Literal[
    "fixed",
    "tied",
    "no_covariance",
    "zero_sigma",
    "at_bound",
    "not_estimated",
    "excluded",
    "rank_deficient",
    "profile_not_closed",
    "no_dof",
    "model_not_finite",
    "tied_dependency",
    "near_fold",
    "fit_failed",
    "non_stationary",
]
"""Why a parameter, or a quantity derived from parameters, has no sigma.

The first two are given to a parameter the fit did not vary: ``fixed`` when its value was set, so
that there is no error to state, and ``tied`` when it follows another parameter or a measured
condition. The value of a tied parameter does come from the fit, so it has an error, which the fit
states only at the parameter it follows. An older stored result may call both ``fixed``.

The last four are given only to a derived quantity (`spectrafit.fitting.DerivedQuantity`), in
the engine's words: ``tied_dependency`` when a parameter it depends on is tied by an expression,
``near_fold`` when a free parameter it depends on lies within the engine's fold margin of a point
where the delta method fails (a width at zero, a pseudo-Voigt fraction at 0 or 1), and
``fit_failed`` when the engine reports no success and withholds every derived sigma, and
``non_stationary`` when the endpoint fails the SpectraFit 2 stationarity check.
"""

NOT_VARIED: Final[frozenset[NoSigmaReason]] = frozenset({"fixed", "tied"})
"""The reasons of a parameter the fit did not vary by itself, so that nothing is missing where it
has no sigma. Ask for ``fixed`` alone where a value without any error is meant."""

type PolicySigmaMethod = Literal[
    "engine_covariance", "t0_covariance_absolute", "t0_covariance_scaled"
]
"""The sigma method a fit's sigma policy shows: the engine's standard error on T0's
scale, or, where the two scales cannot be matched, T0's own covariance, labelled with its
method. Absolute scaling matches (factor 1) except where the engine's and T0's held sets
differ; T0's absolute sigma is then shown as ``t0_covariance_absolute``."""

type SigmaMethod = Literal[
    "engine_covariance",
    "t0_covariance_absolute",
    "t0_covariance_scaled",
    "profile_likelihood",
    "correlated_noise_covariance",
    "parametric_bootstrap",
    "residual_bootstrap",
    "block_bootstrap",
]
"""How a `Sigma` was obtained: the engine's, a T0 covariance, a profile likelihood, a covariance
corrected for correlated noise, or the spread of bootstrap refits."""


def _unsigned_zero(number: float) -> float:
    """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

    Args:
        number (float): A validated finite number.

    Returns:
        float: The same number, a negative zero made positive.
    """
    return number + 0.0


Finite = Annotated[float, Field(allow_inf_nan=False), AfterValidator(_unsigned_zero)]
"""A finite float without a negative zero."""

NonNegativeFinite = Annotated[
    float, Field(allow_inf_nan=False, ge=0), AfterValidator(_unsigned_zero)
]
"""A finite float that is not negative; the bound sits before the validator so the schema says
``minimum``."""

Correlation = Annotated[
    float, Field(allow_inf_nan=False, ge=-1, le=1), AfterValidator(_unsigned_zero)
]
"""A correlation, in [-1, 1]."""

AtLeastOneFinite = Annotated[float, Field(allow_inf_nan=False, ge=1)]
"""A finite float of at least one, such as a condition number."""


def _tag_of(value: object, kinds: Mapping[type, str], defining: Mapping[str, str]) -> str | None:
    """Pick the branch of a union: by instance, by ``kind``, else by a defining field.

    Args:
        value (object): A model instance or the dict being validated.
        kinds (Mapping[type, str]): The tag of each model class.
        defining (Mapping[str, str]): The tag of the branch that has the given field, in the
            order to try.

    Returns:
        str | None: The tag; None if the branch cannot be told (Pydantic then refuses it).
    """
    for model, tag in kinds.items():
        if isinstance(value, model):
            return tag
    if isinstance(value, dict):
        kind = value.get("kind")
        if isinstance(kind, str):
            return kind
        for name, tag in defining.items():
            if name in value:
                return tag
    return None


class Sigma(BaseModel):
    """A standard uncertainty with the method that produced it.

    Attributes:
        kind (Literal['sigma']): Tag of the `Uncertainty` union; read from ``value`` where
            the stored form leaves it out.
        value (float): Positive and finite; zero, negative, NaN and infinity are refused.
        method (SigmaMethod): How sigma was obtained.

    Examples:
        >>> Sigma(value=0.05, method="engine_covariance").value
        0.05
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["sigma"] = "sigma"
    value: float = Field(gt=0, allow_inf_nan=False)
    method: SigmaMethod


class NoSigma(BaseModel):
    """No uncertainty is available, with the reason.

    Attributes:
        kind (Literal['no_sigma']): Tag of the `Uncertainty` union; read from ``reason`` where
            the stored form leaves it out.
        reason (NoSigmaReason): One of the closed set, such as ``at_bound``.

    Examples:
        >>> NoSigma(reason="at_bound").reason
        'at_bound'
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["no_sigma"] = "no_sigma"
    reason: NoSigmaReason


def _sigma_tag(value: object) -> str | None:
    """Tag the branch of `Uncertainty`.

    Args:
        value (object): A `Sigma`, a `NoSigma` or a dict.

    Returns:
        str | None: ``sigma`` or ``no_sigma``; None if unknown.
    """
    return _tag_of(
        value, {Sigma: "sigma", NoSigma: "no_sigma"}, {"value": "sigma", "reason": "no_sigma"}
    )


type Uncertainty = Annotated[
    Annotated[Sigma, Tag("sigma")] | Annotated[NoSigma, Tag("no_sigma")],
    Discriminator(_sigma_tag),
]
"""Sigma, or the typed reason why there is none."""


class NoCovariance(BaseModel):
    """No covariance is available, with the reason.

    Attributes:
        kind (Literal['no_covariance']): Tag of the union with `Covariance`; read from
            ``reason`` where the stored form leaves it out.
        reason (NoCovarianceReason): One of the closed set.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["no_covariance"] = "no_covariance"
    reason: NoCovarianceReason


def _covariance_tag(value: object) -> str | None:
    """Tag the branch of `CovarianceOrNone`; `Covariance` has no ``kind`` field.

    Args:
        value (object): A `Covariance`, a `NoCovariance` or a dict.

    Returns:
        str | None: ``covariance`` or ``no_covariance``; None if unknown.
    """
    return _tag_of(
        value,
        {Covariance: "covariance", NoCovariance: "no_covariance"},
        {"names": "covariance", "reason": "no_covariance"},
    )


type CovarianceOrNone = Annotated[
    Annotated[Covariance, Tag("covariance")] | Annotated[NoCovariance, Tag("no_covariance")],
    Discriminator(_covariance_tag),
]
"""A covariance, or the typed reason there is none."""


class Verdict(BaseModel):
    """Whether a result can be defended, and why not.

    Attributes:
        status (VerdictStatus): The worst severity of the reasons; without a reason,
            ``defensible`` if a check of `COVERAGE_CHECKS` passed and ``unflagged`` otherwise.
        reasons (tuple[VerdictReason, ...]): Sorted, without repeats; empty exactly when the
            status is ``defensible`` or ``unflagged``.
        passed (tuple[PositiveCheck, ...]): The positive checks that passed; sorted, without
            repeats.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    status: VerdictStatus
    reasons: tuple[VerdictReason, ...]
    passed: tuple[PositiveCheck, ...] = ()

    @classmethod
    def of(cls, reasons: Iterable[VerdictReason], passed: Iterable[PositiveCheck] = ()) -> Self:
        """Derive a verdict from reasons and passed checks: sorted, without repeats.

        Args:
            reasons (Iterable[VerdictReason]): The reasons, in any order, repeats allowed.
            passed (Iterable[PositiveCheck]): The positive checks that passed.

        Returns:
            Self: The verdict.

        Examples:
            >>> Verdict.of(()).status
            'unflagged'
            >>> Verdict.of((), ("chi2_consistent_with_sigma",)).status
            'unflagged'
        """
        unique = tuple(sorted(set(reasons)))
        checks = tuple(sorted(set(passed)))
        return cls(status=_status(unique, checks), reasons=unique, passed=checks)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require sorted unique reasons and a status that is their worst severity.

        Returns:
            Self: The unchanged verdict.

        Raises:
            ValueError: If the reasons or the passed checks are unsorted or repeat, or the
                status is not the one `Verdict.of` derives from them.
        """
        if list(self.reasons) != sorted(set(self.reasons)):
            message = f"verdict reasons must be sorted and unique, got {list(self.reasons)}"
            raise ValueError(message)
        if list(self.passed) != sorted(set(self.passed)):
            message = f"verdict passed checks must be sorted and unique, got {list(self.passed)}"
            raise ValueError(message)
        if self.status != _status(self.reasons, self.passed):
            message = (
                f"verdict status {self.status!r} does not follow from its reasons and passed checks"
            )
            raise ValueError(message)
        return self


def _status(reasons: Sequence[VerdictReason], passed: Sequence[PositiveCheck]) -> VerdictStatus:
    """Return the status of reasons and passed checks.

    Args:
        reasons (Sequence[VerdictReason]): Reasons; may be empty.
        passed (Sequence[PositiveCheck]): Passed positive checks; may be empty.

    Returns:
        VerdictStatus: The highest severity of the reasons; without one, ``defensible`` if a
            check of `COVERAGE_CHECKS` passed, else ``unflagged``.
    """
    if not reasons:
        return "defensible" if COVERAGE_CHECKS.intersection(passed) else "unflagged"
    return max((SEVERITY[reason] for reason in reasons), key=_RANK.__getitem__)


class Interval(BaseModel):
    """A confidence interval of one parameter at one level.

    Attributes:
        level (float): Coverage, strictly between 0 and 1.
        lower (Finite): Lower edge, finite.
        upper (Finite): Upper edge, finite, not below ``lower``.
        lower_at_bound (bool): The lower edge is a parameter bound, not a profile crossing.
        upper_at_bound (bool): The upper edge is a parameter bound, not a profile crossing.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    level: float = Field(gt=0, lt=1, allow_inf_nan=False)
    lower: Finite
    upper: Finite
    lower_at_bound: bool = False
    upper_at_bound: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``lower <= upper``.

        Returns:
            Self: The unchanged interval.

        Raises:
            ValueError: If the edges are reversed.
        """
        if self.lower > self.upper:
            message = f"interval lower {self.lower} is above upper {self.upper}"
            raise ValueError(message)
        return self


class OpenInterval(BaseModel):
    """A profile-likelihood interval that closes on one side only.

    The data limit the parameter on the side of the stored edge; towards the other side the
    profile never reached the threshold of the level.

    Attributes:
        level (float): Coverage, strictly between 0 and 1.
        lower (Finite | None): The lower edge; None where the interval is open downwards.
        upper (Finite | None): The upper edge; None where it is open upwards. Exactly one edge
            is given.
        at_bound (bool): The given edge is a parameter bound, not a profile crossing.

    Examples:
        >>> OpenInterval(level=0.95, lower=1.5).upper is None
        True
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    level: float = Field(gt=0, lt=1, allow_inf_nan=False)
    lower: Finite | None = None
    upper: Finite | None = None
    at_bound: bool = False

    @model_validator(mode="after")
    def _one_edge(self) -> Self:
        """Require exactly one edge.

        Returns:
            Self: The unchanged interval.

        Raises:
            ValueError: If both edges or none are given.
        """
        if (self.lower is None) == (self.upper is None):
            message = (
                f"an open interval has exactly one edge, got {self.lower} and {self.upper} at "
                f"level {self.level}"
            )
            raise ValueError(message)
        return self


class ParameterUncertainty(BaseModel):
    """The uncertainty of one parameter.

    Attributes:
        name (str): The parameter name, unique within a result.
        estimate (Finite): The fitted value; finite.
        sigma (Uncertainty): `Sigma`, or the typed reason there is none.
        intervals (tuple[Interval, ...]): Intervals at ascending, distinct levels, each
            containing the estimate; empty if none were computed.
        conditional_on (tuple[str, ...]): The parameters held at a bound while this sigma was
            computed, sorted; such a sigma is conditional on them and smaller than the sigma with
            them free. Empty if none was held; only a `Sigma` carries it.
        open_intervals (tuple[OpenInterval, ...]): The levels at which a profile closes on one
            side only, ascending, each level either here or in ``intervals``; a level in neither
            was not computed or is open at both sides, which the verdict tells apart
            (``profile_not_closed``). Only a profile-likelihood result has them.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(min_length=1)
    estimate: Finite
    sigma: Uncertainty
    intervals: tuple[Interval, ...] = ()
    conditional_on: tuple[str, ...] = ()
    open_intervals: tuple[OpenInterval, ...] = ()

    @model_validator(mode="after")
    def _intervals_contain_the_estimate(self) -> Self:
        """Require a valid conditional mark, ascending levels and intervals around the estimate.

        Returns:
            Self: The unchanged parameter.

        Raises:
            ValueError: If the levels do not ascend strictly, an interval excludes the
                estimate, or the conditional mark is unsorted, repeats, names the parameter
                itself or sits on a `NoSigma`.
        """
        marks = self.conditional_on
        if marks and not isinstance(self.sigma, Sigma):
            message = f"{self.name!r} has no Sigma, so it is conditional on nothing: {list(marks)}"
            raise ValueError(message)
        if list(marks) != sorted(set(marks)) or self.name in marks:
            message = (
                f"{self.name!r} is conditional on {list(marks)}: the names must be sorted, "
                "unique and other parameters"
            )
            raise ValueError(message)
        levels = [interval.level for interval in self.intervals]
        if any(a >= b for a, b in itertools.pairwise(levels)):
            message = f"interval levels of {self.name!r} must be strictly ascending: {levels}"
            raise ValueError(message)
        for interval in self.intervals:
            if not interval.lower <= self.estimate <= interval.upper:
                message = (
                    f"the interval at level {interval.level} of {self.name!r} does not "
                    f"contain the estimate {self.estimate}"
                )
                raise ValueError(message)
        self._check_open(levels)
        return self

    def _check_open(self, closed: list[float]) -> None:
        """Require ascending open levels of their own, each edge on its side of the estimate.

        Args:
            closed (list[float]): The levels of ``intervals``.

        Raises:
            ValueError: If the open levels do not ascend strictly, one is also a closed level,
                a lower edge is above the estimate or an upper edge below it.
        """
        levels = [interval.level for interval in self.open_intervals]
        if any(a >= b for a, b in itertools.pairwise(levels)) or set(levels) & set(closed):
            message = (
                f"open interval levels of {self.name!r} must ascend strictly and be no closed "
                f"level: {levels} next to {closed}"
            )
            raise ValueError(message)
        for interval in self.open_intervals:
            if (interval.lower is not None and interval.lower > self.estimate) or (
                interval.upper is not None and interval.upper < self.estimate
            ):
                message = (
                    f"the open interval at level {interval.level} of {self.name!r} does not "
                    f"contain the estimate {self.estimate}"
                )
                raise ValueError(message)


class ComponentDrop(BaseModel):
    """The drop-one test of one component the data do not show to be needed.

    Attributes:
        component (str): The component id.
        dchi2 (Finite): ``(chi2 without the component - chi2 at the endpoint) / s^2``, with the
            other parameters refitted; below `NOT_REQUIRED_THRESHOLD`. It may be negative where
            the refit finds a lower minimum than the fit's own endpoint.

    Examples:
        >>> ComponentDrop(component="b", dchi2=7.25).dchi2
        7.25
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    component: str = Field(min_length=1)
    dchi2: Finite


class UndefinedVertex(BaseModel):
    """A quadratic background whose curvature is consistent with zero.

    It is derived from a T0 result and its model where a warning is shown, never stored: the
    stored form is the verdict reason alone.

    Attributes:
        component (str): The component id.
        curvature (Finite): The fitted curvature.
        sigma (Finite): Its T0 standard error, its own or the one carried over its ties, kept in
            the float range: an error outside it is the nearest positive float; positive.
        limit (Finite): The standard errors the curvature must reach, the two-sided quantile at
            `VERTEX_LEVEL`; positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    component: str = Field(min_length=1)
    curvature: Finite
    sigma: Finite = Field(gt=0)
    limit: Finite = Field(gt=0)


def plain_number(value: float) -> str:
    """Write a size for a sentence: two significant digits, never with an exponent.

    Args:
        value (float): A finite number.

    Returns:
        str: The number.

    Examples:
        >>> plain_number(0.348), plain_number(168.0), plain_number(0.00001234)
        ('0.35', '170', '0.000012')
    """
    return f"{Decimal(f'{value:.2g}'):f}"


def reason_message(
    reason: VerdictReason,
    drops: Sequence[ComponentDrop] = (),
    vertices: Sequence[UndefinedVertex] = (),
) -> str:
    """Return the one plain sentence every door shows for a T0 verdict reason.

    The report's warnings, the CLI's plain text and the gate's signals read the reasons through
    this one text, so a reason the gate counts is a reason the user reads. For
    ``component_not_required`` with the measured drops the explanation states, per component,
    what was measured: removing it and refitting worsens chi2 by only its dchi2
    (threshold `NOT_REQUIRED_THRESHOLD`), which a noise feature can do, so the data do not show
    it is needed. For ``vertex_undefined`` it states, per background, the curvature with its
    standard error, what may follow for the vertex, and the next step.
    ``chi2_inconsistent_with_sigma`` is a sentence of its own, without the leading words.

    Args:
        reason (VerdictReason): The reason.
        drops (Sequence[ComponentDrop]): The components the T0 diagnostics list as not
            required; read only for ``component_not_required``, the generic text without them.
        vertices (Sequence[UndefinedVertex]): The quadratic backgrounds it names; read
            only for ``vertex_undefined``, the generic text without them.

    Returns:
        str: ``T0 verdict <severity>: <explanation>``, or the explanation alone.

    Examples:
        >>> drop = ComponentDrop(component="b", dchi2=7.253)
        >>> reason_message("component_not_required", (drop,))[:60]
        'T0 verdict warning: removing component b and refitting worse'
    """
    if reason == "component_not_required" and drops:
        explanation = "; ".join(_drop_text(drop) for drop in drops)
    elif reason == "vertex_undefined" and vertices:
        explanation = "; ".join(_vertex_text(vertex) for vertex in vertices)
    else:
        explanation = _REASON_TEXT[reason]
    if reason == "chi2_inconsistent_with_sigma":
        return explanation
    return f"T0 verdict {SEVERITY[reason]}: {explanation}"


def _drop_text(drop: ComponentDrop) -> str:
    """Return the measured sentence of one component that is not required.

    Args:
        drop (ComponentDrop): The component and its drop-one dchi2.

    Returns:
        str: The clause, dchi2 to two decimals and the threshold as in `NOT_REQUIRED_THRESHOLD`.
    """
    return (
        f"removing component {drop.component} and refitting worsens chi2 by only "
        f"{drop.dchi2:.2f} (threshold {NOT_REQUIRED_THRESHOLD}), which a noise feature can do, "
        f"so the data do not show that {drop.component} is needed"
    )


def _vertex_text(vertex: UndefinedVertex) -> str:
    """Return the measured sentence of one background of ``vertex_undefined``.

    Args:
        vertex (UndefinedVertex): The background, its curvature and standard error.

    Returns:
        str: The clause, the numbers to three significant digits.

    Examples:
        >>> vertex = UndefinedVertex(component="bowl", curvature=1e-5, sigma=8e-5, limit=3.2905)
        >>> _vertex_text(vertex)[:78]
        'the quadratic background of component bowl has the curvature 1e-05 +- 8e-05: t'
    """
    return (
        f"the quadratic background of component {vertex.component} has the curvature "
        f"{vertex.curvature:.3g} +- {vertex.sigma:.3g}: {_VERTEX_FINDING}"
    )


def _none_required(drops: tuple[ComponentDrop, ...]) -> bool:
    """Tell whether no component is listed as not required, so the stored form leaves it out.

    Args:
        drops (tuple[ComponentDrop, ...]): The listed components.

    Returns:
        bool: True for ``()``: a result without the reason leaves the field out.
    """
    return not drops


class T0Diagnostics(BaseModel):
    """What a T0 covariance rests on.

    Attributes:
        kind (Literal['t0']): Tag of the diagnostics union.
        scaling (CovarianceScaling): ``absolute`` takes the given sigma as the truth.
        scaling_rule (ScalingRule): Whether the scaling followed the default rule or was chosen.
        quantile (QuantileFamily): ``student_t`` exactly when the scaling is ``scaled``: the
            intervals are then read from Student t with ``dof`` degrees of freedom.
        chi2 (NonNegativeFinite | None): The residual sum of squares weighted by sigma, or
            unweighted without one; None where the model is not finite at the endpoint.
        s2 (NonNegativeFinite | None): The residual variance ``chi2 / dof``; None where ``dof``
            is not positive.
        chi2_z (Finite | None): Standardised distance of ``chi2`` from its expectation; None if
            there is no sigma to test it against.
        dof (int): Degrees of freedom; may be zero or negative for an underdetermined fit.
        rank (int): Numerical rank of the scaled Jacobian.
        condition_number (AtLeastOneFinite | None): Condition number of the column-scaled
            Jacobian; None where it is infinite.
        rcond (Finite): The singular-value cut-off that defined the rank; positive.
        condition_limit (Finite): The condition number above which the result is flagged.
        column_scaling (Literal['unit_norm']): How the Jacobian columns were scaled.
        sandwich (CovarianceOrNone): The robust (HC0) covariance next to the model one.
        sandwich_kind (Literal['hc0']): Which sandwich estimator.
        at_bound (tuple[str, ...]): Parameters held at a bound (active, the gradient pointing
            out of the box), left out of the covariance; every Sigma is conditional on them.
        excluded (tuple[str, ...]): Parameters left out of the covariance.
        not_significant (tuple[str, ...]): Amplitude parameters whose Wald interval at
            `SIGNIFICANCE_LEVEL` contains 0, model order; they raise
            ``component_not_significant``.
        not_required (tuple[ComponentDrop, ...]): The components with a free centre whose
            drop-one dchi2 lies below `NOT_REQUIRED_THRESHOLD`, model order, unique ids; they
            raise ``component_not_required``. Left out of the stored form when empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["t0"] = "t0"
    scaling: CovarianceScaling
    scaling_rule: ScalingRule
    quantile: QuantileFamily
    chi2: NonNegativeFinite | None
    s2: NonNegativeFinite | None
    chi2_z: Finite | None
    dof: int
    rank: int = Field(ge=0)
    condition_number: AtLeastOneFinite | None
    rcond: Finite = Field(gt=0)
    condition_limit: Finite = Field(gt=1)
    column_scaling: Literal["unit_norm"] = "unit_norm"
    sandwich: CovarianceOrNone
    sandwich_kind: Literal["hc0"] = "hc0"
    at_bound: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    not_significant: tuple[str, ...] = ()
    not_required: tuple[ComponentDrop, ...] = Field(default=(), exclude_if=_none_required)

    @model_validator(mode="after")
    def _quantile_of_the_scaling(self) -> Self:
        """Require the quantile family that the scaling implies.

        Returns:
            Self: The unchanged diagnostics.

        Raises:
            ValueError: If the quantile family is not `quantile_family` of the scaling.
        """  # noqa: DOC502  # raised by _check_quantile
        _check_quantile(self.scaling, self.quantile)
        return self


def quantile_family(scaling: CovarianceScaling) -> QuantileFamily:
    """Return the quantile family of a scaling.

    Args:
        scaling (CovarianceScaling): ``absolute`` trusts the given sigma; ``scaled`` estimates
            it from the residuals.

    Returns:
        QuantileFamily: ``normal`` for absolute, ``student_t`` for scaled.

    Examples:
        >>> quantile_family("scaled")
        'student_t'
    """
    return "normal" if scaling == "absolute" else "student_t"


def _check_quantile(scaling: CovarianceScaling, quantile: QuantileFamily) -> None:
    """Refuse a quantile family that does not follow from the scaling.

    Args:
        scaling (CovarianceScaling): The scaling in force.
        quantile (QuantileFamily): The stored family.

    Raises:
        ValueError: If they disagree.
    """
    if quantile != quantile_family(scaling):
        message = (
            f"quantile {quantile!r} does not fit scaling {scaling!r}; "
            f"expected {quantile_family(scaling)!r}"
        )
        raise ValueError(message)


class ProfileTrace(BaseModel):
    """The profiled chi-squared of one parameter.

    Attributes:
        name (str): The parameter name.
        values (tuple[Finite, ...]): Parameter values, strictly ascending; at least one.
        delta_chi2 (tuple[NonNegativeFinite, ...]): The rise of chi-squared above its minimum at
            each value; not negative, one per value.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(min_length=1)
    values: tuple[Finite, ...] = Field(min_length=1)
    delta_chi2: tuple[NonNegativeFinite, ...]

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Require equal lengths and strictly ascending values.

        Returns:
            Self: The unchanged trace.

        Raises:
            ValueError: If the lengths differ or the values do not ascend strictly.
        """
        if len(self.values) != len(self.delta_chi2):
            message = (
                f"trace {self.name!r}: {len(self.values)} values but "
                f"{len(self.delta_chi2)} delta_chi2 entries"
            )
            raise ValueError(message)
        if any(a >= b for a, b in itertools.pairwise(self.values)):
            message = f"trace {self.name!r}: values must be strictly ascending"
            raise ValueError(message)
        return self


class ProfileDiagnostics(BaseModel):
    """What a profile-likelihood result rests on.

    Attributes:
        kind (Literal['t1']): Tag of the diagnostics union.
        scaling (CovarianceScaling): ``absolute`` divides a rise of the residual sum by 1 (sigma
            given), ``scaled`` by ``s2 = RSS / dof``.
        quantile (QuantileFamily): ``student_t`` exactly when the scaling is ``scaled``.
        dof (int): Degrees of freedom of the fit; a scaled profile with fewer than one has no
            trace.
        max_threshold (Finite): The larger of the rise the profiles walked towards (the 95 %
            `interval_threshold` of the family) and the largest rise any trace reached. A trace
            that stopped earlier, at a bound or after failed refits, reaches less; its
            ``delta_chi2`` shows how far, and a level above it gives no edge.
        traces (tuple[ProfileTrace, ...]): The profile of each traced parameter, unique names.
        n_refits (int): Refits the profiles ran.
        n_failed_refits (int): Refits that did not converge; at most ``n_refits``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["t1"] = "t1"
    scaling: CovarianceScaling
    quantile: QuantileFamily
    dof: int
    max_threshold: Finite = Field(ge=CHI2_1_95)
    traces: tuple[ProfileTrace, ...]
    n_refits: int = Field(ge=0)
    n_failed_refits: int = Field(ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require unique traces, consistent refit counts and a threshold of the family.

        Returns:
            Self: The unchanged diagnostics.

        Raises:
            ValueError: If a trace name repeats, ``n_failed_refits`` exceeds ``n_refits``, the
                quantile family does not follow from the scaling, a scaled profile without a
                degree of freedom has a trace, or ``max_threshold`` is below the family's 95 %
                threshold.
        """
        names = [trace.name for trace in self.traces]
        if len(set(names)) != len(names):
            message = f"duplicate trace names: {sorted({n for n in names if names.count(n) > 1})}"
            raise ValueError(message)
        if self.n_failed_refits > self.n_refits:
            message = f"{self.n_failed_refits} failed refits of {self.n_refits}"
            raise ValueError(message)
        _check_quantile(self.scaling, self.quantile)
        if self.quantile == "student_t" and self.dof < 1:
            if self.traces:
                message = f"a scaled profile with dof {self.dof} has no rise to trace"
                raise ValueError(message)
            return self
        least = interval_threshold(GATE_LEVELS[1], self.quantile, self.dof)
        if self.max_threshold < least * (1.0 - _THRESHOLD_SLACK):
            message = (
                f"max_threshold {self.max_threshold:.6g} is below the 95 % threshold "
                f"{least:.6g} of {self.quantile} with dof {self.dof}"
            )
            raise ValueError(message)
        return self


class CorrelatedNoiseDiagnostics(BaseModel):
    """What a covariance corrected for correlated noise rests on.

    The covariance is the one of T0 with the correlation between neighbouring points put in. This
    version makes none.

    Attributes:
        kind (Literal['t0_correlated']): Tag of the diagnostics union.
        scaling (CovarianceScaling): Whether the size of the noise is the given sigma
            (``absolute``) or estimated from the residuals (``scaled``).
        quantile (QuantileFamily): ``student_t`` exactly when the scaling is ``scaled``.
        dof (int): Degrees of freedom of the fit.
        estimator (CorrelationEstimator): How the correlation enters the covariance.
        autocorrelation (tuple[Correlation, ...]): The correlation used between points one, two, ...
            steps apart, each in [-1, 1]; empty where none was used.
        at_bound (tuple[str, ...]): Parameters held at a bound, as in `T0Diagnostics`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["t0_correlated"] = "t0_correlated"
    scaling: CovarianceScaling
    quantile: QuantileFamily
    dof: int
    estimator: CorrelationEstimator
    autocorrelation: tuple[Correlation, ...]
    at_bound: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _quantile_of_the_scaling(self) -> Self:
        """Require the quantile family that the scaling implies.

        Returns:
            Self: The unchanged diagnostics.

        Raises:
            ValueError: If the quantile family is not `quantile_family` of the scaling.
        """  # noqa: DOC502  # raised by _check_quantile
        _check_quantile(self.scaling, self.quantile)
        return self


_LEAST_RESAMPLES: Final = 2
"""Fewest resamples that have a spread."""


class BootstrapDiagnostics(BaseModel):
    """What a bootstrap result rests on.

    The resamples are not stored: the seed and their number make them again.

    Attributes:
        kind (Literal['t2b']): Tag of the diagnostics union.
        scaling (CovarianceScaling): Whether the size of the noise is the given sigma
            (``absolute``) or estimated from the residuals (``scaled``).
        dof (int): Degrees of freedom of the fit.
        n_resamples (int): Resamples drawn; at least two.
        n_failed_resamples (int): Resamples whose refit failed and is left out.
        seed (int): The seed of the resamples; from 0 to 2^53 - 1.
        rescaled (bool): The residuals were widened by ``sqrt(n / dof)`` before they were
            drawn; never for the parametric bootstrap, which draws none.
        interval_method (BootstrapInterval): How the intervals are read from the resamples.
        block_length (int | None): Neighbouring residuals drawn together, from two to 2^53 - 1;
            given exactly for the block bootstrap.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    kind: Literal["t2b"] = "t2b"
    scaling: CovarianceScaling
    dof: int
    n_resamples: int = Field(ge=_LEAST_RESAMPLES, le=MAX_SAFE_INTEGER)
    n_failed_resamples: int = Field(ge=0)
    seed: int = Field(ge=0, le=MAX_SAFE_INTEGER)
    rescaled: bool
    interval_method: BootstrapInterval
    block_length: int | None = Field(default=None, ge=2, le=MAX_SAFE_INTEGER)

    @model_validator(mode="after")
    def _counts(self) -> Self:
        """Require at most as many failed resamples as resamples.

        Returns:
            Self: The unchanged diagnostics.

        Raises:
            ValueError: If more resamples failed than were drawn.
        """
        if self.n_failed_resamples > self.n_resamples:
            message = f"{self.n_failed_resamples} failed resamples of {self.n_resamples}"
            raise ValueError(message)
        return self


def _diagnostics_tag(value: object) -> str | None:
    """Tag the branch of the diagnostics union.

    Args:
        value (object): One of the diagnostics models or a dict.

    Returns:
        str | None: ``t0``, ``t1``, ``t0_correlated`` or ``t2b``; None if unknown.
    """
    return _tag_of(
        value,
        {
            T0Diagnostics: "t0",
            ProfileDiagnostics: "t1",
            CorrelatedNoiseDiagnostics: "t0_correlated",
            BootstrapDiagnostics: "t2b",
        },
        {
            "traces": "t1",
            "scaling_rule": "t0",
            "autocorrelation": "t0_correlated",
            "n_resamples": "t2b",
        },
    )


type Diagnostics = Annotated[
    Annotated[T0Diagnostics, Tag("t0")]
    | Annotated[ProfileDiagnostics, Tag("t1")]
    | Annotated[CorrelatedNoiseDiagnostics, Tag("t0_correlated")]
    | Annotated[BootstrapDiagnostics, Tag("t2b")],
    Discriminator(_diagnostics_tag),
]
"""The diagnostics of one uncertainty method."""

_KIND_OF: Final[Mapping[UncertaintyMethod, str]] = MappingProxyType(
    {
        "t0_covariance": "t0",
        "t1_profile_likelihood": "t1",
        "t0_correlated_noise": "t0_correlated",
        "t2b_parametric_bootstrap": "t2b",
        "t2b_residual_bootstrap": "t2b",
        "t2b_block_bootstrap": "t2b",
    }
)
"""The kind of diagnostics each method has."""

_SIGMA_METHOD_OF: Final[Mapping[UncertaintyMethod, SigmaMethod]] = MappingProxyType(
    {
        "t1_profile_likelihood": "profile_likelihood",
        "t0_correlated_noise": "correlated_noise_covariance",
        "t2b_parametric_bootstrap": "parametric_bootstrap",
        "t2b_residual_bootstrap": "residual_bootstrap",
        "t2b_block_bootstrap": "block_bootstrap",
    }
)
"""The sigma method of each method but T0, whose scaling decides between its two."""


class UncertaintyResult(BaseModel):
    """The one result type of every uncertainty method.

    Attributes:
        method (UncertaintyMethod): Which method produced it.
        parameters (tuple[ParameterUncertainty, ...]): At least one, unique names.
        covariance (CovarianceOrNone): The covariance of the parameters with a sigma;
            ``not_a_covariance_method`` for a profile-likelihood result.
        diagnostics (Diagnostics): Of the same method.
        verdict (Verdict): Whether the result can be defended; stored with it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    method: UncertaintyMethod
    parameters: tuple[ParameterUncertainty, ...] = Field(min_length=1)
    covariance: CovarianceOrNone
    diagnostics: Diagnostics
    verdict: Verdict

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require the parts to agree with the method and with each other.

        Returns:
            Self: The unchanged result.

        Raises:
            ValueError: If the names repeat, the diagnostics, the covariance, a Sigma method,
                a conditional mark or the verdict do not fit the method.
        """
        names = [parameter.name for parameter in self.parameters]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            message = f"duplicate parameter names: {duplicates}"
            raise ValueError(message)
        self._check_diagnostics()
        self._check_covariance()
        self._check_sigma_methods()
        self._check_conditional()
        self._check_positive()
        self._check_significance()
        self._check_required()
        self._check_refits()
        return self

    def _check_diagnostics(self) -> None:
        """Require diagnostics of the method.

        Raises:
            ValueError: If the diagnostics are of another method, a parametric bootstrap
                rescaled residuals, a block length is given for another method than the block
                bootstrap or missing there, or another method than the profile likelihood has an
                open interval.
        """
        diagnostics = self.diagnostics
        if diagnostics.kind != _KIND_OF[self.method]:
            message = f"diagnostics of kind {diagnostics.kind!r} do not fit method {self.method!r}"
            raise ValueError(message)
        if isinstance(diagnostics, BootstrapDiagnostics):
            if diagnostics.rescaled and self.method == "t2b_parametric_bootstrap":
                message = "a parametric bootstrap draws no residuals, so it rescales none"
                raise ValueError(message)
            if (diagnostics.block_length is not None) != (self.method == "t2b_block_bootstrap"):
                message = "a block length is given exactly for t2b_block_bootstrap"
                raise ValueError(message)
        opened = [p.name for p in self.parameters if p.open_intervals]
        if opened and self.method != "t1_profile_likelihood":
            message = f"only a profile-likelihood result has open intervals, got {opened}"
            raise ValueError(message)

    def _check_covariance(self) -> None:
        """Require a covariance that fits the method, the parameters and the verdict.

        Raises:
            ValueError: If a T1 result has a covariance or another reason than
                ``not_a_covariance_method``, another result says ``not_a_covariance_method``, a
                covariance name is no parameter or has no Sigma, or another result without a
                covariance does not name ``no_covariance`` or ``rank_deficient`` in its verdict.
        """
        covariance = self.covariance
        if self.method == "t1_profile_likelihood":
            if not (
                isinstance(covariance, NoCovariance)
                and covariance.reason == "not_a_covariance_method"
            ):
                message = "a profile-likelihood result has covariance not_a_covariance_method"
                raise ValueError(message)
            return
        if isinstance(covariance, NoCovariance):
            if covariance.reason == "not_a_covariance_method":
                message = (
                    f"a {self.method.partition('_')[0]} result never has the covariance reason "
                    "not_a_covariance_method"
                )
                raise ValueError(message)
            if not {"no_covariance", "rank_deficient"} & set(self.verdict.reasons):
                message = (
                    f"a {self.method.partition('_')[0]} result without a covariance names "
                    "no_covariance or rank_deficient in its verdict"
                )
                raise ValueError(message)
            return
        by_name = {parameter.name: parameter for parameter in self.parameters}
        unknown = [name for name in covariance.names if name not in by_name]
        if unknown:
            message = f"covariance names that are no parameter of this result: {unknown}"
            raise ValueError(message)
        missing = [n for n in covariance.names if not isinstance(by_name[n].sigma, Sigma)]
        if missing:
            message = f"covariance names that have no Sigma: {missing}"
            raise ValueError(message)

    def _check_sigma_methods(self) -> None:
        """Require every Sigma to carry the method that produced this result.

        Raises:
            ValueError: If a Sigma has another method than the result's.
        """
        expected: SigmaMethod
        if self.method == "t0_covariance":
            absolute = self.diagnostics.scaling == "absolute"
            expected = "t0_covariance_absolute" if absolute else "t0_covariance_scaled"
        else:
            expected = _SIGMA_METHOD_OF[self.method]
        for parameter in self.parameters:
            sigma = parameter.sigma
            if isinstance(sigma, Sigma) and sigma.method != expected:
                message = (
                    f"sigma method {sigma.method!r} of {parameter.name!r} does not fit "
                    f"this result; expected {expected!r}"
                )
                raise ValueError(message)

    def _check_conditional(self) -> None:
        """Require every Sigma of a T0 covariance to be conditional on exactly the held parameters.

        The covariance for correlated noise is one of them. A profile and a bootstrap re-fit the
        other parameters inside their bounds, so their sigma is conditional on nothing.

        Raises:
            ValueError: If a T1 or T2b parameter carries a mark, or a T0 Sigma is not marked with
                exactly the parameters the diagnostics list as held.
        """
        held = (
            tuple(sorted(set(self.diagnostics.at_bound)))
            if isinstance(self.diagnostics, T0Diagnostics | CorrelatedNoiseDiagnostics)
            else ()
        )
        for parameter in self.parameters:
            expected = held if isinstance(parameter.sigma, Sigma) else ()
            if parameter.conditional_on != expected:
                message = (
                    f"{parameter.name!r} is conditional on {list(parameter.conditional_on)}; "
                    f"the held parameters are {list(expected)}"
                )
                raise ValueError(message)

    def _check_significance(self) -> None:
        """Require ``component_not_significant`` exactly where the diagnostics list an amplitude.

        Raises:
            ValueError: If the reason and the list disagree, a profile-likelihood result names
                the reason, or a listed amplitude is no parameter with a Sigma whose Wald
                interval at `SIGNIFICANCE_LEVEL` contains 0.
        """
        diagnostics = self.diagnostics
        listed = diagnostics.not_significant if isinstance(diagnostics, T0Diagnostics) else ()
        if ("component_not_significant" in self.verdict.reasons) != bool(listed):
            message = (
                "component_not_significant is named exactly when the T0 diagnostics list an "
                f"amplitude that is not significant; listed {list(listed)}"
            )
            raise ValueError(message)
        if not listed or not isinstance(diagnostics, T0Diagnostics):
            return
        if diagnostics.quantile == "student_t" and diagnostics.dof < 1:
            message = "a scaled T0 result without a degree of freedom lists no amplitude"
            raise ValueError(message)
        by_name = {parameter.name: parameter for parameter in self.parameters}
        q = coverage_quantile(SIGNIFICANCE_LEVEL, diagnostics.quantile, diagnostics.dof)
        for name in listed:
            parameter = by_name.get(name)
            sigma = None if parameter is None else parameter.sigma
            if parameter is None or not isinstance(sigma, Sigma):
                message = f"{name!r} is listed as not significant but has no Sigma"
                raise ValueError(message)
            if abs(parameter.estimate) >= q * sigma.value:
                message = (
                    f"{name!r} is listed as not significant, but |estimate| = "
                    f"{abs(parameter.estimate):.6g} is at least {q:.6g} sigma"
                )
                raise ValueError(message)

    def _check_required(self) -> None:
        """Require ``component_not_required`` exactly where the diagnostics list a component.

        Raises:
            ValueError: If the reason and the list disagree, a component is listed twice, or a
                listed dchi2 is not below `NOT_REQUIRED_THRESHOLD`.
        """
        diagnostics = self.diagnostics
        listed = diagnostics.not_required if isinstance(diagnostics, T0Diagnostics) else ()
        if ("component_not_required" in self.verdict.reasons) != bool(listed):
            message = (
                "component_not_required is named exactly when the T0 diagnostics list a "
                f"component that is not required; listed {[d.component for d in listed]}"
            )
            raise ValueError(message)
        ids = [drop.component for drop in listed]
        if len(set(ids)) != len(ids):
            message = f"a component is listed as not required more than once: {ids}"
            raise ValueError(message)
        for drop in listed:
            if not not_required(drop.dchi2):
                message = (
                    f"component {drop.component!r} is listed as not required, but its dchi2 "
                    f"{drop.dchi2:.6g} is at least {NOT_REQUIRED_THRESHOLD}"
                )
                raise ValueError(message)

    def _check_refits(self) -> None:
        """Require ``bootstrap_refit_failed`` exactly where the diagnostics count a failed refit.

        Raises:
            ValueError: If the reason and the count disagree, or a parameter has a sigma or an
                interval although fewer than two resamples are left to give a spread.
        """
        found = self.diagnostics
        failed = found.n_failed_resamples if isinstance(found, BootstrapDiagnostics) else 0
        if ("bootstrap_refit_failed" in self.verdict.reasons) != (failed > 0):
            message = (
                "bootstrap_refit_failed is named exactly when a resample was left out; "
                f"{failed} were"
            )
            raise ValueError(message)
        if not isinstance(found, BootstrapDiagnostics):
            return
        if found.n_resamples - failed < _LEAST_RESAMPLES and any(
            isinstance(p.sigma, Sigma) or p.intervals for p in self.parameters
        ):
            message = f"fewer than {_LEAST_RESAMPLES} resamples left give no sigma and no interval"
            raise ValueError(message)

    def _check_positive(self) -> None:
        """Require the passed checks and the chi-squared reason that the diagnostics show.

        Only T0 under absolute scaling can test the given sigma against the residuals; a
        profile-likelihood result passes no check, and may carry the chi-squared reason of the
        T0 result of its fit, which its own diagnostics cannot show.

        Raises:
            ValueError: If the passed checks are not exactly those the diagnostics show, or a
                T0 result names ``chi2_inconsistent_with_sigma`` without, or misses it with, a
                ``chi2_z`` beyond `CHI2_Z_LIMIT`.
        """
        diagnostics = self.diagnostics
        if not isinstance(diagnostics, T0Diagnostics):
            if self.verdict.passed:
                message = (
                    f"verdict passed checks {list(self.verdict.passed)} do not fit the "
                    "diagnostics; expected []"
                )
                raise ValueError(message)
            return
        z = diagnostics.chi2_z
        tested = diagnostics.scaling == "absolute" and z is not None
        inconsistent = tested and z is not None and abs(z) > CHI2_Z_LIMIT
        expected: tuple[PositiveCheck, ...] = (
            ("chi2_consistent_with_sigma",) if tested and not inconsistent else ()
        )
        if self.verdict.passed != expected:
            message = (
                f"verdict passed checks {list(self.verdict.passed)} do not fit the diagnostics; "
                f"expected {list(expected)}"
            )
            raise ValueError(message)
        if ("chi2_inconsistent_with_sigma" in self.verdict.reasons) != inconsistent:
            message = (
                "chi2_inconsistent_with_sigma is named exactly when an absolute T0 result has "
                f"|chi2_z| > {CHI2_Z_LIMIT}"
            )
            raise ValueError(message)


class ParameterInterval(BaseModel):
    """One parameter of an `IntervalEstimate`.

    Attributes:
        name (str): The parameter name.
        estimate (Finite): The fitted value; finite.
        sigma (float | None): Standard uncertainty, positive; None if there is none.
        lower (Finite | None): Lower edge; None where there is no interval.
        upper (Finite | None): Upper edge; None exactly when ``lower`` is; not below ``estimate``.
        lower_at_bound (bool): The lower edge is a parameter bound.
        upper_at_bound (bool): The upper edge is a parameter bound.
        conditional_on (tuple[str, ...]): The held parameters the sigma is conditional on, as
            in `ParameterUncertainty`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    estimate: Finite
    sigma: float | None = Field(gt=0, allow_inf_nan=False)
    lower: Finite | None
    upper: Finite | None
    lower_at_bound: bool = False
    upper_at_bound: bool = False
    conditional_on: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _edges(self) -> Self:
        """Require both edges or none, around the estimate.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: If one edge is missing or the estimate lies outside the edges.
        """
        if (self.lower is None) != (self.upper is None):
            message = f"{self.name!r}: lower and upper must both be given or both be None"
            raise ValueError(message)
        if (
            self.lower is not None
            and self.upper is not None
            and not self.lower <= self.estimate <= self.upper
        ):
            message = f"{self.name!r}: the estimate {self.estimate} is outside its interval"
            raise ValueError(message)
        return self


class IntervalEstimate(BaseModel):
    """The parameters of a fit with intervals at one level, from one uncertainty method.

    Attributes:
        method (UncertaintyMethod): The method the intervals come from.
        level (float): Coverage, strictly between 0 and 1.
        parameters (tuple[ParameterInterval, ...]): One row per parameter that has an
            uncertainty; a parameter that was held fixed has none.
        covariance (Covariance | None): The covariance, for a T0 result that has one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: UncertaintyMethod
    level: float = Field(gt=0, lt=1, allow_inf_nan=False)
    parameters: tuple[ParameterInterval, ...]
    covariance: Covariance | None = None


class UncertaintyError(SpectraFitError, ValueError):
    """An interval cannot be derived from an uncertainty result."""


def _check_level(level: float) -> None:
    """Refuse a coverage outside (0, 1).

    Args:
        level (float): The requested coverage.

    Raises:
        UncertaintyError: If the level is not strictly between 0 and 1.
    """
    if not (math.isfinite(level) and 0.0 < level < 1.0):
        problem = f"level {level!r} is not strictly between 0 and 1"
        raise UncertaintyError(problem, "ask for a coverage such as 0.95")


_TINY: Final = 1e-300
"""Lentz's guard against a zero denominator in the continued fraction."""

_CF_EPS: Final = 2.0**-53
"""The continued fraction stops when a step changes it by less than one rounding."""

_STIRLING_FROM: Final = 10.0
"""From this argument on, four Stirling terms give ``lgamma`` differences to rounding."""

_CORNISH_FISHER_DOF: Final = 100_000
"""From this many degrees of freedom on, the Cornish-Fisher series replaces the incomplete beta;
its next term is below 1e-20 there, while the beta's continued fraction loses digits."""


def _omega(x: float) -> float:
    """Return the Stirling remainder ``lgamma(x) - ((x - 1/2) log x - x + log(2 pi) / 2)``.

    Args:
        x (float): At least 10, where four terms are exact to rounding.

    Returns:
        float: The remainder.
    """
    x2 = x * x
    return (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - 1.0 / (1680.0 * x2)) / x2) / x2) / x


def _log_gamma_ratio(a: float, b: float) -> float:
    """Return ``lgamma(a + b) - lgamma(a)`` without the cancellation of the difference.

    Args:
        a (float): Positive.
        b (float): Positive and small against ``a``.

    Returns:
        float: The log of ``Gamma(a + b) / Gamma(a)``.
    """
    if a < _STIRLING_FROM:
        return math.lgamma(a + b) - math.lgamma(a)
    return (a - 0.5) * math.log1p(b / a) + b * math.log(a + b) - b + _omega(a + b) - _omega(a)


def _beta_coefficients(a: float, b: float, x: float) -> Iterator[float]:
    """Yield the coefficients ``d_1, d_2, ...`` of the fraction of the incomplete beta.

    They are those of DLMF 8.17.23 (https://dlmf.nist.gov/8.17.E23). In ``d_1`` the shape ``a``
    cancels.

    Args:
        a (float): First shape, positive.
        b (float): Second shape, positive.
        x (float): In (0, 1).

    Yields:
        float: The next coefficient, without end.
    """
    yield -(a + b) * x / (a + 1.0)
    for k in itertools.count(1):
        middle = a + 2 * k
        yield k * (b - k) * x / ((a - 1.0 + 2 * k) * middle)
        yield -(a + k) * (a + b + k) * x / (middle * (a + 1.0 + 2 * k))


def _off_zero(value: float) -> float:
    """Return the value, or `_TINY` in its place when it is not larger than that."""
    return value if abs(value) > _TINY else _TINY


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Return the continued fraction of the regularised incomplete beta.

    It is ``1 / (1 + d_1 / (1 + d_2 / (1 + ...)))`` of DLMF 8.17.22 with the coefficients of
    `_beta_coefficients`. The modified Lentz method evaluates it from the front: each coefficient
    multiplies the value by the ratio of two neighbouring approximants (W. J. Lentz, Appl. Opt. 15,
    668 (1976); I. J. Thompson and A. R. Barnett, J. Comput. Phys. 64, 490 (1986)).

    Args:
        a (float): First shape, positive.
        b (float): Second shape, positive.
        x (float): In (0, 1), below ``(a + 1) / (a + b + 2)`` where the fraction converges fast.

    Returns:
        float: The fraction; ``I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * fraction``.

    Raises:
        UncertaintyError: If a pair of coefficients still changes the value by more than one
            rounding after ``200 + 20 sqrt(max(a, b))`` pairs.
    """
    coefficients = _beta_coefficients(a, b, x)
    lower = 1.0 / _off_zero(1.0 + next(coefficients))
    upper = 1.0
    value = lower
    pairs = 200 + int(20.0 * math.sqrt(max(a, b)))
    for position, coefficient in enumerate(itertools.islice(coefficients, 2 * pairs), start=1):
        lower = 1.0 / _off_zero(1.0 + coefficient * lower)
        upper = _off_zero(1.0 + coefficient / upper)
        ratio = lower * upper
        value *= ratio
        if position % 2 == 0 and abs(ratio - 1.0) <= _CF_EPS:
            return value
    problem = f"the incomplete beta with shapes {a:.6g}, {b:.6g} did not converge"
    raise UncertaintyError(problem, "report the degrees of freedom of this fit")


def _beta_tail(a: float, b: float, x: float, y: float) -> float:
    """Return the regularised incomplete beta ``I_x(a, b)``.

    Args:
        a (float): First shape, positive.
        b (float): Second shape, positive.
        x (float): In (0, 1).
        y (float): ``1 - x``, formed by the caller without a difference of near numbers; positive.

    Returns:
        float: The probability.
    """
    direct = x < (a + 1.0) / (a + b + 2.0)
    # Beyond that limit the fraction converges slowly: take I_x(a, b) = 1 - I_y(b, a).
    lead, other, at = (a, b, x) if direct else (b, a, y)
    fraction = _beta_fraction(lead, other, at)
    log_x = math.log1p(-y) if y < x else math.log(x)
    log_y = math.log1p(-x) if x < y else math.log(y)
    weight = math.exp(_log_gamma_ratio(a, b) - math.lgamma(b) + a * log_x + b * log_y)
    probability = weight * fraction / lead
    return probability if direct else 1.0 - probability


def variance_ratio_tail(ratio: float, upper: float, lower: float) -> float:
    r"""Return :math:`P(F > r)` of Fisher's F, the ratio of two estimates of one variance.

    It is :math:`I_x(\nu_2/2, \nu_1/2)` with :math:`x = \nu_2 / (\nu_2 + \nu_1 r)`. The
    degrees of freedom need not be whole numbers.

    Args:
        ratio (float): The ratio :math:`r`, not negative; infinity has the probability 0.
        upper (float): Degrees of freedom :math:`\nu_1` of the estimate above the line, positive.
        lower (float): Degrees of freedom :math:`\nu_2` of the one below, positive.

    Returns:
        float: The probability of a larger ratio.

    Examples:
        >>> round(variance_ratio_tail(1.0, 38.0, 38.0), 6)
        0.5
        >>> round(variance_ratio_tail(4.0, 2.0, 4.0), 6)
        0.111111
    """
    scaled = upper * ratio
    if math.isinf(scaled):
        return 0.0
    x, y = lower / (lower + scaled), scaled / (lower + scaled)
    if y == 0.0:
        return 1.0
    return _beta_tail(lower / 2.0, upper / 2.0, x, y) if x > 0.0 else 0.0


def _student_t_tail(t: float, dof: int) -> float:
    """Return ``P(|T| > t)`` for Student t with ``dof`` degrees of freedom.

    It is ``I_x(dof/2, 1/2)`` with ``x = dof / (dof + t^2)``; ``1 - x`` is formed directly so
    that a large ``dof`` loses no digits. At ``t = 0``, and wherever ``t^2 / (dof + t^2)``
    underflows to 0 (``t`` below about ``1.5e-162 sqrt(dof)``), the tail is 1.

    Args:
        t (float): Not negative.
        dof (int): At least 1.

    Returns:
        float: The two-sided tail probability.
    """
    a, b = dof / 2.0, 0.5
    t2 = t * t
    x, y = dof / (dof + t2), t2 / (dof + t2)
    if y == 0.0:  # t = 0, or t2 or y underflowed: math.log(0.0) below would raise
        return 1.0
    return _beta_tail(a, b, x, y)


def _cornish_fisher(z: float, dof: int) -> float:
    """Return the Student t quantile from the normal one by its series in ``1 / dof``.

    Args:
        z (float): The normal quantile.
        dof (int): Degrees of freedom, large.

    Returns:
        float: ``z`` plus four correction terms (Abramowitz and Stegun 26.7.5).
    """
    z2 = z * z
    g1 = (z2 + 1.0) * z / 4.0
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
    return z + (g1 + (g2 + (g3 + g4 / dof) / dof) / dof) / dof


@functools.cache
def _student_t(level: float, dof: int) -> float:
    """Return ``t`` with ``P(|T| <= t) = level`` for Student t with ``dof`` degrees of freedom.

    Bisection on the tail, which falls monotonically in ``t``, to the last representable step.

    Args:
        level (float): Coverage, strictly between 0 and 1.
        dof (int): At least 1.

    Returns:
        float: The two-sided quantile.
    """
    z = NormalDist().inv_cdf((1.0 + level) / 2.0)
    if dof >= _CORNISH_FISHER_DOF:
        return _cornish_fisher(z, dof)
    target = 1.0 - level
    lower, upper = 0.0, max(z, 1.0)
    while _student_t_tail(upper, dof) > target:
        lower, upper = upper, 2.0 * upper
    middle = 0.5 * (lower + upper)
    while lower < middle < upper:
        if _student_t_tail(middle, dof) > target:
            lower = middle
        else:
            upper = middle
        middle = 0.5 * (lower + upper)
    return upper


def coverage_quantile(level: float, quantile: QuantileFamily, dof: int) -> float:
    """Return the two-sided quantile ``q`` of a level: ``P(|X| <= q) = level``.

    ``X`` is standard normal for ``normal`` and Student t with ``dof`` degrees of freedom for
    ``student_t``; the interval is ``estimate -+ q * sigma``.

    Args:
        level (float): Coverage, strictly between 0 and 1.
        quantile (QuantileFamily): The family.
        dof (int): Degrees of freedom; used by ``student_t`` only, which needs at least 1.

    Returns:
        float: The quantile.

    Raises:
        UncertaintyError: If the level is outside (0, 1), or ``student_t`` has ``dof < 1``.

    Examples:
        >>> round(coverage_quantile(0.95, "normal", 3), 6)
        1.959964
        >>> round(coverage_quantile(0.95, "student_t", 3), 6)
        3.182446
    """
    _check_level(level)
    if quantile == "normal":
        return NormalDist().inv_cdf((1.0 + level) / 2.0)
    if dof < 1:
        problem = f"a Student t quantile needs at least one degree of freedom, got {dof}"
        raise UncertaintyError(problem, "fit fewer parameters or more points")
    return _student_t(level, dof)


def interval_threshold(level: float, quantile: QuantileFamily, dof: int) -> float:
    """Return the chi-squared rise whose crossing on a profile gives the interval at a level.

    The square of `coverage_quantile`; for ``normal`` the coverage levels keep the stored
    constants 1 and `CHI2_1_95`.

    Args:
        level (float): Coverage, strictly between 0 and 1.
        quantile (QuantileFamily): The family.
        dof (int): Degrees of freedom, as in `coverage_quantile`.

    Returns:
        float: The threshold.

    Examples:
        >>> interval_threshold(0.95, "normal", 3) == CHI2_1_95
        True
    """  # raised by coverage_quantile
    if quantile == "normal":
        for gate, constant in zip(GATE_LEVELS, (1.0, CHI2_1_95), strict=True):
            if level == gate:
                return constant
    return coverage_quantile(level, quantile, dof) ** 2


def _wald(parameter: ParameterUncertainty, sigma: float, q: float) -> ParameterInterval:
    """Return the symmetric interval ``estimate -+ q * sigma``.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float): Its standard uncertainty.
        q (float): The quantile of the level, normal or Student t.

    Returns:
        ParameterInterval: The row.

    Raises:
        UncertaintyError: If the edges are not finite.
    """
    half = q * sigma
    lower, upper = parameter.estimate - half, parameter.estimate + half
    if not (math.isfinite(lower) and math.isfinite(upper)):
        problem = f"the interval of {shorten(parameter.name)} is not finite"
        raise UncertaintyError(problem, "use a smaller level or check the sigma")
    return ParameterInterval(
        name=parameter.name,
        estimate=parameter.estimate,
        sigma=sigma,
        lower=lower,
        upper=upper,
        conditional_on=parameter.conditional_on,
    )


def _crossing(
    values: tuple[float, ...], rises: tuple[float, ...], start: int, step: int, t: float
) -> float | None:
    """Walk from the minimum of a trace and interpolate where the rise first reaches ``t``.

    The interpolation is linear in the square root of the rise, as the profile's own edge
    search; a quadratic profile, the linear-model case, is then read exactly.

    Args:
        values (tuple[float, ...]): Ascending parameter values.
        rises (tuple[float, ...]): The chi-squared rise at each value.
        start (int): Index of the minimum.
        step (int): ``-1`` to walk to the lower edge, ``1`` to the upper.
        t (float): The threshold.

    Returns:
        float | None: The crossing; None if the trace does not reach ``t`` on that side, or the
            minimum itself is already at or above ``t``.
    """
    previous = start
    if rises[previous] >= t:
        return None
    index = start + step
    while 0 <= index < len(values):
        if rises[index] >= t:
            root, near, far = math.sqrt(t), math.sqrt(rises[previous]), math.sqrt(rises[index])
            fraction = (root - near) / (far - near)
            return values[previous] + fraction * (values[index] - values[previous])
        previous, index = index, index + step
    return None


def _without_edges(parameter: ParameterUncertainty, sigma: float) -> ParameterInterval:
    """Return the row of a profiled parameter whose interval does not close at both sides.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float): Its half-width from the profile.

    Returns:
        ParameterInterval: The row; both edges are None.
    """
    return ParameterInterval(
        name=parameter.name,
        estimate=parameter.estimate,
        sigma=sigma,
        lower=None,
        upper=None,
        conditional_on=parameter.conditional_on,
    )


def _from_trace(
    parameter: ParameterUncertainty, sigma: float, diagnostics: ProfileDiagnostics, t: float
) -> ParameterInterval:
    """Return the interval of a parameter interpolated from its profile trace.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float): Its half-width from the profile.
        diagnostics (ProfileDiagnostics): The profiles.
        t (float): The chi-squared threshold of the level.

    Returns:
        ParameterInterval: The row; both edges are None if the trace does not reach ``t`` on
            either side.

    Raises:
        UncertaintyError: If the parameter has no trace, or the interpolated interval does
            not contain the estimate.
    """
    trace = next((x for x in diagnostics.traces if x.name == parameter.name), None)
    if trace is None:
        problem = (
            f"{shorten(parameter.name)} has neither a stored interval at this level "
            "nor a profile trace"
        )
        raise UncertaintyError(problem, "run the profile for it, or ask for a stored level")
    minimum = min(range(len(trace.values)), key=lambda i: trace.delta_chi2[i])
    lower = _crossing(trace.values, trace.delta_chi2, minimum, -1, t)
    upper = _crossing(trace.values, trace.delta_chi2, minimum, 1, t)
    if lower is None or upper is None:
        return _without_edges(parameter, sigma)
    if not lower <= parameter.estimate <= upper:
        problem = f"the profile of {shorten(parameter.name)} does not bracket its estimate"
        raise UncertaintyError(problem, "re-run the profile from the fitted endpoint")
    return ParameterInterval(
        name=parameter.name,
        estimate=parameter.estimate,
        sigma=sigma,
        lower=lower,
        upper=upper,
        conditional_on=parameter.conditional_on,
    )


def _stored(
    parameter: ParameterUncertainty, sigma: float | None, level: float
) -> ParameterInterval | None:
    """Return the stored interval at a level, if there is one.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float | None): Its half-width from the profile; None for a parameter whose
            profile gives no sigma, such as one truncated at a bound.
        level (float): The requested coverage.

    Returns:
        ParameterInterval | None: The row from the interval within 1e-12 of ``level``; None if
            none is stored.
    """
    for interval in parameter.intervals:
        if abs(interval.level - level) <= _LEVEL_TOLERANCE:
            return ParameterInterval(
                name=parameter.name,
                estimate=parameter.estimate,
                sigma=sigma,
                lower=interval.lower,
                upper=interval.upper,
                lower_at_bound=interval.lower_at_bound,
                upper_at_bound=interval.upper_at_bound,
                conditional_on=parameter.conditional_on,
            )
    return None


def _t1_row(
    parameter: ParameterUncertainty, sigma: float, diagnostics: ProfileDiagnostics, level: float
) -> ParameterInterval:
    """Return the row of a T1 parameter: the stored interval, else the trace.

    Where an open interval is stored at the level, the row has no edges: a `ParameterInterval`
    takes both or none, and the trace must not close what the result says is open.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float): Its half-width from the profile.
        diagnostics (ProfileDiagnostics): The profiles.
        level (float): The requested coverage.

    Returns:
        ParameterInterval: The row.

    Raises:
        UncertaintyError: If nothing is stored at the level and its `interval_threshold` is
            above the profile's ``max_threshold``; see `_from_trace` for the rest.
    """
    stored = _stored(parameter, sigma, level)
    if stored is not None:
        return stored
    if any(abs(i.level - level) <= _LEVEL_TOLERANCE for i in parameter.open_intervals):
        return _without_edges(parameter, sigma)
    threshold = interval_threshold(level, diagnostics.quantile, diagnostics.dof)
    if threshold > diagnostics.max_threshold * (1.0 + _THRESHOLD_SLACK):
        problem = (
            f"level {level} needs a chi-squared threshold of {threshold:.6g}, above the "
            f"{diagnostics.max_threshold:.6g} the profiles were run to"
        )
        raise UncertaintyError(problem, "re-run the profiles to a larger threshold")
    return _from_trace(parameter, sigma, diagnostics, threshold)


def _t2b_row(parameter: ParameterUncertainty, sigma: float, level: float) -> ParameterInterval:
    """Return the row of a bootstrapped parameter: its stored interval.

    Args:
        parameter (ParameterUncertainty): The parameter.
        sigma (float): The spread of its resamples.
        level (float): The requested coverage.

    Returns:
        ParameterInterval: The row.

    Raises:
        UncertaintyError: If no interval is stored at the level; the resamples that would give
            one are not stored.
    """
    stored = _stored(parameter, sigma, level)
    if stored is None:
        problem = f"{shorten(parameter.name)} has no bootstrap interval at level {level}"
        raise UncertaintyError(problem, "ask for a stored level, or bootstrap again with this one")
    return stored


def as_interval_estimate(result: UncertaintyResult, level: float) -> IntervalEstimate:
    """Derive the intervals of a result at a level, without a new fit.

    A parameter that is fixed or tied is left out. A parameter with another `NoSigma` is kept with
    no sigma; it has no edges either, except in a T1 or bootstrap result that stores an interval
    within 1e-12 of ``level`` for it (a profile truncated at a bound), which is returned with its
    bound flags. For a T0 result the edges are the Wald interval ``estimate -+ q * sigma`` with
    ``q`` the `coverage_quantile` of the stored quantile family: normal for absolute scaling,
    Student t with the fit's ``dof`` for scaled. For a T1 result a stored interval within 1e-12 of
    ``level`` is used with its bound flags; else, if the `interval_threshold` of the level is within
    the profile's ``max_threshold``, each edge is interpolated on the parameter's trace (linearly in
    the square root of the rise) from its minimum outward, and an edge the trace does not reach is
    None (and so is the other, as an interval has both or none). A level stored as open at one side
    has no edges here for the same reason, whatever the trace says. A covariance for correlated
    noise is read as T0, and a bootstrap only at its stored levels. Every row carries the
    parameter's conditional mark.

    Args:
        result (UncertaintyResult): The result.
        level (float): Coverage, strictly between 0 and 1.

    Returns:
        IntervalEstimate: One row per parameter that has an uncertainty; the covariance of a
            T0 result that has one, else None.

    Raises:
        UncertaintyError: If the level is outside (0, 1); for T1, if no interval is stored at
            the level and its threshold is above ``max_threshold`` or a parameter has no trace;
            for a bootstrap, if no interval is stored at the level.
    """  # noqa: DOC502  # raised by the helpers
    _check_level(level)
    diagnostics = result.diagnostics
    rows: list[ParameterInterval] = []
    for parameter in result.parameters:
        sigma = parameter.sigma
        if isinstance(sigma, NoSigma):
            if sigma.reason in NOT_VARIED:
                continue
            stored = (
                _stored(parameter, None, level)
                if isinstance(diagnostics, ProfileDiagnostics | BootstrapDiagnostics)
                else None
            )
            rows.append(
                stored
                if stored is not None
                else ParameterInterval(
                    name=parameter.name,
                    estimate=parameter.estimate,
                    sigma=None,
                    lower=None,
                    upper=None,
                )
            )
            continue
        match diagnostics:
            case T0Diagnostics() | CorrelatedNoiseDiagnostics():
                q = coverage_quantile(level, diagnostics.quantile, diagnostics.dof)
                rows.append(_wald(parameter, sigma.value, q))
            case ProfileDiagnostics():
                rows.append(_t1_row(parameter, sigma.value, diagnostics, level))
            case BootstrapDiagnostics():
                rows.append(_t2b_row(parameter, sigma.value, level))
            case _:
                assert_never(diagnostics)
    covariance = result.covariance if isinstance(result.covariance, Covariance) else None
    return IntervalEstimate(
        method=result.method, level=level, parameters=tuple(rows), covariance=covariance
    )
