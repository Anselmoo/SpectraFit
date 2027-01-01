"""The difference of two values with a mandatory `DiffBasis`.

A difference ``b - a`` between two results is only stated in sigma units together with the
basis its sigma rests on, so a reader can tell a bound from a measured spread:

- `IndependentBound`: ``sqrt(sigma_a**2 + sigma_b**2)``. It treats the operands as independent;
  for two results from the same raw data the correlation is usually positive, and then this
  sigma is an upper bound on the true one.
- `CovarianceGiven`: ``sqrt(sigma_a**2 + sigma_b**2 - 2 * cov)`` with the covariance supplied.
- `PairedBootstrap`: resampling the noise once and fitting both sides on each resample. The variant
  is known and validates; this version cannot compute it and raises `NotYetAvailableError`.

There is no default basis: a diff without one is refused. A one-sided sigma (dividing by the
sigma of only one operand) is refused as well, and so is a diff where neither operand has a
sigma. A systematic shift, such as a calibration change, is not statistical: it is named next
to sigma in the result and never added into it.
"""

import math
import sys
from typing import Annotated, Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import NotYetAvailableError, SpectraFitError
from spectrafit.project.uncertainty import Finite, NoSigma, Sigma, Uncertainty

__all__ = [
    "CovarianceGiven",
    "Diff",
    "DiffBasis",
    "DiffError",
    "DiffResult",
    "DiffSide",
    "IndependentBound",
    "PairedBootstrap",
    "SystematicShift",
    "diff",
]

PAIRED_BOOTSTRAP_PLAN: Final = "a later release"
"""When the paired bootstrap basis is planned."""

PAIRED_BOOTSTRAP_ISSUE: Final = "paired bootstrap of a difference"
"""What the plan covers, in words."""

_ROUNDING: Final = 1e-9
"""Most that a supplied correlation may exceed one in magnitude before it is refused."""

_DEGENERATE: Final = 8 * sys.float_info.epsilon
"""Least radicand, relative to ``sigma_a**2 + sigma_b**2``, of a usable covariance_given sigma.

Below it the combined variance is lost in the rounding of its three terms, so a computed sigma
would be noise, or zero for fully correlated equal operands.
"""


class DiffError(SpectraFitError, ValueError):
    """A difference cannot be stated with the operands and basis given."""


class IndependentBound(BaseModel):
    """Combine the operand sigmas in quadrature, as if the operands were independent.

    Attributes:
        kind (Literal['independent_bound']): Tag of the `DiffBasis` union; required.

    Examples:
        >>> IndependentBound(kind="independent_bound").kind
        'independent_bound'
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["independent_bound"]


class CovarianceGiven(BaseModel):
    """Combine the operand sigmas with a supplied covariance of the two operands.

    Attributes:
        kind (Literal['covariance_given']): Tag of the `DiffBasis` union; required.
        covariance (Finite): The covariance of operand a and operand b.

    Examples:
        >>> CovarianceGiven(kind="covariance_given", covariance=0.5).covariance
        0.5
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["covariance_given"]
    covariance: Finite


class PairedBootstrap(BaseModel):
    """Resample the noise once and fit both sides on each resample; not in this version.

    Attributes:
        kind (Literal['paired_bootstrap']): Tag of the `DiffBasis` union; required.

    Examples:
        >>> PairedBootstrap(kind="paired_bootstrap").kind
        'paired_bootstrap'
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["paired_bootstrap"]


type DiffBasis = Annotated[
    IndependentBound | CovarianceGiven | PairedBootstrap, Field(discriminator="kind")
]
"""What the sigma of a difference rests on; no default and no one-sided variant."""


class DiffSide(BaseModel):
    """One operand of a difference: a value and its uncertainty.

    Attributes:
        value (Finite): The value.
        uncertainty (Uncertainty): Its `Sigma`, or the typed reason there is none.

    Examples:
        >>> side = DiffSide(value=1.0, uncertainty=Sigma(value=0.1, method="engine_covariance"))
        >>> side.value
        1.0
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    value: Finite
    uncertainty: Uncertainty


class SystematicShift(BaseModel):
    """A named systematic shift reported next to sigma, never added into it.

    Attributes:
        name (str): What causes the shift, e.g. ``"Calibrate(+0.15 eV)"``; not empty.
        value (Finite): The size of the shift in the unit of the operands.

    Examples:
        >>> SystematicShift(name="Calibrate(+0.15 eV)", value=0.15).name
        'Calibrate(+0.15 eV)'
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    name: str = Field(min_length=1)
    value: Finite


class DiffResult(BaseModel):
    """A difference ``b - a`` with its sigma, its basis and the named systematic shifts.

    Attributes:
        delta (Finite): ``b.value - a.value``.
        sigma (Finite): The combined statistical sigma of `delta` under `basis`; positive.
        basis (DiffBasis): What `sigma` rests on.
        shifts (tuple[SystematicShift, ...]): Systematic shifts named next to `sigma`; they
            are not part of it.

    Examples:
        >>> result = DiffResult(
        ...     delta=0.3, sigma=0.5, basis=IndependentBound(kind="independent_bound")
        ... )
        >>> result.basis.kind, result.shifts
        ('independent_bound', ())
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    delta: Finite
    sigma: Finite = Field(gt=0)
    basis: DiffBasis
    shifts: tuple[SystematicShift, ...] = ()

    @property
    def significance(self) -> float:
        """Give `delta` in units of `sigma`.

        Returns:
            float: ``delta / sigma``; systematic shifts do not enter it.

        Examples:
            >>> DiffResult(
            ...     delta=1.0, sigma=0.5, basis=IndependentBound(kind="independent_bound")
            ... ).significance
            2.0
        """
        return self.delta / self.sigma


class Diff(BaseModel):
    """A requested difference ``b - a``: both operands, the mandatory basis and the shifts.

    Validation refuses a missing basis (a required field), an unknown basis such as
    ``one_sided``, an operand pair where only one side has a sigma, and a pair where neither
    has one.

    Attributes:
        a (DiffSide): The operand subtracted.
        b (DiffSide): The operand subtracted from.
        basis (DiffBasis): What the combined sigma rests on; required.
        shifts (tuple[SystematicShift, ...]): Systematic shifts to name next to sigma.

    Examples:
        >>> one = Sigma(value=0.3, method="engine_covariance")
        >>> request = Diff(
        ...     a=DiffSide(value=1.0, uncertainty=one),
        ...     b=DiffSide(value=1.5, uncertainty=Sigma(value=0.4, method="engine_covariance")),
        ...     basis=IndependentBound(kind="independent_bound"),
        ... )
        >>> request.result().sigma
        0.5
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    a: DiffSide
    b: DiffSide
    basis: DiffBasis
    shifts: tuple[SystematicShift, ...] = ()

    @model_validator(mode="after")
    def _both_sides_have_sigma(self) -> Self:
        """Refuse a one-sided sigma and a diff where neither operand has a sigma.

        Returns:
            Self: The diff, unchanged.
        """
        _sigmas(self.a, self.b)
        return self

    def result(self) -> DiffResult:
        """Compute ``b - a`` and its sigma under the basis.

        For `CovarianceGiven`, a covariance beyond ``sigma_a * sigma_b`` in magnitude or one
        that leaves no usable variance raises `DiffError`.

        Returns:
            DiffResult: The difference, its sigma, the basis and the shifts, unchanged.

        Raises:
            NotYetAvailableError: For `PairedBootstrap`, which this version cannot compute.
        """
        sigma_a, sigma_b = _sigmas(self.a, self.b)
        basis = self.basis
        match basis:
            case IndependentBound():
                sigma = math.hypot(sigma_a, sigma_b)
            case CovarianceGiven():
                sigma = _with_covariance(sigma_a, sigma_b, basis.covariance)
            case PairedBootstrap():
                raise NotYetAvailableError(
                    basis.kind, PAIRED_BOOTSTRAP_PLAN, PAIRED_BOOTSTRAP_ISSUE
                )
            case _:
                assert_never(basis)
        return DiffResult.model_validate(
            {
                "delta": self.b.value - self.a.value,
                "sigma": sigma,
                "basis": basis,
                "shifts": self.shifts,
            }
        )


def _sigmas(a: DiffSide, b: DiffSide) -> tuple[float, float]:
    """Give the sigmas of both operands, refusing a one-sided or missing sigma.

    Args:
        a (DiffSide): The operand subtracted.
        b (DiffSide): The operand subtracted from.

    Returns:
        tuple[float, float]: Sigma of a, sigma of b.

    Raises:
        DiffError: If only one operand has a sigma, or neither has one.
    """
    sigma_a = _sigma_or_none(a)
    sigma_b = _sigma_or_none(b)
    if sigma_a is not None and sigma_b is not None:
        return sigma_a, sigma_b
    if sigma_a is None and sigma_b is None:
        problem = "neither operand of the diff has a sigma"
        raise DiffError(problem, "give both operands a sigma before stating it in sigma units")
    missing = "a" if sigma_a is None else "b"
    problem = f"only one operand of the diff has a sigma; operand {missing} has none"
    raise DiffError(problem, "give both operands a sigma; a one-sided sigma is banned")


def _sigma_or_none(side: DiffSide) -> float | None:
    """Give the sigma of an operand, or None where it has the typed reason for none.

    Args:
        side (DiffSide): An operand.

    Returns:
        float | None: Its sigma; None for `NoSigma`.
    """
    uncertainty = side.uncertainty
    match uncertainty:
        case Sigma():
            return uncertainty.value
        case NoSigma():
            return None
        case _:
            assert_never(uncertainty)


def _with_covariance(sigma_a: float, sigma_b: float, covariance: float) -> float:
    """Give ``sqrt(sigma_a**2 + sigma_b**2 - 2 * covariance)``, computed scaled.

    Every term is divided by the larger sigma squared first, so neither the squares nor the
    covariance overflow or underflow on the way.

    Args:
        sigma_a (float): Sigma of operand a; positive.
        sigma_b (float): Sigma of operand b; positive.
        covariance (float): Their covariance; finite.

    Returns:
        float: The combined sigma; positive.

    Raises:
        DiffError: If ``|covariance| > sigma_a * sigma_b`` (beyond rounding), or if the
            radicand is not above `_DEGENERATE` times ``sigma_a**2 + sigma_b**2``.
    """
    scale = max(sigma_a, sigma_b)
    ra = sigma_a / scale
    rb = sigma_b / scale
    rc = covariance / scale / scale
    correlation = covariance / sigma_a / sigma_b
    if abs(correlation) > 1 + _ROUNDING:
        problem = "the covariance exceeds sigma_a * sigma_b in magnitude (|correlation| > 1)"
        raise DiffError(problem, "supply the covariance of the two operands")
    squares = ra * ra + rb * rb
    radicand = math.fsum((ra * ra, rb * rb, -2 * rc))
    if radicand <= _DEGENERATE * squares:
        problem = "the covariance leaves no usable variance for the diff"
        raise DiffError(problem, "check the covariance; fully correlated equal operands have none")
    return scale * math.sqrt(radicand)


def diff(a: DiffSide, b: DiffSide, *, basis: DiffBasis | None) -> DiffResult:
    """Compute ``b - a`` with its sigma under a mandatory basis.

    Args:
        a (DiffSide): The operand subtracted.
        b (DiffSide): The operand subtracted from.
        basis (DiffBasis | None): What the sigma rests on; None is refused, there is no
            default.

    Returns:
        DiffResult: The difference, its sigma and the basis.

    `Diff.result` raises `NotYetAvailableError` for `PairedBootstrap`.

    Raises:
        DiffError: If the basis is missing, the sigma is one-sided or missing, or the
            covariance is unusable.

    Examples:
        >>> s = Sigma(value=3.0, method="engine_covariance")
        >>> t = Sigma(value=4.0, method="engine_covariance")
        >>> diff(
        ...     DiffSide(value=0.0, uncertainty=s),
        ...     DiffSide(value=1.0, uncertainty=t),
        ...     basis=IndependentBound(kind="independent_bound"),
        ... ).sigma
        5.0
    """
    if basis is None:
        problem = "a diff without a DiffBasis is refused"
        raise DiffError(problem, "pass IndependentBound, CovarianceGiven or PairedBootstrap")
    _sigmas(a, b)
    return Diff(a=a, b=b, basis=basis).result()
