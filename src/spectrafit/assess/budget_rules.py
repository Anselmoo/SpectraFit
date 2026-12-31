r"""The formulas of the uncertainty budget, over plain floats.

Three rules, each with a method id:

- `propagate`, the law of propagation of uncertainty (JCGM 100:2008, 5.1.2 and 5.2.2) over
  effects :math:`a_i = c_i\,u(x_i)`, a sensitivity times a standard uncertainty:
  :math:`u_c^2 = \sum_i a_i^2 + 2 \sum_{i<j} r_{ij}\,a_i a_j`.
- `rectangular_term`, a declared bracket read as a rectangular distribution (JCGM 100:2008, 4.3.7)
  with the offset of the reference from its middle:
  :math:`u_B^2 = (\max - \min)^2 / 12 + (y_\mathrm{ref} - \mathrm{mid})^2`.
- `model_average`, the law of total variance over the variants (JCGM GUM-6:2020, 11.10.4;
  Burnham and Anderson 2004): :math:`\bar\theta = \sum_i w_i \theta_i` and
  :math:`u^2 = \sum_i w_i\,(u_i^2 + (\theta_i - \bar\theta)^2)`, with equal or Akaike weights.

Every function takes finite numbers; `spectrafit.assess.budget` checks them, words the
refusals and gives the numbers their types.
"""

import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

METHOD_ID: Final = "gum-linear-propagation"
"""Method id of `propagate`."""

type Pair = tuple[str, str]
"""Two names in alphabetical order."""

_CORRELATION_SLACK: Final = 1e-9
"""Most that an eigenvalue of a declared correlation matrix may lie below zero by rounding."""

_AIC_PENALTY: Final = 2.0
"""What one free parameter adds to the AIC."""

_RECTANGLE: Final = 12.0
"""The squared width of a rectangular distribution over its variance."""


class BracketTerm(BaseModel):
    """The uncertainty of a declared bracket about its reference, with its two parts.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        spread (float): Standard deviation of a rectangular distribution between the limits.
        offset (float): The reference minus the middle of the bracket.
        u (float): The root of the sum of both squares.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "rectangular-with-offset"

    spread: float = Field(ge=0.0, allow_inf_nan=False)
    offset: float = Field(allow_inf_nan=False)
    u: float = Field(ge=0.0, allow_inf_nan=False)


class AverageTerms(BaseModel):
    """A model average with the two parts of its variance.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        mean (float): The weighted mean of the variant values.
        within (float): Root of the weighted mean of the variants' own variances.
        between (float): Root of the weighted mean of the squared distances from ``mean``.
        u (float): The standard uncertainty about ``mean``, both parts together.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    METHOD_ID: ClassVar[str] = "model-average-total-variance"

    mean: float = Field(allow_inf_nan=False)
    within: float = Field(ge=0.0, allow_inf_nan=False)
    between: float = Field(ge=0.0, allow_inf_nan=False)
    u: float = Field(ge=0.0, allow_inf_nan=False)


def ordered(first: str, second: str) -> Pair:
    """Put two names in alphabetical order, the key of a correlation.

    Args:
        first (str): One name.
        second (str): The other name.

    Returns:
        Pair: The two names, sorted.

    Examples:
        >>> ordered("slope", "offset")
        ('offset', 'slope')
    """
    return (first, second) if first <= second else (second, first)


def is_correlation_matrix(correlations: Mapping[Pair, float]) -> bool:
    """Tell whether pairwise correlations can hold at the same time.

    Args:
        correlations (Mapping[Pair, float]): Correlation per pair; a pair left out counts as 0.

    Returns:
        bool: True when the matrix they fill is positive semi-definite to rounding.

    Examples:
        >>> is_correlation_matrix({("a", "b"): -0.9, ("b", "c"): -0.9, ("a", "c"): -0.9})
        False
    """
    names = sorted({name for pair in correlations for name in pair})
    if not names:
        return True
    matrix = np.eye(len(names))
    for (first, second), r in correlations.items():
        i, j = names.index(first), names.index(second)
        matrix[i, j] = matrix[j, i] = r
    return float(np.linalg.eigvalsh(matrix)[0]) >= -_CORRELATION_SLACK


def _unit_of(magnitude: float) -> float:
    """Give a power of two near a magnitude, so that squares neither overflow nor vanish.

    Args:
        magnitude (float): The largest magnitude of a sum; finite and not negative.

    Returns:
        float: A power of two above the magnitude; 1.0 for zero. Dividing by it is exact.
    """
    return math.ldexp(1.0, math.frexp(magnitude)[1]) if magnitude > 0.0 else 1.0


def propagate(effects: Mapping[str, float], correlations: Mapping[Pair, float]) -> float:
    r"""Combine signed effects by the law of propagation of uncertainty.

    Args:
        effects (Mapping[str, float]): Each :math:`c_i\,u(x_i)`, by name; the sign is that of the
            sensitivity.
        correlations (Mapping[Pair, float]): Declared correlations by `ordered` pair; a pair
            left out counts as uncorrelated.

    Returns:
        float: The combined standard uncertainty; 0.0 without effects.

    Examples:
        >>> propagate({"a": 3.0, "b": 4.0}, {})
        5.0
        >>> round(propagate({"a": 3.0, "b": 4.0}, {("a", "b"): 0.5}) ** 2, 12)
        37.0
    """
    unit = _unit_of(max((abs(effect) for effect in effects.values()), default=0.0))
    scaled = {name: effect / unit for name, effect in effects.items()}
    terms = [effect**2 for effect in scaled.values()]
    terms += [
        2.0 * correlations.get(ordered(i, j), 0.0) * scaled[i] * scaled[j]
        for i, j in combinations(scaled, 2)
    ]
    return unit * math.sqrt(max(math.fsum(terms), 0.0))


def rectangular_term(values: Sequence[float], reference: float) -> BracketTerm:
    """Compute the uncertainty of a declared bracket about the reference value.

    Args:
        values (Sequence[float]): The variant values; at least one.
        reference (float): The value of the reference variant.

    Returns:
        BracketTerm: The rectangular part, the offset and the uncertainty.

    Examples:
        >>> round(rectangular_term([1.0, 3.0], 1.0).u, 7)
        1.1547005
    """
    low, high = min(values), max(values)
    spread = (high - low) / math.sqrt(_RECTANGLE)
    offset = reference - (low + (high - low) / 2.0)
    return BracketTerm(spread=spread, offset=offset, u=math.hypot(spread, offset))


def akaike_weights(chi2: Sequence[float], n_free: Sequence[int]) -> tuple[float, ...]:
    r"""Compute Akaike weights for fits to one spectrum with a known sigma.

    :math:`\mathrm{AIC}_i = \chi^2_i + 2 k_i`,
    :math:`w_i = e^{-\Delta_i / 2} / \sum_j e^{-\Delta_j / 2}`; the AICc is not used.

    Args:
        chi2 (Sequence[float]): The sigma-weighted chi-squared of each fit.
        n_free (Sequence[int]): The free parameters of each fit, as many as ``chi2``.

    Returns:
        tuple[float, ...]: The weights, in order; they sum to 1.

    Examples:
        >>> [round(w, 7) for w in akaike_weights([10.0, 8.0], [3, 5])]
        [0.7310586, 0.2689414]
    """
    aic = [term + _AIC_PENALTY * k for term, k in zip(chi2, n_free, strict=True)]
    best = min(aic)
    raw = [math.exp(-(value - best) / 2.0) for value in aic]
    total = math.fsum(raw)
    return tuple(weight / total for weight in raw)


def model_average(
    values: Sequence[float], sigmas: Sequence[float], weights: Sequence[float]
) -> AverageTerms:
    """Average the variants and split the variance of the average model.

    Args:
        values (Sequence[float]): The variant values; at least one.
        sigmas (Sequence[float]): Their own standard uncertainties, not negative.
        weights (Sequence[float]): Their weights, not negative and not all zero; only their
            ratios count, so equal weights are ones.

    Returns:
        AverageTerms: The mean, the within and between parts, and the uncertainty.

    Examples:
        >>> got = model_average([0.0, 0.0, 6.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        >>> got.mean, got.u
        (2.0, 3.0)
    """
    total = math.fsum(weights)
    centre = math.fsum(w * v for w, v in zip(weights, values, strict=True)) / total
    mean = min(max(centre, min(values)), max(values))
    distances = [value - mean for value in values]
    unit = _unit_of(max(abs(term) for term in (*sigmas, *distances)))
    within = [w * (s / unit) ** 2 for w, s in zip(weights, sigmas, strict=True)]
    between = [w * (d / unit) ** 2 for w, d in zip(weights, distances, strict=True)]
    return AverageTerms(
        mean=mean,
        within=unit * math.sqrt(math.fsum(within) / total),
        between=unit * math.sqrt(math.fsum(between) / total),
        u=unit * math.sqrt(math.fsum((*within, *between)) / total),
    )
