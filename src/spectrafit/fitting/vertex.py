"""The quadratic backgrounds whose vertex a fit does not determine.

`QuadraticBackground` is :math:`a (x - c)^2 + b`. Its vertex :math:`(c, b)` is
:math:`c = -B / (2a)` of the coefficient form :math:`a x^2 + B x + C`, so it is undefined at
:math:`a = 0`. Where :math:`a` is consistent with zero and the coefficients are free, the profile of
:math:`c` at the level :math:`q^2` is unbounded; a fixed offset or a bound can still limit it, so
the check speaks of the curvature and of what may follow for the vertex. The condition number of
T0 cannot show this, because scaling the Jacobian's columns to unit norm divides :math:`a` out of
the column of :math:`c`.
"""

import math
import sys
from collections.abc import Mapping
from fractions import Fraction

from spectrafit.model.components import (
    AreaRatioTie,
    FitModel,
    LinearTie,
    QuadraticBackground,
    RatioTie,
    apply_ties,
    free_parameter_names,
    qualified,
    tie_terms,
)
from spectrafit.project.uncertainty import (
    VERTEX_LEVEL,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
    UndefinedVertex,
    coverage_quantile,
)


def _varies(name: str, reads: Mapping[str, tuple[str, ...]], free: frozenset[str]) -> bool:
    """Tell whether a parameter is free or follows a free one over its ties.

    Args:
        name (str): The qualified name.
        reads (Mapping[str, tuple[str, ...]]): What each tie reads, by the name it sets.
        free (frozenset[str]): The names of the parameters the fit may vary.

    Returns:
        bool: False when its value is the same in every step of the fit.
    """
    return name in free or any(_varies(read, reads, free) for read in reads.get(name, ()))


def _area_slope(tie: AreaRatioTie, model: FitModel, values: Mapping[str, float]) -> Fraction:
    """Return the factor between the two heights of an area tie whose widths are constant.

    `apply_ties`, the one place that resolves an area tie, is asked for the target height at a
    source height that is a power of two near the inverse of the tie's factor. The target height
    is proportional to the source height, so their quotient is the factor, and the choice keeps
    the product in the float range for every factor.

    Args:
        tie (AreaRatioTie): The tie.
        model (FitModel): The fitted model.
        values (Mapping[str, float]): A value for every qualified parameter name.

    Returns:
        Fraction: The absolute factor; positive. Only widths more than 300 orders of magnitude
            apart leave the float range, and then the nearest positive float stands for it.
    """
    terms = tie_terms(model, tie)
    exponent = -math.frexp(tie.factor)[1]
    probe = math.ldexp(1.0, min(max(exponent, sys.float_info.min_exp), sys.float_info.max_exp - 1))
    alone = model.model_copy(update={"ties": (tie,)})
    height = abs(apply_ties(alone, {**values, terms.reads[0]: probe})[terms.target])
    return Fraction(min(max(height, math.ulp(0.0)), sys.float_info.max)) / Fraction(probe)


def _followed(
    name: str, model: FitModel, values: Mapping[str, float]
) -> tuple[str, Fraction] | None:
    """Return the parameter a chain of ties ends on and the factor its standard error takes.

    A tie ``target = factor * source`` scales the error by ``|factor|``, one with a constant
    leaves it, and an area tie with constant widths scales it by `_area_slope`. The product is
    exact, so no order of factors overflows or rounds to zero on the way.

    An area tie that reads a free width, or one that follows a free width, depends on more than
    one parameter: its error needs their covariance and is not carried here. The same
    holds for a linear tie that reads two or more varied parameters.

    Args:
        name (str): The qualified name of the parameter.
        model (FitModel): The fitted model.
        values (Mapping[str, float]): The fitted value of every qualified parameter name.

    Returns:
        tuple[str, Fraction] | None: The parameter itself and 1 when it is not tied; the factor
            is zero only where a ratio tie's factor is exactly zero. None for an area tie with a
            free width, or a linear tie of several varied parameters, on the way.
    """
    terms = [(tie, tie_terms(model, tie)) for tie in model.ties]
    ties = {term.target: (tie, term) for tie, term in terms}
    reads = {term.target: term.reads for _, term in terms}
    free = frozenset(free_parameter_names(model))
    scale = Fraction(1)
    while name in ties:
        tie, term = ties[name]
        if isinstance(tie, AreaRatioTie):
            if any(_varies(width, reads, free) for width in term.reads[1:]):
                return None
            scale *= _area_slope(tie, model, values)
        elif isinstance(tie, RatioTie):
            scale *= abs(Fraction(tie.factor))
        elif isinstance(tie, LinearTie):
            varied = [
                (part.factor, read)
                for part, read in zip(tie.terms, term.reads, strict=True)
                if part.factor != 0.0 and _varies(read, reads, free)
            ]
            if len(varied) != 1:
                return None
            scale *= abs(Fraction(varied[0][0]))
            name = varied[0][1]
            continue
        name = term.reads[0]
    return name, scale


def _stated(sigma: Fraction) -> float:
    """Return the float that states a positive standard error.

    Args:
        sigma (Fraction): The exact standard error; positive.

    Returns:
        float: The nearest float; where ``sigma`` lies outside the float range, the smallest or
            the largest positive one, which the warning then shows in place of the true error.

    Examples:
        >>> _stated(Fraction(1, 4)), _stated(Fraction(1, 10**400)), _stated(Fraction(10**400))
        (0.25, 5e-324, 1.7976931348623157e+308)
    """
    if sigma >= Fraction(sys.float_info.max):
        return sys.float_info.max
    return max(float(sigma), math.ulp(0.0))


def undefined_vertices(result: UncertaintyResult, model: FitModel) -> tuple[UndefinedVertex, ...]:
    """Return the quadratic backgrounds whose curvature is consistent with zero.

    Only a background whose ``center`` is a free parameter is tested: a centre the user fixed, or
    one tied to another parameter, has its position from there, and the offset is determined at
    it. A free centre held at its bound is tested. The curvature needs a standard
    error, its own or the one of the parameter it follows over its ties; a fixed or
    bound-held one has none, and the reasons that say so stand alone. The quantile family is that
    of the result's scaling: normal under ``absolute``, Student t with the fit's dof under
    ``scaled``.
    The comparison uses the exact standard error. Only the stated one is kept in the float range:
    an error outside it is shown as the nearest positive float, about 5e-324 or 1.8e+308.

    Not tested: a curvature that follows an area tie with a free width, or with a width that
    follows a free one; its error needs the covariance.

    Args:
        result (UncertaintyResult): A T0 result; a profile-likelihood result gives none.
        model (FitModel): The fitted model.

    Returns:
        tuple[UndefinedVertex, ...]: One per quadratic background with
            ``|a| < q * sigma_a``, strictly, in model order.
    """
    diagnostics = result.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return ()
    estimates = {parameter.name: parameter.estimate for parameter in result.parameters}
    sigmas = {p.name: p.sigma.value for p in result.parameters if isinstance(p.sigma, Sigma)}
    found: list[UndefinedVertex] = []
    for component in model.components:
        if not isinstance(component, QuadraticBackground) or not component.center.vary:
            continue
        name = qualified(component, "amplitude")
        followed = _followed(name, model, estimates)
        if followed is None or followed[0] not in sigmas:
            continue
        source, scale = followed
        curvature, sigma = estimates[name], scale * Fraction(sigmas[source])
        limit = coverage_quantile(VERTEX_LEVEL, diagnostics.quantile, diagnostics.dof)
        if abs(curvature) < Fraction(limit) * sigma:
            found.append(
                UndefinedVertex(
                    component=component.id,
                    curvature=curvature,
                    sigma=_stated(sigma),
                    limit=limit,
                )
            )
    return tuple(found)
