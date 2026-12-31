r"""How strongly each parameter of a fit depends on the others, shown beside its error.

The dependency of parameter :math:`i` is the square of its multiple correlation with the other
parameters,

.. math:: d_i = 1 - \frac{1}{C_{ii}\,(C^{-1})_{ii}} = 1 - \frac{1}{\mathrm{VIF}_i},

with :math:`C` the covariance behind the shown errors and VIF the variance inflation factor. It is 0
for a parameter the others say nothing about; close to 1 a change of it is nearly made good by
changes of the others. It is no fault by itself: the parameters of close peaks have 0.999 in a
precise fit too, and neither the unit of a parameter nor the size of the noise changes it. So
there is no limit and no warning.

**The digits.** The information is in the free share :math:`u_i = 1 - d_i`. It is computed from the
eigenvalues of the correlation matrix :math:`R` of :math:`n` parameters, whose condition number is
:math:`\kappa`. Two errors enter :math:`u_i`, relative to it:

- the entries of :math:`R` and its inversion round, which gives at most about
  :math:`n \varepsilon \kappa`;
- the columns of the derivative behind the covariance are off by :math:`\eta_j` of their norm; as
  :math:`\kappa` is the square of the condition number of those columns, this gives about
  :math:`2 \sqrt{\kappa \sum_j \eta_j^2}`.

The covariance of the engine rests on written-out derivatives, which are taken to be right to
:math:`\varepsilon^{2/3}`, far above their rounding. The covariance of the fit itself rests on
differences, and the check of the end point, which the fit holds, says how each was taken
(`truncation_errors`): a central one is off by about :math:`\varepsilon^{2/3}`, one from a bound the
value lies on by :math:`\varepsilon^{1/2}`, one beside a bound by :math:`\varepsilon^{1/3}`, and one
of a parameter without a length of its own by up to 1e-4. To this comes the rounding of the two
curves, :math:`2 \varepsilon \lVert f \rVert / (w_j \lVert J_j \rVert)` for the width :math:`w_j` of
the difference, which is large for a small peak on a high background or a step cut short by a narrow
box; the data stand for the curve :math:`f` in it.

Two digits of :math:`u_i` are real while the sum stays at or below `ERROR_LIMIT`. With written-out
derivatives or central differences and nine parameters that is so up to
:math:`\kappa \approx 2 \cdot 10^{12}`; with one column taken from a bound the limit is near
:math:`5 \cdot 10^8`, and near :math:`2 \cdot 10^5` with one taken beside a bound. At a bound the
rounding decides, because the step is short: for three Gaussians 1 to 1.75 widths apart on no
background it is six to seven times :math:`\varepsilon^{1/2}`, which alone would allow
:math:`3 \cdot 10^{10}`. Two digits of
:math:`u_i` are therefore shown and no more, and beyond the limit there is no number but the reason
``not_resolved``. As :math:`u_i \ge 1 / \kappa`, a dependency of exactly 1 would always be rounding
and is never shown.

For the covariance of the fit itself the sum is taken over all its parameters, also over those that
show no error, as one held at a bound: the errors of the others rest on its column too.

The sum is an estimate, not a proof. It is too small where the stated length of a parameter is not
the one over which its curve changes (`spectrafit.model.feature_scale` names the exceptions), where
large components cancel, so that the data are far smaller than the curves they are the sum of, and
where a value tied by a ratio is large against its width, whose rounding is not counted. Only
components some 1e4 times larger than the data, or more, were seen to spoil a shown digit, for peaks
closer than one width.

The number is worked out where it is shown and never stored.
"""

import math
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting.difference_steps import truncation_errors
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.joint import name_in_spectrum
from spectrafit.fitting.types import (
    DependencyReason,
    FitResult,
    JointFitResult,
    ParameterDependency,
)
from spectrafit.model.components import component_parameters, parameter_names, qualified
from spectrafit.project.uncertainty import (
    SMALLEST_NORMAL_VARIANCE,
    Covariance,
    T0Diagnostics,
)

__all__ = [
    "ERROR_LIMIT",
    "ColumnErrors",
    "dependency_text",
    "free_shares",
    "parameter_dependencies",
    "shown_dependency",
    "with_dependency",
]

METHOD_ID: Final = "squared-multiple-correlation"
"""Identifier of this method."""

ERROR_LIMIT: Final = 0.005
"""Largest relative error of a free share that is shown: half a unit of its second digit."""

_EPS: Final = float(np.finfo(np.float64).eps)
_WRITTEN_OUT_ERROR: Final = _EPS ** (2.0 / 3.0)
"""Relative error allowed for a column of a written-out derivative."""

_SAME_ERROR: Final = 1e-6
"""Relative tolerance between a shown error and the one its covariance states."""

_LEAST_DECIMALS: Final = 2


def _correlation(covariance: Vector) -> tuple[Vector, float] | None:
    """Scale a covariance to its correlation matrix.

    Args:
        covariance (Vector): Square.

    Returns:
        tuple[Vector, float] | None: The matrix, made exactly symmetric with a diagonal of 1, and
            the largest difference of two mirrored entries; None where an entry is not finite or a
            variance is zero, negative or subnormal.
    """
    variances = np.diag(covariance)
    if not np.isfinite(covariance).all() or (variances < SMALLEST_NORMAL_VARIANCE).any():
        return None
    spread = np.sqrt(variances)
    scaled = covariance / spread[:, None] / spread[None, :]
    correlation = (scaled + scaled.T) / 2.0
    np.fill_diagonal(correlation, 1.0)
    return correlation, float(np.abs(scaled - scaled.T).max())


class ColumnErrors(BaseModel):
    """How far the columns of the derivative behind a covariance are off.

    Attributes:
        truncation (tuple[float, ...]): Relative to the norm of the column, per parameter.
        rounding (tuple[float, ...]): Relative to the norm of the column times the error of the
            parameter it would have alone, per parameter; the norm itself is in the covariance.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    truncation: tuple[float, ...]
    rounding: tuple[float, ...]


def free_shares(covariance: Vector, columns: ColumnErrors | None = None) -> Vector | None:
    r"""Return the part of each parameter that the others do not explain, 1 less its dependency.

    With the eigenvalues :math:`\lambda_k` and eigenvectors :math:`V` of the correlation matrix,
    :math:`u_i = 1 / \sum_k V_{ik}^2 / \lambda_k`.

    Args:
        covariance (Vector): The covariance of at least one parameter, square.
        columns (ColumnErrors | None): The errors of the difference derivative behind it; None for
            a written-out derivative.

    Returns:
        Vector | None: One share per parameter, above 0 and at most 1; None where fewer than two
            digits of them are real (see the module), so also for a singular matrix or one that is
            no covariance.

    Examples:
        >>> import numpy as np
        >>> [round(float(u), 12) for u in free_shares(np.array([[4.0, 3.0], [3.0, 9.0]]))]
        [0.75, 0.75]
        >>> free_shares(np.array([[1.0, 1.0], [1.0, 1.0]])) is None
        True
    """
    scaled = _correlation(covariance)
    if scaled is None:
        return None
    correlation, asymmetry = scaled
    values, vectors = np.linalg.eigh(correlation)
    if values[0] <= 0.0:
        return None
    size, condition = len(values), float(values[-1] / values[0])
    shares = np.minimum(1.0 / np.sum(vectors**2 / values, axis=1), 1.0)
    off = np.full(size, _WRITTEN_OUT_ERROR)
    if columns is not None:
        alone = np.sqrt(shares * np.diag(covariance))
        off = np.array(columns.truncation) + np.array(columns.rounding) * alone
    error = (
        size * _EPS * condition
        + size * asymmetry / float(values[0])
        + 2.0 * math.sqrt(condition * float(np.sum(off**2)))
    )
    return shares if error <= ERROR_LIMIT else None


def shown_dependency(share: float) -> float:
    """Round a dependency to two digits of its free share, and to two decimals at least.

    Args:
        share (float): The free share, above 0 and at most 1.

    Returns:
        float: The dependency, at least 0 and below 1.

    Examples:
        >>> shown_dependency(0.00036512), shown_dependency(0.5), shown_dependency(1.0)
        (0.99963, 0.5, 0.0)
    """
    decimals = max(_LEAST_DECIMALS, 1 - math.floor(math.log10(share)))
    return float(f"{1.0 - share:.{decimals}f}")


def _names_in_model(fit: FitResult | JointFitResult) -> dict[str, str]:
    """Give the name in the model for each name in the result.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        dict[str, str]: The names of the model themselves, and for a joint fit those of each
            spectrum.
    """
    names = {name: name for name in parameter_names(fit.request.model)}
    places = len(fit.request.spectra) if isinstance(fit, JointFitResult) else 0
    for component in fit.request.model.components:
        for name, _ in component_parameters(component):
            own = qualified(component, name)
            names |= {name_in_spectrum(component, name, at): own for at in range(places)}
    return names


def _curve_norm(fit: FitResult | JointFitResult) -> float:
    """Return the norm of the data over their sigma, which stands for that of the curve.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        float: Over all unmasked points; with the estimated noise of a spectrum without a sigma
            where the fit weighs by it, else without a weight.
    """
    if isinstance(fit, JointFitResult):
        weighed = [
            (spectrum.data, found.noise_level)
            for spectrum, found in zip(fit.request.spectra, fit.spectra, strict=True)
        ]
    else:
        weighed = [(fit.request.data, None)]
    parts: list[float] = []
    for data, level in weighed:
        ratio = np.array(data.y) / (
            np.array(data.sigma) if data.sigma is not None else level or 1.0
        )
        kept = np.delete(ratio, list(data.masked))
        parts.append(float(np.linalg.norm(kept)))
    return math.hypot(*parts)


def _difference_errors(
    fit: FitResult | JointFitResult, names: Sequence[str]
) -> ColumnErrors | None:
    """Say how far the difference columns behind the fit's own covariance are off.

    Args:
        fit (FitResult | JointFitResult): The fit.
        names (Sequence[str]): The parameters, in the order of the covariance.

    Returns:
        ColumnErrors | None: None where the fit does not say how a column was formed.
    """
    diagnostics = fit.uncertainty.diagnostics
    truncation = truncation_errors(fit.stationarity, fit.request.model, _names_in_model(fit))
    if not isinstance(diagnostics, T0Diagnostics) or not set(names) <= truncation.keys():
        return None
    variance = diagnostics.s2 if diagnostics.scaling == "scaled" else 1.0
    if variance is None or variance <= 0.0:
        return None
    widths = {
        rule.name: (2.0 if rule.kind == "central" else 1.0) * rule.step
        for rule in fit.stationarity.rules
    }
    rounding = 2.0 * _EPS * _curve_norm(fit) / math.sqrt(variance)
    return ColumnErrors(
        truncation=tuple(truncation[name] for name in names),
        rounding=tuple(rounding / widths[name] for name in names),
    )


def _shares(
    covariance: Covariance | None,
    errors: dict[str, float],
    differences: Callable[[Sequence[str]], ColumnErrors | None] | None = None,
) -> dict[str, float] | DependencyReason:
    """Return the free share of each parameter with an error, from the covariance of the errors.

    Args:
        covariance (Covariance | None): The covariance the errors come from.
        errors (dict[str, float]): The error the covariance states for each such parameter.
        differences (Callable[[Sequence[str]], ColumnErrors | None] | None): What gives the errors
            of the difference columns behind it; None for written-out derivatives. All parameters of
            the covariance count, for a column without an error of its own shapes the others too.

    Returns:
        dict[str, float] | DependencyReason: By name; ``no_covariance`` where the covariance is
            missing, lacks a parameter or an entry, or states another error, and
            ``not_resolved`` where too few digits are real, or nothing says how many.
    """
    if not errors:
        return {}
    if covariance is None or not errors.keys() <= set(covariance.names):
        return "no_covariance"
    places = [covariance.names.index(name) for name in errors]
    kept = np.array(covariance.matrix, dtype=np.float64)[np.ix_(places, places)]
    stated = np.array(list(errors.values()))
    if np.isnan(kept).any() or not np.allclose(
        np.sqrt(np.diag(kept)), stated, rtol=_SAME_ERROR, atol=0.0
    ):
        return "no_covariance"
    if differences is not None:
        columns = differences(covariance.names)
        whole = np.array(covariance.matrix, dtype=np.float64)
        if columns is None or free_shares(whole, columns) is None:
            return "not_resolved"
    shares = free_shares(kept)
    if shares is None:
        return "not_resolved"
    return dict(zip(errors, map(float, shares), strict=True))


def parameter_dependencies(fit: FitResult | JointFitResult) -> tuple[ParameterDependency, ...]:
    """Say for each parameter of a fit how strongly it depends on the others that show an error.

    They are taken together, from the covariance their errors come from: the engine's for the
    engine's errors, the fit's own for its own. Where a fit shows errors of both kinds no
    covariance holds all of them, so there is no number. A parameter that shows no error shows the
    reason of that instead, and a dependency on it does not count.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        tuple[ParameterDependency, ...]: One per parameter, in the order of the outcome.
    """
    engine: dict[str, float] = {}
    own: dict[str, float] = {}
    for parameter in fit.outcome.parameters:
        decided = fit.sigmas.of(parameter.name)
        if decided.method == "engine_covariance" and parameter.engine_sigma is not None:
            engine[parameter.name] = parameter.engine_sigma
        elif decided.shown is not None:
            own[parameter.name] = decided.shown
    covariance = fit.uncertainty.covariance
    found: dict[str, float] | DependencyReason
    if engine and own:
        found = "no_covariance"
    elif engine:
        found = _shares(fit.outcome.covariance, engine)
    else:
        found = _shares(
            covariance if isinstance(covariance, Covariance) else None,
            own,
            lambda names: _difference_errors(fit, names),
        )
    entries: list[ParameterDependency] = []
    for parameter in fit.outcome.parameters:
        name, withheld = parameter.name, fit.sigmas.of(parameter.name).sigma_withheld
        if withheld is not None:
            entries.append(ParameterDependency(name=name, dependency_withheld=withheld))
        elif isinstance(found, dict):
            entries.append(ParameterDependency(name=name, dependency=shown_dependency(found[name])))
        else:
            entries.append(ParameterDependency(name=name, dependency_withheld=found))
    return tuple(entries)


def dependency_text(entry: ParameterDependency, *, tied_to: str | None = None) -> str:
    """Write a dependency for a reader.

    Args:
        entry (ParameterDependency): The dependency or the reason there is none.
        tied_to (str | None): What a tied parameter follows; None for any other.

    Returns:
        str: The number with the digits that are real, or ``not available`` with the reason.

    Examples:
        >>> dependency_text(ParameterDependency(name="p", dependency=0.9996))
        '0.99960'
        >>> dependency_text(ParameterDependency(name="p", dependency_withheld="tied"), tied_to="q")
        'not available (tied to q)'
    """
    if entry.dependency is None:
        follows = tied_to is not None and entry.dependency_withheld == "tied"
        return f"not available ({f'tied to {tied_to}' if follows else entry.dependency_withheld})"
    share = Decimal(1) - Decimal(repr(entry.dependency))
    return f"{entry.dependency:.{max(_LEAST_DECIMALS, 1 - share.adjusted())}f}"


def with_dependency(text: str, dependency: str) -> str:
    """Put the dependency after the value and the error of a parameter, on the same line.

    Args:
        text (str): The text of value and error.
        dependency (str): `dependency_text` of the parameter.

    Returns:
        str: ``<text>; dependency: <dependency>``.

    Examples:
        >>> with_dependency("3.500 ± 0.050 eV", "0.963")
        '3.500 ± 0.050 eV; dependency: 0.963'
    """
    return f"{text}; dependency: {dependency}"
