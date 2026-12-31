r"""The level of a linear background at the middle of the fitted data, worked out when it is shown.

The intercept of a line is its value at :math:`x = 0`, often far outside the data: its error is then
large although the fit is good. The level at the middle :math:`x_m` of the fitted points is what a
reader sees under the peaks. With slope :math:`s`, intercept :math:`c` and their covariance
:math:`C`,

.. math:: b = s\,x_m + c, \qquad
          \sigma_b^2 = x_m^2\,C_{ss} + 2\,x_m\,C_{sc} + C_{cc}.

The covariance is the one the two shown errors come from. The engine's has to be put on the scale of
the shown errors, :math:`\sigma_b` times the factor of `FitResult.sigmas`, once; the fit's own
covariance is on that scale already. The level has no error where one of the two parameters shows
none, or where the fit did not end at rest; the reason stands in its place. Nothing of this is
stored.

Far from the origin the three terms nearly cancel. Of the relative rounding error
:math:`\varepsilon` of the terms the sum keeps :math:`\varepsilon / q`, with :math:`q` the sum over
its two positive terms. Measured on a line with one peak over 20 axis units, the error of
:math:`\sigma_b` was 2e-10 at :math:`x_m = 7000` and 2e-4 at :math:`10^7`, both below
:math:`\varepsilon / q`. Below `LEAST_SHARE` no error is given.
"""

import math
from collections.abc import Sequence
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.fitting.dependency import ERROR_LIMIT
from spectrafit.fitting.joint import name_in_spectrum
from spectrafit.fitting.sigma_policy import is_zero_error
from spectrafit.fitting.types import FitData, FitResult, JointFitResult
from spectrafit.model.components import LinearBackground, qualified
from spectrafit.prep.units import DIMENSIONLESS
from spectrafit.project.numbers import format_value, render
from spectrafit.project.uncertainty import Covariance, NoSigma, NoSigmaReason, Sigma, Uncertainty
from spectrafit.signal.zero import EPS

__all__ = ["BackgroundLevel", "background_levels", "levels_beside"]

LEAST_SHARE: Final = 16.0 * EPS / ERROR_LIMIT
"""Smallest part of the two positive terms that may be left of the variance."""

_SAME_ERROR: Final = 1e-6
"""Relative tolerance between a shown error and the one its covariance states."""


class BackgroundLevel(BaseModel):
    """The value of a linear background at the middle of the fitted data.

    Attributes:
        component (str): The background, with the mark of its spectrum in a joint fit.
        slope (str): Qualified name of its slope.
        intercept (str): Qualified name of its intercept, beside which a door shows the level.
        x (float): The middle between the first and the last fitted point.
        axis_unit (str): Unit of ``x``.
        value (float): The level.
        sigma (Uncertainty): Its standard error, or the reason there is none.
        withheld_by (str | None): The parameter whose missing error is the reason; None otherwise.
        unit (str): Unit of the level.
        conditional_on (tuple[str, ...]): The parameters at a bound the error holds fixed.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    component: str
    slope: str
    intercept: str
    x: float = Field(allow_inf_nan=False)
    axis_unit: str
    value: float = Field(allow_inf_nan=False)
    sigma: Uncertainty
    withheld_by: str | None = None
    unit: str
    conditional_on: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """Name the level for a reader.

        Returns:
            str: Such as ``bg at x = 510 eV (middle of the data)``.
        """
        unit = "" if self.axis_unit in {"", DIMENSIONLESS} else f" {self.axis_unit}"
        return f"{self.component} at x = {self.x:.10g}{unit} (middle of the data)"

    @property
    def text(self) -> str:
        """Write the level with its error, or with the reason there is none.

        Returns:
            str: As `parameter_text` writes a parameter; a reason names the parameter it is of.
        """
        unit = None if self.unit in {"", DIMENSIONLESS} else self.unit
        shown = format_value(self.value, self.sigma, unit=unit)
        if self.withheld_by is not None and isinstance(self.sigma, NoSigma):
            note = f"\u03c3 not available, {self.withheld_by}: {self.sigma.reason}"
            shown = shown.model_copy(update={"note": note})
        text = render(shown, "plusminus")
        held = ", ".join(self.conditional_on)
        return f"{text} (conditional on {held})" if held else text


def _variance(
    fit: FitResult | JointFitResult, names: tuple[str, str], x: float
) -> float | NoSigmaReason:
    """Return the variance of the level where both parameters show an error.

    Args:
        fit (FitResult | JointFitResult): The fit.
        names (tuple[str, str]): The slope and the intercept.
        x (float): Where the level is taken.

    Returns:
        float | NoSigmaReason: The variance on the scale of the shown errors; ``no_covariance``
            where no covariance states both errors, ``not_estimated`` where too few digits are left.
    """
    shown = [fit.sigmas.of(name) for name in names]
    if shown[0].method != shown[1].method:
        return "no_covariance"
    engine = shown[0].method == "engine_covariance"
    covariance = fit.outcome.covariance if engine else fit.uncertainty.covariance
    factor = fit.sigmas.factor if engine else 1.0
    if not isinstance(covariance, Covariance) or factor is None:
        return "no_covariance"
    if not set(names) <= set(covariance.names):
        return "no_covariance"
    places = [covariance.names.index(name) for name in names]
    kept = np.array(covariance.matrix, dtype=np.float64)[np.ix_(places, places)]
    stated = np.sqrt(np.diag(kept)) * factor
    errors = np.array([entry.shown for entry in shown], dtype=np.float64)
    if np.isnan(kept).any() or not np.allclose(stated, errors, rtol=_SAME_ERROR, atol=0.0):
        return "no_covariance"
    positive = x * x * float(kept[0, 0]) + float(kept[1, 1])
    variance = positive + x * (float(kept[0, 1]) + float(kept[1, 0]))
    if not (math.isfinite(variance) and variance >= LEAST_SHARE * positive):
        return "not_estimated"
    return variance * factor**2


def _sigma(
    fit: FitResult | JointFitResult, names: tuple[str, str], x: float, value: float
) -> Uncertainty:
    """Return the error of the level, or the reason there is none, where both parameters show one.

    Args:
        fit (FitResult | JointFitResult): The fit.
        names (tuple[str, str]): The slope and the intercept.
        x (float): Where the level is taken.
        value (float): The level.

    Returns:
        Uncertainty: The error, named by the method of the shown errors; ``non_stationary`` for a
            fit that did not end at rest, else the reason of `_variance`, or ``zero_sigma``.
    """
    if not fit.stationarity.passed:
        return NoSigma(reason="non_stationary")
    variance, method = _variance(fit, names, x), fit.sigmas.of(names[1]).method
    if isinstance(variance, str):
        return NoSigma(reason=variance)
    error = math.sqrt(variance)
    if method is None or is_zero_error(error, value):
        return NoSigma(reason="zero_sigma")
    return Sigma(value=error, method=method)


def _level(
    fit: FitResult | JointFitResult,
    background: LinearBackground,
    names: tuple[str, str],
    spectra: Sequence[FitData],
) -> BackgroundLevel | None:
    """Work out one level.

    Args:
        fit (FitResult | JointFitResult): The fit.
        background (LinearBackground): The component of the model.
        names (tuple[str, str]): Its slope and its intercept as the fit names them.
        spectra (Sequence[FitData]): The data that this line runs through.

    Returns:
        BackgroundLevel | None: The level at the middle of their fitted points; None without a
            point in use, or where the level is no finite number.
    """
    slope, intercept = names
    fitted = np.concatenate([np.delete(np.array(d.x), list(d.masked)) for d in spectra])
    if not fitted.size:
        return None
    x = float(fitted.min()) / 2.0 + float(fitted.max()) / 2.0
    values = {parameter.name: parameter.value for parameter in fit.outcome.parameters}
    value = values[slope] * x + values[intercept]
    if not math.isfinite(value):
        return None
    withheld_by = next((n for n in names if fit.sigmas.of(n).sigma_withheld is not None), None)
    sigma = (
        _sigma(fit, names, x, value) if withheld_by is None else fit.sigmas.of(withheld_by).sigma
    )
    own = next((n for n in names if not n.startswith(f"{background.id}.")), intercept)
    return BackgroundLevel(
        component=own.rsplit(".", 1)[0],
        slope=slope,
        intercept=intercept,
        x=x,
        axis_unit=spectra[0].axis_unit,
        value=value,
        sigma=sigma,
        withheld_by=withheld_by,
        unit=fit.parameter_units.get(intercept, ""),
        conditional_on=fit.sigmas.of(intercept).conditional_on if isinstance(sigma, Sigma) else (),
    )


def background_levels(fit: FitResult | JointFitResult) -> tuple[BackgroundLevel, ...]:
    """Give the level of every linear background of a fit at the middle of its data.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        tuple[BackgroundLevel, ...]: One per line, in the order of the model. In a joint fit a line
            that belongs to one spectrum is taken at the middle of that spectrum, a line that
            several share at the middle of all their points. A line whose parameters the outcome
            does not list, or without a point in use, has none.
    """
    fitted = {parameter.name for parameter in fit.outcome.parameters}
    joint = isinstance(fit, JointFitResult)
    spectra = [s.data for s in fit.request.spectra] if joint else [fit.request.data]
    levels: list[BackgroundLevel] = []
    for component in fit.request.model.components:
        if not isinstance(component, LinearBackground):
            continue
        lines: dict[tuple[str, str], list[FitData]] = {}
        for place, data in enumerate(spectra):
            marked = [name_in_spectrum(component, p, place) for p in ("slope", "intercept")]
            plain = [qualified(component, p) for p in ("slope", "intercept")]
            slope, intercept = (
                own if joint and own in fitted else shared
                for own, shared in zip(marked, plain, strict=True)
            )
            if {slope, intercept} <= fitted:
                lines.setdefault((slope, intercept), []).append(data)
        found = [_level(fit, component, names, data) for names, data in lines.items()]
        levels += [level for level in found if level is not None]
    return tuple(levels)


def levels_beside(fit: FitResult | JointFitResult) -> dict[str, list[tuple[str, str]]]:
    """Give the label and the text of each level by the intercept it is shown beside.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        dict[str, list[tuple[str, str]]]: By qualified name of the intercept; empty without a
            linear background.
    """
    beside: dict[str, list[tuple[str, str]]] = {}
    for level in background_levels(fit):
        beside.setdefault(level.intercept, []).append((level.label, level.text))
    return beside
