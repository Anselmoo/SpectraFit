r"""Whether a fit stopped where a parameter no longer changes the curve.

A least-squares solver follows the slope of the curve with each parameter. Where a parameter has
run so far that the curve has stopped changing with it, that slope is zero: the gradient is zero
too, no step lowers the residuals, the solver reports success and the stationarity check passes.
The fit may be the best one, or a much better one may lie elsewhere: a flat place shows neither.

An example is :math:`y = b_1 (1 - e^{-b_2 x})` with the smallest :math:`x` at 1. At
:math:`b_2 = 115` the exponential is :math:`10^{-50}`, so the curve is the constant :math:`b_1` to
the last bit, whatever :math:`b_2` does next.

**The rule.** `vanished_parameters` names a free parameter whose column of the Jacobian is rounding
only (`spectrafit.fitting.stationarity.vanished_columns`, the test the label of the stationarity
check uses as well). The width of the difference is a fixed small part of the feature scale of the
parameter, so the test does not depend on its unit. The limit comes from floating point alone; no
fit was used to set it.

**What it does not say.** It is silent where another label already speaks: a parameter held at a
bound, the shape of a component that is absent (its amplitude on its bound at zero), and a parameter
whose shift itself is lost to rounding (``stationarity_not_checked``). It is not a test of whether
a component is needed, and a parameter the data determine badly has a small column, not a vanished
one. No value, error bar, verdict or ``success`` of the engine changes.
"""

from typing import Final

from spectrafit.fitting.linearisation import TAU_DEFAULT, Linearisation
from spectrafit.fitting.stationarity import held_names, vanished_columns
from spectrafit.fitting.types import PlateauWarning

_NAMED: Final = 6
"""Most parameters the message names; it counts the rest."""


def vanished_parameters(lin: Linearisation, tau: float = TAU_DEFAULT) -> tuple[str, ...]:
    """Name the free parameters with which the curve no longer changes at the endpoint.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        tau (float): Tolerance of the stationarity check, which decides what a bound holds.

    Returns:
        tuple[str, ...]: Qualified names in model order; empty for an ordinary fit.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.fitting.linearisation import linearise
        >>> from spectrafit.fitting.types import FitData
        >>> from spectrafit.model.components import (
        ...     FitModel,
        ...     ParameterSpec,
        ...     SaturatingExponential,
        ...     qualified,
        ... )
        >>> rise = SaturatingExponential(
        ...     id="k", amplitude=ParameterSpec(value=2.0), rate=ParameterSpec(value=1.0)
        ... )
        >>> height, rate = qualified(rise, "amplitude"), qualified(rise, "rate")
        >>> x = np.array([1.0, 2.0, 3.0])
        >>> data = FitData(x=tuple(x), y=(1.0, 2.0, 3.0), axis_unit="1", value_unit="1")
        >>> curve = lambda v: v[height] * (1.0 - np.exp(-v[rate] * x))
        >>> model = FitModel(components=(rise,))
        >>> vanished_parameters(linearise(curve, model, data, {height: 2.0, rate: 1.0}))
        ()
        >>> flat = linearise(curve, model, data, {height: 2.0, rate: 115.0})
        >>> vanished_parameters(flat) == (rate,)
        True
    """
    silent = {*lin.refused, *held_names(lin, tau)}
    return tuple(name for name in vanished_columns(lin) if name not in silent)


def plateau_warning(lin: Linearisation, tau: float = TAU_DEFAULT) -> PlateauWarning | None:
    """Warn that nothing confirms the fit in the parameters the curve no longer depends on.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        tau (float): Tolerance of the stationarity check.

    Returns:
        PlateauWarning | None: One warning that names them all; None for an ordinary fit.
    """
    names = vanished_parameters(lin, tau)
    if not names:
        return None
    more = f" and {len(names) - _NAMED} more" if len(names) > _NAMED else ""
    message = (
        f"Convergence is not confirmed in {', '.join(names[:_NAMED])}{more}: at the final values "
        "the curve no longer changes with them, so the solver stopped on a plateau. A better fit "
        "may lie elsewhere; start again from other values and keep the fit with the lower chi2, "
        "or fix them."
    )
    return PlateauWarning(parameters=names, message=message)
