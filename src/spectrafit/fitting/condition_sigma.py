r"""Where the uncertainty of a measured condition is missing from a joint fit.

A joint fit takes the conditions of its spectra as exact. A parameter that follows a condition is
:math:`p + f c_i` in spectrum :math:`i`, so an error of :math:`c_i` moves it by :math:`f` times that
error. The points of the spectrum all move together, which the scatter of the residuals does not
show, and the error bars of the fit leave it out. They can be too small by any factor: with a
condition known to 0.012 and an error of the fit of 0.001 the true error is several times larger.

**On an energy-loss axis** the same holds for every line, tied or not: the axis itself is measured
from the condition `spectrafit.project.conditions.ELASTIC_LINE`, so an error of that zero moves all
positions of the spectrum.

`condition_sigma_warnings` gives one warning for each such condition with a sigma above zero. It
names the parameters and how far one standard uncertainty moves each of them in one spectrum. That
is no error bar: over several spectra the errors average out in part.

It is silent for a sigma of zero or one that is not given, which says nothing about the size, for a
condition no line depends on, and for the fit of one spectrum, which is a single fit.
`spectrafit.modules.stacked.fit_stacked` adds the part of the zeros of a loss axis itself.
"""

from typing import Final

from spectrafit.errors import shorten
from spectrafit.fitting.types import ConditionSigmaWarning, JointRequest
from spectrafit.model.components import component_parameters, qualified
from spectrafit.prep.units import parameter_units
from spectrafit.project.conditions import ELASTIC_LINE

_POSITION: Final = "center"

_NAMED: Final = 5
"""Parameters the message names; it counts the others."""

_REMEDY: Final = (
    "fit again with the condition of one spectrum moved by its uncertainty, for each spectrum in "
    "turn, and add the changes of a parameter in quadrature to its error bar"
)
"""What gives the true error bar, for uncertainties that are independent of each other."""

_AXIS_REMEDY: Final = (
    "fit again with the zero of one spectrum moved by its uncertainty and every point of its axis "
    "moved by the same amount, for each spectrum in turn, and add the changes of a parameter in "
    "quadrature to its error bar; fit_stacked does this"
)
"""The same on a loss axis: the axis is measured from the zero, so it moves with it."""


def _uncertainties(request: JointRequest, condition: str) -> list[float]:
    """Return the standard uncertainty of a condition in each spectrum.

    Args:
        request (JointRequest): The request.
        condition (str): The name of the condition.

    Returns:
        list[float]: One per spectrum; 0 where the condition or its sigma is missing.
    """
    given = ({c.name: c.sigma for c in spectrum.conditions} for spectrum in request.spectra)
    return [found.get(condition) or 0.0 for found in given]


def _on_loss_axis(request: JointRequest) -> bool:
    """Tell whether every spectrum has a zero in the unit of its axis.

    Args:
        request (JointRequest): The request.

    Returns:
        bool: True for a series on energy-loss axes.
    """
    return all(
        any(
            c.name == ELASTIC_LINE and c.unit == spectrum.data.axis_unit
            for c in spectrum.conditions
        )
        for spectrum in request.spectra
    )


def _moved(request: JointRequest, condition: str) -> dict[str, float]:
    """Work out how far the uncertainty of a condition moves each parameter in one spectrum.

    Args:
        request (JointRequest): The request.
        condition (str): The name of the condition.

    Returns:
        dict[str, float]: The largest shift by parameter of the model, in the unit of the
            parameter; only those that move.
    """
    largest = max(_uncertainties(request, condition))
    follows = {t.parameter: t for t in request.condition_ties if t.condition == condition}
    axis_moves = condition == ELASTIC_LINE and _on_loss_axis(request)
    shifts: dict[str, float] = {}
    for component in request.model.components:
        for name, spec in component_parameters(component):
            key = qualified(component, name)
            if (tie := follows.get(key)) is not None:
                shifts[key] = abs(1.0 if tie.factor is None else tie.factor) * largest
            elif axis_moves and name == _POSITION and spec.vary:
                shifts[key] = largest
    return {name: shift for name, shift in shifts.items() if shift > 0.0}


def condition_sigma_warnings(request: JointRequest) -> tuple[ConditionSigmaWarning, ...]:
    """Warn for each condition whose uncertainty the error bars of a joint fit leave out.

    Args:
        request (JointRequest): A checked request of two or more spectra.

    Returns:
        tuple[ConditionSigmaWarning, ...]: One for each condition with a sigma above zero that a
            parameter follows or, for the zero of a loss axis, that all positions are measured
            from; by name of the condition.
    """
    data = request.spectra[0].data
    units = parameter_units(request.model, axis_unit=data.axis_unit, value_unit=data.value_unit)
    found: list[ConditionSigmaWarning] = []
    for condition in sorted({*(tie.condition for tie in request.condition_ties), ELASTIC_LINE}):
        shifts = _moved(request, condition)
        if not shifts:
            continue
        sizes = [f"{name} by up to {shift:.2g} {units[name]}" for name, shift in shifts.items()]
        more = f" and {len(sizes) - _NAMED} more" if len(sizes) > _NAMED else ""
        on_axis = condition == ELASTIC_LINE and _on_loss_axis(request)
        message = (
            f"The uncertainty of the condition {shorten(condition)} is not in the error bars. In "
            f"one spectrum it moves {', '.join(sizes[:_NAMED])}{more}. The error bars of these "
            f"parameters can be far too small: {_AXIS_REMEDY if on_axis else _REMEDY}."
        )
        found.append(
            ConditionSigmaWarning(
                condition=condition,
                parameters=tuple(shifts),
                shifts=tuple(shifts.values()),
                message=message,
            )
        )
    return tuple(found)
