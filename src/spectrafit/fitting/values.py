"""Typed access to the fitted cells of one component of a result."""

from collections.abc import Mapping
from typing import Protocol

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ComponentKindError,
    FittedParameter,
    component_by_id,
    component_parameters,
    parameter_names,
    qualified,
)

_REBUILD = (
    "pass a result of fit_spectrum, or rebuild it so that its outcome lists every parameter "
    "of its model exactly once"
)


class InconsistentResultError(SpectraFitError, ValueError):
    """A result whose outcome does not list the parameters of its model exactly once.

    Raised for a qualified name that is missing, listed twice, or not a parameter of the
    model. The message names the first offending name, cut to a bounded length, and a next
    step for the caller who passed the result.
    """


class HasValues[V](Protocol):
    """What `values_of` needs from a component: its kind, its id and the view it builds.

    A structural protocol for the typing of `values_of`, not a port.
    """

    @property
    def kind(self) -> str:
        """The component kind.

        Returns:
            str: The discriminator.
        """
        ...

    @property
    def id(self) -> str:
        """The component id.

        Returns:
            str: The id, unique within a model.
        """
        ...

    def values(self, cells: Mapping[str, FittedParameter]) -> V:
        """Build the typed view of the fitted cells.

        Args:
            cells (Mapping[str, FittedParameter]): The cells by unqualified parameter name.

        Returns:
            V: The view.
        """
        ...


def values_of[V](result: FitResult, component: HasValues[V]) -> V:
    """Give the fitted cells of one component of a result as its typed view.

    The component is found in the result's model by kind and id, never by equality: the
    start values of a warm-started series differ from spectrum to spectrum. An id the result's
    model does not hold raises `UnknownComponentError` from `component_by_id`. The result's
    outcome must list every parameter of the whole model exactly once and nothing else; a
    result that does not is refused, not read with the last cell of a repeated name.

    Args:
        result (FitResult): The fit result.
        component (HasValues[V]): The component, e.g. a `GaussianPeak`.

    Returns:
        V: The view of the component, e.g. ``PeakParams[FittedParameter]``.

    Raises:
        ComponentKindError: If the model's component with that id has another kind.
        InconsistentResultError: If a parameter of the model has no cell in the outcome, a name
            is listed more than once, or a listed name is not a parameter of the model.
    """
    found = component_by_id(result.request.model, component.id)
    if found.kind != component.kind:
        problem = (
            f"component {shorten(component.id)} is a {found.kind} component in the result, "
            f"not a {shorten(component.kind)} component"
        )
        raise ComponentKindError(
            problem, "pass the component of the same kind and id as in the fitted model"
        )
    fitted, problem = _read_outcome(result)
    if problem is not None:
        raise InconsistentResultError(problem, _REBUILD)
    cells = {name: fitted[qualified(found, name)] for name, _ in component_parameters(found)}
    return component.values(cells)


def _read_outcome(result: FitResult) -> tuple[dict[str, FittedParameter], str | None]:
    """Read the cells of a result's outcome by qualified name and check them against its model.

    Args:
        result (FitResult): The fit result.

    Returns:
        tuple[dict[str, FittedParameter], str | None]: The cells by name and, if the outcome is
            not exactly one cell for every parameter of the model, what is wrong with the
            first offending name (the cells are then incomplete).
    """
    fitted: dict[str, FittedParameter] = {}
    for parameter in result.outcome.parameters:
        if parameter.name in fitted:
            return fitted, f"the result lists {shorten(parameter.name)} more than once"
        fitted[parameter.name] = parameter
    expected = parameter_names(result.request.model)
    for name in expected:
        if name not in fitted:
            return fitted, f"the result has no fitted cell for {shorten(name)}"
    known = set(expected)
    for name in fitted:
        if name not in known:
            return (
                fitted,
                f"the result lists {shorten(name)}, which is not a parameter of its model",
            )
    return fitted, None
