"""Compare fitted values with published ones, per quantity.

A literature-derived model carries a source per component (`spectrafit.model.templates`); this
module puts its fit beside the published values. Each row says where the value came from, so a
report can keep the three apart: taken from the literature (the fit held it and the template,
a literature component, holds it the same way), found in this data (the fit varied it), or
held but not from the literature (the fit held it, but no literature component of the template
holds it that way, so no publication stands behind it).
The origin comes from the template, never from the vary flag alone. The rows are a typed table;
no report section renders it.

Our sigma is the one the fit's sigma policy shows (`FitResult.sigmas`), never the
engine's raw standard error: a sigma the policy withholds (T0 ``rank_deficient``, a zero error,
a fixed parameter, ...) gives no combined sigma and no z, and the row names the reason; a shown
one carries its method and its conditional mark. The combined sigma (own ⊕ published) thus never
includes a withheld number. Nor does it include a conditional one: a sigma conditional on
parameters held at a bound is the spread with those held fixed, not the marginal spread that a
comparison with a published value needs; the row shows our sigma with its mark, and no combined
sigma and no z, naming why (`ZWithheld`). The same holds for a parameter T0 holds at a bound while
the engine does not: the engine's sigma is shown (unmarked, since the mark leaves the parameter
itself out) and noted as held by T0, but it is no marginal sigma either. Where the *published*
sigma is missing, the row has no combined sigma and no z either.
"""

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    ParamRef,
    component_by_id,
    component_parameters,
    qualified,
    tie_terms,
)
from spectrafit.model.templates.library import Template, ValueSource
from spectrafit.project.uncertainty import NoSigmaReason, PolicySigmaMethod

type ZWithheld = Literal["own_sigma_withheld", "held", "conditional", "no_published_sigma"]
"""Why a row has no combined sigma and no z, the first that applies: our sigma is withheld, T0
holds the parameter itself at a bound (the engine does not, so its sigma is no marginal one), it
is conditional on parameters held at a bound, or the publication gives no sigma."""

type Basis = Literal["taken_from_literature", "found_in_data", "held_not_from_literature"]
"""Where a value came from: held as a literature template holds it, varied by the fit, or held
without a literature component's say."""


class PublishedValue(BaseModel):
    """A published value of one model parameter.

    Attributes:
        parameter (ParamRef): The parameter.
        value (float): The published value; finite.
        sigma (float | None): Its published standard uncertainty; None if not given.
        source (ValueSource): The publication.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameter: ParamRef
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    source: ValueSource


class ComparisonRow(BaseModel):
    """Ours beside the published value of one quantity.

    Attributes:
        parameter (ParamRef): The parameter.
        basis (Basis): Taken from the literature (held as the template holds it), found in this
            data (varied) or held but not from the literature (held, but not by a literature
            component of the template).
        ours (float): The fitted value.
        ours_sigma (float | None): The sigma the fit's sigma policy shows for it; None
            where the policy shows none.
        ours_method (PolicySigmaMethod | None): How ``ours_sigma`` was obtained; set exactly
            with it.
        ours_sigma_withheld (NoSigmaReason | None): Why the policy shows no sigma (``fixed`` or
            ``tied`` for a held parameter); None with a sigma.
        conditional_on (tuple[str, ...]): The parameters held at a bound that ``ours_sigma``
            is conditional on, sorted; empty without a sigma.
        held_by_t0 (bool): Whether the parameter is in the policy's held set while it shows a
            sigma: T0 holds it at a bound and the engine does not.
        published (float): The published value.
        published_sigma (float | None): Its published uncertainty; None if not given.
        source (ValueSource): The publication.
        difference (float): ``ours - published``.
        combined_sigma (float | None): ``sqrt(ours_sigma**2 + published_sigma**2)``; None
            unless both are known and ours is not conditional.
        z (float | None): ``difference / combined_sigma``; None exactly where
            ``combined_sigma`` is.
        z_withheld (ZWithheld | None): Why there is no combined sigma and no z; None with them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameter: ParamRef
    basis: Basis
    ours: float
    ours_sigma: float | None
    ours_method: PolicySigmaMethod | None = None
    ours_sigma_withheld: NoSigmaReason | None = None
    conditional_on: tuple[str, ...] = ()
    held_by_t0: bool = False
    published: float
    published_sigma: float | None
    source: ValueSource
    difference: float
    combined_sigma: float | None
    z: float | None
    z_withheld: ZWithheld | None = None


class LiteratureComparison(BaseModel):
    """The rows of a comparison, in the order the published values were given.

    Attributes:
        rows (tuple[ComparisonRow, ...]): One row per published value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: tuple[ComparisonRow, ...]

    @property
    def taken_from_literature(self) -> tuple[ComparisonRow, ...]:
        """Give the rows whose value the fit held as the literature template holds it.

        Returns:
            tuple[ComparisonRow, ...]: Rows with basis ``taken_from_literature``.
        """
        return tuple(row for row in self.rows if row.basis == "taken_from_literature")

    @property
    def found_in_data(self) -> tuple[ComparisonRow, ...]:
        """Give the rows whose value the fit varied.

        Returns:
            tuple[ComparisonRow, ...]: Rows with basis ``found_in_data``.
        """
        return tuple(row for row in self.rows if row.basis == "found_in_data")

    @property
    def held_not_from_literature(self) -> tuple[ComparisonRow, ...]:
        """Give the rows whose value the fit held without a literature component holding it so.

        Returns:
            tuple[ComparisonRow, ...]: Rows with basis ``held_not_from_literature``.
        """
        return tuple(row for row in self.rows if row.basis == "held_not_from_literature")


def _held_by_template(
    template: Template, model: FitModel, component: ComponentModel, parameter: str
) -> bool:
    """Tell whether a literature component of the template holds a parameter as the fit did.

    Args:
        template (Template): The literature template the fit started from.
        model (FitModel): The model that was fitted.
        component (ComponentModel): The component of ``model`` the parameter belongs to.
        parameter (str): The parameter name of ``component``.

    Returns:
        bool: False for a component the template does not mark as literature. For a parameter
            the template ties, True only when ``model`` has the same tie; the value never
            decides, because a tie target's held value is only a placeholder. For a parameter
            the template holds as a constant, True when ``model`` holds it at the same value.
    """
    origins = {origin.component: origin.origin for origin in template.origins}
    if origins.get(component.id) != "literature":
        return False
    name = qualified(component, parameter)
    tie = next(
        (t for t in template.model.ties if tie_terms(template.model, t).target == name), None
    )
    if tie is not None:
        return tie in model.ties
    held = dict(component_parameters(component_by_id(template.model, component.id)))[parameter]
    spec = dict(component_parameters(component))[parameter]
    return not held.vary and held.value == spec.value


def _combined(
    ours: float | None, published: float | None, *, held: bool, conditional: bool
) -> tuple[float | None, ZWithheld | None]:
    """Combine our sigma with the published one, or say why they are not combined.

    Args:
        ours (float | None): The sigma the fit's policy shows; None where it is withheld.
        published (float | None): The published sigma; None where none is given.
        held (bool): Whether T0 holds the parameter itself at a bound.
        conditional (bool): Whether our sigma is conditional on parameters held at a bound.

    Returns:
        tuple[float | None, ZWithheld | None]: ``hypot(ours, published)`` and None; or None
            and the first reason of `ZWithheld` that applies.
    """
    if ours is None:
        return None, "own_sigma_withheld"
    if held:
        return None, "held"
    if conditional:
        return None, "conditional"
    if published is None:
        return None, "no_published_sigma"
    return math.hypot(ours, published), None


def compare_with_literature(
    result: FitResult, published: Sequence[PublishedValue], *, template: Template
) -> LiteratureComparison:
    """List ours against published per quantity.

    The basis of a row follows the value's origin: a varied parameter is found in this data; a
    held one is taken from the literature only when the template holds it the same way, and
    is held but not from the literature otherwise. Our sigma, its method, the reason it is
    withheld and its conditional mark are read from the fit's sigma policy
    (`FitResult.sigmas`); a withheld or conditional sigma gives no combined sigma and
    no z, and the row names why (`ZWithheld`).

    Args:
        result (FitResult): The fit.
        published (Sequence[PublishedValue]): Published values of parameters of its model.
        template (Template): The template the fit's model was built from; names the origin of
            every held value.

    Returns:
        LiteratureComparison: One row per published value.

    Raises:
        UnknownComponentError: If a published value names a component the model lacks.
        UnknownParameterError: If it names a parameter its component lacks.
    """  # noqa: DOC502  # raised by the lookups
    cells = {cell.name: cell for cell in result.outcome.parameters}
    rows: list[ComparisonRow] = []
    for entry in published:
        component = component_by_id(result.request.model, entry.parameter.id)
        cell = cells[qualified(component, entry.parameter.param)]
        decided = result.sigmas.of(cell.name)
        ours_sigma = decided.shown
        held_by_t0 = ours_sigma is not None and cell.name in result.sigmas.held
        combined, withheld = _combined(
            ours_sigma, entry.sigma, held=held_by_t0, conditional=bool(decided.conditional_on)
        )
        difference = cell.value - entry.value
        basis: Basis = "found_in_data"
        if not cell.vary:
            by_template = _held_by_template(
                template, result.request.model, component, entry.parameter.param
            )
            basis = "taken_from_literature" if by_template else "held_not_from_literature"
        rows.append(
            ComparisonRow(
                parameter=entry.parameter,
                basis=basis,
                ours=cell.value,
                ours_sigma=ours_sigma,
                ours_method=decided.method,
                ours_sigma_withheld=decided.sigma_withheld,
                conditional_on=decided.conditional_on,
                held_by_t0=held_by_t0,
                published=entry.value,
                published_sigma=entry.sigma,
                source=entry.source,
                difference=difference,
                combined_sigma=combined,
                z=None if combined is None else difference / combined,
                z_withheld=withheld,
            )
        )
    return LiteratureComparison(rows=tuple(rows))
