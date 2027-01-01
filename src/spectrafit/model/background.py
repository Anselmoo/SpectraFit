"""Background variants as a nuisance factor, and the flag for a static subtraction.

The background is a typed model component fitted jointly with the peaks by default.
When the right background form is not known, a design lists several alternatives. The same
peaks are fitted once per alternative, and every derived quantity is reported with its spread
across the alternatives next to its own uncertainty: the choice of background is a nuisance
factor of its own, not hidden in the fit. A background subtracted statically before the fit
is allowed but carries a flag.

A spectrum whose background was subtracted before SpectraFit saw it carries a typed
`DeclaredSubtraction` on its fit input (`FitData.static_subtraction`);
`static_subtraction_flag` turns that declaration into the report flag, and the report step
passes the flag to the report builder, so every door shows it.

The functions here are pure. Fitting the variants is the caller's job (the fit unit sits above
this one).
"""

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    LinearBackground,
    QuadraticBackground,
)

METHOD_ID: Final = "background-variant-spread"
"""Identifier of the variant spread as a method."""

_MIN_VARIANTS = 2

type BackgroundComponent = Annotated[
    LinearBackground | ConstantBackground | QuadraticBackground, Field(discriminator="kind")
]
"""A component a background variant may hold; peaks and edges are not allowed."""


class SpreadError(SpectraFitError):
    """A set of per-variant values cannot be summarised as a spread."""


class BackgroundVariant(BaseModel):
    """One alternative background: a name and the background components that replace the base's.

    No variant is exempt from the stationarity rule: one whose fit is not stationary is always
    left out of the spread.

    Attributes:
        name (str): Variant name, unique within a design.
        components (tuple[BackgroundComponent, ...]): At least one background component.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    components: tuple[BackgroundComponent, ...] = Field(min_length=1)


class BackgroundVariants(BaseModel):
    """Peak and edge components of a base model plus at least two alternative backgrounds.

    The peak and edge components of ``base`` are kept in every variant; any
    background component of ``base`` is replaced by the components of the variant. Building
    the design builds every variant model, so a clash of component ids shows up here. An edge
    alone does not make a design: the base needs a peak.

    Attributes:
        base (FitModel): The base model; at least one peak component.
        variants (tuple[BackgroundVariant, ...]): At least two alternatives, unique names.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    base: FitModel
    variants: tuple[BackgroundVariant, ...] = Field(min_length=_MIN_VARIANTS)

    @model_validator(mode="after")
    def _check_design(self) -> Self:
        """Require a peak, unique variant names and variant models that can be built.

        Returns:
            Self: The unchanged design.

        Raises:
            ValueError: If the base has no peak component or two variants share a name; a
                clash of component ids raises from `FitModel`.
        """
        if not any(c.ROLE == "peak" for c in self.base.components):
            message = "the base model needs at least one peak component"
            raise ValueError(message)
        names = [variant.name for variant in self.variants]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            message = f"duplicate variant names: {duplicates}"
            raise ValueError(message)
        variant_models(self)
        return self


class ExcludedVariant(BaseModel):
    """A background variant whose fit is not stationary: its values are left out of the spread.

    Attributes:
        variant (str): The variant name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: str = Field(min_length=1)


class QuantitySpread(BaseModel):
    """The spread of one derived quantity across background variants.

    The standard deviation is the sample standard deviation over the variants (divisor
    ``n_variants - 1``), so two variants give ``|a - b| / sqrt(2)``. With a handful of
    discrete alternatives it is only one convention, so ``min`` and ``max`` are reported next to it.

    Attributes:
        name (str): Name of the quantity, e.g. ``qualified(peak, "amplitude")``.
        n_variants (int): Number of variants counted, at least two.
        mean (float): Mean over the variants, between ``min`` and ``max``.
        min (float): Smallest value.
        max (float): Largest value.
        sd (float): Sample standard deviation over the variants, not negative.
        excluded (tuple[ExcludedVariant, ...]): The variants whose fit is not stationary,
            left out of the spread. Empty if every variant is stationary.
        fixed (tuple[str, ...]): Counted variants in which the quantity was not varied; its
            value there is the start value, so an SD of 0 says nothing about the fit.
        at_bound (tuple[str, ...]): Counted variants in which the quantity ended at an active
            bound (the check's ``active``).
        undetermined (tuple[str, ...]): Counted variants in which the check excluded the
            quantity because its component's amplitude is at its bound: the data
            do not determine it there.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    n_variants: int = Field(ge=_MIN_VARIANTS)
    mean: float = Field(allow_inf_nan=False)
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)
    sd: float = Field(ge=0.0, allow_inf_nan=False)
    excluded: tuple[ExcludedVariant, ...] = ()
    fixed: tuple[str, ...] = ()
    at_bound: tuple[str, ...] = ()
    undetermined: tuple[str, ...] = ()


type SubtractionMethod = Literal[
    "linear",
    "polynomial",
    "shirley",
    "tougaard",
    "asls",
    "airpls",
    "arpls",
    "modpoly",
    "snip",
    "rolling_ball",
]
"""How a background may have been subtracted statically: by a baseline or a background that
spectrafit-core names, a straight line or a polynomial."""


class DeclaredSubtraction(BaseModel):
    """A static background subtraction the data passed before SpectraFit saw them.

    The user declares it on the fit input when the data arrive already subtracted, so the
    report can flag it. It describes what was done elsewhere; SpectraFit does not
    repeat or check the subtraction.

    Attributes:
        method (SubtractionMethod): The subtraction method, from a closed list.
        program (str): The program that subtracted the background; not empty.
        version (str): The version of that program; not empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    method: SubtractionMethod
    program: str = Field(min_length=1)
    version: str = Field(min_length=1)


class StaticSubtraction(BaseModel):
    """Report entry: the background was subtracted statically before the fit.

    Attributes:
        flag (Literal['static_background_subtraction']): The flag kind.
        method (str): How the background was subtracted, e.g. the preparation step name.
        fitted_background (tuple[str, ...]): Ids of background components the model still
            fits on top of the subtraction; empty if none.
        message (str): One sentence for the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    flag: Literal["static_background_subtraction"] = "static_background_subtraction"
    method: str = Field(min_length=1)
    fitted_background: tuple[str, ...] = ()
    message: str = Field(min_length=1)


def variant_models(design: BackgroundVariants) -> tuple[FitModel, ...]:
    """Build one model per variant: the base peaks and edges plus the variant's background.

    The edge is kept in every variant, like the peaks; only the background
    components of the base are replaced.

    Args:
        design (BackgroundVariants): The design.

    Returns:
        tuple[FitModel, ...]: One model per variant, in variant order; the peak and edge
            components first, in base order.
    """
    kept = tuple(c for c in design.base.components if c.ROLE in {"peak", "edge"})
    # The ties of the base go along; one that reads a replaced background fails validation.
    return tuple(
        FitModel(components=(*kept, *variant.components), ties=design.base.ties)
        for variant in design.variants
    )


def variant_spread(
    values_per_variant: Mapping[str, Sequence[float]],
    *,
    excluded: tuple[ExcludedVariant, ...] = (),
) -> tuple[QuantitySpread, ...]:
    """Summarise each derived quantity across the background variants.

    Args:
        values_per_variant (Mapping[str, Sequence[float]]): Quantity name to the value of that
            quantity in each counted variant, in variant order; every sequence has the same
            length, at least two.
        excluded (tuple[ExcludedVariant, ...]): The exclusion list every spread carries;
            the caller has already left the excluded values out.

    Returns:
        tuple[QuantitySpread, ...]: One spread per quantity, in mapping order. The mean is
            kept between the extremes.

    Raises:
        SpreadError: If there is no quantity, a name is empty, a sequence is shorter than
            two or differs in length from another, or a value is not finite.
    """
    if not values_per_variant:
        problem = "No quantity was given"
        raise SpreadError(problem, "pass at least one quantity with its values")
    lengths = {len(values) for values in values_per_variant.values()}
    if len(lengths) != 1:
        problem = "The quantities have different numbers of variants"
        raise SpreadError(problem, "give every quantity one value per variant")
    (count,) = lengths
    if count < _MIN_VARIANTS:
        problem = f"A spread needs at least {_MIN_VARIANTS} variants, got {count}"
        raise SpreadError(problem, "fit at least two background variants")
    spreads: list[QuantitySpread] = []
    for name, values in values_per_variant.items():
        if not name:
            problem = "A quantity name is empty"
            raise SpreadError(problem, "name every quantity")
        if not all(math.isfinite(v) for v in values):
            problem = f"A value of {name} is not finite"
            raise SpreadError(problem, "refit the variant whose value is missing or not finite")
        spreads.append(_spread(name, values).model_copy(update={"excluded": excluded}))
    return tuple(spreads)


def _spread(name: str, values: Sequence[float]) -> QuantitySpread:
    """Return the spread of one quantity; the values are finite and at least two.

    Args:
        name (str): The quantity name.
        values (Sequence[float]): One finite value per variant.

    Returns:
        QuantitySpread: Mean, extremes and sample standard deviation.
    """
    count = len(values)
    low, high = min(values), max(values)
    mean = min(max(math.fsum(values) / count, low), high)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (count - 1))
    return QuantitySpread(name=name, n_variants=count, mean=mean, min=low, max=high, sd=sd)


def static_subtraction_flag(
    model: FitModel, declaration: DeclaredSubtraction | None
) -> StaticSubtraction | None:
    """Return the report flag for a background that was subtracted statically.

    Args:
        model (FitModel): The model that was fitted to the subtracted data.
        declaration (DeclaredSubtraction | None): The static subtraction the fit input
            declares (``FitData.static_subtraction``), or None if the background was fitted
            jointly.

    Returns:
        StaticSubtraction | None: The flag, whose message names the method, the program and
            its version and any background or edge still fitted; None if nothing was subtracted
            statically.
    """
    if declaration is None:
        return None
    # an edge belongs to the baseline, so a fitted edge is baseline still fitted
    still_fitted = tuple(c.id for c in model.components if c.ROLE in {"background", "edge"})
    tail = (
        f"; a residual background is still fitted ({', '.join(still_fitted)})"
        if still_fitted
        else "; no background is fitted jointly with the peaks"
    )
    by = f"{declaration.method} in {declaration.program} {declaration.version}"
    message = f"The background was subtracted statically by {by} before the fit{tail}"
    return StaticSubtraction(
        method=declaration.method, fitted_background=still_fitted, message=message
    )
