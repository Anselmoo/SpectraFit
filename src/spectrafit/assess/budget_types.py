"""The types of an uncertainty budget: what it is asked, and what it answers.

What a caller gives: `QuantitySources` with a `Calibration`, a `VariantDesign`, and one
`VariantEstimate` per variant. What comes back: an `UncertaintyBudget`, with the
`QuantityEstimate`, a `SourceLine` per source and the `TotalUncertainty`. The rules
that fill it are in `spectrafit.assess.budget`.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    NonNegativeInt,
    PositiveInt,
    Tag,
    model_validator,
)

from spectrafit.project.uncertainty import Finite, NoSigmaReason, Uncertainty

type BudgetSource = Literal["noise", "calibration", "background_choice", "model_choice"]
"""What an uncertainty comes from."""

type ChoiceSource = Literal["background_choice", "model_choice"]
"""What differs between the variants of a design."""

type VariantSet = Literal["bracket", "sample"]
"""What the user says the variants are: two-sided limits, or a sample of plausible choices."""

type BudgetRule = Literal["beside", "rectangular", "model_average"]
"""How the variants enter the uncertainty of a quantity."""

type BudgetMode = Literal["auto", "beside", "rectangular", "model_average"]
"""The rule the user asks for; ``auto`` follows the declared set."""

type Weighting = Literal["equal", "akaike"]
"""How the variants of a model average are weighted."""

type FormulaId = Literal[
    "gum-linear-propagation", "rectangular-with-offset", "model-average-total-variance"
]
"""A formula, by its method id."""

type BudgetNoSigmaReason = (
    NoSigmaReason | Literal["source_not_active", "too_few_variants", "spread_zero_uninformative"]
)
"""Why a budget has no number: a fit's own reason, or one of the budget's three."""

type BudgetWarningKind = Literal[
    "few_variants", "model_spread_material", "weights_degenerate", "variant_set_undeclared"
]
"""What a reader of a budget must know."""

SOURCES: Final[tuple[BudgetSource, ...]] = (
    "noise",
    "calibration",
    "background_choice",
    "model_choice",
)
"""The order of the lines of a budget."""

FROZEN: Final = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
"""The configuration of every model of a budget."""


class BudgetSigma(BaseModel):
    """A standard uncertainty computed by a formula of the budget.

    Attributes:
        kind (Literal['sigma']): Tag of the `BudgetUncertainty` union.
        value (float): Positive and finite; a zero is never shown as a sigma.
        method (FormulaId): The formula that gave it.
    """

    model_config = FROZEN

    kind: Literal["sigma"] = "sigma"
    value: float = Field(gt=0.0, allow_inf_nan=False)
    method: FormulaId


class BudgetNoSigma(BaseModel):
    """The budget has no number here, with the reason.

    The counterpart of `spectrafit.project.uncertainty.NoSigma`, whose closed set of reasons is
    part of stored documents; the budget's own reasons stay out of them.

    Attributes:
        kind (Literal['no_sigma']): Tag of the `BudgetUncertainty` union.
        reason (BudgetNoSigmaReason): ``source_not_active`` for a source nobody evaluated,
            ``too_few_variants`` for a single variant, ``spread_zero_uninformative`` for a
            bracket without width, or the reason the fit gave. ``zero_sigma`` is a known zero:
            it is shown as no number and counts as 0 in a total.
    """

    model_config = FROZEN

    kind: Literal["no_sigma"] = "no_sigma"
    reason: BudgetNoSigmaReason


type BudgetUncertainty = Annotated[
    Annotated[BudgetSigma, Tag("sigma")] | Annotated[BudgetNoSigma, Tag("no_sigma")],
    Discriminator("kind"),
]
"""A standard uncertainty of the budget, or the typed reason there is none."""


class InputQuantity(BaseModel):
    """One input of a calibration, such as the offset or the slope of an energy axis.

    Attributes:
        name (str): Name, unique within the calibration.
        sensitivity (Finite): The partial derivative of the quantity by this input, with its sign.
        sigma (float): Standard uncertainty of the input; positive and finite.

    Examples:
        >>> InputQuantity(name="offset", sensitivity=1.0, sigma=0.05).sigma
        0.05
    """

    model_config = FROZEN

    name: str = Field(min_length=1)
    sensitivity: Finite
    sigma: float = Field(gt=0.0, allow_inf_nan=False)


class InputCorrelation(BaseModel):
    """The declared correlation of two inputs of a calibration.

    Attributes:
        first (str): Name of one input.
        second (str): Name of the other input.
        r (float): Correlation of the two inputs themselves, from -1 to 1; 0 declares them
            uncorrelated.
    """

    model_config = FROZEN

    first: str = Field(min_length=1)
    second: str = Field(min_length=1)
    r: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class Calibration(BaseModel):
    """What a calibration adds to one quantity.

    Attributes:
        inputs (tuple[InputQuantity, ...]): At least one input with its sensitivity.
        correlations (tuple[InputCorrelation, ...]): Declared correlations between the inputs; a
            pair left out counts as uncorrelated and leaves the budget marked as not assessed.
    """

    model_config = FROZEN

    inputs: tuple[InputQuantity, ...] = Field(min_length=1)
    correlations: tuple[InputCorrelation, ...] = ()


class SourceCorrelation(BaseModel):
    """The declared correlation of two sources of a budget.

    Attributes:
        first (BudgetSource): One source.
        second (BudgetSource): The other source.
        r (float): Correlation of their effects on the quantity, from -1 to 1; positive when
            both push it the same way. 0 declares them independent. Between the noise and a
            choice only 0 is possible: the budget has no covariance term there.
    """

    model_config = FROZEN

    first: BudgetSource
    second: BudgetSource
    r: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class QuantitySources(BaseModel):
    """A quantity of a run and what is known about its sources besides the fit.

    Attributes:
        quantity (str): Qualified name of a parameter or a derived quantity, as the fit
            result names it.
        calibration (Calibration | None): The calibration's effect; None if not evaluated.
        correlations (tuple[SourceCorrelation, ...]): Declared correlations between sources that
            enter the total.
    """

    model_config = FROZEN

    quantity: str = Field(min_length=1)
    calibration: Calibration | None = None
    correlations: tuple[SourceCorrelation, ...] = ()


class VariantDesign(BaseModel):
    """What the variants of a run are and how they enter the budget.

    A run has one set of variants, so a budget evaluates the background or the model as a choice,
    never both as separate lines; the other one stays ``source_not_active``.

    Attributes:
        varies (ChoiceSource): Whether the background or the model differs between them.
        reference_variant (str | None): The variant whose value is the headline; required as
            soon as there are two variants.
        variant_set (VariantSet | None): What the set is; None raises ``variant_set_undeclared``.
        mode (BudgetMode): ``auto`` follows ``variant_set``; a named rule is used as asked, or
            refused where it contradicts the declaration.
        weighting (Weighting): Weights of the model average; ``akaike`` needs fits with a known
            sigma and is refused with ``rectangular``, which has no weights.
    """

    model_config = FROZEN

    varies: ChoiceSource
    reference_variant: str | None = Field(default=None, min_length=1)
    variant_set: VariantSet | None = None
    mode: BudgetMode = "auto"
    weighting: Weighting = "equal"


class VariantEstimate(BaseModel):
    """One quantity in one variant.

    Attributes:
        variant (str): Name of the variant.
        value (Finite): Its value there.
        sigma (Uncertainty): Its own sigma there, or the reason there is none.
        conditional_on (tuple[str, ...]): Parameters held at a bound while sigma was computed.
        chi2 (float | None): Chi-squared of the fit with a known sigma, for Akaike weights; None
            if the noise was estimated.
        n_free (NonNegativeInt | None): Free parameters of the fit, for Akaike weights.
        excluded (bool): The fit did not reach a stationary point: it is named, never counted.
        fixed (bool): The quantity was not varied in this variant.
        at_bound (bool): The quantity, or a parameter behind it, ended at a bound.
        undetermined (bool): The data do not determine it in this variant.
    """

    model_config = FROZEN

    variant: str = Field(min_length=1)
    value: Finite
    sigma: Uncertainty
    conditional_on: tuple[str, ...] = ()
    chi2: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    n_free: NonNegativeInt | None = None
    excluded: bool = False
    fixed: bool = False
    at_bound: bool = False
    undetermined: bool = False


class StatUncertainty(BaseModel):
    """The statistical uncertainty of the reference variant, exactly as its fit gave it.

    Attributes:
        sigma (Uncertainty): The fit's own `Sigma`, unchanged, or its `NoSigma`.
        variant (str): The variant it is conditional on.
        conditional_on (tuple[str, ...]): Parameters held at a bound while it was computed.
    """

    model_config = FROZEN

    sigma: Uncertainty
    variant: str = Field(min_length=1)
    conditional_on: tuple[str, ...] = ()


class VariantBlock(BaseModel):
    """The spread of the quantity over the counted variants.

    Attributes:
        n_counted (PositiveInt): Variants in the numbers below.
        n_declared (PositiveInt): Variants of the design, the excluded ones too.
        excluded (tuple[str, ...]): Variants left out, in design order.
        min (Finite): Smallest value.
        max (Finite): Largest value.
        mean (Finite): Mean.
        sd (float | None): Sample standard deviation, a displayed statistic that enters no
            uncertainty; None for a single variant.
        half_range (float): Half the distance from ``min`` to ``max``.
        fixed (tuple[str, ...]): Counted variants in which the quantity was not varied.
        at_bound (tuple[str, ...]): Counted variants in which it ended at a bound.
        undetermined (tuple[str, ...]): Counted variants in which the data do not determine it.
    """

    model_config = FROZEN

    n_counted: PositiveInt
    n_declared: PositiveInt
    excluded: tuple[str, ...]
    min: Finite
    max: Finite
    mean: Finite
    sd: float | None = Field(ge=0.0, allow_inf_nan=False)
    half_range: float = Field(ge=0.0, allow_inf_nan=False)
    fixed: tuple[str, ...]
    at_bound: tuple[str, ...]
    undetermined: tuple[str, ...]


class VariantWeight(BaseModel):
    """The weight of one variant in the model average.

    Attributes:
        variant (str): Name of the variant.
        weight (float): From 0 to 1; the weights of a budget sum to 1.
    """

    model_config = FROZEN

    variant: str = Field(min_length=1)
    weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class ModelTerm(BaseModel):
    """What the choice between the variants alone contributes.

    Attributes:
        mode (BudgetRule): The rule in force.
        formula (FormulaId): The formula of ``sigma``.
        sigma (BudgetUncertainty): The rectangular term, or the between-variant part of the
            model average.
        dof (Literal['infinite', 'not_stated']): Degrees of freedom: ``infinite`` for declared
            limits (JCGM 100:2008, G.4.3); the source of the model average states none.
        weighting (Weighting | None): How the average is weighted; None for ``rectangular``.
        weights (tuple[VariantWeight, ...]): The weight of each counted variant; empty for
            ``rectangular``.
    """

    model_config = FROZEN

    mode: BudgetRule
    formula: FormulaId
    sigma: BudgetUncertainty
    dof: Literal["infinite", "not_stated"]
    weighting: Weighting | None
    weights: tuple[VariantWeight, ...]


class CombinedUncertainty(BaseModel):
    """The statistical uncertainty and the choice in one number, where the user asked for it.

    Attributes:
        value (BudgetUncertainty): The combined standard uncertainty about the headline value.
        rule (Literal['rectangular', 'model_average']): The rule that combined it.
        correlation_assessed (bool): Whether noise and choice are known to be uncorrelated: by
            the rule itself for ``model_average``, whose variance splits without a cross term, by
            a declared correlation of 0 for ``rectangular``.
    """

    model_config = FROZEN

    value: BudgetUncertainty
    rule: Literal["rectangular", "model_average"]
    correlation_assessed: bool


class BudgetWarning(BaseModel):
    """A warning about the variants of a budget.

    Attributes:
        kind (BudgetWarningKind): Which condition holds.
        message (str): One English sentence for the report.
    """

    model_config = FROZEN

    kind: BudgetWarningKind
    message: str = Field(min_length=1)


def _absent(value: float | BaseModel | None) -> bool:
    """Tell whether a field belongs to another rule and stays out of the document.

    Args:
        value (float | BaseModel | None): The field.

    Returns:
        bool: True for None.
    """
    return value is None


class QuantityEstimate(BaseModel):
    """The headline of a quantity with the evidence about its variants.

    Attributes:
        value (Finite): The headline value.
        value_source (str): ``reference:<variant>`` or ``model_average``.
        u_stat (StatUncertainty): The reference variant's own uncertainty; never widened.
        variants (VariantBlock): The spread over the variants.
        model_term (ModelTerm): What the choice alone contributes.
        rule_fired (BudgetRule): The rule in force.
        variant_set (VariantSet | None): The declaration that fired it, as given.
        model_average_u (BudgetUncertainty | None): Uncertainty of the model average about that
            average; only with ``beside``.
        offset_to_reference (Finite | None): The model average minus the headline value; only
            with ``beside``.
        combined (CombinedUncertainty | None): Only with ``rectangular`` and ``model_average``.
        warnings (tuple[BudgetWarning, ...]): In the order of `BudgetWarningKind`.
    """

    model_config = FROZEN

    value: Finite
    value_source: str = Field(pattern=r"^(reference:.+|model_average)$")
    u_stat: StatUncertainty
    variants: VariantBlock
    model_term: ModelTerm
    rule_fired: BudgetRule
    variant_set: VariantSet | None
    model_average_u: BudgetUncertainty | None = Field(default=None, exclude_if=_absent)
    offset_to_reference: Finite | None = Field(default=None, exclude_if=_absent)
    combined: CombinedUncertainty | None = Field(default=None, exclude_if=_absent)
    warnings: tuple[BudgetWarning, ...]

    @model_validator(mode="after")
    def _fields_follow_the_rule(self) -> Self:
        """Require the two labelled fields with ``beside`` and ``combined`` with the other rules.

        Returns:
            Self: The unchanged estimate.

        Raises:
            ValueError: If a field of the rule is missing or one of another rule is given.
        """
        beside = self.rule_fired == "beside"
        labelled = (self.model_average_u is not None, self.offset_to_reference is not None)
        if labelled != (beside, beside) or (self.combined is None) != beside:
            message = (
                "beside carries model_average_u and offset_to_reference and no combined; "
                "every other rule carries combined alone"
            )
            raise ValueError(message)
        return self


class SourceLine(BaseModel):
    """The contribution of one source to a quantity.

    Attributes:
        source (BudgetSource): The source.
        sigma (BudgetUncertainty): Its standard uncertainty in units of the quantity, or the
            reason there is none.
        in_total (bool): Whether it enters the total; False for a source that is not active and
            for the choice under ``beside``.
        correlation_assessed (bool | None): Whether its correlation with every other source of
            the total is declared or follows from the rule; None outside the total.
    """

    model_config = FROZEN

    source: BudgetSource
    sigma: BudgetUncertainty
    in_total: bool
    correlation_assessed: bool | None


class TotalUncertainty(BaseModel):
    """The total of the sources that enter it.

    Attributes:
        rule (FormulaId): The combination rule, the law of propagation of uncertainty with the
            declared covariances.
        sources (tuple[BudgetSource, ...]): The sources in it.
        correlations (tuple[SourceCorrelation, ...]): The declared correlations it includes.
        sigma (BudgetUncertainty): The total about the headline value; without a number when an
            active source has none, with that source's reason.
        correlation_assessed (bool): False if some pair of sources is neither declared nor
            settled by the rule; it was then counted as uncorrelated.
    """

    model_config = FROZEN

    rule: FormulaId
    sources: tuple[BudgetSource, ...]
    correlations: tuple[SourceCorrelation, ...]
    sigma: BudgetUncertainty
    correlation_assessed: bool


class UncertaintyBudget(BaseModel):
    """The uncertainty budget of one quantity of a run.

    Attributes:
        quantity (str): Name of the quantity.
        estimate (QuantityEstimate): The headline and the evidence about the variants.
        sources (tuple[SourceLine, ...]): One line per source, in the order of `SOURCES`.
        total (TotalUncertainty): The total and how it was combined.
    """

    model_config = FROZEN

    quantity: str = Field(min_length=1)
    estimate: QuantityEstimate
    sources: tuple[SourceLine, ...]
    total: TotalUncertainty
