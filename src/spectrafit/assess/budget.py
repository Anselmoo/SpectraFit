r"""The uncertainty budget of a run.

`run_budget` says, per quantity of a run, how much of its uncertainty comes from the noise, the
calibration, the choice of background and the choice of model. Each source has one
`SourceLine`: a standard uncertainty, or the typed reason there is none. A source nobody
evaluated says ``source_not_active``; no line ever shows a zero. The `TotalUncertainty` names its
rule, the declared correlations it used and whether every pair of its sources was assessed.

A background or a model is a choice, not a random draw, so the spread over the variants is not
folded into the statistical uncertainty. The `VariantDesign` names one variant as the reference
and says what the set of variants is; that declaration, never the number of variants, picks the
rule (`resolve_rule`):

- ``beside``, the default: the headline is the reference variant's value with its own sigma;
  next to it stand the spread, the model-average uncertainty about the average and the offset of
  that average from the headline. The choice is shown but not part of the total.
- ``rectangular``, for a ``bracket`` whose ends the user takes as limits: the headline stays, and
  a combined number adds the rectangular term with the offset of the reference.
- ``model_average``, for a ``sample`` of plausible variants: the headline becomes the weighted mean
  with the uncertainty of the model average.

The formulas are in `spectrafit.assess.budget_rules`, the types in `spectrafit.assess.budget_types`.
`quantity_budget` takes values from any source; `variant_estimates` reads them from fits of one
spectrum. Library functions only: nothing here is a step, and nothing is stored.

References: JCGM 100:2008 (GUM), 4.3.7, 5.1.2, 5.2.2 and G.4.3, doi:10.59161/JCGM100-2008E; JCGM
GUM-6:2020, 11.10.4, doi:10.59161/JCGMGUM-6-2020; K. P. Burnham, D. R. Anderson, "Multimodel
inference", Sociol. Methods Res. 33(2) (2004) 261-304, doi:10.1177/0049124104268644.
"""

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Final

from pydantic import BaseModel

from spectrafit.assess.budget_rules import (
    AverageTerms,
    Pair,
    akaike_weights,
    is_correlation_matrix,
    model_average,
    ordered,
    propagate,
    rectangular_term,
)
from spectrafit.assess.budget_types import (
    FROZEN,
    SOURCES,
    BudgetMode,
    BudgetNoSigma,
    BudgetRule,
    BudgetSigma,
    BudgetSource,
    BudgetUncertainty,
    BudgetWarning,
    BudgetWarningKind,
    Calibration,
    ChoiceSource,
    CombinedUncertainty,
    FormulaId,
    InputCorrelation,
    ModelTerm,
    QuantityEstimate,
    QuantitySources,
    SourceCorrelation,
    SourceLine,
    StatUncertainty,
    TotalUncertainty,
    UncertaintyBudget,
    VariantBlock,
    VariantDesign,
    VariantEstimate,
    VariantSet,
    VariantWeight,
    Weighting,
)
from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.derived import DERIVED_QUANTITIES, quantity_dependencies
from spectrafit.fitting.run import VariantFit
from spectrafit.fitting.types import FitResult
from spectrafit.model.background import variant_spread
from spectrafit.project.uncertainty import NoSigma, Sigma

FEW_VARIANTS: Final = 3
"""``few_variants`` is raised below this number of counted variants."""

DEGENERATE_WEIGHT: Final = 0.95
"""``weights_degenerate`` is raised when one weight is above this.

For two variants the boundary is an AIC difference of 2 ln 19 = 5.8888780.
"""

LARGEST_MAGNITUDE: Final = 1e150
"""Largest magnitude a budget takes; the squares of larger numbers leave the float range."""

_FORMULAS: Final[Mapping[BudgetRule, FormulaId]] = {
    "beside": "model-average-total-variance",
    "rectangular": "rectangular-with-offset",
    "model_average": "model-average-total-variance",
}

_MIN_VARIANTS: Final = 2


class BudgetError(SpectraFitError, ValueError):
    """A budget that cannot be made as asked: the message names the cause and a next step."""


def resolve_rule(mode: BudgetMode, variant_set: VariantSet | None) -> BudgetRule:
    """Pick the rule from what the user asked for and declared, never from a count.

    Args:
        mode (BudgetMode): The rule asked for, or ``auto``.
        variant_set (VariantSet | None): The declaration.

    Returns:
        BudgetRule: ``auto`` gives ``rectangular`` for a bracket, ``model_average`` for a sample
            and ``beside`` without a declaration; a named rule is returned as asked.

    Raises:
        BudgetError: ``rectangular`` without a declared bracket, or ``model_average`` over one.

    Examples:
        >>> resolve_rule("auto", "bracket"), resolve_rule("auto", None)
        ('rectangular', 'beside')
    """
    if mode == "auto":
        if variant_set is None:
            return "beside"
        return "rectangular" if variant_set == "bracket" else "model_average"
    if mode == "rectangular" and variant_set != "bracket":
        problem = "the rectangular rule needs variants declared as a bracket"
        raise BudgetError(problem, "declare variant_set='bracket', or use mode='beside'")
    if mode == "model_average" and variant_set == "bracket":
        problem = "a bracket is a pair of limits and is not averaged"
        raise BudgetError(problem, "declare variant_set='sample', or use mode='auto'")
    return mode


def _shown(value: float, method: FormulaId) -> BudgetSigma | BudgetNoSigma:
    """Give a computed uncertainty its type; a zero becomes ``zero_sigma``.

    Args:
        value (float): The uncertainty, not negative.
        method (FormulaId): The formula that gave it.

    Returns:
        BudgetSigma | BudgetNoSigma: The number, or the reason a zero is not shown.
    """
    if value > 0.0:
        return BudgetSigma(value=value, method=method)
    return BudgetNoSigma(reason="zero_sigma")


def _known(sigma: BudgetSigma | BudgetNoSigma | Sigma | NoSigma) -> float | None:
    """Return the number a sigma stands for in a formula.

    Args:
        sigma (BudgetSigma | BudgetNoSigma | Sigma | NoSigma): The sigma.

    Returns:
        float | None: Its value, 0.0 for ``zero_sigma``, None where nothing is known.
    """
    if isinstance(sigma, BudgetSigma | Sigma):
        return sigma.value
    return 0.0 if sigma.reason == "zero_sigma" else None


def _unknown_reason(
    sigmas: Iterable[BudgetSigma | BudgetNoSigma | Sigma | NoSigma],
) -> BudgetNoSigma | None:
    """Return the reason of the first sigma that is not known.

    Args:
        sigmas (Iterable[BudgetSigma | BudgetNoSigma | Sigma | NoSigma]): The sigmas a formula
            needs.

    Returns:
        BudgetNoSigma | None: That reason; None when every sigma is known.
    """
    for sigma in sigmas:
        if isinstance(sigma, BudgetNoSigma | NoSigma) and sigma.reason != "zero_sigma":
            return BudgetNoSigma(reason=sigma.reason)
    return None


def _pairs[C: (InputCorrelation, SourceCorrelation)](
    correlations: Sequence[C], names: Sequence[str], what: str
) -> dict[Pair, float]:
    """Check declared correlations and key them by pair.

    Args:
        correlations (Sequence[C]): The declarations.
        names (Sequence[str]): The names that may be correlated.
        what (str): What the names are, for the message.

    Returns:
        dict[Pair, float]: The correlation of each declared pair.

    Raises:
        BudgetError: A name is not there, a name is paired with itself, a pair is declared twice,
            or no joint distribution has these correlations.
    """
    pairs: dict[Pair, float] = {}
    for entry in correlations:
        pair = ordered(entry.first, entry.second)
        label = f"{shorten(entry.first)} and {shorten(entry.second)}"
        if entry.first not in names or entry.second not in names:
            problem = f"the correlation of {label} names something that is no {what}"
            raise BudgetError(problem, f"use two of: {', '.join(names)}")
        if entry.first == entry.second or pair in pairs:
            problem = f"the correlation of {label} is declared twice or names one thing twice"
            raise BudgetError(problem, "declare each pair of different names once")
        pairs[pair] = entry.r
    if not is_correlation_matrix(pairs):
        problem = f"the declared correlations of the {what}s cannot hold together"
        raise BudgetError(problem, "check the signs and sizes; their matrix has to be a covariance")
    return pairs


def _within_range(name: str, *numbers: float) -> None:
    """Refuse numbers whose squares leave the float range.

    Args:
        name (str): What the numbers belong to, for the message.
        *numbers (float): The numbers.

    Raises:
        BudgetError: A magnitude above `LARGEST_MAGNITUDE`.
    """
    if any(abs(number) > LARGEST_MAGNITUDE for number in numbers):
        problem = f"a number of {shorten(name)} is larger than {LARGEST_MAGNITUDE:g}"
        raise BudgetError(problem, "express the quantity in a larger unit")


def _calibration_line(calibration: Calibration | None) -> tuple[BudgetSigma | BudgetNoSigma, bool]:
    """Propagate the inputs of a calibration to the quantity.

    Args:
        calibration (Calibration | None): The calibration; None if it was not evaluated.

    Returns:
        tuple[BudgetSigma | BudgetNoSigma, bool]: The contribution, and whether every pair of its
            inputs has a declared correlation.

    Raises:
        BudgetError: A name is used twice, the correlations are not valid, or a number is too
            large.
    """
    if calibration is None:
        return BudgetNoSigma(reason="source_not_active"), True
    names = [entry.name for entry in calibration.inputs]
    if len(set(names)) != len(names):
        problem = "two inputs of the calibration have the same name"
        raise BudgetError(problem, "name every input once")
    pairs = _pairs(calibration.correlations, names, "calibration input")
    effects = {entry.name: entry.sensitivity * entry.sigma for entry in calibration.inputs}
    _within_range("the calibration", *effects.values())
    sigma = _shown(propagate(effects, pairs), "gum-linear-propagation")
    return sigma, all(ordered(i, j) in pairs for i, j in combinations(names, 2))


def _reference(
    estimates: Sequence[VariantEstimate], design: VariantDesign | None
) -> VariantEstimate:
    """Find the reference variant of a quantity.

    Args:
        estimates (Sequence[VariantEstimate]): The quantity in every declared variant.
        design (VariantDesign | None): The design.

    Returns:
        VariantEstimate: The named variant; the only one where a run has no choice to make.

    Raises:
        BudgetError: There is no variant, a name is used twice, two or more variants come
            without a reference, or the reference is unknown or excluded.
    """
    names = [entry.variant for entry in estimates]
    if not names or len(set(names)) != len(names):
        problem = "the variants of a budget need at least one entry and different names"
        raise BudgetError(problem, "pass every variant once, under its own name")
    named = None if design is None else design.reference_variant
    if named is None and len(names) >= _MIN_VARIANTS:
        problem = f"the design has {len(names)} variants and no reference_variant"
        raise BudgetError(problem, "name the variant whose value is the headline")
    reference = names[0] if named is None else named
    if reference not in names:
        problem = f"the reference variant {shorten(reference)} is not one of the variants"
        raise BudgetError(problem, f"name one of: {', '.join(shorten(name) for name in names)}")
    found = estimates[names.index(reference)]
    if found.excluded:
        problem = f"the fit of the reference variant {shorten(reference)} is not stationary"
        raise BudgetError(problem, "fit it again from better start values, or name another one")
    return found


def _block(declared: Sequence[VariantEstimate], counted: Sequence[VariantEstimate]) -> VariantBlock:
    """Summarise the quantity over the variants.

    Args:
        declared (Sequence[VariantEstimate]): Every variant.
        counted (Sequence[VariantEstimate]): Those that are not excluded; at least one.

    Returns:
        VariantBlock: Counts, extremes, mean, spread and the lists of marked variants.
    """
    values = [entry.value for entry in counted]
    low, high, mean, sd = values[0], values[0], values[0], None
    if len(values) >= _MIN_VARIANTS:
        (spread,) = variant_spread({"quantity": values})
        low, high, mean, sd = spread.min, spread.max, spread.mean, spread.sd
    return VariantBlock(
        n_counted=len(counted),
        n_declared=len(declared),
        excluded=tuple(entry.variant for entry in declared if entry.excluded),
        min=low,
        max=high,
        mean=mean,
        sd=sd,
        half_range=(high - low) / 2.0,
        fixed=tuple(entry.variant for entry in counted if entry.fixed),
        at_bound=tuple(entry.variant for entry in counted if entry.at_bound),
        undetermined=tuple(entry.variant for entry in counted if entry.undetermined),
    )


def _weights(counted: Sequence[VariantEstimate], weighting: Weighting) -> tuple[float, ...]:
    """Weight the counted variants.

    Args:
        counted (Sequence[VariantEstimate]): The variants.
        weighting (Weighting): ``equal`` or ``akaike``.

    Returns:
        tuple[float, ...]: One weight per variant; ones for ``equal``, since only ratios count
            and whole numbers keep the mean free of rounding.

    Raises:
        BudgetError: Akaike weights for a fit without a known sigma.
    """
    if weighting == "equal":
        return (1.0,) * len(counted)
    chi2 = [entry.chi2 for entry in counted if entry.chi2 is not None]
    n_free = [entry.n_free for entry in counted if entry.n_free is not None]
    if len(chi2) != len(counted) or len(n_free) != len(counted):
        problem = "Akaike weights need the chi-squared of every variant with a known sigma"
        raise BudgetError(problem, "fit with the sigma of the data, or use weighting='equal'")
    return akaike_weights(chi2, n_free)


class _Choice(BaseModel):
    """The variants of one quantity under one rule, before they are written out.

    Attributes:
        rule (BudgetRule): The rule in force.
        average (AverageTerms | None): The model average; None for ``rectangular``.
        term (ModelTerm): What the choice alone contributes.
        noise (BudgetUncertainty): The noise part under this rule.
        combined (BudgetUncertainty): Noise and choice in one number.
    """

    model_config = FROZEN

    rule: BudgetRule
    average: AverageTerms | None
    term: ModelTerm
    noise: BudgetUncertainty
    combined: BudgetUncertainty


def _own_noise(reference: VariantEstimate) -> BudgetSigma | BudgetNoSigma:
    """Write the reference variant's own sigma as the noise line; its sensitivity is 1.

    Args:
        reference (VariantEstimate): The reference variant.

    Returns:
        BudgetSigma | BudgetNoSigma: The same number, or the fit's reason.
    """
    if isinstance(reference.sigma, NoSigma):
        return BudgetNoSigma(reason=reference.sigma.reason)
    return BudgetSigma(value=reference.sigma.value, method="gum-linear-propagation")


def _bracketed(counted: Sequence[VariantEstimate], reference: VariantEstimate) -> _Choice:
    """Evaluate the variants as a bracket.

    Args:
        counted (Sequence[VariantEstimate]): The variants.
        reference (VariantEstimate): The reference variant.

    Returns:
        _Choice: The rectangular term; without a number for one variant and for no width.
    """
    values = [entry.value for entry in counted]
    noise = _own_noise(reference)
    term: BudgetSigma | BudgetNoSigma
    if len(values) < _MIN_VARIANTS:
        term = BudgetNoSigma(reason="too_few_variants")
    elif max(values) == min(values):
        term = BudgetNoSigma(reason="spread_zero_uninformative")
    else:
        term = _shown(rectangular_term(values, reference.value).u, "rectangular-with-offset")
    return _Choice(
        rule="rectangular",
        average=None,
        term=ModelTerm(
            mode="rectangular",
            formula=_FORMULAS["rectangular"],
            sigma=term,
            dof="infinite",
            weighting=None,
            weights=(),
        ),
        noise=noise,
        combined=_total_of({"choice": term, "noise": noise}, {}, "rectangular-with-offset"),
    )


def _averaged(
    counted: Sequence[VariantEstimate],
    reference: VariantEstimate,
    rule: BudgetRule,
    weighting: Weighting,
) -> _Choice:
    """Evaluate the variants as a model average, for the two rules that show one.

    Args:
        counted (Sequence[VariantEstimate]): The variants.
        reference (VariantEstimate): The reference variant.
        rule (BudgetRule): ``beside``, whose noise is the reference's own, or ``model_average``.
        weighting (Weighting): How the variants are weighted.

    Returns:
        _Choice: The average, its between part as the term, and its uncertainty; a single variant
            gives ``too_few_variants``, a variant without a sigma its own reason.
    """
    formula = _FORMULAS[rule]
    single = len(counted) < _MIN_VARIANTS
    raw = (1.0,) if single else _weights(counted, weighting)
    unknown = _unknown_reason(entry.sigma for entry in counted)
    sigmas = [_known(entry.sigma) or 0.0 for entry in counted]
    average = model_average([entry.value for entry in counted], sigmas, raw)
    too_few = BudgetNoSigma(reason="too_few_variants")
    term = ModelTerm(
        mode=rule,
        formula=formula,
        sigma=too_few if single else _shown(average.between, formula),
        dof="not_stated",
        weighting=weighting,
        weights=tuple(
            VariantWeight(variant=entry.variant, weight=weight / sum(raw))
            for entry, weight in zip(counted, raw, strict=True)
        ),
    )
    own = rule == "beside" or single
    within = unknown or _shown(average.within, formula)
    return _Choice(
        rule=rule,
        average=average,
        term=term,
        noise=_own_noise(reference) if own else within,
        combined=too_few if single else (unknown or _shown(average.u, formula)),
    )


def _total_of(
    sigmas: Mapping[str, BudgetSigma | BudgetNoSigma],
    correlations: Mapping[Pair, float],
    method: FormulaId,
) -> BudgetSigma | BudgetNoSigma:
    """Combine contributions, or say which reason keeps the total from being a number.

    Args:
        sigmas (Mapping[str, BudgetSigma | BudgetNoSigma]): The contributions by name.
        correlations (Mapping[Pair, float]): The declared correlations by pair.
        method (FormulaId): The formula the result names.

    Returns:
        BudgetSigma | BudgetNoSigma: The root of the sum of the covariance matrix.
    """
    unknown = _unknown_reason(sigmas.values())
    if unknown is not None:
        return unknown
    effects = {name: _known(sigma) or 0.0 for name, sigma in sigmas.items()}
    return _shown(propagate(effects, correlations), method)


def _warnings(
    block: VariantBlock, reference: VariantEstimate, design: VariantDesign, term: ModelTerm
) -> tuple[BudgetWarning, ...]:
    """Raise the warnings that apply to a variant set.

    Args:
        block (VariantBlock): The spread.
        reference (VariantEstimate): The reference variant.
        design (VariantDesign): The design, with its declaration.
        term (ModelTerm): The model term, with the weights.

    Returns:
        tuple[BudgetWarning, ...]: The warnings that hold, in the order of `BudgetWarningKind`.
            Without a known statistical sigma the spread cannot be called material.
    """
    u_stat = _known(reference.sigma)
    heaviest = max((entry.weight for entry in term.weights), default=0.0)
    several = block.n_counted >= _MIN_VARIANTS
    found: tuple[tuple[BudgetWarningKind, bool, str], ...] = (
        (
            "few_variants",
            block.n_counted < FEW_VARIANTS,
            f"The spread rests on fewer than {FEW_VARIANTS} variants ({block.n_counted} counted).",
        ),
        (
            "model_spread_material",
            u_stat is not None and block.half_range > u_stat,
            f"The half-range over variants ({block.half_range:.3g}) exceeds the statistical sigma.",
        ),
        (
            "weights_degenerate",
            several and heaviest > DEGENERATE_WEIGHT,
            f"One variant carries a weight of {heaviest:.3f}: the average is nearly that variant.",
        ),
        (
            "variant_set_undeclared",
            design.variant_set is None,
            "The design does not declare its variant_set as 'bracket' or 'sample'.",
        ),
    )
    return tuple(BudgetWarning(kind=kind, message=text) for kind, holds, text in found if holds)


def _estimate(
    choice: _Choice,
    block: VariantBlock,
    reference: VariantEstimate,
    design: VariantDesign | None,
    *,
    assessed: bool,
) -> QuantityEstimate:
    """Write out the headline and the evidence about the variants.

    Args:
        choice (_Choice): The variants under the rule.
        block (VariantBlock): The spread.
        reference (VariantEstimate): The reference variant.
        design (VariantDesign | None): The design; None for a run without a choice, which has no
            variant warnings either.
        assessed (bool): Whether noise and choice are known to be uncorrelated.

    Returns:
        QuantityEstimate: The headline value with its noise, choice and model terms.
    """
    headline, source = reference.value, f"reference:{reference.variant}"
    if choice.rule == "model_average" and choice.average is not None:
        headline, source = choice.average.mean, "model_average"
    offset = None if choice.average is None else choice.average.mean - reference.value
    return QuantityEstimate(
        value=headline,
        value_source=source,
        u_stat=StatUncertainty(
            sigma=reference.sigma,
            variant=reference.variant,
            conditional_on=reference.conditional_on,
        ),
        variants=block,
        model_term=choice.term,
        rule_fired=choice.rule,
        variant_set=None if design is None else design.variant_set,
        model_average_u=choice.combined if choice.rule == "beside" else None,
        offset_to_reference=offset if choice.rule == "beside" else None,
        combined=None
        if choice.rule == "beside"
        else CombinedUncertainty(
            value=choice.combined, rule=choice.rule, correlation_assessed=assessed
        ),
        warnings=() if design is None else _warnings(block, reference, design, choice.term),
    )


def _source_pairs(
    sources: QuantitySources, active: Sequence[BudgetSource], choice: ChoiceSource | None
) -> dict[Pair, float]:
    """Check the declared correlations between the sources of the total.

    Args:
        sources (QuantitySources): The declarations.
        active (Sequence[BudgetSource]): The sources of the total.
        choice (ChoiceSource | None): The choice of the design; None without one.

    Returns:
        dict[Pair, float]: The correlation of each declared pair.

    Raises:
        BudgetError: A declaration is not valid, names a source outside the total, or gives noise
            and choice a correlation other than 0.
    """
    pairs = _pairs(sources.correlations, active, "source of the total")
    if choice is not None and pairs.get(ordered("noise", choice), 0.0) != 0.0:
        problem = "the rules for variants have no covariance term between the noise and the choice"
        raise BudgetError(problem, "declare r = 0 if they are independent, or leave the pair out")
    return pairs


def quantity_budget(
    estimates: Sequence[VariantEstimate],
    sources: QuantitySources,
    design: VariantDesign | None = None,
) -> UncertaintyBudget:
    """Build the uncertainty budget of one quantity.

    Args:
        estimates (Sequence[VariantEstimate]): The quantity in every variant of the run; one
            entry for a run without a choice.
        sources (QuantitySources): The quantity, its calibration and the declared correlations.
        design (VariantDesign | None): What the variants are; None only for a single estimate.

    Returns:
        UncertaintyBudget: The headline with its evidence, one line per source, and the total.

    Raises:
        BudgetError: The design has no usable reference, asks for a rule its declaration does not
            allow, or a number or a correlation cannot be used.

    Examples:
        >>> fits = [
        ...     VariantEstimate(
        ...         variant=name,
        ...         value=value,
        ...         sigma=Sigma(value=1.0, method="engine_covariance"),
        ...     )
        ...     for name, value in (("constant", 0.0), ("linear", 0.0), ("shirley", 6.0))
        ... ]
        >>> design = VariantDesign(varies="background_choice", reference_variant="shirley")
        >>> got = quantity_budget(fits, QuantitySources(quantity="p1.area"), design).estimate
        >>> got.value, got.model_average_u.value, got.offset_to_reference
        (6.0, 3.0, -4.0)
    """
    reference = _reference(estimates, design)
    for entry in estimates:
        own = _known(entry.sigma) or 0.0
        _within_range(entry.variant, entry.value, own, entry.chi2 or 0.0)
    counted = [entry for entry in estimates if not entry.excluded]
    rule = "beside" if design is None else resolve_rule(design.mode, design.variant_set)
    weighting: Weighting = "equal" if design is None else design.weighting
    if rule == "rectangular" and weighting != "equal":
        problem = "the rectangular rule has no weights"
        raise BudgetError(problem, "leave weighting at 'equal', or declare variant_set='sample'")
    choice = (
        _bracketed(counted, reference)
        if rule == "rectangular"
        else _averaged(counted, reference, rule, weighting)
    )
    varies = None if design is None else design.varies
    calibration, inputs_assessed = _calibration_line(sources.calibration)
    sigmas: dict[BudgetSource, BudgetSigma | BudgetNoSigma] = {
        "noise": choice.noise,
        "calibration": calibration,
    }
    if varies is not None:
        sigmas[varies] = choice.term.sigma
    active: list[BudgetSource] = [
        name
        for name in SOURCES
        if (name == "noise")
        or (name == "calibration" and sources.calibration is not None)
        or (name == varies and rule != "beside")
    ]
    pairs = _source_pairs(sources, active, varies)
    settled = set(pairs)
    if varies is not None and rule == "model_average":
        settled.add(ordered("noise", varies))
    assessed = {
        name: all(ordered(name, other) in settled for other in active if other != name)
        and (inputs_assessed or name != "calibration")
        for name in active
    }
    return UncertaintyBudget(
        quantity=sources.quantity,
        estimate=_estimate(
            choice,
            _block(estimates, counted),
            reference,
            design,
            assessed=varies is not None and ordered("noise", varies) in settled,
        ),
        sources=tuple(
            SourceLine(
                source=name,
                sigma=sigmas.get(name, BudgetNoSigma(reason="source_not_active")),
                in_total=name in assessed,
                correlation_assessed=assessed.get(name),
            )
            for name in SOURCES
        ),
        total=TotalUncertainty(
            rule="gum-linear-propagation",
            sources=tuple(active),
            correlations=sources.correlations,
            sigma=_total_of(
                {name: sigmas[name] for name in active}, pairs, "gum-linear-propagation"
            ),
            correlation_assessed=all(assessed.values()),
        ),
    )


def _behind(result: FitResult, quantity: str) -> tuple[str, ...]:
    """Return the parameters behind a quantity of a fit.

    Args:
        result (FitResult): The fit.
        quantity (str): Qualified name of a parameter or a derived quantity.

    Returns:
        tuple[str, ...]: The parameter itself, or every parameter the derived quantity depends on.
    """
    component_id, _, kind = quantity.rpartition(".")
    for component in result.request.model.components:
        for derived in DERIVED_QUANTITIES:
            if component.id == component_id and derived == kind:
                return quantity_dependencies(component, derived, varied_only=False)
    return (quantity,)


def _read(fit: VariantFit, quantity: str) -> VariantEstimate:
    """Read one quantity from the fit of one variant.

    Args:
        fit (VariantFit): The fit and the name of its variant.
        quantity (str): Qualified name of a parameter or a derived quantity.

    Returns:
        VariantEstimate: Its value and sigma as the fit shows them, with the marks of the
            stationarity check.

    Raises:
        BudgetError: The fit has no such quantity, or derived no value for it.
    """
    result = fit.result
    cells = {cell.name: cell for cell in result.outcome.parameters}
    derived = {entry.name: entry for entry in result.derived}
    value: float | None
    sigma: Sigma | NoSigma
    if quantity in cells:
        shown = result.sigmas.of(quantity)
        value, sigma, held = cells[quantity].value, shown.sigma, shown.conditional_on
        behind = (quantity,)
    elif quantity in derived:
        found = derived[quantity]
        value, sigma, held = found.value, found.sigma, found.conditional_on
        behind = _behind(result, quantity)
    else:
        value, sigma, held, behind = None, NoSigma(reason="not_estimated"), (), ()
    if value is None:
        problem = f"variant {shorten(fit.name)} has no value for {shorten(quantity)}"
        raise BudgetError(problem, "name a quantity that every variant's fit reports")
    check = result.stationarity
    return VariantEstimate(
        variant=fit.name,
        value=value,
        sigma=sigma,
        conditional_on=held,
        chi2=check.chi2 if result.request.data.sigma is not None else None,
        n_free=sum(cell.vary for cell in result.outcome.parameters),
        excluded=not check.passed,
        fixed=not any(cells[name].vary for name in behind),
        at_bound=any(bound.name in behind for bound in check.active),
        undetermined=any(name in behind for name in check.excluded),
    )


def variant_estimates(fits: Sequence[VariantFit], quantity: str) -> tuple[VariantEstimate, ...]:
    """Read one quantity from the fits of a run.

    Args:
        fits (Sequence[VariantFit]): One fit per variant, all of the same spectrum;
            `spectrafit.fitting.run.fit_background_variants` returns them for backgrounds.
        quantity (str): Qualified name of a parameter or a derived quantity.

    Returns:
        tuple[VariantEstimate, ...]: One entry per fit, in order. A fit that is not stationary is
            marked as excluded.

    Raises:
        BudgetError: The fits are of different spectra, or one does not report the quantity.
    """
    spectra = {fit.result.request.data.model_dump_json() for fit in fits}
    if len(spectra) > 1:
        problem = "the variants were fitted to different data"
        raise BudgetError(problem, "fit every variant to the same spectrum, sigma and mask")
    return tuple(_read(fit, quantity) for fit in fits)


def _parts(fit: VariantFit) -> dict[str, str]:
    """Write out the fitted model by role, so that two models can be compared part by part.

    Args:
        fit (VariantFit): The fit of one variant.

    Returns:
        dict[str, str]: The components of each role, and the ties, as text.
    """
    model = fit.result.request.model
    parts = dict.fromkeys(("peak", "edge", "background"), "")
    for component in model.components:
        parts[component.ROLE] += component.model_dump_json()
    parts["ties"] = "".join(tie.model_dump_json() for tie in model.ties)
    return parts


def _check_choice(fits: Sequence[VariantFit], varies: ChoiceSource) -> None:
    """Refuse a design that names a choice the fitted models did not make.

    The spread stands under the named source, so a wrong name moves it to another line. Only the
    clear cases are refused: the models differ in their background components and in nothing
    else, or in their peaks and in nothing else.

    Args:
        fits (Sequence[VariantFit]): One fit per variant.
        varies (ChoiceSource): The choice the design names.

    Raises:
        BudgetError: The models differ in the other choice alone.
    """
    parts = [_parts(fit) for fit in fits]
    differing = {role for part in parts for role in part if part[role] != parts[0][role]}
    role, other = ("peak", "model_choice")
    if varies == "model_choice":
        role, other = ("background", "background_choice")
    if differing == {role}:
        problem = f"the fitted models differ in their {role} components only, not a {varies}"
        raise BudgetError(problem, f"declare varies='{other}'")


def run_budget(
    fits: Sequence[VariantFit],
    quantities: Sequence[QuantitySources],
    design: VariantDesign | None = None,
) -> tuple[UncertaintyBudget, ...]:
    """Build the uncertainty budget of a run: one entry per quantity.

    Args:
        fits (Sequence[VariantFit]): One fit per variant, all of the same spectrum; one entry for
            a run without a choice.
        quantities (Sequence[QuantitySources]): The quantities, each with its calibration and
            its declared correlations.
        design (VariantDesign | None): What the variants are; None only for a single fit. A
            stationary fit counts even if its engine reported no convergence; the
            budget has no warning for that, `fit_background_variants` gives one.

    Returns:
        tuple[UncertaintyBudget, ...]: One budget per quantity, in order.

    Raises:
        BudgetError: A quantity cannot be read from every fit, has no budget as asked (see
            `quantity_budget`), or the design names a choice the fitted models did not make.
    """  # noqa: DOC502  # raised by _check_choice, variant_estimates and quantity_budget
    if design is not None:
        _check_choice(fits, design.varies)
    return tuple(
        quantity_budget(variant_estimates(fits, entry.quantity), entry, design)
        for entry in quantities
    )
