"""The uncertainty budget: sources, total, variants, warnings, documents.

The oracles are closed forms written out with numpy, cases worked by hand, hand-written
JSON documents and seeded Monte Carlo draws with numpy. Some tests assert one whole property each;
the others cover refusals, real background fits and the formulas.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError

from spectrafit.assess import (
    BudgetError,
    Calibration,
    InputQuantity,
    QuantitySources,
    SourceCorrelation,
    UncertaintyBudget,
    VariantDesign,
    VariantEstimate,
    quantity_budget,
    run_budget,
    variant_estimates,
)
from spectrafit.assess.budget_rules import (
    akaike_weights,
    model_average,
    propagate,
    rectangular_term,
)
from spectrafit.assess.budget_types import (
    BudgetMode,
    BudgetNoSigma,
    BudgetRule,
    BudgetSigma,
    BudgetSource,
    BudgetWarningKind,
    ChoiceSource,
    CombinedUncertainty,
    InputCorrelation,
    QuantityEstimate,
    SourceLine,
    VariantSet,
)
from spectrafit.fitting.run import VariantFit, fit_background_variants, fit_spectrum
from spectrafit.fitting.types import FitData, FitRequest
from spectrafit.model.background import BackgroundVariant, BackgroundVariants, variant_models
from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.project.uncertainty import NoSigma, NoSigmaReason, Sigma

PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=4.0, min=0.0),
    center=ParameterSpec(value=5.1),
    sigma=ParameterSpec(value=0.9, min=0.1),
)
LEVEL: Final = ConstantBackground(id="b", c=ParameterSpec(value=1.0))
HEIGHT: Final = qualified(PEAK, "amplitude")
CENTER: Final = qualified(PEAK, "center")
WIDTH: Final = qualified(PEAK, "sigma")
AREA: Final = f"{PEAK.id}.area"

SEEDS: Final = 50
DRAWS: Final = 1_000_000
PLAIN: Final = QuantitySources(quantity="q")
NAMES: Final = ("a", "b", "c", "d", "e", "f", "g")


def _u(value: float) -> Sigma | NoSigma:
    # Give a known sigma its type; an exact zero is the fit's ``zero_sigma``.
    if value == 0.0:
        return NoSigma(reason="zero_sigma")
    return Sigma(value=value, method="engine_covariance")


def _variants(values: Sequence[float], u: float = 1.0) -> list[VariantEstimate]:
    return [
        VariantEstimate(variant=name, value=value, sigma=_u(u))
        for name, value in zip(NAMES, values, strict=False)
    ]


def _design(
    reference: str = "a",
    variant_set: VariantSet | None = None,
    mode: BudgetMode = "auto",
) -> VariantDesign:
    return VariantDesign(
        varies="background_choice",
        reference_variant=reference,
        variant_set=variant_set,
        mode=mode,
    )


def _estimate(
    values: Sequence[float], design: VariantDesign | None = None, u: float = 1.0
) -> QuantityEstimate:
    return quantity_budget(_variants(values, u), PLAIN, design or _design()).estimate


def _number(sigma: BudgetSigma | BudgetNoSigma | None) -> float:
    assert isinstance(sigma, BudgetSigma)
    return sigma.value


def _combined(estimate: QuantityEstimate) -> float:
    assert isinstance(estimate.combined, CombinedUncertainty)
    return _number(estimate.combined.value)


def _line(budget: UncertaintyBudget, source: BudgetSource) -> SourceLine:
    (line,) = (line for line in budget.sources if line.source == source)
    return line


def _kinds(estimate: QuantityEstimate) -> set[BudgetWarningKind]:
    return {warning.kind for warning in estimate.warnings}


def _linear_case(seed: int) -> tuple[VariantFit, float, float]:
    # Fit the height of a peak of known shape, with the closed-form height and its sigma.
    rng = np.random.default_rng([20261220, 17, 1, seed])
    centre, width = rng.uniform(4.0, 6.0), rng.uniform(0.5, 1.5)
    x = np.linspace(0.0, 10.0, 61)
    shape = np.exp(-0.5 * ((x - centre) / width) ** 2)
    sigma = rng.uniform(0.05, 0.4, x.size)
    y = rng.uniform(3.0, 9.0) * shape + rng.normal(0.0, sigma)
    information = float(np.sum((shape / sigma) ** 2))
    height = float(np.sum(shape * y / sigma**2)) / information
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=5.0, min=0.0),
        center=ParameterSpec(value=centre, vary=False),
        sigma=ParameterSpec(value=width, vary=False),
    )
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()),
        axis_unit="eV",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=data))
    return VariantFit(name="only", result=result), height, 1.0 / math.sqrt(information)


def test_noise_and_calibration_equal_the_analytic_propagation_per_seed() -> None:
    """The height goes through a gain k and a transmission t: q = height / (k t).

    The oracle for the calibration is the relative form ``q * hypot(u_k / k, u_t / t)``; the
    budget gets the partial derivatives ``-q / k`` and ``-q / t``.
    """
    for seed in range(SEEDS):
        fit, height, u_noise = _linear_case(seed)
        rng = np.random.default_rng([20261220, 17, 2, seed])
        k, t = (float(v) for v in rng.uniform(0.6, 3.0, 2))
        u_k, u_t = (float(v) for v in rng.uniform(0.01, 0.1, 2))
        calibration = Calibration(
            inputs=(
                InputQuantity(name="gain", sensitivity=-height / k, sigma=u_k),
                InputQuantity(name="transmission", sensitivity=-height / t, sigma=u_t),
            )
        )
        u_calibration = height * math.hypot(u_k / k, u_t / t)
        with_both = QuantitySources(quantity=HEIGHT, calibration=calibration)

        (noise_only,) = run_budget([fit], [QuantitySources(quantity=HEIGHT)])
        exact = VariantEstimate(variant="only", value=height, sigma=NoSigma(reason="zero_sigma"))
        calibration_only = quantity_budget([exact], with_both)
        (both,) = run_budget([fit], [with_both])

        for budget in (noise_only, both):
            assert budget.estimate.value == pytest.approx(height, rel=1e-8)
            assert _number(_line(budget, "noise").sigma) == pytest.approx(
                u_noise, rel=1e-10, abs=0.0
            )
        for budget in (calibration_only, both):
            assert _number(_line(budget, "calibration").sigma) == pytest.approx(
                u_calibration, rel=1e-10, abs=0.0
            )
        for budget, total in (
            (noise_only, u_noise),
            (calibration_only, u_calibration),
            (both, math.hypot(u_noise, u_calibration)),
        ):
            assert _number(budget.total.sigma) == pytest.approx(total, rel=1e-10, abs=0.0)


def _inactive(source: BudgetSource) -> JsonValue:
    return {
        "source": source,
        "sigma": {"kind": "no_sigma", "reason": "source_not_active"},
        "in_total": False,
        "correlation_assessed": None,
    }


CALIBRATION: Final = Calibration(inputs=(InputQuantity(name="offset", sensitivity=1.0, sigma=4.0),))


@pytest.mark.parametrize("off", ["calibration", "background_choice"])
def test_a_source_switched_off_says_so_and_never_shows_a_zero(off: BudgetSource) -> None:
    choice = off != "background_choice"
    budget = quantity_budget(
        _variants([1.0, 3.0, 4.0] if choice else [1.0]),
        QuantitySources(quantity="q", calibration=None if off == "calibration" else CALIBRATION),
        _design(variant_set="sample") if choice else None,
    )
    assert [line.source for line in budget.sources] == [
        "noise",
        "calibration",
        "background_choice",
        "model_choice",
    ]
    lines = {line.source: line for line in budget.sources}
    assert lines[off].model_dump(mode="json") == _inactive(off)
    on: set[BudgetSource] = {"noise", "calibration", "background_choice"} - {off}
    assert all(_number(lines[source].sigma) > 0.0 for source in on)
    assert sum(getattr(line.sigma, "value", None) == 0.0 for line in budget.sources) == 0
    assert off not in budget.total.sources
    with pytest.raises(ValidationError):
        BudgetSigma(value=0.0, method="gum-linear-propagation")


def test_the_total_names_its_rule_and_includes_the_declared_covariance() -> None:
    noise = _variants([10.0], u=3.0)
    declared = SourceCorrelation(first="noise", second="calibration", r=0.5)

    total = quantity_budget(
        noise, QuantitySources(quantity="q", calibration=CALIBRATION, correlations=(declared,))
    ).total
    assert total.rule == "gum-linear-propagation"
    assert total.sources == ("noise", "calibration")
    assert total.correlations == (declared,)
    assert total.correlation_assessed is True
    assert _number(total.sigma) ** 2 == pytest.approx(37.0, rel=1e-14)

    silent = quantity_budget(noise, QuantitySources(quantity="q", calibration=CALIBRATION))
    assert silent.total.correlation_assessed is False
    assert _line(silent, "noise").correlation_assessed is False
    assert _line(silent, "calibration").correlation_assessed is False
    assert _number(silent.total.sigma) == 5.0

    independent = declared.model_copy(update={"r": 0.0})
    shown = quantity_budget(
        noise, QuantitySources(quantity="q", calibration=CALIBRATION, correlations=(independent,))
    )
    assert shown.total.correlation_assessed is True
    assert _line(shown, "noise").correlation_assessed is True
    assert _line(shown, "calibration").correlation_assessed is True
    assert _number(shown.total.sigma) == 5.0


BACKGROUNDS: Final = BackgroundVariants(
    base=FitModel(components=(PEAK,)),
    variants=(
        BackgroundVariant(name="constant", components=(LEVEL,)),
        BackgroundVariant(
            name="linear",
            components=(
                LinearBackground(
                    id="b", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=1.0)
                ),
            ),
        ),
        BackgroundVariant(
            name="held",
            components=(ConstantBackground(id="b", c=ParameterSpec(value=1.2, vary=False)),),
        ),
    ),
)


def _spectrum(*, with_sigma: bool = True) -> FitData:
    rng = np.random.default_rng([20261220, 17, 4])
    x = np.linspace(0.0, 10.0, 101)
    y = 5.0 * np.exp(-0.5 * (x - 5.0) ** 2) + 1.0 + 0.05 * x + rng.normal(0.0, 0.05, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.05,) * x.size if with_sigma else None,
        axis_unit="eV",
        value_unit="1",
    )


def test_the_default_headline_is_the_reference_fit_bit_for_bit_beside_the_spread() -> None:
    quantity = QuantitySources(quantity=HEIGHT)
    fits = fit_background_variants(BACKGROUNDS, _spectrum()).variants
    for name, model in zip(
        ("constant", "linear", "held"), variant_models(BACKGROUNDS), strict=True
    ):
        alone = fit_spectrum(FitRequest(model=model, data=_spectrum()))
        (cell,) = (p for p in alone.outcome.parameters if p.name == HEIGHT)
        for used in (fits, [fit for fit in fits if fit.name in {name, "linear", "constant"}]):
            (budget,) = run_budget(used, [quantity], _design(name))
            assert budget.estimate.rule_fired == "beside"
            assert budget.estimate.value_source == f"reference:{name}"
            assert budget.estimate.value == cell.value
            assert budget.estimate.u_stat.sigma == alone.sigmas.of(HEIGHT).sigma
            assert isinstance(budget.estimate.u_stat.sigma, Sigma)

    marks = [
        VariantEstimate(variant="a", value=1.0, sigma=_u(0.25)),
        VariantEstimate(variant="b", value=2.0, sigma=_u(1.0), fixed=True),
        VariantEstimate(variant="c", value=6.0, sigma=_u(1.0), at_bound=True, undetermined=True),
    ]
    out = VariantEstimate(variant="x", value=99.0, sigma=_u(1.0), excluded=True)
    few = quantity_budget(marks[:2], PLAIN, _design()).estimate
    estimate = quantity_budget([*marks, out], PLAIN, _design()).estimate
    block = estimate.variants
    assert (block.n_counted, block.n_declared, block.excluded) == (3, 4, ("x",))
    assert (block.min, block.max, block.mean, block.half_range) == (1.0, 6.0, 3.0, 2.5)
    assert block.sd is not None
    assert (block.fixed, block.at_bound, block.undetermined) == (("b",), ("c",), ("c",))
    assert (estimate.value, estimate.u_stat) == (few.value, few.u_stat)
    assert (estimate.value, estimate.u_stat.sigma) == (1.0, marks[0].sigma)


def test_the_rectangular_rule_needs_a_bracket_and_equals_hand_cases_and_draws() -> None:
    for undeclared in (None, "sample"):
        with pytest.raises(BudgetError, match="declared as a bracket"):
            _estimate([1.0, 3.0], _design(variant_set=undeclared, mode="rectangular"))
    for mode in ("auto", "rectangular"):
        design = _design(variant_set="bracket", mode=mode)
        for u_stat, u_c in ((0.0, 1.1547005), (0.5, 1.2583057)):
            estimate = _estimate([1.0, 3.0], design, u=u_stat)
            assert estimate.value == 1.0
            assert _number(estimate.model_term.sigma) == pytest.approx(1.1547005, rel=1e-7)
            assert _combined(estimate) == pytest.approx(u_c, rel=1e-7)
            rng = np.random.default_rng([20261220, 17, 5])
            draws = rng.uniform(1.0, 3.0, DRAWS) + rng.normal(0.0, u_stat, DRAWS)
            rms = float(np.sqrt(np.mean((draws - 1.0) ** 2)))
            assert _combined(estimate) == pytest.approx(rms, rel=2e-3)


def _scored(
    values: Sequence[float], u: Sequence[float], chi2: Sequence[float], k: Sequence[int]
) -> list[VariantEstimate]:
    return [
        VariantEstimate(variant=n, value=v, sigma=_u(s), chi2=c, n_free=free)
        for n, v, s, c, free in zip(NAMES, values, u, chi2, k, strict=False)
    ]


AKAIKE: Final = VariantDesign(
    varies="model_choice", reference_variant="a", variant_set="sample", weighting="akaike"
)


def _aicc_weights(chi2: Sequence[float], k: Sequence[int], n: int) -> list[float]:
    # Weigh by the AICc, the criterion the budget must not use.
    aicc = [c + 2 * p + 2 * p * (p + 1) / (n - p - 1) for c, p in zip(chi2, k, strict=True)]
    assert aicc == pytest.approx([17.5, 22.2857143], rel=1e-7)
    raw = [math.exp(-(a - min(aicc)) / 2.0) for a in aicc]
    return [r / sum(raw) for r in raw]


def test_the_model_average_equals_hand_cases_weights_and_a_drawn_mixture() -> None:
    """The drawn mixture is asymmetric; the variance of its draws has a standard error of 9.3e-4."""
    equal = _estimate([0.0, 0.0, 6.0], _design(variant_set="sample"))
    assert equal.model_term.weighting == "equal"
    assert (equal.value, equal.value_source) == (2.0, "model_average")
    assert _combined(equal) ** 2 == 9.0

    two = _scored([1.0, 2.0], [1.0, 1.0], [10.0, 8.0], [3, 5])
    weights = [w.weight for w in quantity_budget(two, PLAIN, AKAIKE).estimate.model_term.weights]
    assert weights == pytest.approx([0.7310586, 0.2689414], rel=1e-7)
    aicc = _aicc_weights([10.0, 8.0], [3, 5], 20)
    assert aicc == pytest.approx([0.9162810, 0.0837190], rel=1e-6)
    assert all(abs(a - w) > 1e-7 * w for a, w in zip(aicc, weights, strict=True))

    for delta, heaviest, raised in ((5.8, 0.9478, False), (6.0, 0.9526, True)):
        pair = _scored([1.0, 2.0], [1.0, 1.0], [4.0, 4.0 + delta], [3, 3])
        estimate = quantity_budget(pair, PLAIN, AKAIKE).estimate
        assert estimate.model_term.weights[0].weight == pytest.approx(heaviest, abs=5e-5)
        assert ("weights_degenerate" in _kinds(estimate)) is raised

    theta, u, chi2 = (0.0, 1.0, 5.0), (1.0, 0.5, 0.8), (10.0, 11.8, 10.7)
    asymmetric = quantity_budget(_scored(theta, u, chi2, (3, 3, 3)), PLAIN, AKAIKE).estimate
    w = np.exp(-0.5 * (np.array(chi2) - 10.0))
    w /= w.sum()
    rng = np.random.default_rng([20261220, 17, 6])
    picked = rng.choice(3, size=DRAWS, p=w)
    draws = rng.normal(np.array(theta)[picked], np.array(u)[picked])
    assert asymmetric.value == pytest.approx(float(w @ np.array(theta)), rel=1e-12)
    assert _combined(asymmetric) ** 2 == pytest.approx(float(draws.var()), rel=2e-3)


@pytest.mark.parametrize(
    ("declared", "fired", "warned"),
    [
        ("bracket", "rectangular", False),
        ("sample", "model_average", False),
        (None, "beside", True),
    ],
)
def test_auto_fires_the_rule_of_the_declaration_whatever_the_count(
    declared: VariantSet | None, fired: BudgetRule, *, warned: bool
) -> None:
    for values in ([1.0, 3.0], [1.0, 3.0, 2.0, 2.5, 1.5, 4.0, 0.5]):
        estimate = _estimate(values, _design(variant_set=declared))
        assert estimate.variants.n_counted == len(values)
        assert estimate.rule_fired == estimate.model_term.mode == fired
        assert estimate.variant_set == declared
        assert ("variant_set_undeclared" in _kinds(estimate)) is warned


def test_the_reference_is_the_headline_with_two_labelled_fields_beside_it() -> None:
    theta = [0.0, 0.0, 6.0]
    for design in (None, VariantDesign(varies="background_choice")):
        with pytest.raises(BudgetError, match="no reference_variant"):
            quantity_budget(_variants(theta), PLAIN, design)

    default = _estimate(theta, _design("c"))
    assert (default.value, default.value_source) == (6.0, "reference:c")
    assert default.u_stat.sigma == _u(1.0)
    printed = default.model_dump(mode="json")
    assert printed["model_average_u"]["value"] == 3.0
    assert printed["offset_to_reference"] == -4.0

    averaged = _estimate(theta, _design("c", "sample", "model_average"))
    assert (averaged.value, averaged.value_source) == (2.0, "model_average")
    assert _combined(averaged) == 3.0

    half_range = 3.0
    for u_stat, material in (
        (math.nextafter(half_range, 0.0), True),
        (half_range, False),
        (math.nextafter(half_range, 9.0), False),
    ):
        estimate = _estimate(theta, _design("c"), u=u_stat)
        assert ("model_spread_material" in _kinds(estimate)) is material
        assert (estimate.value, estimate.u_stat.sigma) == (6.0, _u(u_stat))


def _warning(kind: BudgetWarningKind, message: str) -> JsonValue:
    return {"kind": kind, "message": message}


def _sigma(value: float, method: str) -> JsonValue:
    return {"kind": "sigma", "value": value, "method": method}


_AVERAGE: Final = "model-average-total-variance"
_GUM: Final = "gum-linear-propagation"
_UNDECLARED: Final = _warning(
    "variant_set_undeclared",
    "The design does not declare its variant_set as 'bracket' or 'sample'.",
)
_U_STAT: Final[JsonValue] = {
    "sigma": {"kind": "sigma", "value": 1.0, "method": "engine_covariance"},
    "variant": "c",
    "conditional_on": [],
}


def _third(variant: str) -> JsonValue:
    return {"variant": variant, "weight": 1 / 3}


def _expected(estimate: Mapping[str, JsonValue], **lines: JsonValue) -> JsonValue:
    # Write out a budget without calibration around the estimate of one mode.
    return {
        "quantity": AREA,
        "estimate": dict(estimate),
        "sources": [
            lines["noise"],
            _inactive("calibration"),
            lines["choice"],
            _inactive("model_choice"),
        ],
        "total": lines["total"],
    }


_BLOCK: Final[dict[str, JsonValue]] = {
    "n_counted": 3,
    "n_declared": 3,
    "excluded": [],
    "fixed": [],
    "at_bound": [],
    "undetermined": [],
}

BESIDE_DOCUMENT: Final = _expected(
    {
        "value": 6.0,
        "value_source": "reference:c",
        "u_stat": _U_STAT,
        "variants": _BLOCK
        | {"min": 0.0, "max": 6.0, "mean": 2.0, "sd": math.sqrt(12.0), "half_range": 3.0},
        "model_term": {
            "mode": "beside",
            "formula": _AVERAGE,
            "sigma": _sigma(math.sqrt(8.0), _AVERAGE),
            "dof": "not_stated",
            "weighting": "equal",
            "weights": [_third("a"), _third("b"), _third("c")],
        },
        "rule_fired": "beside",
        "variant_set": None,
        "model_average_u": _sigma(3.0, _AVERAGE),
        "offset_to_reference": -4.0,
        "warnings": [
            _warning(
                "model_spread_material",
                "The half-range over variants (3) exceeds the statistical sigma.",
            ),
            _UNDECLARED,
        ],
    },
    noise={
        "source": "noise",
        "sigma": _sigma(1.0, _GUM),
        "in_total": True,
        "correlation_assessed": True,
    },
    choice={
        "source": "background_choice",
        "sigma": _sigma(math.sqrt(8.0), _AVERAGE),
        "in_total": False,
        "correlation_assessed": None,
    },
    total={
        "rule": _GUM,
        "sources": ["noise"],
        "correlations": [],
        "sigma": _sigma(1.0, _GUM),
        "correlation_assessed": True,
    },
)
"""Variants 0, 0, 6 with sigma 1 and the reference 6."""

AVERAGE_DOCUMENT: Final = _expected(
    {
        "value": 2.0,
        "value_source": "model_average",
        "u_stat": _U_STAT,
        "variants": _BLOCK
        | {"min": 0.0, "max": 6.0, "mean": 2.0, "sd": math.sqrt(12.0), "half_range": 3.0},
        "model_term": {
            "mode": "model_average",
            "formula": _AVERAGE,
            "sigma": _sigma(math.sqrt(8.0), _AVERAGE),
            "dof": "not_stated",
            "weighting": "equal",
            "weights": [_third("a"), _third("b"), _third("c")],
        },
        "rule_fired": "model_average",
        "variant_set": "sample",
        "combined": {
            "value": _sigma(3.0, _AVERAGE),
            "rule": "model_average",
            "correlation_assessed": True,
        },
        "warnings": [
            _warning(
                "model_spread_material",
                "The half-range over variants (3) exceeds the statistical sigma.",
            )
        ],
    },
    noise={
        "source": "noise",
        "sigma": _sigma(1.0, _AVERAGE),
        "in_total": True,
        "correlation_assessed": True,
    },
    choice={
        "source": "background_choice",
        "sigma": _sigma(math.sqrt(8.0), _AVERAGE),
        "in_total": True,
        "correlation_assessed": True,
    },
    total={
        "rule": _GUM,
        "sources": ["noise", "background_choice"],
        "correlations": [],
        "sigma": _sigma(3.0, _GUM),
        "correlation_assessed": True,
    },
)
"""The same variants as a declared sample."""

RECTANGULAR_DOCUMENT: Final = _expected(
    {
        "value": 4.0,
        "value_source": "reference:c",
        "u_stat": _U_STAT,
        "variants": _BLOCK | {"min": 1.0, "max": 7.0, "mean": 4.0, "sd": 3.0, "half_range": 3.0},
        "model_term": {
            "mode": "rectangular",
            "formula": "rectangular-with-offset",
            "sigma": _sigma(math.sqrt(3.0), "rectangular-with-offset"),
            "dof": "infinite",
            "weighting": None,
            "weights": [],
        },
        "rule_fired": "rectangular",
        "variant_set": "bracket",
        "combined": {
            "value": _sigma(2.0, "rectangular-with-offset"),
            "rule": "rectangular",
            "correlation_assessed": False,
        },
        "warnings": [
            _warning(
                "model_spread_material",
                "The half-range over variants (3) exceeds the statistical sigma.",
            )
        ],
    },
    noise={
        "source": "noise",
        "sigma": _sigma(1.0, _GUM),
        "in_total": True,
        "correlation_assessed": False,
    },
    choice={
        "source": "background_choice",
        "sigma": _sigma(math.sqrt(3.0), "rectangular-with-offset"),
        "in_total": True,
        "correlation_assessed": False,
    },
    total={
        "rule": _GUM,
        "sources": ["noise", "background_choice"],
        "correlations": [],
        "sigma": _sigma(2.0, _GUM),
        "correlation_assessed": False,
    },
)
"""Variants 1, 7, 4 as a bracket, the reference 4 in the middle: 36 / 12 = 3 and 1 + 3 = 4."""


def _assert_same(got: JsonValue, expected: JsonValue, path: str = "$") -> None:
    """Compare two JSON documents field for field; numbers to 4 units in the last place."""
    if isinstance(expected, dict):
        assert isinstance(got, dict), path
        assert got.keys() == expected.keys(), path
        for key, value in expected.items():
            _assert_same(got[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(got, list), path
        assert len(got) == len(expected), path
        for index, value in enumerate(expected):
            _assert_same(got[index], value, f"{path}[{index}]")
    elif isinstance(expected, float):
        assert isinstance(got, float), path
        assert got == pytest.approx(expected, rel=9e-16, abs=0.0), path
    else:
        assert (type(got), got) == (type(expected), expected), path


def _check_documents() -> None:
    cases: tuple[tuple[list[float], VariantSet | None, JsonValue], ...] = (
        ([0.0, 0.0, 6.0], None, BESIDE_DOCUMENT),
        ([0.0, 0.0, 6.0], "sample", AVERAGE_DOCUMENT),
        ([1.0, 7.0, 4.0], "bracket", RECTANGULAR_DOCUMENT),
    )
    for values, declared, expected in cases:
        budget = quantity_budget(
            _variants(values), QuantitySources(quantity=AREA), _design("c", declared)
        )
        _assert_same(budget.model_dump(mode="json"), expected)
        assert UncertaintyBudget.model_validate_json(budget.model_dump_json()) == budget


def _check_warning_boundaries() -> None:
    assert "few_variants" in _kinds(_estimate([1.0, 2.0]))
    assert "few_variants" not in _kinds(_estimate([1.0, 2.0, 3.0]))
    assert "model_spread_material" in _kinds(_estimate([1.0, 3.0], u=math.nextafter(1.0, 0.0)))
    assert "model_spread_material" not in _kinds(_estimate([1.0, 3.0], u=math.nextafter(1.0, 2.0)))
    for delta, raised in ((6.0, True), (5.8, False)):
        pair = _scored([1.0, 2.0], [1.0, 1.0], [4.0, 4.0 + delta], [3, 3])
        found = _kinds(quantity_budget(pair, PLAIN, AKAIKE).estimate)
        assert ("weights_degenerate" in found) is raised
    assert "variant_set_undeclared" in _kinds(_estimate([1.0, 2.0]))
    for declared in ("bracket", "sample"):
        found = _kinds(_estimate([1.0, 2.0], _design(variant_set=declared)))
        assert "variant_set_undeclared" not in found


def _check_small_n() -> None:
    too_few = BudgetNoSigma(reason="too_few_variants")
    one = _estimate([1.0])
    assert (one.model_average_u, one.model_term.sigma) == (too_few, too_few)
    for declared in ("bracket", "sample"):
        combined = _estimate([1.0], _design(variant_set=declared)).combined
        assert combined is not None
        assert combined.value == too_few

    rectangular = _estimate([1.0, 3.0], _design(variant_set="bracket"), u=0.0)
    assert _combined(rectangular) == pytest.approx(1.1547005, rel=1e-7)
    averaged = _estimate([1.0, 3.0], _design(variant_set="sample"))
    assert _combined(averaged) ** 2 == pytest.approx(2.0, rel=1e-15)
    assert _combined(averaged) == pytest.approx(1.4142136, rel=1e-7)
    beside = _estimate([1.0, 3.0])
    assert _number(beside.model_average_u) == pytest.approx(1.4142136, rel=1e-7)
    assert beside.offset_to_reference == 1.0
    for estimate in (rectangular, averaged, beside):
        assert "few_variants" in _kinds(estimate)

    for values in ([1.0, 3.0, 2.0], [1.0, 3.0, 2.0, 4.0]):
        three = _estimate(values)
        assert _number(three.model_average_u) > 0.0
        assert "few_variants" not in _kinds(three)
        for declared in ("bracket", "sample"):
            estimate = _estimate(values, _design(variant_set=declared))
            assert _combined(estimate) > 0.0
            assert "few_variants" not in _kinds(estimate)

    flat = _estimate([2.0, 2.0, 2.0], _design(variant_set="bracket"))
    uninformative = BudgetNoSigma(reason="spread_zero_uninformative")
    assert flat.model_term.sigma == uninformative
    assert flat.combined is not None
    assert flat.combined.value == uninformative


def test_documents_warning_boundaries_and_small_n() -> None:
    """One hand-written document per mode, every warning at its boundary, every mode by n."""
    _check_documents()
    _check_warning_boundaries()
    _check_small_n()


@pytest.mark.parametrize(
    ("mode", "declared", "rule"),
    [
        ("beside", None, "beside"),
        ("beside", "bracket", "beside"),
        ("beside", "sample", "beside"),
        ("rectangular", "bracket", "rectangular"),
        ("rectangular", "sample", None),
        ("rectangular", None, None),
        ("model_average", "sample", "model_average"),
        ("model_average", None, "model_average"),
        ("model_average", "bracket", None),
    ],
)
def test_a_named_rule_is_used_or_refused_where_it_contradicts_the_declaration(
    mode: BudgetMode, declared: VariantSet | None, rule: BudgetRule | None
) -> None:
    design = _design(variant_set=declared, mode=mode)
    if rule is None:
        with pytest.raises(BudgetError):
            _estimate([1.0, 3.0], design)
    else:
        estimate = _estimate([1.0, 3.0], design)
        assert estimate.rule_fired == rule
        assert ("variant_set_undeclared" in _kinds(estimate)) is (declared is None)


@pytest.mark.parametrize("declared", ["bracket", "sample"])
def test_calibration_joins_the_total_next_to_the_combined_number(declared: VariantSet) -> None:
    """Combined is noise and choice; the total adds the calibration and its correlation."""
    correlation = SourceCorrelation(first="calibration", second="background_choice", r=-0.5)
    budget = quantity_budget(
        _variants([1.0, 3.0, 2.0]),
        QuantitySources(quantity="q", calibration=CALIBRATION, correlations=(correlation,)),
        _design(variant_set=declared),
    )
    choice = _number(_line(budget, "background_choice").sigma)
    noise = _number(_line(budget, "noise").sigma)
    assert _combined(budget.estimate) == pytest.approx(math.hypot(noise, choice), rel=1e-14)
    by_hand = math.sqrt(noise**2 + choice**2 + 16.0 - 2 * 0.5 * 4.0 * choice)
    assert _number(budget.total.sigma) == pytest.approx(by_hand, rel=1e-14)
    assert _line(budget, "background_choice").correlation_assessed is (declared == "sample")
    assert _line(budget, "calibration").correlation_assessed is False


def test_a_declared_independence_of_noise_and_bracket_is_recorded() -> None:
    none = SourceCorrelation(first="background_choice", second="noise", r=0.0)
    budget = quantity_budget(
        _variants([1.0, 3.0]),
        QuantitySources(quantity="q", correlations=(none,)),
        _design(variant_set="bracket"),
    )
    assert budget.estimate.combined is not None
    assert budget.estimate.combined.correlation_assessed is True
    assert budget.total.correlation_assessed is True


def test_correlated_calibration_inputs_enter_with_the_sign_of_their_sensitivity() -> None:
    """An axis E = a + b n read at n = 10 about a correlated offset and slope."""
    inputs = (
        InputQuantity(name="offset", sensitivity=1.0, sigma=0.3),
        InputQuantity(name="slope", sensitivity=10.0, sigma=0.04),
    )
    covariance = np.array([[0.09, -0.8 * 0.3 * 0.04], [-0.8 * 0.3 * 0.04, 0.0016]])
    gradient = np.array([1.0, 10.0])
    declared = (InputCorrelation(first="slope", second="offset", r=-0.8),)
    for correlations, matrix, assessed in (
        (declared, covariance, True),
        ((), np.diag(np.diag(covariance)), False),
    ):
        calibration = Calibration(inputs=inputs, correlations=correlations)
        budget = quantity_budget(
            _variants([5.0]),
            QuantitySources(
                quantity="q",
                calibration=calibration,
                correlations=(SourceCorrelation(first="noise", second="calibration", r=0.0),),
            ),
        )
        line = _line(budget, "calibration")
        assert _number(line.sigma) == pytest.approx(
            math.sqrt(float(gradient @ matrix @ gradient)), rel=1e-12
        )
        assert line.correlation_assessed is budget.total.correlation_assessed is assessed


@pytest.mark.parametrize("reason", ["at_bound", "rank_deficient"])
def test_a_missing_sigma_keeps_its_reason_and_no_total_hides_it(reason: NoSigmaReason) -> None:
    fits = _variants([1.0, 3.0, 2.0])
    fits[0] = fits[0].model_copy(update={"sigma": NoSigma(reason=reason)})
    missing = BudgetNoSigma(reason=reason)
    beside = quantity_budget(fits, PLAIN, _design())
    assert beside.estimate.u_stat.sigma == NoSigma(reason=reason)
    assert beside.estimate.model_average_u == missing
    assert _line(beside, "noise").sigma == beside.total.sigma == missing
    assert "model_spread_material" not in _kinds(beside.estimate)
    for declared in ("bracket", "sample"):
        budget = quantity_budget(fits, PLAIN, _design(variant_set=declared))
        assert budget.estimate.combined is not None
        assert budget.estimate.combined.value == budget.total.sigma == missing
        assert _number(budget.estimate.model_term.sigma) > 0.0


def test_a_zero_contribution_is_no_sigma_and_counts_as_zero() -> None:
    flat = Calibration(inputs=(InputQuantity(name="offset", sensitivity=0.0, sigma=1.0),))
    budget = quantity_budget(_variants([1.0]), QuantitySources(quantity="q", calibration=flat))
    assert _line(budget, "calibration").sigma == BudgetNoSigma(reason="zero_sigma")
    assert _number(budget.total.sigma) == 1.0


def _with(*correlations: SourceCorrelation) -> QuantitySources:
    return QuantitySources(quantity="q", calibration=CALIBRATION, correlations=correlations)


_NOISE_CAL: Final = SourceCorrelation(first="noise", second="calibration", r=0.1)


@pytest.mark.parametrize(
    ("values", "sources", "design", "says"),
    [
        ([], PLAIN, None, "at least one entry"),
        ([1.0, 2.0], PLAIN, _design("z"), "not one of the variants"),
        ([1.0, 2.0], _with(_NOISE_CAL, _NOISE_CAL), _design(), "declared twice"),
        (
            [1.0, 2.0],
            _with(SourceCorrelation(first="noise", second="noise", r=1.0)),
            _design(),
            "one thing twice",
        ),
        (
            [1.0, 2.0],
            _with(SourceCorrelation(first="calibration", second="background_choice", r=0.1)),
            _design(),
            "no source of the total",
        ),
        (
            [1.0, 2.0],
            _with(SourceCorrelation(first="noise", second="background_choice", r=0.1)),
            _design(variant_set="bracket"),
            "no covariance term",
        ),
        (
            [1.0, 2.0],
            _with(
                _NOISE_CAL.model_copy(update={"r": 1.0}),
                SourceCorrelation(first="calibration", second="background_choice", r=1.0),
            ),
            _design(variant_set="bracket"),
            "cannot hold together",
        ),
        ([1.0, 2e150], PLAIN, _design(), "larger than"),
        (
            [1.0, 2.0],
            PLAIN,
            _design(variant_set="bracket").model_copy(update={"weighting": "akaike"}),
            "has no weights",
        ),
        ([1.0, 2.0], PLAIN, AKAIKE, "known sigma"),
    ],
)
def test_a_budget_that_cannot_be_made_is_refused_with_its_cause(
    values: list[float], sources: QuantitySources, design: VariantDesign | None, says: str
) -> None:
    with pytest.raises(BudgetError, match=says):
        quantity_budget(_variants(values), sources, design)


def test_an_excluded_reference_and_repeated_names_are_refused() -> None:
    fits = _variants([1.0, 2.0, 3.0])
    gone = fits[0].model_copy(update={"excluded": True})
    with pytest.raises(BudgetError, match="is not stationary"):
        quantity_budget([gone, *fits[1:]], PLAIN, _design())
    with pytest.raises(BudgetError, match="different names"):
        quantity_budget([fits[0], fits[0]], PLAIN, _design())
    twice = Calibration(inputs=(*CALIBRATION.inputs, *CALIBRATION.inputs))
    with pytest.raises(BudgetError, match="same name"):
        quantity_budget(fits, QuantitySources(quantity="q", calibration=twice), _design())


def test_an_estimate_with_the_fields_of_another_rule_is_refused() -> None:
    document = _estimate([1.0, 3.0, 2.0]).model_dump()
    for field in ("model_average_u", "offset_to_reference"):
        with pytest.raises(ValidationError, match="beside carries"):
            QuantityEstimate.model_validate(document | {field: None})


def test_a_run_gives_one_budget_per_quantity_from_its_background_fits() -> None:
    fitted = fit_background_variants(BACKGROUNDS, _spectrum())
    names = (CENTER, AREA, qualified(LEVEL, "c"))
    budgets = run_budget(
        fitted.variants, [QuantitySources(quantity=name) for name in names[:2]], _design("linear")
    )
    assert [budget.quantity for budget in budgets] == [CENTER, AREA]
    spreads = {spread.name: spread for spread in fitted.spreads}
    for budget in budgets:
        block, spread = budget.estimate.variants, spreads[budget.quantity]
        assert (block.min, block.max, block.mean, block.sd) == (
            spread.min,
            spread.max,
            spread.mean,
            spread.sd,
        )
    with pytest.raises(BudgetError, match="has no value"):
        variant_estimates(fitted.variants, names[2])


@pytest.mark.parametrize(
    ("differs", "refused"),
    [
        ("background", {"model_choice"}),
        ("peak", {"background_choice"}),
        ("both", set()),
        ("edge", set()),
        ("nothing", set()),
    ],
)
def test_a_design_that_names_the_choice_the_fits_did_not_make_is_refused(
    differs: str, refused: set[ChoiceSource]
) -> None:
    """The spread stands under the source that differs between the fitted models.

    | fitted models differ in | ``background_choice`` | ``model_choice`` |
    |---|---|---|
    | the background only | budget | refused |
    | the peaks only | refused | budget |
    | both | budget | budget |
    | an edge only, which is neither peak nor background | budget | budget |
    | nothing | budget | budget |
    """
    start = PEAK.model_copy(update={"sigma": ParameterSpec(value=1.1, min=0.2)})
    level = LEVEL.model_copy(update={"c": ParameterSpec(value=1.2, vary=False)})
    step = ArctanStep(
        id="e",
        amplitude=ParameterSpec(value=0.1),
        center=ParameterSpec(value=7.0, vary=False),
        sigma=ParameterSpec(value=0.5, vary=False),
    )
    second = (
        *((step,) if differs == "edge" else ()),
        start if differs in {"peak", "both"} else PEAK,
        level if differs in {"background", "both"} else LEVEL,
    )
    fits = [
        VariantFit(
            name=name,
            result=fit_spectrum(FitRequest(model=FitModel(components=parts), data=_spectrum())),
        )
        for name, parts in (("a", (PEAK, LEVEL)), ("b", second))
    ]
    choices: tuple[ChoiceSource, ...] = ("background_choice", "model_choice")
    for varies in choices:
        design = VariantDesign(varies=varies, reference_variant="a")
        if varies in refused:
            with pytest.raises(BudgetError, match=f"not a {varies}"):
                run_budget(fits, [QuantitySources(quantity=CENTER)], design)
        else:
            (budget,) = run_budget(fits, [QuantitySources(quantity=CENTER)], design)
            (other,) = (name for name in choices if name != varies)
            assert _line(budget, varies).sigma == budget.estimate.model_term.sigma
            assert _line(budget, other).sigma == BudgetNoSigma(reason="source_not_active")


def test_estimates_from_fits_carry_marks_chi2_and_free_parameters() -> None:
    held = PEAK.model_copy(update={"center": ParameterSpec(value=5.0, vary=False)})
    capped = PEAK.model_copy(update={"sigma": ParameterSpec(value=0.5, min=0.1, max=0.6)})
    models = {"held": (held, LEVEL), "capped": (capped, LEVEL)}
    fits = [
        VariantFit(
            name=name,
            result=fit_spectrum(FitRequest(model=FitModel(components=parts), data=_spectrum())),
        )
        for name, parts in models.items()
    ]
    centre, width, area = (variant_estimates(fits, name) for name in (CENTER, WIDTH, AREA))
    assert [entry.fixed for entry in centre] == [True, False]
    assert centre[0].sigma == NoSigma(reason="fixed")
    assert [entry.at_bound for entry in width] == [False, True]
    assert [entry.at_bound for entry in area] == [False, True]
    assert [entry.fixed for entry in area] == [False, False]
    assert [entry.n_free for entry in centre] == [3, 4]
    assert [entry.chi2 for entry in centre] == [fit.result.stationarity.chi2 for fit in fits]
    assert centre[1].conditional_on == (WIDTH,)


def test_variants_of_different_data_and_estimated_noise_are_told_apart() -> None:
    with_sigma = fit_background_variants(BACKGROUNDS, _spectrum()).variants
    without = fit_background_variants(BACKGROUNDS, _spectrum(with_sigma=False)).variants
    with pytest.raises(BudgetError, match="different data"):
        variant_estimates((with_sigma[0], without[1]), CENTER)
    assert all(entry.chi2 is None for entry in variant_estimates(without, CENTER))
    akaike = AKAIKE.model_copy(
        update={"reference_variant": "linear", "varies": "background_choice"}
    )
    (budget,) = run_budget(with_sigma, [QuantitySources(quantity=CENTER)], akaike)
    assert budget.estimate.model_term.weights[1].weight > 0.99
    with pytest.raises(BudgetError, match="known sigma"):
        run_budget(without, [QuantitySources(quantity=CENTER)], akaike)


def test_a_fit_that_is_not_stationary_is_named_and_not_counted() -> None:
    fits = list(fit_background_variants(BACKGROUNDS, _spectrum()).variants)
    result = fits[0].result
    check = result.stationarity
    failed = check.model_copy(update={"predicted_decrease": 2.0 * check.tau, "passed": False})
    fits[0] = fits[0].model_copy(
        update={"result": result.model_copy(update={"stationarity": failed})}
    )
    (budget,) = run_budget(fits, [QuantitySources(quantity=CENTER)], _design("linear"))
    block = budget.estimate.variants
    assert (block.n_counted, block.n_declared, block.excluded) == (2, 3, ("constant",))


_SMALLEST: Final = 1e-100
_MAGNITUDES = st.floats(_SMALLEST, 1e3)
_VALUES = st.lists(
    st.one_of(st.just(0.0), _MAGNITUDES, _MAGNITUDES.map(lambda size: -size)),
    min_size=2,
    max_size=7,
)
_SCALES = st.sampled_from([2.0**-400, 2.0**-40, 0.5, 4.0, 2.0**40, 2.0**400])


@given(_VALUES, _SCALES)
@example([0.0, _SMALLEST], 2.0**-400)
@example([_SMALLEST, math.nextafter(_SMALLEST, 1.0)], 2.0**-400)
def test_the_rules_follow_the_unit_and_ignore_the_order(values: list[float], scale: float) -> None:
    """The unit scales every result; the order of the variants changes rounding only.

    A value is 0 or at least `_SMALLEST` in size, so the smallest scale leaves it, and the
    distance of two different values, a normal number. Scaling by a power of two is exact there;
    below the normal range it rounds, and no relative tolerance holds for the inputs themselves.
    """
    sigmas = [0.5 + 0.25 * i for i in range(len(values))]
    weights = [1.0 + i for i in range(len(values))]
    scaled = [v * scale for v in values]
    average = model_average(values, sigmas, weights)
    moved = model_average(scaled, [u * scale for u in sigmas], weights)
    assert moved.model_dump() == pytest.approx(
        {name: value * scale for name, value in average.model_dump().items()}, rel=1e-9, abs=0.0
    )
    back = model_average(values[::-1], sigmas[::-1], weights[::-1])
    assert back.u == pytest.approx(average.u, rel=1e-9)
    assert average.u == pytest.approx(math.hypot(average.within, average.between), rel=1e-12)

    term = rectangular_term(values, values[0]).u
    assert rectangular_term(scaled, scaled[0]).u == pytest.approx(term * scale, rel=1e-9, abs=0.0)
    assert rectangular_term(values[::-1], values[0]).u == term

    effects = dict(zip(NAMES, values, strict=False))
    total = propagate(effects, {("a", "b"): 0.25})
    in_unit = propagate(dict(zip(NAMES, scaled, strict=False)), {("a", "b"): 0.25})
    assert in_unit == pytest.approx(total * scale, rel=1e-9, abs=0.0)


@given(
    st.lists(st.tuples(st.floats(0.0, 1e4), st.integers(0, 20)), min_size=1, max_size=7),
    st.floats(0.0, 1e4),
)
def test_akaike_weights_sum_to_one_and_ignore_a_common_chi2(
    fits: list[tuple[float, int]], shift: float
) -> None:
    chi2, k = [c for c, _ in fits], [p for _, p in fits]
    weights = akaike_weights(chi2, k)
    assert math.fsum(weights) == pytest.approx(1.0, rel=1e-12)
    assert akaike_weights([c + shift for c in chi2], k) == pytest.approx(weights, abs=1e-9)
    best = min(range(len(fits)), key=lambda i: chi2[i] + 2 * k[i])
    assert weights[best] == max(weights)
