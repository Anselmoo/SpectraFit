"""Quantification: the calibration line and LOD/LOQ as one limit L = k * sigma / S.

The series is y = a + S * c + eps on 8 levels x 3 replicates with eps ~ N(0, sigma^2), drawn from
``numpy.random.default_rng([20261129, 16, seed])`` for seeds 0..1999. Every number is checked per
seed against an independent oracle: slope and intercept from ``numpy.linalg.lstsq``, s_res with
n - 2 degrees of freedom from the lstsq residual sum, sigma(S) = s_res / sqrt(sum (c - cbar)^2).
The implementation uses centred sums, never lstsq, so the identity is not a tautology.

Coverage of sigma(S): the interval S +- t(0.975, n - 2) sigma(S) is exact for normal
noise, so 2000 seeds give 0.95 with a standard deviation of 0.0049 and the band [0.93, 0.97] lies
4 of them away. The quantile must be Student's: a normal one covers 0.937 at 22 degrees of freedom.

False negatives: L = k * sigma / S takes the sigma of the blank, but a Poisson
sample at the limit is noisier. With a known mean blank of B counts and the decision at L_C, the
rate is about Phi(-z / sqrt(1 + 2 z / sqrt(B))), z = z(0.95). It falls to 0.05 only for large B and
stays at or below 0.08 from B = 79 on, so that bound can be met from about 80 blank counts and not
below. The tests state the level, and hold one level below it to missing the band.
"""

import functools
import inspect
import math
from statistics import NormalDist
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy import stats

from spectrafit.assess.series import quantification
from spectrafit.assess.series.quantification import (
    DEFINITION,
    ICH,
    CalibrationError,
    LimitConstants,
    Preset,
    QuantificationSpec,
    SigmaSource,
    calibration_curve,
    currie,
    detection_limits,
    limit,
    preset_constants,
)
from spectrafit.errors import SpectraFitError

type Vector = npt.NDArray[np.float64]

SEEDS = 2000
LEVELS = np.linspace(0.5, 4.0, 8)
REPLICATES = 3
TRUE_INTERCEPT, TRUE_SLOPE, TRUE_SIGMA = 0.2, 1.5, 0.05
RTOL = 1e-10
Z95 = NormalDist().inv_cdf(0.95)


def _series(seed: int) -> tuple[Vector, Vector]:
    """Draw one seeded calibration series.

    Args:
        seed (int): The seed.

    Returns:
        tuple[Vector, Vector]: Concentrations and responses, 8 levels x 3 replicates.
    """
    rng = np.random.default_rng([20261129, 16, seed])
    c = np.repeat(LEVELS, REPLICATES)
    y = TRUE_INTERCEPT + TRUE_SLOPE * c + rng.normal(0.0, TRUE_SIGMA, c.size)
    return c, y


def _oracle(c: Vector, y: Vector, ddof: int = 2) -> tuple[float, float, float, float]:
    """Fit the line with numpy.linalg.lstsq.

    Args:
        c (Vector): Concentrations.
        y (Vector): Responses.
        ddof (int): Degrees of freedom removed from n for s_res; 2 is correct.

    Returns:
        tuple[float, float, float, float]: Slope, intercept, sigma(S) and s_res.
    """
    design = np.column_stack([c, np.ones_like(c)])
    (slope, intercept), ssr, _, _ = np.linalg.lstsq(design, y, rcond=None)
    s_res = math.sqrt(float(ssr[0]) / (c.size - ddof))
    sxx = float(np.sum((c - c.mean()) ** 2))
    return float(slope), float(intercept), s_res / math.sqrt(sxx), s_res


@functools.cache
def _all_seeds() -> tuple[tuple[float, ...], ...]:
    """Run every seed once.

    Returns:
        tuple[tuple[float, ...], ...]: Per seed the four reported numbers, the four oracle
            numbers, LOD and LOQ.
    """
    rows: list[tuple[float, ...]] = []
    for seed in range(SEEDS):
        c, y = _series(seed)
        reported = calibration_curve(c, y)
        lod, loq, critical = detection_limits(c, y)
        assert critical is None
        rows.append((*reported, *_oracle(c, y), lod, loq))
    return tuple(rows)


def test_slope_intercept_and_sigma_of_slope_equal_the_lstsq_oracle_per_seed() -> None:
    rows = np.array(_all_seeds())
    np.testing.assert_allclose(rows[:, 0], rows[:, 4], rtol=RTOL)
    np.testing.assert_allclose(rows[:, 1], rows[:, 5], rtol=RTOL)
    np.testing.assert_allclose(rows[:, 2], rows[:, 6], rtol=RTOL)
    np.testing.assert_allclose(rows[:, 3], rows[:, 7], rtol=RTOL)


def test_the_reported_sigma_of_the_slope_covers_the_true_slope_at_95_percent() -> None:
    rows = np.array(_all_seeds())
    slope, sigma = rows[:, 0], rows[:, 2]
    quantile = stats.t.ppf(0.975, LEVELS.size * REPLICATES - 2)
    covered = np.abs(slope - TRUE_SLOPE) <= quantile * sigma
    assert covered.size == SEEDS
    assert 0.93 <= covered.mean() <= 0.97


BLANKS = 100_000
"""Synthetic blanks, and as many samples, per level of the Poisson test (10 000 at least)."""


def _poisson_error_rates(blank_counts: float) -> tuple[float, float]:
    """Count wrong decisions on Poisson blanks and on samples at the reported detection limit.

    Args:
        blank_counts (float): Mean counts of a blank, known, as from a long background run.

    Returns:
        tuple[float, float]: The false-positive rate of the blanks and the false-negative rate of
            the samples; a sample is detected if its concentration exceeds the critical level.
    """
    counts_per_unit = 50.0
    levels = np.repeat(LEVELS, REPLICATES)
    detection, _, critical = detection_limits(
        levels,
        blank_counts + counts_per_unit * levels,
        preset="currie",
        sigma_source="noise_model",
        noise_sigma=math.sqrt(blank_counts),
    )
    assert critical is not None
    rng = np.random.default_rng([20261222, 16, int(blank_counts)])
    blanks = rng.poisson(blank_counts, BLANKS)
    samples = rng.poisson(blank_counts + counts_per_unit * detection, BLANKS)
    threshold = blank_counts + counts_per_unit * critical
    return float(np.mean(blanks > threshold)), float(np.mean(samples <= threshold))


@pytest.mark.parametrize("blank_counts", [100.0, 400.0, 2500.0])
def test_poisson_samples_at_the_detection_limit_are_missed_in_3_to_8_percent(
    blank_counts: float,
) -> None:
    false_positive, false_negative = _poisson_error_rates(blank_counts)
    assert 0.03 <= false_negative <= 0.08
    assert 0.03 <= false_positive <= 0.08
    reach = 2.0 * Z95 * math.sqrt(blank_counts)
    exact = stats.poisson.cdf(math.floor(blank_counts + reach / 2.0), blank_counts + reach)
    assert false_negative == pytest.approx(exact, abs=5.0 * math.sqrt(0.08 / BLANKS))


def test_below_about_80_blank_counts_the_false_negative_rate_leaves_the_band() -> None:
    assert _poisson_error_rates(16.0)[1] > 0.08
    root = Z95 / NormalDist().inv_cdf(0.92)
    assert (2.0 * Z95 / (root**2 - 1.0)) ** 2 == pytest.approx(78.7, abs=0.5)


def test_ich_lod_and_loq_equal_the_oracle_with_n_minus_2_dof_per_seed() -> None:
    rows = np.array(_all_seeds())
    slope, s_res = rows[:, 4], rows[:, 7]
    np.testing.assert_allclose(rows[:, 8], 3.3 * s_res / slope, rtol=RTOL)
    np.testing.assert_allclose(rows[:, 9], 10.0 * s_res / slope, rtol=RTOL)


def test_a_ddof_n_minus_1_mutant_fails_the_identity() -> None:
    c, y = _series(0)
    lod, _, _ = detection_limits(c, y)
    slope, _, _, mutant_s_res = _oracle(c, y, ddof=1)
    assert not math.isclose(lod, 3.3 * mutant_s_res / slope, rel_tol=RTOL)


def test_a_factor_2_z95_mutant_of_the_ich_preset_fails_the_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutant = LimitConstants.model_validate(ICH.model_dump() | {"k_detection": 2.0 * Z95})
    monkeypatch.setattr(quantification, "ICH", mutant)
    c, y = _series(0)
    lod, _, _ = detection_limits(c, y)
    slope, _, _, s_res = _oracle(c, y)
    assert not math.isclose(lod, 3.3 * s_res / slope, rel_tol=RTOL)


def test_ich_names_the_definition_its_exact_constants_and_implied_alpha_beta() -> None:
    assert preset_constants("ich") is ICH
    assert ICH.preset == "ich"
    assert ICH.definition == DEFINITION == "L = k * sigma / S"
    assert ICH.k_detection == 3.3
    assert ICH.k_quantification == 10.0
    assert (ICH.alpha, ICH.beta, ICH.error_rates) == (0.05, 0.05, "implied")
    assert ICH.k_critical is None


def test_currie_k_detection_is_twice_z95_and_names_alpha_and_beta() -> None:
    constants = preset_constants("currie")
    assert math.isclose(constants.k_detection, 2.0 * Z95, rel_tol=1e-12)
    assert math.isclose(constants.k_critical or math.nan, Z95, rel_tol=1e-12)
    assert constants.k_quantification == 10.0
    assert (constants.alpha, constants.beta, constants.error_rates) == (0.05, 0.05, "explicit")
    assert constants.definition == DEFINITION


def test_currie_with_unequal_alpha_and_beta_adds_the_two_quantiles() -> None:
    constants = currie(alpha=0.01, beta=0.10)
    normal = NormalDist()
    assert math.isclose(constants.k_critical or math.nan, normal.inv_cdf(0.99), rel_tol=1e-12)
    assert math.isclose(
        constants.k_detection, normal.inv_cdf(0.99) + normal.inv_cdf(0.90), rel_tol=1e-12
    )


def test_both_presets_go_through_the_one_limit_function(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[float, float, float]] = []

    def spy(k: float, sigma: float, slope: float) -> float:
        calls.append((k, sigma, slope))
        return limit(k, sigma, slope)

    monkeypatch.setattr(quantification, "limit", spy)
    c, y = _series(3)
    slope, _, _, s_res = _oracle(c, y)
    ich = detection_limits(c, y, preset="ich")
    ks_ich = [k for k, _, _ in calls]
    calls.clear()
    lod, loq, critical = detection_limits(c, y, preset="currie")
    ks_currie = [k for k, _, _ in calls]
    assert ks_ich == [3.3, 10.0]
    assert ks_currie == pytest.approx([2.0 * Z95, 10.0, Z95], rel=1e-12)
    assert all(math.isclose(s, s_res, rel_tol=RTOL) for _, s, _ in calls)
    assert all(math.isclose(b, slope, rel_tol=RTOL) for _, _, b in calls)
    assert ich[2] is None
    assert critical is not None
    assert math.isclose(lod, 2.0 * Z95 * s_res / slope, rel_tol=RTOL)
    assert math.isclose(loq, 10.0 * s_res / slope, rel_tol=RTOL)
    assert math.isclose(critical, Z95 * s_res / slope, rel_tol=RTOL)


def test_the_noise_model_sigma_replaces_the_residual_sd() -> None:
    c, y = _series(5)
    slope, _, _, _ = _oracle(c, y)
    lod, loq, critical = detection_limits(
        c, y, preset="currie", sigma_source="noise_model", noise_sigma=0.04
    )
    assert math.isclose(lod, 2.0 * Z95 * 0.04 / slope, rel_tol=RTOL)
    assert math.isclose(loq, 10.0 * 0.04 / slope, rel_tol=RTOL)
    assert math.isclose(critical or math.nan, Z95 * 0.04 / slope, rel_tol=RTOL)


@settings(max_examples=60, deadline=None)
@given(
    k=st.floats(0.1, 100.0),
    sigma=st.floats(1e-6, 1e6),
    slope=st.floats(1e-6, 1e6),
    scale=st.floats(1e-3, 1e3),
)
def test_limit_is_linear_in_sigma_and_inverse_in_slope(
    k: float, sigma: float, slope: float, scale: float
) -> None:
    base = limit(k, sigma, slope)
    assert math.isclose(base, k * sigma / slope, rel_tol=1e-15)
    assert math.isclose(limit(k, scale * sigma, scale * slope), base, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("k", "sigma", "slope", "match"),
    [
        (3.3, 0.1, 0.0, "slope"),
        (3.3, 0.1, -1.0, "slope"),
        (3.3, 0.1, math.nan, "slope"),
        (3.3, 0.1, math.inf, "slope"),
        (3.3, 0.0, 1.0, "sigma"),
        (3.3, math.inf, 1.0, "sigma"),
        (0.0, 0.1, 1.0, "multiplier"),
        (math.nan, 0.1, 1.0, "multiplier"),
        (math.inf, 0.1, 1.0, "multiplier"),
    ],
)
def test_limit_refuses_a_degenerate_input(k: float, sigma: float, slope: float, match: str) -> None:
    with pytest.raises(CalibrationError, match=match) as caught:
        limit(k, sigma, slope)
    assert isinstance(caught.value, SpectraFitError)
    assert "Next step:" in str(caught.value)


def test_a_falling_line_is_refused_with_a_next_step() -> None:
    c, y = _series(0)
    with pytest.raises(CalibrationError, match=r"slope .*Next step:"):
        detection_limits(c, -y)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_fewer_than_three_points_are_refused(n: int) -> None:
    c, y = _series(0)
    with pytest.raises(CalibrationError, match=r"at least 3 .*Next step:"):
        calibration_curve(c[:n], y[:n])


def test_three_points_are_the_fewest_accepted_with_one_degree_of_freedom() -> None:
    c, y = _series(0)
    c, y = c[::8], y[::8]
    assert c.size == 3
    np.testing.assert_allclose(calibration_curve(c, y), _oracle(c, y), rtol=RTOL)
    slope, _, _, s_res = _oracle(c, y)
    lod, loq, _ = detection_limits(c, y)
    np.testing.assert_allclose((lod, loq), (3.3 * s_res / slope, 10.0 * s_res / slope), rtol=RTOL)


@pytest.mark.parametrize(("preset", "source"), [("usp", "blank_sd")])
def test_an_unknown_preset_or_sigma_source_from_an_untyped_caller_fails_loud(
    preset: str, source: str
) -> None:
    c, y = _series(0)
    with pytest.raises(AssertionError):
        preset_constants(cast("Preset", preset))
    with pytest.raises(AssertionError):
        detection_limits(c, y, sigma_source=cast("SigmaSource", source))


@pytest.mark.parametrize("level", [0.0, 1e-300, 2.5, 1e12])
def test_zero_spread_of_the_concentrations_is_refused_at_any_scale(level: float) -> None:
    c = np.full(6, level)
    c[1] = np.nextafter(level, math.inf)
    y = np.arange(6.0)
    with pytest.raises(CalibrationError, match=r"no spread.*Next step:"):
        calibration_curve(c, y)


def test_a_small_but_real_spread_at_a_large_offset_is_accepted() -> None:
    c = 1e6 + np.repeat(LEVELS, REPLICATES)
    _, y = _series(1)
    slope, _, _, _ = calibration_curve(c, y)
    assert math.isclose(slope, _oracle(c, y)[0], rel_tol=1e-8)


def test_an_exact_line_has_no_residual_sd_to_build_a_limit_on() -> None:
    c = np.repeat(LEVELS, REPLICATES)
    y = 1.0 + 2.0 * c
    with pytest.raises(CalibrationError, match=r"residual .*Next step:"):
        detection_limits(c, y)


@pytest.mark.parametrize(
    ("c", "y", "match"),
    [
        (np.arange(4.0), np.arange(5.0), "same length"),
        (np.ones((2, 3)), np.ones((2, 3)), "one-dimensional"),
        (np.array([0.0, 1.0, math.nan]), np.arange(3.0), "finite"),
        (np.arange(3.0), np.array([0.0, math.inf, 1.0]), "finite"),
    ],
)
def test_malformed_arrays_are_refused(c: Vector, y: Vector, match: str) -> None:
    with pytest.raises(CalibrationError, match=match):
        calibration_curve(c, y)


def test_the_sigma_source_and_the_noise_sigma_must_agree() -> None:
    c, y = _series(0)
    with pytest.raises(CalibrationError, match=r"noise_sigma .*Next step:"):
        detection_limits(c, y, sigma_source="noise_model")
    with pytest.raises(CalibrationError, match=r"noise_sigma .*Next step:"):
        detection_limits(c, y, noise_sigma=0.05)


@pytest.mark.parametrize(("alpha", "beta"), [(0.0, 0.05), (0.05, 0.5), (math.nan, 0.05)])
def test_currie_refuses_error_rates_outside_the_open_interval_to_one_half(
    alpha: float, beta: float
) -> None:
    with pytest.raises(ValidationError):
        currie(alpha=alpha, beta=beta)


def test_limit_constants_are_frozen_and_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        LimitConstants.model_validate(ICH.model_dump() | {"unit": "ppm"})
    with pytest.raises(ValidationError, match="frozen"):
        ICH.k_detection = 3.0


_C = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
_Y = np.array([0.1, 10.0, 19.9, 30.2, 39.8])
_MASK_MIDDLE = [False, False, True, False, False]
_MASKED_Y = np.ma.MaskedArray([0.1, 10.0, 99.0, 30.2, 39.8], mask=_MASK_MIDDLE)


@pytest.mark.parametrize(
    ("c", "y"),
    [
        (_C, _MASKED_Y),
        (np.ma.MaskedArray(_C, mask=[False, False, True, False, False]), _Y),
        (_C, np.ma.MaskedArray(_Y)),
        (_C, [0.1, 10.0, np.ma.masked, 30.2, 39.8]),
        ([0.0, 1.0, np.ma.MaskedArray([2.0]), 3.0, 4.0], _Y),
    ],
    ids=["response", "concentration", "nothing masked yet", "response entry", "level entry"],
)
def test_a_masked_array_is_refused_by_the_curve_and_the_limits(c: object, y: object) -> None:
    """Read as plain data, the masked 99 would enter the fit instead of being cut."""
    with pytest.raises(CalibrationError, match="masked"):
        calibration_curve(cast("Vector", c), cast("Vector", y))
    with pytest.raises(CalibrationError, match="masked"):
        detection_limits(cast("Vector", c), cast("Vector", y))


def test_the_cut_series_gives_the_hand_worked_line_beside_the_masked_refusal() -> None:
    keep = ~np.ma.getmaskarray(_MASKED_Y)
    slope, intercept, _, _ = calibration_curve(_C[keep], np.ma.getdata(_MASKED_Y)[keep])
    assert slope == pytest.approx(np.polyfit(_C[keep], _Y[keep], 1)[0], rel=1e-12)
    assert intercept == pytest.approx(np.polyfit(_C[keep], _Y[keep], 1)[1], rel=1e-9, abs=1e-12)


def test_the_quantification_spec_has_a_closed_json_schema() -> None:
    schema = QuantificationSpec.model_json_schema()
    assert set(schema["properties"]) == {
        "preset",
        "alpha",
        "beta",
        "sigma_source",
        "noise_sigma",
    }
    assert schema["additionalProperties"] is False
    assert "required" not in schema  # the default spec is the ich output
    assert QuantificationSpec().constants() is ICH


@pytest.mark.parametrize(
    ("preset", "alpha", "beta", "accepted"),
    [
        ("ich", None, None, True),
        ("ich", 0.05, None, False),
        ("ich", None, 0.05, False),
        ("ich", 0.05, 0.05, False),
        ("currie", None, None, False),
        ("currie", 0.05, None, False),
        ("currie", None, 0.05, False),
        ("currie", 0.05, 0.05, True),
    ],
)
def test_the_spec_takes_both_error_rates_exactly_for_currie(
    preset: Preset, alpha: float | None, beta: float | None, *, accepted: bool
) -> None:
    if accepted:
        spec = QuantificationSpec(preset=preset, alpha=alpha, beta=beta)
        assert spec.constants() == preset_constants(preset)
        return
    with pytest.raises(ValidationError, match="currie needs both alpha and beta"):
        QuantificationSpec(preset=preset, alpha=alpha, beta=beta)


@pytest.mark.parametrize(
    ("source", "noise_sigma", "accepted"),
    [
        ("residual_sd", None, True),
        ("residual_sd", 0.04, False),
        ("noise_model", None, False),
        ("noise_model", 0.04, True),
    ],
)
def test_the_spec_takes_a_noise_sigma_exactly_for_the_noise_model(
    source: SigmaSource, noise_sigma: float | None, *, accepted: bool
) -> None:
    if accepted:
        spec = QuantificationSpec(sigma_source=source, noise_sigma=noise_sigma)
        assert (spec.sigma_source, spec.noise_sigma) == (source, noise_sigma)
        return
    with pytest.raises(ValidationError, match="exactly when sigma_source is noise_model"):
        QuantificationSpec(sigma_source=source, noise_sigma=noise_sigma)


@pytest.mark.parametrize("bad", [0.0, -5e-324, -1.0, math.nan, math.inf])
def test_the_spec_refuses_a_noise_sigma_that_is_not_positive_and_finite(bad: float) -> None:
    with pytest.raises(ValidationError, match="noise_sigma"):
        QuantificationSpec(sigma_source="noise_model", noise_sigma=bad)
    assert QuantificationSpec(sigma_source="noise_model", noise_sigma=5e-324).noise_sigma == 5e-324


@pytest.mark.parametrize("bad", [0.0, 0.5, math.nan])
@pytest.mark.parametrize("rate", ["alpha", "beta"])
def test_the_spec_refuses_an_error_rate_outside_the_open_interval(rate: str, bad: float) -> None:
    given_rates = {"preset": "currie", "alpha": 0.05, "beta": 0.05, rate: bad}
    with pytest.raises(ValidationError, match=rate):
        QuantificationSpec.model_validate(given_rates)


_RATES = st.floats(1e-6, 0.499)
_CURRIE_SPECS = st.builds(QuantificationSpec, preset=st.just("currie"), alpha=_RATES, beta=_RATES)
_NOISE_SPECS = st.builds(
    QuantificationSpec,
    sigma_source=st.just("noise_model"),
    noise_sigma=st.floats(1e-300, 1e300),
)


@given(spec=_CURRIE_SPECS | _NOISE_SPECS)
def test_a_spec_survives_the_json_round_trip_with_its_constants(spec: QuantificationSpec) -> None:
    again = QuantificationSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert again.constants() == spec.constants()


def test_the_constants_of_a_currie_spec_keep_alpha_and_beta_apart() -> None:
    spec = QuantificationSpec(preset="currie", alpha=0.01, beta=0.10)
    assert spec.constants() == currie(alpha=0.01, beta=0.10)
    assert spec.constants() != currie(alpha=0.10, beta=0.01)


@pytest.mark.structural
def test_the_spec_holds_every_choice_of_detection_limits() -> None:
    choices = {
        name
        for name, parameter in inspect.signature(detection_limits).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert choices == set(QuantificationSpec.model_fields) - {"alpha", "beta"}
