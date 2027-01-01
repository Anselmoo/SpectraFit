"""Fixtures and oracle of scan-drift and sample-change detection.

The library has no such detector, so no test here judges one. These tests pin the fixtures of
`tests.drift_series` (axis, edge shape, S/N, jitter, k range, change sizes) and the brute-force
change-point oracle, which must place a noiseless step exactly and must prefer a trend over a single
step on a noiseless drift. The scoring rule for a detector is pinned here too: a flag is a kind
other than none, a hit is k_hat in {k - 1, k, k + 1}, and a drift kind on a step series counts as a
miss.
"""

import math
from typing import Literal, assert_never

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.binomial import binomial_band
from tests.drift_series import (
    AMPLITUDE_CHANGE,
    AXIS,
    DRIFT_PER_SCAN,
    EDGE_WIDTH,
    FIRST_K,
    JITTER_SD,
    KINDS,
    LAST_K,
    N_SCANS,
    NOISE_SIGMA,
    SEEDS,
    SHIFT,
    SNR,
    STEP_HEIGHT,
    WHITE_LINE_AREA,
    WHITE_LINE_SIGMA,
    WIDTH_CHANGE,
    ChangeKind,
    best_split,
    clean_scans,
    drift_series,
    null_sse,
    series_truth,
    split_sse,
    trend_sse,
)

from spectrafit.fitting.engine import default_engine
from spectrafit.model.components import ArctanStep, FitModel, GaussianPeak, ParameterSpec
from spectrafit.synthetic.generate import evaluate_truth

type DetectedKind = Literal["none", "step", "drift"]

STEP_RATE_BOUND = 0.93
"""A change counts as found at an observed rate of at least this (n = 500 seeds)."""
FALSE_FLAG_BOUND = 0.07
"""Data without a change pass at an observed false-flag rate of at most this."""

STEP_KINDS: tuple[ChangeKind, ...] = ("edge_shift", "amplitude", "width")


def flagged(kind: DetectedKind) -> bool:
    """Score one detection as a flag.

    Args:
        kind (DetectedKind): The detected kind.

    Returns:
        bool: True for any kind other than none.
    """
    return kind != "none"


def hit(kind: DetectedKind, k_hat: int | None, k: int) -> bool:
    """Score one detection as a hit: the right kind at the right place.

    Args:
        kind (DetectedKind): The detected kind.
        k_hat (int | None): The detected first changed scan.
        k (int): The true first changed scan.

    Returns:
        bool: True for a step kind within one scan of k.
    """
    return kind == "step" and k_hat is not None and abs(k_hat - k) <= 1


def test_the_axis_is_minus_30_to_30_ev_at_0_1_ev() -> None:
    assert AXIS.size == 601
    assert (AXIS[0], AXIS[300], AXIS[-1]) == (-30.0, 0.0, 30.0)
    np.testing.assert_allclose(np.diff(AXIS), 0.1, rtol=1e-9)
    assert not AXIS.flags.writeable


def test_a_clean_scan_is_the_arctan_step_and_gaussian_of_the_model_unit() -> None:
    truth = series_truth("width", 0, jitter_sd=0.0)
    scan = clean_scans(truth)[0]
    sigma = truth.white_line_sigma[0]
    model = FitModel(
        components=(
            ArctanStep(
                id="edge",
                amplitude=ParameterSpec(value=STEP_HEIGHT),
                center=ParameterSpec(value=0.0),
                sigma=ParameterSpec(value=EDGE_WIDTH),
            ),
            GaussianPeak(
                id="white_line",
                amplitude=ParameterSpec(value=WHITE_LINE_AREA / (sigma * math.sqrt(2.0 * math.pi))),
                center=ParameterSpec(value=0.0),
                sigma=ParameterSpec(value=sigma),
            ),
        )
    )
    np.testing.assert_allclose(scan, evaluate_truth(model, AXIS, default_engine()), atol=1e-12)


def test_s_n_is_step_height_over_the_noise_sigma_and_the_noise_has_that_sigma() -> None:
    assert STEP_HEIGHT / NOISE_SIGMA == SNR == 100.0
    scans, truth = drift_series("stationary", 0)
    residual = scans - clean_scans(truth)
    # 12 020 draws: the sample SD lies within 3 % of sigma far beyond 5 SD (SE about 0.65 %).
    assert math.isclose(float(residual.std()), NOISE_SIGMA, rel_tol=0.03)


@pytest.mark.parametrize("kind", KINDS)
def test_k_is_uniform_on_4_to_17_and_every_value_occurs(kind: ChangeKind) -> None:
    ks = [series_truth(kind, seed).change_at for seed in range(SEEDS)]
    if kind in {"stationary", "drift"}:
        assert set(ks) == {None}
        return
    assert set(ks) == set(range(FIRST_K, LAST_K + 1))


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_carries_the_0_02_ev_jitter(kind: ChangeKind) -> None:
    jitter = np.array([series_truth(kind, seed).jitter for seed in range(SEEDS)])
    # 10 000 draws: the SD is within 5 % of 0.02 eV (SE about 0.7 %), the mean within 4 SE of 0.
    assert math.isclose(float(jitter.std()), JITTER_SD, rel_tol=0.05)
    assert abs(float(jitter.mean())) < 4.0 * JITTER_SD / math.sqrt(jitter.size)


@pytest.mark.parametrize("seed", [0, 1, 499])
def test_each_change_kind_changes_exactly_its_parameter_from_scan_k_on(seed: int) -> None:
    for kind in KINDS:
        truth = series_truth(kind, seed, jitter_sd=0.0)
        scan = np.arange(1, N_SCANS + 1)
        after = scan >= (truth.change_at or N_SCANS + 1)
        centre, height = np.array(truth.centre), np.array(truth.height)
        white = np.array(truth.white_line_sigma)
        match kind:
            case "edge_shift":
                np.testing.assert_array_equal(centre, np.where(after, SHIFT, 0.0))
                assert set(height) == {STEP_HEIGHT}
            case "amplitude":
                np.testing.assert_allclose(height, np.where(after, 1.0 + AMPLITUDE_CHANGE, 1.0))
                assert set(centre) == {0.0}
            case "stationary":
                assert set(centre) == {0.0}
                assert set(height) == {STEP_HEIGHT}
            case "drift":
                np.testing.assert_allclose(np.diff(centre), DRIFT_PER_SCAN, rtol=1e-12)
                assert centre[0] == 0.0
            case "width":
                np.testing.assert_allclose(white, np.where(after, 1.1, WHITE_LINE_SIGMA))
                assert set(centre) == {0.0}
                assert set(height) == {STEP_HEIGHT}
            case _:
                assert_never(kind)
        if kind != "width":
            assert set(white) == {0.0}


def test_the_white_line_keeps_its_area_and_centre_when_it_widens() -> None:
    truth = series_truth("width", 2, jitter_sd=0.0)
    k = truth.change_at
    assert k is not None
    edge_only = series_truth("stationary", 2, jitter_sd=0.0)
    lines = clean_scans(truth) - clean_scans(edge_only)
    narrow, wide = lines[k - 2], lines[k - 1]
    assert truth.white_line_sigma[k - 1] == pytest.approx(WHITE_LINE_SIGMA * (1.0 + WIDTH_CHANGE))
    for line in (narrow, wide):
        assert float(np.sum(line) * 0.1) == pytest.approx(WHITE_LINE_AREA, rel=1e-9)
        assert float(np.sum(line * AXIS) / np.sum(line)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.max(wide)) == pytest.approx(float(np.max(narrow)) / (1.0 + WIDTH_CHANGE))


@pytest.mark.parametrize("kind", STEP_KINDS)
def test_the_oracle_places_a_noiseless_step_exactly(kind: ChangeKind) -> None:
    for seed in range(0, SEEDS, 25):
        truth = series_truth(kind, seed, jitter_sd=0.0)
        k_hat, sse = best_split(clean_scans(truth))
        assert k_hat == truth.change_at
        assert sse == pytest.approx(0.0, abs=1e-20)


def test_the_oracle_prefers_a_trend_over_one_step_on_a_noiseless_drift() -> None:
    scans = clean_scans(series_truth("drift", 0, jitter_sd=0.0))
    _, step = best_split(scans)
    assert trend_sse(scans) < 0.05 * step
    assert step < null_sse(scans)


def test_the_oracle_finds_nothing_to_split_on_a_noiseless_stationary_series() -> None:
    scans = clean_scans(series_truth("stationary", 0, jitter_sd=0.0))
    assert null_sse(scans) == pytest.approx(0.0, abs=1e-20)
    assert best_split(scans)[1] == pytest.approx(0.0, abs=1e-20)


@settings(max_examples=50, deadline=None)
@given(
    k=st.integers(2, N_SCANS),
    level=st.floats(-1e3, 1e3),
    jump=st.floats(1e-3, 1e3).flatmap(lambda size: st.sampled_from([size, -size])),
)
def test_the_oracle_is_the_exhaustive_minimum_over_every_split(
    k: int, level: float, jump: float
) -> None:
    scans = np.full((N_SCANS, 5), level)
    scans[k - 1 :] += jump
    k_hat, best = best_split(scans)
    assert k_hat == k
    assert best == min(split_sse(scans, j) for j in range(2, N_SCANS + 1))


@pytest.mark.parametrize(
    ("kind", "k_hat", "k", "expected"),
    [
        ("step", 7, 8, True),
        ("step", 8, 8, True),
        ("step", 9, 8, True),
        ("step", 10, 8, False),
        ("drift", 8, 8, False),
        ("none", None, 8, False),
    ],
)
def test_the_scoring_rule_counts_only_a_step_within_one_scan(
    kind: DetectedKind, k_hat: int | None, k: int, *, expected: bool
) -> None:
    assert hit(kind, k_hat, k) is expected


@pytest.mark.parametrize(("kind", "expected"), [("none", False), ("step", True), ("drift", True)])
def test_a_flag_is_any_kind_but_none(kind: DetectedKind, *, expected: bool) -> None:
    assert flagged(kind) is expected


def test_the_pass_bounds_round_the_one_sided_99_percent_binomial_bounds_to_the_strict_side() -> (
    None
):
    # Exact at n = 500: 463 of 500 (0.926) for a true rate of 0.95, 37 of 500 (0.074) for 0.05.
    lo_95, _ = binomial_band(SEEDS, 0.95, 0.98)
    _, hi_05 = binomial_band(SEEDS, 0.05, 0.98)
    assert lo_95 / SEEDS <= STEP_RATE_BOUND <= lo_95 / SEEDS + 0.005
    assert hi_05 / SEEDS - 0.005 <= FALSE_FLAG_BOUND <= hi_05 / SEEDS
