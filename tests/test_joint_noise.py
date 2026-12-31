r"""The two noise models of a joint fit without a sigma.

Bounds, worked out before the code:

- *One scale per spectrum.* The scale of spectrum :math:`i` comes from its :math:`\nu_i` spare
  points, but the intervals take Student's t with the degrees of freedom of the whole fit. A
  parameter of that spectrum alone is then covered with the probability that a t variable with
  :math:`\nu_i` stays inside that quantile. The acceptance bands ([0.64, 0.73] and [0.93, 0.97])
  hold from about 6 spare points at 68 % and from about 14 at 95 %; below that these intervals miss
  them. A *shared* parameter is a mean weighted by the estimated scales, and its variance leaves the
  error of the weights out: too small by about :math:`1 + 2/\nu` for two equal spectra (Meier 1953).
  That is 1.22 at 9 spare points, so 0.63 where 0.68 is promised, and 1.11 at 18.
- *One scale for all.* With the noise ratio :math:`r` of two spectra of equal length the scale is
  :math:`q = \sqrt{(1 + r^2)/2}` times the noise of the quiet one. Its own parameters are covered
  with :math:`\operatorname{erf}(q/\sqrt 2)` and those of the noisy one with
  :math:`\operatorname{erf}(q/(r\sqrt 2))`: 0.80 and 0.60 at 1.5, 0.89 and 0.57 at 2, 0.97 and 0.54
  at 3, where only the height is free. A shared width takes a part of that away.
- *The warning.* The limit comes from Fisher's F. Its power at 38 spare points per spectrum is 0.46,
  0.95 and 1.00 at the ratios 1.5, 2 and 3, and 0.96 at 1.5 with 119.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError
from scipy.stats import f as fisher
from tests.binomial import binomial_band

from spectrafit.fitting import joint as joint_module
from spectrafit.fitting.joint import fit_joint, name_in_spectrum
from spectrafit.fitting.joint_step import Joint
from spectrafit.fitting.types import (
    JOINT_NOISE_DEFAULT,
    FitData,
    FitError,
    FitWarning,
    JointFitResult,
    JointInput,
    JointNoise,
    JointOutcome,
    JointProblem,
    JointRequest,
    UnequalNoiseWarning,
)
from spectrafit.fitting.unequal_noise import UNEQUAL_NOISE_ALPHA, unequal_noise_warning
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    PseudoVoigtPeak,
    qualified,
)
from spectrafit.modules.stacked import StackedRequest
from spectrafit.project.uncertainty import Sigma, as_interval_estimate, variance_ratio_tail

type Array = np.ndarray

RATIOS: Final = (1.0, 1.5, 2.0, 3.0)
LEVELS: Final = (0.682689, 0.95)
BANDS: Final = {LEVELS[0]: (0.64, 0.73), LEVELS[1]: (0.93, 0.97)}
FEW_POINTS: Final = (121, 7)
"""A pair whose second spectrum always has fewer than the 10 spare points core asks for."""
N_FEW: Final = 50
NOISE: Final = 0.02
HEIGHTS: Final = (1.0, 0.7)
CENTER: Final = 0.4
WIDTH: Final = 0.8
PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=0.8),
    center=ParameterSpec(value=0.45),
    sigma=ParameterSpec(value=0.7, min=0.05),
)
MODEL: Final = FitModel(components=(PEAK,))
SHARED: Final = (qualified(PEAK, "center"), qualified(PEAK, "sigma"))
TRUTH: Final = {
    **{name_in_spectrum(PEAK, "amplitude", i): h for i, h in enumerate(HEIGHTS)},
    SHARED[0]: CENTER,
    SHARED[1]: WIDTH,
}


def _pair(
    seed: int, ratio: float, *, points: tuple[int, int] = (121, 121), noise: float = NOISE
) -> tuple[JointInput, ...]:
    """Simulate two spectra with one position and width; the second is ``ratio`` times as noisy.

    Returns:
        tuple[JointInput, ...]: The spectra, without a sigma.
    """
    rng = np.random.default_rng([seed, round(10 * ratio)])
    made: list[JointInput] = []
    for place, (count, height) in enumerate(zip(points, HEIGHTS, strict=True)):
        x = np.linspace(-3.0, 4.0, count)
        size = noise * (ratio if place else 1.0)
        y = height * np.exp(-0.5 * ((x - CENTER) / WIDTH) ** 2) + size * rng.standard_normal(count)
        data = FitData(x=tuple(x.tolist()), y=tuple(y.tolist()), axis_unit="eV", value_unit="1")
        made.append(JointInput(signal=f"sha256:{place + 1:064x}", data=data))
    return tuple(made)


def _fit(spectra: tuple[JointInput, ...], noise_model: JointNoise) -> JointFitResult:
    return fit_joint(
        JointRequest(spectra=spectra, model=MODEL, shared=SHARED, noise_model=noise_model)
    )


def _unequal(result: JointFitResult) -> list[UnequalNoiseWarning]:
    return [w for w in result.warnings if isinstance(w, UnequalNoiseWarning)]


def _hits(noise_model: JointNoise, ratio: float, count: int) -> dict[tuple[str, float], int]:
    """Count how often the intervals of the pair hold the truth.

    Returns:
        dict[tuple[str, float], int]: The hits by parameter and level.
    """
    hits = dict.fromkeys(itertools.product(TRUTH, LEVELS), 0)
    for seed in range(count):
        found = _fit(_pair(seed, ratio), noise_model).uncertainty
        for level in LEVELS:
            for row in as_interval_estimate(found, level).parameters:
                assert row.lower is not None
                assert row.upper is not None
                hits[row.name, level] += row.lower <= TRUTH[row.name] <= row.upper
    return hits


def _expected(noise_model: JointNoise, ratio: float) -> dict[tuple[str, float], float]:
    r"""Work out the coverage from the closed form, in NumPy alone.

    With the weights :math:`w_i` used and the true variances :math:`\sigma_i^2` the estimate has
    the variance :math:`H^{-1} (\sum_i w_i^2 \sigma_i^2 J_i^T J_i) H^{-1}` with
    :math:`H = \sum_i w_i J_i^T J_i`, while the error bar takes :math:`s^2 H^{-1}`.

    Returns:
        dict[tuple[str, float], float]: The probability that an interval holds the truth.
    """
    x = np.linspace(-3.0, 4.0, 121)
    u = (x - CENTER) / WIDTH
    shape = np.exp(-0.5 * u**2)
    normal, spread = np.zeros((4, 4)), np.zeros((4, 4))
    variances = [NOISE**2, (ratio * NOISE) ** 2]
    pooled = sum(variances) / 2.0
    for place, (height, variance) in enumerate(zip(HEIGHTS, variances, strict=True)):
        block = np.zeros((x.size, 4))
        block[:, place] = shape
        block[:, 2] = height * shape * u / WIDTH
        block[:, 3] = height * shape * u**2 / WIDTH
        weight = 1.0 / (variance if noise_model == "scale_per_spectrum" else pooled)
        normal += weight * block.T @ block
        spread += weight**2 * variance * block.T @ block
    claimed = np.linalg.inv(normal)
    true = claimed @ spread @ claimed
    ratios = np.sqrt(np.diag(claimed) / np.diag(true))
    quantile = {LEVELS[0]: 1.0, LEVELS[1]: 1.959964}
    return {
        (name, level): math.erf(quantile[level] * float(size) / math.sqrt(2.0))
        for name, size in zip(TRUTH, ratios, strict=True)
        for level in LEVELS
    }


def test_every_door_without_a_choice_takes_one_scale_per_spectrum() -> None:
    owners = (JointRequest, JointProblem, Joint, StackedRequest)
    assert JOINT_NOISE_DEFAULT == "scale_per_spectrum"
    assert {owner.model_fields["noise_model"].default for owner in owners} == {JOINT_NOISE_DEFAULT}


@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
def test_the_model_used_stands_in_the_result_and_in_every_record(noise_model: JointNoise) -> None:
    """A record names the model also where the caller did not, so a new default cannot change it."""
    result = _fit(_pair(0, 1.0), noise_model)
    assert result.noise_model == noise_model
    ids = tuple(spectrum.signal for spectrum in result.request.spectra)
    unnamed = Joint(sources=ids, model=MODEL)
    assert unnamed.recorded_parameters()["noise_model"] == JOINT_NOISE_DEFAULT
    named = Joint(sources=ids, model=MODEL, noise_model=noise_model)
    record = named.recorded_parameters()
    assert record["noise_model"] == noise_model
    again = Joint.model_validate(record).as_recorded(record)
    assert again is not None
    assert again.noise_model == noise_model


@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_the_coverage_is_the_one_the_closed_form_gives(
    noise_model: JointNoise, ratio: float
) -> None:
    """60 seeds against the exact 99.99 % band, eight numbers in each of eight cells."""
    expected = _expected(noise_model, ratio)
    for key, count in _hits(noise_model, ratio, 60).items():
        low, high = binomial_band(60, round(expected[key], 4), 0.9999)
        assert low <= count <= high, (key, count, expected[key])


@pytest.mark.nightly
@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
@pytest.mark.parametrize("ratio", RATIOS)
def test_the_coverage_over_2400_seeds(noise_model: JointNoise, ratio: float) -> None:
    """Within 0.035 of the closed form; one scale per spectrum is inside the acceptance bands.

    One scale for all leaves the band of 68 % for both heights from a noise ratio of 1.5 on.
    """
    expected = _expected(noise_model, ratio)
    found = {key: count / 2400 for key, count in _hits(noise_model, ratio, 2400).items()}
    for (name, level), rate in found.items():
        assert rate == pytest.approx(expected[name, level], abs=0.035), (name, level)
        low, high = BANDS[level]
        inside = low <= rate <= high
        if noise_model == "scale_per_spectrum" or ratio == RATIOS[0]:
            assert inside, (name, level, rate)
        elif name not in SHARED and level == LEVELS[0]:
            assert not inside, (name, level, rate)


def test_one_scale_per_spectrum_keeps_every_error_the_other_model_gives() -> None:
    """The robust error, the height of a pseudo-Voigt peak and the origin of a sigma."""
    peak = PseudoVoigtPeak(
        id="p",
        amplitude=PEAK.amplitude,
        center=PEAK.center,
        sigma=PEAK.sigma,
        fraction=ParameterSpec(value=0.1, vary=False),
    )
    model = FitModel(components=(peak,))
    spectra = _pair(3, 1.0)
    one, each = (
        fit_joint(JointRequest(spectra=spectra, model=model, noise_model=noise))
        for noise in ("common_scale", "scale_per_spectrum")
    )
    assert each.sigmas.factor == one.sigmas.factor == 1.0
    for a, b in zip(one.sigmas.parameters, each.sigmas.parameters, strict=True):
        if a.name.endswith("fraction"):
            continue
        assert isinstance(a.sigma, Sigma)
        assert isinstance(b.sigma, Sigma)
        assert a.sigma.method == b.sigma.method
        assert a.robust is not None
        assert b.robust is not None
        assert a.robust.value == pytest.approx(b.robust.value, rel=1e-3)
    assert [q.name for q in each.derived if isinstance(q.sigma, Sigma)] == [
        q.name for q in one.derived if isinstance(q.sigma, Sigma)
    ]
    assert any(isinstance(q.sigma, Sigma) for q in each.derived)


@pytest.mark.parametrize(
    ("points", "noise", "reason"),
    [
        (
            (121, 4),
            NOISE,
            "s1 (content id 000000000000): its noise scale cannot be estimated, the fit leaves",
        ),
        (
            (121, 121),
            0.0,
            "s0 (content id 000000000000): its noise scale cannot be estimated, the fit reproduces",
        ),
    ],
)
def test_a_spectrum_without_a_noise_scale_is_refused_with_the_way_out(
    points: tuple[int, int], noise: float, reason: str
) -> None:
    level = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    request = JointRequest(
        spectra=_pair(1, 1.0, points=points, noise=noise),
        model=FitModel(components=(PEAK, level)),
        shared=() if points[1] == 4 else SHARED,
    )
    with pytest.raises(FitError) as caught:
        fit_joint(request)
    assert reason in str(caught.value)
    assert 'noise_model="common_scale"' in str(caught.value)
    named = fit_joint(request.model_copy(update={"noise_model": "common_scale"}))
    assert named.noise_model == "common_scale"
    assert _unequal(named) == []


def test_few_spare_points_are_said_with_one_scale_per_spectrum() -> None:
    result = _fit(_pair(2, 1.0, points=FEW_POINTS), "scale_per_spectrum")
    assert result.spectra[1].spare_points < 10.0
    assert "noise_scale_uncertain" in {w.kind for w in result.warnings}


def _few_point_fits() -> tuple[int, int, int]:
    """Fit `N_FEW` seeds of the pair `FEW_POINTS` with one scale per spectrum.

    Returns:
        tuple[int, int, int]: The fits refused, the fits judged, and the judged ones whose user is
            shown ``noise_scale_uncertain``.
    """
    refused = judged = warned = 0
    for seed in range(N_FEW):
        try:
            result = _fit(_pair(seed, 1.0, points=FEW_POINTS), "scale_per_spectrum")
        except FitError:
            refused += 1
            continue
        assert result.spectra[1].spare_points < 10.0
        judged += 1
        warned += "noise_scale_uncertain" in {w.kind for w in result.shown_warnings}
    return refused, judged, warned


def test_every_fit_with_few_spare_points_warns_and_a_silenced_warning_is_noticed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case that must warn ``noise_scale_uncertain``; `spectrafit.synthetic.gate` has none.

    The second spectrum has 7 points, so it never has 10 spare ones and every fit that is not
    refused must warn: the rate is 1, not an estimate. The planted fault takes the warning out of
    the engine's outcome; the same count is then 0.
    """
    refused, judged, warned = _few_point_fits()
    assert judged >= 45, f"{refused} of {N_FEW} fits refused"
    assert warned == judged
    solved = joint_module._solved  # noqa: SLF001  # the one place the joint fit reads the engine

    def silenced(problem: JointProblem, signals: Sequence[str]) -> JointOutcome:
        found = solved(problem, signals)
        kept = tuple(w for w in found.outcome.warnings if w.kind != "noise_scale_uncertain")
        outcome = found.outcome.model_copy(update={"warnings": kept})
        return found.model_copy(update={"outcome": outcome})

    monkeypatch.setattr(joint_module, "_solved", silenced)
    assert _few_point_fits() == (refused, judged, 0)


@given(
    ratio=st.floats(1e-3, 1e3),
    upper=st.floats(1.0, 5e3),
    lower=st.floats(1.0, 5e3),
)
@settings(max_examples=200, deadline=None)
def test_the_tail_of_the_variance_ratio_is_that_of_scipy(
    ratio: float, upper: float, lower: float
) -> None:
    exact = float(fisher.sf(ratio, upper, lower))
    assert variance_ratio_tail(ratio, upper, lower) == pytest.approx(exact, rel=1e-8, abs=1e-12)
    other = variance_ratio_tail(1.0 / ratio, lower, upper)
    assert variance_ratio_tail(ratio, upper, lower) + other == pytest.approx(1.0, abs=1e-10)


def test_the_tail_of_the_variance_ratio_at_its_ends() -> None:
    assert variance_ratio_tail(0.0, 5.0, 7.0) == 1.0
    assert variance_ratio_tail(math.inf, 5.0, 7.0) == 0.0
    assert variance_ratio_tail(5e-324, 5.0, 7.0) == 1.0
    assert variance_ratio_tail(1.7e308, 5.0, 7.0) == 0.0


@pytest.mark.parametrize(
    ("spare", "comparisons"), [((38.0, 38.0), 1), ((10.0, 38.0), 1), ((38.0, 38.0, 60.0), 3)]
)
def test_the_limit_follows_the_spare_points_and_the_number_of_comparisons(
    spare: tuple[float, ...], comparisons: int
) -> None:
    """Just below the quantile of SciPy it is silent, just above it speaks."""
    rest = sum(spare[1:])
    for tail in ("sf", "cdf"):
        level = UNEQUAL_NOISE_ALPHA / (2.0 * comparisons)
        edge = (
            fisher.isf(level, spare[0], rest) if tail == "sf" else fisher.ppf(level, spare[0], rest)
        )
        outward = 1.0 + 1e-6 if tail == "sf" else 1.0 - 1e-6
        for factor, speaks in ((outward, True), (1.0 / outward, False)):
            rss = [spare[0] * float(edge) * factor, *spare[1:]]
            found = unequal_noise_warning(rss, spare)
            assert (found is not None and 0 in found.spectra) is speaks


@pytest.mark.parametrize(
    ("rss", "spare"),
    [((0.0, 0.0), (9.0, 9.0)), ((9.0, 900.0), (0.99, 50.0)), ((9.0,), (9.0,))],
)
def test_nothing_is_said_where_nothing_can_be_compared(
    rss: tuple[float, ...], spare: tuple[float, ...]
) -> None:
    """No scatter at all, less than one spare point, and one spectrum alone."""
    assert unequal_noise_warning(rss, spare) is None


def test_a_spectrum_without_scatter_beside_a_noisy_one_is_named() -> None:
    found = unequal_noise_warning((0.0, 50.0), (50.0, 50.0))
    assert found is not None
    assert found.spectra == (0, 1)
    assert found.ratios == pytest.approx((0.0, math.sqrt(2.0)))


def test_the_message_names_five_spectra_and_counts_the_others() -> None:
    rss = [100.0 if place % 2 else 900.0 for place in range(12)]
    found = unequal_noise_warning(rss, [100.0] * 12)
    assert found is not None
    assert found.spectra == tuple(range(12))
    assert found.message.count(" times") == 5
    assert " and 7 more." in found.message


def _alarms(ratio: float, count: int, points: tuple[int, int]) -> int:
    """Count the fits of a pair that warn.

    Returns:
        int: The fits with a warning.
    """
    return sum(
        bool(_unequal(_fit(_pair(seed, ratio, points=points), "common_scale")))
        for seed in range(count)
    )


def test_one_scale_for_all_warns_where_the_noise_differs_and_names_the_other_model() -> None:
    result = _fit(_pair(0, 2.0), "common_scale")
    (warning,) = _unequal(result)
    assert warning.spectra == (0, 1)
    assert warning.ratios == pytest.approx((math.sqrt(0.4), math.sqrt(1.6)), rel=0.15)
    assert 'noise_model="scale_per_spectrum"' in warning.message
    assert "spectrum s1 (content id 000000000000): 1." in warning.message
    adapter: TypeAdapter[FitWarning] = TypeAdapter(FitWarning)
    assert adapter.validate_json(warning.model_dump_json()) == warning
    assert _unequal(_fit(_pair(0, 2.0), "scale_per_spectrum")) == []


def test_a_given_sigma_is_taken_at_its_word() -> None:
    spectra = tuple(
        s.model_copy(update={"data": s.data.model_copy(update={"sigma": (NOISE,) * len(s.data.x)})})
        for s in _pair(0, 3.0)
    )
    results = [_fit(spectra, noise) for noise in ("common_scale", "scale_per_spectrum")]
    assert [_unequal(result) for result in results] == [[], []]
    assert results[0].outcome == results[1].outcome
    assert results[0].noise_model == results[1].noise_model == "given_sigma"


def test_the_warning_seldom_errs_and_sees_a_noise_ratio_of_two() -> None:
    """A false alarm has the probability 0.01, so 5 or more of 100 come once in 290 seed lists."""
    assert _alarms(1.0, 100, (41, 41)) < 5
    assert _alarms(2.0, 25, (121, 121)) == 25


@pytest.mark.nightly
@pytest.mark.parametrize("points", [(41, 41), (121, 121), (21, 121)])
def test_the_warning_errs_in_at_most_one_fit_of_a_hundred(points: tuple[int, int]) -> None:
    """2000 fits with equal noise against the upper end of the 99.9 % band around 0.01."""
    _, high = binomial_band(2000, UNEQUAL_NOISE_ALPHA, 0.999)
    assert _alarms(1.0, 2000, points) <= high


def test_a_warning_on_unequal_noise_has_one_ratio_for_each_spectrum() -> None:
    for spectra, ratios in (((1, 0), (1.0, 2.0)), ((0, 0), (1.0, 2.0)), ((0, 1), (1.0,))):
        with pytest.raises(ValidationError, match="ascending, with a ratio"):
            UnequalNoiseWarning(spectra=spectra, ratios=ratios, message="m")
