"""How often T0 flags a twin-peak fit, and that it does not flag well-conditioned fits.

The target is that at least 99 % of the fits of a degenerate case carry a warning. T0 does not
reach this for twin peaks: at this S/N most twin endpoints are one peak of about the summed
amplitude and a stray peak that holds little, and such an endpoint is locally identifiable, so no
condition rule can flag it without flagging a good single-peak fit as well. The measured rate is
19.2 % of 500 fits at kappa_max = 1e3 and the default tolerance. This file pins that rate; it does
not claim that the target is met.

Twin scenario: the axis of G1, a constant 10, Gaussian noise 1, two Gaussians "g1" and "g2" with
centre 50, width 4 and amplitude 50 each (bounds as in `_gaussian` of the scenarios), data from
`generate` with seed = replicate. Starts are truth * (1 + U(-0.1, 0.1)) per free parameter in model
order, from ``Generator(PCG64(10_000 + r))``, clipped into the bounds. Every fit is sigma-weighted
with the true sigma.
"""

import math
from functools import cache
from typing import Final

import numpy as np
import pytest
from scipy.stats import binom
from tests.uncertainty_fixtures import uncertainty_at

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.model.components import (
    FitModel,
    component_parameters,
    parameter_specs,
)
from spectrafit.project.uncertainty import NoCovariance, T0Diagnostics, UncertaintyResult
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.scenarios import (
    _AXIS,  # the twin scenario is G1's axis
    SCENARIO_NAMES,
    ScenarioName,
    _constant,
    _gaussian,
    scenario,
)
from spectrafit.synthetic.spec import GaussianNoise, SyntheticSpec

N_TWIN: Final = 200
MEASURED_RATE: Final = 0.192
"""Rate at kappa_max = 1e3 over r = 0..499, measured on Linux x86-64."""

# Count of flagged fits at N = 200, r = 0..199 (Linux x86-64), start rule
# above: 34 of 200 (17.0 %; 19.2 % over r = 0..499). The categories stay as they are when the data
# move by a relative 1e-14 or 1e-13 or the tolerance is 1e-13. The row-wise pin below says,
# per replicate: F flagged by a margin (rank-deficient, or log10 kappa >= 3.5), o not flagged by a
# margin (log10 kappa <= 2.5), . within the margin, not asserted (rates are not bitwise across
# platforms).
PINNED_ROWS: Final = (
    ".oooo.oo.oooo.o.oFo.ooooooo.oooooooFoooo..ooooo..o"
    "oooo.oooF.ooooFooo.ooooooooF.ooooo.o.oFoooooo..ooo"
    "ooooFoo.oooooFoooooooooooooooo.oooooooFF.oooF.o.oo"
    ".ooo.FooF..oo.oFoooo..oo..oo.oooooooo...o.o.ooo.oo"
)

TWIN_NOT_SIGNIFICANT: Final = 167
"""Twin fits with ``component_not_significant`` of N_TWIN = 200, r = 0..199 (macOS arm64)."""

TWIN_UNFLAGGED: Final = 28
"""Twin fits that no reason but ``component_not_required`` flags, of N_TWIN = 200: the Wald
misses."""

TWIN_SILENT: Final = 0
"""Twin fits with no verdict reason at all, of N_TWIN = 200, with the drop-one test."""

FALSE_WARNING_CEILING: Final = 0.005
"""The highest false-warning rate of the significance check on the G1 baseline the test allows."""

G1_FALSE_WARNING_LIMIT: Final = 8
"""``binom.isf(1e-6, 200, FALSE_WARNING_CEILING)``: warnings above it refute the ceiling."""

TWIN_MODEL: Final = FitModel(
    components=(
        _constant(10.0),
        _gaussian("g1", 50.0, 50.0, 4.0),
        _gaussian("g2", 50.0, 50.0, 4.0),
    )
)


def _start(model: FitModel, r: int) -> FitModel:
    """Return the model with every free parameter at truth * (1 + U(-0.1, 0.1)), in its bounds."""
    rng = np.random.Generator(np.random.PCG64(10_000 + r))
    components = []
    for component in model.components:
        update = {}
        for name, spec in component_parameters(component):
            if not spec.vary:
                continue
            value = spec.value * (1.0 + float(rng.uniform(-0.1, 0.1)))
            lower = -math.inf if spec.min is None else spec.min
            upper = math.inf if spec.max is None else spec.max
            update[name] = spec.model_copy(update={"value": min(max(value, lower), upper)})
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components))


def _flagged(result: UncertaintyResult) -> bool:
    return bool({"rank_deficient", "ill_conditioned"} & set(result.verdict.reasons))


def _log10_kappa(result: UncertaintyResult) -> float:
    """Return log10 kappa; infinity for a rank-deficient result, which has none."""
    diagnostics = result.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    if diagnostics.condition_number is None:
        return math.inf
    return math.log10(diagnostics.condition_number)


def _fit(
    model: FitModel,
    signal_x: tuple[float, ...],
    values: tuple[float, ...],
    sigma: tuple[float, ...],
    r: int,
) -> FitResult:
    request = FitRequest(
        model=_start(model, r),
        data=FitData(x=signal_x, y=values, sigma=sigma, axis_unit="1", value_unit="1"),
    )
    return fit_spectrum(request)


@cache
def _twin_results() -> tuple[UncertaintyResult, ...]:
    """Return the T0 result of each twin replicate, r = 0..N_TWIN - 1."""
    results = []
    for r in range(N_TWIN):
        spec = SyntheticSpec(
            axis=_AXIS, model=TWIN_MODEL, noise=GaussianNoise(sigma=1.0), seed=r, value_unit="a.u."
        )
        signal = generate(spec)
        results.append(_fit(TWIN_MODEL, signal.axis, signal.values, signal.sigma, r).uncertainty)
    return tuple(results)


def _twin_runs() -> tuple[tuple[bool, float], ...]:
    """Return (flagged, log10 kappa) of each twin replicate, r = 0..N_TWIN - 1."""
    return tuple((_flagged(result), _log10_kappa(result)) for result in _twin_results())


def _band(count: int, rate: float) -> tuple[int, int, str]:
    """Return the binomial band of 1e-6 in each tail around ``rate`` and a message for ``count``."""
    low = int(binom.ppf(1e-6, N_TWIN, rate))
    high = int(binom.isf(1e-6, N_TWIN, rate))
    return low, high, f"{count} of {N_TWIN}; band {low}..{high}"


def test_exactly_singular_twins_give_rank_deficient_or_ill_conditioned() -> None:
    truth = {name: spec.value for name, spec in parameter_specs(TWIN_MODEL)}
    for r in range(5):
        spec = SyntheticSpec(
            axis=_AXIS, model=TWIN_MODEL, noise=GaussianNoise(sigma=1.0), seed=r, value_unit="a.u."
        )
        signal = generate(spec)
        data = FitData(
            x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
        )
        result = uncertainty_at(TWIN_MODEL, data, truth)
        assert _flagged(result)
        assert isinstance(result.covariance, NoCovariance)
        assert "rank_deficient" in result.verdict.reasons


def test_twin_peak_firing_rate_is_the_measured_rate() -> None:
    runs = _twin_runs()
    count = sum(flagged for flagged, _ in runs)
    # a band of 1e-6 in each tail around the measured rate, so only a changed rule can leave it
    low = int(binom.ppf(1e-6, N_TWIN, MEASURED_RATE))
    high = int(binom.isf(1e-6, N_TWIN, MEASURED_RATE))
    assert low <= count <= high, f"{count} of {N_TWIN} flagged; band {low}..{high}"
    # a replicate pinned as decided by a margin keeps its side of the flag, whatever its category
    for r, (pinned, (flagged, _)) in enumerate(zip(PINNED_ROWS, runs, strict=True)):
        if pinned != ".":
            assert flagged == (pinned == "F"), f"replicate {r}: pinned {pinned}, flagged {flagged}"


def test_the_significance_check_catches_most_stray_twin_peaks() -> None:
    """``component_not_significant`` on the twin set, and what stays unflagged.

    The twin endpoints that no other T0 reason flags are one peak of about the summed amplitude
    and a stray peak fitted to noise; the significance check flags the stray where its amplitude
    is within 1.96 sigma of 0. The endpoints it misses (``unflagged``) are the same picture with
    a stray of 2.0 to 3.5 sigma anywhere within 25 of the centre, significant only because the
    stray may sit anywhere (look-elsewhere): even their sum is biased (pull mean +2.19, 95 %
    coverage 0.36). The Wald count stays pinned on its own: the fits whose only
    reasons are ``component_not_required`` and ``shifted_estimates``. The
    drop-one test (``component_not_required``) catches every one of these Wald misses, so
    end to end no twin fit is silent
    (`TWIN_SILENT`), and none of them is ``defensible``.
    """
    results = _twin_results()
    weak = sum("component_not_significant" in result.verdict.reasons for result in results)
    low, high, message = _band(weak, TWIN_NOT_SIGNIFICANT / N_TWIN)
    assert low <= weak <= high, message
    # `shifted_estimates` is about the size of the error bars; the count is the Wald check's misses
    beside = {"component_not_required", "shifted_estimates"}
    wald_missed = sum(set(result.verdict.reasons) <= beside for result in results)
    low, high, message = _band(wald_missed, TWIN_UNFLAGGED / N_TWIN)
    assert low <= wald_missed <= high, message
    silent = [r for r, result in enumerate(results) if not result.verdict.reasons]
    assert len(silent) == TWIN_SILENT, f"twin fits without a reason: {silent}"
    assert sum(result.verdict.status == "unflagged" for result in results) == TWIN_SILENT
    assert [r for r, result in enumerate(results) if result.verdict.status == "defensible"] == []


def test_the_significance_check_raises_no_false_warning_on_the_baseline() -> None:
    """The G1 baseline (S/N 100) never gets ``component_not_significant``.

    Measured 0 of 200. The test allows at most `G1_FALSE_WARNING_LIMIT`: if the false-warning
    rate were the ceiling `FALSE_WARNING_CEILING`, more would occur with probability below 1e-6.
    """
    warned = []
    for r in range(N_TWIN):
        signal = scenario("G1", replicate=r)
        result = _fit(signal.spec.model, signal.axis, signal.values, signal.sigma, r)
        if "component_not_significant" in result.uncertainty.verdict.reasons:
            warned.append(r)
        assert result.uncertainty.verdict.status != "defensible", r
    assert int(binom.isf(1e-6, N_TWIN, FALSE_WARNING_CEILING)) == G1_FALSE_WARNING_LIMIT
    assert len(warned) <= G1_FALSE_WARNING_LIMIT, warned


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_well_conditioned_scenarios_raise_no_condition_false_alarm(name: ScenarioName) -> None:
    flagged_with_success: list[int] = []
    # N = 20 per scenario; the one known exception, G3 r = 159 (a runaway core marks failed),
    # lies outside it
    n = 20
    for r in range(n):
        signal = scenario(name, replicate=r)
        model = signal.spec.model
        result = _fit(model, signal.axis, signal.values, signal.sigma, r)
        if result.outcome.success and _flagged(result.uncertainty):
            flagged_with_success.append(r)
        assert result.uncertainty.verdict.status != "defensible", (name, r)
    assert flagged_with_success == []
