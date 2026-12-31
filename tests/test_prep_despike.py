"""Despike: a mask by Hampel with a global floor, and three options with a warning."""

from pathlib import Path
from typing import get_args

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.ndimage import median_filter
from scipy.stats import median_abs_deviation
from tests.prep_signals import fetcher, prepared, raw
from tests.test_prep_mask import _scipy_deglitch

import spectrafit.prep
from spectrafit.prep import despike as despike_module
from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.despike import (
    BISQUARE_C,
    IRLS_PASSES,
    Despike,
    DespikeMethod,
    Hampel,
    RobustWhittaker,
    RunningMedian,
    Tukey3RS3R,
    _penalty_bands,
    _solve_pentadiagonal,
    _split,
    _three_r,
    despike_signal,
    tukey_3rs3r,
    whittaker_reference,
)
from spectrafit.prep.mask import Mask, MedianDeglitch, flag_deglitch, mask_points, noise_floor
from spectrafit.prep.union import PrepStepSpec, load_step_toml
from spectrafit.project import PreparedSignal, RawSignal, content_hash
from spectrafit.signal import NonUniformAxisError
from spectrafit.steps import registered_steps

type Vector = npt.NDArray[np.float64]

OPTIONS = (
    RunningMedian(window_x=10.0),
    Tukey3RS3R(),
    RobustWhittaker(window_x=40.0),
)


def _step(signal: RawSignal | PreparedSignal, method: DespikeMethod) -> Despike:
    return Despike.model_validate({"source": content_hash(signal), "method": method.model_dump()})


def _run(
    signal: RawSignal | PreparedSignal, method: DespikeMethod
) -> tuple[PreparedSignal, despike_module.DespikeReport]:
    return despike_signal(_step(signal, method), signal)


def _noise(seed: int, n: int = 300, spikes: dict[int, float] | None = None) -> RawSignal:
    values = np.random.default_rng(seed).normal(0.0, 1.0, n)
    for index, height in (spikes or {}).items():
        values[index] += height
    return raw(np.arange(n) * 1.0, values)


def test_hampel_masks_the_five_spikes_of_white_noise_and_removes_nothing() -> None:
    n, at = 10_000, (700, 2_500, 4_400, 6_100, 9_000)
    noise = np.random.default_rng(20_261_129).normal(0.0, 1.0, n)
    noise[list(at)] += np.array([20.0, -20.0, 20.0, -20.0, 20.0])
    dx = 0.5
    signal = raw(np.arange(n) * dx, noise)
    step = Despike(source=content_hash(signal), method=Hampel(window_x=10 * dx))
    out, report = despike_signal(step, signal)
    assert out.masked == at
    assert report.n_flagged == report.n_masked == 5
    assert out.values.size == out.axis.size == n
    assert not np.isnan(out.values).any()
    assert np.array_equal(out.values, noise)
    assert np.array_equal(out.axis, signal.axis)
    assert report.noise_floor == pytest.approx(1.0, rel=0.05)
    assert report.warnings == ()


def test_the_hampel_mask_equals_a_scipy_loop_point_for_point_on_100_spectra() -> None:
    flagged = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        signal = _noise(seed, 200)
        values = signal.values.copy()
        values[rng.integers(0, 200, 6)] += rng.choice([-1.0, 1.0], 6) * rng.uniform(3.0, 14.0, 6)
        signal = raw(signal.axis, values)
        out, _ = _run(signal, Hampel(window_x=10.0))
        expected = _scipy_deglitch(signal.axis, values, 10.0, 6.0, 3)
        assert out.masked == tuple(np.flatnonzero(expected).tolist())
        flagged += len(out.masked)
    assert flagged > 100


def test_the_hampel_mask_is_the_mask_of_masks_median_deglitch() -> None:
    signal = _noise(7, 250, {40: 15.0, 180: -12.0})
    step = Despike(source=content_hash(signal), method=Hampel(window_x=10.0, k=5.0))
    out, report = despike_signal(step, signal)
    mask_step = Mask.model_validate(
        {
            "source": content_hash(signal),
            "methods": [MedianDeglitch(window_x=10.0, k_mad=5.0).model_dump()],
            "reason": "same numbers",
        }
    )
    masked, mask_report = mask_points(mask_step, signal)
    assert out.masked == masked.masked
    assert report.noise_floor == mask_report.noise_floor
    assert 40 in out.masked
    assert 180 in out.masked


@pytest.mark.parametrize("method", OPTIONS, ids=lambda method: method.method)
def test_each_option_emits_exactly_one_warning_naming_the_method(method: DespikeMethod) -> None:
    signal = _noise(3, 300, {100: 25.0})
    out, report = despike_signal(Despike(source=content_hash(signal), method=method), signal)
    assert len(report.warnings) == 1
    assert report.warnings[0].method == method.method
    assert method.method in report.warnings[0].message
    assert 100 in out.masked
    assert np.array_equal(out.values, signal.values)


def test_the_default_emits_no_warning() -> None:
    _, report = _run(_noise(3, 300, {100: 25.0}), Hampel(window_x=10.0))
    assert report.warnings == ()


@pytest.mark.structural
def test_the_docstring_and_the_prep_readme_recommend_replicate_scans() -> None:
    assert "replicate scans" in " ".join((despike_module.__doc__ or "").split())
    assert "replicate scans" in " ".join((Despike.__doc__ or "").split())
    readme = (Path(spectrafit.prep.__file__).parent / "README.md").read_text(encoding="utf-8")
    auto_end = readme.index("<!-- rrt:auto:end:rrt-docs-map -->")
    section = readme[auto_end:]
    assert "## Despiking" in section
    assert "replicate scans" in " ".join(section.split("## Despiking", 1)[1].split())


def test_the_window_is_the_point_count_of_hampels_window() -> None:
    for width, dx, size in ((0.7, 0.1, 7), (1.0, 0.1, 11), (0.5, 0.25, 3)):
        values = np.random.default_rng(size).normal(size=150)
        signal = raw(np.arange(150) * dx, values)
        floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
        expected = np.abs(values - median_filter(values, size=size, mode="nearest")) > 6.0 * floor
        out, _ = _run(signal, RunningMedian(window_x=width))
        assert out.masked == tuple(np.flatnonzero(expected).tolist())


def test_running_median_equals_scipy_median_filter_and_the_flags_follow() -> None:
    for seed in range(20):
        signal = _noise(seed, 400, {50: 12.0, 220: -9.0})
        values = signal.values
        half = 5
        reference = median_filter(values, size=2 * half + 1, mode="nearest")
        floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
        expected = np.abs(values - reference) > 6.0 * floor
        out, report = _run(signal, RunningMedian(window_x=10.0))
        assert out.masked == tuple(np.flatnonzero(expected).tolist())
        assert report.noise_floor == pytest.approx(floor, rel=1e-12)
        assert despike_module.running_median(values, half) == pytest.approx(reference, abs=0.0)


def test_tukey_3rs3r_equals_the_hand_arithmetic() -> None:
    """Two worked examples, by hand, as literals.

    Peak: 3R gives [1,2,4,6,6,3,2,2,2,3] and the end rule sets y0 = med(-2, 1, 2) = 1 and y9 =
    med(2, 3, 2) = 2. S sees the 2-flat 6,6 as a peak: y3 = med(6, 4, 8) = 6 and y4 = med(6, 3,
    5) = 5. 3R again gives [1,2,4,5,5,3,2,2,2,2]. Spike: 3R removes the 40 and the end rule keeps
    1 and 9 on the line.
    """
    peak = np.array([1.0, 2.0, 4.0, 6.0, 6.0, 3.0, 2.0, 1.0, 2.0, 3.0])
    assert tukey_3rs3r(peak).tolist() == [1.0, 2.0, 4.0, 5.0, 5.0, 3.0, 2.0, 2.0, 2.0, 2.0]
    spike = np.array([1.0, 2.0, 3.0, 40.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    assert tukey_3rs3r(spike).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    valley = -peak
    assert tukey_3rs3r(valley).tolist() == [-v for v in tukey_3rs3r(peak).tolist()]


def test_tukey_flags_a_spike_of_one_or_two_points_and_keeps_one_of_three() -> None:
    rng = np.random.default_rng(5)
    base = np.linspace(0.0, 20.0, 300) + rng.normal(0.0, 1.0, 300)
    masks = []
    for width in (1, 2, 3):
        spiked = base.copy()
        spiked[100 : 100 + width] += 30.0
        masks.append(_run(raw(np.arange(300.0), spiked), Tukey3RS3R())[0].masked)
    assert masks == [(100,), (100, 101), ()]


def test_robust_whittaker_equals_a_dense_irls_with_the_same_rule() -> None:
    n, window = 120, 20.0
    penalty = (window / (2.0 * np.pi)) ** 4
    second = np.diff(np.eye(n), 2, axis=0)
    for seed in range(3):
        values = _noise(seed, n, {60: 25.0, 61: 25.0, 100: -20.0}).values
        floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
        weights = np.ones(n)
        for _ in range(IRLS_PASSES):
            system = np.diag(weights) + penalty * second.T @ second
            fit = np.linalg.solve(system, weights * values)
            scaled = (values - fit) / (BISQUARE_C * floor)
            weights = np.where(np.abs(scaled) < 1.0, (1.0 - scaled**2) ** 2, 0.0)
        got = whittaker_reference(values, penalty, floor)
        assert got == pytest.approx(fit, rel=1e-8, abs=1e-8)
        out, _ = _run(raw(np.arange(n) * 1.0, values), RobustWhittaker(window_x=window))
        expected = np.abs(values - fit) > 6.0 * floor
        assert out.masked == tuple(np.flatnonzero(expected).tolist())
        assert {60, 61, 100} <= set(out.masked)


@pytest.mark.parametrize("steps", [2.0, 3.0])
def test_hampel_refuses_a_window_in_which_no_point_can_be_judged(steps: float) -> None:
    """A window of fewer than four steps judges no point; it must not read as a clean signal."""
    signal = _noise(5, spikes={100: 20.0, 200: -20.0})
    with pytest.raises(PrepInputError, match="judge nothing"):
        _run(signal, Hampel(window_x=steps))


def test_hampel_judges_from_four_steps_and_skips_only_the_unjudged_edges() -> None:
    _, report = _run(_noise(5, spikes={100: 20.0, 200: -20.0}), Hampel(window_x=4.0))
    assert report.n_flagged == 2


@pytest.mark.parametrize("method", OPTIONS, ids=lambda method: method.method)
def test_an_option_refuses_a_non_uniform_axis(method: DespikeMethod) -> None:
    axis = np.cumsum(np.random.default_rng(1).uniform(0.5, 1.5, 100))
    with pytest.raises(NonUniformAxisError):
        _run(raw(axis, np.random.default_rng(2).normal(size=100)), method)


@pytest.mark.parametrize("method", OPTIONS, ids=lambda method: method.method)
def test_an_option_refuses_a_masked_or_null_point_and_hampel_takes_it(
    method: DespikeMethod,
) -> None:
    values = np.random.default_rng(4).normal(size=100)
    signal = prepared(np.arange(100.0), np.where(np.arange(100) == 7, np.nan, values), masked=(7,))
    with pytest.raises(PrepInputError, match="needs every point usable"):
        _run(signal, method)
    out, _ = _run(signal, Hampel(window_x=10.0))
    assert 7 in out.masked


def test_the_windows_and_the_floor_are_checked() -> None:
    signal = _noise(1, 50)
    with pytest.raises(PrepInputError, match="3 points or more"):
        _run(signal, RunningMedian(window_x=1.0))
    with pytest.raises(PrepInputError, match="within the signal"):
        _run(signal, RunningMedian(window_x=200.0))
    with pytest.raises(PrepInputError, match="5 points"):
        _run(raw(np.arange(4.0), [1.0, 3.0, 2.0, 5.0]), Tukey3RS3R())
    flat = raw(np.arange(50.0), np.ones(50))
    for method in OPTIONS:
        with pytest.raises(PrepInputError, match="noise floor is zero"):
            _run(flat, method)
    tiny = prepared(np.arange(5.0), [1.0, 2.0, np.nan, np.nan, np.nan], masked=(2, 3, 4))
    with pytest.raises(PrepInputError, match="fewer than three"):
        _run(tiny, Hampel(window_x=2.0))


def test_a_whittaker_system_without_weighted_points_is_refused() -> None:
    values = np.random.default_rng(8).normal(size=60)
    with pytest.raises(PrepInputError, match="too few weighted points"):
        whittaker_reference(values, 50.0, 1e-9)


def test_the_banded_solver_refuses_a_singular_system_and_a_two_point_signal_has_no_floor() -> None:
    diagonal, first, second = _penalty_bands(10)
    with pytest.raises(PrepInputError, match="too few weighted points"):
        _solve_pentadiagonal(diagonal, first, second, np.ones(10))
    with pytest.raises(PrepInputError, match="fewer than three usable points"):
        _run(raw([0.0, 1.0], [1.0, 2.0]), Tukey3RS3R())


def test_the_models_refuse_unknown_fields_and_a_hampel_without_a_window() -> None:
    with pytest.raises(ValidationError):
        Hampel.model_validate({})
    with pytest.raises(ValidationError):
        Tukey3RS3R.model_validate({"window_x": 5.0})
    with pytest.raises(ValidationError):
        Hampel.model_validate({"window_x": 5.0, "k": 0.0})


def test_the_preview_is_the_pure_function_on_the_stored_source_and_loads_from_toml() -> None:
    signal = _noise(2, 120, {30: 18.0})
    step = _step(signal, Hampel(window_x=10.0))
    preview = step.run(fetcher(signal))
    assert isinstance(preview, ReportedPreview)
    assert preview.content_id == content_hash(preview.signal)
    assert preview.signal.parents == (content_hash(signal),)
    assert preview.report.n_flagged == 1
    text = f'step = "despike"\nsource = "{content_hash(signal)}"\n'
    loaded = load_step_toml(text + '[method]\nmethod = "hampel"\nwindow_x = 10.0\n')
    assert loaded == step


def test_the_kind_is_registered_and_in_the_union() -> None:
    assert Despike in registered_steps()
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    assert Despike in members


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    option=st.sampled_from([*OPTIONS, Hampel(window_x=10.0)]),
    spikes=st.lists(st.integers(10, 289), max_size=6),
)
def test_a_despike_never_removes_a_point_or_changes_a_value_and_keeps_the_mask(
    seed: int, option: DespikeMethod, spikes: list[int]
) -> None:
    signal = _noise(seed, 300, dict.fromkeys(spikes, 20.0))
    before = (3, 4) if isinstance(option, Hampel) else ()
    given_mask = prepared(signal.axis, signal.values, masked=before)
    out, report = _run(given_mask, option)
    assert out.axis.size == out.values.size == 300
    assert np.array_equal(out.axis, signal.axis)
    assert np.array_equal(out.values, signal.values, equal_nan=True)
    assert set(before) <= set(out.masked)
    assert report.n_masked == len(out.masked)


@settings(max_examples=60, deadline=None)
@given(
    periods=st.integers(2, 5),
    points=st.integers(200, 400),
    phase=st.floats(0.0, 6.28, allow_nan=False),
    amplitude=st.floats(0.1, 100.0, allow_nan=False),
    offset=st.floats(-100.0, 100.0, allow_nan=False),
)
def test_a_smooth_signal_without_spikes_gets_no_mask_at_the_default(
    periods: int, points: int, phase: float, amplitude: float, offset: float
) -> None:
    # a sinusoid of whole periods is smooth against the window of 10 points: one period
    # is at least 40 points, four times the window
    assume(points / periods >= 40)
    x = np.arange(points) * 1.0
    signal = raw(x, offset + amplitude * np.sin(2.0 * np.pi * periods * x / points + phase))
    out, _ = _run(signal, Hampel(window_x=10.0))
    assert out.masked == ()


WHITTAKER = "the Whittaker reference has too few weighted points to be determined"
NARROWER = "use a narrower window_x or a signal with fewer outliers"


@pytest.mark.parametrize(
    ("method", "text"),
    [
        (
            RunningMedian(window_x=10.0),
            (
                "running_median: a running median cuts a feature narrower than half its window; "
                "it is flagged; Hampel is recommended"
            ),
        ),
        (
            Tukey3RS3R(),
            (
                "tukey_3rs3r: 3RS3R keeps a spike three points wide or more, which is then not "
                "flagged; Hampel is recommended"
            ),
        ),
        (
            RobustWhittaker(window_x=40.0),
            (
                "robust_whittaker: a smooth reference flags a real feature sharper than its "
                "window; Hampel is recommended"
            ),
        ),
    ],
    ids=["running_median", "tukey_3rs3r", "robust_whittaker"],
)
def test_each_option_warns_in_its_own_words(method: DespikeMethod, text: str) -> None:
    _, report = _run(_noise(3, 300, {100: 25.0}), method)
    assert [warning.message for warning in report.warnings] == [text]


@pytest.mark.parametrize("method", OPTIONS, ids=lambda method: method.method)
def test_an_option_names_the_signal_whose_axis_is_not_uniform(method: DespikeMethod) -> None:
    axis = np.cumsum(np.random.default_rng(1).uniform(0.5, 1.5, 100))
    with pytest.raises(NonUniformAxisError) as refused:
        _run(raw(axis, np.random.default_rng(2).normal(size=100)), method)
    assert refused.value.problem.startswith("the signal is not uniform:")


def test_each_refusal_states_its_problem_and_next_step() -> None:
    masked = prepared(np.arange(100.0), _noise(4, 100).values, masked=(7,))
    with pytest.raises(PrepInputError) as unusable:
        _run(masked, Tukey3RS3R())
    assert unusable.value.next_step == "use hampel, or despike before masking"
    with pytest.raises(PrepInputError) as two_points:
        _run(raw([0.0, 1.0], [1.0, 2.0]), Tukey3RS3R())
    assert two_points.value.problem == (
        "fewer than three usable points, so the despike has no noise floor"
    )
    assert two_points.value.next_step == "despike a signal with at least three unmasked points"
    with pytest.raises(PrepInputError) as flat:
        _run(raw(np.arange(50.0), np.ones(50)), Tukey3RS3R())
    assert flat.value.problem == (
        "the noise floor is zero, so every point off the reference would be flagged"
    )
    assert flat.value.next_step == "despike only data with a nonzero point-to-point scatter"
    with pytest.raises(PrepInputError) as narrow:
        _run(_noise(1, 50), RunningMedian(window_x=1.0))
    assert narrow.value.next_step == "use a window of 3 points or more, within the signal"
    with pytest.raises(PrepInputError) as short:
        _run(raw(np.arange(4.0), [1.0, 3.0, 2.0, 5.0]), Tukey3RS3R())
    assert short.value.next_step == "use Hampel on so short a signal"
    with pytest.raises(PrepInputError) as unjudged:
        _run(_noise(5), Hampel(window_x=2.0))
    assert unjudged.value.problem == (
        "no point has 3 usable neighbours within window_x / 2 = 1, so Hampel would judge"
        " nothing and flag nothing"
    )
    assert unjudged.value.next_step == "use a window_x of at least four axis steps"


def test_both_whittaker_refusals_state_their_problem_and_next_step() -> None:
    with pytest.raises(PrepInputError) as unweighted:
        whittaker_reference(np.random.default_rng(8).normal(size=60), 50.0, 1e-9)
    assert (unweighted.value.problem, unweighted.value.next_step) == (WHITTAKER, NARROWER)
    diagonal, first, second = _penalty_bands(10)
    with pytest.raises(PrepInputError) as singular:
        _solve_pentadiagonal(diagonal, first, second, np.ones(10))
    assert (singular.value.problem, singular.value.next_step) == (WHITTAKER, NARROWER)


def test_the_banded_solver_refuses_a_pivot_lost_to_rounding_or_an_empty_row() -> None:
    """A pivot at or below one rounding unit of its diagonal, or a zero row, is singular.

    ``[[1, s], [s, s**2 + t]]`` with ``s = 2**20`` and ``t = 2**-13`` has the exact second pivot
    ``t``, below ``eps * (s**2 + t)``: the system is singular to rounding. A zero diagonal entry
    with zero bands is a point without weight or penalty.
    """
    s, t = 2.0**20, 2.0**-13
    with pytest.raises(PrepInputError, match="too few weighted points"):
        _solve_pentadiagonal(np.array([1.0, s**2 + t]), np.array([s]), np.zeros(0), np.ones(2))
    regular = _solve_pentadiagonal(
        np.array([1.0, s**2 + 1.0]), np.array([s]), np.zeros(0), np.array([1.0 + s, s**2 + s + 1.0])
    )
    assert regular.tolist() == [1.0, 1.0]
    with pytest.raises(PrepInputError, match="too few weighted points"):
        _solve_pentadiagonal(np.array([1.0, 0.0, 1.0]), np.zeros(2), np.zeros(1), np.ones(3))


def test_two_weighted_points_fix_the_line_the_penalty_leaves_free() -> None:
    """After the first pass only the two end points keep a weight; the fit is their line."""
    fit = whittaker_reference(np.array([1.0, 30.0, -30.0, 30.0, 6.0]), 100.0, 1.0)
    assert fit.tolist() == pytest.approx([1.0, 2.25, 3.5, 4.75, 6.0], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    ("points", "accepted"),
    [(10, False), (11, True), (12, True)],
)
def test_a_nine_point_running_median_needs_a_full_window_at_the_middle(
    points: int, *, accepted: bool
) -> None:
    """The window of 9 points must fit around the middle point without touching either end."""
    signal = _noise(6, points)
    method = RunningMedian(window_x=8.0)
    if not accepted:
        with pytest.raises(PrepInputError, match="within the signal"):
            _run(signal, method)
        return
    values = signal.values
    floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
    reference = median_filter(values, size=9, mode="nearest")
    out, _ = _run(signal, RunningMedian(window_x=8.0, k=0.5))
    expected = np.abs(values - reference) > 0.5 * floor
    assert expected.any()
    assert out.masked == tuple(np.flatnonzero(expected).tolist())


def test_tukey_runs_on_five_points_and_robust_whittaker_on_three() -> None:
    out, report = _run(raw(np.arange(5.0), [0.0, 1.0, 3.0, 2.0, 5.0]), Tukey3RS3R(k=0.1))
    assert report.n_total == 5
    assert out.masked == (2, 3)
    _, report = _run(raw(np.arange(3.0), [0.0, 1.0, 3.0]), RobustWhittaker(window_x=4.0))
    scatter = median_abs_deviation([1.0, 2.0], scale="normal") / np.sqrt(2.0)
    assert report.noise_floor == pytest.approx(scatter, rel=1e-12)


def test_hampel_uses_its_own_threshold_not_the_default_of_the_deglitch() -> None:
    signal = _noise(9, 300)
    out, _ = _run(signal, Hampel(window_x=10.0, k=2.0))
    flags, _ = flag_deglitch(
        MedianDeglitch(window_x=10.0, k_mad=2.0),
        signal.axis,
        signal.values,
        np.zeros(300, dtype=np.bool_),
    )
    default, _ = _run(signal, Hampel(window_x=10.0))
    assert out.masked == tuple(np.flatnonzero(flags).tolist())
    assert len(out.masked) > len(default.masked)


@pytest.mark.parametrize("method", OPTIONS, ids=lambda method: method.method)
def test_an_option_refuses_a_masked_point_that_keeps_a_finite_value(
    method: DespikeMethod,
) -> None:
    signal = prepared(np.arange(100.0), _noise(4, 100).values, masked=(7,))
    with pytest.raises(PrepInputError, match="needs every point usable"):
        _run(signal, method)


def test_a_point_exactly_at_the_threshold_is_not_flagged() -> None:
    """The rule is ``|y - reference| > k * floor``: equality is not a spike."""
    signal = _noise(12, 60)
    values = signal.values
    residual = np.abs(values - tukey_3rs3r(values))
    index = int(np.argmax(residual))
    floor = noise_floor(values, np.ones(60, dtype=np.bool_))
    k = float(residual[index] / floor)
    assert k * floor == residual[index]
    out, _ = _run(signal, Tukey3RS3R(k=k))
    assert index not in out.masked
    below, _ = _run(signal, Tukey3RS3R(k=float(np.nextafter(k, 0.0))))
    assert index in below.masked


def test_a_masked_finite_point_is_no_usable_neighbour_of_a_hampel_window() -> None:
    """With every other point masked no point has three usable neighbours in four steps."""
    signal = prepared(np.arange(40.0), _noise(13, 40).values, masked=tuple(range(1, 40, 2)))
    with pytest.raises(PrepInputError, match="judge nothing"):
        _run(signal, Hampel(window_x=4.0))


def test_a_point_at_the_start_with_exactly_three_usable_neighbours_is_judged() -> None:
    """Only points 0 to 3 are usable; point 1 has exactly the three neighbours 0, 2 and 3."""
    values = np.array([0.0, 1.0, 3.0, 2.0, *[np.nan] * 6])
    signal = prepared(np.arange(10.0), values, masked=tuple(range(4, 10)))
    out, report = _run(signal, Hampel(window_x=4.0))
    assert report.n_already_masked == 6
    assert out.masked == tuple(range(4, 10))


def test_the_whittaker_penalty_is_the_fourth_power_of_points_per_radian() -> None:
    """At a low threshold the mask follows the reference closely, so the penalty must match."""
    n, window, k = 120, 20.0, 0.5
    penalty = (window / (2.0 * np.pi)) ** 4
    second = np.diff(np.eye(n), 2, axis=0)
    values = _noise(14, n).values
    floor = median_abs_deviation(np.diff(values), scale="normal") / np.sqrt(2.0)
    weights = np.ones(n)
    for _ in range(IRLS_PASSES):
        fit = np.linalg.solve(np.diag(weights) + penalty * second.T @ second, weights * values)
        scaled = (values - fit) / (BISQUARE_C * floor)
        weights = np.where(np.abs(scaled) < 1.0, (1.0 - scaled**2) ** 2, 0.0)
    out, _ = _run(raw(np.arange(n) * 1.0, values), RobustWhittaker(window_x=window, k=k))
    expected = np.abs(values - fit) > k * floor
    assert out.masked == tuple(np.flatnonzero(expected).tolist())


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0, 1, 5, 5, 1, 0, 0], [0, 1, 3, 3, 1, 0, 0]),
        ([0, 0, 1, 5, 5, 1, 0], [0, 0, 1, 3, 3, 1, 0]),
        ([9, 1, 5, 5, 1, 9, 9], [9, 1, 1, 1, 1, 9, 9]),
        ([2, 1, 5, 5, 1, 0, 0], [2, 1, 1, 3, 1, 0, 0]),
        ([4, 2, 5, 5, 1, 0, 0], [4, 2, 2, 3, 1, 0, 0]),
        ([0, 1, 5, 5, 1, 0, 7], [0, 1, 3, 3, 1, 0, 7]),
        ([0, 1, 5, 5, 2, 4, 0], [0, 1, 3, 2, 2, 4, 0]),
        ([0, 1, 5, 5, 9, 9, 9], [0, 1, 5, 5, 9, 9, 9]),
        ([0, 5, 5, 5, 1, 0, 0], [0, 5, 5, 5, 1, 0, 0]),
        ([0, 0, 1, 5, 5, 5, 0], [0, 0, 1, 5, 5, 5, 0]),
        ([0, 0, 9, 5, 5, 5, 9], [0, 0, 9, 5, 5, 5, 9]),
        ([0, 5, 5, 0, 1, 2, 3], [0, 5, 5, 0, 1, 2, 3]),
    ],
)
def test_the_split_moves_only_a_strict_two_point_peak_or_valley_with_two_points_outside(
    values: list[int], expected: list[int]
) -> None:
    """Hand arithmetic: each point of the flat becomes med(itself, outer neighbour, line).

    For ``[0, 1, 5, 5, 1, 0, 0]``: ``y2 = med(5, 1, 3 * 1 - 2 * 0) = 3`` and ``y3 = med(5, 1,
    3 * 1 - 2 * 0) = 3``. A three-point flat, a step, or a flat without two points on each side
    stays as it is.
    """
    assert _split(np.array(values, dtype=np.float64)).tolist() == expected


def test_the_end_point_rule_takes_the_line_through_the_two_inner_points() -> None:
    """``y0 = med(3 * 2 - 2 * 3, -5, 2) = 0`` and ``y6 = med(9, 20, 3 * 9 - 2 * 8) = 11``."""
    values = np.array([-5.0, 2.0, 3.0, 5.0, 8.0, 9.0, 20.0])
    assert _three_r(values).tolist() == [0.0, 2.0, 3.0, 5.0, 8.0, 9.0, 11.0]
