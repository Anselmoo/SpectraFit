"""Figures from the backbone: signal, fit, Q-Q and waterfall.

The fit figures are checked against synthetic truth: the model line agrees with the recorded
clean curve within a bound derived from the fit's own sigma, the residuals are exactly
data minus model, and the Q-Q plot of pure Gaussian noise lies on the diagonal.
"""

import itertools
import math
from statistics import NormalDist

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.container import ErrorbarContainer
from matplotlib.transforms import Bbox
from tests.batch_fixtures import StubEngine, items, starved_item, template
from tests.oracle.engine_scipy import ScipyEngine
from tests.prep_signals import prepared, raw

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.batch import BatchRow, run_batch
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    RatioTie,
    free_parameter_names,
    qualified,
)
from spectrafit.prep.base import SignalDocument
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.show.build import FigureBuildError
from spectrafit.show.builders import (
    SeriesItem,
    fit_figure,
    parameter_series,
    qq_figure,
    series_item_from_row,
    signal_figure,
    waterfall,
)
from spectrafit.show.draft import NEUTRAL, Target
from spectrafit.show.mpl import draw, render
from spectrafit.show.palette import PALETTE, REFERENCE
from spectrafit.show.spec import FigureSpec, Line, Points, Rule, Text, figure_digest
from spectrafit.show.validate import validate
from spectrafit.synthetic import PeakSuite, SyntheticSignal, peak_suite, scenario

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SEED = 20261117


def _fit(signal: SyntheticSignal, *, with_sigma: bool = True) -> FitResult:
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=signal.sigma if with_sigma else None,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=signal.spec.model, data=data))


@pytest.fixture(scope="module")
def g1() -> SyntheticSignal:
    return scenario("G1", replicate=0)


@pytest.fixture(scope="module")
def g1_fit(g1: SyntheticSignal) -> FitResult:
    return _fit(g1)


def _top(spec: FigureSpec) -> tuple[Points, Line]:
    layers = spec.panels[0].layers
    points = next(layer for layer in layers if isinstance(layer, Points))
    line = next(layer for layer in layers if isinstance(layer, Line))
    return points, line


def _renders(spec: FigureSpec) -> None:
    assert render(spec, "svg").startswith(b"<?xml")
    assert render(spec, "pdf").startswith(b"%PDF-")
    assert render(spec, "png").startswith(PNG_MAGIC)
    assert render(spec, "svg") == render(spec, "svg")
    assert render(spec, "pdf") == render(spec, "pdf")


def test_signal_figure_draws_the_spectrum_and_renders(g1: SyntheticSignal) -> None:
    signal = raw(g1.axis, g1.values, sigma=g1.sigma, axis_unit="eV", value_unit="counts")
    spec = signal_figure(signal)
    assert len(spec.panels) == 1
    (line,) = spec.panels[0].layers
    assert isinstance(line, Line)
    assert line.x == g1.axis
    assert line.y == g1.values
    assert (spec.panels[0].x.unit, spec.panels[0].y.unit) == ("eV", "counts")
    assert spec.panels[0].x.lo < g1.axis[0]
    assert validate(spec).findings == ()
    _renders(spec)


def test_signal_figure_splits_the_line_at_masked_points() -> None:
    x = np.linspace(0.0, 9.0, 10)
    y = x * 2.0
    y[4] = np.nan
    signal = prepared(x, y, masked=(4,), sigma=np.where(np.isnan(y), np.nan, 0.1))
    spec = signal_figure(signal, x_label="energy", y_label="intensity")
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert [len(line.x) for line in lines] == [4, 5]
    assert {line.color for line in lines} == {PALETTE[0]}
    assert [line.label for line in lines] == ["intensity", None]
    assert spec.panels[0].x.label == "energy"
    assert len(figure_digest(spec)) > 10
    _renders(spec)


def test_signal_figure_with_a_single_finite_point_per_run_is_refused() -> None:
    x = np.arange(4.0)
    y = np.array([1.0, np.nan, 2.0, np.nan])
    signal = prepared(x, y, masked=(1, 3))
    with pytest.raises(FigureBuildError, match="fewer than two finite points"):
        signal_figure(signal)


def test_fit_figure_has_data_model_residuals_and_a_zero_rule(
    g1: SyntheticSignal, g1_fit: FitResult
) -> None:
    spec = fit_figure(g1_fit)
    assert len(spec.panels) == 2
    assert spec.rows == 2
    assert spec.row_ratios == (3.0, 1.0)
    points, model = _top(spec)
    assert points.x == g1.axis
    assert points.y == g1.values
    assert points.y_err == g1.sigma
    assert model.label == "model"
    assert points.label == "data"
    assert (points.color, model.color) == (PALETTE[0], PALETTE[1])
    residual_layers = spec.panels[1].layers
    residuals = next(layer for layer in residual_layers if isinstance(layer, Points))
    rule = next(layer for layer in residual_layers if isinstance(layer, Rule))
    assert (rule.orientation, rule.value, rule.color) == ("horizontal", 0.0, REFERENCE)
    assert spec.panels[1].y.lo < 0.0 < spec.panels[1].y.hi
    assert spec.panels[0].x == spec.panels[1].x
    assert len(residuals.y) == len(g1.axis)


def test_fit_model_line_agrees_with_the_truth_within_a_bound_from_sigma(
    g1: SyntheticSignal, g1_fit: FitResult
) -> None:
    _, model = _top(fit_figure(g1_fit))
    sigma = g1.sigma[0]
    n = len(g1.axis)
    p = len(free_parameter_names(g1.spec.model))
    rms = math.sqrt(np.mean((np.asarray(model.y) - np.asarray(g1.clean)) ** 2))
    assert rms <= 3.0 * sigma * math.sqrt(p / n)
    assert rms > 0.0


def test_residual_is_exactly_data_minus_model(g1_fit: FitResult) -> None:
    spec = fit_figure(g1_fit, engine=CoreEngine())
    points, model = _top(spec)
    residuals = next(layer for layer in spec.panels[1].layers if isinstance(layer, Points))
    expected = np.asarray(points.y) - np.asarray(model.y)
    assert residuals.y == tuple(expected.tolist())
    assert residuals.x == points.x
    assert figure_digest(fit_figure(g1_fit)) == figure_digest(spec)


def test_fit_figure_without_sigma_has_no_error_bars(g1: SyntheticSignal) -> None:
    result = _fit(g1, with_sigma=False)
    points, _ = _top(fit_figure(result))
    assert points.y_err is None


def test_fit_figure_leaves_masked_points_out_and_still_hashes(g1: SyntheticSignal) -> None:
    values = list(g1.values)
    sigma = list(g1.sigma)
    values[10] = math.nan
    sigma[10] = math.nan
    data = FitData(
        x=g1.axis, y=tuple(values), sigma=tuple(sigma), masked=(10,), axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=g1.spec.model, data=data), engine=ScipyEngine())
    spec = fit_figure(result, engine=ScipyEngine())
    points, model = _top(spec)
    residuals = next(layer for layer in spec.panels[1].layers if isinstance(layer, Points))
    n = len(g1.axis)
    assert len(points.x) == len(residuals.x) == n - 1
    assert g1.axis[10] not in points.x
    assert len(model.x) == n
    assert figure_digest(spec).startswith("sha256:")
    _renders(spec)
    qq_points = qq_figure(result, engine=ScipyEngine()).panels[0].layers[0]
    assert isinstance(qq_points, Points)
    assert len(qq_points.x) == n - 1


def test_fit_figure_sorts_the_model_line_by_x(g1: SyntheticSignal) -> None:
    order = np.random.default_rng(1).permutation(len(g1.axis))
    data = FitData(
        x=tuple(g1.axis[i] for i in order),
        y=tuple(g1.values[i] for i in order),
        sigma=tuple(g1.sigma[i] for i in order),
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=g1.spec.model, data=data))
    _, model = _top(fit_figure(result))
    assert list(model.x) == sorted(model.x)
    assert model.x == g1.axis


def test_fit_figure_labels_and_target(g1_fit: FitResult) -> None:
    spec = fit_figure(g1_fit, x_label="energy", x_unit="eV", y_label="intensity", y_unit="counts")
    assert (spec.panels[0].x.label, spec.panels[0].x.unit) == ("energy", "eV")
    assert (spec.panels[0].y.label, spec.panels[0].y.unit) == ("intensity", "counts")
    assert (spec.panels[1].y.label, spec.panels[1].y.unit) == ("residual", "counts")
    narrow = Target(
        id="narrow",
        version="1",
        width_mm=84.0,
        height_mm=70.0,
        dpi=300,
        font_size_pt=7.0,
        line_width_pt=0.75,
        palette=PALETTE[2:],
    )
    other = fit_figure(g1_fit, target=narrow)
    assert other.width_mm == 84.0
    assert _top(other)[0].color == PALETTE[2]
    assert figure_digest(other) != figure_digest(fit_figure(g1_fit, target=NEUTRAL))


def test_fit_figure_renders_to_every_format(g1_fit: FitResult) -> None:
    _renders(
        fit_figure(g1_fit, x_label="energy", x_unit="eV", y_label="intensity", y_unit="counts")
    )


def test_fit_figure_warns_only_about_missing_units(g1_fit: FitResult) -> None:
    report = validate(fit_figure(g1_fit))
    assert report.ok
    assert {f.rule for f in report.findings} == {"axis-unit"}


def test_qq_of_gaussian_residuals_lies_on_the_diagonal(
    g1: SyntheticSignal, g1_fit: FitResult
) -> None:
    spec = qq_figure(g1_fit)
    points, reference = spec.panels[0].layers
    assert isinstance(points, Points)
    assert isinstance(reference, Line)
    n = len(g1.axis)
    theory = [NormalDist().inv_cdf((i - 0.5) / n) for i in range(1, n + 1)]
    assert points.x == tuple(theory)
    assert list(points.y) == sorted(points.y)
    assert np.corrcoef(points.x, points.y)[0, 1] > 0.98
    slope = np.polyfit(points.x, points.y, 1)[0]
    assert slope == pytest.approx(1.0, abs=0.1)
    assert reference.x == reference.y
    assert reference.x[0] <= min(points.x)
    assert reference.x[-1] >= max(points.x)
    assert reference.color == REFERENCE
    assert spec.panels[0].x.unit == spec.panels[0].y.unit == ""
    assert validate(spec).findings == ()
    _renders(spec)


def test_qq_without_sigma_standardises_by_the_sample_sd(g1: SyntheticSignal) -> None:
    result = _fit(g1, with_sigma=False)
    spec = qq_figure(result)
    points = spec.panels[0].layers[0]
    assert isinstance(points, Points)
    assert np.std(points.y, ddof=1) == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(points.x, points.y)[0, 1] > 0.98


def test_qq_with_sigma_uses_the_residual_over_sigma(g1: SyntheticSignal, g1_fit: FitResult) -> None:
    spec = qq_figure(g1_fit)
    points = spec.panels[0].layers[0]
    assert isinstance(points, Points)
    fitted = _top(fit_figure(g1_fit))[1]
    residual = (np.asarray(g1.values) - np.asarray(fitted.y)) / np.asarray(g1.sigma)
    assert points.y == tuple(np.sort(residual).tolist())


def test_qq_of_identical_residuals_is_refused() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=4.0)),))
    data = FitData(
        x=tuple(float(i) for i in range(10)), y=(5.0,) * 10, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=model, data=data))
    with pytest.raises(FigureBuildError, match="no scale"):
        qq_figure(result)
    assert fit_figure(result).panels[1].layers


def test_too_few_unmasked_points_are_refused() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=4.0)),))
    data = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(5.0, 5.0, math.nan, math.nan),
        sigma=(1.0, 1.0, math.nan, math.nan),
        masked=(2, 3),
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=model, data=data), engine=ScipyEngine())
    assert len(fit_figure(result, engine=ScipyEngine()).panels) == 2
    nearly = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(5.0, math.nan, math.nan, math.nan),
        sigma=(1.0, math.nan, math.nan, math.nan),
        masked=(1, 2, 3),
        axis_unit="1",
        value_unit="1",
    )
    with pytest.raises(FigureBuildError, match="unmasked"):
        fit_figure(
            fit_spectrum(FitRequest(model=model, data=nearly), engine=ScipyEngine()),
            engine=ScipyEngine(),
        )


def _signals(n: int) -> list[SignalDocument]:
    suite = PeakSuite(n_peaks=2, snr=50.0)
    return [
        raw(*_xy(peak_suite(suite, seed=SEED + k)), axis_unit="eV", value_unit="counts")
        for k in range(n)
    ]


def _xy(signal: SyntheticSignal) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return signal.axis, signal.values


def test_waterfall_uses_only_line_layers_and_states_the_offset() -> None:
    signals = _signals(4)
    spec = waterfall(signals)
    layers = spec.panels[0].layers
    assert [layer.kind for layer in layers] == ["line"] * 4 + ["text"] * 4
    assert {layer.kind for layer in waterfall(signals[:3]).panels[0].layers} == {"line"}
    lines = [layer for layer in layers if isinstance(layer, Line)]
    span = max(max(s.values) - min(s.values) for s in signals)
    default = lines[1].offset
    assert default >= span
    assert [line.offset for line in lines] == pytest.approx([k * default for k in range(4)])
    assert all(line.scale == 1.0 for line in lines)
    for k, line in enumerate(lines):
        assert line.transform_label is not None
        stated = float(line.transform_label.split()[1])
        assert stated == pytest.approx(k * default, rel=5e-3)
        assert line.transform_label == f"offset {stated:g} counts"
    assert validate(spec).ok
    _renders(spec)


def test_waterfall_with_an_explicit_offset() -> None:
    spec = waterfall(_signals(3), offset=250.0)
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert [line.offset for line in lines] == [0.0, 250.0, 500.0]
    assert [line.transform_label for line in lines] == [
        "offset 0 counts",
        "offset 250 counts",
        "offset 500 counts",
    ]
    assert spec.panels[0].y.hi > 500.0 + min(lines[2].y)
    assert [line.color for line in lines] == list(PALETTE[:3])


def test_waterfall_changes_the_dash_after_the_palette_runs_out() -> None:
    layers = waterfall(_signals(len(PALETTE) + 1)).panels[0].layers
    lines = [layer for layer in layers if isinstance(layer, Line)]
    assert len(lines) == len(PALETTE) + 1
    assert lines[-1].color == PALETTE[0]
    assert lines[-1].dash != lines[0].dash


def test_waterfall_refuses_what_is_not_comparable() -> None:
    with pytest.raises(FigureBuildError, match="no signal"):
        waterfall([])
    first = raw((0.0, 1.0), (1.0, 2.0), axis_unit="eV", value_unit="counts")
    other_axis = raw((0.0, 1.0), (1.0, 2.0), axis_unit="nm", value_unit="counts")
    other_values = raw((0.0, 1.0), (1.0, 2.0), axis_unit="eV", value_unit="a.u.")
    for other in (other_axis, other_values):
        with pytest.raises(FigureBuildError, match="units"):
            waterfall([first, other])
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(FigureBuildError, match="offset"):
            waterfall([first], offset=bad)


def test_waterfall_of_flat_signals_still_has_a_positive_offset() -> None:
    flat = raw((0.0, 1.0, 2.0), (3.0, 3.0, 3.0))
    spec = waterfall([flat, flat])
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert lines[1].offset > 0.0


def test_waterfall_skips_masked_gaps_per_signal() -> None:
    x = np.arange(6.0)
    y = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    gap = prepared(x, y, masked=(2,))
    spec = waterfall([gap, raw(x, np.arange(6.0))])
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert len(lines) == 3
    assert lines[0].offset == lines[1].offset == 0.0
    assert lines[2].offset > 0.0
    assert len({line.transform_label for line in lines if line.offset == 0.0}) == 1


def test_a_real_peak_suite_fit_renders_end_to_end() -> None:
    signal = peak_suite(PeakSuite(n_peaks=2, snr=100.0), seed=SEED)
    result = _fit(signal)
    spec = fit_figure(result)
    assert render(spec, "svg") == render(spec, "svg")
    components = [c.id for c in result.request.model.components]
    assert len(components) == 2
    assert [layer.label for layer in spec.panels[0].layers] == ["data", "model", *components]


NARROW = Target(
    id="narrow",
    version="1",
    width_mm=84.0,
    height_mm=70.0,
    dpi=300,
    font_size_pt=7.0,
    line_width_pt=0.75,
    palette=PALETTE[2:],
)
CONSTANT = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))


def _constant_fit(
    y: np.ndarray, sigma: float | None = None, *, masked: tuple[int, ...] = ()
) -> FitResult:
    data = FitData(
        x=tuple(float(i) for i in range(y.size)),
        y=tuple(float(v) for v in y),
        sigma=None if sigma is None else (sigma,) * y.size,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=CONSTANT, data=data), engine=ScipyEngine())


def _outlier_noise(n: int = 20) -> np.ndarray:
    y = np.random.default_rng(3).standard_normal(n) * 0.01
    y[0] += 0.3
    y[1] -= 0.3
    return y


def test_labels_and_units_default_sensibly() -> None:
    signal = raw((0.0, 1.0, 2.0), (1.0, 2.0, 3.0), axis_unit="eV", value_unit="counts")
    spec = signal_figure(signal)
    assert (spec.panels[0].x.label, spec.panels[0].y.label) == ("axis", "signal")
    assert spec.description == "signal against axis, 3 points"
    first = spec.panels[0].layers[0]
    assert isinstance(first, Line)
    assert first.label == "signal"
    named = signal_figure(signal, x_label="energy", y_label="intensity", target=NARROW)
    assert (named.panels[0].x.label, named.panels[0].y.label) == ("energy", "intensity")
    assert named.width_mm == 84.0
    narrow_line = named.panels[0].layers[0]
    assert isinstance(narrow_line, Line)
    assert narrow_line.color == PALETTE[2]
    fit = fit_figure(_constant_fit(_outlier_noise()))
    assert (fit.panels[0].x.label, fit.panels[0].y.label) == ("x", "signal")
    assert (fit.panels[1].x.label, fit.panels[1].y.label) == ("x", "residual")
    assert fit.description == "Fit of 20 points: data and model above, residuals below"
    water = waterfall([signal, signal])
    assert (water.panels[0].x.label, water.panels[0].y.label) == ("axis", "signal")
    assert (water.panels[0].x.unit, water.panels[0].y.unit) == ("eV", "counts")
    assert water.description == "Waterfall of 2 signals, each shifted by 2.2 counts"
    assert (
        waterfall([signal], x_label="energy", y_label="intensity", target=NARROW).width_mm == 84.0
    )


def test_the_residual_panel_repeats_the_axis_units(g1_fit: FitResult) -> None:
    spec = fit_figure(g1_fit, x_unit="eV", y_unit="counts")
    assert [(p.x.unit, p.y.unit) for p in spec.panels] == [("eV", "counts"), ("eV", "counts")]


def test_the_whole_range_shows_the_model_over_masked_end_points_too() -> None:
    result = _constant_fit(_outlier_noise(), masked=(0, 19))
    spec = fit_figure(result, engine=ScipyEngine(), fitted_range=False)
    assert spec.panels[0].x == spec.panels[1].x
    assert spec.panels[0].x.lo < 0.0
    assert spec.panels[0].x.hi > 19.0


def test_the_fitted_range_leaves_masked_ends_out_and_keeps_a_masked_gap() -> None:
    result = _constant_fit(_outlier_noise(), masked=(0, 1, 2, 10, 18, 19))
    spec = fit_figure(result, engine=ScipyEngine())
    points, model = spec.panels[0].layers[:2]
    assert isinstance(points, Points)
    assert isinstance(model, Line)
    assert points.x == tuple(float(i) for i in range(3, 18) if i != 10)
    assert model.x == tuple(float(i) for i in range(3, 18))
    assert spec.panels[0].x == spec.panels[1].x
    assert spec.panels[0].x.lo > 2.0
    assert spec.panels[0].x.hi < 18.0
    whole = fit_figure(result, engine=ScipyEngine(), fitted_range=False)
    assert spec.panels[1].layers[0] == whole.panels[1].layers[0]


def test_qq_divides_by_sigma_not_multiplies() -> None:
    y = _outlier_noise()
    result = _constant_fit(y, sigma=2.0)
    points = qq_figure(result).panels[0].layers[0]
    assert isinstance(points, Points)
    values = np.asarray(result.request.data.y)
    fitted = values.mean()
    expected = np.sort((values - fitted) / 2.0)
    assert np.asarray(points.y) == pytest.approx(expected, rel=1e-6)


def test_qq_without_sigma_divides_by_the_sample_sd_with_n_minus_one() -> None:
    y = _outlier_noise()
    result = _constant_fit(y)
    points = qq_figure(result).panels[0].layers[0]
    assert isinstance(points, Points)
    residual = np.asarray(result.request.data.y) - np.mean(result.request.data.y)
    expected = np.sort(residual / np.std(residual, ddof=1))
    assert np.asarray(points.y) == pytest.approx(expected, rel=1e-6)
    assert max(abs(r) for r in residual) < 1.0


def test_the_qq_reference_line_covers_outliers_and_is_labelled() -> None:
    result = _constant_fit(_outlier_noise())
    spec = qq_figure(result, target=NARROW)
    points, reference = spec.panels[0].layers
    assert isinstance(points, Points)
    assert isinstance(reference, Line)
    assert points.label == "residuals"
    assert (reference.label, reference.dash) == ("y = x", "dashed")
    assert reference.x[0] <= min(points.y) < min(points.x)
    assert reference.x[1] >= max(points.y) > max(points.x)
    assert (spec.panels[0].x.label, spec.panels[0].y.label) == (
        "theoretical quantile",
        "standardised residual",
    )
    assert spec.width_mm == 84.0
    assert spec.description == "Normal Q-Q plot of 20 standardised residuals"


def test_error_texts_say_what_to_do() -> None:
    x = np.arange(4.0)
    nothing = prepared(x, np.array([1.0, np.nan, 2.0, np.nan]), masked=(1, 3))
    with pytest.raises(FigureBuildError) as caught:
        signal_figure(nothing)
    assert str(caught.value) == (
        "the signal has fewer than two finite points in a row. Next step: "
        "unmask or interpolate the signal, or draw another one."
    )
    with pytest.raises(FigureBuildError) as caught:
        waterfall([raw(x, x), nothing])
    assert str(caught.value).startswith("signal 1 has fewer than two finite points")
    with pytest.raises(FigureBuildError) as caught:
        waterfall([])
    assert str(caught.value) == "the waterfall has no signal. Next step: pass at least one signal."
    other = raw(x, x, axis_unit="nm")
    with pytest.raises(FigureBuildError) as caught:
        waterfall([raw(x, x), other])
    assert str(caught.value) == (
        "the signals have different units: [('eV', 'a.u.'), ('nm', 'a.u.')]. Next step: "
        "convert the signals to one axis and value unit first."
    )
    with pytest.raises(FigureBuildError) as caught:
        waterfall([raw(x, x)], offset=-2.0)
    assert str(caught.value) == (
        "the waterfall offset -2 is not a positive number. Next step: "
        "pass a positive offset in the value unit."
    )
    with pytest.raises(FigureBuildError) as caught:
        qq_figure(_constant_fit(np.full(10, 5.0)))
    assert str(caught.value) == (
        "all residuals are equal, so they have no scale to standardise by. Next step: "
        "check the fit; give sigma to standardise by it."
    )
    with pytest.raises(FigureBuildError) as caught:
        fit_figure(_constant_fit(np.array([5.0, 1.0, 1.0, 1.0]), sigma=1.0, masked=(1, 2, 3)))
    assert str(caught.value) == (
        "only 1 unmasked point(s) are left in the fit. Next step: unmask points to draw the fit."
    )


def _offsets(spec: FigureSpec) -> list[float]:
    return [layer.offset for layer in spec.panels[0].layers if isinstance(layer, Line)]


def test_a_small_offset_and_a_flat_default_follow_the_rule() -> None:
    small = raw((0.0, 1.0, 2.0), (0.0, 0.25, 0.5))
    assert _offsets(waterfall([small, small])) == [0.0, pytest.approx(0.55)]
    flat = raw((0.0, 1.0, 2.0), (3.0, 3.0, 3.0))
    assert _offsets(waterfall([flat, flat])) == [0.0, 1.0]
    assert _offsets(waterfall([small, small], offset=0.5)) == [0.0, 0.5]


def test_waterfall_runs_share_one_colour_and_only_the_first_is_labelled() -> None:
    x = np.arange(6.0)
    gap = prepared(x, np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]), masked=(2,))
    spec = waterfall([gap, raw(x, x), raw(x, x * 2)])
    lines = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]
    assert [line.label for line in lines] == ["trace 1", None, "trace 2", "trace 3"]
    assert [line.color for line in lines] == [PALETTE[0], PALETTE[0], PALETTE[1], PALETTE[2]]
    assert lines[0].transform_label == lines[1].transform_label == "offset 0 a.u."


@pytest.mark.parametrize(
    ("label", "unit", "shown"),
    [
        ("energy (eV)", "eV", "energy"),
        ("energy(eV)  ", "eV", "energy"),
        ("signal (a.u.)", "a.u.", "signal"),
        ("energy (keV)", "eV", "energy (keV)"),
        ("energy (eV) raw", "eV", "energy (eV) raw"),
        ("energy eV", "eV", "energy eV"),
        ("(eV)", "eV", "(eV)"),
        ("energy (eV)", "", "energy (eV)"),
    ],
)
def test_an_axis_label_does_not_repeat_its_unit(label: str, unit: str, shown: str) -> None:
    signal = raw(np.linspace(0.0, 1.0, 5), np.linspace(1.0, 2.0, 5))
    signal = signal.model_copy(update={"axis_unit": unit, "value_unit": unit})
    for spec in (
        signal_figure(signal, x_label=label, y_label=label),
        waterfall([signal, signal], x_label=label, y_label=label),
    ):
        panel = spec.panels[0]
        assert (panel.x.label, panel.x.unit) == (shown, unit)
        assert (panel.y.label, panel.y.unit) == (shown, unit)


def test_a_fit_figure_and_a_series_do_not_repeat_a_unit(g1_fit: FitResult) -> None:
    fit = fit_figure(g1_fit, x_label="energy (eV)", x_unit="eV", y_label="n (au)", y_unit="au")
    assert [panel.x.label for panel in fit.panels] == ["energy", "energy"]
    assert fit.panels[0].y.label == "n"
    series = parameter_series(
        [_item("a", 1.0, 1.0), _item("b", 2.0, 2.0)],
        parameter_label="splitting (eV)",
        parameter_unit="eV",
        condition_label="temperature (K)",
        condition_unit="K",
    )
    assert (series.panels[0].x.label, series.panels[0].y.label) == ("temperature", "splitting")


@pytest.mark.parametrize(
    ("offset", "stated"),
    [
        (3.66481, "3.66"),
        (990.0, "990"),
        (12345.6, "12300"),
        (0.000123456, "0.000123"),
    ],
)
def test_a_waterfall_states_its_offset_with_three_digits(offset: float, stated: str) -> None:
    signal = raw(np.linspace(0.0, 1.0, 5), np.linspace(1.0, 2.0, 5))
    spec = waterfall([signal, signal], offset=offset)
    second = [layer for layer in spec.panels[0].layers if isinstance(layer, Line)][1]
    assert second.transform_label == f"offset {stated} {signal.value_unit}"
    assert second.offset == offset
    assert f"shifted by {stated} " in spec.description


def _sigma(value: float) -> Sigma:
    return Sigma(value=value, method="engine_covariance")


def _item(
    label: str,
    condition: float | None,
    value: float,
    *,
    sigma: Sigma | NoSigma | None = None,
    status: str = "ok",
) -> SeriesItem:
    return SeriesItem.model_validate(
        {
            "label": label,
            "condition": condition,
            "value": value,
            "sigma": _sigma(0.1) if sigma is None else sigma,
            "status": status,
        }
    )


def _series(items: list[SeriesItem]) -> FigureSpec:
    return parameter_series(
        items,
        parameter_label="splitting",
        parameter_unit="eV",
        condition_label="temperature",
        condition_unit="K",
    )


def test_parameter_series_uses_only_existing_layer_kinds() -> None:
    items = [
        _item("c", 300.0, 3.0, sigma=_sigma(0.3)),
        _item("a", 100.0, 1.0, sigma=_sigma(0.1)),
        _item("b", 200.0, 2.0, sigma=_sigma(0.2)),
    ]
    spec = _series(items)
    layers = spec.panels[0].layers
    assert {type(layer) for layer in layers} == {Points}
    points = layers[0]
    assert isinstance(points, Points)
    assert points.x == (100.0, 200.0, 300.0)
    assert points.y == (1.0, 2.0, 3.0)
    assert points.y_err == (0.1, 0.2, 0.3)
    assert (spec.panels[0].x.label, spec.panels[0].x.unit) == ("temperature", "K")
    assert (spec.panels[0].y.label, spec.panels[0].y.unit) == ("splitting", "eV")
    assert validate(spec).ok
    _renders(spec)
    assert figure_digest(_series(list(reversed(items)))) == figure_digest(spec)


def test_parameter_series_shows_failed_and_no_sigma_items() -> None:
    items = [
        _item("r1", 1.0, 10.0),
        _item("r2", 2.0, 11.0, sigma=NoSigma(reason="at_bound")),
        _item("r3", 3.0, 99.0, status="failed"),
        _item("r4", 4.0, 12.0),
    ]
    layers = _series(items).panels[0].layers
    points = [layer for layer in layers if isinstance(layer, Points)]
    notes = [layer for layer in layers if isinstance(layer, Text)]
    with_bar, bare = points
    assert (with_bar.x, with_bar.y, with_bar.y_err) == ((1.0, 4.0), (10.0, 12.0), (0.1, 0.1))
    assert (set(bare.x), set(bare.y), bare.y_err) == ({2.0}, {11.0}, None)
    assert [(note.x, note.y) for note in notes] == [(2.0, 11.0), (3.0, 99.0)]
    assert "r2" in notes[0].text
    assert "at_bound" in notes[0].text
    assert "r3" in notes[1].text
    assert "failed" in notes[1].text
    assert len(layers) == 4


def test_parameter_series_refuses_what_it_cannot_order_or_draw() -> None:
    good = [_item("a", 1.0, 1.0), _item("b", 2.0, 2.0)]
    with pytest.raises(FigureBuildError, match="no items"):
        _series([])
    with pytest.raises(FigureBuildError, match="only 1 item"):
        _series([good[0], _item("f", 3.0, 3.0, status="failed")])


def test_parameter_series_refuses_an_item_without_the_condition_and_orders_by_it() -> None:
    good = [_item("c", 3.0, 30.0), _item("a", 1.0, 10.0), _item("b", 2.0, 20.0)]
    with pytest.raises(FigureBuildError) as caught:
        _series([*good, _item("d", None, 40.0)])
    assert str(caught.value) == (
        "item 'd' has no value of the condition 'temperature', so it has no place on the axis. "
        "Next step: give every item the value of the condition it was measured at."
    )
    # A failed item is still placed by the condition, so it is refused the same way.
    with pytest.raises(FigureBuildError, match=r"item 'e'.*'temperature'"):
        _series([*good, _item("e", None, 50.0, status="failed")])
    # Ordering comes from the condition value alone: not the input order, not the labels.
    points = _series(good).panels[0].layers[0]
    assert isinstance(points, Points)
    assert points.x == (1.0, 2.0, 3.0)
    assert points.y == (10.0, 20.0, 30.0)
    tied = [_item("z", 2.0, 1.0), _item("y", 2.0, 2.0), _item("x", 1.0, 3.0)]
    tied_points = _series(tied).panels[0].layers[0]
    assert isinstance(tied_points, Points)
    assert tied_points.x == (1.0, 2.0, 2.0)
    assert tied_points.y == (3.0, 1.0, 2.0)


def _layers(items: list[SeriesItem]) -> tuple[list[Points], list[Text], FigureSpec]:
    spec = _series(items)
    assert validate(spec).ok
    layers = spec.panels[0].layers
    return (
        [layer for layer in layers if isinstance(layer, Points)],
        [layer for layer in layers if isinstance(layer, Text)],
        spec,
    )


@pytest.mark.parametrize(
    ("with_sigma", "without"), [(2, 0), (0, 2), (1, 1), (2, 1), (1, 2), (3, 2)]
)
def test_a_series_point_without_an_error_has_no_error_bar(with_sigma: int, without: int) -> None:
    items = [_item(f"s{k}", float(k), 10.0 + k) for k in range(with_sigma)]
    items += [
        _item(f"n{k}", 10.0 + k, 20.0 + k, sigma=NoSigma(reason="at_bound")) for k in range(without)
    ]
    points, _, spec = _layers(items)
    barred = {x for layer in points if layer.y_err is not None for x in layer.x}
    bare = {x for layer in points if layer.y_err is None for x in layer.x}
    assert barred == {float(k) for k in range(with_sigma)}
    assert bare == {10.0 + k for k in range(without)}
    assert all(min(layer.y_err) > 0.0 for layer in points if layer.y_err is not None)
    assert len({(layer.color, layer.marker, layer.size) for layer in points}) == 1
    assert [layer.label for layer in points].count("splitting") == 1
    assert points[0].label == "splitting"
    _renders(spec)


def _batch_rows() -> tuple[BatchRow, BatchRow, BatchRow]:
    """Run one spectrum that converges, one whose engine gives up and one that cannot be fitted.

    Returns:
        tuple[BatchRow, BatchRow, BatchRow]: The three rows in that order.
    """
    done = run_batch(items(1), template(), engine=StubEngine())
    gave_up = run_batch(items(1, first=1), template(), engine=StubEngine(success=False))
    lost = run_batch((starved_item("starved"),), template(), engine=StubEngine())
    return done.rows[0], gave_up.rows[0], lost.rows[0]


def test_a_batch_row_becomes_a_series_item() -> None:
    """One row of the table per case.

    | result of the row | engine success | name of a parameter | item |
    |---|---|---|---|
    | yes | yes | yes | ok, the value and sigma of the fit |
    | yes | no | yes | failed, no value |
    | no | - | not checked | failed, no value |
    | yes | yes or no | no | refused |
    """
    done, gave_up, lost = _batch_rows()
    assert done.result is not None
    assert gave_up.result is not None
    assert (gave_up.status, gave_up.result.outcome.success) == ("warning", False)
    assert lost.result is None
    name = done.result.outcome.parameters[0].name
    item = series_item_from_row(done, name, 300.0)
    assert (item.label, item.condition, item.status) == (done.label, 300.0, "ok")
    assert item.value == done.result.outcome.parameters[0].value
    assert item.sigma == done.result.sigmas.of(name).sigma
    for row, at in ((gave_up, 310.0), (lost, None)):
        failed = series_item_from_row(row, name, at)
        assert (failed.label, failed.condition, failed.status) == (row.label, at, "failed")
        assert failed.value is None
        assert failed.sigma == NoSigma(reason="fit_failed")
    for row in (done, gave_up):
        with pytest.raises(FigureBuildError, match=r"no parameter 'peak\.width'.*Next step"):
            series_item_from_row(row, "peak.width", 1.0)


def test_a_failed_batch_row_is_a_note_and_never_a_point() -> None:
    done, gave_up, _ = _batch_rows()
    assert done.result is not None
    name = done.result.outcome.parameters[0].name
    series = [series_item_from_row(done, name, at) for at in (1.0, 2.0)]
    failed = series_item_from_row(gave_up, name, 3.0)
    points, notes, spec = _layers([*series, failed])
    assert {x for layer in points for x in layer.x} == {1.0, 2.0}
    failures = [(note.x, note.text) for note in notes if note.text.endswith("fit failed")]
    assert failures == [(3.0, f"{gave_up.label}: fit failed")]
    assert "2 fitted of 3 items" in spec.description


def test_a_fitted_item_needs_a_value() -> None:
    with pytest.raises(ValueError, match="value"):
        SeriesItem(label="a", condition=1.0, value=None, sigma=_sigma(0.1))


def test_a_failed_item_without_a_value_stands_at_the_bottom_and_moves_no_limit() -> None:
    good = [_item("a", 1.0, 700.0), _item("b", 2.0, 701.0)]
    failed = _item("f", 1.5, 0.0, status="failed").model_copy(update={"value": None})
    plain = _series(good).panels[0]
    panel = _series([*good, failed]).panels[0]
    assert (panel.y.lo, panel.y.hi) == (plain.y.lo, plain.y.hi)
    (note,) = [layer for layer in panel.layers if isinstance(layer, Text)]
    assert panel.y.lo <= note.y < 700.0


def _assert_notes_in_the_axes(spec: FigureSpec) -> None:
    """Draw the figure and require every note inside the axes box, none on another."""
    figure = draw(spec)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    (ax,) = figure.axes
    frame = ax.get_window_extent(canvas.get_renderer())
    boxes = [text.get_window_extent(canvas.get_renderer()) for text in ax.texts]
    assert boxes
    for box in boxes:
        assert box.x0 >= frame.x0
        assert box.x1 <= frame.x1
        assert box.y0 >= frame.y0
        assert box.y1 <= frame.y1
    for one, other in itertools.combinations(boxes, 2):
        assert Bbox.intersection(one, other) is None


@pytest.mark.parametrize("where", ["first", "middle", "last"])
def test_the_notes_of_a_series_stay_inside_the_axes(where: str) -> None:
    at = {"first": 0, "middle": 6, "last": 11}[where]
    items_ = [_item(f"scan_{k:02d}.csv", 100.0 + 10.0 * k, 706.0 + 0.1 * k) for k in range(12)]
    items_[at] = _item(
        f"scan_{at:02d}.csv", 100.0 + 10.0 * at, 706.0 + 0.1 * at, sigma=NoSigma(reason="at_bound")
    )
    _assert_notes_in_the_axes(_series(items_))
    top = _item("scan_top.csv", 100.0 + 10.0 * at, 709.0, sigma=NoSigma(reason="rank_deficient"))
    _assert_notes_in_the_axes(_series([*items_, top]))


def test_the_notes_of_neighbouring_failed_items_do_not_cover_each_other() -> None:
    good = [_item(f"s{k}", float(k), 706.0 + k) for k in range(8)]
    failed = [
        _item(f"scan_{k}.csv", 3.0 + 0.1 * k, 0.0, status="failed").model_copy(
            update={"value": None}
        )
        for k in range(3)
    ]
    _assert_notes_in_the_axes(_series([*good, *failed]))


_MAJOR = GaussianPeak(
    id="major",
    amplitude=ParameterSpec(value=80.0, min=0.0),
    center=ParameterSpec(value=458.4),
    sigma=ParameterSpec(value=1.0, min=0.1),
)
_MINOR = GaussianPeak(
    id="minor",
    amplitude=ParameterSpec(value=1.0, vary=False),
    center=ParameterSpec(value=1.0, vary=False),
    sigma=ParameterSpec(value=1.0, vary=False),
)
_DELTA = 5.7


@pytest.fixture(scope="module")
def doublet_fit() -> FitResult:
    model = FitModel(
        components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)), _MAJOR, _MINOR),
        ties=(
            OffsetTie(target=_MINOR.ref.center, source=_MAJOR.ref.center, delta=_DELTA),
            RatioTie(target=_MINOR.ref.sigma, source=_MAJOR.ref.sigma, factor=1.0),
            AreaRatioTie(target_component="minor", source_component="major", factor=0.5),
        ),
    )
    x = np.linspace(450.0, 472.0, 441)
    peak = 100.0 * np.exp(-((x - 458.8) ** 2) / (2.0 * 0.8**2))
    shifted = 50.0 * np.exp(-((x - 458.8 - _DELTA) ** 2) / (2.0 * 0.8**2))
    y = 5.0 + peak + shifted + np.random.default_rng(SEED).normal(0.0, 1.0, x.size)
    return fit_spectrum(
        FitRequest(model=model, data=FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1"))
    )


def _lines(spec: FigureSpec) -> list[Line]:
    return [layer for layer in spec.panels[0].layers if isinstance(layer, Line)]


def test_fit_figure_draws_one_broken_line_per_component_after_the_model(
    g1_fit: FitResult,
) -> None:
    model, *components = _lines(fit_figure(g1_fit))
    assert model.label == "model"
    assert [line.label for line in components] == ["bg", "g"]
    assert [model.dash, *(line.dash for line in components)] == ["solid", "dashed", "dotted"]
    assert [line.color for line in components] == [PALETTE[2], PALETTE[3]]
    for line in components:
        assert line.x == model.x


def test_the_component_lines_of_a_tied_fit_sum_to_the_model(doublet_fit: FitResult) -> None:
    model, *components = _lines(fit_figure(doublet_fit))
    assert [line.label for line in components] == ["bg", "major", "minor"]
    total = np.sum([np.asarray(line.y) for line in components], axis=0)
    np.testing.assert_allclose(total, model.y, rtol=0.0, atol=1e-9 * max(map(abs, model.y)))
    major, minor = (np.asarray(line.y) for line in components[1:])
    x = np.asarray(model.x)
    assert x[np.argmax(minor)] - x[np.argmax(major)] == pytest.approx(_DELTA, abs=0.06)
    assert minor.max() / major.max() == pytest.approx(0.5, rel=1e-9)


def test_the_component_lines_agree_between_engines(doublet_fit: FitResult) -> None:
    core = _lines(fit_figure(doublet_fit, engine=CoreEngine()))
    oracle = _lines(fit_figure(doublet_fit, engine=ScipyEngine()))
    assert len(core) == len(oracle) == 4
    for ours, theirs in zip(core[1:], oracle[1:], strict=True):
        np.testing.assert_allclose(ours.y, theirs.y, rtol=1e-12, atol=1e-12)


def test_a_one_component_fit_draws_no_component_line(g1: SyntheticSignal) -> None:
    flat = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
    data = FitData(x=g1.axis, y=g1.values, sigma=g1.sigma, axis_unit="1", value_unit="1")
    result = fit_spectrum(FitRequest(model=flat, data=data))
    assert [line.label for line in _lines(fit_figure(result))] == ["model"]


def test_the_component_lines_apply_the_ties_to_stale_tied_values(doublet_fit: FitResult) -> None:
    stale = tuple(
        cell.model_copy(update={"value": 0.0}) if cell.name == qualified(_MINOR, "center") else cell
        for cell in doublet_fit.outcome.parameters
    )
    result = doublet_fit.model_copy(
        update={"outcome": doublet_fit.outcome.model_copy(update={"parameters": stale})}
    )
    fresh = _lines(fit_figure(doublet_fit))
    assert [line.y for line in _lines(fit_figure(result))] == [line.y for line in fresh]


@pytest.mark.parametrize(("count", "size"), [(99, 3.0), (100, 1.4), (401, 1.4)])
def test_the_model_line_is_drawn_over_points_smaller_than_a_dense_row_would_hide(
    count: int, size: float
) -> None:
    x = np.linspace(0.0, 1.0, count)
    data = FitData(x=tuple(x), y=tuple(2.0 + 0.1 * np.sin(9.0 * x)), axis_unit="s", value_unit="V")
    model = FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),))
    spec = fit_figure(fit_spectrum(FitRequest(model=model, data=data), engine=ScipyEngine()))
    points, line = _top(spec)
    residuals = spec.panels[1].layers[0]
    assert isinstance(residuals, Points)
    assert (points.size, residuals.size) == (size, size)
    axes = draw(spec).axes[0]
    drawn = {str(artist.get_label()): artist.get_zorder() for artist in axes.lines}
    (container,) = axes.containers
    assert isinstance(container, ErrorbarContainer)
    assert drawn["model"] > container.lines[0].get_zorder()
    assert line.label == "model"


@pytest.mark.parametrize(
    ("masked", "said"),
    [((), "Fit of 5 points:"), ((1,), "Fit of 4 points, 1 masked point left out:")],
)
def test_the_description_counts_the_masked_points(masked: tuple[int, ...], said: str) -> None:
    fit = _constant_fit(np.array([5.0, 1.0, 1.5, 1.0, 1.2]), sigma=1.0, masked=masked)
    assert fit_figure(fit).description.startswith(said)
