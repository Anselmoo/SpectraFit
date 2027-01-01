"""Parameter correlation lens: corner plot, ellipses, bimodal marginals.

The ensemble is a seeded batch of the scenario G2 (a Gaussian and a Lorentzian 0.75 FWHM apart);
the numbers are checked against numpy and scipy, the figures through their layers.
"""

import functools
import math
import sys

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from spectrafit.assess.lenses.correlation import (
    BIMODALITY_THRESHOLD,
    BimodalityCoefficient,
    CorrelationLensError,
    ParameterEnsemble,
    bimodality_coefficient,
    ellipse,
    ensemble_correlation,
    ensemble_from_table,
    fit_correlation,
)
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.batch import BatchItem, ResultsTable, run_batch
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.project.uncertainty import CorrelationError, Covariance
from spectrafit.show.build import FigureBuildError
from spectrafit.show.corner import corner_figure, correlation_text, ellipse_figure
from spectrafit.show.spec import FigureSpec, Panel, Path, Points, Rect, Text
from spectrafit.synthetic.scenarios import scenario

MEMBERS = 60
G2_MODEL = scenario("G2", replicate=0).spec.model
GAUSS, LORENTZ = G2_MODEL.components[1], G2_MODEL.components[2]
G_AMPLITUDE, G_SIGMA = qualified(GAUSS, "amplitude"), qualified(GAUSS, "sigma")
G_CENTER, L_CENTER = qualified(GAUSS, "center"), qualified(LORENTZ, "center")
GHOST = GaussianPeak(
    id="ghost",
    amplitude=ParameterSpec(value=5.0, min=0.0),
    center=ParameterSpec(value=70.0, vary=False),
    sigma=ParameterSpec(value=3.0, vary=False),
)
GHOST_AMPLITUDE, GHOST_CENTER = qualified(GHOST, "amplitude"), qualified(GHOST, "center")
LAYER_KINDS = {"line", "points", "band", "rect", "rule", "raster", "path", "text"}


@functools.cache
def _g2_batch() -> ResultsTable:
    """Fit seeded replicates of G2 as one batch, started at the truth.

    Returns:
        ResultsTable: The batch.
    """
    items = []
    for r in range(MEMBERS):
        signal = scenario("G2", replicate=r)
        data = FitData(
            x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
        )
        items.append(BatchItem(label=f"g2-{r}", data=data))
    table = run_batch(items, G2_MODEL)
    assert isinstance(table, ResultsTable)
    return table


@functools.cache
def _ghost_fit(seed: int) -> FitResult:
    """Fit a peak plus a fixed-shape ghost peak at a place without signal.

    Returns:
        FitResult: For seed 1 the ghost amplitude ends at its lower bound 0.
    """
    x = np.linspace(0.0, 100.0, 201)
    y = 10.0 + 100.0 * np.exp(-0.5 * ((x - 30.0) / 4.0) ** 2)
    y = y + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=100.0, min=0.0),
                center=ParameterSpec(value=30.0),
                sigma=ParameterSpec(value=4.0, min=0.1),
            ),
            GHOST,
        )
    )
    data = FitData(
        x=tuple(map(float, x)),
        y=tuple(map(float, y)),
        sigma=(1.0,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=model, data=data))


def _panel_of(figure: FigureSpec, x_label: str, y_label: str) -> Panel:
    """Find the panel with the given axis labels.

    Returns:
        Panel: The panel.
    """
    found = [p for p in figure.panels if p.x.label == x_label and p.y.label == y_label]
    assert len(found) == 1
    return found[0]


def test_corner_plot_of_a_two_peak_ensemble_shows_the_amplitude_width_sign() -> None:
    table = _g2_batch()
    ensemble = ensemble_from_table(table)
    lens = ensemble_correlation(ensemble)
    samples = ensemble.array()
    i, j = ensemble.names.index(G_SIGMA), ensemble.names.index(G_AMPLITUDE)
    r, _ = stats.pearsonr(samples[:, j], samples[:, i])
    assert lens.matrix[i][j] == pytest.approx(float(r), rel=1e-9)
    linearised = []
    for row in table.rows:
        assert row.result is not None
        cov = row.result.uncertainty.covariance
        assert isinstance(cov, Covariance)
        a, b = cov.names.index(G_AMPLITUDE), cov.names.index(G_SIGMA)
        entry = cov.matrix[a][b]
        assert entry is not None
        linearised.append(entry)
    known_sign = math.copysign(1.0, float(np.mean(linearised)))
    assert math.copysign(1.0, float(r)) == known_sign
    assert abs(r) > 0.3
    figure = corner_figure(ensemble, lens)
    panel = _panel_of(figure, G_AMPLITUDE, G_SIGMA)
    texts = [layer for layer in panel.layers if isinstance(layer, Text)]
    points = [layer for layer in panel.layers if isinstance(layer, Points)]
    assert [t.text for t in texts] == [correlation_text(lens.matrix[i][j])]
    assert texts[0].text.startswith("r = +" if known_sign > 0 else "r = -")
    assert len(points) == 1
    assert len(points[0].x) == MEMBERS


def test_corner_and_ellipse_figures_use_only_the_existing_layer_kinds() -> None:
    ensemble = ensemble_from_table(_g2_batch())
    corner = corner_figure(ensemble, ensemble_correlation(ensemble))
    ellipses = ellipse_figure(fit_correlation(_ghost_fit(0)))
    kinds = {
        layer.kind for figure in (corner, ellipses) for p in figure.panels for layer in p.layers
    }
    assert kinds <= LAYER_KINDS
    assert {"rect", "points", "text", "path"} <= kinds
    size = len(ensemble.names)
    assert len(corner.panels) == size * (size + 1) // 2
    diagonal = [p for p in corner.panels if isinstance(p.layers[0], Rect)]
    assert len(diagonal) == size


def test_a_single_fit_gets_the_correlation_matrix_and_ellipses_of_its_covariance() -> None:
    result = _ghost_fit(0)
    lens = fit_correlation(result)
    cov = result.uncertainty.covariance
    assert isinstance(cov, Covariance)
    matrix = np.asarray(cov.matrix, dtype=np.float64)
    sd = np.sqrt(np.diag(matrix))
    expected = matrix / np.outer(sd, sd)
    assert lens.names == cov.names
    np.testing.assert_allclose(np.asarray(lens.matrix, dtype=np.float64), expected, rtol=1e-12)
    size = len(cov.names)
    assert len(lens.ellipses) == size * (size - 1) // 2
    assert lens.flags == ()
    for shape in lens.ellipses:
        a, b = cov.names.index(shape.x_name), cov.names.index(shape.y_name)
        block = matrix[np.ix_([a, b], [a, b])]
        assert sorted([shape.semi_minor**2, shape.semi_major**2]) == pytest.approx(
            sorted(np.linalg.eigvalsh(block)), rel=1e-9
        )
        x, y = shape.outline()
        offsets = np.stack([np.asarray(x) - shape.x_centre, np.asarray(y) - shape.y_centre])
        radii = np.einsum("in,ij,jn->n", offsets, np.linalg.inv(block), offsets)
        np.testing.assert_allclose(radii, 1.0, rtol=1e-9)
    figure = ellipse_figure(lens)
    paths = [layer for p in figure.panels for layer in p.layers if isinstance(layer, Path)]
    assert len(paths) == len(lens.ellipses)
    assert all(path.closed for path in paths)


def test_a_parameter_without_sigma_is_flagged_and_gets_no_ellipse() -> None:
    lens = fit_correlation(_ghost_fit(1))
    reasons = {entry.name: entry.reason for entry in lens.no_sigma}
    assert reasons[GHOST_AMPLITUDE] == "at_bound"
    assert reasons[GHOST_CENTER] == "fixed"
    assert lens.flags == ("NO_SIGMA",)
    assert GHOST_AMPLITUDE not in lens.names
    drawn = {name for e in lens.ellipses for name in (e.x_name, e.y_name)}
    assert drawn.isdisjoint(reasons)
    fixed_only = fit_correlation(_ghost_fit(0))
    assert fixed_only.flags == ()


def test_a_fit_without_covariance_is_flagged_and_has_no_ellipse_figure() -> None:
    result = _ghost_fit(0)
    frozen = result.request.model.model_copy(
        update={
            "components": tuple(
                component.model_copy(
                    update={
                        name: spec.model_copy(update={"vary": False})
                        for name, spec in component
                        if isinstance(spec, ParameterSpec)
                    }
                )
                for component in result.request.model.components
            )
        }
    )
    fixed = fit_spectrum(FitRequest(model=frozen, data=result.request.data))
    lens = fit_correlation(fixed)
    assert lens.flags[0] == "NO_COVARIANCE"
    assert lens.no_covariance is not None
    assert lens.ellipses == ()
    with pytest.raises(FigureBuildError, match="no covariance ellipse"):
        ellipse_figure(lens)


def _swapped(ensemble: ParameterEnsemble, every: int) -> ParameterEnsemble:
    """Swap the two peak centres in every ``every``-th member, as a label switch would.

    Returns:
        ParameterEnsemble: The same members with the centres exchanged in some of them.
    """
    g, lo = ensemble.names.index(G_CENTER), ensemble.names.index(L_CENTER)
    rows = []
    for k, row in enumerate(ensemble.samples):
        values = list(row)
        if k % every == 0:
            values[g], values[lo] = values[lo], values[g]
        rows.append(tuple(values))
    return ensemble.model_copy(update={"samples": tuple(rows)})


def test_a_label_switched_marginal_is_flagged_bimodal() -> None:
    ensemble = ensemble_from_table(_g2_batch())
    clean = ensemble_correlation(ensemble)
    assert G_CENTER not in clean.bimodal
    switched = ensemble_correlation(_swapped(ensemble, 2))
    assert {G_CENTER, L_CENTER} <= set(switched.bimodal)
    figure = corner_figure(_swapped(ensemble, 2), switched)
    notes = [layer.text for p in figure.panels for layer in p.layers if isinstance(layer, Text)]
    assert notes.count("bimodal") == len(switched.bimodal)


def test_bimodality_coefficient_equals_the_formula_on_scipys_moments() -> None:
    values = np.random.default_rng(5).gamma(2.0, size=80)
    ours = bimodality_coefficient(values)
    assert ours is not None
    g = float(stats.skew(values, bias=False))
    k = float(stats.kurtosis(values, bias=False))
    n = values.size
    expected = (g**2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    assert ours.value == pytest.approx(expected, rel=1e-10)
    assert ours.skewness == pytest.approx(g, rel=1e-10)
    assert ours.excess_kurtosis == pytest.approx(k, rel=1e-10)


def test_unimodal_ensembles_are_rarely_flagged_bimodal() -> None:
    rng = np.random.default_rng(13)
    flagged = 0
    for _ in range(400):
        coefficient = bimodality_coefficient(
            rng.normal(size=MEMBERS), threshold=BIMODALITY_THRESHOLD
        )
        assert coefficient is not None
        flagged += coefficient.bimodal
    assert flagged <= 0.05 * 400


def _two_point(n: int) -> list[float]:
    """Return ``n`` values, half at -1 and half at +1 (``n`` even), or one more at +1 (odd).

    The skewness is zero for even ``n``.

    Returns:
        list[float]: The sample.
    """
    return [-1.0] * (n // 2) + [1.0] * (n - n // 2)


def _even_two_point_coefficient(n: int) -> float:
    """Return Sarle's coefficient of ``n`` values split evenly between -1 and +1.

    With ``g = 0`` and ``k = -2 (n - 1) / (n - 3)`` the formula reduces to
    ``(n - 2)(n - 3) / ((n - 1)(n + 1))``.

    Returns:
        float: The coefficient.
    """
    return (n - 2) * (n - 3) / ((n - 1) * (n + 1))


def test_the_default_bimodality_threshold_is_five_ninths() -> None:
    assert BIMODALITY_THRESHOLD == 5.0 / 9.0
    coefficient = bimodality_coefficient(_two_point(10))
    assert coefficient is not None
    assert coefficient.threshold == 5.0 / 9.0


@pytest.mark.parametrize(("n", "bimodal"), [(8, False), (10, True)])
def test_the_default_flag_flips_at_five_ninths(n: int, *, bimodal: bool) -> None:
    coefficient = bimodality_coefficient(_two_point(n))
    assert coefficient is not None
    assert coefficient.value == pytest.approx(_even_two_point_coefficient(n), rel=1e-12)
    assert (coefficient.value > 5.0 / 9.0) is bimodal
    assert coefficient.bimodal is bimodal


@pytest.mark.parametrize(("n", "flagged"), [(8, False), (10, True)])
def test_the_ensemble_lens_flags_a_marginal_at_the_default_five_ninths(
    n: int, *, flagged: bool
) -> None:
    ensemble = ParameterEnsemble(
        source="batch",
        names=("p",),
        labels=tuple(f"m{i}" for i in range(n)),
        samples=tuple((v,) for v in _two_point(n)),
    )
    assert (ensemble_correlation(ensemble).bimodal == ("p",)) is flagged


def test_a_flag_that_does_not_follow_from_the_value_is_refused() -> None:
    with pytest.raises(ValidationError, match="value > threshold"):
        BimodalityCoefficient(
            value=0.9, skewness=0.0, excess_kurtosis=-1.5, threshold=5 / 9, bimodal=False
        )


def test_a_batch_with_too_few_ok_rows_is_refused() -> None:
    table = _g2_batch()
    few = table.model_copy(update={"rows": table.rows[:3]})
    with pytest.raises(CorrelationLensError, match="only 3"):
        ensemble_from_table(few)


def test_a_corner_plot_refuses_a_lens_of_another_ensemble() -> None:
    ensemble = ensemble_from_table(_g2_batch())
    other = ensemble.model_copy(
        update={"samples": ensemble.samples[:-1], "labels": ensemble.labels[:-1]}
    )
    with pytest.raises(FigureBuildError, match="not of this ensemble"):
        corner_figure(ensemble, ensemble_correlation(other))


def test_the_histogram_of_a_marginal_without_spread_spans_one_unit_around_its_value() -> None:
    ensemble = ParameterEnsemble(
        source="batch",
        names=("fixed", "free"),
        labels=tuple(f"m{i}" for i in range(6)),
        samples=tuple((3.0, float(i)) for i in range(6)),
    )
    figure = corner_figure(ensemble, ensemble_correlation(ensemble))
    panel = _panel_of(figure, "fixed", "members")
    (bars,) = [layer for layer in panel.layers if isinstance(layer, Rect)]
    assert (bars.x0[0], bars.x1[-1]) == (2.5, 3.5)


def _rescaled(scales: dict[int, float]) -> tuple[FitResult, Covariance]:
    """Rescale rows and columns of the ghost fit's covariance, rebuilt through validation.

    A unit change rescales a parameter's row and column of the covariance and leaves every
    correlation alone. Scales are critical where a product of two variances fails: near 1e-300
    ``sqrt(var_x * var_y)`` underflows to 0 (a ZeroDivisionError in the ellipse), near 1e+200 it
    overflows (correlation 0). A subnormal variance has lost its relative precision, so its row and
    column are None, as for a zero variance, and it gets no ellipse.

    Args:
        scales (dict[int, float]): Factor by row index; other rows keep factor 1.

    Returns:
        tuple[FitResult, Covariance]: The rebuilt result and the original covariance.
    """
    result = _ghost_fit(0)
    cov = result.uncertainty.covariance
    assert isinstance(cov, Covariance)
    size = len(cov.names)
    factor = [scales.get(k, 1.0) for k in range(size)]
    matrix = [
        [None if v is None else v * factor[i] * factor[j] for j, v in enumerate(row)]
        for i, row in enumerate(cov.matrix)
    ]
    body = result.model_dump()
    body["uncertainty"]["covariance"] = {"names": list(cov.names), "matrix": matrix}
    return FitResult.model_validate(body), cov


def _as_array(matrix: tuple[tuple[float | None, ...], ...]) -> np.ndarray:
    return np.asarray([[math.nan if v is None else v for v in row] for row in matrix])


@pytest.mark.parametrize("scale", [1e-150, 1e100])
def test_a_unit_change_of_two_parameters_keeps_every_correlation_and_ellipse(
    scale: float,
) -> None:
    rescaled, cov = _rescaled({1: scale, 2: scale})
    original = fit_correlation(_ghost_fit(0))
    lens = fit_correlation(rescaled)
    assert lens.names == cov.names
    np.testing.assert_allclose(
        _as_array(lens.matrix), _as_array(original.matrix), rtol=1e-12, atol=1e-15
    )
    assert len(lens.ellipses) == len(original.ellipses)
    for got, want in zip(lens.ellipses, original.ellipses, strict=True):
        assert got.correlation == pytest.approx(want.correlation, rel=1e-12, abs=1e-15)


def test_a_subnormal_variance_gets_no_correlation_and_no_ellipse() -> None:
    rescaled, cov = _rescaled({1: 1e-160})
    variance = rescaled.uncertainty.covariance
    assert isinstance(variance, Covariance)
    tiny = variance.matrix[1][1]
    assert tiny is not None
    assert 0.0 < tiny < sys.float_info.min
    lens = fit_correlation(rescaled)
    original = fit_correlation(_ghost_fit(0))
    size = len(cov.names)
    for i in range(size):
        for j in range(size):
            if 1 in (i, j):
                assert lens.matrix[i][j] is None
            else:
                assert lens.matrix[i][j] == original.matrix[i][j]
    drawn = {(e.x_name, e.y_name) for e in lens.ellipses}
    assert len(drawn) == (size - 1) * (size - 2) // 2
    assert all(cov.names[1] not in pair for pair in drawn)


def test_the_smallest_normal_variance_still_gets_its_correlations() -> None:
    result = _ghost_fit(0)
    cov = result.uncertainty.covariance
    assert isinstance(cov, Covariance)
    first = cov.matrix[1][1]
    assert first is not None
    scale = math.sqrt(sys.float_info.min / first) * (1.0 + 1e-6)
    rescaled, _ = _rescaled({1: scale})
    lens = fit_correlation(rescaled)
    assert all(v is not None for row in lens.matrix for v in row)
    assert len(lens.ellipses) == len(fit_correlation(result).ellipses)


@pytest.mark.parametrize("variance", [1e-300, 1e200])
def test_an_ellipse_gets_the_correlation_of_its_block_at_any_normal_scale(
    variance: float,
) -> None:
    shape = ellipse("a", "b", 0.0, 0.0, (variance, variance, 0.5 * variance))
    assert shape.correlation == pytest.approx(0.5, rel=1e-15)
    assert shape.semi_major == pytest.approx(math.sqrt(1.5 * variance), rel=1e-15)
    assert shape.semi_minor == pytest.approx(math.sqrt(0.5 * variance), rel=1e-15)


def test_an_ellipse_of_a_block_that_is_not_a_covariance_is_refused() -> None:
    """|r| = 2 is no rounding: the block is refused, not clamped to 1."""
    with pytest.raises(CorrelationError, match="correlation of 2, beyond"):
        ellipse("a", "b", 0.0, 0.0, (1.0, 1.0, 2.0))


def test_an_ellipse_at_the_rounding_limit_is_clamped() -> None:
    shape = ellipse("a", "b", 0.0, 0.0, (1.0, 1.0, -(1.0 + 1e-13)))
    assert shape.correlation == -1.0


def test_an_ellipse_with_a_subnormal_variance_is_refused() -> None:
    below = math.nextafter(sys.float_info.min, 0.0)
    with pytest.raises(CorrelationError, match="variance of 'b' is below"):
        ellipse("a", "b", 0.0, 0.0, (1.0, below, 0.0))
