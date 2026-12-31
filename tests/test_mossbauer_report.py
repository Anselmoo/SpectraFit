"""Several site models of one 57Fe spectrum, Voigt sextets and the constant behind a field.

Every spectrum is synthetic with invented numbers, built from numpy and scipy, never from
`spectrafit.model.mossbauer`.
"""

from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.special import voigt_profile

from spectrafit.fitting import FitData, FitRequest, default_engine, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import apply_ties, component_by_id, parameter_specs, qualified
from spectrafit.model.mossbauer import (
    FIELD_CONVERSION,
    WIDTH_MIN,
    Doublet,
    HeldWidth,
    MossbauerModel,
    Sextet,
)
from spectrafit.model.templates.techniques import ALPHA_IRON_SEXTET
from spectrafit.modules import technique_module
from spectrafit.modules.mossbauer_sites import (
    Decomposition,
    DecompositionReport,
    HyperfineField,
    MossbauerError,
    SiteValue,
    _line_width,
    _noise_at,
    _rescales,
    compare_decompositions,
    read_sites,
    render_decompositions_markdown,
    render_sites_markdown,
)
from spectrafit.project.session import init_project, open_project
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.report.experiment import ExperimentRow
from spectrafit.report.methods_facts import methods_facts
from spectrafit.steps.paths import PathPolicy

type Vector = npt.NDArray[np.float64]

X: Final = np.linspace(-9.0, 9.0, 400)
NOISE: Final = 4e-4
OUTER: Final = 0.32122  # mm/s per tesla between lines 1 and 6, from the moments by hand
RATIOS: Final = (-1.0, -0.57893, -0.15786, 0.15786, 0.57893, 1.0)
SIGNS: Final = (1.0, -1.0, -1.0, -1.0, -1.0, 1.0)
DEPTHS: Final = (1.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def lorentzians(centers: tuple[float, ...], depth: float, width: float) -> Vector:
    """Add up lines of equal depth.

    Returns:
        Vector: The absorption over `X`.
    """
    return np.sum([depth / (1.0 + ((X - c) / (0.5 * width)) ** 2) for c in centers], axis=0)


def voigt_sextet(field: float, shift: float, epsilon: float, depth: float) -> Vector:
    """Draw a sextet of Voigt lines, Lorentzian width 0.3 and Gaussian width 0.4 mm/s.

    Returns:
        Vector: The absorption over `X`; ``depth`` is that of line 1.
    """
    deviation = 0.4 / 2.3548200450309493
    top = voigt_profile(0.0, deviation, 0.15)
    total = np.zeros(X.size)
    for ratio, sign, weight in zip(RATIOS, SIGNS, DEPTHS, strict=True):
        center = shift + 0.5 * OUTER * field * ratio + sign * epsilon
        total += depth * weight * voigt_profile(X - center, deviation, 0.15) / top
    return total


def data_of(absorption: Vector, seed: int, sigma: float = NOISE) -> FitData:
    """Put an absorption below a baseline of 1 and add noise.

    Returns:
        FitData: The spectrum with its sigma.
    """
    y = 1.0 - absorption + np.random.default_rng(seed).normal(0.0, sigma, X.size)
    return FitData(
        x=tuple(X.tolist()),
        y=tuple(y.tolist()),
        sigma=(sigma,) * X.size,
        axis_unit="mm/s",
        value_unit="1",
    )


def decomposed(name: str, data: FitData, *sites: Doublet | Sextet) -> Decomposition:
    """Fit a set of sites.

    Returns:
        Decomposition: The model with its fit.
    """
    model = MossbauerModel(sites=sites, baseline=1.0)
    fit = fit_spectrum(FitRequest(model=model.fit_model(), data=data))
    return Decomposition(name=name, model=model, fit=fit)


def doublet(name: str, shift: float, splitting: float) -> Doublet:
    """Give a doublet with the width and depth of `crossed`.

    Returns:
        Doublet: The start values.
    """
    return Doublet(
        id=name, isomer_shift=shift, quadrupole_splitting=splitting, linewidth=0.3, depth=0.02
    )


SEXTET: Final = Sextet(
    id="ox",
    isomer_shift=0.35,
    hyperfine_field=40.0,
    quadrupole_shift=0.05,
    linewidth=0.3,
    gaussian_width=0.4,
    depth=0.03,
)


@pytest.fixture(scope="module")
def crossed() -> FitData:
    """Four lines of equal depth and width, which pair into two doublets in two ways, a sextet.

    Returns:
        FitData: Lines at -0.8, 0.1, 0.9 and 2.0 mm/s, and a Voigt sextet of 40 T.
    """
    lines = lorentzians((-0.8, 0.1, 0.9, 2.0), 0.02, 0.3)
    return data_of(lines + voigt_sextet(40.0, 0.35, 0.05, 0.03), 11)


@pytest.fixture(scope="module")
def nested(crossed: FitData) -> Decomposition:
    """Pair the outer two lines and the inner two.

    Returns:
        Decomposition: Shifts 0.6 and 0.5 mm/s.
    """
    return decomposed("nested", crossed, SEXTET, doublet("a", 0.6, 2.8), doublet("b", 0.5, 0.8))


@pytest.fixture(scope="module")
def apart(crossed: FitData) -> Decomposition:
    """Pair the first two lines and the last two.

    Returns:
        Decomposition: Shifts -0.35 and 1.45 mm/s.
    """
    return decomposed("apart", crossed, SEXTET, doublet("a", -0.35, 0.9), doublet("b", 1.45, 1.1))


@pytest.fixture(scope="module")
def report(nested: Decomposition, apart: Decomposition) -> DecompositionReport:
    """Compare both.

    Returns:
        DecompositionReport: Nested first.
    """
    return compare_decompositions((nested, apart))


def test_two_models_of_one_spectrum_are_reported_as_not_unique(
    report: DecompositionReport, nested: Decomposition, apart: Decomposition
) -> None:
    """Two decompositions that fit alike: the report says so and gives the sites of both."""
    assert report.unique is False
    assert report.conclusion.startswith("The decomposition is not unique: 2 site models")
    assert "not the true model" in report.conclusion
    assert [model.name for model in report.models] == ["nested", "apart"]
    # the ties of the two pairings differ by four conditions the drawn lines meet, so chi-squared
    # differs by the noise of a few degrees of freedom: the spectrum cannot choose
    first, second = report.statistics.rows
    assert first.chi2 is not None
    assert second.chi2 is not None
    assert abs(first.chi2 - second.chi2) < 10.0
    assert first.n_free == second.n_free
    shifts = [[site.isomer_shift.value for site in model.reading.sites] for model in report.models]
    np.testing.assert_allclose(shifts[0], [0.35, 0.6, 0.5], atol=0.02)
    np.testing.assert_allclose(shifts[1], [0.35, -0.35, 1.45], atol=0.02)
    # the order given is no statement: turned round, both keep their numbers
    turned = compare_decompositions((apart, nested))
    assert turned.models == report.models[::-1]
    assert turned.conclusion == report.conclusion
    with pytest.raises(ValidationError):
        DecompositionReport.model_validate({**report.model_dump(), "unique": True})


def test_the_area_shares_are_those_of_the_drawn_lines(report: DecompositionReport) -> None:
    """Shares from the closed areas: a Voigt line has its depth over the density at its centre."""
    per_depth = 1.0 / voigt_profile(0.0, 0.4 / 2.3548200450309493, 0.15)
    sextet = 0.03 * sum(DEPTHS) * per_depth
    pair = 2.0 * 0.02 * np.pi * 0.15
    expected = np.array([sextet, pair, pair]) / (sextet + 2.0 * pair)
    for model in report.models:
        assert model.shares is not None
        assert [share.site for share in model.shares] == ["ox", "a", "b"]
        shares = [share.share for share in model.shares]
        assert sum(shares) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(shares, expected, atol=0.02)


def test_a_much_worse_model_is_compared_and_not_dropped(
    crossed: FitData, nested: Decomposition
) -> None:
    """One doublet left out: the criterion shows it, and the conclusion stays the same."""
    poor = decomposed("poor", crossed, SEXTET, doublet("a", 0.6, 2.8))
    report = compare_decompositions((poor, nested))
    assert report.unique is False
    assert "not unique" in report.conclusion
    worse, better = report.statistics.rows
    assert worse.delta_aic is not None
    assert worse.delta_aic > 100.0
    assert better.delta_aic == 0.0
    text = render_decompositions_markdown(report)
    assert text.index("| poor |") < text.index("| nested |")
    assert "best" not in text


def test_a_model_without_a_criterion_is_listed_with_its_reason(
    report: DecompositionReport,
) -> None:
    """The row has dashes, the reason stands below the table, and a pipe in a name is escaped."""
    first, second = report.statistics.rows
    row = ExperimentRow(name=second.name, reason="no check")
    statistics = report.statistics.model_copy(update={"rows": (first, row)})
    named = report.models[0].model_copy(update={"name": "a|b"})
    changed = report.model_copy(
        update={"statistics": statistics, "models": (named, report.models[1])}
    )
    lines = render_decompositions_markdown(changed).splitlines()
    assert any(line.startswith("| a\\|b | 3 | 15 | ") for line in lines)
    place = lines.index("| apart | 3 | 0 | - | - | - |")
    assert lines[place + 1 : place + 3] == ["", "- apart: no check"]


def test_shares_need_lines_that_point_down(crossed: FitData) -> None:
    """A free line that fits a peak has a negative area, so the model gets no shares."""
    y = np.array(crossed.y) + 2.0 * lorentzians((-6.42 + 0.35 + 0.05,), 0.03, 0.5)
    data = crossed.model_copy(update={"y": tuple(y.tolist())})
    free = SEXTET.model_copy(update={"intensities": "free"})
    sites = (doublet("a", 0.6, 2.8), doublet("b", 0.5, 0.8))
    up = decomposed("up", data, free, *sites)
    down = decomposed("down", data, SEXTET, *sites)
    report = compare_decompositions((up, down))
    assert report.models[0].shares is None
    assert report.models[1].shares is not None
    assert "%" not in render_sites_markdown(report.models[0].reading, report.models[0].shares)


def test_fits_that_are_no_alternatives_are_refused(
    crossed: FitData, nested: Decomposition, apart: Decomposition
) -> None:
    """One model, one model twice, other data, one name twice, and a fit of another model."""
    with pytest.raises(MossbauerError, match="needs two site models"):
        compare_decompositions(())
    with pytest.raises(MossbauerError, match="needs two site models"):
        compare_decompositions((nested,))
    again = nested.model_copy(update={"name": "again"})
    with pytest.raises(MossbauerError, match="same site model"):
        compare_decompositions((nested, apart, again))
    shifted = crossed.model_copy(update={"y": (crossed.y[0] + 1e-6, *crossed.y[1:])})
    other = decomposed("other", shifted, SEXTET, doublet("a", 0.6, 2.8))
    with pytest.raises(MossbauerError, match="different data"):
        compare_decompositions((nested, other))
    namesake = apart.model_copy(update={"name": "nested"})
    with pytest.raises(MossbauerError, match="same name"):
        compare_decompositions((nested, namesake))
    mixed = apart.model_copy(update={"fit": nested.fit})
    with pytest.raises(MossbauerError, match="not a fit of these sites"):
        compare_decompositions((nested, mixed))


def test_every_field_is_shown_with_its_constant(
    report: DecompositionReport, nested: Decomposition
) -> None:
    """The typed value, the tables of one reading and of a comparison all carry the constant."""
    assert pytest.approx(1.0 / OUTER, rel=1e-5) == FIELD_CONVERSION.tesla_per_mm_s
    field = read_sites(nested.fit, nested.model).sites[0].hyperfine_field
    assert field is not None
    assert field.conversion == FIELD_CONVERSION
    values = {p.name: p.value for p in nested.fit.outcome.parameters}
    outer = [component_by_id(nested.model.fit_model(), line) for line in ("ox_1", "ox_6")]
    low, high = (values[qualified(line, "center")] for line in outer)
    distance = high - low
    assert field.value == pytest.approx(distance * field.conversion.tesla_per_mm_s, rel=1e-12)
    with pytest.raises(ValidationError, match="conversion"):
        HyperfineField.model_validate(field.model_dump(exclude={"conversion"}))

    text = render_sites_markdown(report.models[0].reading)
    whole = render_decompositions_markdown(report)
    row = next(line for line in text.splitlines() if line.startswith("| ox |"))
    assert " T at 3.1131 T/(mm/s) |" in row
    assert whole.count(" T at 3.1131 T/(mm/s)") == whole.count("| ox |") == 2
    assert f"- field constant: {FIELD_CONVERSION.source}" in text
    assert "- uncalibrated_isomer_shift: " in text

    doublets = nested.model.sites[1:]
    only = decomposed("only", nested.fit.request.data, *doublets)
    assert "field constant" not in render_sites_markdown(read_sites(only.fit, only.model))


def test_the_constant_is_a_fact_for_the_methods_section(tmp_path: Path) -> None:
    """The methods facts name value, unit, method and source, and so does the example's text."""
    init_project(tmp_path)
    facts = methods_facts(open_project(tmp_path, policy=PathPolicy.LOCATE))
    (constant,) = facts.constants
    assert constant.value == FIELD_CONVERSION.tesla_per_mm_s
    assert (constant.unit, constant.source) == ("T/(mm/s)", FIELD_CONVERSION.source)
    assert constant.method_id in facts.method_ids
    iron = next(e for e in technique_module("mossbauer").example_data if e.name == "alpha_iron")
    assert "33.04 T (3.1131 T/(mm/s))" in iron.summary
    assert "33.04 T (3.1131 T/(mm/s))" in ALPHA_IRON_SEXTET.description


def test_a_voigt_sextet_equals_the_scipy_sum_and_its_fit_recovers_the_truth() -> None:
    """The curve to 1e-4 of the depth, the limit of the typed positions, then all quantities."""
    clean = voigt_sextet(40.0, 0.35, 0.05, 0.03)
    model = MossbauerModel(sites=(SEXTET,), baseline=1.0).fit_model()
    starts = {name: spec.value for name, spec in parameter_specs(model)}
    ours = 1.0 - default_engine().evaluate(model, data_of(clean, 0), starts)
    np.testing.assert_allclose(ours, clean, rtol=0.0, atol=1e-4 * 0.03)

    start = SEXTET.model_copy(
        update={"hyperfine_field": 39.7, "linewidth": 0.35, "gaussian_width": 0.3}
    )
    fitted = decomposed("voigt", data_of(clean, 5, 1e-4), start)
    (site,) = read_sites(fitted.fit, fitted.model).sites
    assert site.hyperfine_field is not None
    assert site.gaussian_width is not None
    assert site.quadrupole_shift is not None
    for value, truth in (
        (site.isomer_shift, 0.35),
        (site.hyperfine_field, 40.0),
        (site.quadrupole_shift, 0.05),
        (site.linewidth, 0.3),
        (site.gaussian_width, 0.4),
    ):
        assert isinstance(value.sigma, Sigma)
        assert abs(value.value - truth) <= 4.0 * value.sigma.value


def _voigt_fit(*held: HeldWidth) -> tuple[FitResult, MossbauerModel]:
    site = SEXTET.model_copy(update={"fixed_widths": held})
    found = decomposed("voigt", data_of(voigt_sextet(40.0, 0.35, 0.05, 0.03), 7), site)
    return found.fit, found.model


def test_the_width_of_a_voigt_line_is_that_of_the_engine() -> None:
    """Value to 2e-4 and error to 1 % of the engine's own derived width."""
    fit, model = _voigt_fit()
    assert _rescales(model)
    entry = fit.outcome.derived_entry("ox_1", "fwhm")
    assert entry is not None
    assert entry.engine_sigma is not None
    assert fit.sigmas.factor is not None
    width = _line_width(fit, "ox_1")
    assert width.value == pytest.approx(entry.value, rel=3e-4)
    assert width.error == pytest.approx(entry.engine_sigma * fit.sigmas.factor, rel=1e-2)


def test_a_voigt_line_is_measured_on_three_points_within_its_whole_half_width() -> None:
    """Two unmasked points within half the full width are too few, however many lie beyond."""
    fit, model = _voigt_fit()
    values = {p.name: p.value for p in fit.outcome.parameters}
    line = component_by_id(model.fit_model(), "ox_1")
    half = 0.5 * _line_width(fit, "ox_1").value
    assert half == pytest.approx(0.29, abs=0.02)
    within = np.flatnonzero(np.abs(X - values[qualified(line, "center")]) <= half).tolist()
    for left, noise in ((2, None), (3, NOISE)):
        data = fit.request.data.model_copy(update={"masked": tuple(within[left:])})
        request = fit.request.model_copy(update={"data": data})
        assert _noise_at(fit.model_copy(update={"request": request}), "ox_1") == noise


@pytest.mark.parametrize(
    "held",
    [("linewidth",), ("gaussian_width",), ("linewidth", "gaussian_width")],
    ids=["Lorentzian", "Gaussian", "both"],
)
def test_a_held_width_keeps_its_value_and_has_no_sigma(held: tuple[HeldWidth, ...]) -> None:
    """The held part reads ``fixed``; the free one keeps a sigma, and so does the whole width."""
    fit, model = _voigt_fit(*held)
    (site,) = read_sites(fit, model).sites
    parts: dict[HeldWidth, SiteValue | None] = {
        "linewidth": site.linewidth,
        "gaussian_width": site.gaussian_width,
    }
    for name, start in (("linewidth", 0.3), ("gaussian_width", 0.4)):
        part = parts[name]
        assert part is not None
        if name in held:
            assert part.value == pytest.approx(start, rel=1e-12)
            assert part.sigma == NoSigma(reason="fixed")
        else:
            assert isinstance(part.sigma, Sigma)
    assert not _rescales(model), "a held width does not follow a calibrated axis"
    error = _line_width(fit, "ox_1").error
    assert error is not None
    assert (error == 0.0) == (len(held) == 2)


def test_a_lorentzian_sextet_can_hold_its_width() -> None:
    """Without a Gaussian part the lines stay Lorentzians and the reading has no Gaussian width."""
    site = SEXTET.model_copy(update={"gaussian_width": None, "fixed_widths": ("linewidth",)})
    found = decomposed("held", data_of(voigt_sextet(40.0, 0.35, 0.05, 0.03), 7), site)
    assert {c.kind for c in found.model.fit_model().components} == {"lorentzian", "constant"}
    (read,) = read_sites(found.fit, found.model).sites
    assert read.gaussian_width is None
    assert read.linewidth.value == pytest.approx(0.3, rel=1e-12)
    assert read.linewidth.sigma == NoSigma(reason="fixed")


def test_the_gaussian_width_has_a_least_value_and_cannot_be_held_without_one() -> None:
    """At the limit it is taken, one step below it and as NaN it is refused."""
    values = SEXTET.model_dump()
    assert Sextet.model_validate({**values, "gaussian_width": WIDTH_MIN}).gaussian_width == 0.01
    for wrong in (float(np.nextafter(WIDTH_MIN, 0.0)), 0.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError, match="gaussian_width"):
            Sextet.model_validate({**values, "gaussian_width": wrong})
    with pytest.raises(ValidationError, match="holds a gaussian_width but gives none"):
        Sextet.model_validate(
            {**values, "gaussian_width": None, "fixed_widths": ["gaussian_width"]}
        )


@settings(max_examples=50, deadline=None)
@given(
    shift=st.floats(-1.0, 1.0),
    field=st.floats(1.0, 60.0),
    epsilon=st.floats(-0.5, 0.5),
    width=st.floats(0.02, 2.0),
    gaussian=st.floats(0.01, 2.0),
    held=st.sets(st.sampled_from(["isomer_shift", "hyperfine_field", "quadrupole_shift"])),
)
def test_a_gaussian_width_moves_no_line_and_no_depth(  # noqa: PLR0913, PLR0917  # one per quantity
    shift: float, field: float, epsilon: float, width: float, gaussian: float, held: set[str]
) -> None:
    """Whatever is held, the Voigt lines have the centres, depths and widths of the site."""
    site = Sextet.model_validate(
        {
            "id": "fe",
            "isomer_shift": shift,
            "hyperfine_field": field,
            "quadrupole_shift": epsilon,
            "linewidth": width,
            "depth": 0.5,
            "fixed": sorted(held),
        }
    )
    voigt = site.model_copy(update={"gaussian_width": gaussian})
    plain, broad = (
        apply_ties(model, {name: spec.value for name, spec in parameter_specs(model)})
        for model in (MossbauerModel(sites=(s,), baseline=1.0).fit_model() for s in (site, voigt))
    )
    for line in range(1, 7):
        for ours, theirs in (("center", "center"), ("amplitude", "amplitude"), ("gamma", "sigma")):
            assert broad[f"fe_{line}.{ours}"] == plain[f"fe_{line}.{theirs}"]
        assert broad[f"fe_{line}.sigma"] == pytest.approx(gaussian / 2.3548200450309493)
