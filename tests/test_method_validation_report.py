"""The method validation section of a report against oracles of scipy and numpy.

The data set has a known truth: a line ``y = 0.2 + 1.5 c`` with normal noise of SD 0.05, measured
at 8 concentrations with 3 replicates each, and recovery samples at 3 known concentrations with
6 replicates each. Slope, intercept and their sigmas are compared with `scipy.stats.linregress`,
everything else with numbers computed here from the data, never from the report's own code. The
sigma of LOD and LOQ is a claim of its own; its coverage is counted over 10 000 seeds.
"""

import functools
import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy import stats
from tests.report_facts import expected_facts, facts_from_html, facts_from_markdown
from tests.report_fit import gaussian_fit, gaussian_request

import spectrafit as sf
from spectrafit.assess.series import quantification
from spectrafit.assess.series.quantification import (
    ICH,
    CalibrationError,
    LimitConstants,
    calibration_curve,
    detection_limits,
)
from spectrafit.project.uncertainty import NoSigma
from spectrafit.report.build import build_report, content_digest
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import (
    LIMIT_SIGMA_MAX_SLOPE_RSD,
    LIMIT_SIGMA_MIN_DOF,
    LIMIT_SIGMA_OUTSIDE_BAND,
    MethodValidation,
    RecoveryLevel,
    Report,
    ReportError,
    ValidationRow,
    ValidationStudy,
)
from spectrafit.report.numbers import StatedSigma
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.validation import method_validation, validation_warnings

type Vector = npt.NDArray[np.float64]

INTERCEPT, SLOPE, NOISE = 0.2, 1.5, 0.05
LEVELS = (1.0, 2.0, 3.5)
RTOL = 1e-10
N_COVERAGE = 10_000
CHARACTERISTICS = (
    "slope",
    "intercept",
    "residual_sd",
    "range_low",
    "range_high",
    *("recovery", "repeatability") * 3,
    "lod",
    "loq",
)


def _study(seed: int = 0, *, per_level: int = 3, noise: float = NOISE) -> ValidationStudy:
    """Draw a study with the known truth.

    Args:
        seed (int): The seed.
        per_level (int): Calibration replicates at each of the 8 concentrations.
        noise (float): SD of the response noise.

    Returns:
        ValidationStudy: The study.
    """
    rng = np.random.default_rng([20261220, 14, seed])
    c = np.repeat(np.linspace(0.5, 4.0, 8), per_level)
    y = INTERCEPT + SLOPE * c + rng.normal(0.0, noise, c.size)
    return ValidationStudy(
        concentrations=tuple(c.tolist()),
        responses=tuple(y.tolist()),
        recovery=tuple(
            RecoveryLevel(
                concentration=level,
                responses=tuple((INTERCEPT + SLOPE * level + rng.normal(0.0, noise, 6)).tolist()),
            )
            for level in LEVELS
        ),
        concentration_unit="mg/L",
        response_unit="counts",
    )


def _sigma(row: ValidationRow) -> float:
    assert isinstance(row.sigma, StatedSigma)
    return row.sigma.value


def _section(study: ValidationStudy) -> MethodValidation:
    section = build_report(gaussian_fit(), title="Validation", validation=study).validation
    assert section is not None
    return section


def _named(section: MethodValidation, quantity: str) -> ValidationRow:
    (row,) = (row for row in section.rows if row.quantity == quantity)
    return row


def _close(found: float, expected: float) -> bool:
    return math.isclose(found, expected, rel_tol=RTOL)


def test_the_report_gives_every_characteristic_with_a_sigma_or_its_reason() -> None:
    """Linearity, range, accuracy at 3 levels, repeatability, LOD and LOQ against the oracles."""
    study = _study()
    section = _section(study)
    assert tuple(row.quantity for row in section.rows) == CHARACTERISTICS
    c, y = np.array(study.concentrations), np.array(study.responses)
    line = stats.linregress(c, y)
    s_res = math.sqrt(float(np.sum((y - line.intercept - line.slope * c) ** 2)) / 22)

    slope, intercept = _named(section, "slope"), _named(section, "intercept")
    assert (slope.unit, intercept.unit) == ("counts/(mg/L)", "counts")
    assert slope.sigma_method == intercept.sigma_method == "calibration_covariance"
    assert _close(slope.value, line.slope)
    assert _close(_sigma(slope), line.stderr)
    assert _close(intercept.value, line.intercept)
    assert _close(_sigma(intercept), line.intercept_stderr)
    assert abs(slope.value - SLOPE) < 4.0 * _sigma(slope)
    assert abs(intercept.value - INTERCEPT) < 4.0 * _sigma(intercept)

    residual = _named(section, "residual_sd")
    assert _close(residual.value, s_res)
    assert residual.sigma == NoSigma(reason="not_estimated")
    ends = (_named(section, "range_low"), _named(section, "range_high"))
    assert [(end.value, end.unit) for end in ends] == [(0.5, "mg/L"), (4.0, "mg/L")]
    assert {end.sigma for end in ends} == {NoSigma(reason="fixed")}

    recoveries = [row for row in section.rows if row.quantity == "recovery"]
    spreads = [row for row in section.rows if row.quantity == "repeatability"]
    assert [row.name for row in recoveries] == [f"recovery at {level} mg/L" for level in LEVELS]
    assert [row.name for row in spreads] == [f"repeatability at {level} mg/L" for level in LEVELS]
    for level, recovery, spread in zip(study.recovery, recoveries, spreads, strict=True):
        found = (np.array(level.responses) - line.intercept) / line.slope
        percent = 100.0 * found / level.concentration
        assert recovery.unit == spread.unit == "%"
        assert recovery.sigma_method == "replicate_standard_error"
        assert _close(recovery.value, float(np.mean(percent)))
        assert _close(_sigma(recovery), float(stats.sem(percent)))
        assert _close(spread.value, 100.0 * float(stats.variation(found, ddof=1)))
        assert spread.sigma == NoSigma(reason="not_estimated")
        assert abs(recovery.value - 100.0) < 5.0

    for quantity, k in (("lod", 3.3), ("loq", 10.0)):
        row = _named(section, quantity)
        expected = k * s_res / line.slope
        relative = math.sqrt(1.0 / 44.0 + (line.stderr / line.slope) ** 2)
        assert (row.unit, row.sigma_method) == ("mg/L", "delta_method")
        assert _close(row.value, expected)
        assert _close(_sigma(row), expected * relative)


@pytest.mark.parametrize("seed", range(20))
def test_every_value_equals_the_library_and_the_limits_equal_the_oracle(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The values are the library's bit for bit, the limits the oracle's, and 3.3 is tested."""
    study = _study(seed)
    section = _section(study)
    c, y = study.concentrations, study.responses
    slope, intercept, slope_sigma, s_res = calibration_curve(c, y)
    lod, loq, _ = detection_limits(c, y, preset="ich")
    assert section.limits == ICH
    assert _named(section, "slope").value == slope
    assert _sigma(_named(section, "slope")) == slope_sigma
    assert _named(section, "intercept").value == intercept
    assert _named(section, "residual_sd").value == s_res
    assert _named(section, "lod").value == lod
    assert _named(section, "loq").value == loq
    assert (_named(section, "range_low").value, _named(section, "range_high").value) == (0.5, 4.0)
    levels = [row for row in section.rows if row.quantity in {"recovery", "repeatability"}]
    for level, recovery, spread in zip(study.recovery, levels[::2], levels[1::2], strict=True):
        found = [(response - intercept) / slope for response in level.responses]
        assert _close(recovery.value, 100.0 * math.fsum(found) / 6 / level.concentration)
        assert _close(spread.value, 100.0 * float(stats.variation(found, ddof=1)))

    design = np.column_stack([c, np.ones(len(c))])
    (slope_o, _), ssr, _, _ = np.linalg.lstsq(design, np.array(y), rcond=None)
    s_o = math.sqrt(float(ssr[0]) / (len(c) - 2))

    def limits_hold(of: MethodValidation) -> bool:
        return _close(_named(of, "lod").value, 3.3 * s_o / slope_o) and _close(
            _named(of, "loq").value, 10.0 * s_o / slope_o
        )

    assert limits_hold(section)
    mutant = LimitConstants.model_validate(ICH.model_dump() | {"k_detection": 3.29})
    monkeypatch.setattr(quantification, "ICH", mutant)
    assert not limits_hold(_section(study))


@pytest.mark.parametrize("render", [render_markdown, render_html, render_notebook, render_json])
def test_every_rendering_names_the_guideline_of_the_ich_preset(
    render: Callable[[Report], str],
) -> None:
    report = build_report(gaussian_fit(), title="Validation", validation=_study())
    assert report.validation is not None
    assert (report.validation.guideline, report.validation.limits.preset) == ("ICH Q2(R2)", "ich")
    assert "ICH Q2(R2)" in render(report)
    plain = build_report(gaussian_fit(), title="Validation")
    assert "ICH Q2" not in render(plain)


def test_the_renderings_carry_the_section_and_the_json_reads_back() -> None:
    report = build_report(gaussian_fit(), title="Validation", validation=_study())
    expected = expected_facts(report)
    assert expected["Method validation/k_detection"] == "3.3"
    assert "without the uncertainty of the line" in expected["Method validation/recovery_sigma"]
    assert expected["Validation characteristics/11/name"] == "lod"
    assert facts_from_markdown(render_markdown(report)) == expected
    assert facts_from_html(render_html(report))[0] == expected
    assert Report.model_validate_json(render_json(report)) == report


def test_a_report_without_a_study_has_no_section() -> None:
    plain = build_report(gaussian_fit(), title="Validation")
    assert plain.validation is None
    assert '"validation"' not in render_json(plain)
    assert "validation" not in render_markdown(plain)


def test_the_step_of_every_door_gives_the_librarys_report() -> None:
    study = _study()
    step = ReportBuild(request=gaussian_request(), title="Validation", validation=study)
    library = build_report(gaussian_fit(), title="Validation", validation=study)
    facade = sf.build_report(request=gaussian_request(), title="Validation", validation=study)
    assert ReportBuild.model_validate_json(step.model_dump_json()) == step
    assert content_digest(step.run()) == content_digest(facade) == content_digest(library)


@functools.cache
def _pulls() -> Vector:
    """Compute LOD and LOQ of `N_COVERAGE` seeded calibrations against the known truth.

    Returns:
        Vector: Per seed ``(L - L_true) / sigma_L`` of LOD and of LOQ, where ``L_true`` follows
            from the known noise and slope.
    """
    rng = np.random.default_rng([20261220, 402])
    base = _study()
    c = np.array(base.concentrations)
    pulls = np.empty((N_COVERAGE, 2))
    for i in range(N_COVERAGE):
        y = INTERCEPT + SLOPE * c + rng.normal(0.0, NOISE, c.size)
        section = method_validation(base.model_copy(update={"responses": tuple(y.tolist())}))
        for j, (quantity, k) in enumerate((("lod", 3.3), ("loq", 10.0))):
            row = _named(section, quantity)
            pulls[i, j] = (row.value - k * NOISE / SLOPE) / _sigma(row)
    return pulls


@pytest.mark.parametrize("column", [0, 1], ids=["lod", "loq"])
@pytest.mark.parametrize(("level", "low", "high"), [(0.6827, 0.64, 0.73), (0.95, 0.93, 0.97)])
def test_the_delta_method_sigma_of_a_limit_covers_the_truth_in_the_release_bands(
    column: int, level: float, low: float, high: float
) -> None:
    quantile = float(stats.t.ppf(0.5 + level / 2.0, 22))
    assert low <= float(np.mean(np.abs(_pulls()[:, column]) <= quantile)) <= high


def _exact_coverage(dof: int, slope_rsd: float, level: float) -> float:
    """Integrate the coverage of ``L -+ t sigma_L`` over the laws of s and S.

    In units of the truth ``s = sqrt(chi2_dof / dof)`` and ``S = 1 + slope_rsd z``; the interval
    holds the true limit when ``|s/S - 1| <= t (s/S) sqrt(1/(2 dof) + (slope_rsd s/S)^2)``.

    Args:
        dof (int): Degrees of freedom.
        slope_rsd (float): True ``sigma(S) / S``.
        level (float): The two-sided level.

    Returns:
        float: The coverage, by quadrature on the quantiles of both laws.
    """
    grid = (np.arange(2000) + 0.5) / 2000
    s = np.sqrt(stats.chi2.ppf(grid, dof) / dof)[:, None]
    ratio = s / (1.0 + slope_rsd * stats.norm.ppf(grid))[None, :]
    sigma = ratio * np.sqrt(1.0 / (2.0 * dof) + (slope_rsd * ratio) ** 2)
    return float(np.mean(np.abs(ratio - 1.0) <= stats.t.ppf(0.5 + level / 2.0, dof) * sigma))


def test_the_band_of_the_limit_sigma_is_where_its_exact_coverage_is_in_the_release_bands() -> None:
    """The two constants of the warning are inside the bands at their corner, and beyond not."""
    for dof in (LIMIT_SIGMA_MIN_DOF, 22, 46, 200):
        for rsd in (1e-6, 0.02, LIMIT_SIGMA_MAX_SLOPE_RSD):
            assert 0.93 <= _exact_coverage(dof, rsd, 0.95) <= 0.97, (dof, rsd)
            assert 0.64 <= _exact_coverage(dof, rsd, 0.6827) <= 0.73, (dof, rsd)
    assert _exact_coverage(LIMIT_SIGMA_MIN_DOF - 4, 1e-6, 0.95) < 0.93
    assert _exact_coverage(LIMIT_SIGMA_MIN_DOF, 2 * LIMIT_SIGMA_MAX_SLOPE_RSD, 0.95) < 0.93


@pytest.mark.parametrize(("points", "warned"), [(17, True), (18, False), (19, False)])
def test_a_limit_sigma_below_16_degrees_of_freedom_is_warned_about(
    points: int, *, warned: bool
) -> None:
    full = _study()
    keep = (*range(points - 1), 23)
    study = ValidationStudy.model_validate(
        full.model_dump()
        | {
            "concentrations": tuple(full.concentrations[i] for i in keep),
            "responses": tuple(full.responses[i] for i in keep),
        }
    )
    report = build_report(gaussian_fit(), title="Validation", validation=study)
    found = [w for w in report.warnings if w.kind == LIMIT_SIGMA_OUTSIDE_BAND]
    assert len(found) == int(warned)
    if warned:
        assert "15 degrees of freedom" in found[0].message
        assert found[0].message in render_markdown(report).replace("\\", "")
        hidden = report.model_dump() | {"warnings": ()}
        with pytest.raises(ValidationError, match=LIMIT_SIGMA_OUTSIDE_BAND):
            Report.model_validate(hidden)


def test_a_relative_slope_sigma_above_5_percent_is_warned_about() -> None:
    section = method_validation(_study())
    at = section.model_copy(update={"slope_rsd": LIMIT_SIGMA_MAX_SLOPE_RSD})
    above = section.model_copy(
        update={"slope_rsd": math.nextafter(LIMIT_SIGMA_MAX_SLOPE_RSD, math.inf)}
    )
    assert validation_warnings(None) == validation_warnings(at) == ()
    assert [w.kind for w in validation_warnings(above)] == [LIMIT_SIGMA_OUTSIDE_BAND]
    noisy = method_validation(_study(noise=1.5))
    assert noisy.slope_rsd > LIMIT_SIGMA_MAX_SLOPE_RSD
    assert len(validation_warnings(noisy)) == 1


def _change(study: ValidationStudy, **update: object) -> ValidationStudy:
    return ValidationStudy.model_validate(study.model_dump() | update)


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"recovery": ()}, "at least 3"),
        ({"recovery": _study().model_dump()["recovery"][:2]}, "at least 3"),
        ({"recovery": (_study().model_dump()["recovery"][0],) * 3}, "each recovery concentration"),
        ({"responses": _study().responses[:-1]}, "one response per"),
        ({"response_unit": ""}, "at least 1"),
    ],
)
def test_an_incomplete_study_is_refused(update: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _change(_study(), **update)


@pytest.mark.parametrize(
    ("concentration", "accepted"),
    [
        (0.5, True),
        (math.nextafter(0.5, 0.0), False),
        (4.0, True),
        (math.nextafter(4.0, 5.0), False),
    ],
    ids=["lowest", "just below", "highest", "just above"],
)
def test_a_recovery_level_lies_in_the_calibrated_range(
    concentration: float, *, accepted: bool
) -> None:
    first, *others = _study().recovery
    levels = (first.model_copy(update={"concentration": concentration}), *others)
    if accepted:
        assert _change(_study(), recovery=levels).recovery[0].concentration == concentration
    else:
        with pytest.raises(ValidationError, match="outside the calibrated"):
            _change(_study(), recovery=levels)


@pytest.mark.parametrize("responses", [(), (1.0,), (1.0, math.nan)])
def test_a_recovery_level_needs_two_finite_replicates(responses: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError):
        RecoveryLevel(concentration=1.0, responses=responses)
    assert RecoveryLevel(concentration=1.0, responses=(1.0, 2.0)).responses == (1.0, 2.0)


def _level_rows(
    responses: tuple[float, ...], study: ValidationStudy | None = None
) -> tuple[ValidationRow, ValidationRow]:
    """Validate a study whose first recovery level has the given replicates.

    Args:
        responses (tuple[float, ...]): The replicates.
        study (ValidationStudy | None): The rest of the study; None for `_study`.

    Returns:
        tuple[ValidationRow, ValidationRow]: The recovery and the repeatability of that level.
    """
    base = study or _study()
    level = base.recovery[0].model_copy(update={"responses": responses})
    changed = _change(base, recovery=(level, *base.recovery[1:]))
    recovery, spread = method_validation(changed).rows[5:7]
    return recovery, spread


def _has_no_spread(rows: tuple[ValidationRow, ValidationRow]) -> bool:
    recovery, spread = rows
    stated = (recovery.sigma, recovery.sigma_method)
    return stated == (NoSigma(reason="zero_sigma"), None) and spread.value == 0.0


@pytest.mark.parametrize("replicates", [2, 3, 5, 6, 7, 10])
def test_equal_replicates_have_no_sigma_and_zero_relative_sd(replicates: int) -> None:
    """The mean of equal floats can be one ulp off, which must not become a sigma."""
    responses = [1.4 + 0.01 * step for step in range(300)]
    missed = [y for y in responses if not _has_no_spread(_level_rows((y,) * replicates))]
    assert missed == []


def test_equal_triplicates_of_a_rounded_readout_show_no_sigma_in_the_report() -> None:
    """Three equal responses of 1.56 give 118.416 % without a sigma, and a spread of 0 %."""
    study = ValidationStudy(
        concentrations=(0.1, 0.25, 0.7, 1.3, 2.9, 7.7),
        responses=(1.02, 1.31, 2.33, 3.71, 7.12, 17.9),
        recovery=(
            RecoveryLevel(concentration=0.3, responses=(1.56, 1.56, 1.56)),
            RecoveryLevel(concentration=1.0, responses=(3.0, 3.1)),
            RecoveryLevel(concentration=5.0, responses=(11.8, 12.1)),
        ),
        concentration_unit="mg/L",
        response_unit="counts",
    )
    recovery, spread = _section(study).rows[5:7]
    assert _has_no_spread((recovery, spread))
    assert recovery.text.endswith("(σ not available: zero_sigma)")
    assert math.isclose(recovery.value, 118.416184547719, rel_tol=1e-12)


@pytest.mark.parametrize(("ulps", "none"), [(1, True), (63, True), (64, True), (65, False)])
def test_a_spread_of_at_most_64_ulps_of_the_response_counts_as_none(
    ulps: int, *, none: bool
) -> None:
    """At a response of 2 one ulp of the magnitude is ``2 eps``; the largest one sets the scale."""
    below = 2.0 - 2.0 * ulps * float(np.finfo(np.float64).eps)
    assert _has_no_spread(_level_rows((below, 2.0, 2.0))) == none


def test_a_spread_lost_in_the_rounding_of_the_intercept_counts_as_none() -> None:
    """With an intercept near -1000 a difference of 4e-13 between responses near 0 is rounding."""
    base = _study()
    lowered = _change(base, responses=tuple(y - 1000.0 for y in base.responses))
    near_zero = (0.0, 2e-13, 4e-13)
    assert _has_no_spread(_level_rows(near_zero, lowered))
    assert not _has_no_spread(_level_rows((1e-6, 2e-6, 4e-6), lowered))


@settings(max_examples=60, deadline=None)
@given(
    response=st.floats(1.0, 1e6),
    replicates=st.integers(2, 12),
    step=st.floats(1e-9, 1e-2),
)
def test_replicates_have_a_sigma_exactly_when_they_differ(
    response: float, replicates: int, step: float
) -> None:
    equal = (response,) * replicates
    assert _has_no_spread(_level_rows(equal))
    differing = _level_rows((*equal[1:], response * (1.0 + step)))
    assert _sigma(differing[0]) > 0.0
    assert differing[1].value > 0.0


def test_a_study_without_a_usable_number_is_refused_with_a_next_step() -> None:
    study = _study()
    falling = _change(study, responses=tuple(-y for y in study.responses))
    exact = _change(study, responses=tuple(2.0 * c for c in study.concentrations))
    for bad in (falling, exact):
        with pytest.raises(CalibrationError, match="Next step: "):
            build_report(gaussian_fit(), title="t", validation=bad)
    below = study.recovery[0].model_copy(update={"responses": (-5.0, -5.1)})
    with pytest.raises(ReportError, match=r"not|mean concentration found .*Next step: "):
        method_validation(_change(study, recovery=(below, *study.recovery[1:])))


def test_a_row_names_a_sigma_method_exactly_when_it_has_a_sigma() -> None:
    rows = method_validation(_study()).rows
    for row, method in ((rows[0], None), (rows[2], "delta_method")):
        with pytest.raises(ValidationError, match="exactly when it has a sigma"):
            ValidationRow.model_validate(row.model_dump() | {"sigma_method": method})


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), scale=st.floats(1e-3, 1e3))
def test_the_unit_of_the_response_changes_no_concentration_or_percentage(
    seed: int, scale: float
) -> None:
    study = _study(seed)
    scaled = _change(
        study,
        responses=tuple(scale * y for y in study.responses),
        recovery=tuple(
            level.model_copy(update={"responses": tuple(scale * y for y in level.responses)})
            for level in study.recovery
        ),
    )
    for row, other in zip(
        method_validation(study).rows, method_validation(scaled).rows, strict=True
    ):
        factor = 1.0 if row.unit in {"mg/L", "%"} else scale
        assert math.isclose(other.value, factor * row.value, rel_tol=1e-9)
