"""Every numerical, canonicalisation and hashing module has a metamorphic relation.

The modules are found, not listed: every module of `src/spectrafit` that assigns a ``METHOD_ID``
(at module level or in a class), plus `spectrafit.schema.canonical` (canonical JSON) and
`spectrafit.project.hashing` (content hash). `RELATIONS` names one relation test for each. The
completeness test fails for a module without an entry, for an entry whose module is gone, and
for an entry whose test does not exist, is no Hypothesis test, runs fewer than 100 examples
or lives in a file that never imports the module.

A relation compares two outputs of the same code, so it needs no oracle. The modules whose own
test file holds no such test with 100 examples have theirs here.

A numerical module that carries no ``METHOD_ID`` is not seen: the marker defines the set, and
this test does not ask which module needs one.
"""

import ast
import importlib.util
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from tests.goodness import chi2_of
from tests.prep_signals import raw
from tests.test_stationarity import _two_peak_check

from spectrafit.assess import profile_likelihood
from spectrafit.assess.lenses.correlation import bimodality_coefficient
from spectrafit.assess.lenses.cross_check import chord_peak
from spectrafit.assess.lenses.filter_response import FirResponse, magnitude
from spectrafit.assess.lenses.residual_spectrum import WelchSettings, welch_psd
from spectrafit.assess.lenses.residuals import jarque_bera
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.autocorrelation import ljung_box
from spectrafit.fitting.counting import expected_weighting
from spectrafit.fitting.doe import SobolMultistart, StartBox, sobol_points
from spectrafit.fitting.seed import find_peaks
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.prep.combine import Combine, combine_signals
from spectrafit.prep.derivative import CentralDifference, Derivative, differentiate
from spectrafit.prep.despike import Despike, Hampel, despike_signal
from spectrafit.prep.interpolation import interpolate
from spectrafit.prep.mask import Mask, MedianDeglitch, mask_points
from spectrafit.prep.merge import Merge, merge_signals
from spectrafit.prep.regrid import block_mean_2d
from spectrafit.prep.smooth import MovingAverage, Smooth, smooth_signal
from spectrafit.project import content_hash
from spectrafit.project.uncertainty import Covariance, Sigma
from spectrafit.synthetic.gate import coverage_count_band

REPO: Final = Path(__file__).resolve().parents[1]
SRC: Final = REPO / "src"
MIN_EXAMPLES: Final = 100
"""Least number of examples per relation; also the Hypothesis default."""
UNMARKED: Final = frozenset({"spectrafit.schema.canonical", "spectrafit.project.hashing"})
"""Modules that need a relation too, without a ``METHOD_ID``."""

_HERE: Final = "test_method_id_completeness.py"
RELATIONS: Final[Mapping[str, str]] = {
    "spectrafit.assess.budget_rules": (
        "test_uncertainty_budget.py::test_the_rules_follow_the_unit_and_ignore_the_order"
    ),
    "spectrafit.assess.lenses._residuals": (
        "test_lens_residual_vector.py::test_runs_test_ignores_scale_and_sign_flip"
    ),
    "spectrafit.assess.lenses.correlation": f"{_HERE}::test_bimodality_ignores_unit_and_level",
    "spectrafit.assess.lenses.cross_check": f"{_HERE}::test_a_chord_peak_ignores_a_line_under_it",
    "spectrafit.assess.lenses.filter_response": f"{_HERE}::test_a_reversed_fir_has_the_magnitude",
    "spectrafit.assess.lenses.residual_spectrum": f"{_HERE}::test_a_psd_scales_with_the_square",
    "spectrafit.assess.lenses.residuals": f"{_HERE}::test_residual_tests_ignore_unit_and_level",
    "spectrafit.assess.series.clustering": (
        "test_series.py::test_the_labels_ignore_a_common_spectrum_and_the_unit"
    ),
    "spectrafit.assess.series.control_charts": (
        "test_control_charts.py::test_a_chart_ignores_unit_and_origin"
    ),
    "spectrafit.assess.series.principal_components": (
        "test_series.py::test_a_common_spectrum_and_unit_leave_the_shares"
    ),
    "spectrafit.assess.series.rank": (
        "test_series.py::test_the_rank_ignores_unit_and_order_of_the_spectra"
    ),
    "spectrafit.assess.series.rotation": (
        "test_series.py::test_varimax_is_a_rotation_that_ignores_unit_and_point_order"
    ),
    "spectrafit.assess.profile": f"{_HERE}::test_a_shift_of_the_data_shifts_the_profile_interval",
    "spectrafit.fitting.area_ratio": (
        "test_area_ratio.py::test_turning_the_ratio_around_keeps_its_relative_error"
    ),
    "spectrafit.fitting.autocorrelation": f"{_HERE}::test_residual_tests_ignore_unit_and_level",
    "spectrafit.fitting.counting": f"{_HERE}::test_the_weighting_bias_is_the_slope_of_the_weight",
    "spectrafit.fitting.dependency": (
        "test_parameter_dependency.py::test_a_unit_or_the_size_of_the_noise_changes_nothing"
    ),
    "spectrafit.fitting.estimate_shift": (
        "test_estimate_shift.py::"
        "test_the_shift_ignores_the_unit_of_the_value_and_the_origin_of_the_axis"
    ),
    "spectrafit.fitting.start_check": (
        "test_start_check.py::"
        "test_the_verdict_ignores_the_origin_of_the_axis_and_the_unit_of_the_values"
    ),
    "spectrafit.fitting.design": (
        "test_fit_design.py::test_a_larger_model_with_the_same_fit_never_scores_better"
    ),
    "spectrafit.fitting.doe": f"{_HERE}::test_sobol_points_move_with_their_box",
    "spectrafit.fitting.identifiability": (
        "test_ir_lint.py::test_the_findings_ignore_the_unit_of_the_values"
    ),
    "spectrafit.fitting.seed": f"{_HERE}::test_found_peaks_ignore_unit_and_level",
    "spectrafit.fitting.stationarity": f"{_HERE}::test_sigma_scales_the_decrease_inverse_square",
    "spectrafit.fitting.t0": f"{_HERE}::test_a_factor_on_sigma_is_a_factor_on_the_t0_sigma",
    "spectrafit.model.background": (
        "test_background.py::test_a_common_scale_scales_the_sd_by_its_magnitude"
    ),
    "spectrafit.model.components": f"{_HERE}::test_a_component_moves_with_its_centre",
    "spectrafit.model.mossbauer": (
        "test_mossbauer_simple.py::test_shift_and_field_move_the_lines_linearly"
    ),
    "spectrafit.prep.combine": f"{_HERE}::test_a_difference_changes_sign_with_the_order",
    "spectrafit.prep.derivative": f"{_HERE}::test_a_derivative_ignores_a_constant_and_is_odd",
    "spectrafit.prep.despike": f"{_HERE}::test_a_despike_flags_the_same_points_in_any_unit",
    "spectrafit.prep.interpolation": f"{_HERE}::test_interpolation_is_linear_in_the_values",
    "spectrafit.prep.mask": f"{_HERE}::test_a_deglitch_masks_the_same_points_in_any_unit",
    "spectrafit.prep.merge": f"{_HERE}::test_a_merge_ignores_the_order_of_the_scans",
    "spectrafit.prep.regrid": f"{_HERE}::test_a_block_mean_commutes_with_a_transpose",
    "spectrafit.prep.smooth": f"{_HERE}::test_a_smoother_commutes_with_a_mirror",
    "spectrafit.project.hashing": "test_metamorphic.py::test_hash_ignores_body_key_order",
    "spectrafit.project.uncertainty": (
        "test_correlation.py::test_rescaling_one_quantity_leaves_the_correlation_unchanged"
    ),
    "spectrafit.schema.canonical": "test_metamorphic.py::test_canonical_ignores_key_order",
    "spectrafit.synthetic.gate": f"{_HERE}::test_the_band_of_the_complement_is_the_mirrored_band",
}
"""Module to the test of one metamorphic relation, as ``<file under tests/>::<function>``."""


def _assigns_method_id(tree: ast.Module) -> bool:
    """Tell whether a module gives a ``METHOD_ID`` a value, at any level.

    Args:
        tree (ast.Module): The parsed module.

    Returns:
        bool: True for an assignment with a value; a bare annotation or a read is none.
    """
    targets: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets.append(node.target)
    return any(isinstance(target, ast.Name) and target.id == "METHOD_ID" for target in targets)


def numerical_modules(src: Path) -> frozenset[str]:
    """List the modules that need a metamorphic relation.

    Args:
        src (Path): The source root that holds the ``spectrafit`` package.

    Returns:
        frozenset[str]: Dotted names: every module with a ``METHOD_ID``, and `UNMARKED`.
    """
    marked = {
        ".".join(path.relative_to(src).with_suffix("").parts).removesuffix(".__init__")
        for path in (src / "spectrafit").rglob("*.py")
        if _assigns_method_id(ast.parse(path.read_text(encoding="utf-8")))
    }
    return UNMARKED | marked


def _imports(tree: ast.Module) -> Iterator[str]:
    """Yield every dotted name a module imports, ``from a import b`` as ``a`` and ``a.b``.

    Args:
        tree (ast.Module): The parsed test module.

    Yields:
        str: One name.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def _reaches(tree: ast.Module, module: str) -> bool:
    """Tell whether a test file imports a module or the package that re-exports it.

    Args:
        tree (ast.Module): The parsed test file.
        module (str): The module under test.

    Returns:
        bool: True for an import of the module or of its direct parent package.
    """
    return bool({module, module.rpartition(".")[0]} & set(_imports(tree)))


def _relation_problem(module: str, node_id: str, tests: Path) -> str | None:
    """Say why a listed test is no evidence for a relation of a module.

    Args:
        module (str): The module under test.
        node_id (str): ``<file>::<function>``.
        tests (Path): The test folder.

    Returns:
        str | None: The problem, or None when the entry holds.
    """
    name, _, function = node_id.partition("::")
    if not (tests / name).is_file():
        return f"{module}: no file {name}"
    tree = ast.parse((tests / name).read_text(encoding="utf-8"))
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
    if not found:
        return f"{module}: no test {node_id}"
    calls = [d for d in found[0].decorator_list if isinstance(d, ast.Call)]
    if not any(isinstance(call.func, ast.Name) and call.func.id == "given" for call in calls):
        return f"{module}: {node_id} is no Hypothesis test"
    for keyword in (k for call in calls for k in call.keywords if k.arg == "max_examples"):
        if ast.literal_eval(keyword.value) < MIN_EXAMPLES:
            return f"{module}: {node_id} runs fewer than {MIN_EXAMPLES} examples"
    if not _reaches(tree, module):
        return f"{module}: {name} does not import it"
    return None


def relation_problems(
    modules: frozenset[str], relations: Mapping[str, str], tests: Path
) -> list[str]:
    """List every gap between the numerical modules and their relations.

    Args:
        modules (frozenset[str]): The modules that need a relation.
        relations (Mapping[str, str]): Module to test.
        tests (Path): The test folder.

    Returns:
        list[str]: One line per gap, sorted; empty when the list is complete.
    """
    missing = [f"{module}: no metamorphic relation" for module in modules - relations.keys()]
    stale = [f"{module}: listed, but has no METHOD_ID" for module in relations.keys() - modules]
    entries = [
        problem
        for module, node_id in relations.items()
        if (problem := _relation_problem(module, node_id, tests)) is not None
    ]
    return sorted([*missing, *stale, *entries])


# The completeness test reads the source tree, so mutation runs leave it out (`structural`).


@pytest.mark.structural
def test_every_numerical_module_lists_a_relation() -> None:
    modules = numerical_modules(SRC)
    assert modules > UNMARKED
    assert all(importlib.util.find_spec(module) is not None for module in modules)
    assert relation_problems(modules, RELATIONS, REPO / "tests") == []


@pytest.mark.structural
@pytest.mark.parametrize(
    "body",
    ['METHOD_ID: Final = "x"\n', 'METHOD_ID = "x"\n', 'class A:\n    METHOD_ID: str = "x"\n'],
    ids=["module", "plain", "class"],
)
def test_a_planted_method_without_a_relation_is_reported(tmp_path: Path, body: str) -> None:
    package = tmp_path / "spectrafit" / "prep"
    package.mkdir(parents=True)
    (package / "planted.py").write_text(body, encoding="utf-8")
    (package / "plain.py").write_text("METHOD_ID: str\nprint(METHOD_ID)\n", encoding="utf-8")
    modules = numerical_modules(tmp_path)
    assert modules == UNMARKED | {"spectrafit.prep.planted"}
    known = {module: RELATIONS[module] for module in UNMARKED}
    assert relation_problems(modules, known, REPO / "tests") == [
        "spectrafit.prep.planted: no metamorphic relation"
    ]


@pytest.mark.structural
@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "no test test_x.py::test_r"),
        ("def test_r(): ...\n", "test_x.py::test_r is no Hypothesis test"),
        (
            "@settings(max_examples=99)\n@given(x=1)\ndef test_r(x): ...\n",
            "test_x.py::test_r runs fewer than 100 examples",
        ),
        ("import spectrafit.b\n@given(x=1)\ndef test_r(x): ...\n", "test_x.py does not import it"),
        (
            (
                "from spectrafit.a import m\n@settings(max_examples=100)\n@given(x=1)\n"
                "def test_r(x): ...\n"
            ),
            None,
        ),
    ],
    ids=["missing", "no-given", "99-examples", "other-module", "holds"],
)
def test_an_entry_that_is_no_evidence_is_reported(
    tmp_path: Path, text: str, problem: str | None
) -> None:
    (tmp_path / "test_x.py").write_text(text, encoding="utf-8")
    expected = [] if problem is None else [f"spectrafit.a.m: {problem}"]
    modules = frozenset({"spectrafit.a.m"})
    relations = {"spectrafit.a.m": "test_x.py::test_r"}
    assert relation_problems(modules, relations, tmp_path) == expected


@pytest.mark.structural
def test_a_stale_entry_and_a_missing_file_are_reported(tmp_path: Path) -> None:
    assert relation_problems(frozenset(), {"spectrafit.a": "test_gone.py::test_r"}, tmp_path) == [
        "spectrafit.a: listed, but has no METHOD_ID",
        "spectrafit.a: no file test_gone.py",
    ]


_SEEDS: Final = st.integers(min_value=0, max_value=10_000)
_FACTORS: Final = st.floats(min_value=0.01, max_value=100.0)
_LEVELS: Final = st.floats(min_value=-100.0, max_value=100.0)
_OTHER: Final = "sha256:" + "ab" * 32


def _noise(seed: int, size: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, size)


@given(seed=_SEEDS, factor=_FACTORS, level=_LEVELS)
def test_bimodality_ignores_unit_and_level(seed: int, factor: float, level: float) -> None:
    sample = _noise(seed, 40)
    base = bimodality_coefficient(sample)
    moved = bimodality_coefficient(factor * sample + level)
    assert base is not None
    assert moved is not None
    assert moved.value == pytest.approx(base.value, rel=1e-6)
    assert moved.skewness == pytest.approx(base.skewness, rel=1e-6, abs=1e-6)


@given(slope=st.floats(-5.0, 5.0), level=_LEVELS, width=st.floats(0.5, 1.5))
def test_a_chord_peak_ignores_a_line_under_it(slope: float, level: float, width: float) -> None:
    x = np.linspace(-6.0, 6.0, 121)
    y = np.exp(-0.5 * (x / width) ** 2)
    base = chord_peak(x, y, None)
    tilted = chord_peak(x, y + slope * x + level, None)
    assert tilted.area == pytest.approx(base.area, rel=1e-9, abs=1e-9)
    assert tilted.height == pytest.approx(base.height, rel=1e-9)
    assert tilted.fwhm == pytest.approx(base.fwhm, rel=1e-9)


@given(b=st.lists(st.floats(-10.0, 10.0), min_size=1, max_size=9))
def test_a_reversed_fir_has_the_magnitude(b: list[float]) -> None:
    forward = magnitude(FirResponse(b=tuple(b)))
    backward = magnitude(FirResponse(b=tuple(reversed(b))))
    np.testing.assert_allclose(backward, forward, rtol=0.0, atol=1e-11)


@given(seed=_SEEDS, factor=_FACTORS)
def test_a_psd_scales_with_the_square(seed: int, factor: float) -> None:
    run, options = _noise(seed, 96), WelchSettings(segment=32)
    base = welch_psd([run], step=0.5, settings=options)
    scaled = welch_psd([factor * run], step=0.5, settings=options)
    np.testing.assert_allclose(scaled.psd, factor**2 * np.asarray(base.psd), rtol=1e-9)
    assert scaled.frequency == base.frequency


@given(seed=_SEEDS, factor=_FACTORS, level=_LEVELS)
def test_residual_tests_ignore_unit_and_level(seed: int, factor: float, level: float) -> None:
    values = _noise(seed, 60)
    moved = factor * values + level
    assert jarque_bera(moved).statistic == pytest.approx(
        jarque_bera(values).statistic, rel=1e-6, abs=1e-6
    )
    assert ljung_box(moved, 5).statistic == pytest.approx(ljung_box(values, 5).statistic, rel=1e-6)


def _constant_model() -> FitModel:
    return FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))


def _constant_interval(y: np.ndarray) -> tuple[float, float, float]:
    """Fit a constant with sigma 0.5 and profile it.

    Args:
        y (np.ndarray): The data.

    Returns:
        tuple[float, float, float]: The estimate and the edges of the widest interval.
    """
    data = FitData(
        x=tuple(float(i) for i in range(y.size)),
        y=tuple(y),
        sigma=(0.5,) * y.size,
        axis_unit="1",
        value_unit="1",
    )
    fit = fit_spectrum(FitRequest(model=_constant_model(), data=data))
    (row,) = profile_likelihood(fit).parameters
    interval = row.intervals[-1]
    assert interval.lower is not None
    assert interval.upper is not None
    return row.estimate, interval.lower, interval.upper


@settings(deadline=None)
@given(seed=_SEEDS, shift=_LEVELS)
def test_a_shift_of_the_data_shifts_the_profile_interval(seed: int, shift: float) -> None:
    y = _noise(seed, 8)
    base, moved = _constant_interval(y), _constant_interval(y + shift)
    assert base[1] < base[0] < base[2]
    np.testing.assert_allclose(moved, np.asarray(base) + shift, rtol=0.0, atol=1e-5)


@settings(deadline=None)
@given(seed=_SEEDS, factor=_FACTORS, level=_LEVELS)
def test_sobol_points_move_with_their_box(seed: int, factor: float, level: float) -> None:
    def points(low: float, high: float) -> np.ndarray:
        side = StartBox(component="g", parameter="center", low=low, high=high)
        return np.asarray(sobol_points(SobolMultistart(box=(side,), n_starts=8, seed=seed)))

    moved = points(level, level + factor)
    np.testing.assert_allclose(moved, points(0.0, 1.0) * factor + level, rtol=0.0, atol=1e-10)


@settings(deadline=None)
@given(seed=_SEEDS, factor=_FACTORS, level=_LEVELS)
def test_found_peaks_ignore_unit_and_level(seed: int, factor: float, level: float) -> None:
    x = np.linspace(0.0, 100.0, 301)
    y = 20.0 * np.exp(-0.5 * ((x - 30.0) / 3.0) ** 2) + 12.0 * np.exp(
        -0.5 * ((x - 70.0) / 3.0) ** 2
    )
    y = y + 0.1 * _noise(seed, x.size)
    base = find_peaks(x, y).peaks
    assert len(base) >= 2
    assert [p.index for p in find_peaks(x, factor * y + level).peaks] == [p.index for p in base]


@settings(deadline=None)
@given(factor=st.floats(min_value=0.1, max_value=50.0))
def test_sigma_scales_the_decrease_inverse_square(factor: float) -> None:
    base = _two_peak_check("stall_weighted")
    scaled = _two_peak_check("stall_weighted", sigma_factor=factor)
    assert scaled.predicted_decrease == pytest.approx(base.predicted_decrease / factor**2, rel=1e-8)
    assert scaled.chi2 == pytest.approx(chi2_of(base) / factor**2, rel=1e-10)


def _t0_sigma(y: np.ndarray, sigma: float) -> float:
    """Give the absolute T0 sigma of the mean of some data.

    Args:
        y (np.ndarray): The data; the endpoint is their mean.
        sigma (float): The uncertainty of every point.

    Returns:
        float: The standard uncertainty of the constant.
    """
    model = _constant_model()
    data = FitData(
        x=tuple(float(i) for i in range(y.size)),
        y=tuple(y),
        sigma=(sigma,) * y.size,
        axis_unit="1",
        value_unit="1",
    )
    engine = CoreEngine()
    name = qualified(model.components[0], "c")
    result = t0_uncertainty(
        lambda values: engine.evaluate(model, data, values),
        model,
        data,
        {name: float(y.mean())},
        scaling="absolute",
    )
    assert isinstance(result.covariance, Covariance)
    (row,) = result.parameters
    assert isinstance(row.sigma, Sigma)
    return row.sigma.value


@settings(deadline=None)
@given(seed=_SEEDS, factor=_FACTORS)
def test_a_factor_on_sigma_is_a_factor_on_the_t0_sigma(seed: int, factor: float) -> None:
    y = _noise(seed, 12)
    assert _t0_sigma(y, 0.5 * factor) == pytest.approx(factor * _t0_sigma(y, 0.5), rel=1e-8)


@settings(deadline=None)
@given(mu=st.floats(0.01, 200.0))
def test_the_weighting_bias_is_the_slope_of_the_weight(mu: float) -> None:
    """``mu`` times the slope of the mean weight is the bias: both follow one Poisson mean.

    From ``d/dmu E[f(y)] = E[f(y + 1) - f(y)]`` with ``f(y) = 1 / max(y, 1)``.
    """
    step = 1e-4 * mu
    weight, bias = expected_weighting(np.array([mu - step, mu, mu + step]))
    slope = (weight[2] - weight[0]) / (2 * step)
    assert mu * slope == pytest.approx(bias[1], abs=1e-6)


def _gaussian(x: np.ndarray, center: float) -> np.ndarray:
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=2.0),
                center=ParameterSpec(value=center),
                sigma=ParameterSpec(value=1.5, min=0.0),
            ),
        )
    )
    data = FitData(x=tuple(x), y=(0.0,) * x.size, sigma=None, axis_unit="1", value_unit="1")
    peak = model.components[0]
    values = {
        qualified(peak, "amplitude"): 2.0,
        qualified(peak, "center"): center,
        qualified(peak, "sigma"): 1.5,
    }
    return CoreEngine().evaluate(model, data, values)


@settings(deadline=None)
@given(center=st.floats(-5.0, 5.0), shift=_LEVELS)
def test_a_component_moves_with_its_centre(center: float, shift: float) -> None:
    x = np.linspace(-10.0, 10.0, 41)
    np.testing.assert_allclose(
        _gaussian(x + shift, center + shift), _gaussian(x, center), rtol=0.0, atol=1e-11
    )


@given(seed=_SEEDS, other=_SEEDS)
def test_a_difference_changes_sign_with_the_order(seed: int, other: int) -> None:
    assume(seed != other)
    x = np.linspace(0.0, 5.0, 12)
    a, b = raw(x, _noise(seed, 12)), raw(x, _noise(other, 12))

    def difference(first: int) -> np.ndarray:
        pair = (a, b) if first == 0 else (b, a)
        step = Combine(
            source=content_hash(pair[0]),
            other=content_hash(pair[1]),
            operation="difference",
            ratio_floor=1.0,
        )
        return combine_signals(step, *pair)[0].values

    np.testing.assert_array_equal(difference(0), -difference(1))


@given(seed=_SEEDS, level=_LEVELS)
def test_a_derivative_ignores_a_constant_and_is_odd(seed: int, level: float) -> None:
    x = np.cumsum(np.random.default_rng(seed).uniform(0.5, 1.5, 20))
    y = _noise(seed, 20)

    def slope(values: np.ndarray) -> np.ndarray:
        signal = raw(x, values)
        step = Derivative(source=content_hash(signal), method=CentralDifference())
        return differentiate(step, signal)[0].values

    np.testing.assert_allclose(slope(y + level), slope(y), rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(slope(-y), -slope(y), rtol=0.0, atol=1e-12)


def _spiked(seed: int) -> np.ndarray:
    values = _noise(seed, 60)
    values[20] += 40.0
    return values


_POWERS: Final = st.integers(min_value=-8, max_value=8).map(lambda power: math.ldexp(1.0, power))
"""Unit factors that are powers of two: they scale every threshold without rounding."""


@given(seed=_SEEDS, factor=_POWERS)
def test_a_despike_flags_the_same_points_in_any_unit(seed: int, factor: float) -> None:
    def flagged(values: np.ndarray) -> tuple[int, ...]:
        signal = raw(np.arange(60.0), values)
        step = Despike(source=content_hash(signal), method=Hampel(window_x=9.0))
        return despike_signal(step, signal)[0].masked

    base = flagged(_spiked(seed))
    assert 20 in base
    assert flagged(factor * _spiked(seed)) == base


@given(seed=_SEEDS, factor=st.floats(-10.0, 10.0))
def test_interpolation_is_linear_in_the_values(seed: int, factor: float) -> None:
    axis, targets = np.arange(10.0), np.linspace(0.0, 9.0, 31)
    free = np.zeros(10, dtype=np.bool_)
    a, b = _noise(seed, 10), _noise(seed + 1, 10)

    def at(values: np.ndarray) -> np.ndarray:
        return interpolate(axis, values, None, free, targets)[0]

    np.testing.assert_allclose(at(a + factor * b), at(a) + factor * at(b), rtol=0.0, atol=1e-12)


@given(seed=_SEEDS, factor=_POWERS)
def test_a_deglitch_masks_the_same_points_in_any_unit(seed: int, factor: float) -> None:
    def masked(values: np.ndarray) -> tuple[int, ...]:
        signal = raw(np.arange(60.0), values)
        methods = (MedianDeglitch(window_x=9.0),)
        step = Mask(source=content_hash(signal), reason="spike", methods=methods)
        return mask_points(step, signal)[0].masked

    base = masked(_spiked(seed))
    assert 20 in base
    assert masked(factor * _spiked(seed)) == base


@given(seed=_SEEDS, other=_SEEDS)
def test_a_merge_ignores_the_order_of_the_scans(seed: int, other: int) -> None:
    assume(seed != other)
    x = np.arange(10.0)
    sigmas = np.random.default_rng(seed).uniform(0.5, 2.0, (2, 10))
    a, b = raw(x, _noise(seed, 10), sigmas[0]), raw(x, _noise(other, 10), sigmas[1])

    def merged(*scans: int) -> tuple[np.ndarray, np.ndarray]:
        pair = tuple((a, b)[i] for i in scans)
        step = Merge(sources=tuple(content_hash(scan) for scan in pair))
        out = merge_signals(step, pair)[0]
        assert out.sigma is not None
        return out.values, out.sigma

    np.testing.assert_allclose(merged(0, 1), merged(1, 0), rtol=1e-12, atol=1e-14)


@given(seed=_SEEDS, rows=st.integers(1, 4), columns=st.integers(1, 4))
def test_a_block_mean_commutes_with_a_transpose(seed: int, rows: int, columns: int) -> None:
    values = _noise(seed, 9 * 11).reshape(9, 11)
    direct = block_mean_2d(values, factor=(rows, columns), edge="partial").values
    turned = block_mean_2d(values.T, factor=(columns, rows), edge="partial").values
    np.testing.assert_allclose(turned.T, direct, rtol=0.0, atol=1e-13)


@given(seed=_SEEDS, window=st.sampled_from([3, 5, 7]))
def test_a_smoother_commutes_with_a_mirror(seed: int, window: int) -> None:
    values = _noise(seed, 30)

    def smoothed(y: np.ndarray) -> np.ndarray:
        signal = raw(np.arange(30.0), y)
        step = Smooth(source=content_hash(signal), method=MovingAverage(window=window))
        return smooth_signal(step, signal)[0].values

    np.testing.assert_allclose(smoothed(values[::-1]), smoothed(values)[::-1], atol=1e-13)


@given(
    n=st.integers(1, 5000),
    bounds=st.tuples(st.integers(0, 100), st.integers(0, 100)).map(sorted),
)
def test_the_band_of_the_complement_is_the_mirrored_band(n: int, bounds: list[int]) -> None:
    """``k`` of ``n`` lies in [low, high] exactly when ``n - k`` lies in [1 - high, 1 - low]."""
    low, high = bounds
    first, last = coverage_count_band(n, low / 100, high / 100)
    mirrored = coverage_count_band(n, (100 - high) / 100, (100 - low) / 100)
    assert mirrored == (n - last, n - first)
