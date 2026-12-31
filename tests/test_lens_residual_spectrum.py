"""Residual spectrum lens: Welch PSD of the residuals of a stored fit.

The PSD is checked against scipy.signal.welch (dev-only oracle) and against Parseval: exactly per
segment for any input, within 5 % of the variance for white noise. The whiteness slope and the
high-frequency drop are checked as rates over seeded fits of scenario G1, plain and smoothed with a
Savitzky-Golay filter of the prepare unit before the fit.
"""

import ast
import functools
import importlib
import inspect
import math
import pkgutil
from pathlib import Path
from typing import TypeAliasType, get_args, get_type_hints

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from scipy import signal as scipy_signal
from tests.prep_signals import prepared

from spectrafit.assess.lenses._residuals import residual_vector
from spectrafit.assess.lenses.residual_spectrum import (
    DEFAULT_SPECTRUM_THRESHOLDS,
    CrossSpectrum,
    NoUnit,
    ReciprocalUnit,
    ResidualSpectrum,
    WelchSettings,
    frequency_unit,
    residual_cross_spectrum,
    residual_spectrum,
    welch_psd,
)
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.prep.smooth import SavitzkyGolay, Smooth, smooth_signal
from spectrafit.project import content_hash
from spectrafit.synthetic.scenarios import scenario

REPLICATES = 200
SMOOTHED_REPLICATES = 50
WHITE_SLOPE_MIN = 0.90
HF_DROP_DB = 10.0
SG = SavitzkyGolay(window=11, polyorder=2)


@functools.cache
def _g1_fit(replicate: int, *, smoothed: bool) -> tuple[FitResult, str]:
    """Fit one seeded G1 replicate, as measured or Savitzky-Golay smoothed first.

    Returns:
        tuple[FitResult, str]: The fit and the axis unit of the scenario.
    """
    signal = scenario("G1", replicate=replicate)
    y, sigma = signal.values, signal.sigma
    if smoothed:
        doc = prepared(signal.axis, signal.values, sigma=signal.sigma)
        step = Smooth.model_validate({"source": content_hash(doc), "method": SG.model_dump()})
        out, _ = smooth_signal(step, doc)
        y = tuple(float(v) for v in out.values)
        sigma = None if out.sigma is None else tuple(float(v) for v in out.sigma)
    data = FitData(x=signal.axis, y=y, sigma=sigma, axis_unit="1", value_unit="1")
    return fit_spectrum(FitRequest(model=signal.spec.model, data=data)), signal.spec.axis.unit


def _constant_fit(x: np.ndarray, *, masked: tuple[int, ...] = (), seed: int = 0) -> FitResult:
    """Fit a constant to white noise on the given axis.

    Returns:
        FitResult: The fit, with sigma one.
    """
    y = np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    y[list(masked)] = 0.0
    data = FitData(
        x=tuple(float(v) for v in x),
        y=tuple(float(v) for v in y),
        sigma=(1.0,) * x.size,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
    return fit_spectrum(FitRequest(model=model, data=data))


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=512, max_value=3000),
    seed=st.integers(min_value=0, max_value=2**31),
    step=st.floats(min_value=1e-3, max_value=10.0),
)
def test_welch_psd_equals_scipys_welch_defaults(n: int, seed: int, step: float) -> None:
    e = np.random.default_rng(seed).normal(3.0, 2.0, n)
    psd = welch_psd((e,), step=step, settings=WelchSettings())
    f_ref, p_ref = scipy_signal.welch(e, fs=1.0 / step)
    assert psd.nperseg == 256
    np.testing.assert_allclose(psd.frequency, f_ref, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(psd.psd, p_ref, rtol=1e-9, atol=1e-15 * float(np.max(p_ref)))


@settings(max_examples=60, deadline=None)
@given(
    data=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False), min_size=300, max_size=900
    ),
    step=st.floats(min_value=1e-3, max_value=10.0),
)
def test_parseval_holds_exactly_per_segment_for_any_input(data: list[float], step: float) -> None:
    e = np.asarray(data)
    psd = welch_psd((e,), step=step, settings=WelchSettings())
    n = psd.nperseg
    window = scipy_signal.get_window("hann", n)
    hop = n - n // 2
    powers = [
        float(np.sum((window * (s - s.mean())) ** 2)) / float(np.sum(window**2))
        for s in (e[i : i + n] for i in range(0, e.size - n + 1, hop))
    ]
    df = 1.0 / (step * n)
    integral = float(np.sum(psd.psd)) * df
    assert integral == pytest.approx(float(np.mean(powers)), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_white_noise_psd_integrates_to_its_variance_within_5_percent(seed: int) -> None:
    e = np.random.default_rng(seed).normal(0.0, 1.7, 4096)
    psd = welch_psd((e,), step=0.05, settings=WelchSettings())
    df = float(psd.frequency[1] - psd.frequency[0])
    assert float(np.sum(psd.psd)) * df == pytest.approx(float(np.var(e)), rel=0.05)


def test_enbw_of_the_hann_window_is_reported_in_bins_and_frequency() -> None:
    e = np.random.default_rng(1).normal(size=1024)
    psd = welch_psd((e,), step=0.2, settings=WelchSettings())
    window = scipy_signal.get_window("hann", 256)
    bins = 256 * float(np.sum(window**2)) / float(np.sum(window)) ** 2
    assert psd.enbw_bins == pytest.approx(bins, rel=1e-12)
    assert psd.enbw_bins == pytest.approx(1.5, rel=1e-12)
    assert psd.enbw == pytest.approx(bins / (0.2 * 256), rel=1e-12)


def test_the_default_settings_are_scipys_welch_defaults() -> None:
    defaults = WelchSettings()
    assert (defaults.window, defaults.segment, defaults.overlap, defaults.detrend) == (
        "hann",
        256,
        0.5,
        "constant",
    )
    with pytest.raises(ValidationError):
        WelchSettings(segment=255)
    with pytest.raises(ValidationError):
        WelchSettings(segment=8)


def test_the_lens_section_carries_the_psd_and_its_enbw() -> None:
    result, unit = _g1_fit(0, smoothed=False)
    lens = residual_spectrum(result, axis_unit=unit)
    assert lens.status == "computed"
    assert lens.n_segments == 2
    assert lens.nperseg == 256
    assert lens.enbw_bins == pytest.approx(1.5)
    assert len(lens.frequency) == len(lens.psd) == 129
    assert lens.thresholds == DEFAULT_SPECTRUM_THRESHOLDS


def test_white_residuals_give_a_slope_consistent_with_zero() -> None:
    lenses = [
        residual_spectrum(_g1_fit(k, smoothed=False)[0], axis_unit="eV") for k in range(REPLICATES)
    ]
    slopes = [(lens.slope, lens.slope_se) for lens in lenses]
    assert all(s is not None and se is not None and se > 0.0 for s, se in slopes)
    flat = sum(abs(s) < 2.0 * se for s, se in slopes if s is not None and se is not None)
    assert flat / REPLICATES >= WHITE_SLOPE_MIN
    assert not any("HF_SUPPRESSED" in lens.flags for lens in lenses)


def test_savitzky_golay_smoothed_input_drops_10_db_and_is_flagged() -> None:
    for k in range(SMOOTHED_REPLICATES):
        lens = residual_spectrum(_g1_fit(k, smoothed=True)[0], axis_unit="eV")
        assert lens.hf_drop_db is not None
        assert lens.hf_drop_db > HF_DROP_DB, k
        assert "HF_SUPPRESSED" in lens.flags, k


def test_a_white_series_is_not_flagged_and_a_smoothed_one_is() -> None:
    e = np.random.default_rng(3).normal(size=2048)
    white = welch_psd((e,), step=1.0, settings=WelchSettings())
    smooth = welch_psd((scipy_signal.savgol_filter(e, 11, 2),), step=1.0, settings=WelchSettings())
    assert white.hf_drop_db is not None
    assert smooth.hf_drop_db is not None
    assert abs(white.hf_drop_db) < DEFAULT_SPECTRUM_THRESHOLDS.hf_drop_db
    assert smooth.hf_drop_db > HF_DROP_DB


def test_frequency_unit_is_the_reciprocal_of_the_axis_unit() -> None:
    result, unit = _g1_fit(1, smoothed=False)
    lens = residual_spectrum(result, axis_unit=unit)
    assert lens.frequency_unit == ReciprocalUnit(of="eV")
    assert lens.frequency_unit.render() == "1/eV"
    assert not isinstance(lens.frequency_unit, str)


def test_a_missing_axis_unit_is_a_typed_reason_never_a_guess() -> None:
    result, _ = _g1_fit(1, smoothed=False)
    lens = residual_spectrum(result, axis_unit=None)
    assert lens.status == "computed"
    assert lens.frequency_unit == NoUnit(reason="axis_unit_missing")
    assert lens.frequency_unit.render() == "no unit (axis unit missing)"
    with pytest.raises(ValidationError):
        ReciprocalUnit(of="")


@given(st.text(alphabet=st.characters(min_codepoint=33, max_codepoint=126), min_size=1))
def test_every_axis_unit_renders_as_one_over_it(unit: str) -> None:
    reciprocal = frequency_unit(unit)
    assert isinstance(reciprocal, ReciprocalUnit)
    assert reciprocal.of == unit
    rendered = reciprocal.render()
    assert rendered in {f"1/{unit}", f"1/({unit})"}
    assert ResidualSpectrum.model_fields["frequency_unit"].annotation is not str


def test_masked_points_split_the_residuals_into_runs_of_whole_segments() -> None:
    x = np.arange(1200) * 0.1
    masked = tuple(range(590, 610))
    lens = residual_spectrum(_constant_fit(x, masked=masked), axis_unit="eV")
    assert lens.status == "computed"
    # runs of 590 and 590 points: 3 segments of 256 with a hop of 128 each
    assert lens.n_segments == 6
    assert lens.n_runs == 2


def test_a_run_shorter_than_a_segment_is_left_out() -> None:
    x = np.arange(900) * 0.1
    masked = tuple(range(150, 160))
    lens = residual_spectrum(_constant_fit(x, masked=masked), axis_unit="eV")
    assert lens.status == "computed"
    assert lens.n_runs == 1
    assert lens.n_segments == (740 - 256) // 128 + 1


def test_fewer_than_two_segments_is_not_applicable() -> None:
    x = np.arange(300) * 0.1
    lens = residual_spectrum(_constant_fit(x), axis_unit="eV")
    assert lens.status == "not_applicable"
    assert lens.reason == "too_few_segments"
    assert lens.psd == ()
    assert lens.slope is None
    assert lens.flags == ()


def test_a_non_uniform_axis_is_not_applicable_never_resampled() -> None:
    x = np.geomspace(1.0, 100.0, 1024)
    lens = residual_spectrum(_constant_fit(x), axis_unit="eV")
    assert lens.status == "not_applicable"
    assert lens.reason == "too_few_segments"


def test_runs_with_different_steps_are_not_applicable() -> None:
    x = np.concatenate((np.arange(600) * 0.1, 60.0 + np.arange(600) * 0.2))
    lens = residual_spectrum(_constant_fit(x), axis_unit="eV")
    assert lens.status == "not_applicable"
    assert lens.reason == "unequal_steps"


def test_a_fit_without_residuals_is_not_applicable_with_the_reason() -> None:
    x = np.arange(600) * 0.1
    data = FitData(x=tuple(x), y=(2.0,) * 600, axis_unit="1", value_unit="1")
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=2.0)),))
    result = fit_spectrum(FitRequest(model=model, data=data))
    lens = residual_spectrum(result, axis_unit="eV")
    assert lens.status == "not_applicable"
    assert lens.reason == "no_scale"
    assert lens.normalised == "by_rms"


def test_the_lens_never_changes_the_stored_result() -> None:
    result, unit = _g1_fit(2, smoothed=False)
    before = result.model_dump_json()
    first = residual_spectrum(result, axis_unit=unit)
    assert residual_spectrum(result, axis_unit=unit) == first
    assert result.model_dump_json() == before
    assert all(math.isfinite(p) and p >= 0.0 for p in first.psd)


def _mentions(annotation: object, target: type, seen: set[type]) -> bool:
    """Tell whether a type annotation names ``target`` at any depth, model fields included.

    Returns:
        bool: True when it does.
    """
    if annotation is target:
        return True
    if isinstance(annotation, TypeAliasType):
        return _mentions(annotation.__value__, target, seen)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if annotation in seen:
            return False
        seen.add(annotation)
        return any(
            _mentions(field.annotation, target, seen) for field in annotation.model_fields.values()
        )
    return any(_mentions(argument, target, seen) for argument in get_args(annotation))


def _takes(member: object, target: type) -> bool:
    """Tell whether a callable or a model takes ``target`` as an input anywhere.

    Returns:
        bool: True when a parameter or a field names it.
    """
    if isinstance(member, type) and issubclass(member, BaseModel):
        return _mentions(member, target, set())
    if not callable(member):
        return False
    hints = get_type_hints(member, include_extras=True)
    hints.pop("return", None)
    return any(_mentions(hint, target, set()) for hint in hints.values())


def _public_members(package: str) -> list[tuple[str, object]]:
    """List every public function and class defined in a package's modules.

    Returns:
        list[tuple[str, object]]: Dotted name and object of each.
    """
    root = importlib.import_module(package)
    modules = [root] + [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(root.__path__, prefix=package + ".")
    ]
    return [
        (f"{module.__name__}.{name}", member)
        for module in modules
        for name, member in vars(module).items()
        if not name.startswith("_")
        and (inspect.isfunction(member) or inspect.isclass(member))
        and member.__module__ == module.__name__
    ]


def _csd_calls_outside_the_lenses(sources: dict[str, str]) -> list[str]:
    """Name every module outside `spectrafit.assess.lenses` that imports or calls the CSD.

    Returns:
        list[str]: The dotted module names, in the order given.
    """
    found: list[str] = []
    for name, text in sources.items():
        if name.startswith("spectrafit.assess.lenses."):
            continue
        for node in ast.walk(ast.parse(text)):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom)
                else [node.attr]
                if isinstance(node, ast.Attribute)
                else [node.id]
                if isinstance(node, ast.Name)
                else []
            )
            if "residual_cross_spectrum" in names:
                found.append(name)
                break
    return found


def _source_tree() -> dict[str, str]:
    """Read every module of the installed package, keyed by its dotted name.

    Returns:
        dict[str, str]: Source text by dotted module name.
    """
    root = Path(importlib.import_module("spectrafit").__file__ or "").parent
    return {
        ".".join(("spectrafit", *path.relative_to(root).with_suffix("").parts)): path.read_text(
            encoding="utf-8"
        )
        for path in root.rglob("*.py")
    }


@pytest.mark.structural
@pytest.mark.parametrize(("n", "segment"), [(1024, 256), (700, 128), (301, 64)])
def test_csd_lives_only_in_the_residual_lens(n: int, segment: int) -> None:
    x = np.linspace(0.0, (n - 1) * 0.05, n)
    first, second = _constant_fit(x, seed=1), _constant_fit(x, seed=2)
    settings_ = WelchSettings(segment=segment)
    cross = residual_cross_spectrum(first, second, axis_unit="eV", settings=settings_)
    assert cross.status == "computed"
    a, b = residual_vector(first).array(), residual_vector(second).array()
    nperseg = min(segment, n)
    f_ref, p_ref = scipy_signal.csd(
        a, b, fs=1.0 / 0.05, window="hann", nperseg=nperseg, detrend="constant"
    )
    floor = 1e-15 * float(np.max(np.abs(p_ref)))
    np.testing.assert_allclose(cross.frequency, f_ref, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(cross.real, p_ref.real, rtol=1e-9, atol=floor)
    np.testing.assert_allclose(cross.imag, p_ref.imag, rtol=1e-9, atol=floor)
    assert cross.nperseg == nperseg
    assert cross.frequency_unit == ReciprocalUnit(of="eV")

    takers = [
        name
        for package in ("spectrafit.fitting", "spectrafit.model", "spectrafit.prep")
        for name, member in _public_members(package)
        if _takes(member, CrossSpectrum)
    ]
    assert takers == []
    assert _csd_calls_outside_the_lenses(_source_tree()) == []


@pytest.mark.structural
def test_the_csd_walkers_find_a_planted_use() -> None:
    class Planted(BaseModel):
        spectrum: tuple[CrossSpectrum, ...] | None = None

    def planted(spectrum: CrossSpectrum | None) -> None:
        del spectrum

    assert _takes(Planted, CrossSpectrum)
    assert _takes(planted, CrossSpectrum)
    assert not _takes(WelchSettings, CrossSpectrum)
    tree = {
        "spectrafit.fitting.planted": "from spectrafit.assess.lenses.residual_spectrum import "
        "residual_cross_spectrum\n",
        "spectrafit.report.planted": "import m\nm.residual_cross_spectrum(a, b)\n",
        "spectrafit.assess.lenses.inside": "residual_cross_spectrum(a, b)\n",
    }
    assert _csd_calls_outside_the_lenses(tree) == [
        "spectrafit.fitting.planted",
        "spectrafit.report.planted",
    ]


def test_the_csd_of_a_fit_with_itself_is_its_psd() -> None:
    x = np.linspace(0.0, 51.1, 512)
    fit = _constant_fit(x, seed=5)
    cross = residual_cross_spectrum(fit, fit, axis_unit=None)
    psd = residual_spectrum(fit, axis_unit=None)
    np.testing.assert_allclose(cross.real, psd.psd, rtol=1e-12, atol=0.0)
    assert max(abs(v) for v in cross.imag) <= 1e-15 * max(psd.psd)
    assert cross.frequency_unit == NoUnit(reason="axis_unit_missing")


def test_two_fits_on_different_grids_have_no_csd() -> None:
    first = _constant_fit(np.linspace(0.0, 51.1, 512), seed=1)
    second = _constant_fit(np.linspace(0.0, 51.1, 512), masked=(7,), seed=2)
    shifted = _constant_fit(np.linspace(1.0, 52.1, 512), seed=3)
    for other in (second, shifted):
        cross = residual_cross_spectrum(first, other, axis_unit="eV")
        assert cross.status == "not_applicable"
        assert cross.reason == "different_grids"
        assert cross.real == ()


def test_a_fit_without_residuals_gives_its_reason_for_the_csd() -> None:
    short = _constant_fit(np.linspace(0.0, 1.0, 2), seed=1)
    long = _constant_fit(np.linspace(0.0, 51.1, 512), seed=2)
    assert residual_cross_spectrum(short, long, axis_unit=None).reason == "too_few_points"
    assert residual_cross_spectrum(long, short, axis_unit=None).reason == "too_few_points"
    few = _constant_fit(np.linspace(0.0, 1.0, 40), seed=4)
    assert residual_cross_spectrum(few, few, axis_unit=None).reason == "too_few_segments"
