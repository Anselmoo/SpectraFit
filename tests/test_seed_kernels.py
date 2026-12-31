"""Every peak kernel has a Gaussian-seed builder; masked points stay out of seeding.

A peak kernel is a component class of `spectrafit.model.components` with role "peak" that is
not an edge: an `ArctanStep` or an `ErfcStep` is a peak by role (so that background variants keep
it) but is not seeded from a Gaussian seed; `step_start` starts an `ArctanStep` from the data. A
decay (`DoubleExponentialDecay`, `KwwDecay`) and the test function `ExpOverLinear` are peaks by
role but have no centre and no width, so no Gaussian seed fits them and they have no builder. A
new kernel without an entry in the registry fails the completeness test.
"""

import math
import typing
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from scipy import optimize, special, stats

from spectrafit.fitting import FitData
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.seed import (
    PEAK_SEED_BUILDERS,
    PeakBounds,
    PeakKind,
    SeededPeak,
    SeedError,
    from_gaussian_seed,
    unmasked_xy,
)
from spectrafit.model import components
from spectrafit.model.components import (
    AsymmetricBand,
    BreitWignerFano,
    DoniachSunjicPeak,
    ExpGaussianPeak,
    FanoResonance,
    FitModel,
    GaussianPeak,
    HarmonicOscillatorBand,
    LogNormalPeak,
    LorentzianPeak,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    PseudoVoigtPeak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    TrueVoigtPeak,
    component_parameters,
    qualified,
)

EDGE_KINDS: Final = frozenset({"arctan_step", "erfc_step"})
"""Peak-role components that are edges: not seeded from a Gaussian seed."""

UNCENTRED_KINDS: Final = frozenset({"double_exponential", "kww", "exp_over_linear"})
"""Peak-role components with no centre and no width (decays and a test function): no seed."""


def peak_kernel_kinds() -> set[str]:
    """List the kinds of the peak-role components that are neither edges nor uncentred.

    Returns:
        set[str]: The discriminator values.
    """
    classes = typing.get_args(components.ComponentModel.__value__)
    kinds = {str(cls.model_fields["kind"].default) for cls in classes if cls.ROLE == "peak"}
    return kinds - EDGE_KINDS - UNCENTRED_KINDS


def test_every_peak_kernel_has_a_gaussian_seed_builder() -> None:
    assert set(PEAK_SEED_BUILDERS) == peak_kernel_kinds()


HEIGHT_AT_CENTRE_KINDS: Final = frozenset(PEAK_SEED_BUILDERS) - {
    "exp_gaussian",
    "log_normal",
    "fano",
    "breit_wigner",
    "harmonic_ir",
    "asym_ir",
}
"""Seedable kinds whose amplitude is the value at an unbounded centre: the seed's height.

The Fano and Breit-Wigner-Fano lines, the harmonic oscillator band and the asymmetric band set
their scale so that the value at the centre is the height (`CENTRE_VALUE_KINDS`).
"""

CENTRE_VALUE_KINDS: Final = frozenset(PEAK_SEED_BUILDERS) - {"exp_gaussian", "log_normal"}
"""Seedable kinds whose value at an unbounded centre is the seed's height.

An exponentially modified Gaussian takes the seed's area and mean (its centre is shifted), a
log-normal's centre is bounded at 0 from below.
"""


def test_an_uncentred_kind_is_a_peak_without_a_centre_or_a_width() -> None:
    classes = typing.get_args(components.ComponentModel.__value__)
    by_kind = {str(cls.model_fields["kind"].default): cls for cls in classes}
    for kind in sorted(UNCENTRED_KINDS):
        assert by_kind[kind].ROLE == "peak", kind
        assert {"center", "sigma"}.isdisjoint(by_kind[kind].model_fields), kind


HEIGHT_KINDS: Final = frozenset(
    {"gaussian", "lorentzian", "pseudo_voigt", "true_voigt", "doniach_sunjic"}
)
"""Seedable kinds whose amplitude is the value at the centre (``gamma = 0`` for Doniach-Sunjic)."""

HWHM_PER_SIGMA: Final = math.sqrt(2.0 * math.log(2.0))
"""Half width at half maximum of a Gaussian, in its standard deviation."""


def width_specs(peak: SeededPeak) -> tuple[ParameterSpec, ...]:
    """Return the specs of the widths that ``sigma_min`` bounds.

    Args:
        peak (SeededPeak): A seeded peak.

    Returns:
        tuple[ParameterSpec, ...]: ``gamma`` of a Fano, ``sigma_l`` and ``sigma_r`` of a split
            peak, else ``sigma``.
    """
    if isinstance(peak, FanoResonance):
        return (peak.gamma,)
    if isinstance(peak, SplitPearson7Peak | SplitGaussianPeak):
        return (peak.sigma_l, peak.sigma_r)
    return (peak.sigma,)


def value_at_centre(peak: SeededPeak) -> float:
    """Evaluate a seeded peak at its start centre through the core adapter.

    Args:
        peak (SeededPeak): A seeded peak.

    Returns:
        float: The value at ``center``.
    """
    values = {qualified(peak, name): spec.value for name, spec in component_parameters(peak)}
    centre = peak.center.value
    data = FitData(x=(centre, centre + 1.0), y=(0.0, 0.0), axis_unit="1", value_unit="1")
    return float(CoreEngine().evaluate(FitModel(components=(peak,)), data, values)[0])


@pytest.mark.parametrize("kind", sorted(PEAK_SEED_BUILDERS))
def test_each_builder_gives_a_component_of_its_kind_with_a_bounded_positive_amplitude(
    kind: PeakKind,
) -> None:
    peak = from_gaussian_seed(kind, component_id="pk", center=4.0, height=7.0, sigma_gauss=0.5)
    assert peak.kind == kind
    assert peak.id == "pk"
    assert (peak.amplitude.min, peak.amplitude.max) == (0.0, None)
    widths = width_specs(peak)
    assert widths
    assert all(spec.value > 0.0 and spec.min is None for spec in widths)


@pytest.mark.parametrize("kind", sorted(HEIGHT_AT_CENTRE_KINDS))
def test_a_peak_with_its_height_at_the_centre_takes_the_seed_height_and_centre(
    kind: PeakKind,
) -> None:
    peak = from_gaussian_seed(kind, component_id="pk", center=4.0, height=7.0, sigma_gauss=0.5)
    assert peak.amplitude.value == 7.0
    assert peak.center.value == 4.0
    assert (peak.center.min, peak.center.max) == (None, None)
    assert all(spec.min is None for spec in width_specs(peak))


@pytest.mark.parametrize("kind", sorted(CENTRE_VALUE_KINDS))
def test_each_builder_gives_its_kind_with_the_height_at_the_centre_and_open_bounds(
    kind: PeakKind,
) -> None:
    peak = from_gaussian_seed(kind, component_id="pk", center=4.0, height=7.0, sigma_gauss=0.5)
    assert peak.kind == kind
    assert peak.id == "pk"
    assert peak.center.value == 4.0
    assert value_at_centre(peak) == pytest.approx(7.0, rel=1e-12)
    assert (peak.amplitude.min, peak.amplitude.max) == (0.0, None)
    assert (peak.center.min, peak.center.max) == (None, None)
    assert all(spec.min is None for spec in width_specs(peak))


@pytest.mark.parametrize("kind", sorted(HEIGHT_KINDS))
def test_each_builder_gives_a_component_of_its_kind_with_the_height_as_amplitude(
    kind: PeakKind,
) -> None:
    peak = from_gaussian_seed(kind, component_id="pk", center=4.0, height=7.0, sigma_gauss=0.5)
    assert peak.kind == kind
    assert peak.id == "pk"
    assert peak.amplitude.value == 7.0
    assert peak.center.value == 4.0
    assert (peak.amplitude.min, peak.amplitude.max) == (0.0, None)
    assert (peak.center.min, peak.center.max) == (None, None)
    assert all(spec.min is None for spec in width_specs(peak))


def test_a_lorentzian_gets_the_half_width_with_the_fwhm_of_the_gaussian() -> None:
    sigma = 0.8
    gauss = from_gaussian_seed(
        "gaussian", component_id="g", center=0.0, height=1.0, sigma_gauss=sigma
    )
    lorentz = from_gaussian_seed(
        "lorentzian", component_id="l", center=0.0, height=1.0, sigma_gauss=sigma
    )
    assert isinstance(gauss, GaussianPeak)
    assert isinstance(lorentz, LorentzianPeak)
    assert gauss.sigma.value == sigma
    assert lorentz.sigma.value == pytest.approx(sigma * math.sqrt(2.0 * math.log(2.0)))


def test_bounds_are_set_and_the_values_are_clipped_into_them() -> None:
    bounds = PeakBounds(center_min=0.0, center_max=10.0, sigma_min=0.3)
    inside = from_gaussian_seed(
        "gaussian", component_id="a", center=4.0, height=2.0, sigma_gauss=0.5, bounds=bounds
    )
    assert isinstance(inside, GaussianPeak)
    assert (inside.center.min, inside.center.max, inside.sigma.min) == (0.0, 10.0, 0.3)
    outside = from_gaussian_seed(
        "gaussian", component_id="b", center=12.0, height=2.0, sigma_gauss=0.1, bounds=bounds
    )
    assert isinstance(outside, GaussianPeak)
    assert outside.center.value == 10.0
    assert isinstance(outside, GaussianPeak)
    assert outside.sigma.value == 0.3


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "arctan_step"},
        {"kind": "voigt"},
        {"height": 0.0},
        {"height": -1.0},
        {"sigma_gauss": 0.0},
        {"sigma_gauss": math.inf},
        {"center": math.nan},
    ],
)
def test_a_seed_that_cannot_be_a_peak_is_a_seed_error_with_a_next_step(
    change: dict[str, object],
) -> None:
    arguments: dict[str, object] = {
        "kind": "gaussian",
        "component_id": "pk",
        "center": 1.0,
        "height": 1.0,
        "sigma_gauss": 1.0,
    }
    arguments.update(change)
    with pytest.raises(SeedError) as caught:
        from_gaussian_seed(**arguments)  # ty: ignore[invalid-argument-type]  # untyped on purpose
    assert caught.value.next_step


def test_unmasked_xy_drops_the_masked_points_and_nothing_else() -> None:
    x = tuple(float(i) for i in range(6))
    y = (1.0, math.nan, 3.0, 4.0, 5.0, 6.0)
    data = FitData(x=x, y=y, masked=(1, 4), axis_unit="1", value_unit="1")
    kept_x, kept_y = unmasked_xy(data)
    assert kept_x.tolist() == [0.0, 2.0, 3.0, 5.0]
    assert kept_y.tolist() == [1.0, 3.0, 4.0, 6.0]
    assert kept_x.dtype == kept_y.dtype == np.float64


def test_unmasked_xy_without_a_mask_gives_every_point() -> None:
    data = FitData(x=(0.0, 1.0, 2.0), y=(3.0, 4.0, 5.0), axis_unit="1", value_unit="1")
    kept_x, kept_y = unmasked_xy(data)
    assert kept_x.tolist() == [0.0, 1.0, 2.0]
    assert kept_y.tolist() == [3.0, 4.0, 5.0]


def test_a_pseudo_voigt_takes_the_seed_width_and_a_bounded_half_fraction() -> None:
    peak = from_gaussian_seed(
        "pseudo_voigt", component_id="pv", center=1.0, height=3.0, sigma_gauss=0.7
    )
    assert isinstance(peak, PseudoVoigtPeak)
    assert peak.sigma.value == 0.7
    assert (peak.fraction.value, peak.fraction.min, peak.fraction.max) == (0.5, 0.0, 1.0)


def test_a_true_voigt_has_the_fwhm_of_the_gaussian_seed_split_equally() -> None:
    sigma_gauss = 0.8
    peak = from_gaussian_seed(
        "true_voigt", component_id="tv", center=0.0, height=1.0, sigma_gauss=sigma_gauss
    )
    assert isinstance(peak, TrueVoigtPeak)
    gauss_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * peak.sigma.value
    assert gauss_fwhm == pytest.approx(2.0 * peak.gamma.value, rel=1e-12)
    assert peak.gamma.min == 0.0
    half = special.voigt_profile(0.0, peak.sigma.value, peak.gamma.value) / 2.0
    hwhm = optimize.brentq(
        lambda x: special.voigt_profile(x, peak.sigma.value, peak.gamma.value) - half, 0.0, 10.0
    )
    seed_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_gauss
    assert 2.0 * hwhm == pytest.approx(seed_fwhm, rel=2e-4)


HWHM = math.sqrt(2.0 * math.log(2.0))
"""Half width at half maximum of a Gaussian, in its sigma."""


def test_the_t_like_peaks_start_halfway_with_the_half_width_of_the_seed() -> None:
    sigma_gauss = 0.8
    seeds = {
        kind: from_gaussian_seed(
            kind, component_id="p", center=0.0, height=2.0, sigma_gauss=sigma_gauss
        )
        for kind in ("pearson7", "split_pearson7", "moffat", "students_t")
    }
    pearson, split, moffat, students = seeds.values()
    assert isinstance(pearson, Pearson7Peak)
    assert isinstance(split, SplitPearson7Peak)
    assert isinstance(moffat, MoffatPeak)
    assert isinstance(students, StudentsTPeak)
    assert (pearson.m.value, pearson.m.min) == (2.0, 1.0)
    assert (split.m_l.value, split.m_l.min, split.m_r.value, split.m_r.min) == (2.0, 1.0, 2.0, 1.0)
    assert (moffat.beta.value, moffat.beta.min) == (2.0, 1.0)
    assert (students.nu.value, students.nu.min) == (3.0, 1.0)
    x = np.array([-HWHM * sigma_gauss, 0.0, HWHM * sigma_gauss])
    for peak in (pearson, split, moffat, students):
        values = [spec.value for _, spec in component_parameters(peak)]
        assert values[:2] == [2.0, 0.0]
        np.testing.assert_allclose(_value(peak, x), [1.0, 2.0, 1.0], rtol=1e-12, err_msg=peak.kind)


def _value(
    peak: Pearson7Peak | SplitPearson7Peak | MoffatPeak | StudentsTPeak, x: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Evaluate a t-like peak at its start values from its formula, with scipy's t density.

    Args:
        peak (Pearson7Peak | SplitPearson7Peak | MoffatPeak | StudentsTPeak): The peak.
        x (npt.NDArray[np.float64]): Abscissa.

    Returns:
        npt.NDArray[np.float64]: The values.
    """
    a, c = peak.amplitude.value, peak.center.value
    if isinstance(peak, SplitPearson7Peak):
        width, m = peak.sigma_l.value, peak.m_l.value
        assert (peak.sigma_r.value, peak.m_r.value) == (width, m)
        nu, scale = 2.0 * m - 1.0, width / math.sqrt((2.0 * m - 1.0) * (2.0 ** (1.0 / m) - 1.0))
    elif isinstance(peak, Pearson7Peak):
        m = peak.m.value
        nu = 2.0 * m - 1.0
        scale = peak.sigma.value / math.sqrt(nu * (2.0 ** (1.0 / m) - 1.0))
    elif isinstance(peak, MoffatPeak):
        nu = 2.0 * peak.beta.value - 1.0
        scale = peak.sigma.value / math.sqrt(nu)
    else:
        nu, scale = peak.nu.value, peak.sigma.value
    return a * stats.t.pdf(x, nu, c, scale) / stats.t.pdf(c, nu, c, scale)


def test_a_log_normal_takes_the_fwhm_of_the_seed_and_a_positive_centre() -> None:
    sigma_gauss, center = 0.8, 6.0
    peak = from_gaussian_seed(
        "log_normal", component_id="ln", center=center, height=3.0, sigma_gauss=sigma_gauss
    )
    assert isinstance(peak, LogNormalPeak)
    assert (peak.amplitude.value, peak.center.value, peak.center.min) == (3.0, center, 0.0)
    log_half = HWHM * peak.sigma.value
    fwhm = center * (math.exp(log_half) - math.exp(-log_half))
    assert fwhm == pytest.approx(2.0 * HWHM * sigma_gauss, rel=1e-12)
    bounded = from_gaussian_seed(
        "log_normal",
        component_id="ln",
        center=center,
        height=3.0,
        sigma_gauss=sigma_gauss,
        bounds=PeakBounds(center_min=-5.0, sigma_min=0.1),
    )
    assert isinstance(bounded, LogNormalPeak)
    assert bounded.center.min == 0.0
    assert bounded.sigma.min is not None
    min_half = HWHM * bounded.sigma.min
    assert center * (math.exp(min_half) - math.exp(-min_half)) == pytest.approx(
        2.0 * HWHM * 0.1, rel=1e-12
    )


@pytest.mark.parametrize("center", [0.0, -2.0])
def test_a_log_normal_seed_at_a_non_positive_centre_is_a_seed_error(center: float) -> None:
    with pytest.raises(SeedError, match="log-normal") as caught:
        from_gaussian_seed(
            "log_normal", component_id="ln", center=center, height=1.0, sigma_gauss=1.0
        )
    assert caught.value.next_step


def test_a_split_gaussian_and_a_skewed_gaussian_start_as_the_seed_gaussian() -> None:
    bounds = PeakBounds(sigma_min=0.3)
    split = from_gaussian_seed(
        "split_gaussian", component_id="s", center=1.0, height=2.0, sigma_gauss=0.2, bounds=bounds
    )
    skewed = from_gaussian_seed(
        "skewed_gaussian", component_id="k", center=1.0, height=2.0, sigma_gauss=0.7
    )
    assert isinstance(split, SplitGaussianPeak)
    assert isinstance(skewed, SkewedGaussianPeak)
    assert (split.sigma_l.value, split.sigma_r.value) == (0.3, 0.3)
    assert (split.sigma_l.min, split.sigma_r.min) == (0.3, 0.3)
    assert skewed.sigma.value == 0.7
    assert (skewed.gamma.value, skewed.gamma.min, skewed.gamma.max) == (0.5, None, None)


def test_an_exp_gaussian_has_the_area_mean_and_variance_of_the_seed_gaussian() -> None:
    sigma_gauss, center, height = 0.8, 3.0, 5.0
    peak = from_gaussian_seed(
        "exp_gaussian", component_id="e", center=center, height=height, sigma_gauss=sigma_gauss
    )
    assert isinstance(peak, ExpGaussianPeak)
    k = 1.0 / (peak.gamma.value * peak.sigma.value)
    mean, variance = stats.exponnorm.stats(k, peak.center.value, peak.sigma.value, moments="mv")
    assert float(mean) == pytest.approx(center, rel=1e-12)
    assert float(variance) == pytest.approx(sigma_gauss**2, rel=1e-12)
    assert peak.amplitude.value == pytest.approx(height * sigma_gauss * math.sqrt(2.0 * math.pi))
    assert (peak.amplitude.min, peak.gamma.min) == (0.0, 0.0)


def test_a_fano_starts_nearly_lorentzian_with_the_seed_fwhm_and_q_five() -> None:
    sigma_gauss = 0.8
    peak = from_gaussian_seed(
        "fano", component_id="f", center=2.0, height=50.0, sigma_gauss=sigma_gauss
    )
    assert isinstance(peak, FanoResonance)
    assert peak.q.value == 5.0
    assert (peak.q.min, peak.q.max) == (None, None)
    assert peak.gamma.value == pytest.approx(HWHM_PER_SIGMA * sigma_gauss, rel=1e-15)
    assert peak.amplitude.value == pytest.approx(50.0 / 25.0, rel=1e-15)


def test_a_breit_wigner_fano_is_the_fano_seed_with_twice_its_width() -> None:
    fano = from_gaussian_seed("fano", component_id="f", center=2.0, height=3.0, sigma_gauss=0.6)
    bwf = from_gaussian_seed(
        "breit_wigner", component_id="b", center=2.0, height=3.0, sigma_gauss=0.6
    )
    assert isinstance(fano, FanoResonance)
    assert isinstance(bwf, BreitWignerFano)
    assert bwf.sigma.value == pytest.approx(2.0 * fano.gamma.value, rel=1e-15)
    assert (bwf.amplitude.value, bwf.q.value) == (fano.amplitude.value, fano.q.value)


def test_a_doniach_sunjic_starts_as_the_seeded_lorentzian_with_a_bounded_index() -> None:
    lorentz = from_gaussian_seed(
        "lorentzian", component_id="l", center=1.0, height=4.0, sigma_gauss=0.7
    )
    peak = from_gaussian_seed(
        "doniach_sunjic", component_id="d", center=1.0, height=4.0, sigma_gauss=0.7
    )
    assert isinstance(lorentz, LorentzianPeak)
    assert isinstance(peak, DoniachSunjicPeak)
    assert peak.sigma.value == lorentz.sigma.value
    assert (peak.gamma.value, peak.gamma.min, peak.gamma.max) == (0.0, 0.0, 1.0)


def test_an_oscillator_band_has_the_fwhm_of_the_seed_near_a_sharp_resonance() -> None:
    sigma_gauss, centre = 2.0, 1650.0
    peak = from_gaussian_seed(
        "harmonic_ir", component_id="h", center=centre, height=0.8, sigma_gauss=sigma_gauss
    )
    assert isinstance(peak, HarmonicOscillatorBand)
    assert peak.sigma.value == pytest.approx(2.0 * HWHM_PER_SIGMA * sigma_gauss, rel=1e-15)
    assert peak.amplitude.value == pytest.approx(0.8 * (peak.sigma.value * centre) ** 2)

    def band(x: float) -> float:
        detuning = centre * centre - x * x
        return peak.amplitude.value / (detuning**2 + (peak.sigma.value * x) ** 2) - 0.4

    upper = optimize.brentq(band, centre, centre + 20.0)
    lower = optimize.brentq(band, centre - 20.0, centre)
    assert upper - lower == pytest.approx(2.0 * HWHM_PER_SIGMA * sigma_gauss, rel=1e-3)


def test_an_oscillator_band_seeded_at_zero_has_no_amplitude() -> None:
    peak = from_gaussian_seed(
        "harmonic_ir", component_id="h", center=0.0, height=1.0, sigma_gauss=1.0
    )
    assert peak.amplitude.value == 0.0


def test_an_asymmetric_band_starts_symmetric_with_twice_the_height_as_amplitude() -> None:
    peak = from_gaussian_seed("asym_ir", component_id="a", center=3.0, height=6.0, sigma_gauss=0.9)
    assert isinstance(peak, AsymmetricBand)
    assert (peak.amplitude.value, peak.sigma.value) == (12.0, 0.9)
    assert (peak.k.value, peak.k.min, peak.k.max) == (0.0, None, None)


@pytest.mark.parametrize("kind", sorted(CENTRE_VALUE_KINDS))
def test_the_width_bound_and_the_centre_bounds_reach_every_seeded_kind(kind: PeakKind) -> None:
    """The bounds reach every kind whose centre and width are the seed's own.

    An exponentially modified Gaussian shifts its centre and width from the seed and a
    log-normal converts its width to ``ln x`` (`CENTRE_VALUE_KINDS`), so neither starts at the
    bound values themselves; the log-normal's bounds have their own test.

    Args:
        kind (PeakKind): The seeded kind.
    """
    bounds = PeakBounds(center_min=0.0, center_max=10.0, sigma_min=5.0)
    peak = from_gaussian_seed(
        kind, component_id="pk", center=12.0, height=2.0, sigma_gauss=0.1, bounds=bounds
    )
    assert (peak.center.value, peak.center.min, peak.center.max) == (10.0, 0.0, 10.0)
    assert all((width.value, width.min) == (5.0, 5.0) for width in width_specs(peak))
    assert value_at_centre(peak) == pytest.approx(2.0, rel=1e-12)
