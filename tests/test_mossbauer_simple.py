"""Moessbauer spectra of 57Fe at the simple level against numpy oracles.

Every spectrum is built here by hand from numpy Lorentzians; every line position comes from
numbers typed in below, never from `spectrafit.model.mossbauer`. Doublets and sextets are fitted
over 2000 seeds and judged by bias and coverage. Binomial standard errors at 2000: 0.0104 for the
68 % coverage (band margins 0.043 and 0.047, at least 4 SE), 0.0049 for the 95 % coverage (margin
0.02, 4 SE); the mean has 0.022 of the empirical SD against the bias limit of 0.1 (4.5 SE).
"""

import math
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import pytest
import rfc8785
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from tests.canonical_memo import remember_fit_parts, write_canonical
from tests.prep_signals import prepared, raw

from spectrafit.fitting import FitData, FitRequest, default_engine, fit_spectrum
from spectrafit.fitting.run import fit_signal
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import LorentzianPeak, apply_ties, component_by_id, parameter_specs
from spectrafit.model.mossbauer import (
    ALPHA_IRON_LINES,
    Doublet,
    MossbauerModel,
    MossbauerWarningKind,
    Sextet,
    VelocityCalibration,
    line_positions,
)
from spectrafit.modules import mossbauer_sites, run_example, technique_module
from spectrafit.modules.mossbauer_sites import (
    HyperfineField,
    MossbauerError,
    MossbauerReading,
    SiteValue,
    _clears,
    _exchanges,
    _fits_as_well,
    _frame,
    _misfit,
    _moves_a_site,
    _other_pairings,
    _Pairing,
    _settled,
    fit_alpha_iron,
    read_sites,
)
from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.project.hashing import content_hash
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.project.uncertainty import Sigma

type Vector = npt.NDArray[np.float64]

SEEDS: Final = 2000
REPLICATES: Final = 300
ONE_SITE: Final = "the data may hold one site"
ANOTHER_WAY: Final = "can be paired into sites in another way"
X: Final = np.linspace(-10.0, 10.0, 512)
BASELINE: Final = 1e6
GAMMA: Final = 0.25
IRON: Final = np.array([-5.3062, -3.0720, -0.8378, 0.8378, 3.0720, 5.3062])
"""Alpha-iron at 298 K, mm/s: half sums and differences of the splittings 3.9098 and 2.2342 mm/s
that C. E. Violet and D. N. Pipkorn measured (J. Appl. Phys. 42, 4339, 1971, abstract)."""

POWDER: Final = np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])


def zeeman_lines(field: float, shift: float, epsilon: float) -> Vector:
    """Give the six line positions from level energies, as a textbook writes them.

    The ground state (I = 1/2) and the excited state (I = 3/2) split by ``-g mu_N B m``; the
    quadrupole interaction moves the excited levels by ``+epsilon`` for ``|m| = 3/2`` and by
    ``-epsilon`` for ``|m| = 1/2``; a line is a transition with ``|dm| <= 1``.

    Returns:
        Vector: Sorted by velocity for the fields used here, mm/s.
    """
    moment_excited = -0.1547  # nuclear magnetons, Violet and Pipkorn
    moment_ground = moment_excited / -1.7145
    to_velocity = 299792458e3 / 14412.497  # mm/s per eV
    magneton = 3.15245125417e-8  # eV/T
    lines = []
    for m_ground in (-0.5, 0.5):
        for m_excited in (-1.5, -0.5, 0.5, 1.5):
            if abs(m_excited - m_ground) > 1.0:
                continue
            ground = -(moment_ground / 0.5) * magneton * field * m_ground
            excited = -(moment_excited / 1.5) * magneton * field * m_excited
            quadrupole = epsilon if abs(m_excited) == 1.5 else -epsilon
            lines.append(shift + quadrupole + (excited - ground) * to_velocity)
    return np.array(lines)


def transmission(
    centers: Iterable[float], depths: Iterable[float], width: float = GAMMA, x: Vector = X
) -> Vector:
    """Give the clean counts of absorption lines on a flat baseline.

    Returns:
        Vector: ``baseline - sum(depth / (1 + ((x - center) / (width / 2))^2))``.
    """
    curve = np.full(x.size, BASELINE)
    for center, depth in zip(centers, depths, strict=True):
        curve = curve - depth / (1.0 + ((x - center) / (0.5 * width)) ** 2)
    return curve


def spectrum(clean: Vector, rng: np.random.Generator, x: Vector = X) -> RawSignal:
    """Count a clean curve: Poisson values with their square root as sigma.

    Returns:
        RawSignal: The spectrum in counts over mm/s.
    """
    counts = rng.poisson(clean).astype(float)
    return raw(x, counts, np.sqrt(counts), axis_unit="mm/s", value_unit="counts")


def fitted(signal: RawSignal, model: MossbauerModel) -> MossbauerReading:
    """Fit a spectrum that was never calibrated and read its sites.

    Returns:
        MossbauerReading: The reading.
    """
    return read_sites(fit_signal(signal, model.fit_model()), model)


def sigma_of(value: SiteValue | HyperfineField) -> float:
    """Give the sigma of a value that must have one.

    Returns:
        float: The standard uncertainty.
    """
    assert isinstance(value.sigma, Sigma)
    return value.sigma.value


@pytest.fixture
def model_worked_out_once() -> Iterator[None]:
    """Let the many fits of one test share the parts that depend on the model and the axis alone.

    Each spectrum is still drawn, fitted, checked and read on its own, and every number is the
    same as without the fixture (`test_a_fit_with_the_memo_equals_the_fit_without_it`). A test gets
    a memo of its own, so each test runs all the code it depends on.

    The memo asks the library again only at the 2nd, 4th, 8th, ... equal question. A fault that
    begins between two of these passes a test with this fixture, so the recovery test of the
    doublet runs without it.

    Yields:
        None: While the test runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        remember_fit_parts(patch)
        patch.setattr(rfc8785, "dumps", write_canonical)
        yield


class Recovered(BaseModel):
    """Estimates and sigmas of one quantity over many seeds, judged by the recovery bounds."""

    truth: float
    values: list[float] = []
    sigmas: list[float] = []

    def add(self, value: float, sigma: float) -> None:
        """Keep one replicate."""
        self.values.append(value)
        self.sigmas.append(sigma)

    def coverage(self) -> tuple[float, float]:
        """Give the share of 68 % and of 95 % intervals that hold the truth.

        Returns:
            tuple[float, float]: Both shares.
        """
        pulls = np.abs((np.array(self.values) - self.truth) / np.array(self.sigmas))
        return float(np.mean(pulls <= 1.0)), float(np.mean(pulls <= 1.959964))

    def check(self, name: str) -> None:
        """Assert the bounds on bias and coverage over all 2000 seeds."""
        assert len(self.values) == SEEDS
        values = np.array(self.values)
        bias = abs(float(values.mean()) - self.truth)
        assert bias <= 0.1 * float(values.std(ddof=1)), name
        inner, outer = self.coverage()
        assert 0.64 <= inner <= 0.73, (name, inner)
        assert 0.93 <= outer <= 0.97, (name, outer)


START_DOUBLET: Final = Doublet(
    id="fe", isomer_shift=0.35, quadrupole_splitting=0.7, linewidth=0.3, depth=4e4
)


def test_a_doublet_equals_the_numpy_sum_and_its_fit_recovers_the_truth() -> None:
    """512 channels, 1e6 counts: equal to two numpy Lorentzians, and unbiased with honest sigma.

    Each of the 2000 fits asks the library for everything, without `model_worked_out_once`. So a
    function that gives a wrong answer only after hundreds of equal calls fails here.
    """
    truth = Doublet(
        id="fe", isomer_shift=0.30, quadrupole_splitting=0.80, linewidth=0.25, depth=5e4
    )
    model = MossbauerModel(sites=(truth,), baseline=BASELINE).fit_model()
    clean = transmission((-0.10, 0.70), (5e4, 5e4))
    data = FitData(x=tuple(X.tolist()), y=(0.0,) * X.size, axis_unit="mm/s", value_unit="counts")
    starts = {name: spec.value for name, spec in parameter_specs(model)}
    ours = default_engine().evaluate(model, data, starts)
    np.testing.assert_allclose(ours, clean, rtol=1e-12, atol=0.0)

    shift, splitting = Recovered(truth=0.30), Recovered(truth=0.80)
    start = MossbauerModel(sites=(START_DOUBLET,), baseline=0.99e6)
    for seed in range(SEEDS):
        (site,) = fitted(spectrum(clean, np.random.default_rng([1, seed])), start).sites
        assert site.quadrupole_splitting is not None
        shift.add(site.isomer_shift.value, sigma_of(site.isomer_shift))
        splitting.add(site.quadrupole_splitting.value, sigma_of(site.quadrupole_splitting))
    shift.check("isomer shift")
    splitting.check("quadrupole splitting")


def test_a_sextet_has_its_lines_at_the_first_order_zeeman_positions() -> None:
    """Six lines from the nuclear g-factors to 1e-9 mm/s; alpha-iron's outer lines at 5.31 mm/s."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        field, shift, epsilon = rng.uniform(1.0, 60.0), rng.uniform(-1, 1), rng.uniform(-0.5, 0.5)
        site = Sextet(
            id="fe",
            isomer_shift=shift,
            hyperfine_field=field,
            quadrupole_shift=epsilon,
            linewidth=GAMMA,
            depth=1e4,
        )
        expected = zeeman_lines(field, shift, epsilon)
        np.testing.assert_allclose(line_positions(site), expected, rtol=0.0, atol=1e-9)
        # the centres the engine gets, tied ones included, are the same six positions
        model = MossbauerModel(sites=(site,), baseline=BASELINE).fit_model()
        resolved = apply_ties(model, {name: spec.value for name, spec in parameter_specs(model)})
        tied = [resolved[f"fe_{line}.center"] for line in range(1, 7)]
        np.testing.assert_allclose(tied, expected, rtol=0.0, atol=1e-9)

    iron = Sextet(id="fe", isomer_shift=0.0, hyperfine_field=33.0, linewidth=GAMMA, depth=1e4)
    positions = line_positions(iron)
    assert positions[0] == pytest.approx(-5.31, abs=0.01)
    assert positions[5] == pytest.approx(5.31, abs=0.01)
    # the published positions, pinned: the velocity standard, equal to 33.04 T in this scale
    np.testing.assert_allclose(ALPHA_IRON_LINES, IRON, rtol=0.0, atol=1e-12)
    assert pytest.approx(5.31, abs=0.01) == IRON[5]
    np.testing.assert_allclose(zeeman_lines(33.04, 0.0, 0.0), IRON, rtol=0.0, atol=2e-3)


@pytest.mark.usefixtures("model_worked_out_once")
def test_line_intensities_are_free_or_tied_and_a_sextet_fit_recovers_the_truth() -> None:
    """Tied depths stay 3:2:1:1:2:3 in a fit; with free ones all four quantities are recovered."""
    lines = zeeman_lines(33.0, 0.10, 0.05)
    start = Sextet(
        id="fe",
        isomer_shift=0.13,
        hyperfine_field=32.7,
        quadrupole_shift=0.03,
        linewidth=0.28,
        depth=5.5e4,
    )
    tied = MossbauerModel(sites=(start,), baseline=BASELINE)
    fit = fit_signal(
        spectrum(transmission(lines, 2e4 * POWDER), np.random.default_rng(3)), tied.fit_model()
    )
    amplitudes = [p.value for p in fit.outcome.parameters if p.name.endswith("amplitude")]
    depths = {line: -value for line, value in enumerate(amplitudes, start=1)}
    ratios = [depths[line] / depths[3] for line in range(1, 7)]
    np.testing.assert_allclose(ratios, [3.0, 2.0, 1.0, 1.0, 2.0, 3.0], rtol=1e-12)
    assert read_sites(fit, tied).sites[0].intensity_ratio is None

    # a textured foil: A2/A3 is 2.6, and A5/A4 is 2, so the lines cannot stand for each other
    clean = transmission(lines, 2e4 * np.array([3.0, 2.6, 1.0, 1.2, 2.4, 3.0]))
    free = MossbauerModel(
        sites=(start.model_copy(update={"intensities": "free"}),), baseline=BASELINE
    )
    found = {
        "hyperfine_field": Recovered(truth=33.0),
        "isomer_shift": Recovered(truth=0.10),
        "quadrupole_shift": Recovered(truth=0.05),
        "intensity_ratio": Recovered(truth=2.6),
    }
    for seed in range(SEEDS):
        (site,) = fitted(spectrum(clean, np.random.default_rng([3, seed])), free).sites
        for name, kept in found.items():
            value = getattr(site, name)
            assert isinstance(value, SiteValue | HyperfineField)
            kept.add(value.value, sigma_of(value))
    for name, kept in found.items():
        kept.check(name)


GAIN: Final = 1.02
OFFSET: Final = 0.05


def recorded(true_velocity: npt.ArrayLike) -> Vector:
    """Give what a spectrometer with a linear velocity error records.

    Returns:
        Vector: ``1.02 v + 0.05``, mm/s.
    """
    return GAIN * np.asarray(true_velocity, dtype=np.float64) + OFFSET


def calibrated(
    sample: RawSignal, iron: RawSignal, calibration: VelocityCalibration
) -> ReportedPreview[VelocityCalibration]:
    """Run the prepare step on two signals held in memory.

    Returns:
        ReportedPreview[VelocityCalibration]: The corrected sample and the report.
    """
    held: dict[str, BaseModel] = {content_hash(signal): signal for signal in (sample, iron)}
    step = CalibrateVelocity(
        source=content_hash(sample), reference=content_hash(iron), calibration=calibration
    )
    return step.run(held.__getitem__)


@pytest.mark.usefixtures("model_worked_out_once")
def test_the_calibration_covers_the_velocity_error_and_enters_the_isomer_shift() -> None:
    """Gain 1.02 and offset 0.05 mm/s over 2000 seeds, and the sample's shift on that axis.

    Each seed has its own alpha-iron and its own sample spectrum, both recorded with the velocity
    error. The isomer shift without the calibration part covers too rarely, so the part counts.
    """
    iron_clean = transmission(recorded(IRON), 2e4 * POWDER, GAIN * GAMMA)
    sample_clean = transmission(recorded([-0.10, 0.70]), (6e4, 6e4), GAIN * GAMMA)
    gain, offset = Recovered(truth=GAIN), Recovered(truth=OFFSET)
    shift, fit_only = Recovered(truth=0.30), Recovered(truth=0.30)
    model = MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE)
    for seed in range(SEEDS):
        rng = np.random.default_rng([4, seed])
        iron, sample = spectrum(iron_clean, rng), spectrum(sample_clean, rng)
        calibration = fit_alpha_iron(iron)
        assert calibration.gain_sigma is not None
        assert calibration.offset_sigma is not None
        gain.add(calibration.gain, calibration.gain_sigma)
        offset.add(calibration.offset, calibration.offset_sigma)

        # the calibration is a PrepStep with lineage: both spectra are parents of the result
        made = calibrated(sample, iron, calibration)
        assert made.report == calibration
        assert made.signal.parents == (content_hash(sample), content_hash(iron))
        assert made.signal.operation.name == "calibrate_velocity"
        expected = (X - calibration.offset) / calibration.gain
        np.testing.assert_allclose(made.signal.axis, expected, rtol=1e-13, atol=1e-15)

        reading = read_sites(fit_signal(made.signal, model.fit_model()), model, made)
        assert reading.zero == "alpha_iron"
        value = reading.sites[0].isomer_shift
        assert value.fit_sigma is not None
        assert value.calibration_sigma is not None
        assert sigma_of(value) == pytest.approx(
            np.hypot(value.fit_sigma, value.calibration_sigma), rel=1e-12
        )
        # the calibration part is J C J^T with the covariance of gain and offset, by hand
        slope = np.array([-value.value / calibration.gain, -1.0 / calibration.gain])
        errors = np.array([calibration.gain_sigma, calibration.offset_sigma])
        correlation = np.array([[1.0, calibration.correlation], [calibration.correlation, 1.0]])
        variance = (slope * errors) @ correlation @ (slope * errors)
        assert value.calibration_sigma == pytest.approx(np.sqrt(variance), rel=1e-9)
        shift.add(value.value, sigma_of(value))
        fit_only.add(value.value, value.fit_sigma)
    for name, kept in (("gain", gain), ("offset", offset), ("isomer shift", shift)):
        kept.check(name)
    assert fit_only.coverage()[0] < 0.64


def _calibrated_doublet(
    site: Doublet, depths: tuple[float, float], gain: float, offset: float
) -> MossbauerReading:
    """Read a clean doublet at -0.4 + 2 and 0.4 + 2 mm/s on an axis a calibration moved.

    Returns:
        MossbauerReading: The reading, its calibration with sigmas of 1e-3 and a correlation.
    """
    iron = raw([-1.0, 0.0, 1.0], [1.0, 2.0, 1.0], axis_unit="mm/s", value_unit="counts")
    curve = transmission((1.6, 2.4), depths)
    sample = raw(X, curve, np.full(X.size, 1e3), axis_unit="mm/s", value_unit="counts")
    numbers = VelocityCalibration(
        reference=content_hash(iron),
        gain=gain,
        offset=offset,
        gain_sigma=1e-3,
        offset_sigma=1e-3,
        correlation=-0.4,
        resolved_lines=6,
    )
    made = calibrated(sample, iron, numbers)
    model = MossbauerModel(sites=(site,), baseline=BASELINE)
    return read_sites(fit_signal(made.signal, model.fit_model()), model, made)


def test_the_calibration_error_equals_that_of_fits_on_moved_axes() -> None:
    """Refits with the gain and the offset moved give the derivatives; nothing is assumed."""
    site = Doublet(
        id="fe",
        isomer_shift=1.95,
        quadrupole_splitting=0.75,
        linewidth=0.27,
        depth=4e4,
        intensities="free",
    )
    depths = (5e4, 1e4)

    def quantities(gain: float, offset: float) -> Vector:
        (read,) = _calibrated_doublet(site, depths, gain, offset).sites
        assert read.quadrupole_splitting is not None
        return np.array([read.isomer_shift.value, read.quadrupole_splitting.value])

    step = 1e-4
    by_gain = (quantities(1.0 + step, 0.0) - quantities(1.0 - step, 0.0)) / (2.0 * step)
    by_offset = (quantities(1.0, step) - quantities(1.0, -step)) / (2.0 * step)
    covariance = 1e-6 * np.array([[1.0, -0.4], [-0.4, 1.0]])
    (read,) = _calibrated_doublet(site, depths, 1.0, 0.0).sites
    assert read.quadrupole_splitting is not None
    for index, value in enumerate((read.isomer_shift, read.quadrupole_splitting)):
        slope = np.array([by_gain[index], by_offset[index]])
        expected = float(np.sqrt(slope @ covariance @ slope))
        assert value.calibration_sigma == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("held", "splitting", "known"),
    [
        ("quadrupole_splitting", 0.8, False),
        ("isomer_shift", 0.8, False),
        ("quadrupole_splitting", 0.0, True),
    ],
)
def test_a_model_that_cannot_follow_the_axis_gets_no_calibrated_sigma(
    held: Literal["isomer_shift", "quadrupole_splitting"], splitting: float, *, known: bool
) -> None:
    site = Doublet(
        id="fe",
        isomer_shift=2.0,
        quadrupole_splitting=splitting,
        linewidth=0.3,
        depth=4e4,
        intensities="free" if splitting else "tied",
        fixed=(held,),
    )
    (read,) = _calibrated_doublet(site, (5e4, 1e4), 1.0, 0.0).sites
    assert isinstance(read.linewidth.sigma, Sigma) is known
    assert (read.linewidth.calibration_sigma is not None) is known


def _narrow_doublet(
    rng: np.random.Generator,
    snr: float,
    intensities: Literal["tied", "free"],
    *,
    with_sigma: bool = True,
) -> MossbauerReading:
    """Fit a doublet whose splitting lies below half the line width.

    Args:
        rng (np.random.Generator): Draws shift, splitting and counts.
        snr (float): Depth of each line over the noise of one point (1000).
        intensities (Literal["tied", "free"]): Of the fitted site.
        with_sigma (bool): Keep the sigma column of the counts.

    Returns:
        MossbauerReading: The reading.
    """
    shift, half = rng.uniform(-0.5, 1.0), 0.5 * rng.uniform(0.0, 0.499) * GAMMA
    depth = 1e3 * snr
    signal = spectrum(transmission((shift - half, shift + half), (depth, depth)), rng)
    if not with_sigma:
        signal = raw(X, signal.values, None, axis_unit="mm/s", value_unit="counts")
    site = Doublet(
        id="fe",
        isomer_shift=shift + 0.03,
        quadrupole_splitting=0.15,
        linewidth=0.3,
        depth=0.8 * depth,
        intensities=intensities,
    )
    return fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))


def _quadrupole(rng: np.random.Generator) -> MossbauerReading:
    """Fit a narrow doublet of S/N 3 to 50, with tied or free intensities.

    Returns:
        MossbauerReading: The reading.
    """
    snr = math.exp(rng.uniform(math.log(3.0), math.log(50.0)))
    return _narrow_doublet(rng, snr, "free" if rng.random() < 0.5 else "tied")


def _small_field(rng: np.random.Generator) -> MossbauerReading:
    """Fit a sextet whose inner lines lie within a line width: below 4.93 T.

    Returns:
        MossbauerReading: The reading.
    """
    field, shift = rng.uniform(1.0, 4.9), rng.uniform(-0.5, 1.0)
    signal = spectrum(transmission(zeeman_lines(field, shift, 0.0), 2e4 * POWDER), rng)
    site = Sextet(
        id="fe", isomer_shift=shift + 0.02, hyperfine_field=field * 1.1, linewidth=0.28, depth=5e4
    )
    return fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))


def _close_sites(rng: np.random.Generator) -> MossbauerReading:
    """Fit two doublets whose isomer shifts differ by less than half the line width.

    Returns:
        MossbauerReading: The reading.
    """
    first, second = 0.3, 0.3 + rng.uniform(-0.499, 0.499) * GAMMA
    one, two = 0.5 * 0.6, 0.5 * rng.uniform(0.6, 2.0)
    signal = spectrum(
        transmission((first - one, first + one, second - two, second + two), (5e4, 5e4, 4e4, 4e4)),
        rng,
    )
    sites = (
        Doublet(id="a", isomer_shift=0.32, quadrupole_splitting=0.65, linewidth=0.27, depth=5e4),
        Doublet(
            id="b",
            isomer_shift=second + 0.02,
            quadrupole_splitting=2.0 * two + 0.04,
            linewidth=0.27,
            depth=4e4,
        ),
    )
    return fitted(signal, MossbauerModel(sites=sites, baseline=BASELINE))


def _weak_line(rng: np.random.Generator) -> MossbauerReading:
    """Fit free intensities where one line is less deep than three times the noise (1000).

    Returns:
        MossbauerReading: The reading.
    """
    depths = np.array([2e4, 1.4e4, 7e3, 7e3, 1.4e4, 2e4])
    depths[rng.integers(6)] = rng.uniform(0.0, 2.99) * 1e3
    signal = spectrum(transmission(zeeman_lines(33.0, 0.1, 0.0), depths), rng)
    site = Sextet(
        id="fe",
        isomer_shift=0.12,
        hyperfine_field=32.8,
        linewidth=0.28,
        depth=2e4,
        intensities="free",
    )
    return fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))


def _uncalibrated(rng: np.random.Generator) -> MossbauerReading:
    """Fit a well-resolved doublet whose velocity axis was never calibrated.

    Returns:
        MossbauerReading: The reading.
    """
    signal = spectrum(transmission((-0.1, 0.7), (5e4, 5e4)), rng)
    return fitted(signal, MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE))


def _few_lines(rng: np.random.Generator) -> VelocityCalibration:
    """Calibrate on iron with lines outside the axis or lost in the noise.

    Returns:
        VelocityCalibration: The calibration.
    """
    depths, x = 2e4 * POWDER, X
    if rng.random() < 0.5:
        x = np.linspace(-1.0, 1.0, 512) * rng.uniform(1.6, 5.2)
    else:
        depths = depths.copy()
        depths[rng.integers(6)] = rng.uniform(0.0, 2.99) * 1e3
    clean = transmission(recorded(IRON), depths, GAIN * GAMMA, x)
    return fit_alpha_iron(spectrum(clean, rng, x))


DEGENERATE: Final[
    dict[
        MossbauerWarningKind,
        Callable[[np.random.Generator], MossbauerReading | VelocityCalibration],
    ]
] = {
    "unresolved_quadrupole_splitting": _quadrupole,
    "overlapping_sextet_lines": _small_field,
    "indistinct_isomer_shifts": _close_sites,
    "weak_line_in_free_intensities": _weak_line,
    "too_few_calibration_lines": _few_lines,
    "uncalibrated_isomer_shift": _uncalibrated,
}


@pytest.mark.usefixtures("model_worked_out_once")
def test_each_degenerate_case_warns_in_every_replicate() -> None:
    """Six kinds, 300 degenerate replicates each, 0 misses."""
    misses = {
        kind: sum(
            kind not in {warning.kind for warning in make(np.random.default_rng([5, k])).warnings}
            for k in range(REPLICATES)
        )
        for kind, make in DEGENERATE.items()
    }
    assert misses == dict.fromkeys(DEGENERATE, 0)
    assert len(misses) == 6


def _kinds(found: MossbauerReading | VelocityCalibration) -> set[MossbauerWarningKind]:
    return {warning.kind for warning in found.warnings}


@pytest.mark.parametrize("intensities", ["tied", "free"])
@pytest.mark.parametrize(("snr", "with_sigma"), [(3.0, True), (5.0, True), (3.0, False)])
@pytest.mark.usefixtures("model_worked_out_once")
def test_a_narrow_splitting_warns_on_weak_lines(
    snr: float, intensities: Literal["tied", "free"], *, with_sigma: bool
) -> None:
    """The linear error of the splitting alone misses 2 to 14 % of these 300 replicates."""
    misses = [
        k
        for k in range(REPLICATES)
        if "unresolved_quadrupole_splitting"
        not in _kinds(
            _narrow_doublet(np.random.default_rng([5, k]), snr, intensities, with_sigma=with_sigma)
        )
    ]
    assert misses == []


@pytest.mark.parametrize("held", [(), ("isomer_shift",)])
@pytest.mark.parametrize("with_sigma", [True, False])
@pytest.mark.parametrize(("splitting", "warns"), [(0.10, True), (0.40, False)])
def test_a_splitting_is_shown_by_refitting_at_half_the_width(
    held: tuple[Literal["isomer_shift"], ...], splitting: float, *, with_sigma: bool, warns: bool
) -> None:
    """Both sides of the limit at S/N 5, also with a held shift and without a sigma column."""
    clean = transmission((0.3 - splitting / 2, 0.3 + splitting / 2), (5e3, 5e3))
    counts = spectrum(clean, np.random.default_rng(18))
    sigma = counts.sigma if with_sigma else None
    signal = raw(X, counts.values, sigma, axis_unit="mm/s", value_unit="counts")
    site = Doublet(
        id="fe",
        isomer_shift=0.3,
        quadrupole_splitting=splitting + 0.05,
        linewidth=0.3,
        depth=4e3,
        fixed=held,
    )
    reading = fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))
    assert ("unresolved_quadrupole_splitting" in _kinds(reading)) is warns


def test_a_doublet_fitted_to_noise_shows_no_splitting() -> None:
    for seed in range(20):
        signal = spectrum(np.full(X.size, BASELINE), np.random.default_rng([19, seed]))
        reading = fitted(signal, MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE))
        assert "unresolved_quadrupole_splitting" in _kinds(reading)


@pytest.mark.parametrize("with_sigma", [True, False])
@pytest.mark.parametrize(("depth", "floor"), [(2e4, 1e6), (3e3, 1e4)])
@pytest.mark.usefixtures("model_worked_out_once")
def test_a_spectrum_without_iron_absorption_has_no_resolved_line(
    depth: float, floor: float, *, with_sigma: bool
) -> None:
    """Peaks above the background: the fit lands between them, with an offset wrong by 1 mm/s."""
    clean = floor + BASELINE - transmission(IRON, depth * POWDER)
    for seed in range(60):
        counts = spectrum(clean, np.random.default_rng([1, seed]))
        sigma = counts.sigma if with_sigma else None
        found = fit_alpha_iron(raw(X, counts.values, sigma, axis_unit="mm/s", value_unit="counts"))
        assert found.resolved_lines < 6
        assert "too_few_calibration_lines" in _kinds(found)


def test_a_calibration_from_an_endpoint_that_is_no_minimum_warns() -> None:
    """Seed [2, 1] on 1e4 counts: offset +1.13 mm/s, where the inner fit is not stationary."""
    clean = 1e4 + BASELINE - transmission(IRON, 3e3 * POWDER)
    found = fit_alpha_iron(spectrum(clean, np.random.default_rng([2, 1])))
    assert found.resolved_lines == 0
    (warning,) = found.warnings
    assert "does not describe" in warning.message


def test_a_good_fit_that_is_not_stationary_resolves_no_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def strict(request: FitRequest) -> FitResult:
        return fit_spectrum(request, tau=1e-30)

    iron = spectrum(transmission(IRON, 2e4 * POWDER), np.random.default_rng(24))
    assert fit_alpha_iron(iron).resolved_lines == 6
    monkeypatch.setattr(mossbauer_sites, "fit_spectrum", strict)
    found = fit_alpha_iron(iron)
    assert found.resolved_lines == 0
    assert _kinds(found) == {"too_few_calibration_lines"}


@pytest.mark.parametrize("with_sigma", [True, False])
def test_the_misfit_is_the_share_of_the_lines_left_out(*, with_sigma: bool) -> None:
    """One of two lines of S/N 10 is not in the model; numpy gives the share without noise."""
    clean = transmission((-5.0, 5.0), (1e4, 1e4), 1.0)
    design = np.column_stack([np.ones(X.size), transmission((-5.0,), (1.0,), 1.0) - BASELINE])
    left = clean - design @ np.linalg.lstsq(design, clean, rcond=None)[0]
    expected = float(left @ left) / float(np.sum((clean - clean.mean()) ** 2))
    counts = spectrum(clean, np.random.default_rng(25))
    sigma = counts.sigma if with_sigma else None
    signal = raw(X, counts.values, sigma, axis_unit="mm/s", value_unit="counts")
    site = Doublet(
        id="fe",
        isomer_shift=-5.0,
        quadrupole_splitting=0.0,
        linewidth=1.0,
        depth=5e3,
        fixed=("quadrupole_splitting",),
    )
    model = MossbauerModel(sites=(site,), baseline=BASELINE).fit_model()
    assert _misfit(fit_signal(signal, model)) == pytest.approx(expected, abs=0.06)


@pytest.mark.parametrize("impurity", [0.0, 1.2e4])
def test_a_thick_or_impure_iron_foil_still_calibrates(impurity: float) -> None:
    """Saturated lines (chi2 about 12 per point) and a second phase leave gain and offset right."""
    absorbed = BASELINE - transmission([*IRON, 0.1], [*(1e5 * POWDER), impurity])
    clean = BASELINE * np.exp(-absorbed / BASELINE)
    found = fit_alpha_iron(spectrum(clean, np.random.default_rng(20)))
    assert found.resolved_lines == 6
    assert found.warnings == ()
    assert found.gain == pytest.approx(1.0, abs=2e-3)
    assert found.offset == pytest.approx(0.0, abs=5e-3)


@pytest.mark.parametrize("with_sigma", [True, False])
@pytest.mark.parametrize(("impurity", "resolved"), [(3e4, 6), (4e4, 0)])
def test_a_fit_may_leave_a_tenth_of_the_structure(
    impurity: float, resolved: int, *, with_sigma: bool
) -> None:
    """A seventh line of depth d leaves d^2 / (d^2 + 28 (2e4)^2) unexplained: 0.07 and 0.13."""
    clean = transmission([*IRON, 0.0], [*(2e4 * POWDER), impurity])
    counts = spectrum(clean, np.random.default_rng(23))
    sigma = counts.sigma if with_sigma else None
    found = fit_alpha_iron(raw(X, counts.values, sigma, axis_unit="mm/s", value_unit="counts"))
    assert found.resolved_lines == resolved


@pytest.mark.parametrize(("lines", "warns"), [(0, True), (2, True), (5, True), (6, False)])
def test_a_calibration_written_by_hand_carries_its_warning_through_the_step(
    lines: int, *, warns: bool
) -> None:
    rng = np.random.default_rng(21)
    iron = spectrum(transmission(recorded(IRON), 2e4 * POWDER), rng)
    sample = spectrum(transmission(recorded([-0.1, 0.7]), (5e4, 5e4)), rng)
    step = CalibrateVelocity.model_validate(
        {
            "step": "calibrate_velocity",
            "source": content_hash(sample),
            "reference": content_hash(iron),
            "calibration": {
                "reference": content_hash(iron),
                "gain": 1.02,
                "offset": 0.05,
                "gain_sigma": 1e-3,
                "offset_sigma": 1e-3,
                "correlation": 0.0,
                "resolved_lines": lines,
            },
        }
    )
    held: dict[str, BaseModel] = {content_hash(signal): signal for signal in (sample, iron)}
    made = step.run(held.__getitem__)
    model = MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE)
    reading = read_sites(fit_signal(made.signal, model.fit_model()), model, made)
    expected = ["too_few_calibration_lines"] if warns else []
    assert [warning.kind for warning in made.report.warnings] == expected
    assert [warning.kind for warning in reading.warnings] == expected
    # a second reading of the stored document adds nothing
    assert VelocityCalibration.model_validate_json(made.report.model_dump_json()) == made.report


def test_a_calibrated_well_resolved_spectrum_warns_of_nothing() -> None:
    """The other side of every warning: two distinct sites, free intensities, six iron lines."""
    rng = np.random.default_rng(6)
    iron = spectrum(transmission(recorded(IRON), 2e4 * POWDER, GAIN * GAMMA), rng)
    lines = recorded([-0.10, 0.70, *zeeman_lines(33.0, 0.6, 0.05)])
    depths = (4e4, 4.4e4, *(1.5e4 * POWDER))
    sample = spectrum(transmission(lines, depths, GAIN * GAMMA), rng)
    calibration = fit_alpha_iron(iron)
    assert calibration.resolved_lines == 6
    made = calibrated(sample, iron, calibration)
    model = MossbauerModel(
        sites=(
            START_DOUBLET.model_copy(update={"intensities": "free"}),
            Sextet(
                id="mag",
                isomer_shift=0.58,
                hyperfine_field=32.8,
                quadrupole_shift=0.04,
                linewidth=0.28,
                depth=4e4,
                intensities="free",
            ),
        ),
        baseline=BASELINE,
    )
    reading = read_sites(fit_signal(made.signal, model.fit_model()), model, made)
    assert reading.warnings == ()
    doublet, sextet = reading.sites
    assert doublet.quadrupole_splitting is not None
    assert sextet.hyperfine_field is not None
    assert doublet.intensity_ratio is not None
    assert doublet.quadrupole_splitting.value == pytest.approx(0.80, abs=0.01)
    assert doublet.intensity_ratio.value == pytest.approx(1.1, abs=0.1)
    assert sextet.hyperfine_field.value == pytest.approx(33.0, abs=0.05)
    assert sextet.hyperfine_field.unit == "T"


@pytest.mark.parametrize(
    ("value", "error", "expected"),
    [
        (3.0, 0.0, True),
        (math.nextafter(3.0, 0.0), 0.0, False),
        (3.75, 0.25, True),
        (math.nextafter(3.75, 0.0), 0.25, False),
        (1e9, None, False),
    ],
    ids=["at", "below", "at-with-error", "below-with-error", "no-error"],
)
def test_a_limit_is_cleared_by_three_standard_errors(
    value: float, error: float | None, *, expected: bool
) -> None:
    assert _clears(value, error, 3.0) is expected


@settings(max_examples=60, deadline=None)
@given(
    shift=st.floats(-2.0, 2.0),
    field=st.floats(0.5, 60.0),
    epsilon=st.floats(-1.0, 1.0),
    fixed=st.sets(st.sampled_from(["isomer_shift", "hyperfine_field", "quadrupole_shift"])),
)
def test_holding_quantities_never_moves_a_line(
    shift: float, field: float, epsilon: float, fixed: set[str]
) -> None:
    """For every set of held quantities, the free centres and the ties give the same six lines."""
    site = Sextet.model_validate(
        {
            "id": "fe",
            "isomer_shift": shift,
            "hyperfine_field": field,
            "quadrupole_shift": epsilon,
            "linewidth": 0.3,
            "depth": 1e4,
            "fixed": tuple(sorted(fixed)),
        }
    )
    model = MossbauerModel(sites=(site,), baseline=1.0).fit_model()
    peaks = [c for c in model.components if isinstance(c, LorentzianPeak)]
    assert sum(peak.center.vary for peak in peaks) == 3 - len(fixed)
    resolved = apply_ties(model, {name: spec.value for name, spec in parameter_specs(model)})
    got = [resolved[f"fe_{line}.center"] for line in range(1, 7)]
    np.testing.assert_allclose(got, zeeman_lines(field, shift, epsilon), rtol=0.0, atol=1e-9)


@given(
    field=st.floats(1.0, 60.0),
    factor=st.floats(0.1, 10.0),
    shift=st.floats(-2.0, 2.0),
    epsilon=st.floats(-1.0, 1.0),
)
def test_shift_and_field_move_the_lines_linearly(
    field: float, factor: float, shift: float, epsilon: float
) -> None:
    """A shift moves every line alike, a factor on the field stretches the pattern about it."""

    def lines(b: float, isomer_shift: float) -> Vector:
        return np.array(
            line_positions(
                Sextet(
                    id="fe",
                    isomer_shift=isomer_shift,
                    hyperfine_field=b,
                    quadrupole_shift=epsilon,
                    linewidth=0.3,
                    depth=1.0,
                )
            )
        )

    np.testing.assert_allclose(lines(field, shift) - lines(field, 0.0), shift, rtol=0, atol=1e-12)
    doublets = np.array([1.0, -1.0, -1.0, -1.0, -1.0, 1.0]) * epsilon
    stretched = factor * (lines(field, 0.0) - doublets) + doublets
    np.testing.assert_allclose(lines(factor * field, 0.0), stretched, rtol=0, atol=1e-10)


def test_a_held_quantity_keeps_its_value_and_has_no_sigma() -> None:
    lines = zeeman_lines(33.0, 0.10, 0.0)
    site = Sextet(
        id="fe",
        isomer_shift=0.12,
        hyperfine_field=32.8,
        linewidth=0.28,
        depth=5e4,
        fixed=("quadrupole_shift",),
    )
    signal = spectrum(transmission(lines, 2e4 * POWDER), np.random.default_rng(7))
    (read,) = fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE)).sites
    assert read.quadrupole_shift is not None
    assert read.quadrupole_shift.value == 0.0
    assert read.quadrupole_shift.sigma.model_dump() == {"kind": "no_sigma", "reason": "fixed"}
    assert read.hyperfine_field is not None
    assert read.hyperfine_field.value == pytest.approx(33.0, abs=5 * sigma_of(read.hyperfine_field))


def test_the_splitting_is_a_magnitude_whatever_way_the_fit_turned() -> None:
    """Start values with the lines exchanged end at a negative splitting; the same site is read."""
    clean = transmission((-0.1, 0.7), (6e4, 3e4))
    signal = spectrum(clean, np.random.default_rng(8))
    site = START_DOUBLET.model_copy(update={"intensities": "free"})
    model = MossbauerModel(sites=(site,), baseline=BASELINE)
    fit = fit_signal(signal, model.fit_model())
    right = read_sites(fit, model).sites[0]
    assert right.intensity_ratio is not None
    assert right.intensity_ratio.value == pytest.approx(0.5, abs=0.03)
    turned = _exchanged(fit)
    read = read_sites(turned, model).sites[0]
    assert read.quadrupole_splitting == right.quadrupole_splitting
    assert read.isomer_shift == right.isomer_shift
    assert read.intensity_ratio is not None
    assert read.intensity_ratio.value == pytest.approx(right.intensity_ratio.value, rel=1e-12)


def _exchanged(fit: FitResult) -> FitResult:
    """Exchange the two lines of a fitted doublet, which leaves the curve as it is.

    Returns:
        FitResult: The fit with the values of ``fe_1`` and ``fe_2`` exchanged.
    """
    swap = {"fe_1": "fe_2", "fe_2": "fe_1"}
    by_name = {p.name: p for p in fit.outcome.parameters}

    def other(name: str) -> str:
        component, parameter = name.split(".")
        return name if parameter == "sigma" else f"{swap.get(component, component)}.{parameter}"

    covariance = fit.outcome.covariance
    assert covariance is not None
    rows = [covariance.names.index(other(name)) for name in covariance.names]
    matrix = tuple(tuple(covariance.matrix[i][j] for j in rows) for i in rows)
    parameters = tuple(
        by_name[other(p.name)].model_copy(update={"name": p.name}) for p in fit.outcome.parameters
    )
    outcome = fit.outcome.model_copy(
        update={
            "parameters": parameters,
            "covariance": covariance.model_copy(update={"matrix": matrix}),
        }
    )
    return fit.model_copy(update={"outcome": outcome})


def test_a_missing_calibration_sigma_withholds_the_sigma_of_the_shift() -> None:
    rng = np.random.default_rng(9)
    iron = spectrum(transmission(recorded(IRON), 2e4 * POWDER), rng)
    sample = spectrum(transmission(recorded([-0.1, 0.7]), (5e4, 5e4)), rng)
    blind = fit_alpha_iron(iron).model_copy(update={"gain_sigma": None, "offset_sigma": None})
    made = calibrated(sample, iron, blind)
    model = MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE)
    reading = read_sites(fit_signal(made.signal, model.fit_model()), model, made)
    shift = reading.sites[0].isomer_shift
    assert shift.sigma.model_dump() == {"kind": "no_sigma", "reason": "not_estimated"}
    assert shift.fit_sigma is not None


def test_iron_without_sigma_is_calibrated_from_the_scatter() -> None:
    """Counts without a sigma column: the noise comes from the residuals, the sigmas stay close."""
    rng = np.random.default_rng(10)
    iron = spectrum(transmission(recorded(IRON), 2e4 * POWDER, GAIN * GAMMA), rng)
    bare = raw(iron.axis, iron.values, None, axis_unit="mm/s", value_unit="counts")
    with_sigma, without = fit_alpha_iron(iron), fit_alpha_iron(bare)
    assert without.resolved_lines == 6
    assert without.gain == pytest.approx(with_sigma.gain, abs=1e-4)
    assert without.gain_sigma == pytest.approx(with_sigma.gain_sigma, rel=0.15)


@pytest.mark.parametrize("gain", [0.85, 1.0, 1.2])
def test_a_calibration_finds_a_large_velocity_error_by_itself(gain: float) -> None:
    clean = transmission(gain * IRON - 0.4, 2e4 * POWDER, gain * GAMMA)
    found = fit_alpha_iron(spectrum(clean, np.random.default_rng(11)))
    assert found.gain == pytest.approx(gain, abs=2e-3)
    assert found.offset == pytest.approx(-0.4, abs=5e-3)
    assert found.resolved_lines == 6


@pytest.mark.parametrize("offset", [-1.9, 0.8, 1.9])
def test_a_calibration_finds_a_large_offset_by_itself(offset: float) -> None:
    clean = transmission(GAIN * IRON + offset, 2e4 * POWDER, GAIN * GAMMA)
    found = fit_alpha_iron(spectrum(clean, np.random.default_rng(16)))
    assert found.offset == pytest.approx(offset, abs=5e-3)
    assert found.gain == pytest.approx(GAIN, abs=2e-3)
    assert found.resolved_lines == 6


def _masked(signal: RawSignal, hidden: npt.NDArray[np.bool_]) -> PreparedSignal:
    return prepared(
        signal.axis,
        signal.values,
        sigma=signal.sigma,
        masked=tuple(np.flatnonzero(hidden).tolist()),
        axis_unit="mm/s",
        value_unit="counts",
    )


def test_a_masked_iron_line_is_not_resolved() -> None:
    iron = spectrum(
        transmission(recorded(IRON), 2e4 * POWDER, GAIN * GAMMA), np.random.default_rng(17)
    )
    found = fit_alpha_iron(_masked(iron, np.abs(X - recorded(IRON)[0]) < 0.5))
    assert found.resolved_lines == 5
    assert [warning.kind for warning in found.warnings] == ["too_few_calibration_lines"]
    with pytest.raises(MossbauerError, match="every point of the alpha-iron spectrum is masked"):
        fit_alpha_iron(_masked(iron, np.ones(X.size, dtype=bool)))


def test_the_noise_of_a_line_is_that_of_its_own_points() -> None:
    """Noise of 10000 within 0.4 mm/s of line 3 leaves it at S/N 2; the median sigma is 1000."""
    lines = zeeman_lines(33.0, 0.1, 0.0)
    sigma = np.where(np.abs(X - lines[2]) < 0.4, 1e4, 1e3)
    signal = raw(X, transmission(lines, 2e4 * POWDER), sigma, axis_unit="mm/s", value_unit="counts")
    site = Sextet(
        id="fe",
        isomer_shift=0.12,
        hyperfine_field=32.8,
        linewidth=0.28,
        depth=5e4,
        intensities="free",
    )
    reading = fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))
    (weak,) = [w for w in reading.warnings if w.kind == "weak_line_in_free_intensities"]
    assert weak.message.startswith("line 3 of fe")


@pytest.mark.parametrize(
    ("depths", "width", "alike"),
    [((5e4, 5e4), 0.3, True), ((5e4, 3e4), 0.3, False), ((5e4, 5e4), 0.45, False)],
)
def test_lines_that_pair_two_ways_do_not_tell_two_shifts(
    depths: tuple[float, float], width: float, *, alike: bool
) -> None:
    """Lines at -0.7, 0.0, 0.6 and 1.3 mm/s are sites at -0.35 and 0.95, or two at 0.3.

    A depth or a width of its own gives each line its site, and the warning goes.
    """
    clean = transmission((-0.7, 0.0), (depths[0],) * 2, 0.3) - BASELINE
    clean = clean + transmission((0.6, 1.3), (depths[1],) * 2, width)
    signal = raw(X, clean, np.full(X.size, 1e3), axis_unit="mm/s", value_unit="counts")
    sites = tuple(
        Doublet(id=name, isomer_shift=shift, quadrupole_splitting=0.72, linewidth=0.32, depth=4e4)
        for name, shift in (("a", -0.34), ("b", 0.94))
    )
    reading = fitted(signal, MossbauerModel(sites=sites, baseline=BASELINE))
    assert [site.isomer_shift.value for site in reading.sites] == pytest.approx(
        [-0.35, 0.95], abs=1e-3
    )
    found = "indistinct_isomer_shifts" in {warning.kind for warning in reading.warnings}
    assert found is alike


@pytest.mark.parametrize("free_first", [False, True], ids=["tied-first", "free-first"])
@pytest.mark.parametrize(
    ("mode", "free_lines", "width", "expected"),
    [
        ("tied", ((0.6, 1.3), (3e4, 5e4)), 0.3, "one site or two"),
        ("tied", ((0.6, 1.3), (5e4, 3e4)), 0.3, "one site or two"),
        ("tied", ((0.6, 1.3), (3e4, 3e4)), 0.3, "one site or two"),
        ("tied", ((0.6, 1.3), (5e4, 7e4)), 0.3, None),
        ("tied", ((0.6, 1.3), (3e4, 5e4)), 0.45, None),
        ("tied", ((0.6, 1.3), (5e4, 3e4)), 0.45, None),
        ("tied", ((1.4, 4.1), (3e4, 5e4)), 0.3, "two sites"),
        ("tied", ((1.4, 4.1), (5e4, 3e4)), 0.3, "two sites"),
        ("free", ((0.6, 1.3), (5e4, 7e4)), 0.3, "one site or two"),
    ],
    ids=[
        "tied depth is line 1",
        "tied depth is line 2",
        "tied depth is both lines",
        "tied depth is neither line",
        "line 1, own width",
        "line 2, own width",
        "line 1, every pairing far apart",
        "line 2, every pairing far apart",
        "both sites free",
    ],
)
def test_one_free_line_of_the_tied_depth_warns_of_two_ways_to_pair(
    mode: Literal["tied", "free"],
    free_lines: tuple[tuple[float, float], tuple[float, float]],
    width: float,
    expected: Literal["one site or two", "two sites"] | None,
    *,
    free_first: bool,
) -> None:
    """Lines at -0.7 and 0.0 mm/s of depth 3e4 are one site; the other has free intensities.

    A free line of depth 3e4 can take the place of either line of the tied site, whichever number
    it has; the two lines left over make a site with free depths. With lines at 0.6 and 1.3 mm/s
    one such exchange gives two sites at 0.3 mm/s, so there may be one site. With lines at 1.4 and
    4.1 mm/s the shifts of every pairing lie at least 1 mm/s apart: nothing says one site, but
    which two sites there are is open.
    """
    centers, depths = free_lines
    clean = transmission((-0.7, 0.0), (3e4, 3e4), 0.3) - BASELINE
    clean = clean + transmission(centers, depths, width)
    signal = raw(X, clean, np.full(X.size, 1e3), axis_unit="mm/s", value_unit="counts")
    shift = sum(centers) / 2.0
    held = Doublet(
        id="a",
        isomer_shift=-0.34,
        quadrupole_splitting=0.72,
        linewidth=0.32,
        depth=2.8e4,
        intensities=mode,
    )
    other = Doublet(
        id="b",
        isomer_shift=shift + 0.01,
        quadrupole_splitting=centers[1] - centers[0] + 0.02,
        linewidth=0.32,
        depth=4e4,
        intensities="free",
    )
    sites = (other, held) if free_first else (held, other)
    reading = fitted(signal, MossbauerModel(sites=sites, baseline=BASELINE))
    shifts = {site.id: site.isomer_shift.value for site in reading.sites}
    assert shifts == pytest.approx({"a": -0.35, "b": shift}, abs=1e-3)
    found = [w for w in reading.warnings if w.kind == "indistinct_isomer_shifts"]
    assert [w.sites for w in found] == ([tuple(site.id for site in sites)] if expected else [])
    assert [ONE_SITE in w.message for w in found] == [expected == "one site or two"] * len(found)
    assert all(ANOTHER_WAY in w.message for w in found)


PAIRINGS: Final = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
"""The three ways to make two sites of four lines."""

FOUR_LINES: Final = (-1.0, -0.2, 0.5, 2.0)


def pairing_model(
    lines: Iterable[float],
    pairing: tuple[tuple[int, int], tuple[int, int]],
    modes: tuple[Literal["tied", "free"], Literal["tied", "free"]] = ("tied", "tied"),
    depth: float = 4e4,
) -> MossbauerModel:
    """Give start values for two doublets, 0.01 mm/s beside the sites that a pairing makes.

    Returns:
        MossbauerModel: Sites ``a`` and ``b``.
    """
    at = tuple(lines)
    sites = tuple(
        Doublet(
            id=name,
            isomer_shift=0.5 * (at[i] + at[j]) + 0.01,
            quadrupole_splitting=abs(at[j] - at[i]) + 0.01,
            linewidth=0.27,
            depth=depth,
            intensities=mode,
        )
        for name, (i, j), mode in zip("ab", pairing, modes, strict=True)
    )
    return MossbauerModel(sites=sites, baseline=BASELINE)


def four_lines(lines: Iterable[float], depths: Iterable[float], widths: Iterable[float]) -> Vector:
    """Give the clean counts of lines that each have a depth and a width of their own.

    Returns:
        Vector: Counts on `X`.
    """
    curve = np.full(X.size, BASELINE)
    for line, depth, width in zip(lines, depths, widths, strict=True):
        curve = curve + transmission((line,), (depth,), width) - BASELINE
    return curve


def other_pairings(fit: FitResult, model: MossbauerModel) -> tuple[_Pairing, ...]:
    """Pair the lines of the two sites of a model anew.

    Returns:
        tuple[_Pairing, ...]: The pairings that fit equally well.
    """
    first, second = model.sites
    return _other_pairings(fit, _frame(fit), first, second)


def pairing_messages(reading: MossbauerReading) -> list[str]:
    """Give the messages that name another pairing.

    Returns:
        list[str]: One per pair of sites at most.
    """
    found = [w for w in reading.warnings if ANOTHER_WAY in w.message]
    assert {w.kind for w in found} <= {"indistinct_isomer_shifts"}
    return [w.message for w in found]


@pytest.mark.parametrize("mode", ["tied", "free"])
@pytest.mark.parametrize("fitted_as", [0, 1, 2])
def test_every_pairing_a_fit_can_end_at_warns_of_the_two_others(
    fitted_as: int, mode: Literal["tied", "free"]
) -> None:
    """Four like lines at -1.0, -0.2, 0.5 and 2.0 mm/s: the start values choose the sites.

    The shifts are (-0.600, 1.250), (-0.250, 0.900) or (0.500, 0.150) mm/s, each with an error of
    0.0011 mm/s. Every message names the two pairings that were not fitted, with shift and
    splitting.
    """
    signal = spectrum(transmission(FOUR_LINES, (5e4,) * 4), np.random.default_rng(1))
    model = pairing_model(FOUR_LINES, PAIRINGS[fitted_as], (mode, mode))
    fit = fit_signal(signal, model.fit_model())
    reading = read_sites(fit, model)
    for site, (i, j) in zip(reading.sites, PAIRINGS[fitted_as], strict=True):
        center = 0.5 * (FOUR_LINES[i] + FOUR_LINES[j])
        assert site.isomer_shift.value == pytest.approx(center, abs=5e-3)
        assert sigma_of(site.isomer_shift) < 1.3e-3
    (message,) = pairing_messages(reading)
    assert ONE_SITE not in message
    assert ("tied for a known reason" in message) is (mode == "free")
    named = []
    for other in other_pairings(fit, model):
        assert abs(other.rise) < 9.0
        named.append(
            [sorted(other.values[f"{name}_{line}.center"] for line in (1, 2)) for name in "ab"]
        )
    wanted = [
        sorted([FOUR_LINES[i], FOUR_LINES[j]] for i, j in pairing)
        for k, pairing in enumerate(PAIRINGS)
        if k != fitted_as
    ]
    ordered = sorted(sorted(sites) for sites in named)
    np.testing.assert_allclose(ordered, sorted(wanted), atol=5e-3)
    for sites in named:
        for low, high in sites:
            text = (
                f"isomer shift {0.5 * (low + high):.3f} and quadrupole splitting {high - low:.3f}"
            )
            assert text in message


@pytest.mark.parametrize("shared", ["tied depth", "free depth"])
@pytest.mark.usefixtures("model_worked_out_once")
def test_a_fit_of_like_sites_warns_of_other_pairings(shared: str) -> None:
    """300 random sets of like lines: at least 99 % warn.

    No misses at all cannot be asked for: at the limit of nine the noise alone hides a single
    pairing of like tied lines in 0.55 % of spectra, and both pairings in 0.37 %.
    """
    mode: Literal["tied", "free"] = "tied" if shared == "tied depth" else "free"
    misses = []
    for k in range(REPLICATES):
        rng = np.random.default_rng([796, 1, k])
        lines = np.cumsum([-3.0, *rng.uniform(0.6, 2.0, 3)])
        depths = np.full(4, rng.uniform(2e4, 8e4))
        if mode == "free":
            depths = rng.uniform(2e4, 8e4, 4)
        clean = four_lines(lines, depths, (rng.uniform(0.22, 0.35),) * 4)
        model = pairing_model(lines, PAIRINGS[k % 3], (mode, mode), float(depths.mean()))
        if not pairing_messages(fitted(spectrum(clean, rng), model)):
            misses.append(k)
    assert len(misses) <= 0.01 * REPLICATES, misses


@pytest.mark.parametrize("told_by", ["depth", "width"])
@pytest.mark.usefixtures("model_worked_out_once")
def test_no_fit_of_well_told_sites_warns_of_another_pairing(told_by: str) -> None:
    """300 random pairs of sites a depth or a width tells apart: at most 1 % false alarms.

    The depths of tied sites differ by 7 to 30 %, or the widths of free ones by 14 to 50 %, which
    is at least 6 joint standard errors at the depth of 5e4 on 1e6 counts used here.
    """
    mode: Literal["tied", "free"] = "tied" if told_by == "depth" else "free"
    alarms = []
    for k in range(REPLICATES):
        rng = np.random.default_rng([796, 2, k])
        lines = np.cumsum([-3.0, *rng.uniform(0.6, 2.0, 3)])
        ratio = rng.uniform(1.07, 1.3) if mode == "tied" else rng.uniform(1.14, 1.5)
        depths, widths = np.full(4, 5e4), np.full(4, GAMMA)
        (depths if mode == "tied" else widths)[list(PAIRINGS[k % 3][k % 2])] *= ratio
        model = pairing_model(lines, PAIRINGS[k % 3], (mode, mode), 5e4)
        if pairing_messages(fitted(spectrum(four_lines(lines, depths, widths), rng), model)):
            alarms.append(k)
    assert len(alarms) <= 0.01 * REPLICATES, alarms


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("fields", "shifts", "held"),
    [
        ((33.0, 33.0), (0.3, 0.6), True),
        ((48.0, 49.5), (0.27, 0.4), True),
        ((48.0, 49.5), (0.27, 0.4), False),
        ((33.0, 31.0), (0.0, 0.05), False),
    ],
)
def test_no_sextet_fit_warns_of_its_own_sites(
    fields: tuple[float, float], shifts: tuple[float, float], seed: int, *, held: bool
) -> None:
    """Exchanged outer lines run back to the sites of the fit here, also with the names changed."""
    one, other = (
        transmission(zeeman_lines(field, shift, 0.0), 2e4 * POWDER, 0.28)
        for field, shift in zip(fields, shifts, strict=True)
    )
    signal = spectrum(one + other - BASELINE, np.random.default_rng(seed))
    assert pairing_messages(fitted(signal, sextet_pair(fields, shifts, held=held))) == []


def sextet_pair(
    fields: tuple[float, float],
    shifts: tuple[float, float],
    epsilons: tuple[float, float] = (0.0, 0.0),
    *,
    held: bool = False,
) -> MossbauerModel:
    """Give start values for two sextets, 0.1 T and 0.02 mm/s beside the given ones.

    Returns:
        MossbauerModel: Sites ``a`` and ``b``; with ``held`` the quadrupole shifts are held.
    """
    sites = tuple(
        Sextet(
            id=name,
            isomer_shift=shift + side * 0.02,
            hyperfine_field=field - side * 0.1,
            quadrupole_shift=epsilon,
            linewidth=0.3,
            depth=6e4,
            fixed=("quadrupole_shift",) if held else (),
        )
        for name, field, shift, epsilon, side in zip(
            "ab", fields, shifts, epsilons, (1.0, -1.0), strict=True
        )
    )
    return MossbauerModel(sites=sites, baseline=BASELINE)


@pytest.mark.parametrize("case", ["nearby fields", "one field, epsilon held"])
@pytest.mark.usefixtures("model_worked_out_once")
def test_no_fit_of_unlike_sextets_warns_of_another_pairing(case: str) -> None:
    """300 random pairs of sextets that cannot exchange lines: at most 1 % false alarms.

    The fields lie 0.5 to 3 T apart, or the field is one and both quadrupole shifts are held at 0.
    """
    held = case != "nearby fields"
    alarms = []
    for k in range(REPLICATES):
        rng = np.random.default_rng([796, 3, k])
        field = rng.uniform(20.0, 50.0)
        fields = (field, field if held else field + rng.uniform(0.5, 3.0))
        shifts = (rng.uniform(0.0, 0.4), rng.uniform(0.5, 1.1) if held else rng.uniform(0.0, 0.9))
        epsilons = (0.0, 0.0) if held else (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
        clean = np.full(X.size, BASELINE)
        for site in zip(fields, shifts, epsilons, strict=True):
            clean = clean + transmission(zeeman_lines(*site), 2e4 * POWDER) - BASELINE
        model = sextet_pair(fields, shifts, epsilons, held=held)
        if pairing_messages(fitted(spectrum(clean, rng), model)):
            alarms.append(k)
    assert len(alarms) <= 0.01 * REPLICATES, alarms


@pytest.mark.parametrize("mode", ["tied", "free"])
@pytest.mark.usefixtures("model_worked_out_once")
def test_no_fit_with_known_values_held_warns_of_its_own_sites(
    mode: Literal["tied", "free"],
) -> None:
    """300 random sets of four like lines, five ways to hold values: at most 1 % false alarms.

    The held values are those of the pairing that was fitted, so no other one has them.
    """
    shift, splitting = "isomer_shift", "quadrupole_splitting"
    ways: tuple[tuple[tuple[Literal["isomer_shift", "quadrupole_splitting"], ...], ...], ...] = (
        ((shift, splitting), ()),
        ((splitting,), ()),
        ((splitting,), (splitting,)),
        ((shift,), (shift,)),
        ((splitting,), (shift,)),
    )
    alarms = []
    for k in range(REPLICATES):
        rng = np.random.default_rng([796, 4, k])
        lines = np.cumsum([-3.0, *rng.uniform(0.3, 1.8, 3)])
        pairing = PAIRINGS[k % 3]
        sites = tuple(
            site.model_copy(
                update={
                    "isomer_shift": 0.5 * (lines[i] + lines[j]),
                    "quadrupole_splitting": lines[j] - lines[i],
                    "fixed": fixed,
                }
            )
            for site, (i, j), fixed in zip(
                pairing_model(lines, pairing, (mode, mode)).sites, pairing, ways[k % 5], strict=True
            )
        )
        model = MossbauerModel(sites=sites, baseline=BASELINE)
        if pairing_messages(fitted(spectrum(transmission(lines, (5e4,) * 4), rng), model)):
            alarms.append(k)
    assert len(alarms) <= 0.01 * REPLICATES, alarms


@pytest.mark.parametrize("other", [0, 1])
def test_a_fit_started_at_the_listed_values_ends_at_that_pairing(other: int) -> None:
    """The advice of the message: hold a known value and start at the values listed beside it."""
    signal = spectrum(transmission(FOUR_LINES, (5e4,) * 4), np.random.default_rng(1))
    model = pairing_model(FOUR_LINES, PAIRINGS[0])
    (message,) = pairing_messages(fitted(signal, model))
    assert "held in a new fit that starts at the values listed here" in message
    listed = message.split("As good within noise, or better: ")[1].split("; or ")[other]
    numbers = re.findall(r"isomer shift (-?[0-9.]+) and quadrupole splitting ([0-9.]+)", listed)
    known = (FOUR_LINES[0] + FOUR_LINES[2 + other]) / 2.0
    sites = []
    for site, (shift, splitting) in zip(model.sites, numbers, strict=False):
        near = abs(float(shift) - known) < 0.01
        update = {"isomer_shift": known if near else float(shift)}
        update |= {"quadrupole_splitting": float(splitting)}
        fixed = ("isomer_shift",) if near else ()
        sites.append(site.model_copy(update={**update, "fixed": fixed}))
    again = MossbauerModel(sites=tuple(sites), baseline=BASELINE)
    fit = fit_signal(signal, again.fit_model())
    assert fit.outcome.rss / fit.outcome.dof < 1.2
    reading = read_sites(fit, again)
    assert pairing_messages(reading) == []
    assert min(abs(s.isomer_shift.value - known) for s in reading.sites) < 1e-9


def test_a_step_that_overshoots_is_halved() -> None:
    """From centres 0.14 mm/s off, more than half a width, the first full step raises the sum."""
    signal = spectrum(transmission(FOUR_LINES, (5e4,) * 4), np.random.default_rng(1))
    model = pairing_model(FOUR_LINES, PAIRINGS[0], ("free", "free"))
    fit = fit_signal(signal, model.fit_model())
    frame = _frame(fit)
    start = {n: v + 0.14 if n.endswith("center") else v for n, v in frame.fitted.items()}
    settled = _settled(fit, frame, start)
    assert settled.rise == pytest.approx(0.0, abs=0.5)
    for name in "ab":
        for line in (1, 2):
            center = f"{name}_{line}.center"
            assert settled.values[center] == pytest.approx(frame.fitted[center], abs=2e-3)


def like_doublets(count: int) -> tuple[RawSignal, MossbauerModel]:
    """Count doublets of one width and depth side by side, 1.3 mm/s apart.

    Returns:
        tuple[RawSignal, MossbauerModel]: The spectrum and start values at the truth.
    """
    lines = -4.0 + 0.65 * np.arange(2 * count) + 0.05 * np.arange(2 * count) ** 1.5 / count
    sites = tuple(
        Doublet(
            id=f"s{k}",
            isomer_shift=0.5 * (lines[2 * k] + lines[2 * k + 1]),
            quadrupole_splitting=lines[2 * k + 1] - lines[2 * k],
            linewidth=0.27,
            depth=4e4,
        )
        for k in range(count)
    )
    signal = spectrum(transmission(lines, (5e4,) * 2 * count), np.random.default_rng(6))
    return signal, MossbauerModel(sites=sites, baseline=BASELINE)


def test_many_like_sites_share_one_message() -> None:
    """Four like doublets: six pairs of sites with two other pairings each, six of them shown."""
    signal, model = like_doublets(4)
    reading = fitted(signal, model)
    (message,) = pairing_messages(reading)
    (sites,) = [w.sites for w in reading.warnings if ANOTHER_WAY in w.message]
    assert sites == ("s0", "s1", "s2", "s3")
    assert message.startswith("the lines of s0, s1, s2 and s3 can be paired")
    assert "As good within noise, or better, two sites at a time: " in message
    assert message.count("; or ") == 5
    assert "; and 6 more. What can decide" in message
    assert "were tried" not in " ".join(w.message for w in reading.warnings)


@pytest.mark.parametrize(("limit", "tried"), [(6, None), (5, 4), (1, 0)])
def test_a_reading_that_stops_trying_pairings_says_so(
    limit: int, tried: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three doublets have six other pairings; what was not tried is not passed over in silence."""
    monkeypatch.setattr(mossbauer_sites, "MAX_PAIRINGS", limit)
    signal, model = like_doublets(3)
    reading = fitted(signal, model)
    said = [w.message for w in reading.warnings if "were tried" in w.message]
    assert len(said) == (tried is not None)
    if tried is not None:
        assert said[0].startswith(f"only {tried} of the 6 ways to exchange lines")
    listed = [message.count("; or ") + 1 for message in pairing_messages(reading)]
    assert listed == ([] if tried == 0 else [6 if tried is None else tried])


def test_sextets_that_share_their_inner_lines_have_no_other_pairing() -> None:
    """Shift minus epsilon is 0.35 mm/s for both, so the outer exchange only changes the names."""
    shifts, epsilons = (0.2, 0.5), (-0.15, 0.15)
    one, other = (
        transmission(zeeman_lines(33.0, *site), 2e4 * POWDER)
        for site in zip(shifts, epsilons, strict=True)
    )
    signal = spectrum(one + other - BASELINE, np.random.default_rng(8))
    model = sextet_pair((33.0, 33.0), shifts, epsilons)
    fit = fit_signal(signal, model.fit_model())
    ((outer, inner),) = _exchanges(fit, *model.sites)
    assert _moves_a_site(fit, *model.sites, outer)
    assert not _moves_a_site(fit, *model.sites, inner)
    assert other_pairings(fit, model) == ()


@pytest.mark.parametrize(
    ("rise", "noise", "as_well"),
    [
        (-1e6, 1.0, True),
        (0.0, 1.0, True),
        (math.nextafter(9.0, 0.0), 1.0, True),
        (9.0, 1.0, False),
        (math.nextafter(9.0, 10.0), 1.0, False),
        (35.9, 4.0, True),
        (36.0, 4.0, False),
        (math.inf, 1.0, False),
        (math.nan, 1.0, False),
    ],
    ids=[
        *("far below", "no rise", "just below nine", "nine", "just above nine"),
        *("below, noise four", "nine, noise four", "infinite", "not a number"),
    ],
)
def test_a_pairing_fits_as_well_below_nine_noise_variances(
    rise: float, noise: float, *, as_well: bool
) -> None:
    assert _fits_as_well(rise, noise) is as_well


def test_weak_lines_leave_the_pairing_open_though_the_widths_differ() -> None:
    """The strong lines have widths 0.25 and 0.32; the weak ones could belong to either."""
    depths, widths = (5e4, 2.5e3, 5e4, 2.5e3), (0.25, 0.25, 0.32, 0.32)
    signal = spectrum(four_lines(FOUR_LINES, depths, widths), np.random.default_rng(1000))
    model = pairing_model(FOUR_LINES, PAIRINGS[0], ("free", "free"))
    fit = fit_signal(signal, model.fit_model())
    (other,) = other_pairings(fit, model)
    centers = [other.values[f"{name}_{line}.center"] for name in "ab" for line in (1, 2)]
    assert sorted(centers) == pytest.approx(FOUR_LINES, abs=0.1)
    strong = sorted(2.0 * other.values[f"{name}_1.sigma"] for name in "ab")
    assert strong == pytest.approx([0.25, 0.32], abs=0.02)


def test_a_shared_line_leaves_one_other_pairing() -> None:
    """Lines at -1, 0, 0 and 1.5 mm/s: exchanging the two at 0 gives the same sites."""
    lines = (-1.0, 0.0, 0.0, 1.5)
    signal = spectrum(transmission(lines, (5e4,) * 4), np.random.default_rng(2))
    model = pairing_model(lines, PAIRINGS[0])
    fit = fit_signal(signal, model.fit_model())
    (other,) = other_pairings(fit, model)
    splittings = [abs(other.values[f"{s}_2.center"] - other.values[f"{s}_1.center"]) for s in "ab"]
    assert sorted(splittings) == pytest.approx([0.0, 2.5], abs=0.02)


@pytest.mark.parametrize(
    "held",
    [("isomer_shift",), ("quadrupole_splitting",), ("isomer_shift", "quadrupole_splitting")],
    ids=["shift", "splitting", "both"],
)
@pytest.mark.parametrize("held_first", [True, False])
def test_a_known_value_held_in_the_fit_settles_the_pairing(
    held: tuple[Literal["isomer_shift", "quadrupole_splitting"], ...], *, held_first: bool
) -> None:
    """The message advises to hold a known value; a fit that does so is not warned again."""
    signal = spectrum(transmission(FOUR_LINES, (5e4,) * 4), np.random.default_rng(1))
    known = {"isomer_shift": -0.6, "quadrupole_splitting": 0.8, "fixed": held}
    a, b = pairing_model(FOUR_LINES, PAIRINGS[0]).sites
    settled = a.model_copy(update=known)
    sites = (settled, b) if held_first else (b, settled)
    model = MossbauerModel(sites=sites, baseline=BASELINE)
    assert pairing_messages(fitted(signal, model)) == []


@pytest.mark.parametrize("given", ["no sigma", "masked points", "tied beside free"])
def test_pairings_are_found_whatever_the_data_and_the_ties(given: str) -> None:
    """The noise comes from the residuals; masked points are left out; one site may be free."""
    signal = spectrum(transmission(FOUR_LINES, (5e4,) * 4), np.random.default_rng(1))
    modes: tuple[Literal["tied", "free"], Literal["tied", "free"]] = ("tied", "tied")
    data: RawSignal | PreparedSignal = signal
    if given == "no sigma":
        data = raw(X, signal.values, None, axis_unit="mm/s", value_unit="counts")
    elif given == "masked points":
        spike = np.abs(X - 5.0) < 0.1
        data = _masked(signal.model_copy(update={"values": signal.values + 1e6 * spike}), spike)
    else:
        modes = ("tied", "free")
    model = pairing_model(FOUR_LINES, PAIRINGS[0], modes)
    fit = fit_signal(data, model.fit_model())
    assert len(other_pairings(fit, model)) == 2


SEXTET_A: Final = Sextet(
    id="a",
    isomer_shift=0.12,
    hyperfine_field=32.8,
    quadrupole_shift=0.03,
    linewidth=0.27,
    depth=5e4,
)
SEXTET_B: Final = Sextet(
    id="b",
    isomer_shift=0.68,
    hyperfine_field=32.9,
    quadrupole_shift=-0.18,
    linewidth=0.27,
    depth=5e4,
)


@pytest.mark.parametrize(
    ("field", "epsilons", "update", "warned"),
    [
        (33.0, (0.05, -0.2), {}, True),
        (33.0, (0.05, -0.2), {"intensities": "free"}, True),
        (33.5, (0.05, -0.2), {}, False),
        (33.0, (0.0, 0.0), {"quadrupole_shift": 0.0, "fixed": ("quadrupole_shift",)}, False),
        (33.0, (0.05, -0.2), {"gaussian_width": 0.05}, False),
    ],
    ids=["one field", "free depths", "two fields", "epsilon held", "Voigt beside Lorentzian"],
)
def test_the_outer_lines_of_two_sextets_of_one_field_can_change_places(
    field: float,
    epsilons: tuple[float, float],
    update: dict[str, float | str | tuple[str, ...]],
    *,
    warned: bool,
) -> None:
    """Shift plus epsilon comes from the outer lines, shift minus epsilon from the inner four.

    Sites at 0.1 and 0.7 mm/s with epsilon 0.05 and -0.2 are also sites at 0.275 and 0.525 mm/s
    with epsilon 0.225 and -0.375.
    """
    clean = transmission(zeeman_lines(33.0, 0.1, epsilons[0]), 2e4 * POWDER)
    clean = clean + transmission(zeeman_lines(field, 0.7, epsilons[1]), 2e4 * POWDER) - BASELINE
    both = {k: v for k, v in update.items() if k != "gaussian_width"}
    first = SEXTET_A.model_copy(update=dict(update))
    second = SEXTET_B.model_copy(update={**both, "hyperfine_field": field - 0.1})
    model = MossbauerModel(sites=(first, second), baseline=BASELINE)
    messages = pairing_messages(fitted(spectrum(clean, np.random.default_rng(3)), model))
    assert len(messages) == int(warned)
    if warned:
        assert "a known isomer shift or quadrupole shift" in messages[0]
        numbers = re.findall(r"isomer shift (-?[0-9.]+), quadrupole shift (-?[0-9.]+)", messages[0])
        assert len(numbers) == 4
        other = sorted((float(shift), float(epsilon)) for shift, epsilon in numbers[2:])
        assert other == [
            pytest.approx((0.275, 0.225), abs=5e-3),
            pytest.approx((0.525, -0.375), abs=5e-3),
        ]


@pytest.mark.parametrize(("extra", "warned"), [(0.0, True), (0.1, False)])
def test_a_doublet_can_stand_for_the_outer_lines_of_a_sextet(extra: float, *, warned: bool) -> None:
    """Only a doublet as wide and as deep as the outer pair fits there: a rare chance."""
    lines = zeeman_lines(12.0, 0.1, 0.0)
    pair = (lines[0] + 0.4 - extra, lines[5] + 0.4 + extra)
    clean = transmission(lines, 2e4 * POWDER) + transmission(pair, (6e4, 6e4)) - BASELINE
    site = SEXTET_A.model_copy(update={"hyperfine_field": 11.9, "quadrupole_shift": 0.0})
    doublet = Doublet(
        id="b",
        isomer_shift=0.51,
        quadrupole_splitting=pair[1] - pair[0] + 0.03,
        linewidth=0.27,
        depth=5e4,
    )
    model = MossbauerModel(sites=(site, doublet), baseline=BASELINE)
    reading = fitted(spectrum(clean, np.random.default_rng(3)), model)
    assert len(pairing_messages(reading)) == int(warned)


def test_three_sites_are_judged_in_pairs() -> None:
    """Two like sites pair in another way; the third has a depth of its own."""
    lines = (-1.0, -0.2, 0.5, 2.0, 3.0, 4.2)
    clean = transmission(lines, (5e4,) * 4 + (3e4,) * 2)
    third = Doublet(id="c", isomer_shift=3.61, quadrupole_splitting=1.22, linewidth=0.27, depth=3e4)
    model = pairing_model(lines[:4], PAIRINGS[0])
    model = MossbauerModel(sites=(*model.sites, third), baseline=BASELINE)
    reading = fitted(spectrum(clean, np.random.default_rng(4)), model)
    assert [w.sites for w in reading.warnings if ANOTHER_WAY in w.message] == [("a", "b")]


@settings(max_examples=15, deadline=None)
@given(
    gaps=st.tuples(*(st.floats(0.6, 2.0),) * 3),
    depths=st.tuples(*(st.floats(2e4, 8e4),) * 4),
    fitted_as=st.sampled_from(PAIRINGS),
)
def test_other_pairings_hold_the_same_lines(
    gaps: tuple[float, float, float],
    depths: tuple[float, float, float, float],
    fitted_as: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    """Free doublets of one width: each pairing has the four lines, their depths and the sum."""
    lines = np.cumsum([-3.0, *gaps])
    clean = transmission(lines, depths)
    signal = raw(X, clean, np.full(X.size, 1e3), axis_unit="mm/s", value_unit="counts")
    model = pairing_model(lines, fitted_as, ("free", "free"))
    others = other_pairings(fit_signal(signal, model.fit_model()), model)
    assert len(others) == 2
    for other in others:
        names = [f"{site}_{line}" for site in "ab" for line in (1, 2)]
        found = sorted(
            (other.values[f"{n}.center"], -other.values[f"{n}.amplitude"]) for n in names
        )
        np.testing.assert_allclose([center for center, _ in found], lines, atol=1e-3)
        np.testing.assert_allclose([depth for _, depth in found], depths, rtol=1e-2)
        assert other.rise == pytest.approx(0.0, abs=0.05)


def test_a_descending_axis_calibrates_to_the_same_numbers() -> None:
    iron = spectrum(transmission(recorded(IRON), 2e4 * POWDER), np.random.default_rng(12))
    assert iron.sigma is not None
    back = raw(
        iron.axis[::-1],
        iron.values[::-1],
        iron.sigma[::-1],
        axis_unit="mm/s",
        value_unit="counts",
    )
    one, two = fit_alpha_iron(iron), fit_alpha_iron(back)
    assert two.gain == pytest.approx(one.gain, rel=1e-9)
    assert two.resolved_lines == 6


def test_a_spectrum_that_cannot_calibrate_is_refused() -> None:
    values = np.full(X.size, 1e6)
    energy = raw(X, values, np.sqrt(values), axis_unit="eV", value_unit="counts")
    with pytest.raises(MossbauerError, match="needs an axis in mm/s"):
        fit_alpha_iron(energy)
    narrow = np.linspace(-0.2, 0.2, 64)
    flat = np.random.default_rng(13).poisson(1e6, 64).astype(float)
    short = raw(narrow, flat, np.sqrt(flat), axis_unit="mm/s", value_unit="counts")
    with pytest.raises(MossbauerError, match="a calibration needs two"):
        fit_alpha_iron(short)


def test_a_fit_of_another_model_or_axis_is_refused() -> None:
    rng = np.random.default_rng(14)
    sample = spectrum(transmission((-0.1, 0.7), (5e4, 5e4)), rng)
    iron = spectrum(transmission(IRON, 2e4 * POWDER), rng)
    model = MossbauerModel(sites=(START_DOUBLET,), baseline=BASELINE)
    fit = fit_signal(sample, model.fit_model())
    other = MossbauerModel(sites=(START_DOUBLET,), baseline=2 * BASELINE)
    with pytest.raises(MossbauerError, match="not a fit of these sites"):
        read_sites(fit, other)
    built: object = model.fit_model()
    with pytest.raises(MossbauerError, match="not a FitModel") as refused:
        read_sites(fit, built)  # ty: ignore[invalid-argument-type]  # the refusal under test
    assert refused.value.next_step == "pass the MossbauerModel itself, not its fit_model()"
    made = calibrated(sample, iron, fit_alpha_iron(iron))
    with pytest.raises(MossbauerError, match="the fitted spectrum is not the calibrated one"):
        read_sites(fit, model, made)
    # another spectrum on the calibrated axis is another spectrum
    same_axis = raw(
        made.signal.axis, sample.values + 1.0, sample.sigma, axis_unit="mm/s", value_unit="counts"
    )
    with pytest.raises(MossbauerError, match="the fitted spectrum is not the calibrated one"):
        read_sites(fit_signal(same_axis, model.fit_model()), model, made)
    energy = raw(X, sample.values, sample.sigma, axis_unit="eV", value_unit="counts")
    with pytest.raises(MossbauerError, match="not in mm/s"):
        read_sites(fit_signal(energy, model.fit_model()), model)


def test_the_step_keeps_values_and_mask_and_refuses_a_wrong_pair() -> None:
    rng = np.random.default_rng(15)
    iron = spectrum(transmission(IRON, 2e4 * POWDER), rng)
    sample = spectrum(transmission((-0.1, 0.7), (5e4, 5e4)), rng)
    numbers = VelocityCalibration(
        reference=content_hash(iron),
        gain=2.0,
        offset=1.0,
        gain_sigma=0.1,
        offset_sigma=0.1,
        correlation=0.0,
        resolved_lines=6,
    )
    made = calibrated(sample, iron, numbers).signal
    np.testing.assert_allclose(made.axis, (X - 1.0) / 2.0, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(made.values, sample.values)
    assert made.sigma is not None
    assert sample.sigma is not None
    np.testing.assert_array_equal(made.sigma, sample.sigma)
    assert (made.axis_unit, made.value_unit) == ("mm/s", "counts")
    with pytest.raises(PrepInputError, match="another, alpha-iron spectrum"):
        calibrated(sample, sample, numbers)
    energy = raw(X, iron.values, iron.sigma, axis_unit="eV", value_unit="counts")
    with pytest.raises(PrepInputError, match="in mm/s"):
        calibrated(sample, energy, numbers)


def test_sites_need_their_own_ids() -> None:
    with pytest.raises(ValidationError, match="every site needs its own id"):
        MossbauerModel(sites=(START_DOUBLET, START_DOUBLET), baseline=1.0)


@pytest.mark.parametrize("name", ["doublet", "alpha_iron"])
def test_the_examples_of_the_module_pass(name: str) -> None:
    run = run_example(technique_module("mossbauer"), name)
    assert run.failures == ()
    assert run.reading is not None
    assert all(row.sigma is not None for row in run.reading.parameters)


def test_component_names_follow_the_site() -> None:
    model = MossbauerModel(sites=(START_DOUBLET,), baseline=1.0).fit_model()
    assert component_by_id(model, "fe_2").kind == "lorentzian"
    data = FitData(x=tuple(X.tolist()), y=(1.0,) * 512, axis_unit="mm/s", value_unit="counts")
    assert fit_spectrum(FitRequest(model=model, data=data)).request.model == model


@pytest.mark.parametrize(
    ("epsilon", "nearest", "overlap"),
    [(0.4, 0.55, False), (0.6, 0.15, True)],
    ids=["clear", "near"],
)
def test_the_quadrupole_shift_counts_in_the_distance_of_two_lines(
    epsilon: float, nearest: float, *, overlap: bool
) -> None:
    """At 20 T the first line comes near the second; the inner four move together."""
    lines = zeeman_lines(20.0, 0.1, epsilon)
    assert float(np.diff(np.sort(lines)).min()) == pytest.approx(nearest, abs=0.05)
    signal = spectrum(transmission(lines, 2e4 * POWDER), np.random.default_rng(3))
    site = Sextet(
        id="fe",
        isomer_shift=0.12,
        hyperfine_field=20.2,
        quadrupole_shift=epsilon + 0.02,
        linewidth=0.28,
        depth=5e4,
    )
    reading = fitted(signal, MossbauerModel(sites=(site,), baseline=BASELINE))
    assert ("overlapping_sextet_lines" in _kinds(reading)) is overlap
