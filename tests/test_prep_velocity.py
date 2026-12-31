"""The calibrate_velocity step: one linear map of the axis, two spectra as parents."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from tests.prep_signals import raw

from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.project.hashing import content_hash
from spectrafit.project.tiers import RawSignal

IRON = raw([-5.0, 0.0, 5.0], [9.0, 8.0, 9.0], axis_unit="mm/s", value_unit="counts")


def _numbers(gain: float, offset: float) -> VelocityCalibration:
    return VelocityCalibration(
        reference=content_hash(IRON),
        gain=gain,
        offset=offset,
        gain_sigma=0.1,
        offset_sigma=0.2,
        correlation=0.3,
        resolved_lines=6,
    )


def _run(
    sample: RawSignal, iron: RawSignal, calibration: VelocityCalibration
) -> ReportedPreview[VelocityCalibration]:
    held: dict[str, BaseModel] = {content_hash(signal): signal for signal in (sample, iron)}
    step = CalibrateVelocity(
        source=content_hash(sample), reference=content_hash(iron), calibration=calibration
    )
    return step.run(held.__getitem__)


@given(
    gain=st.floats(0.5, 2.0),
    offset=st.floats(-1.0, 1.0),
    velocities=st.lists(st.integers(-1000, 1000), min_size=2, max_size=20, unique=True),
)
def test_a_recorded_velocity_comes_back_true(
    gain: float, offset: float, velocities: list[int]
) -> None:
    """Recording ``gain v + offset`` and calibrating gives every ``v`` back; the values stay."""
    true = np.array(sorted(velocities)) / 100.0
    sample = raw(gain * true + offset, true**2, axis_unit="mm/s", value_unit="counts")
    made = _run(sample, IRON, _numbers(gain, offset)).signal
    assert made.operation.name == "calibrate_velocity"
    np.testing.assert_allclose(made.axis, true, rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(made.values, true**2)


def test_the_result_names_both_spectra_and_the_report_repeats_the_numbers() -> None:
    sample = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3], axis_unit="mm/s")
    numbers = _numbers(2.0, 1.0)
    out = _run(sample, IRON, numbers)
    assert out.signal.axis.tolist() == [-0.5, 0.0, 0.5]
    assert out.signal.sigma is not None
    assert out.signal.sigma.tolist() == [0.1, 0.2, 0.3]
    assert out.signal.parents == (content_hash(sample), content_hash(IRON))
    assert out.signal.value_unit == "a.u."
    assert out.content_id == content_hash(out.signal)
    assert out.report == numbers
    assert out.signal.operation.name == CalibrateVelocity.kind


def test_a_calibration_measured_on_another_spectrum_is_refused() -> None:
    """The lineage names the spectrum the numbers come from, so the step checks that it does."""
    sample = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], axis_unit="mm/s")
    other = raw([-5.0, 0.0, 5.0], [9.0, 8.0, 8.5], axis_unit="mm/s", value_unit="counts")
    with pytest.raises(PrepInputError, match="the calibration was measured on sha256:") as refused:
        _run(sample, other, _numbers(1.0, 0.0))
    assert content_hash(IRON) in refused.value.problem


def test_a_step_without_a_calibration_or_a_reference_is_no_step() -> None:
    content_id = content_hash(IRON)
    for given_fields in ({"reference": content_id}, {"calibration": _numbers(1.0, 0.0)}):
        with pytest.raises(ValidationError, match="Field required"):
            CalibrateVelocity.model_validate({"source": content_id, **given_fields})


def test_one_spectrum_twice_or_another_unit_is_refused() -> None:
    energy = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], axis_unit="eV")
    velocity = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], axis_unit="mm/s")
    for sample, iron in ((velocity, velocity), (energy, IRON), (velocity, energy)):
        with pytest.raises(PrepInputError, match="calibrate_velocity needs a sample and another"):
            _run(sample, iron, _numbers(1.0, 0.0))


@pytest.mark.parametrize("gain", [0.0, -1.0, float("inf"), float("nan")])
def test_a_gain_must_be_positive_and_finite(gain: float) -> None:
    with pytest.raises(ValidationError):
        _numbers(gain, 0.0)
