"""Fits that cannot give a result are refused, and the message names the cause a user can act on.

A mask over the whole axis, a width that starts at zero, an axis in another unit than the model, a
misspelled parameter of a profile and a velocity axis that turns: none of them may end in the start
values or in a message about something else.
"""

import csv
import io
import re
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from tests.prep_signals import fetcher, raw
from tests.test_map_fit import _image

from batch_fixtures import POINTS, template
from spectrafit.assess.profile import profile_likelihood
from spectrafit.fitting import (
    FitData,
    FitError,
    FitRequest,
    MapFitError,
    fit_spectrum,
    map_fit_csv,
    map_fit_report,
    map_items,
    read_map_fit_csv,
    run_batch,
)
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import JointInput, JointRequest
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    TrueVoigtPeak,
    qualified,
)
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.modules.mossbauer_sites import ALPHA_IRON_LINES, MossbauerError, fit_alpha_iron
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.smooth import Smooth
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.project import RawSignal, content_hash
from spectrafit.project.tiers import PreparedSignal
from spectrafit.project.uncertainty import UncertaintyError

type Array = npt.NDArray[np.float64]

_AXIS: Final = np.arange(-50.0, 51.0) / 10.0
_EVERY: Final = tuple(range(_AXIS.size))


def _spec(value: float, *, vary: bool = True) -> ParameterSpec:
    return ParameterSpec(value=value, vary=vary)


def _peak(name: str, center: float, sigma: float = 1.0) -> GaussianPeak:
    return GaussianPeak(id=name, amplitude=_spec(1.0), center=_spec(center), sigma=_spec(sigma))


def _name(parameter: str) -> str:
    return qualified(_peak("a", 0.0), parameter)


def _model(center: float = 0.0, sigma: float = 1.0) -> FitModel:
    level = ConstantBackground(id="bg", c=_spec(0.4, vary=False))
    return FitModel(components=(_peak("a", center, sigma), level))


def _data(
    seed: int = 1, *, axis: Array = _AXIS, masked: tuple[int, ...] = (), noisy: bool = True
) -> FitData:
    noise = np.random.default_rng(seed).normal(0.0, 0.02, axis.size)
    y = 2.0 * np.exp(-0.5 * ((axis - 0.1) / 0.8) ** 2) + 0.4 + noise
    return FitData(
        x=tuple(axis.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.02,) * axis.size if noisy else None,
        axis_unit="eV",
        value_unit="1",
        masked=masked,
    )


def _joint(*spectra: FitData, sigma: float = 1.0) -> JointRequest:
    return JointRequest(
        spectra=tuple(
            JointInput(signal="sha256:" + f"{place + 1:x}" * 64, data=data)
            for place, data in enumerate(spectra)
        ),
        model=_model(sigma=sigma),
        shared=(_name("center"), _name("sigma")),
    )


@pytest.mark.parametrize("noisy", [True, False])
def test_a_spectrum_without_an_unmasked_point_is_not_fitted(*, noisy: bool) -> None:
    with pytest.raises(FitError) as refused:
        fit_spectrum(FitRequest(model=_model(), data=_data(masked=_EVERY, noisy=noisy)))
    assert refused.value.problem == "the spectrum has no unmasked points, so nothing can be fitted"
    assert refused.value.next_step == "check the range of the mask"


def test_one_unmasked_point_with_a_sigma_is_still_fitted() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data(masked=_EVERY[1:])))
    assert "no_dof" in {warning.kind for warning in result.warnings}


@pytest.mark.parametrize("noisy", [True, False])
@pytest.mark.parametrize(("empty", "named"), [((1,), "s1"), ((0, 1), "s0"), ((2,), "s2")])
def test_a_joint_fit_names_the_spectrum_without_an_unmasked_point(
    empty: tuple[int, ...], named: str, *, noisy: bool
) -> None:
    """Its own parameters would stay at their start values beside those of the measured ones."""
    spectra = [_data(k, masked=_EVERY if k in empty else (), noisy=noisy) for k in range(3)]
    with pytest.raises(FitError) as refused:
        fit_joint(_joint(*spectra))
    assert re.fullmatch(
        rf"spectrum {named} \(content id [0-9a-f]{{12}}\) has no unmasked points",
        refused.value.problem,
    )
    assert refused.value.next_step == "check the range of its mask, or leave this spectrum out"


def test_a_joint_fit_of_one_masked_spectrum_is_refused_too() -> None:
    with pytest.raises(FitError, match="has no unmasked points"):
        fit_joint(_joint(_data(masked=_EVERY)))


def test_a_width_that_starts_at_zero_is_named() -> None:
    """The centre lies on a point, where a width of zero gives 0 / 0."""
    for run in (
        lambda: fit_spectrum(FitRequest(model=_model(sigma=0.0), data=_data())),
        lambda: fit_joint(_joint(_data(1), sigma=0.0)),
        lambda: fit_joint(_joint(_data(1), _data(2), sigma=0.0)),
    ):
        with pytest.raises(FitError, match="returned an endpoint where the model is not") as told:
            run()
        assert told.value.next_step == "give a.sigma a start value above 0"


def test_every_width_that_starts_at_zero_is_named_and_no_other() -> None:
    """The zero of ``gamma`` in a Voigt line is a Gaussian line, so it is no cause."""
    voigt = TrueVoigtPeak(
        id="v", amplitude=_spec(1.0), center=_spec(1.0), sigma=_spec(1.0), gamma=_spec(0.0)
    )
    model = FitModel(components=(_peak("a", 0.0, 0.0), voigt, _peak("b", 2.0, 0.0)))
    with pytest.raises(FitError, match="the model is not finite") as told:
        fit_spectrum(FitRequest(model=model, data=_data()))
    assert told.value.next_step == "give a.sigma, b.sigma a start value above 0"


def _undetermined(model: FitModel, axis: Array) -> dict[str, str]:
    result = fit_spectrum(FitRequest(model=model, data=_data(axis=axis)))
    return {
        warning.parameters[0]: warning.message
        for warning in result.warnings
        if warning.kind == "likely_undetermined"
    }


def test_a_centre_in_another_unit_than_the_axis_is_said_to_lie_outside_it() -> None:
    told = _undetermined(_model(center=8979.0), np.linspace(8.94, 9.04, 101))
    hint = "a.center starts at 8979, outside the data range 8.94 to 9.04: check the unit of the"
    assert set(told) == {_name("amplitude"), _name("center"), _name("sigma")}
    assert hint in told[_name("center")]
    assert "outside the data range" not in told[_name("amplitude")]


def test_a_centre_on_the_axis_gets_no_word_about_the_unit() -> None:
    """A width far below the steps leaves the parameters without effect, also at the last point."""
    for center in (0.05, float(_AXIS[-1])):
        told = _undetermined(_model(center=center, sigma=1e-9), _AXIS + 0.02 * (center == 0.05))
        assert _name("center") in told
        assert all("outside" not in message for message in told.values())


def test_a_misspelled_name_of_a_profile_lists_the_free_parameters() -> None:
    result = fit_spectrum(FitRequest(model=_model(), data=_data()))
    with pytest.raises(UncertaintyError) as refused:
        profile_likelihood(result, names=("a.centre",))
    assert refused.value.problem == "'a.centre' is no parameter of this fit"
    assert refused.value.next_step == "use one of a.amplitude, a.center, a.sigma"


_VELOCITY: Final = np.linspace(-10.0, 10.0, 256)


def _iron(axis: Array, velocity: Array) -> RawSignal:
    """Draw six dips of alpha-iron at the true velocities, on whatever axis the file has.

    Returns:
        RawSignal: The spectrum.
    """
    depths = 2e4 * np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])
    apart = (velocity[:, None] - np.array(ALPHA_IRON_LINES)) / 0.14
    clean = 1e6 - (depths / (1.0 + apart**2)).sum(axis=1)
    counts = np.random.default_rng(7).poisson(clean).astype(np.float64)
    return raw(axis, counts, np.sqrt(counts), axis_unit="mm/s", value_unit="counts")


@pytest.mark.parametrize("first", [1, -1])
def test_an_unfolded_velocity_axis_is_refused(first: int) -> None:
    there_and_back = np.concatenate([_VELOCITY[::first], _VELOCITY[::-first]])
    with pytest.raises(MossbauerError) as refused:
        fit_alpha_iron(_iron(there_and_back, there_and_back))
    assert refused.value.problem == "the velocities run up and down, not in one direction"
    assert refused.value.next_step == "fold the spectrum first, then calibrate"


def test_velocities_that_fall_or_repeat_run_in_one_direction() -> None:
    repeated = _VELOCITY.copy()
    repeated[100] = repeated[99]
    for axis in (_VELOCITY[::-1], repeated):
        assert fit_alpha_iron(_iron(axis, axis)).resolved_lines == 6


def test_channel_numbers_are_named_as_a_cause_of_a_calibration_without_a_gain() -> None:
    with pytest.raises(MossbauerError, match="gives no positive gain") as refused:
        fit_alpha_iron(_iron(np.arange(256.0), _VELOCITY))
    assert "the axis holds velocities in mm/s, not channel numbers" in refused.value.next_step


def _calibration(iron: RawSignal) -> VelocityCalibration:
    return VelocityCalibration(
        reference=content_hash(iron),
        gain=1.25,
        offset=0.5,
        gain_sigma=1e-3,
        offset_sigma=1e-3,
        correlation=0.0,
        resolved_lines=6,
    )


def _smoothed(source: RawSignal | PreparedSignal) -> PreparedSignal:
    step = Smooth.model_validate(
        {"source": content_hash(source), "method": {"method": "moving_average", "window": 3}}
    )
    return step.run(fetcher(source)).signal


def _calibrated(
    source: RawSignal | PreparedSignal, iron: RawSignal, *others: PreparedSignal | RawSignal
) -> PreparedSignal:
    step = CalibrateVelocity(
        source=content_hash(source), reference=content_hash(iron), calibration=_calibration(iron)
    )
    return step.run(fetcher(source, iron, *others)).signal


def test_a_spectrum_is_calibrated_only_once_whatever_lies_between() -> None:
    iron = _iron(_VELOCITY, _VELOCITY)
    recorded = raw([0.5, 1.75, 3.0, 4.25], [1.0, 2.0, 6.0, 1.0], axis_unit="mm/s")
    once = _calibrated(recorded, iron)
    assert once.axis.tolist() == [0.0, 1.0, 2.0, 3.0]
    smooth = _smoothed(once)
    twice_smooth = _smoothed(smooth)
    for source in (once, smooth, twice_smooth):
        with pytest.raises(PrepInputError) as refused:
            _calibrated(source, iron, recorded, once, smooth)
        assert "is calibrated already" in refused.value.problem
        assert "as it was recorded" in refused.value.next_step
        assert "sha256" not in str(refused.value)


def test_smoothing_before_or_after_one_calibration_gives_the_same_numbers() -> None:
    iron = _iron(_VELOCITY, _VELOCITY)
    recorded = raw([0.5, 1.75, 3.0, 4.25], [1.0, 2.0, 6.0, 1.0], axis_unit="mm/s")
    after = _smoothed(_calibrated(recorded, iron))
    before = _calibrated(_smoothed(recorded), iron, recorded)
    assert after.axis.tolist() == before.axis.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert after.values.tolist() == before.values.tolist()
    assert after.values[1] == 3.0


def _report_text(*, failed: bool) -> str:
    """Fit a map of 4 pixels, one of them without enough points where asked, and write its report.

    Returns:
        str: The CSV text: 7 rows per fitted pixel, one for a failed one.
    """
    flags = np.zeros((4, POINTS), dtype=np.bool_)
    flags[1, 2:] = failed
    plane = _image(flags=flags)
    table = run_batch(map_items(plane), template(), seed_policy="propose")
    text = map_fit_csv(map_fit_report(plane, table))
    assert map_fit_csv(read_map_fit_csv(text)) == text
    return text


def _damaged(text: str, damage: str) -> str:
    """Lose, double or swap rows of the third pixel, or lose the last row of the last pixel.

    The lines keep the number of rows they stated.

    Returns:
        str: The CSV text.
    """
    header, *lines = csv.reader(io.StringIO(text, newline=""))
    own = [k for k, cells in enumerate(lines) if cells[header.index("index")] == "2"]
    first, second = own[1], own[2]
    if damage == "lost":
        del lines[first]
    elif damage == "doubled":
        lines.insert(first, lines[first])
    elif damage == "swapped":
        lines[first], lines[second] = lines[second], lines[first]
    else:
        del lines[-1]
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows([header, *lines])
    return buffer.getvalue()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize(
    ("damage", "pixel"), [("lost", 2), ("doubled", 2), ("swapped", 2), ("last", 3)]
)
def test_a_report_that_lost_doubled_or_swapped_a_row_is_refused(
    damage: str, pixel: int, *, failed: bool
) -> None:
    """A true report reads back equal first, also with a failed pixel, which has one row.

    The count tells that a line is missing or doubled, the other pixels tell where.
    """
    text = _report_text(failed=failed)
    with pytest.raises(MapFitError) as refused:
        read_map_fit_csv(_damaged(text, damage))
    where = f"pixel {pixel} has other parameters, or in another order, than pixel 0"
    stated = 22 if failed else 28
    found = {"lost": stated - 1, "doubled": stated + 1, "swapped": stated, "last": stated - 1}
    counted = (
        f"the file has {found[damage]} lines below its header, but its row_count is '{stated}': "
        "it was cut off or changed; "
    )
    assert refused.value.problem == ("" if damage == "swapped" else counted) + where


def test_a_failed_pixel_with_two_rows_is_refused() -> None:
    header, *lines = _report_text(failed=True).splitlines()
    own = next(k for k, line in enumerate(lines) if ",pixel 1," in line)
    text = "\n".join([header, *lines[: own + 1], *lines[own:]]) + "\n"
    with pytest.raises(MapFitError, match="pixel 1 has 2 rows without a parameter"):
        read_map_fit_csv(text)
