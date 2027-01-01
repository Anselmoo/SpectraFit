"""A sigma correlated between points is stored on the signal and refused by the fit.

Smoothing and interpolation make neighbouring points share inputs; their diagonal sigma is
not the covariance, so a fit that takes it as independent understates its parameter
uncertainty by about the square root of the smoothing width. The flag travels in `PreparedSignal`
and `fit_data_from_signal` stops on it.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.prep_signals import prepared, raw

from spectrafit.fitting import FitError, fit_data_from_signal
from spectrafit.prep.base import merged_signal
from spectrafit.prep.mask import Mask, ValueRange, mask_points
from spectrafit.prep.merge import Merge, merge_signals
from spectrafit.prep.regrid import Regrid, regrid_signal
from spectrafit.prep.smooth import MovingAverage, Smooth, smooth_signal
from spectrafit.project import PreparedSignal, RawSignal, content_hash

N = 40
AXIS = np.arange(float(N))
VALUES = np.sin(AXIS / 5.0)
SIGMA = np.full(N, 0.1)


def _smooth(signal: RawSignal | PreparedSignal) -> PreparedSignal:
    step = Smooth(source=content_hash(signal), method=MovingAverage(window=5))
    return smooth_signal(step, signal)[0]


def _regrid(signal: RawSignal | PreparedSignal, method: str) -> PreparedSignal:
    target = (
        {"kind": "uniform", "start": 0.5, "stop": 30.5, "step": 1.0}
        if method == "linear"
        else {"kind": "factor", "factor": [2]}
    )
    step = Regrid.model_validate(
        {"source": content_hash(signal), "method": method, "target": target}
    )
    return regrid_signal(step, signal)[0]


def _merge(*signals: RawSignal | PreparedSignal, weighting: str) -> PreparedSignal:
    step = Merge.model_validate(
        {"sources": [content_hash(s) for s in signals], "weighting": weighting}
    )
    return merge_signals(step, signals)[0]


# --- the field ---------------------------------------------------------------------------


def test_the_flag_defaults_to_false_and_is_left_out_of_the_stored_body() -> None:
    signal = prepared(AXIS, VALUES, sigma=SIGMA)
    assert signal.sigma_correlated is False
    assert "sigma_correlated" not in signal.model_dump(mode="json", exclude_defaults=True)


def test_a_correlated_flag_without_sigma_is_refused() -> None:
    with pytest.raises(ValidationError, match="sigma_correlated is only stored together"):
        PreparedSignal.model_validate(
            prepared(AXIS, VALUES).model_dump() | {"sigma_correlated": True}
        )


def test_the_flag_changes_the_content_id_only_when_true() -> None:
    plain = prepared(AXIS, VALUES, sigma=SIGMA)
    flagged = plain.model_copy(update={"sigma_correlated": True})
    assert content_hash(flagged) != content_hash(plain)
    again = plain.model_copy(update={"sigma_correlated": False})
    assert content_hash(again) == content_hash(plain)


# --- which steps set it ------------------------------------------------------------------


def test_smooth_sets_it_whenever_it_outputs_sigma() -> None:
    assert _smooth(raw(AXIS, VALUES, SIGMA)).sigma_correlated is True
    without = _smooth(raw(AXIS, VALUES))
    assert without.sigma is None
    assert without.sigma_correlated is False


def test_linear_regrid_sets_it_with_sigma_and_binning_keeps_the_inputs() -> None:
    signal = raw(AXIS, VALUES, SIGMA)
    assert _regrid(signal, "linear").sigma_correlated is True
    assert _regrid(raw(AXIS, VALUES), "linear").sigma_correlated is False
    for method in ("bin_mean", "bin_sum"):
        assert _regrid(signal, method).sigma_correlated is False
        assert _regrid(_smooth(signal), method).sigma_correlated is True


def test_a_one_input_step_copies_the_flag_and_mask_keeps_it() -> None:
    smoothed = _smooth(raw(AXIS, VALUES, SIGMA))
    step = Mask(
        source=content_hash(smoothed), methods=(ValueRange(lo=-5.0),), reason="no point below -5"
    )
    assert mask_points(step, smoothed)[0].sigma_correlated is True


def test_merge_sets_it_only_when_it_interpolates_or_a_source_has_it() -> None:
    a, b = raw(AXIS, VALUES, SIGMA), raw(AXIS, VALUES + 0.1, SIGMA)
    assert _merge(a, b, weighting="inverse_variance").sigma_correlated is False
    shifted = raw(AXIS + 0.5, VALUES, SIGMA)
    assert _merge(a, shifted, weighting="inverse_variance").sigma_correlated is True
    assert _merge(_smooth(a), b, weighting="inverse_variance").sigma_correlated is True
    no_sigma = _merge(
        raw(AXIS, VALUES), shifted.model_copy(update={"sigma": None}), weighting="equal"
    )
    assert no_sigma.sigma is None
    assert no_sigma.sigma_correlated is False


@given(st.lists(st.sampled_from(["smooth", "bin_mean", "mask"]), max_size=4))
@settings(max_examples=30, deadline=None)
def test_once_correlated_a_chain_of_one_input_steps_stays_correlated(chain: list[str]) -> None:
    signal: RawSignal | PreparedSignal = _smooth(raw(AXIS, VALUES, SIGMA))
    for kind in chain:
        if kind == "smooth":
            signal = _smooth(signal)
        elif kind == "bin_mean":
            signal = _regrid(signal, "bin_mean")
        else:
            step = Mask(source=content_hash(signal), methods=(ValueRange(lo=-5.0),), reason="range")
            signal = mask_points(step, signal)[0]
        if signal.axis.size < 12:
            break
    assert isinstance(signal, PreparedSignal)
    assert signal.sigma_correlated is True


# --- the fit refuses it ------------------------------------------------------------------


def test_the_fit_refuses_a_correlated_sigma_with_a_next_step() -> None:
    smoothed = _smooth(raw(AXIS, VALUES, SIGMA))
    with pytest.raises(FitError) as error:
        fit_data_from_signal(smoothed)
    assert str(error.value) == (
        "the signal's sigma is correlated between points (smoothed or interpolated), so a fit "
        "would understate the parameter uncertainty. "
        "Next step: fit the signal before smoothing or interpolation, or drop its sigma."
    )


def test_the_fit_takes_an_uncorrelated_sigma_and_a_smoothed_signal_without_sigma() -> None:
    assert fit_data_from_signal(raw(AXIS, VALUES, SIGMA)).sigma is not None
    assert fit_data_from_signal(_smooth(raw(AXIS, VALUES))).sigma is None


def test_the_fan_in_builder_flags_only_what_it_is_told_and_never_without_sigma() -> None:
    a, b = raw(AXIS, VALUES, SIGMA), raw(AXIS, VALUES + 0.1, SIGMA)
    sources = (content_hash(a), content_hash(b))
    step = Merge.model_validate({"sources": sources})

    def build(sigma: np.ndarray | None) -> PreparedSignal:
        return merged_signal(step, sources, (a, b), AXIS, VALUES, sigma=sigma)

    def build_correlated(sigma: np.ndarray | None) -> PreparedSignal:
        return merged_signal(step, sources, (a, b), AXIS, VALUES, sigma=sigma, correlates=True)

    assert build(SIGMA).sigma_correlated is False
    assert build_correlated(SIGMA).sigma_correlated is True
    assert build_correlated(None).sigma_correlated is False
