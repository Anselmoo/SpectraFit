"""A component the data do not need warns ``component_not_required``.

For every component with a declared amplitude and a free centre, the fit is refitted
without it from the endpoint of the other parameters; ``dchi2 = (chi2 without k - chi2 at the
endpoint) / s^2`` with ``s^2 = 1`` when sigma is given. The T0 verdict gets
``component_not_required`` when ``dchi2 < 20.65``. The Wald test and its reason
``component_not_significant`` stay as they are. The reason's plain sentence reaches
``FitResult.shown_warnings`` and states the component, the measured dchi2 and the threshold
20.65. A component with a fixed centre is not tested.

Every test goes through `fit_spectrum`, the entry the coverage gate uses. The D1, G1 and G3
replicates come from `case_request` of the gate cases at base seed 20261107, absolute row.
Drop-one dchi2 measured on darwin-arm64: D1 replicate 197 7.25 and 372 5.37 (both components; the
Wald test flags neither fit), D1 replicate 0 1.55 (the Wald test flags it too); G3 replicates 0 to 3
242 to 304 (a right fit at full shoulder amplitude).
"""

import re
from typing import Final

import numpy as np
import pytest

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.synthetic.gate_cases import CaseName, case_request

REASON: Final[str] = "component_not_required"
"""The verdict reason of the drop-one test."""

THRESHOLD_TEXT: Final[str] = "20.65"
"""The threshold T on dchi2 as the plain sentence states it."""

BASE_SEED: Final[int] = 20261107
"""The gate's default base seed, at which the replicates were measured."""

DCHI2_TOLERANCE: Final[float] = 0.06
"""How far the stated dchi2 may lie from the darwin-arm64 value (rounding and platform)."""

_NUMBER: Final = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _gate_fit(case: CaseName, replicate: int) -> FitResult:
    """Fit one replicate of a gate case on the absolute row at `BASE_SEED`.

    Args:
        case (CaseName): The gate case, ``D1``, ``G1`` or ``G3``.
        replicate (int): The replicate.

    Returns:
        FitResult: The result of `fit_spectrum`.
    """
    request = case_request(case, replicate, "absolute", base_seed=BASE_SEED)
    return fit_spectrum(request)


def _required_messages(result: FitResult) -> str:
    """Return the joined messages of every shown ``component_not_required`` warning.

    One warning per component or one for all are both accepted: the test reads the joined text.

    Args:
        result (FitResult): The fit.

    Returns:
        str: The messages joined by a newline; empty when there is none.
    """
    return "\n".join(w.message for w in result.shown_warnings if w.kind == REASON)


def _numbers(message: str) -> list[float]:
    """Return every number written in a message.

    Args:
        message (str): The text.

    Returns:
        list[float]: The numbers in order.
    """
    return [float(m) for m in _NUMBER.findall(message)]


@pytest.mark.parametrize(("replicate", "dchi2"), [(197, 7.25), (372, 5.37)])
def test_a_silent_wrong_d1_split_warns_that_a_component_is_not_required(
    replicate: int, dchi2: float
) -> None:
    """D1 replicates that no other check flags get the reason and its sentence.

    The sentence names the component as ``component a`` or ``component b`` (the D1 ids, anchored
    because the bare letter ``a`` is an English word), states the measured dchi2 and 20.65.
    """
    result = _gate_fit("D1", replicate)
    assert REASON in result.uncertainty.verdict.reasons
    message = _required_messages(result)
    assert message, "no shown warning of kind component_not_required"
    assert re.search(r"component\s+[`'\"]?[ab][`'\"]?(?![\w.])", message), message
    assert THRESHOLD_TEXT in message
    assert any(abs(value - dchi2) <= DCHI2_TOLERANCE for value in _numbers(message)), message


@pytest.mark.parametrize("replicate", [0, 1, 2])
def test_a_right_single_peak_fit_does_not_warn(replicate: int) -> None:
    """A G1 fit (one peak, right) has nothing to drop against, so the reason is absent."""
    result = _gate_fit("G1", replicate)
    assert REASON not in result.uncertainty.verdict.reasons
    assert not _required_messages(result)


@pytest.mark.parametrize("replicate", [0, 1, 2, 3])
def test_a_g3_shoulder_at_full_amplitude_does_not_warn(replicate: int) -> None:
    """A right G3 fit at full shoulder amplitude (drop-one dchi2 242 to 304) keeps no reason."""
    result = _gate_fit("G3", replicate)
    assert REASON not in result.uncertainty.verdict.reasons
    assert not _required_messages(result)


def test_component_not_significant_is_still_emitted_where_it_is_today() -> None:
    """D1 replicate 0 has ``component_not_significant``, whatever the drop-one test adds."""
    result = _gate_fit("D1", 0)
    assert "component_not_significant" in result.uncertainty.verdict.reasons
    assert "component_not_significant" in {w.kind for w in result.shown_warnings}


def _stray_request(*, stray_centre_free: bool) -> FitRequest:
    """Return a hand-made fit: one real Gaussian and a stray Gaussian on flat noise.

    Data: x = 0..100 in 201 points, a constant 10 and a Gaussian of area 100, centre 50, width 4,
    plus normal noise of sigma 1 from ``default_rng(7)``; sigma 1 is given (absolute row). The
    model adds ``stray``, a Gaussian of fixed width 4 started at 20 with its centre in [10, 30].
    Measured on darwin-arm64: setting the stray amplitude to 0 with all else held raises chi2 by
    3.15 (free centre) or 0.12 (fixed centre), an upper bound on the refit dchi2, far below 20.65;
    removing ``peak`` leaves its whole signal (S/N about 10 over 20 points) unexplained.

    Args:
        stray_centre_free (bool): Whether the stray centre varies (tested) or is fixed (not
            tested).

    Returns:
        FitRequest: The request.
    """
    x = np.linspace(0.0, 100.0, 201)
    truth = 10.0 + 100.0 / (4.0 * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((x - 50.0) / 4.0) ** 2)
    y = truth + np.random.default_rng(7).normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(1.0 for _ in range(x.size)),
        axis_unit="1",
        value_unit="1",
    )
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0)),
            GaussianPeak(
                id="peak",
                amplitude=ParameterSpec(value=100.0, min=0.0),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0, min=0.5),
            ),
            GaussianPeak(
                id="stray",
                amplitude=ParameterSpec(value=0.5),
                center=ParameterSpec(value=20.0, vary=stray_centre_free, min=10.0, max=30.0),
                sigma=ParameterSpec(value=4.0, vary=False),
            ),
        )
    )
    return FitRequest(model=model, data=data)


def test_a_component_the_data_do_not_need_fires_and_a_needed_one_does_not() -> None:
    """The stray (dchi2 at most 3.15) is named ``component stray``; the real peak is not named."""
    result = fit_spectrum(_stray_request(stray_centre_free=True))
    assert REASON in result.uncertainty.verdict.reasons
    message = _required_messages(result)
    assert re.search(r"component\s+[`'\"]?stray(?![\w.])", message), message
    assert not re.search(r"component\s+[`'\"]?peak(?![\w.])", message), message
    assert THRESHOLD_TEXT in message
    assert any(0.0 <= value <= 3.2 for value in _numbers(message)), message


def test_a_component_with_a_fixed_centre_is_not_tested() -> None:
    """A fixed-centre stray (dchi2 at most 0.12) keeps the Wald test only."""
    result = fit_spectrum(_stray_request(stray_centre_free=False))
    assert REASON not in result.uncertainty.verdict.reasons
    assert not _required_messages(result)
    assert "component_not_significant" in result.uncertainty.verdict.reasons
