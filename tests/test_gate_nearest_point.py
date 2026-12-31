"""The synthetic gate finds the point nearest a peak centre with the one index rule.

The gate calls `spectrafit.signal.nearest_index`, which must give what ``argmin(abs(axis -
centre))`` gives, ties included.
"""

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.model.components import ArctanStep, GaussianPeak, LorentzianPeak
from spectrafit.synthetic.gate import _CASE_BY_NAME, _nearest_point, _parameter_snr
from spectrafit.synthetic.gate_cases import case_spec
from spectrafit.synthetic.generate import generate


def _axis(n: int, step: float) -> npt.NDArray[np.float64]:
    return np.arange(n, dtype=np.float64) * step


def test_a_value_halfway_between_two_points_goes_to_the_lower_index() -> None:
    axis = np.array([0.0, 1.0, 2.0, 3.0])
    assert _nearest_point(axis, 1.5) == 1
    assert int(np.argmin(np.abs(axis - 1.5))) == 1


def test_a_halfway_value_on_a_descending_axis_goes_to_the_lower_index() -> None:
    axis = np.array([3.0, 2.0, 1.0, 0.0])
    assert _nearest_point(axis, 1.5) == 1
    assert int(np.argmin(np.abs(axis - 1.5))) == 1


@pytest.mark.parametrize(("value", "index"), [(-5.0, 0), (300.0, 3)])
def test_a_value_outside_the_axis_belongs_to_the_nearest_end(value: float, index: int) -> None:
    axis = np.array([0.0, 1.0, 2.0, 3.0])
    assert _nearest_point(axis, value) == index == int(np.argmin(np.abs(axis - value)))


@given(
    n=st.integers(min_value=2, max_value=200),
    step=st.sampled_from([0.25, 0.5, 1.0, 2.0, 0.1]),
    value=st.floats(min_value=-50.0, max_value=300.0, allow_nan=False),
    descending=st.booleans(),
)
def test_it_agrees_with_the_argmin_it_replaced(
    n: int, step: float, value: float, *, descending: bool
) -> None:
    axis = _axis(n, step)[::-1].copy() if descending else _axis(n, step)
    assert _nearest_point(axis, value) == int(np.argmin(np.abs(axis - value)))


@given(n=st.integers(min_value=2, max_value=200), k=st.integers(min_value=0, max_value=198))
def test_every_midpoint_of_an_exact_grid_goes_to_the_lower_index(n: int, k: int) -> None:
    axis = _axis(n, 0.5)
    lower = k % (n - 1)
    assert _nearest_point(axis, (axis[lower] + axis[lower + 1]) / 2.0) == lower


def test_every_gate_centre_resolves_as_the_argmin_it_replaced() -> None:
    checked = 0
    for case in _CASE_BY_NAME:
        signal = generate(case_spec(case, 0))
        axis = np.asarray(signal.axis)
        for component in signal.spec.model.components:
            if isinstance(component, GaussianPeak | LorentzianPeak | ArctanStep):
                centre = component.center.value
                assert _nearest_point(axis, centre) == int(np.argmin(np.abs(axis - centre)))
                checked += 1
    assert checked > 0


def test_the_gate_snr_table_is_finite_for_every_case() -> None:
    for case in _CASE_BY_NAME:
        table = _parameter_snr(case)
        assert table
        assert all(np.isfinite(value) and value > 0.0 for value in table.values())
