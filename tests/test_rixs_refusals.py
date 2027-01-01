"""A RIXS plane whose new axis misses it is refused, with the range that it covers.

A map without one value must not come back with only its report to say so.
"""

from typing import Final

import numpy as np
import pytest
from tests.image_fixtures import Array, image

from spectrafit.modules.rixs_map import EnergyTransfer, energy_transfer_map
from spectrafit.prep.base import PrepInputError
from spectrafit.project.maps import SignalMap

_INCIDENT: Final = np.array([850.0, 851.0, 852.0])
_EMISSION: Final = 840.0 + np.arange(11.0)


def _plane(
    incident: Array = _INCIDENT, masked_from: float | None = None, emission: Array = _EMISSION
) -> SignalMap:
    """Build a plane of ones; the transfers of a row run from E - 850.5 to E - 839.5.

    Args:
        incident (Array): The incident energies.
        masked_from (float | None): The transfer from which on every point is masked, or None.
        emission (Array): The emission energies; the transfers above hold for the default.

    Returns:
        SignalMap: The plane.
    """
    transfer = incident[:, None] - emission[None, :]
    masked = transfer >= (np.inf if masked_from is None else masked_from)
    return image(
        np.where(masked, np.nan, 1.0),
        masked=masked,
        rows=incident,
        axis=emission,
        names=("incident_energy", "emission_energy"),
        unit="eV",
    )


@pytest.mark.parametrize(("lo", "hi"), [(50.0, 60.0), (-9.0, -2.0)])
def test_a_range_beside_the_plane_is_refused_with_the_range_it_covers(lo: float, hi: float) -> None:
    with pytest.raises(PrepInputError) as refused:
        energy_transfer_map(_plane(), EnergyTransfer(step=0.5, lo=lo, hi=hi))
    assert refused.value.problem == (
        f"no point of the plane has an energy transfer from {lo:g} to {hi:g} eV; "
        "the plane covers -0.5 to 12.5 eV"
    )
    assert "choose lo and hi inside that range" in refused.value.next_step
    assert "both energies are in the unit" in refused.value.next_step


def test_an_incident_energy_read_in_the_wrong_unit_is_refused_with_its_range() -> None:
    with pytest.raises(PrepInputError, match=r"covers 849149\.5 to 851160\.5 eV"):
        energy_transfer_map(_plane(1000.0 * _INCIDENT), EnergyTransfer(step=0.5, lo=0.0, hi=5.0))


def test_a_range_whose_points_are_all_masked_says_that() -> None:
    plane = _plane(masked_from=5.0)
    with pytest.raises(PrepInputError) as refused:
        energy_transfer_map(plane, EnergyTransfer(step=0.5, lo=7.0, hi=9.0))
    assert refused.value.problem == (
        "every point of the plane with an energy transfer from 7 to 9 eV is masked"
    )
    assert "covers" not in str(refused.value)
    assert refused.value.next_step == "choose another range, or check the mask"


_APART: Final = np.array([850.0, 900.0, 960.0])
"""Rows that cover -0.5 to 10.5, 49.5 to 60.5 and 109.5 to 120.5 eV."""


@pytest.mark.parametrize(
    ("lo", "hi", "gap"),
    [
        (20.0, 30.0, "10.5 to 49.5"),
        (10.75, 49.25, "10.5 to 49.5"),
        (70.0, 80.0, "60.5 to 109.5"),
    ],
)
def test_a_range_between_two_rows_is_told_the_gap_it_lies_in(
    lo: float, hi: float, gap: str
) -> None:
    """Such a range lies inside the outer ends of the plane, so these are no help."""
    with pytest.raises(PrepInputError) as refused:
        energy_transfer_map(_plane(_APART), EnergyTransfer(step=0.5, lo=lo, hi=hi))
    assert refused.value.problem == (
        f"no point of the plane has an energy transfer from {lo:g} to {hi:g} eV; "
        f"it lies in a gap between two rows, which runs from {gap} eV"
    )
    assert refused.value.next_step == (
        "choose lo and hi so that they reach beyond that gap; "
        "check that both energies are in the unit"
    )


@pytest.mark.parametrize(("lo", "hi"), [(10.5, 49.0), (11.0, 49.5)])
def test_a_range_that_reaches_just_beyond_a_gap_has_a_value(lo: float, hi: float) -> None:
    made = energy_transfer_map(_plane(_APART), EnergyTransfer(step=0.5, lo=lo, hi=hi))
    assert np.isfinite(made.map.plane()).sum() == 1


@pytest.mark.parametrize(("lo", "hi"), [(130.0, 140.0), (-9.0, -2.0)])
def test_a_range_beside_a_plane_with_gaps_is_told_of_them(lo: float, hi: float) -> None:
    with pytest.raises(PrepInputError) as refused:
        energy_transfer_map(_plane(_APART), EnergyTransfer(step=0.5, lo=lo, hi=hi))
    assert refused.value.problem.endswith(
        "; the plane covers -0.5 to 120.5 eV, with gaps between its rows"
    )
    assert "inside that range and outside its gaps;" in refused.value.next_step


@pytest.mark.parametrize(
    ("second", "spacing", "covers"), [(861.0, 1.0, "-0.5 to 21.5"), (851.1, 0.1, "8.95 to 11.15")]
)
def test_rows_that_only_touch_leave_no_gap(second: float, spacing: float, covers: str) -> None:
    """In the second case rounding leaves 1e-13 eV between the rows."""
    plane = _plane(np.array([850.0, second]), emission=840.0 + spacing * np.arange(11.0))
    with pytest.raises(PrepInputError) as refused:
        energy_transfer_map(plane, EnergyTransfer(step=0.5, lo=30.0, hi=40.0))
    assert refused.value.problem.endswith(f"; the plane covers {covers} eV")
    assert "gap" not in refused.value.next_step


@pytest.mark.parametrize(("lo", "hi"), [(12.5, 14.0), (-3.0, -0.5)])
def test_one_covered_cell_is_enough(lo: float, hi: float) -> None:
    """The outermost quarter of the plane feeds half a cell, which is masked but has a value."""
    made = energy_transfer_map(_plane(), EnergyTransfer(step=0.5, lo=lo, hi=hi))
    assert np.isfinite(made.map.plane()).sum() == 1
    assert made.report.integral_out == 0.25


@pytest.mark.parametrize(("lo", "hi"), [(12.75, 14.0), (-3.0, -0.75)])
def test_a_range_that_only_touches_the_plane_is_refused(lo: float, hi: float) -> None:
    with pytest.raises(PrepInputError, match=r"the plane covers -0\.5 to 12\.5 eV"):
        energy_transfer_map(_plane(), EnergyTransfer(step=0.5, lo=lo, hi=hi))
