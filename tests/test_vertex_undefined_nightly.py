"""The N = 500 rates of ``vertex_undefined``: large variants of two ordinary tests.

They carry the marker `nightly`: the ordinary runs leave them out, ``pytest -m nightly`` runs them.
They reuse the fits of `test_vertex_undefined.py` by import. The coverage gate also counts D3 at N =
500 on the base seed; the second seed and the tilted line are counted only here.
"""

from collections.abc import Callable
from typing import Final

import pytest
from tests.test_vertex_undefined import SCALINGS, SEEDS, _d3_fit, _tilted_fit, _warns

from spectrafit.fitting import FitResult
from spectrafit.synthetic.gate_cases import Scaling

pytestmark = [
    pytest.mark.nightly,
]

N_GATE: Final[int] = 500
"""Replicates per rate, the N of the coverage gate."""

NEEDED: Final[int] = 495
"""99 % of `N_GATE`, the bar for a degenerate case."""


def _rate(fit: Callable[[int, Scaling, int], FitResult], scaling: Scaling, seed: int) -> int:
    """Count the warning fits of the first `N_GATE` replicates.

    Args:
        fit (Callable[[int, Scaling, int], FitResult]): Fits one replicate.
        scaling (Scaling): The gate row.
        seed (int): The base seed.

    Returns:
        int: The fits that carry the reason.
    """
    return sum(_warns(fit(replicate, scaling, seed)) for replicate in range(N_GATE))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("scaling", SCALINGS)
def test_d3_warns_in_99_percent_of_500_fits(scaling: Scaling, seed: int) -> None:
    assert _rate(_d3_fit, scaling, seed) >= NEEDED


@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_tilted_line_warns_in_99_percent_of_500_fits(scaling: Scaling) -> None:
    assert _rate(_tilted_fit, scaling, SEEDS[0]) >= NEEDED
