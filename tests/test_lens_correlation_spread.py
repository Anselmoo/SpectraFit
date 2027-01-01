"""Correlation lens: a column without spread to rounding is flat.

A constant column such as 0.1 repeated has a centred sum of squares of a few ulp, not exactly
0, because its mean rounds. An exact ``== 0.0`` then gave a correlation of rounding noise and a
bimodality coefficient of rounding noise. Such a column has no spread, so its row and column of
the matrix and its bimodality are None.
"""

import numpy as np
import pytest

from spectrafit.assess.lenses.correlation import (
    ParameterEnsemble,
    bimodality_coefficient,
    ensemble_correlation,
)


def _ensemble(columns: list[list[float]]) -> ParameterEnsemble:
    """Build a batch ensemble from columns.

    Args:
        columns (list[list[float]]): One list of member values per parameter, equal lengths.

    Returns:
        ParameterEnsemble: Parameters ``p0``, ``p1``, ...; members ``m0``, ``m1``, ...
    """
    rows = tuple(zip(*columns, strict=True))
    return ParameterEnsemble(
        source="batch",
        names=tuple(f"p{k}" for k in range(len(columns))),
        labels=tuple(f"m{k}" for k in range(len(rows))),
        samples=rows,
    )


@pytest.mark.parametrize("value", [0.1, 0.3, 7112.3])
@pytest.mark.parametrize("members", [6, 20, 60])
def test_constant_column_is_flat(value: float, members: int) -> None:
    rng = np.random.default_rng(members)
    noise = rng.normal(size=members).tolist()
    lens = ensemble_correlation(_ensemble([noise, [value] * members, noise[::-1]]))
    assert lens.matrix[1] == (None, None, None)
    assert [row[1] for row in lens.matrix] == [None, None, None]
    assert lens.matrix[0][0] == lens.matrix[2][2] == 1.0
    assert lens.marginals[1].bimodality is None


@pytest.mark.parametrize("value", [0.1, 0.3, 7112.3, -2.5e-200, 3.0e150])
@pytest.mark.parametrize("members", [6, 10, 100, 1000])
def test_constant_sample_has_no_bimodality(value: float, members: int) -> None:
    assert bimodality_coefficient(np.full(members, value)) is None


def test_a_spread_far_above_rounding_is_not_flat() -> None:
    column = [7112.3 + 1e-9 * k for k in range(8)]
    lens = ensemble_correlation(_ensemble([column, column[::-1]]))
    r = lens.matrix[0][1]
    assert r is not None
    assert r < -0.9999
    assert lens.marginals[0].bimodality is not None
