"""The Student t tail of a tiny t is 1, not a math domain error.

For ``0 < t`` below about ``1.5e-162 * sqrt(dof)``, ``t * t / (dof + t * t)`` underflows to 0,
and ``math.log(0.0)`` would raise. A guard on ``t == 0.0`` alone misses that range.
"""

import pytest
from scipy import stats

from spectrafit.project.uncertainty import _student_t_tail  # the guard under test


@pytest.mark.parametrize(("t", "dof"), [(1e-170, 3), (1e-160, 10**6), (0.0, 4)])
def test_the_t_tail_of_an_underflowing_t_is_one(t: float, dof: int) -> None:
    assert _student_t_tail(t, dof) == 1.0


@pytest.mark.parametrize(
    ("t", "dof", "before"),
    [
        (2.0, 5, 0.10193947882985836),
        (0.3, 1, 0.8144528418445156),
        (40.0, 7, 1.5902179984850403e-09),
        (1e-8, 12, 0.9999999921854739),
        (1e-158, 3, 1.0),
    ],
)
def test_the_t_tail_of_an_ordinary_t_is_unchanged_and_matches_scipy(
    t: float, dof: int, before: float
) -> None:
    assert _student_t_tail(t, dof) == before
    assert _student_t_tail(t, dof) == pytest.approx(2.0 * stats.t.sf(t, dof), rel=1e-12)
