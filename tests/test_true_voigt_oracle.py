"""spectrafit-core's `true_voigt` profile against an mpmath Faddeeva oracle.

Core evaluates ``A · Re w(z) / Re w(z0)`` with ``z = ((x - c) + i gamma) / (sigma sqrt 2)`` and
``z0 = i gamma / (sigma sqrt 2)`` (``crates/spectrafit-models/src/voigt_true.rs`` at v0.1.3).
With ``A = 1``, ``c = 0`` and ``sigma = 1 / sqrt 2`` the profile is ``Re w(x + i y) / erfcx(y)``
with ``y = gamma``, so the grid (x in [0, 100], y in [1e-6, 1e3], at least 2,000
points) holds the ratio ``Re w(z) / erfcx(y)`` to RTOL 1e-12 against mpmath, with
``w(z) = exp(-z^2) erfc(-i z)`` at 40 digits.

This covers ``Re w`` through the public profile only. ``Im w`` and the Jacobian need tests in core
itself and are not checked here.
"""

import math

import mpmath
import numpy as np
import pytest
import spectrafit_core

RTOL = 1e-12
SIGMA = 1.0 / math.sqrt(2.0)
X = (0.0, *np.geomspace(1e-3, 100.0, 50).tolist())
Y = tuple(np.geomspace(1e-6, 1e3, 40).tolist())


def _profile(y: float) -> list[float]:
    graph = spectrafit_core.FitGraph(
        nodes=[spectrafit_core.true_voigt("v", amplitude=1.0, center=0.0, sigma=SIGMA, gamma=y)]
    )
    values = {
        f"{node.id}.{name}": p.value for node in graph.nodes for name, p in node.parameters.items()
    }
    data = spectrafit_core.MeasurementData(x=list(X), y=[0.0] * len(X))
    return [float(v) for v in spectrafit_core.evaluate(graph, values, data)]


def _oracle(x: float, y: float) -> float:
    # core scales by 1 / (sigma sqrt 2) in binary64; the oracle takes the same rounded z
    inv = 1.0 / (SIGMA * math.sqrt(2.0))
    with mpmath.workdps(40):
        z = mpmath.mpc(x * inv, y * inv)
        w = mpmath.exp(-(z**2)) * mpmath.erfc(-1j * z)
        erfcx = mpmath.exp(z.imag**2) * mpmath.erfc(z.imag)
        return float(w.real / erfcx)


def test_the_grid_has_the_size_and_range_the_requirement_names() -> None:
    assert len(X) * len(Y) >= 2000
    assert (min(X), max(X)) == (0.0, 100.0)
    assert min(Y) == pytest.approx(1e-6, rel=1e-12)
    assert max(Y) == pytest.approx(1e3, rel=1e-12)


@pytest.mark.parametrize("y", Y, ids=[f"y{index:02d}" for index in range(len(Y))])
def test_true_voigt_matches_the_faddeeva_oracle(y: float) -> None:
    oracle = [_oracle(x, y) for x in X]
    errors = [abs(g - ref) / abs(ref) for g, ref in zip(_profile(y), oracle, strict=True)]
    worst = max(range(len(X)), key=errors.__getitem__)
    assert errors[worst] <= RTOL, f"x={X[worst]!r}, y={y!r}: relative error {errors[worst]:.3g}"
