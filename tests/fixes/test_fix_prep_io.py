"""Regression tests of the prepare steps.

Two of them apply the zero-floor rule: a noise floor or a
cross product is zero when it is rounding of its scale, decided by `spectrafit.signal.zero`,
not by ``== 0.0``.
"""

from typing import Final

import numpy as np
import pytest
from tests.prep_signals import raw

from spectrafit.fitting.seed import SeedError, estimate_noise
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.mask import Mask, MedianDeglitch, Polygon, PolygonShape, mask_points
from spectrafit.prep.regrid import block_mean_2d
from spectrafit.project import content_hash

_RAMP: Final = np.linspace(0.0, 3.3, 200)
"""A noise-free ramp whose step is not exact in binary: its noise floor is about 1e-16."""


def test_a_noise_free_ramp_has_a_zero_noise_floor_wherever_it_is_tested() -> None:
    with pytest.raises(SeedError):
        estimate_noise(_RAMP)
    signal = raw(_RAMP.tolist(), _RAMP.tolist())
    step = Mask(source=content_hash(signal), methods=(MedianDeglitch(window_x=0.2),), reason="t")
    with pytest.raises(PrepInputError):
        mask_points(step, signal)


def test_every_point_on_a_sloped_polygon_edge_is_masked() -> None:
    t = np.linspace(0.0, 1.0, 1001)
    axis, values = 0.1 + t * 0.6, 0.2 + t * 0.7
    signal = raw(axis.tolist(), values.tolist())
    shape = PolygonShape(vertices=((0.1, 0.2), (0.7, 0.9), (0.7, 0.2)))
    step = Mask(source=content_hash(signal), methods=(Polygon(polygons=(shape,)),), reason="t")
    out, _ = mask_points(step, signal)
    assert out.masked == tuple(range(axis.size))


def test_a_block_mean_map_is_read_only() -> None:
    out = block_mean_2d(np.ones((4, 4)), np.ones((4, 4)), factor=(2, 2))
    assert not out.values.flags.writeable
    assert out.sigma is not None
    assert not out.sigma.flags.writeable
    assert not out.n_cells.flags.writeable
