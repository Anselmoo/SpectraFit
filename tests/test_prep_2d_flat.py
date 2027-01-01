"""Dark and flat correction equals numpy, masks and warns."""

import numpy as np
import pytest
from tests.image_fixtures import Array, image

from spectrafit.modules.flat_field import FlatField, flat_field
from spectrafit.modules.map_region import RectangleRegion
from spectrafit.prep.base import PrepInputError
from spectrafit.project import content_hash
from spectrafit.project.maps import SignalMap

type Frames = tuple[SignalMap, SignalMap, SignalMap]


def _frames(raw: Array, dark: Array, flat: Array, sigma: float | None = 1.0) -> Frames:
    # three frames with one sigma each, apart by their path
    first, second, third = (
        image(v, sigma=None if sigma is None else np.full_like(v, sigma), path=f"maps/{name}.dat")
        for name, v in (("raw", raw), ("dark", dark), ("flat", flat))
    )
    return first, second, third


def test_the_correction_equals_numpy() -> None:
    rng = np.random.default_rng(21)
    dark, light = rng.uniform(90.0, 110.0, (30, 40)), rng.uniform(800.0, 1200.0, (30, 40))
    flat, raw = dark + light, dark + light * rng.uniform(0.2, 1.4, (30, 40))
    s_raw, s_dark, s_flat = (rng.uniform(1.0, 5.0, (30, 40)) for _ in range(3))
    frames = [
        image(values, sigma=sigma, path=f"maps/{k}.dat")
        for k, (values, sigma) in enumerate(((raw, s_raw), (dark, s_dark), (flat, s_flat)))
    ]
    made = flat_field(*frames)
    ratio = np.divide(np.subtract(raw, dark), np.subtract(flat, dark))
    np.testing.assert_allclose(made.map.plane(), ratio, rtol=1e-12)
    by_raw, by_flat = 1.0 / (flat - dark), -(raw - dark) / (flat - dark) ** 2
    by_dark = (raw - flat) / (flat - dark) ** 2
    wanted = np.sqrt((by_raw * s_raw) ** 2 + (by_flat * s_flat) ** 2 + (by_dark * s_dark) ** 2)
    sigma = made.map.sigma_plane()
    assert sigma is not None
    np.testing.assert_allclose(sigma, wanted, rtol=1e-12)
    assert (made.warnings, made.map.masked, made.map.value_unit) == ((), (), "1")
    assert made.map.parents == tuple(content_hash(frame) for frame in frames)


def test_the_sigma_is_the_scatter_of_repeated_frames() -> None:
    """The dark frame counts once: treating both differences as independent doubles it here."""
    rng = np.random.default_rng(22)
    shape = (100, 200)
    noise = {"raw": 1.0, "dark": 6.0, "flat": 1.0}
    frames = [
        image(rng.normal(level, noise[name], shape), sigma=np.full(shape, noise[name]), path=name)
        for name, level in (("raw", 600.0), ("dark", 100.0), ("flat", 1100.0))
    ]
    made = flat_field(*frames).map
    sigma = made.sigma_plane()
    assert sigma is not None
    assert made.plane().std() / np.median(sigma) == pytest.approx(1.0, abs=0.025)


def test_a_point_without_contrast_is_masked_with_its_reason_and_never_divided() -> None:
    dark, flat = np.full((3, 4), 10.0), np.full((3, 4), 110.0)
    flat[0, 1], flat[2, 3], flat[1, 0] = 10.0, 9.0, np.nextafter(10.0, 11.0)
    with np.errstate(divide="raise", invalid="raise"):
        made = flat_field(*_frames(np.full((3, 4), 60.0), dark, flat, sigma=None))
    assert made.report.not_above_dark == ((0, 1), (2, 3))
    assert made.map.masked == ((1,), (), (3,))
    assert np.isnan(made.map.plane()[[0, 2], [1, 3]]).all()
    assert np.isfinite(made.map.plane()[1, 0])
    assert made.map.plane()[0, 0] == 0.5
    assert made.report.n_near_dark == 1


def test_a_point_masked_in_any_frame_stays_masked() -> None:
    frames = []
    for k in range(3):
        masked = np.zeros((2, 4), dtype=np.bool_)
        masked[0, k] = True
        values = np.full((2, 4), (50.0, 10.0, 110.0)[k])
        values[0, k] = np.nan
        frames.append(image(values, masked=masked, path=f"maps/{k}.dat"))
    made = flat_field(*frames)
    assert made.map.masked == ((0, 1, 2), ())
    assert (made.report.n_masked_before, made.report.not_above_dark) == (3, ())
    assert made.warnings == ()


def test_warns_of_a_flat_near_dark_in_every_replicate() -> None:
    """The true contrast is one standard error of itself, below the five that are asked for."""
    rng = np.random.default_rng(23)
    region = RectangleRegion(axis_lo=2.0, axis_hi=7.0, row_lo=1.0, row_hi=4.0)
    for replicate in range(300):
        dark, light = np.full((6, 9), 100.0), np.full((6, 9), 1000.0)
        light[rng.integers(1, 5), rng.integers(2, 8)] = 0.0 if replicate % 2 else 14.0
        noisy = [rng.normal(level, 10.0) for level in (dark + light / 2, dark, dark + light)]
        made = flat_field(*_frames(noisy[0], noisy[1], noisy[2], 10.0), region=region)
        assert [warning.kind for warning in made.warnings] == ["flat_near_dark"]


def test_only_the_region_is_warned_about_and_healthy_frames_are_silent() -> None:
    dark, flat = np.zeros((4, 4)), np.full((4, 4), 100.0)
    flat[0, 0] = 0.0
    frames = _frames(np.ones((4, 4)), dark, flat)
    inner = RectangleRegion(axis_lo=1.0, axis_hi=3.0, row_lo=0.0, row_hi=3.0)
    made = flat_field(*frames, region=inner)
    assert (made.warnings, made.report.not_above_dark) == ((), ((0, 0),))
    assert flat_field(*frames).warnings


def test_the_limit_of_a_near_contrast() -> None:
    dark, flat = np.zeros((2, 2)), np.full((2, 2), 500.0)
    limit = 5.0 * np.hypot(1.0, 1.0)
    flat[0, 0], flat[0, 1] = limit, np.nextafter(limit, 0.0)
    assert flat_field(*_frames(np.ones((2, 2)), dark, flat)).report.n_near_dark == 1
    made = flat_field(*_frames(np.ones((2, 2)), dark, flat), step=FlatField(near_sigmas=1.0))
    assert made.report.n_near_dark == 0


def test_frames_that_do_not_belong_together_are_refused() -> None:
    ones = np.ones((3, 3))
    raw, dark, flat = _frames(ones, np.zeros((3, 3)), 9.0 * ones)
    moved = np.array([0.0, 1.0, 2.5])
    cases = [
        ((raw, raw, flat), "same document"),
        ((raw, image(np.ones((3, 4)), sigma=np.ones((3, 4))), flat), "dark frame has another grid"),
        ((raw, dark, image(ones, axis=moved, sigma=ones)), "flat frame has another grid"),
        ((raw, dark, image(ones, rows=moved, sigma=ones)), "flat frame has another grid"),
        ((raw, dark, image(ones)), "only one of the raw and the flat"),
        ((raw, dark, image(ones, sigma_correlated=True, sigma=ones)), "was processed"),
        ((raw, dark, image(ones, scale_sigma=np.ones(3), sigma=ones)), "was processed"),
    ]
    for frames, message in cases:
        with pytest.raises(PrepInputError, match=message):
            flat_field(*frames)
