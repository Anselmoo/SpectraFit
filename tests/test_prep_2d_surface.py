"""A polynomial background under a peak is recovered within the bias and coverage bounds."""

import numpy as np
import pytest
from tests.image_fixtures import image, recovery_misses
from tests.image_runs import (
    BESIDE_PEAK,
    SURFACE,
    load_record,
    make_run,
    misses,
    other_figures,
    surface_counts,
)

from spectrafit.modules.image_surface import Surface, SurfaceFit, fit_surface
from spectrafit.modules.map_region import RectangleRegion
from spectrafit.prep.base import PrepInputError


def _replicates(n: int, seed: int) -> list[str]:
    # the missed bounds of n images; each bound widened by four standard errors
    rng, expected = np.random.default_rng(seed), surface_counts()
    fits = [
        fit_surface(
            image(rng.poisson(expected).astype(np.float64)), SurfaceFit(exclude=(BESIDE_PEAK,))
        )
        for _ in range(n)
    ]
    estimates = np.array([fit.coefficients for fit in fits])
    sigma = np.array([fit.sigma for fit in fits])
    return recovery_misses(estimates, sigma, SURFACE, slack=4.0)


def test_the_surface_is_recovered_in_a_few_images() -> None:
    assert _replicates(60, 41) == []


def test_the_surface_is_recovered_within_the_bounds_in_2000_images() -> None:
    """The whole run in about 20 seconds; the bounds on bias and coverage hold without slack."""
    made = make_run("surface")
    assert misses("surface", made) == []
    assert other_figures(made, load_record().runs["surface"]) == []


def test_weights_from_the_measured_counts_would_be_biased() -> None:
    """The reason for the weights: with the root of each count the level is far too low."""
    rng, expected = np.random.default_rng(43), surface_counts()
    levels: dict[str, list[float]] = {"counts": [], "sigma": []}
    for _ in range(20):
        counts = rng.poisson(expected).astype(np.float64)
        plane = image(counts, sigma=np.sqrt(np.maximum(counts, 1.0)))
        levels["counts"].append(
            fit_surface(plane, SurfaceFit(exclude=(BESIDE_PEAK,))).coefficients[0]
        )
        by_sigma = SurfaceFit(exclude=(BESIDE_PEAK,), weights="sigma")
        levels["sigma"].append(fit_surface(plane, by_sigma).coefficients[0])
    assert abs(np.mean(levels["counts"]) - 30.0) < 0.15
    assert np.mean(levels["sigma"]) < 29.3


def test_an_exact_surface_is_returned_and_evaluated() -> None:
    rows, axis = 2.0 * np.arange(30.0) + 5.0, 0.25 * np.arange(40.0) - 3.0
    u, v = np.meshgrid(rows - 34.0, axis - 1.875, indexing="ij")
    plane_values = 90.0 + 0.5 * u - 2.0 * v + 0.01 * u**2 - 0.1 * u * v + 0.7 * v**2
    made = fit_surface(
        image(plane_values, sigma=np.full((30, 40), 0.5), rows=rows, axis=axis),
        SurfaceFit(weights="sigma"),
    )
    np.testing.assert_allclose(made.coefficients, [90.0, 0.5, -2.0, 0.01, -0.1, 0.7], rtol=1e-10)
    np.testing.assert_allclose(made.values_on(rows, axis), plane_values, rtol=1e-12)
    terms = np.stack([np.ones_like(u), u, v, u**2, u * v, v**2]).reshape(6, -1)
    np.testing.assert_allclose(
        made.covariance, np.linalg.inv(terms @ terms.T) * 0.25, rtol=1e-8, atol=1e-15
    )
    assert (made.dof, made.row_origin, made.axis_origin) == (1194, 34.0, 1.875)
    assert made.chi2 < 1e-15


def test_points_that_do_not_fix_the_surface_are_refused() -> None:
    values = np.ones((3, 3))
    most = RectangleRegion(axis_lo=0.0, axis_hi=2.0, row_lo=2.0, row_hi=2.0)
    assert isinstance(fit_surface(image(values)), Surface)
    for plane, step in (
        (image(values), SurfaceFit(exclude=(most,))),
        (image(np.ones((2, 40))), SurfaceFit()),
    ):
        with pytest.raises(PrepInputError, match="do not fix 6 coefficients"):
            fit_surface(plane, step)


def test_values_that_do_not_suit_the_weights_are_refused() -> None:
    values = np.ones((8, 8))
    values[3, 3] = -1.0
    with pytest.raises(PrepInputError, match="no raw counts"):
        fit_surface(image(values))
    sigma = np.ones((8, 8))
    for plane in (image(values), image(values, sigma=sigma, sigma_correlated=True)):
        with pytest.raises(PrepInputError, match="independent uncertainties"):
            fit_surface(plane, SurfaceFit(weights="sigma"))
    assert fit_surface(image(values, sigma=sigma), SurfaceFit(weights="sigma")).dof == 58
