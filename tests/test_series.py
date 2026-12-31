"""Series and multivariate analysis: PCA, broken-stick rank, varimax, k-means.

The oracles are numpy's SVD, scikit-learn (`FactorAnalysis`, `PCA`, `KMeans`,
`adjusted_rand_score`), scipy's binomial interval and, for the rank rule, hand-written shares.

The mixture series holds 50 spectra over 101 points, mixed from three Gaussian components of unit
height with independent fractions drawn uniformly from [0, 1]; S/N 50 is the largest noise-free
value over the noise sigma. The operando series holds 60 spectra that pass through three regimes,
each a fixed mixture of the components with 5 % scatter, with both change points drawn per seed.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import adjusted_rand_score

from spectrafit.assess.series import (
    PcaResult,
    SeriesError,
    broken_stick_rank,
    kmeans,
    pca,
    varimax,
)
from spectrafit.assess.series._matrix import MatrixLike, Vector, column_signs

type Matrix = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.intp]

N_SPECTRA, N_POINTS, N_COMPONENTS, SNR = 50, 101, 3, 50.0
PCA_SEEDS, RATE_SEEDS = 100, 200
REGIMES: Final = np.array([[1.0, 0.2, 0.1], [0.3, 1.0, 0.2], [0.1, 0.3, 1.0]])
STARTS: Final = [0, 30, 59]
"""One spectrum of each regime, whatever the change points."""

_AXIS: Final = np.linspace(0.0, 10.0, N_POINTS)
COMPONENTS: Final = np.exp(
    -0.5 * ((_AXIS - np.array([[2.5], [5.0], [7.0]])) / np.array([[0.6], [0.9], [0.5]])) ** 2
)
"""The three known components, one per row."""

_SEEDS = st.integers(0, 2**32 - 1)


def _noisy(clean: Matrix, rng: np.random.Generator) -> Matrix:
    return clean + rng.normal(0.0, clean.max() / SNR, clean.shape)


def _mixture(seed: int) -> Matrix:
    rng = np.random.default_rng([20261219, 11, 1, seed])
    fractions = rng.uniform(0.0, 1.0, (N_SPECTRA, N_COMPONENTS))
    return _noisy(fractions @ COMPONENTS, rng)


def _operando(seed: int) -> tuple[Matrix, Labels]:
    rng = np.random.default_rng([20261219, 11, 4, seed])
    first, second = int(rng.integers(8, 29)), int(rng.integers(32, 53))
    truth = np.repeat(np.arange(3), [first, second - first, 60 - second])
    weights = REGIMES[truth] + rng.normal(0.0, 0.05, (60, N_COMPONENTS))
    return _noisy(weights @ COMPONENTS, rng), truth


def _criterion(loadings: Matrix) -> float:
    squares = loadings**2
    return float(((squares**2).sum(axis=0) - squares.sum(axis=0) ** 2 / len(loadings)).sum())


def _assert_equal_up_to_sign_and_order(ours: Matrix, oracle: Matrix, rtol: float) -> None:
    """Match each column to the oracle column it overlaps most, one to one, then compare."""
    overlap = ours.T @ oracle
    match = np.argmax(np.abs(overlap), axis=1)
    assert sorted(match) == list(range(oracle.shape[1]))
    signs = np.sign(overlap[np.arange(len(match)), match])
    np.testing.assert_allclose(ours, oracle[:, match] * signs, rtol=rtol, atol=0.0)


def _assert_rate_at_least_95_percent(successes: int) -> None:
    """The one-sided 99 % Clopper-Pearson lower bound of the rate reaches 95 %."""
    interval = binomtest(successes, RATE_SEEDS, alternative="greater").proportion_ci(0.99)
    assert interval.low >= 0.95, successes


# PCA.


def test_pca_equals_numpy_svd() -> None:
    for seed in range(PCA_SEEDS):
        spectra = _mixture(seed)
        result = pca(spectra)
        left, singular, right = np.linalg.svd(spectra - spectra.mean(axis=0), full_matrices=False)
        kept = N_SPECTRA - 1
        signs = np.sign(np.einsum("ik,ki->k", result.loadings, right[:kept]))
        np.testing.assert_allclose(result.loadings, right[:kept].T * signs, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(
            result.scores, (left * singular)[:, :kept] * signs, rtol=1e-10, atol=0.0
        )
        np.testing.assert_allclose(
            result.explained_variance_ratio,
            singular[:kept] ** 2 / (singular**2).sum(),
            rtol=1e-10,
            atol=0.0,
        )


def test_pca_agrees_with_scikit_learn_and_the_covariance_eigenvalues() -> None:
    spectra = _mixture(0)
    result = pca(spectra)
    oracle = PCA(n_components=N_COMPONENTS, svd_solver="full").fit(spectra)
    _assert_equal_up_to_sign_and_order(
        result.loadings[:, :N_COMPONENTS], oracle.components_.T, 1e-8
    )
    values = np.linalg.eigvalsh(np.cov(spectra.T))[::-1]
    np.testing.assert_allclose(
        result.explained_variance_ratio[:10], values[:10] / values.sum(), rtol=1e-9
    )


@given(seed=_SEEDS, rows=st.integers(2, 8), columns=st.integers(1, 8))
def test_pca_rebuilds_the_series_with_a_fixed_sign(seed: int, rows: int, columns: int) -> None:
    spectra = np.random.default_rng(seed).normal(3.0, 1.0, (rows, columns))
    result = pca(spectra)
    count = min(rows - 1, columns)
    assert result.scores.shape == (rows, count)
    assert result.loadings.shape == (columns, count)
    np.testing.assert_allclose(
        result.mean + result.scores @ result.loadings.T, spectra, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(result.loadings.T @ result.loadings, np.eye(count), atol=1e-12)
    peaks = np.argmax(np.abs(result.loadings), axis=0)
    assert (result.loadings[peaks, np.arange(count)] > 0.0).all()
    assert result.explained_variance_ratio.sum() == pytest.approx(1.0, abs=1e-12)


@given(seed=_SEEDS, factor=st.floats(1e-3, 1e3), level=st.floats(-1e2, 1e2))
def test_a_common_spectrum_and_unit_leave_the_shares(
    seed: int, factor: float, level: float
) -> None:
    spectra = np.random.default_rng(seed).normal(0.0, 1.0, (7, 5))
    moved = factor * (spectra + level * np.arange(5.0))
    np.testing.assert_allclose(
        pca(moved).explained_variance_ratio, pca(spectra).explained_variance_ratio, rtol=1e-8
    )


def test_fractions_that_sum_to_one_show_one_component_fewer() -> None:
    fractions = np.random.default_rng(5).dirichlet([1.0, 1.0, 1.0], N_SPECTRA)
    shares = pca(fractions @ COMPONENTS).explained_variance_ratio
    assert shares[1] > 1e-2
    assert shares[2] < 1e-25


def test_pca_results_are_read_only() -> None:
    result = pca(_mixture(0))
    for array in (
        result.mean,
        result.scores,
        result.loadings,
        result.explained_variance_ratio,
    ):
        assert not array.flags.writeable


# Varimax.


def test_varimax_equals_scikit_learns_rotation_step() -> None:
    """The rotated fit of scikit-learn is its unrotated fit plus the rotation step."""
    for seed in range(20):
        spectra = _mixture(seed)
        plain = FactorAnalysis(n_components=N_COMPONENTS, random_state=0).fit(spectra)
        rotated = FactorAnalysis(n_components=N_COMPONENTS, rotation="varimax", random_state=0)
        oracle = rotated.fit(spectra).components_.T
        np.testing.assert_array_equal(rotated.noise_variance_, plain.noise_variance_)
        _assert_equal_up_to_sign_and_order(varimax(plain.components_.T).loadings, oracle, 1e-8)


@given(seed=_SEEDS, points=st.integers(3, 30))
def test_varimax_of_two_columns_reaches_the_best_angle(seed: int, points: int) -> None:
    """Scan all angles of the plane: no rotation beats the returned one."""
    loadings = np.random.default_rng(seed).normal(0.0, 1.0, (points, 2))
    angles = np.linspace(0.0, np.pi / 2.0, 721)
    turns = np.array([[np.cos(angles), -np.sin(angles)], [np.sin(angles), np.cos(angles)]])
    best = max(_criterion(loadings @ turns[:, :, i]) for i in range(angles.size))
    result = varimax(loadings, tol=1e-13, max_iter=20000)
    assert _criterion(result.loadings) >= best - 1e-5 * float((loadings**4).sum())


@given(seed=_SEEDS, factor=st.floats(1e-3, 1e3))
def test_varimax_is_a_rotation_that_ignores_unit_and_point_order(seed: int, factor: float) -> None:
    rng = np.random.default_rng(seed)
    loadings = rng.normal(0.0, 0.1, (20, 3)) + np.repeat(np.eye(3), [7, 7, 6], axis=0)
    order = rng.permutation(20)
    result = varimax(loadings)
    np.testing.assert_allclose(result.rotation.T @ result.rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(result.loadings, loadings @ result.rotation, atol=1e-12)
    assert (result.loadings[np.argmax(np.abs(result.loadings), axis=0), range(3)] > 0.0).all()
    np.testing.assert_allclose(
        varimax(factor * loadings[order]).loadings, factor * result.loadings[order], rtol=1e-6
    )


def test_varimax_separates_the_mixed_components() -> None:
    """Three species that do not overlap come back as pure columns."""
    pure = np.repeat(np.eye(3), 4, axis=0) * np.linspace(1.0, 2.0, 12)[:, None]
    angle = 0.4
    turn = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    result = varimax(pure @ turn, tol=1e-14)
    _assert_equal_up_to_sign_and_order(
        np.where(np.abs(result.loadings) < 1e-6, 0.0, result.loadings), pure, 1e-8
    )


def test_varimax_refuses_to_rest_on_the_minimum() -> None:
    """Equal mixtures of two species without noise rest on the worst rotation; a turn frees them."""
    species = np.column_stack([COMPONENTS[0], COMPONENTS[0][::-1]])
    balanced = species @ np.array([[1.0, 1.0], [1.0, -1.0]])
    with pytest.raises(SeriesError, match="not at its maximum"):
        varimax(balanced)
    angle = 0.05
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    freed = varimax(balanced @ turn, tol=1e-14).loadings
    np.testing.assert_allclose(np.abs(freed).max(axis=0), 2.0**0.5, rtol=1e-3)


def test_varimax_of_one_column_changes_only_its_sign() -> None:
    result = varimax([[0.5], [-2.0]])
    np.testing.assert_allclose(result.loadings, [[-0.5], [2.0]])


# Rank.


def test_broken_stick_recovers_three_components() -> None:
    found = [
        broken_stick_rank(pca(_mixture(seed)).explained_variance_ratio)
        for seed in range(RATE_SEEDS)
    ]
    _assert_rate_at_least_95_percent(found.count(N_COMPONENTS))


@pytest.mark.parametrize(
    ("shares", "expected"),
    [
        # Thresholds for two pieces: 3/4, 1/4.
        ([0.75, 0.25], 0),
        ([np.nextafter(0.75, 1.0), 0.25], 1),
        ([np.nextafter(0.75, 0.0), 0.25], 0),
        # For four: 25/48, 13/48, 7/48, 1/16 = 0.5208, 0.2708, 0.1458, 0.0625.
        ([0.53, 0.28, 0.10, 0.09], 2),
        ([0.53, 0.26, 0.12, 0.09], 1),
        # The second and third beat their shares, but the first does not: the count stops at once.
        ([0.40, 0.30, 0.16, 0.14], 0),
        ([0.53, 0.2709, 0.1459, 0.0532], 3),
        ([1.0, 0.0, 0.0, 0.0], 1),
    ],
)
def test_broken_stick_counts_the_leading_shares_above_the_rule(
    shares: list[float], expected: int
) -> None:
    assert broken_stick_rank(shares) == expected


def test_pure_noise_has_rank_zero_and_a_small_component_is_missed() -> None:
    """The second half pins the documented limit of the rule: it is a lower bound."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 1.0, (N_SPECTRA, N_POINTS))
    assert broken_stick_rank(pca(noise).explained_variance_ratio) == 0
    fractions = rng.uniform(0.0, 1.0, (N_SPECTRA, N_COMPONENTS)) * np.array([1.0, 1.0, 0.2])
    shares = pca(fractions @ COMPONENTS).explained_variance_ratio
    assert shares[2] > 1e-3
    assert broken_stick_rank(shares) == 2


def test_strong_overlap_hides_the_third_component_in_some_seeds() -> None:
    """Pins the overlap case: equally strong, but rank 3 is not certain."""
    overlapping = np.exp(-0.5 * (_AXIS - np.array([[3.0], [4.5], [6.0]])) ** 2)
    found: list[int] = []
    for seed in range(RATE_SEEDS):
        rng = np.random.default_rng([7, seed])
        spectra = _noisy(rng.uniform(0.0, 1.0, (N_SPECTRA, N_COMPONENTS)) @ overlapping, rng)
        found.append(broken_stick_rank(pca(spectra).explained_variance_ratio))
    assert 165 <= found.count(N_COMPONENTS) <= 181
    assert set(found) == {N_COMPONENTS - 1, N_COMPONENTS}


@given(seed=_SEEDS, factor=st.floats(1e-3, 1e3))
def test_the_rank_ignores_unit_and_order_of_the_spectra(seed: int, factor: float) -> None:
    rng = np.random.default_rng(seed)
    spectra = rng.normal(0.0, 0.1, (12, 6)) + rng.uniform(0.0, 3.0, (12, 2)) @ np.eye(2, 6)
    moved = factor * spectra[rng.permutation(12)]
    assert broken_stick_rank(pca(moved).explained_variance_ratio) == broken_stick_rank(
        pca(spectra).explained_variance_ratio
    )


# k-means.


def test_kmeans_equals_scikit_learn_and_finds_the_regimes() -> None:
    recovered = 0
    for seed in range(RATE_SEEDS):
        spectra, truth = _operando(seed)
        labels = kmeans(spectra, spectra[STARTS]).labels
        oracle = KMeans(n_clusters=3, init=spectra[STARTS], n_init=1).fit(spectra)
        assert labels.tolist() == oracle.labels_.tolist(), seed
        recovered += adjusted_rand_score(truth, labels) >= 0.95
    _assert_rate_at_least_95_percent(recovered)


@settings(deadline=None)
@given(seed=_SEEDS, clusters=st.integers(1, 5))
def test_kmeans_follows_scikit_learn_on_unstructured_data(seed: int, clusters: int) -> None:
    """Without clear groups many rounds are needed, so the path matters, not only the groups."""
    spectra = np.random.default_rng(seed).normal(0.0, 1.0, (40, 3))
    oracle = KMeans(n_clusters=clusters, init=spectra[:clusters], n_init=1, tol=0.0).fit(spectra)
    result = kmeans(spectra, spectra[:clusters])
    assert result.labels.tolist() == oracle.labels_.tolist()
    np.testing.assert_allclose(result.centres, oracle.cluster_centers_, rtol=1e-9, atol=1e-12)


@given(seed=_SEEDS, factor=st.floats(1e-3, 1e3), level=st.floats(-1e2, 1e2))
def test_the_labels_ignore_a_common_spectrum_and_the_unit(
    seed: int, factor: float, level: float
) -> None:
    spectra = np.random.default_rng(seed).normal(0.0, 1.0, (20, 4))
    moved = factor * (spectra + level * np.arange(4.0))
    assert kmeans(moved, moved[:3]).labels.tolist() == kmeans(spectra, spectra[:3]).labels.tolist()


def test_a_spectrum_between_two_centres_goes_to_the_first() -> None:
    assert kmeans([[0.0], [1.0], [2.0]], [[0.0], [2.0]]).labels.tolist() == [0, 0, 1]
    assert kmeans([[0.0], [1.0], [2.0]], [[2.0], [0.0]]).labels.tolist() == [1, 0, 0]


def test_kmeans_results_are_read_only_and_survive_a_large_unit() -> None:
    result = kmeans([[0.0], [1e200], [1.1e200]], [[0.0], [1e200]])
    assert result.labels.tolist() == [0, 1, 1]
    np.testing.assert_allclose(result.centres, [[0.0], [1.05e200]])
    assert not result.labels.flags.writeable
    assert not result.centres.flags.writeable


# Refusals.


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.ma.MaskedArray([[1.0, 2.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]]), "masked"),
        ([[1.0, 2.0], [3.0]], "rectangular"),
        ([["1", "2"], ["3", "4"]], "not real numbers"),
        (np.array([[1j, 2.0], [3.0, 4.0]]), "not real numbers"),
        ([1.0, 2.0], "shape"),
        (np.empty((0, 3)), "shape"),
        ([[1.0, np.nan], [3.0, 4.0]], "finite"),
        ([[1.0, np.inf], [3.0, 4.0]], "finite"),
    ],
)
def test_a_matrix_that_cannot_be_judged_is_refused(bad: MatrixLike, message: str) -> None:
    for call in (pca, varimax, lambda matrix: kmeans(matrix, [[0.0, 0.0]])):
        with pytest.raises(SeriesError, match=message):
            call(bad)


_MASKED_ROW: Final = np.ma.MaskedArray([1.0, 99.0], mask=[False, True])


@pytest.mark.parametrize(
    "bad",
    [
        [_MASKED_ROW, np.array([2.0, 3.0])],
        [np.array([2.0, 3.0]), _MASKED_ROW],
        (np.ma.MaskedArray([1.0, 2.0]), np.ma.MaskedArray([2.0, 3.0])),
        [[2.0, 3.0], list(_MASKED_ROW)],
    ],
    ids=["first row", "last row", "nothing masked yet", "masked entry"],
)
def test_a_mask_inside_a_nested_series_is_refused(bad: MatrixLike) -> None:
    """Collecting masked spectra in a list must not turn their masked points into data."""
    good = [[0.0, 0.0], [5.0, 5.0]]
    for call in (
        pca,
        varimax,
        lambda matrix: kmeans(matrix, good),
        lambda matrix: kmeans(good, matrix),
    ):
        with pytest.raises(SeriesError, match="mask would be lost"):
            call(bad)


def test_a_spike_masked_in_one_spectrum_of_a_list_never_reaches_the_rank() -> None:
    """Unmasked, the spike takes nearly all the variance and the series seems to have rank 1."""
    spectra = _mixture(0)
    spectra[4, 50] = 1e4
    assert broken_stick_rank(pca(spectra).explained_variance_ratio) == 1
    rows: list[Matrix] = [np.ma.MaskedArray(row, mask=row > 100.0) for row in spectra]
    with pytest.raises(SeriesError, match="mask would be lost"):
        pca(rows)
    cut = np.delete(spectra, 50, axis=1)
    assert broken_stick_rank(pca(cut).explained_variance_ratio) == N_COMPONENTS


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ([[1.0, 2.0]], "one spectrum"),
        ([[0.1, 0.2]] * 3, "same within rounding"),
        ([[0.0, 0.0]] * 3, "same within rounding"),
        ([[1e8, 1.0], [1e8 + 1e-7, 1.0]], "same within rounding"),
        ([[1e8, 1e-7], [1e8, 2e-7], [1e8, 5e-7]], "rounding of the largest value, 1.0e\\+08"),
        ([[1e300, 1.0], [0.0, 1.0]], "too large"),
    ],
)
def test_pca_refuses_a_series_without_variance(bad: MatrixLike, message: str) -> None:
    with pytest.raises(SeriesError, match=message):
        pca(bad)


def test_pca_accepts_a_spread_just_above_rounding() -> None:
    result: PcaResult = pca([[1e8, 1.0], [1e8 + 1e-5, 1.0]])
    assert result.explained_variance_ratio.tolist() == [1.0]


@pytest.mark.parametrize(
    "bad",
    [
        [1.0],
        [],
        [0.4, 0.6],
        [1.1, -0.1],
        [0.6, 0.3],
        [np.nan, 0.5],
        [0.5, 0.5 - 2e-9],
    ],
)
def test_the_rank_refuses_shares_that_are_not_a_whole_series(bad: list[float]) -> None:
    with pytest.raises(SeriesError):
        broken_stick_rank(bad)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.ma.MaskedArray([0.9, 0.1], mask=[False, True]), "mask would be lost"),
        ([0.9, np.ma.masked], "mask would be lost"),
        (["0.9", "0.1"], "not real numbers"),
        (["a", "b"], "not real numbers"),
    ],
)
def test_the_rank_checks_its_input_like_the_other_methods(
    bad: Vector | Sequence[float], message: str
) -> None:
    with pytest.raises(SeriesError, match=message):
        broken_stick_rank(bad)


def test_varimax_refuses_what_it_cannot_rotate() -> None:
    loadings = np.random.default_rng(1).normal(0.0, 1.0, (30, 4))
    with pytest.raises(SeriesError, match="all zero"):
        varimax(np.zeros((3, 2)))
    with pytest.raises(SeriesError, match="too many"):
        varimax([[1.0, 2.0]])
    for tol in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(SeriesError, match="tol"):
            varimax(loadings, tol=tol)
    with pytest.raises(SeriesError, match="max_iter"):
        varimax(loadings, max_iter=1)
    with pytest.raises(SeriesError, match="after 2 steps"):
        varimax(loadings, max_iter=2)


def test_kmeans_refuses_starts_that_give_no_grouping() -> None:
    series = [[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]]
    with pytest.raises(SeriesError, match="points"):
        kmeans(series, [[0.0]])
    with pytest.raises(SeriesError, match="cluster 1 has no spectrum left"):
        kmeans(series, [[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(SeriesError, match="after 0 rounds"):
        kmeans(series, series[:2], max_iter=0)
    assert kmeans(series, series[:2], max_iter=2).labels.tolist() == [0, 0, 1]
    with pytest.raises(SeriesError, match="after 1 rounds"):
        kmeans(series, series[:2], max_iter=1)


@pytest.mark.parametrize("unit", [1e-200, 1e200])
def test_the_shares_of_the_variance_do_not_depend_on_the_unit(unit: float) -> None:
    """The square of an intensity in such a unit is beyond the floats, its share is not."""
    spectra = _mixture(3)
    expected = pca(spectra).explained_variance_ratio
    np.testing.assert_allclose(pca(spectra * unit).explained_variance_ratio, expected, rtol=1e-9)


def test_a_component_that_is_zero_keeps_its_sign() -> None:
    """The largest entry of the columns is -3, 0 and 2: only the first is turned."""
    loadings = np.array([[1.0, 0.0, 2.0], [-3.0, 0.0, -1.0]])
    assert column_signs(loadings).tolist() == [-1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("bad", "problem", "step"),
    [
        (
            [[1.0, 2.0]],
            "one spectrum has no variance to decompose",
            "pass at least two spectra, one per row",
        ),
        (
            [[1.0, 2.0], [1.0, 2.0]],
            "all spectra are the same within rounding of the largest value, 2.0e+00",
            "pass the different spectra of the series, without a large constant column",
        ),
        (
            [[1.0, np.nan], [1.0, 2.0]],
            "the spectra are not finite everywhere",
            "repair or cut the NaN or infinite points first",
        ),
    ],
)
def test_a_refused_series_says_what_is_wrong_and_what_to_do(
    bad: MatrixLike, problem: str, step: str
) -> None:
    with pytest.raises(SeriesError) as caught:
        pca(bad)
    assert (caught.value.problem, caught.value.next_step) == (problem, step)
