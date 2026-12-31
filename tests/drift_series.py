"""Seeded synthetic scan series and a brute-force change-point oracle for drift detection.

A series is 20 scans on a relative
energy axis of -30..+30 eV at 0.1 eV (601 points; synthetic, no absolute edge energy). Each scan is
an arctangent edge ``h * (1/2 + arctan((x - c) / w) / pi)`` with step height h = 1 and edge width
w = 1 eV (the `ArctanStep` of the model unit) plus white Gaussian noise of sigma = h / 100, so the
S/N (step height over the noise sigma) is 100. Every scan, in every kind, is shifted in energy by
its own jitter drawn from N(0, 0.02^2) eV. A change "at scan k" means scans k..20 (1-based) differ;
k is drawn uniformly from 4..17.

Kinds:

- ``edge_shift``: the edge moves by +0.3 eV from scan k on.
- ``amplitude``: the step height grows by 5 % from scan k on.
- ``stationary``: no change, jitter only.
- ``drift``: the edge moves linearly by 0.05 eV per scan, (i - 1) * 0.05 eV at scan i; no k.
- ``width``: a Gaussian white line at the edge (area 2.5 eV, sigma 1 eV) widens by 10 % from scan k
  on, its area and centre fixed; the edge is unchanged.

Draw order from ``numpy.random.default_rng([20261129, 15, kind index, seed])``: k, then the 20
jitters, then the 20 x 601 noise matrix. The library has no detector; only the fixtures and the
oracle exist.
"""

from typing import Final, Literal, assert_never

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

type Vector = npt.NDArray[np.float64]
type Matrix = npt.NDArray[np.float64]

type ChangeKind = Literal["edge_shift", "amplitude", "stationary", "drift", "width"]

KINDS: Final[tuple[ChangeKind, ...]] = ("edge_shift", "amplitude", "stationary", "drift", "width")
AXIS: Final[Vector] = np.round(-30.0 + 0.1 * np.arange(601, dtype=np.float64), 10).astype(
    np.float64
)
N_SCANS: Final = 20
FIRST_K, LAST_K = 4, 17
SEEDS: Final = 500
STEP_HEIGHT: Final = 1.0
EDGE_WIDTH: Final = 1.0
SNR: Final = 100.0
NOISE_SIGMA: Final = STEP_HEIGHT / SNR
JITTER_SD: Final = 0.02
SHIFT: Final = 0.3
AMPLITUDE_CHANGE: Final = 0.05
DRIFT_PER_SCAN: Final = 0.05
WHITE_LINE_AREA: Final = 2.5
WHITE_LINE_SIGMA: Final = 1.0
WIDTH_CHANGE: Final = 0.10

AXIS.setflags(write=False)


class SeriesTruth(BaseModel):
    """The true per-scan parameters of one series.

    Attributes:
        kind (ChangeKind): The change kind.
        change_at (int | None): The 1-based first changed scan k; None without a step change.
        centre (tuple[float, ...]): Edge position per scan in eV, jitter included.
        jitter (tuple[float, ...]): The energy jitter per scan in eV.
        height (tuple[float, ...]): Step height per scan.
        white_line_sigma (tuple[float, ...]): White-line sigma per scan; 0 without a white line.
        noise_sigma (float): The Gaussian noise sigma.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ChangeKind
    change_at: int | None = Field(ge=FIRST_K, le=LAST_K)
    centre: tuple[float, ...] = Field(min_length=N_SCANS, max_length=N_SCANS)
    jitter: tuple[float, ...] = Field(min_length=N_SCANS, max_length=N_SCANS)
    height: tuple[float, ...] = Field(min_length=N_SCANS, max_length=N_SCANS)
    white_line_sigma: tuple[float, ...] = Field(min_length=N_SCANS, max_length=N_SCANS)
    noise_sigma: float = Field(ge=0.0)


def _rng(kind: ChangeKind, seed: int) -> np.random.Generator:
    """Seed the generator of one series.

    Args:
        kind (ChangeKind): The change kind.
        seed (int): The seed of the series.

    Returns:
        np.random.Generator: The generator.
    """
    return np.random.default_rng([20261129, 15, KINDS.index(kind), seed])


def series_truth(kind: ChangeKind, seed: int, *, jitter_sd: float = JITTER_SD) -> SeriesTruth:
    """Draw the per-scan truth of one series (k and the jitters; the noise comes later).

    Args:
        kind (ChangeKind): The change kind.
        seed (int): The seed of the series.
        jitter_sd (float): The SD of the per-scan energy jitter; 0 for a jitter-free truth.

    Returns:
        SeriesTruth: The per-scan parameters.
    """
    return _truth(kind, _rng(kind, seed), jitter_sd)


def _truth(kind: ChangeKind, rng: np.random.Generator, jitter_sd: float) -> SeriesTruth:
    """Draw k and the jitters from ``rng`` and build the truth of one kind.

    Args:
        kind (ChangeKind): The change kind.
        rng (np.random.Generator): The series generator, before its first draw.
        jitter_sd (float): The SD of the per-scan energy jitter.

    Returns:
        SeriesTruth: The per-scan parameters.
    """
    k = int(rng.integers(FIRST_K, LAST_K + 1))
    jitter = rng.normal(0.0, 1.0, N_SCANS) * jitter_sd
    scan = np.arange(1, N_SCANS + 1)
    after = scan >= k
    centre = np.zeros(N_SCANS)
    height = np.full(N_SCANS, STEP_HEIGHT)
    white = np.zeros(N_SCANS)
    change_at: int | None = k
    match kind:
        case "edge_shift":
            centre = np.where(after, SHIFT, 0.0)
        case "amplitude":
            height = np.where(after, STEP_HEIGHT * (1.0 + AMPLITUDE_CHANGE), STEP_HEIGHT)
        case "stationary":
            change_at = None
        case "drift":
            centre = (scan - 1) * DRIFT_PER_SCAN
            change_at = None
        case "width":
            white = np.where(after, WHITE_LINE_SIGMA * (1.0 + WIDTH_CHANGE), WHITE_LINE_SIGMA)
        case _:
            assert_never(kind)
    return SeriesTruth(
        kind=kind,
        change_at=change_at,
        centre=tuple((centre + jitter).tolist()),
        jitter=tuple(jitter.tolist()),
        height=tuple(height.tolist()),
        white_line_sigma=tuple(white.tolist()),
        noise_sigma=NOISE_SIGMA,
    )


def clean_scans(truth: SeriesTruth) -> Matrix:
    """Evaluate the noiseless scans.

    Args:
        truth (SeriesTruth): The per-scan parameters.

    Returns:
        Matrix: One row of 601 points per scan.
    """
    x = AXIS[np.newaxis, :]
    centre = np.asarray(truth.centre)[:, np.newaxis]
    height = np.asarray(truth.height)[:, np.newaxis]
    edge = height * (0.5 + np.arctan((x - centre) / EDGE_WIDTH) / np.pi)
    sigma = np.asarray(truth.white_line_sigma)[:, np.newaxis]
    has_line = sigma > 0.0
    safe = np.where(has_line, sigma, 1.0)
    height_line = WHITE_LINE_AREA / (safe * np.sqrt(2.0 * np.pi))
    line = height_line * np.exp(-0.5 * ((x - centre) / safe) ** 2)
    return edge + np.where(has_line, line, 0.0)


def drift_series(kind: ChangeKind, seed: int) -> tuple[Matrix, SeriesTruth]:
    """Draw one noisy series of 20 scans and its truth.

    Args:
        kind (ChangeKind): The change kind.
        seed (int): The seed of the series.

    Returns:
        tuple[Matrix, SeriesTruth]: The noisy scans (one row each) and their truth.
    """
    rng = _rng(kind, seed)
    truth = _truth(kind, rng, JITTER_SD)
    noise = rng.normal(0.0, truth.noise_sigma, (N_SCANS, AXIS.size))
    return clean_scans(truth) + noise, truth


def split_sse(scans: Matrix, k: int) -> float:
    """Residual sum of squares of a per-point mean before scan k and another from scan k on.

    Args:
        scans (Matrix): One row per scan.
        k (int): The 1-based first scan of the second segment, 2..n.

    Returns:
        float: The two-segment SSE.
    """
    before, after = scans[: k - 1], scans[k - 1 :]
    return null_sse(before) + null_sse(after)


def best_split(scans: Matrix) -> tuple[int, float]:
    """Search every first changed scan k = 2..n exhaustively for the least two-segment SSE.

    Args:
        scans (Matrix): One row per scan.

    Returns:
        tuple[int, float]: The best k (the first on a tie) and its SSE.
    """
    best_k, best = 0, np.inf
    for k in range(2, scans.shape[0] + 1):
        sse = split_sse(scans, k)
        if sse < best:
            best_k, best = k, sse
    return best_k, float(best)


def null_sse(scans: Matrix) -> float:
    """Residual sum of squares of one per-point mean over all scans (no change).

    Args:
        scans (Matrix): One row per scan.

    Returns:
        float: The SSE.
    """
    return float(np.sum((scans - scans.mean(axis=0)) ** 2))


def trend_sse(scans: Matrix) -> float:
    """Residual sum of squares of a per-point straight line over the scan index (drift).

    Args:
        scans (Matrix): One row per scan.

    Returns:
        float: The SSE summed over the points.
    """
    index = np.arange(1.0, scans.shape[0] + 1.0)
    design = np.column_stack([index, np.ones_like(index)])
    _, ssr, _, _ = np.linalg.lstsq(design, scans, rcond=None)
    return float(np.sum(ssr))
