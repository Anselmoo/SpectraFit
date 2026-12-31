"""Synthetic images for the tests of 2-D images and maps, and the recovery bounds of the fits."""

import math

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.project import SourceFile
from spectrafit.project.maps import MapCoordinate, SignalMap, masked_rows

type Array = npt.NDArray[np.float64]


def image(  # noqa: PLR0913  # one keyword per part of an image a test sets
    values: Array,
    *,
    sigma: Array | None = None,
    masked: npt.NDArray[np.bool_] | None = None,
    rows: Array | None = None,
    axis: Array | None = None,
    names: tuple[str, str] = ("row", "column"),
    unit: str = "px",
    scale_sigma: Array | None = None,
    sigma_correlated: bool = False,
    path: str = "maps/image.dat",
) -> SignalMap:
    """Build an image read from a file.

    Args:
        values (Array): The values, row by column.
        sigma (Array | None): Their sigma.
        masked (npt.NDArray[np.bool_] | None): True where a point is masked.
        rows (Array | None): Row coordinates; None for 0, 1, 2, ...
        axis (Array | None): Axis values; None for 0, 1, 2, ...
        names (tuple[str, str]): Names of the row coordinate and the axis.
        unit (str): Unit of both.
        scale_sigma (Array | None): Relative uncertainty of a factor of each row.
        sigma_correlated (bool): Neighbouring points share noise.
        path (str): Path of the file, to tell equal images apart.

    Returns:
        SignalMap: The image.
    """
    n_rows, n_points = values.shape
    at = np.arange(float(n_rows)) if rows is None else rows
    return SignalMap(
        source=SourceFile(path=path, sha256="sha256:" + "ab" * 32),
        coordinates=(MapCoordinate(name=names[0], unit=unit, values=at),),
        axis_name=names[1],
        axis=np.arange(float(n_points)) if axis is None else axis,
        axis_unit=unit,
        value_unit="counts",
        values=tuple(values),
        sigma=() if sigma is None else tuple(sigma),
        masked=() if masked is None else masked_rows(masked),
        scale_sigma=scale_sigma,
        sigma_correlated=sigma_correlated,
    )


def counted(rng: np.random.Generator, expected: Array) -> SignalMap:
    """Draw an image of Poisson counts with the usual sigma of a count.

    Args:
        rng (np.random.Generator): The random numbers.
        expected (Array): Expected counts.

    Returns:
        SignalMap: The image, sigma ``sqrt(max(N, 1))``.
    """
    counts = rng.poisson(expected).astype(np.float64)
    return image(counts, sigma=np.sqrt(np.maximum(counts, 1.0)))


def every_cell(cells: tuple[tuple[float | None, ...], ...] | None) -> Array:
    """Give the sigma or the covariance of an image fit as an array.

    Args:
        cells (tuple[tuple[float | None, ...], ...] | None): The field of the result.

    Returns:
        Array: Its numbers; a withheld error fails the test that asks for it.
    """
    assert cells is not None
    numbers = [[cell for cell in row if cell is not None] for row in cells]
    assert [len(row) for row in numbers] == [len(row) for row in cells]
    return np.array(numbers)


class Recovery(BaseModel):
    """How the repeated estimates of one parameter lie around the truth.

    Attributes:
        n (int): Replicates.
        bias (float): Mean distance from the truth in standard deviations of the estimate.
        inner (int): Replicates whose 68 % interval holds the truth.
        outer (int): Replicates whose 95 % interval holds the truth.
        pull_sd (float): Standard deviation of the distance in standard uncertainties.
        largest_pull (float): The largest such distance, without its sign.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int = Field(ge=2)
    bias: float
    inner: int = Field(ge=0)
    outer: int = Field(ge=0)
    pull_sd: float = Field(ge=0)
    largest_pull: float = Field(ge=0)


def recovery_of(offsets: Array, sigma: Array) -> tuple[Recovery, ...]:
    """Work out the recovery of every parameter.

    Args:
        offsets (Array): Estimate minus truth, one row per replicate, one column per parameter.
        sigma (Array): The standard uncertainties of the estimates, in the same shape.

    Returns:
        tuple[Recovery, ...]: One per parameter.
    """
    pull = offsets / sigma
    return tuple(
        Recovery(
            n=len(pull),
            bias=float(offsets[:, k].mean() / offsets[:, k].std(ddof=1)),
            inner=int((np.abs(pull[:, k]) <= 1.0).sum()),
            outer=int((np.abs(pull[:, k]) <= 1.959964).sum()),
            pull_sd=float(pull[:, k].std(ddof=1)),
            largest_pull=float(np.abs(pull[:, k]).max()),
        )
        for k in range(pull.shape[1])
    )


def missed_bounds(name: str, found: Recovery, *, slack: float) -> list[str]:
    """Compare the recovery of one parameter with the bounds of the coverage gate.

    The bounds are ``|bias| <= 0.1 SD``, 68 % coverage in [0.64, 0.73], 95 % in [0.93, 0.97] and a
    pull SD in [0.90, 1.10]. With few replicates a correct method misses them by chance, so each
    bound is widened by ``slack`` standard errors of what it bounds; 0 gives the bounds themselves.

    Args:
        name (str): Name of the parameter, for the message.
        found (Recovery): Its recovery.
        slack (float): Standard errors added to each bound.

    Returns:
        list[str]: One line per missed bound; empty if all are met.
    """
    unit = slack / math.sqrt(found.n)
    checks = (
        ("bias/SD", abs(found.bias), 0.0, 0.1, 1.0),
        ("68 %", found.inner / found.n, 0.64, 0.73, 0.4654),
        ("95 %", found.outer / found.n, 0.93, 0.97, 0.2180),
        ("pull SD", found.pull_sd, 0.90, 1.10, math.sqrt(0.5)),
    )
    return [
        f"{name}: {what} {value:.4f} not in [{lo - size * unit:.4f}, {hi + size * unit:.4f}]"
        for what, value, lo, hi, size in checks
        if not lo - size * unit <= value <= hi + size * unit
    ]


def recovery_misses(estimates: Array, sigma: Array, truth: Array, *, slack: float) -> list[str]:
    """Compare repeated estimates with the bounds of the coverage gate, see `missed_bounds`.

    Args:
        estimates (Array): One row per replicate, one column per parameter.
        sigma (Array): Their standard uncertainties, in the same shape.
        truth (Array): The true parameters.
        slack (float): Standard errors added to each bound.

    Returns:
        list[str]: One line per missed bound; empty if all are met.
    """
    return [
        line
        for k, found in enumerate(recovery_of(estimates - truth, sigma))
        for line in missed_bounds(f"parameter {k}", found, slack=slack)
    ]
