r"""The long recovery runs of the image fits, and the committed record of them.

The bounds of the coverage gate are judged over 2000 replicates. Four runs do this, each with its
own seed (`RUNS`):

- ``peak``: one 2-D Gaussian on 64 x 64 points, Poisson counts;
- ``map``: a 1-D fit of each pixel of two maps of 32 x 32 pixels, 2048 fits, pooled over the pixels;
- ``surface``: a background of degree 2 under a 2-D Gaussian;
- ``plane``: three features of a RIXS plane of 64 x 128 points.

**Can a correct method meet the bounds?** With 2000 replicates the standard errors are 0.022 for the
bias in SD, 0.0104 and 0.0049 for the two coverages and 0.016 for the pull SD. The nearest bound is
4.1 of them away, so a correct method misses one of the 116 bounds with a chance of about 0.2 %.
Error bars that are 50 % too large give a pull SD of 0.67 and a 68 % coverage of 0.87, more than 13
standard errors outside. With 60 replicates and a slack of four standard errors the same fault stays
inside every bound, so the short tests cannot see it.

**The record.** Every replicate draws from ``default_rng([seed, number])``, so it can be repeated
alone. ``tests/golden/image_recovery/n2000.json`` holds for each run the figures of all replicates
and the estimates of every hundredth or sixty-fourth one. A test on every change repeats those; the
tests marked `nightly` repeat the runs. A fit that fails, has no errors or warns is `unusable`; no
bound forgives one. The exceptions are the warnings `turned_peak` and `model_misfit`, which come by
chance for about 0.5 and 0.2 % of the right models and change no number. No more than 20 fits in
2000 may have a misfit, the 1 % allowed by chance. A fit called turned is judged like any other and
counted in `turned`; a run has to have 1 to 20 of them in 2000. More than 20 is above the allowed 1
%, and none at all has a chance of 4e-5 while the warning works.

``uv run --locked python -m tests.image_runs [RUN ...]`` makes the named runs, or all, with two
processes and writes them into the record.
"""

import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from tests.image_fixtures import (
    Array,
    Recovery,
    every_cell,
    image,
    missed_bounds,
    recovery_of,
)

from spectrafit.fitting import map_items, run_batch
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import ImageSolver, PeakShape
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.modules.image_fit import ImageFit, ImageFitResult, fit_image
from spectrafit.modules.image_surface import SurfaceFit, fit_surface
from spectrafit.modules.map_region import RectangleRegion
from spectrafit.project import SourceFile
from spectrafit.project.maps import MapCoordinate, SignalMap

type RunName = Literal["peak", "map", "surface", "plane"]
"""The runs."""

RECORD_PATH: Final = Path(__file__).resolve().parent / "golden" / "image_recovery" / "n2000.json"
"""The committed record."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_SHAPE: Final = ("amplitude", "row_centre", "axis_centre", "row_width", "axis_width")
_CHUNK: Final = 50
_JUDGED: Final = ("amplitude", "center", "sigma")


class RunPlan(BaseModel):
    """What a run consists of, fixed before it is made.

    Attributes:
        n (int): Fits.
        seed (int): Seed of the run.
        every (int): Distance of the replicates whose estimates are stored.
        names (tuple[str, ...]): The parameters judged.
        largest_pull (float | None): No single pull may lie beyond it; None for no such
            rule.
        turned (tuple[int, int] | None): The fewest and the most fits that may be called turned;
            None where no image peak is fitted.
        misfit (int | None): The most fits that may have the warning `model_misfit`; None as above.
    """

    model_config = _FROZEN

    n: int
    seed: int
    every: int
    names: tuple[str, ...]
    largest_pull: float | None = None
    turned: tuple[int, int] | None = None
    misfit: int | None = None


_TURNED: Final = (1, 20)
_MISFIT: Final = 20
_COUNTED: Final = frozenset({"turned_peak", "model_misfit"})


RUNS: Final[dict[RunName, RunPlan]] = {
    "peak": RunPlan(n=2000, seed=62, every=100, names=_SHAPE, turned=_TURNED, misfit=_MISFIT),
    "map": RunPlan(n=2048, seed=76, every=64, names=_JUDGED, largest_pull=5.5),
    "surface": RunPlan(n=2000, seed=42, every=100, names=("1", "u", "v", "u^2", "u v", "v^2")),
    "plane": RunPlan(
        n=2000,
        seed=64,
        every=100,
        names=tuple(f"{k} {name}" for k in "123" for name in _SHAPE),
        turned=_TURNED,
        misfit=_MISFIT,
    ),
}
"""The runs, with seeds chosen before any of them was made."""


class Replicate(BaseModel):
    """One stored fit.

    Attributes:
        offsets (tuple[float, ...]): Estimate minus truth, per parameter.
        sigma (tuple[float, ...]): Standard uncertainty, per parameter.
    """

    model_config = _FROZEN

    offsets: tuple[float, ...]
    sigma: tuple[float, ...]


class RunRecord(BaseModel):
    """The outcome of one run.

    Attributes:
        n (int): Fits made.
        seed (int): Seed of the run.
        unusable (int): Fits that failed, have no errors or warn otherwise than with
            `turned_peak` or `model_misfit`; they count as not covering.
        turned (int | None): Fits with the warning `turned_peak`; None where no image peak is
            fitted.
        misfit (int | None): Fits with the warning `model_misfit`; None as above.
        figures (dict[str, Recovery]): The recovery of every parameter.
        sample (dict[int, Replicate]): The stored replicates, by number.
    """

    model_config = _FROZEN

    n: int
    seed: int
    unusable: int = Field(ge=0)
    turned: int | None = Field(default=None, ge=0)
    misfit: int | None = Field(default=None, ge=0)
    figures: dict[str, Recovery]
    sample: dict[int, Replicate]


class Record(BaseModel):
    """The committed record.

    Attributes:
        runs (dict[RunName, RunRecord]): The runs made.
    """

    model_config = _FROZEN

    runs: dict[RunName, RunRecord]


def peak_of(numbers: tuple[float, ...]) -> PeakShape:
    """Name the five numbers of a peak.

    Returns:
        PeakShape: Height, the two centres and the two widths.
    """
    return PeakShape.model_validate(
        dict(
            zip(
                ("amplitude", "row_centre", "axis_centre", "row_width", "axis_width"),
                numbers,
                strict=True,
            )
        )
    )


def start_of(numbers: tuple[float, ...]) -> PeakShape:
    """Give start values off by a fifth in height and width and by half a width in place.

    Returns:
        PeakShape: The start.
    """
    height, row, column, across, along = numbers
    return peak_of((0.8 * height, row + across / 2, column - along / 2, 1.2 * across, 0.8 * along))


def gaussian(x: Array, y: Array, numbers: tuple[float, ...], degrees: float = 0.0) -> Array:
    """Evaluate a rotated Gaussian peak, written without the module under test.

    Returns:
        Array: The peak at the points.
    """
    height, row, column, across, along = numbers
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    u, v = c * (x - row) + s * (y - column), c * (y - column) - s * (x - row)
    return height * np.exp(-(u**2) / (2 * across**2) - v**2 / (2 * along**2))


def grid(n_rows: int, n_points: int) -> tuple[Array, Array]:
    """Give the row and the column of every point.

    Returns:
        tuple[Array, Array]: Both, in the shape of the image.
    """
    x, y = np.meshgrid(np.arange(float(n_rows)), np.arange(float(n_points)), indexing="ij")
    return x, y


PEAK: Final = (200.0, 30.3, 33.6, 4.0, 6.0)
"""The peak of the run ``peak``: height, centres and widths."""

INCIDENT: Final = 7110.0 + 0.25 * np.arange(64.0)
EMISSION: Final = 7096.0 + 0.2 * np.arange(128.0)
FEATURES: Final = (
    (250.0, 7114.0, 3.0, 0.8, 0.7),
    (180.0, 7118.0, 8.0, 1.0, 0.9),
    (120.0, 7122.0, 5.0, 0.9, 1.1),
)
"""Height, incident energy, energy transfer and the two widths of three RIXS features."""

SURFACE: Final = np.array([30.0, 0.15, -0.1, 0.006, 0.003, 0.005])
"""The coefficients of the run ``surface``."""

BESIDE_PEAK: Final = RectangleRegion(axis_lo=10.5, axis_hi=55.5, row_lo=9.5, row_hi=48.5)
"""5.5 Gaussian widths around the peak of `surface_counts`, left out of the surface fit."""

_ENGINE: Final = CoreEngine()


def fit_peak(rng: np.random.Generator, solver: ImageSolver = _ENGINE) -> ImageFitResult:
    """Fit one peak on a known level of 3 counts in 64 x 64 points.

    Returns:
        ImageFitResult: The fit.
    """
    counts = rng.poisson(gaussian(*grid(64, 64), PEAK) + 3.0).astype(np.float64)
    return fit_image(image(counts), ImageFit(peaks=(start_of(PEAK),)), solver, background=3.0)


def fit_plane(rng: np.random.Generator, solver: ImageSolver = _ENGINE) -> ImageFitResult:
    """Fit three features of a RIXS plane, over incident energy and energy transfer.

    Returns:
        ImageFitResult: The fit.
    """
    x, out = np.meshgrid(INCIDENT, EMISSION, indexing="ij")
    expected = np.sum([gaussian(x, x - out, numbers) for numbers in FEATURES], axis=0) + 1.0
    plane = image(
        rng.poisson(expected).astype(np.float64),
        rows=INCIDENT,
        axis=EMISSION,
        names=("incident_energy", "emission_energy"),
        unit="eV",
    )
    step = ImageFit(peaks=tuple(start_of(numbers) for numbers in FEATURES), over_transfer=True)
    return fit_image(plane, step, solver, background=1.0)


def surface_counts() -> Array:
    """Give the expected counts of a surface of degree 2 under a peak in 64 x 64 points.

    Returns:
        Array: The expected counts.
    """
    x, y = grid(64, 64)
    u, v, b = x - 31.5, y - 31.5, SURFACE
    level = b[0] + b[1] * u + b[2] * v + b[3] * u**2 + b[4] * u * v + b[5] * v**2
    return level + gaussian(x, y, (200.0, 29.0, 33.0, 3.5, 4.0))


type _Judged = tuple[tuple[Array, Array] | None, frozenset[str]]
"""Offsets and sigma of a fit, None where it is unusable; and the kinds of its warnings."""


def _numbers(fit: ImageFitResult, truth: Array) -> _Judged:
    # what a run takes from an image fit
    kinds = frozenset(warning.kind for warning in fit.warnings)
    if not fit.success or fit.sigma is None or kinds - _COUNTED:
        return None, kinds
    offsets = np.ravel([peak.values() for peak in fit.peaks]) - truth
    return (offsets, every_cell(fit.sigma).ravel()), kinds


def _one(run: RunName, number: int, solver: ImageSolver) -> _Judged:
    # the replicate of a run that draws one image each
    rng = np.random.default_rng([RUNS[run].seed, number])
    if run == "peak":
        return _numbers(fit_peak(rng, solver), np.array(PEAK))
    if run == "plane":
        return _numbers(fit_plane(rng, solver), np.ravel(FEATURES))
    counts = rng.poisson(surface_counts()).astype(np.float64)
    surface = fit_surface(image(counts), SurfaceFit(exclude=(BESIDE_PEAK,)))
    return (np.array(surface.coefficients) - SURFACE, np.array(surface.sigma)), frozenset()


SIDE: Final = 32
_LEVEL: Final = 40.0
_MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1000.0),
            center=ParameterSpec(value=23.5),
            sigma=ParameterSpec(value=3.0),
        ),
        ConstantBackground(id="bg", c=ParameterSpec(value=30.0)),
    )
)
"""The model of every pixel; the level is free and not judged."""


def drawn_map(seed: int, number: int) -> tuple[SignalMap, Array]:
    """Draw a map of 32 x 32 pixels, each with a peak of its own on 40 counts over 48 points.

    The sigma of a point is the root of its count, as a reader of raw counts gives it. That lowers a
    fitted level by about one count and leaves the peak in place, because the level is free.

    Args:
        seed (int): Seed of the run.
        number (int): Number of the map.

    Returns:
        tuple[SignalMap, Array]: The map, and height, centre and width of every pixel.
    """
    rng = np.random.default_rng([seed, number])
    pixels, axis = np.arange(SIDE * SIDE), np.arange(48.0)
    truth = rng.uniform((300.0, 20.0, 2.5), (3000.0, 27.0, 4.0), (pixels.size, 3))
    height, centre, width = (column[:, None] for column in truth.T)
    counts = rng.poisson(_LEVEL + height * np.exp(-0.5 * ((axis - centre) / width) ** 2))
    values = counts.astype(np.float64)
    drawn = SignalMap(
        source=SourceFile(path="maps/pixels.dat", sha256="sha256:" + "ab" * 32),
        coordinates=(
            MapCoordinate(name="x", unit="px", values=(pixels // SIDE).astype(np.float64)),
            MapCoordinate(name="y", unit="px", values=(pixels % SIDE).astype(np.float64)),
        ),
        axis_name="channel",
        axis=axis,
        axis_unit="px",
        value_unit="counts",
        values=tuple(values),
        sigma=tuple(np.sqrt(np.maximum(values, 1.0))),
    )
    return drawn, truth


def _pixels(seed: int, numbers: Sequence[int]) -> list[tuple[Array, Array] | None]:
    # the pulls of single pixels, numbered through the maps; a pull has the sigma 1
    found: list[tuple[Array, Array] | None] = []
    size = SIDE * SIDE
    for number in sorted({k // size for k in numbers}):
        plane, truth = drawn_map(seed, number)
        items = map_items(plane)
        mine = [k % size for k in numbers if k // size == number]
        table = run_batch(tuple(items[pixel] for pixel in mine), _MODEL)
        for pixel, row in zip(mine, table.rows, strict=True):
            free = () if row.result is None else row.result.outcome.parameters[:3]
            errors = [p.engine_sigma for p in free if p.engine_sigma is not None]
            if row.result is None or not row.result.outcome.success or len(errors) != len(_JUDGED):
                found.append(None)
                continue
            assert tuple(p.name.split(".")[-1] for p in free) == _JUDGED
            pull = (np.array([p.value for p in free]) - truth[pixel]) / np.array(errors)
            found.append((pull, np.ones(3)))
    return found


def judged(run: RunName, numbers: Sequence[int], solver: ImageSolver = _ENGINE) -> list[_Judged]:
    """Make single replicates of a run with the kinds of their warnings.

    Args:
        run (RunName): The run.
        numbers (Sequence[int]): Their numbers, ascending.
        solver (ImageSolver): The engine of the image fits.

    Returns:
        list[_Judged]: What `replicates` gives, each with the kinds of its warnings.
    """
    if run == "map":
        return [(pair, frozenset()) for pair in _pixels(RUNS[run].seed, numbers)]
    return [_one(run, number, solver) for number in numbers]


def replicates(
    run: RunName, numbers: Sequence[int], solver: ImageSolver = _ENGINE
) -> list[tuple[Array, Array] | None]:
    """Make single replicates of a run.

    Args:
        run (RunName): The run.
        numbers (Sequence[int]): Their numbers, ascending.
        solver (ImageSolver): The engine of the image fits.

    Returns:
        list[tuple[Array, Array] | None]: Estimate minus truth, and sigma, per parameter; None for
            an unusable fit. For ``map`` both are divided by the sigma, so that pixels with
            different peaks can be pooled.
    """
    return [pair for pair, _ in judged(run, numbers, solver)]


def record_of(run: RunName, fits: Sequence[_Judged]) -> RunRecord:
    """Summarise a whole run.

    Args:
        run (RunName): The run.
        fits (Sequence[_Judged]): All its replicates, in order.

    Returns:
        RunRecord: The figures of the usable fits and the stored replicates.
    """
    plan, found = RUNS[run], [pair for pair, _ in fits]
    usable = [pair for pair in found if pair is not None]
    offsets, sigma = (np.array([pair[part] for pair in usable]) for part in (0, 1))
    sample = {
        k: Replicate(offsets=tuple(pair[0].tolist()), sigma=tuple(pair[1].tolist()))
        for k, pair in enumerate(found)
        if k % plan.every == 0 and pair is not None
    }
    return RunRecord(
        n=len(found),
        seed=plan.seed,
        unusable=len(found) - len(usable),
        turned=None if plan.turned is None else sum("turned_peak" in kinds for _, kinds in fits),
        misfit=None if plan.misfit is None else sum("model_misfit" in kinds for _, kinds in fits),
        figures=dict(zip(plan.names, recovery_of(offsets, sigma), strict=True)),
        sample=sample,
    )


def make_run(run: RunName, workers: int = 1) -> RunRecord:
    """Make a whole run.

    Args:
        run (RunName): The run.
        workers (int): Processes; the numbers do not depend on it.

    Returns:
        RunRecord: Its record.
    """
    numbers = range(RUNS[run].n)
    if workers == 1:
        return record_of(run, judged(run, numbers))
    chunks = [numbers[k : k + _CHUNK] for k in range(0, len(numbers), _CHUNK)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return record_of(
            run, [fit for part in pool.map(partial(judged, run), chunks) for fit in part]
        )


def misses(run: RunName, record: RunRecord) -> list[str]:
    """Judge a whole run by the bounds of the coverage gate themselves.

    Args:
        run (RunName): The run.
        record (RunRecord): Its record.

    Returns:
        list[str]: One line per missed bound; empty if the run is complete and meets all.
    """
    plan = RUNS[run]
    if (record.n, record.seed, tuple(record.figures)) != (plan.n, plan.seed, plan.names):
        return [f"{run}: not the planned run"]
    found = [f"{run}: {record.unusable} unusable fits"] if record.unusable else []
    if plan.turned is not None:
        least, most = plan.turned
        if record.turned is None or not least <= record.turned <= most:
            found.append(f"{run}: {record.turned} fits called turned, not {least} to {most}")
    if plan.misfit is not None and (record.misfit is None or record.misfit > plan.misfit):
        found.append(f"{run}: {record.misfit} fits with a misfit, not 0 to {plan.misfit}")
    for name, figures in record.figures.items():
        found += missed_bounds(name, figures, slack=0.0)
        if plan.largest_pull is not None and figures.largest_pull > plan.largest_pull:
            found.append(f"{name}: a pull of {figures.largest_pull:.2f}")
    return found


def moved(ours: Sequence[tuple[Array, Array] | None], stored: Sequence[Replicate]) -> list[str]:
    """Compare repeated fits with the stored ones.

    An estimate may move by a thousandth of its stored sigma and a sigma by a thousandth of itself:
    room for another platform, far below what a bound can see.

    Args:
        ours (Sequence[tuple[Array, Array] | None]): The fits made now.
        stored (Sequence[Replicate]): The stored ones, in the same order.

    Returns:
        list[str]: One line per fit that differs.
    """
    lines = []
    for k, (now, then) in enumerate(zip(ours, stored, strict=True)):
        if now is None:
            lines.append(f"fit {k} is unusable")
            continue
        scale = np.array(then.sigma)
        apart = np.abs(now[0] - np.array(then.offsets)) / scale
        wider = np.abs(now[1] / scale - 1.0)
        if not (max(apart.max(), wider.max()) <= 1e-3):
            lines.append(f"fit {k}: moved {apart.max():.2g} sigma, sigma by {wider.max():.2g}")
    return lines


def other_figures(now: RunRecord, then: RunRecord) -> list[str]:
    """Compare a run made again with its stored record.

    Args:
        now (RunRecord): The run made now.
        then (RunRecord): The stored one.

    Returns:
        list[str]: One line per parameter whose figures differ: a coverage by more than two fits, or
            the bias or the pull SD by more than 0.001, which another platform does not reach. The
            fits called turned or with a misfit may differ by two as well.
    """
    lines = [] if now.unusable == then.unusable else [f"{now.unusable} unusable fits"]
    if abs((now.turned or 0) - (then.turned or 0)) > 2:
        lines.append(f"{now.turned} fits called turned against {then.turned}")
    if abs((now.misfit or 0) - (then.misfit or 0)) > 2:
        lines.append(f"{now.misfit} fits with a misfit against {then.misfit}")
    for name, ours in now.figures.items():
        stored = then.figures[name]
        counts = max(abs(ours.inner - stored.inner), abs(ours.outer - stored.outer))
        shift = max(abs(ours.bias - stored.bias), abs(ours.pull_sd - stored.pull_sd))
        if not (counts <= 2 and shift <= 1e-3):
            lines.append(f"{name}: {ours} against {stored}")
    return lines


def load_record() -> Record:
    """Read the committed record.

    Returns:
        Record: The runs.
    """
    return Record.model_validate_json(RECORD_PATH.read_bytes())


def main(names: Sequence[str]) -> int:
    """Make runs, print their figures and store them.

    Args:
        names (Sequence[str]): The runs; empty for all.

    Returns:
        int: 0 if every bound is met, 1 otherwise. The record is written in both cases.
    """
    runs = dict(load_record().runs) if RECORD_PATH.exists() else {}
    lines: list[str] = []
    for run in (name for name in RUNS if not names or name in names):
        runs[run] = make_run(run, workers=2)
        lines += misses(run, runs[run])
        sys.stdout.write(f"{run}: {runs[run].model_dump_json(exclude={'sample'})}\n")
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(Record(runs=runs).model_dump_json(indent=1) + "\n", encoding="utf-8")
    sys.stdout.write("\n".join([*lines, f"{len(lines)} missed bounds"]) + "\n")
    return 1 if lines else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
