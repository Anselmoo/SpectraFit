"""Builders for the batch tests: seeded spectra, one template, failing items and stub engines.

Every spectrum is one Gaussian on a constant level with seeded noise, so the same call gives
the same bytes. The seeds come from `spectrafit.synthetic.replicate_seed`. Every fit result
a test uses comes from `fit_spectrum` (through `run_batch`); nothing here builds a `FitResult`
by hand.

The worker helpers run the worker entry in the calling process, for tests of the executors
that replace the module-level launch seam (`executors._launch`) by a call of `_worker.main`.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, override

import numpy as np

from spectrafit.fitting import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FittedParameter,
    Vector,
)
from spectrafit.fitting._core import CoreEngine, weighted_rss
from spectrafit.fitting._run_directory import (
    MANIFEST_ENV,
    MANIFEST_NAME,
    RunManifest,
    shard_names,
)
from spectrafit.fitting._shard import RESULTS_FOLDER, Shard, shard_path
from spectrafit.fitting._worker import main
from spectrafit.fitting.batch import BatchItem
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    component_parameters,
    parameter_specs,
)
from spectrafit.synthetic import BASE_SEED, replicate_seed

POINTS: Final = 41
"""Points per spectrum: few, so that a thousand fits stay fast."""

NOISE: Final = 0.05
"""Standard deviation of the noise, also given as sigma."""

STREAM: Final = 77
"""Stream number of the batch fixtures for `replicate_seed`."""

TRUTH: Final = {"amplitude": 2.0, "center": 0.1, "sigma": 0.8, "level": 0.5}
"""True parameters of every spectrum."""

WORKER_COMMAND_LENGTH: Final = 4
"""Words of ``python -I -m spectrafit.fitting._worker`` that `in_process_worker` skips."""

SLURM_TASK_ID: Final = "SLURM_ARRAY_TASK_ID"
"""The environment variable that tells a Slurm array task which shard is its own."""


def template() -> FitModel:
    """Build the template: a Gaussian on a constant level, four free parameters.

    Returns:
        FitModel: Two components, started away from the truth.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=0.3),
                sigma=ParameterSpec(value=1.0, min=0.05),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
        )
    )


def _axis() -> Vector:
    return np.linspace(-4.0, 4.0, POINTS)


def _curve(x: Vector) -> Vector:
    t = TRUTH
    peak = t["amplitude"] * np.exp(-0.5 * ((x - t["center"]) / t["sigma"]) ** 2)
    return np.asarray(peak + t["level"], dtype=np.float64)


def spectrum(replicate: int, *, with_sigma: bool = True) -> FitData:
    """Build one seeded spectrum.

    Args:
        replicate (int): The replicate number; it selects the noise seed.
        with_sigma (bool): Give sigma at every point.

    Returns:
        FitData: `POINTS` points of the true curve plus Gaussian noise.
    """
    x = _axis()
    rng = np.random.default_rng(replicate_seed(BASE_SEED, STREAM, replicate))
    y = _curve(x) + rng.normal(0.0, NOISE, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(NOISE,) * x.size if with_sigma else None,
        axis_unit="1",
        value_unit="1",
    )


def items(count: int, *, first: int = 0) -> tuple[BatchItem, ...]:
    """Build seeded items, labelled ``s<replicate>``.

    Args:
        count (int): How many items.
        first (int): The replicate number of the first item.

    Returns:
        tuple[BatchItem, ...]: One item per replicate, in order.
    """
    return tuple(
        BatchItem(label=f"s{number}", data=spectrum(number))
        for number in range(first, first + count)
    )


def starved_item(label: str) -> BatchItem:
    """Build an item that `fit_spectrum` refuses: no sigma and as many points as parameters.

    Args:
        label (str): The label.

    Returns:
        BatchItem: Four points without sigma for the four free parameters of `template`.
    """
    x = (-1.0, 0.0, 1.0, 2.0)
    return BatchItem(
        label=label, data=FitData(x=x, y=(0.5, 2.5, 1.0, 0.5), axis_unit="1", value_unit="1")
    )


def masked_item(label: str) -> BatchItem:
    """Build an item with a masked point that has no value (NaN, as a null reads).

    Args:
        label (str): The label.

    Returns:
        BatchItem: `POINTS` points; the point at index 3 is masked, with y and sigma NaN.
    """
    data = spectrum(0)
    y = list(data.y)
    sigma = list(data.sigma or ())
    y[3] = float("nan")
    sigma[3] = float("nan")
    masked = FitData(
        x=data.x, y=tuple(y), sigma=tuple(sigma), masked=(3,), axis_unit="1", value_unit="1"
    )
    return BatchItem(label=label, data=masked)


def flat_item(label: str) -> BatchItem:
    """Build an item with noise and no peak, which peak seeding refuses.

    Args:
        label (str): The label.

    Returns:
        BatchItem: `POINTS` points of a constant level plus seeded noise.
    """
    x = _axis()
    rng = np.random.default_rng(replicate_seed(BASE_SEED, STREAM, 10_000))
    y = TRUTH["level"] + rng.normal(0.0, NOISE, x.size)
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(NOISE,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    return BatchItem(label=label, data=data)


SPIKE_INDEX: Final = 10
"""The masked index that carries a huge finite value in `spike_item`."""

SPIKE_VALUE: Final = 1000.0
"""The value at `SPIKE_INDEX`, far above the peak."""


def spike_item(label: str) -> BatchItem:
    """Build an item whose masked point holds a huge finite value (a glitch left out of the fit).

    Args:
        label (str): The label.

    Returns:
        BatchItem: Replicate 0 with y at `SPIKE_INDEX` set to `SPIKE_VALUE` and that index masked.
    """
    data = spectrum(0)
    y = list(data.y)
    y[SPIKE_INDEX] = SPIKE_VALUE
    spiked = FitData(
        x=data.x, y=tuple(y), sigma=data.sigma, masked=(SPIKE_INDEX,), axis_unit="1", value_unit="1"
    )
    return BatchItem(label=label, data=spiked)


def is_drop_one_refit(request: FitRequest) -> bool:
    """Tell whether a solve is one of the drop-one refits, not a fit of its own.

    `spectrafit.fitting.run.drop_one_dchi2` switches one component off: its amplitude is 0 and
    every parameter of it is held. A fake engine that scripts or counts the fits of a model uses
    this to tell those refits apart.

    Args:
        request (FitRequest): The request the engine was asked to solve.

    Returns:
        bool: True when a component with an amplitude has it at 0 with all its parameters held.
    """
    for component in request.model.components:
        amplitude = type(component).AMPLITUDE
        if amplitude is None:
            continue
        specs = dict(component_parameters(component))
        if specs[amplitude].value == 0.0 and not any(spec.vary for spec in specs.values()):
            return True
    return False


class StubEngine:
    """An engine that reports the start values, with a chosen verdict.

    The start values are not the best fit, so the stationarity check flags the endpoint:
    a cheap way to a `warning` row.

    Attributes:
        success (bool): The verdict the engine reports.
        message (str): The termination message the engine reports.
    """

    def __init__(self, *, success: bool = True, message: str = "stub engine") -> None:
        """Keep the verdict.

        Args:
            success (bool): The verdict to report.
            message (str): The termination message to report.
        """
        self.success = success
        self.message = message

    @property
    def info(self) -> EngineInfo:
        """Name the stub.

        Returns:
            EngineInfo: ``start-stub``.
        """
        return EngineInfo(name="start-stub", version="0")

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with spectrafit-core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model at ``data.x``.
        """
        return CoreEngine().evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Return the start values with the chosen verdict.

        Args:
            request (FitRequest): Model and data.

        Returns:
            EngineOutcome: The start values as the endpoint.
        """
        specs = parameter_specs(request.model)
        values = {name: spec.value for name, spec in specs}
        rss = weighted_rss(request.data, self.evaluate(request.model, request.data, values))
        n_varied = sum(spec.vary for _, spec in specs)
        return EngineOutcome(
            engine=self.info,
            success=self.success,
            message=self.message,
            parameters=tuple(
                FittedParameter(name=name, value=spec.value, engine_sigma=None, vary=spec.vary)
                for name, spec in specs
            ),
            rss=rss,
            dof=len(request.data.x) - n_varied,
            n_iterations=0,
        )


class RaisingEngine(StubEngine):
    """An engine whose `solve` raises, to show that only a `SpectraFitError` is caught.

    Attributes:
        error (Exception): What `solve` raises.
    """

    def __init__(self, error: Exception) -> None:
        """Keep the error.

        Args:
            error (Exception): What `solve` raises.
        """
        super().__init__()
        self.error = error

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Raise the error.

        Args:
            request (FitRequest): Ignored.
        """
        raise self.error


def never_stopping() -> bool:
    """Answer the worker's question whether it was asked to stop: never.

    Returns:
        bool: False.
    """
    return False


def in_process_worker(argv: Sequence[str], settings: Mapping[str, str]) -> tuple[int, str]:
    """Run the worker entry in this process, as a replacement of the launch seam.

    Args:
        argv (Sequence[str]): The full command, ``python -I -m spectrafit.fitting._worker`` and
            the worker's own arguments, of which there must be none; the first four words are
            dropped.
        settings (Mapping[str, str]): The environment variables the launch adds.

    Returns:
        tuple[int, str]: Exit code and standard error text.
    """
    return main(list(argv)[WORKER_COMMAND_LENGTH:], {**os.environ, **settings}, never_stopping)


def run_directory(directory: Path, shards: Sequence[Shard]) -> Path:
    """Write a run directory as the batch driver does: manifest, shard files, ``results``.

    Args:
        directory (Path): Where to make it; it must not exist or be empty.
        shards (Sequence[Shard]): The shards.

    Returns:
        Path: The absolute path of its ``manifest.json``.
    """
    (directory / RESULTS_FOLDER).mkdir(parents=True)
    for number, shard in enumerate(shards):
        shard_path(directory, number).write_text(shard.model_dump_json(), "utf-8")
    manifest = RunManifest(batch_key=None, shards=shard_names(len(shards)), software="test")
    path = directory.resolve() / MANIFEST_NAME
    path.write_text(manifest.model_dump_json(), "utf-8")
    return path


def worker_environment(manifest: Path, number: int) -> dict[str, str]:
    """Name the two settings of a worker.

    Args:
        manifest (Path): The absolute path of the manifest.
        number (int): The shard number.

    Returns:
        dict[str, str]: The environment variables.
    """
    return {MANIFEST_ENV: str(manifest), SLURM_TASK_ID: str(number)}
