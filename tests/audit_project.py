"""A bound project of committed, fitted runs for the consistency-audit tests.

`AuditProject.add` writes one run: a noisy Gaussian on a slope as a raw signal with the
metadata items ``calibration``, ``normalisation``, ``beamtime`` and ``sample``, regridded by one
of two recipes, committed (a fresh-process replay) and fitted with the spec's solver settings;
the fit result is stored, with those settings or, for a result as stored before schema 1-0-5,
without them. A run is named by its `RunSpec`, and the same spec gives the same run once.
"""

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from spectrafit.fitting import (
    FitRequest,
    FitResult,
    FitSettings,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.regrid import Regrid
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.metadata import Metadata, MetaItem
from spectrafit.project.recipe import document_of
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import (
    ModelledResult,
    OperationRef,
    PreparedSignal,
    RawSignal,
    SolverName,
    SourceFile,
)
from spectrafit.steps.paths import PathPolicy

MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.5, min=0.0),
            center=ParameterSpec(value=7119.0),
            sigma=ParameterSpec(value=2.0, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
OPERATION = OperationRef(name="fit", digest="sha256:" + "cd" * 32)
RECIPE_STEPS = {"r1": 0.25, "r2": 0.5}


class RunSpec(BaseModel):
    """What one run is made of.

    Attributes:
        seed (int): Noise seed; distinct runs differ by it.
        calibration (str | None): The ``calibration`` item; None leaves it out.
        normalisation (str | None): The ``normalisation`` item; None leaves it out.
        recipe (Literal['r1', 'r2']): Regrid to a step of 0.25 eV or 0.5 eV.
        beamtime (str | None): The ``beamtime`` item; None leaves it out.
        sample (str | None): The ``sample`` item; None leaves it out.
        solver (SolverName): The solver of the fit.
        tolerance (float): The convergence tolerance of the fit.
        settings_stored (bool): False stores the result without its fit settings, as a result
            stored before schema 1-0-5.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    calibration: str | None = "cal-a"
    normalisation: str | None = "edge-step"
    recipe: Literal["r1", "r2"] = "r1"
    beamtime: str | None = "bt-1"
    sample: str | None = "s-1"
    solver: SolverName = "trf"
    tolerance: float = 1e-8
    settings_stored: bool = True


def _metadata(spec: RunSpec) -> Metadata:
    """Return the metadata items of a run.

    Args:
        spec (RunSpec): The run.

    Returns:
        Metadata: One item per key the spec sets.
    """
    values = {
        "beamtime": spec.beamtime,
        "calibration": spec.calibration,
        "normalisation": spec.normalisation,
        "sample": spec.sample,
    }
    items = tuple(
        MetaItem(key=key, value=value, source="user")
        for key, value in sorted(values.items())
        if value is not None
    )
    return Metadata.of(items=items)


def _raw(spec: RunSpec) -> RawSignal:
    """Write the raw signal of a run.

    Args:
        spec (RunSpec): The run.

    Returns:
        RawSignal: A Gaussian on a slope with noise of the spec's seed.
    """
    axis = np.linspace(7100.0, 7140.0, 161)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = values + np.random.default_rng(spec.seed).normal(0.0, 0.02, axis.size)
    return RawSignal(
        axis=axis,
        values=values,
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path=f"raw/run-{spec.seed}.dat", sha256="sha256:" + "22" * 32),
        metadata=_metadata(spec),
    )


class AuditProject:
    """A bound project that makes committed, fitted runs on demand."""

    def __init__(self, root: Path) -> None:
        """Create and bind the project.

        Args:
            root (Path): An empty folder.
        """
        root.mkdir(parents=True)
        init_project(root)
        self.session: ProjectSession = open_project(root, policy=PathPolicy.LOCATE)
        self._runs: dict[RunSpec, str] = {}
        self.fits: dict[str, FitResult] = {}

    def add(self, spec: RunSpec) -> str:
        """Make a run, or return the one made from the same spec.

        Args:
            spec (RunSpec): The run.

        Returns:
            str: Content id of its stored fit result.
        """
        if spec in self._runs:
            return self._runs[spec]
        session = self.session
        raw = _raw(spec)
        session.store.put(raw)
        workspace = session.workspace.with_document(raw)
        step = Regrid(
            source=content_hash(raw),
            method="linear",
            target=UniformAxis(start=7105.0, stop=7135.0, step=RECIPE_STEPS[spec.recipe]),
        )
        workspace, output = workspace.run(step)
        session.replace_workspace(workspace)
        prepared = document_of(output)
        assert isinstance(prepared, PreparedSignal)
        assert commit_result(prepared, workspace, session.runs).stored
        settings = TypeAdapter(FitSettings).validate_python(
            {"kind": spec.solver, "convergence_tolerance": spec.tolerance}
        )
        result = fit_spectrum(
            FitRequest(model=MODEL, data=fit_data_from_signal(prepared), settings=settings)
        )
        stored = modelled_result(
            result,
            parents=(content_hash(prepared),),
            operation=OPERATION,
            parent_conditions=(prepared.conditions,),
        )
        if not spec.settings_stored:
            stored = ModelledResult.model_validate({**stored.model_dump(), "fit_settings": None})
        session.store.put(stored)
        self._runs[spec] = content_hash(stored)
        self.fits[self._runs[spec]] = result
        return self._runs[spec]

    def uncommitted(self, seed: int) -> str:
        """Make a fit of a prepared signal that was never committed.

        Args:
            seed (int): Noise seed.

        Returns:
            str: Content id of its stored fit result.
        """
        session = self.session
        raw = _raw(RunSpec(seed=seed))
        session.store.put(raw)
        workspace = session.workspace.with_document(raw)
        step = Regrid(
            source=content_hash(raw),
            method="linear",
            target=UniformAxis(start=7105.0, stop=7135.0, step=0.25),
        )
        workspace, output = workspace.run(step)
        session.replace_workspace(workspace)
        prepared = document_of(output)
        assert isinstance(prepared, PreparedSignal)
        session.store.put(prepared)
        result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(prepared)))
        stored = modelled_result(
            result,
            parents=(content_hash(prepared),),
            operation=OPERATION,
            parent_conditions=(prepared.conditions,),
        )
        session.store.put(stored)
        return content_hash(stored)

    def raw_fit(self, seed: int) -> str:
        """Fit a raw signal directly and store the result.

        Args:
            seed (int): Noise seed.

        Returns:
            str: Content id of its stored fit result.
        """
        raw = _raw(RunSpec(seed=seed))
        self.session.store.put(raw)
        result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(raw)))
        stored = modelled_result(
            result,
            parents=(content_hash(raw),),
            operation=OPERATION,
            parent_conditions=(raw.conditions,),
        )
        self.session.store.put(stored)
        return content_hash(stored)
