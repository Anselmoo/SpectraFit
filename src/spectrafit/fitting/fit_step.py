"""The fit door: `sf.fit`, ``sf fit fit`` and the MCP fit tools.

One thin `operation` Step: its `run` reads a stored signal and fits it with one call of
`fit_signal`, and returns the fit with its storable `ModelledResult` and that result's content id;
the result carries the signal's measurement conditions. Its commit appends
one Operation that records the fit and stores nothing. Storing is `sf.commit` (``sf
project commit --target <result_id>``), which replays the fit in a fresh process and
stores the result only if the bytes match; across CLI commands it rebuilds the result by
re-running this recorded fit. The stored ``result_id`` is the ``--target`` of ``sf report
close-report``.

With ``profile`` the step also follows the profile likelihood of the named parameters and stores
that result beside the T0 one. The profile belongs to the assess unit, which sits above
this one, so it is a `Profiler` that unit registers here (`register_profiler`), and the step
imports the unit by its registered package name when a profile is asked for and not before.
"""

import importlib
from collections.abc import Callable
from typing import ClassVar, Final, override

from pydantic import BaseModel, Field, field_validator

from spectrafit.fitting.run import fit_signal, modelled_result
from spectrafit.fitting.start_check import with_start_check
from spectrafit.fitting.types import FitResult, FitSettings, TrfSettings
from spectrafit.model.components import FitModel
from spectrafit.prep.base import SignalDocument, read_signal
from spectrafit.project.hashing import ContentHash, SourceRef, content_hash, plan_hash
from spectrafit.project.seed_only import SeedOnlyInputError, seed_only_origin
from spectrafit.project.tiers import ModelledResult, OperationRef
from spectrafit.project.uncertainty import UncertaintyResult
from spectrafit.steps import (
    UNIT_PACKAGE,
    Door,
    Effect,
    FetchDocument,
    Step,
    Unit,
    register_step,
)

type Profiler = Callable[[FitResult, tuple[str, ...]], UncertaintyResult]
"""Profiles the named parameters of a fit and returns a ``t1_profile_likelihood`` result."""

_PROFILERS: Final[list[Profiler]] = []
"""The registered profiler; empty until the assess unit is imported."""


def register_profiler(profiler: Profiler) -> Profiler:
    """Name the function that computes the profile intervals of a fit.

    Args:
        profiler (Profiler): The function; it takes the place of the one before.

    Returns:
        Profiler: The same function.
    """
    _PROFILERS[:] = [profiler]
    return profiler


def _profiler() -> Profiler:
    """Give the registered profiler, importing the assess unit that registers it.

    Returns:
        Profiler: The function.
    """
    if not _PROFILERS:
        importlib.import_module(f"spectrafit.{UNIT_PACKAGE['assess']}")
    return _PROFILERS[0]


def _no_names(names: tuple[str, ...]) -> bool:
    return not names


def with_profile(stored: ModelledResult, fit: FitResult, names: tuple[str, ...]) -> ModelledResult:
    """Profile parameters of a fit and store the profile beside its T0 result.

    Args:
        stored (ModelledResult): The storable result of the fit, with its T0 uncertainty.
        fit (FitResult): The fit.
        names (tuple[str, ...]): Qualified names of the free parameters to profile.

    Returns:
        ModelledResult: The validated result, the profile last in ``uncertainty``.
    """
    profile = _profiler()(fit, names)
    fields = dict(stored) | {"uncertainty": (*stored.uncertainty, profile)}
    return ModelledResult.model_validate(fields)


def _unseeded(run: ContentHash | None) -> bool:
    return run is None


def read_fit_input(step: Step, source: str, fetch: FetchDocument | None) -> SignalDocument:
    """Read the signal a fit is given and refuse one that is seed-only.

    This is the one place a fit reads its input, so every door (library, notebook, CLI, MCP,
    a replayed recipe) meets the same refusal, also for an id typed as a plain string.

    Args:
        step (Step): The fit step; named in messages.
        source (str): The content id of the input.
        fetch (FetchDocument | None): Reads ``source`` and its lineage; None when no project
            is open.

    Returns:
        SignalDocument: The stored signal.

    Raises:
        SeedOnlyInputError: The signal, or one it was derived from, was made by a step with
            the intent `seed_only`.
    """  # read_signal raises NoDocumentSourceError and PrepInputError
    signal = read_signal(step, source, fetch)
    if fetch is not None:
        origin = seed_only_origin(signal, fetch)
        if origin is not None:
            problem = f"{source} was made by {origin}, which prepares signals for seeding only"
            raise SeedOnlyInputError(
                problem, "fit a signal prepared by steps whose intent is fit_input"
            )
    return signal


@register_step
class Fit(Step):
    """Fit a stored signal with a model and return the fit with its checks and stored form.

    Attributes:
        unit (ClassVar[Unit]): Fit.
        kind (ClassVar[str]): ``fit``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `FitResult`.
        effect (ClassVar[Effect]): `operation`: a commit appends one Operation that records
            the fit; `sf.commit` stores the result.
        repeats_starts (ClassVar[bool]): True: a door repeats the fit it shows from other start
            values (`spectrafit.fitting.start_check`). `run` never does, so a replay does not.
        source (SourceRef): Content id of the stored signal, or its label in the bound project;
            the runner replaces a label by the content id before the fit runs. Its masked
            points are left out.
        model (FitModel): The model with its start values and bounds.
        settings (FitSettings): Solver settings; the defaults if not given.
        seeded_from (ContentHash | None): The run the start values in ``model`` were taken from.
            It is recorded, never read: start values are no evidence, so the run is no parent
            of this fit, and a later change of it marks this fit ``seed-drifted``, not stale.
        profile (tuple[str, ...]): Qualified names of the free parameters whose profile-likelihood
            interval is wanted, such as ``p1.center``, kept sorted and once each; none by default.
            Each costs about 10 to 14 refits. The intervals are in ``result.uncertainty``.
    """

    unit: ClassVar[Unit] = "fit"
    kind: ClassVar[str] = "fit"
    summary: ClassVar[str] = (
        "Fit a stored signal (its content id) with a model and return the parameters with their "
        "units, uncertainty and checks. Committing records the fit; sf.commit with its result_id "
        "stores the result. "
        "Report the errors in `sigmas` and `derived`; an `engine_sigma` inside `outcome` is the "
        "raw one of the engine."
    )
    output_model: ClassVar[type[BaseModel]] = FitResult
    effect: ClassVar[Effect] = "operation"
    repeats_starts: ClassVar[bool] = True

    source: SourceRef
    model: FitModel
    settings: FitSettings = TrfSettings()
    # left out of the record when unset, so a fit without it keeps its operation digest
    seeded_from: ContentHash | None = Field(default=None, exclude_if=_unseeded)
    # left out when empty, for the same reason
    profile: tuple[str, ...] = Field(default=(), exclude_if=_no_names)

    @field_validator("profile")
    @classmethod
    def _one_order(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        """Sort the names and keep each once, so one request has one digest.

        Args:
            names (tuple[str, ...]): The names as given.

        Returns:
            tuple[str, ...]: The names, ascending and unique.
        """
        return tuple(sorted(set(names)))

    @override
    def repeated[O: BaseModel](self, output: O) -> O:
        """Repeat the fit from other start values (`with_start_check`).

        Args:
            output (O): The fit.

        Returns:
            O: The same fit with the outcome beside it.
        """
        return with_start_check(output)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FitResult:
        signal = read_fit_input(self, self.source, fetch)
        fit = fit_signal(signal, self.model, self.settings)
        operation = OperationRef(name=self.kind, digest=plan_hash(self))
        stored = modelled_result(
            fit,
            parents=(self.source,),
            operation=operation,
            parent_conditions=(signal.conditions,),
        )
        if self.profile:
            stored = with_profile(stored, fit, self.profile)
        return fit.model_copy(update={"result": stored, "result_id": content_hash(stored)})
