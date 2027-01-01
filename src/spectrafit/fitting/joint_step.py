"""The joint fit door: `sf.joint`, ``sf fit joint`` and the MCP tools.

One thin `operation` Step beside `spectrafit.fitting.fit_step.Fit`: its `run` reads the stored
signals, fits them with one call of `fit_joint` and returns the fit with its storable
`ModelledResult`. Its commit records the fit; ``sf.commit`` with the ``result_id`` replays and
stores the result.

The step's record holds the content ids in ascending order, so the order in which the signals are
named changes neither the record nor the result. A step started from a selection holds its filter
beside the ids it resolved to; a replay reads the ids and never evaluates the filter again.
"""

from typing import ClassVar, Self, override

from pydantic import BaseModel, model_validator

from spectrafit.fitting.fit_step import read_fit_input
from spectrafit.fitting.joint import fit_joint, stored_joint
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.fitting.types import (
    JOINT_NOISE_DEFAULT,
    ConditionTie,
    FitSettings,
    JointFitResult,
    JointInput,
    JointNoise,
    JointRequest,
    TrfSettings,
)
from spectrafit.model.components import FitModel
from spectrafit.project.hashing import ContentHash, content_hash, plan_hash
from spectrafit.project.selection import Selection
from spectrafit.project.tiers import OperationRef
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step


@register_step
class Joint(Step):
    """Fit several stored signals together with one model.

    Attributes:
        unit (ClassVar[Unit]): Fit.
        kind (ClassVar[str]): ``joint``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `JointFitResult`.
        effect (ClassVar[Effect]): `operation`: a commit appends one Operation that records
            the fit; `sf.commit` stores the result.
        sources (tuple[ContentHash, ...]): Content ids of the stored signals, kept ascending;
            left out, they are those of ``selection``.
        model (FitModel): The model of every signal, with its start values and bounds.
        shared (tuple[str, ...]): The parameters with one value for all signals, such as the
            position and the width of a peak; every other one belongs to its signal alone.
        condition_ties (tuple[ConditionTie, ...]): The parameters that follow a measurement
            condition of their signal, such as its incident energy.
        noise_model (JointNoise): How the noise is estimated where no signal has a sigma: one
            scale for each (``scale_per_spectrum``, the default), or one for all
            (``common_scale``). The record of a step always holds the one it used.
        settings (FitSettings): Solver settings; the defaults if not given.
        selection (Selection | None): The filter the signals were chosen by, with the ids it
            resolved to.
    """

    unit: ClassVar[Unit] = "fit"
    kind: ClassVar[str] = "joint"
    summary: ClassVar[str] = (
        "Fit several stored signals (their content ids, or a selection) together with one model. "
        "A parameter is shared by all, follows a measurement condition or belongs to one signal. "
        "Committing records the fit; sf.commit with its result_id stores the result. "
        "Report the errors in `sigmas` and `derived`; an `engine_sigma` inside `outcome` is the "
        "raw one of the engine."
    )
    output_model: ClassVar[type[BaseModel]] = JointFitResult
    effect: ClassVar[Effect] = "operation"

    sources: tuple[ContentHash, ...] = ()
    model: FitModel
    shared: tuple[str, ...] = ()
    condition_ties: tuple[ConditionTie, ...] = ()
    noise_model: JointNoise = JOINT_NOISE_DEFAULT
    settings: FitSettings = TrfSettings()
    selection: Selection | None = None

    @model_validator(mode="after")
    def _in_one_order(self) -> Self:
        """Take the ids of a selection, and sort the ids and the names.

        Returns:
            Self: The step in its one order, so its digest does not depend on the given one.

        Raises:
            ValueError: If there is no signal, one is named twice, or the selection resolved to
                other signals than those named.
        """
        chosen = () if self.selection is None else self.selection.content_ids
        sources = tuple(sorted(self.sources or chosen))
        if not sources:
            message = "a joint fit needs the content ids of its signals, or a selection"
            raise ValueError(message)
        if len(set(sources)) != len(sources):
            message = "a joint fit takes each signal once"
            raise ValueError(message)
        if chosen and sources != chosen:
            message = "sources are not the content ids the selection resolved to; leave them out"
            raise ValueError(message)
        ties = tuple(sorted(self.condition_ties, key=lambda tie: tie.parameter))
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "shared", tuple(sorted(self.shared)))
        object.__setattr__(self, "condition_ties", ties)
        return self

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> JointFitResult:
        signals = [(source, read_fit_input(self, source, fetch)) for source in self.sources]
        fit = fit_joint(
            JointRequest(
                spectra=tuple(
                    JointInput(
                        signal=source,
                        data=fit_data_from_signal(signal),
                        conditions=signal.conditions,
                    )
                    for source, signal in signals
                ),
                model=self.model,
                shared=self.shared,
                condition_ties=self.condition_ties,
                noise_model=self.noise_model,
                settings=self.settings,
            )
        )
        stored = stored_joint(fit, OperationRef(name=self.kind, digest=plan_hash(self)))
        return fit.model_copy(
            update={
                "selection": self.selection,
                "result": stored,
                "result_id": content_hash(stored),
            }
        )
