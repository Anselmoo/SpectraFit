"""Seeding as typed steps: propose start values (view only) and apply the patches.

`SeedPeaks` reads a stored signal, leaves the masked points out and proposes spec patches; it
writes nothing and has no commit tool. `ApplyPatch` applies patches to a template and returns the
patched model; committing it logs one operation. The doors generate their entry points from these
models and hold no logic of their own.
"""

from typing import ClassVar, override

from pydantic import BaseModel

from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.fitting.seed import (
    PeakFinding,
    PeakKind,
    SeedProposal,
    SpecPatch,
    apply_patches,
    propose,
    unmasked_xy,
)
from spectrafit.model.components import FitModel
from spectrafit.prep.base import read_signal
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step


@register_step
class SeedPeaks(Step):
    """Propose start values for the peaks of a stored signal, as spec patches.

    Attributes:
        unit (ClassVar[Unit]): Fit.
        kind (ClassVar[str]): ``seed_peaks``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `SeedProposal`.
        effect (ClassVar[Effect]): `view`: nothing is written and nothing is committed.
        source (ContentHash): Content id of the stored signal; its masked points are left out.
        template (FitModel | None): The model to seed; None proposes new peak components.
        peak_kind (PeakKind): The line shape of new peaks, used without a template.
        finding (PeakFinding | None): How to find the peaks; None means the defaults.
    """

    unit: ClassVar[Unit] = "fit"
    kind: ClassVar[str] = "seed_peaks"
    summary: ClassVar[str] = (
        "Propose start values for the peaks of a stored signal as spec patches: set the start "
        "values of a template's peaks, or add peak components. Writes nothing; apply the patches "
        "with fit_apply_patch (command line: sf fit apply-patch)."
    )
    output_model: ClassVar[type[BaseModel]] = SeedProposal
    effect: ClassVar[Effect] = "view"

    source: ContentHash
    template: FitModel | None = None
    peak_kind: PeakKind = "gaussian"
    finding: PeakFinding | None = None

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> SeedProposal:
        # the signal's masked points stay out of the search, so a peak index counts the points kept
        data = fit_data_from_signal(read_signal(self, self.source, fetch))
        x, y = unmasked_xy(data)
        return propose(x, y, template=self.template, peak_kind=self.peak_kind, finding=self.finding)


@register_step
class ApplyPatch(Step):
    """Apply spec patches to a template and return the patched model.

    Attributes:
        unit (ClassVar[Unit]): Fit.
        kind (ClassVar[str]): ``apply_patch``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `FitModel`.
        template (FitModel | None): The model to edit; None starts from no components.
        patches (tuple[SpecPatch, ...]): The patches, applied in order.
    """

    unit: ClassVar[Unit] = "fit"
    kind: ClassVar[str] = "apply_patch"
    summary: ClassVar[str] = (
        "Apply spec patches (new start values, added peaks) to a model and return the patched "
        "model. A patch changes a start value only, never a bound or the vary flag. The patches "
        "are the list under 'patches' in the output of the seeding step, not the whole output."
    )
    output_model: ClassVar[type[BaseModel]] = FitModel

    template: FitModel | None = None
    patches: tuple[SpecPatch, ...]

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FitModel:
        return apply_patches(self.template, self.patches)
