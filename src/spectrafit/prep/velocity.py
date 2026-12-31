"""Correct a recorded velocity axis with a calibration on alpha-iron.

A spectrometer with a linear velocity error records the velocity ``v`` as ``gain v + offset``.
`spectrafit.modules.mossbauer_sites.fit_alpha_iron` fits a spectrum of alpha-iron and gives both
numbers with their uncertainty as a `VelocityCalibration`; this step applies it to the axis of a
sample spectrum. It corrects an axis once: a spectrum that was calibrated before, directly or
with other steps after it, is refused. The step names both spectra, so the prepared signal has the
iron spectrum and the sample as parents, and the report repeats gain and offset with their sigmas.
Values, sigma and mask stay as they are.
"""

from typing import ClassVar, Literal, override

from pydantic import BaseModel

from spectrafit.model.mossbauer import VELOCITY_UNIT, VelocityCalibration
from spectrafit.prep.base import PrepInputError, ReportedPreview, prepared_signal, read_signal
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.source import went_through
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step


@register_step
class CalibrateVelocity(Step):
    """Turn the recorded velocities of a Moessbauer spectrum into true ones.

    Attributes:
        step (Literal['calibrate_velocity']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the spectrum to correct; its axis is in mm/s.
        reference (ContentHash): Content id of the alpha-iron spectrum the calibration comes
            from; another signal than ``source``, and the one the calibration names.
        calibration (VelocityCalibration): Gain and offset with their uncertainty.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "calibrate_velocity"
    summary = "Correct the velocity axis (mm/s) of a Moessbauer spectrum, calibrated on alpha-iron."
    output_model: ClassVar[type[BaseModel]] = ReportedPreview[VelocityCalibration]

    step: Literal["calibrate_velocity"] = "calibrate_velocity"
    source: ContentHash
    reference: ContentHash
    calibration: VelocityCalibration

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[VelocityCalibration]:
        # corrects the axis; the reference is read, so the lineage names a signal that exists
        signal, iron = (read_signal(self, name, fetch) for name in (self.source, self.reference))
        if self.source == self.reference or {signal.axis_unit, iron.axis_unit} != {VELOCITY_UNIT}:
            problem = "calibrate_velocity needs a sample and another, alpha-iron spectrum in mm/s"
            raise PrepInputError(problem, "name two spectra whose axis unit is mm/s")
        if self.calibration.reference != self.reference:
            problem = f"the calibration was measured on {self.calibration.reference}"
            raise PrepInputError(problem, "name that spectrum as reference, or calibrate on this")
        if fetch is not None and went_through(signal, self.kind, fetch):
            problem = "the velocity axis of this spectrum is calibrated already"
            raise PrepInputError(problem, "name the spectrum as it was recorded as the source")
        axis = self.calibration.true_velocity(signal.axis)
        made = prepared_signal(self, self.source, signal, axis, signal.values, sigma=signal.sigma)
        made = made.model_copy(update={"parents": (self.source, self.reference)})
        return ReportedPreview(content_id=content_hash(made), signal=made, report=self.calibration)
