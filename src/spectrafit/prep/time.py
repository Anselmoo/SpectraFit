"""Time-axis steps for time-resolved data: ShiftT0 and the contract slot ChirpCorrect.

`ShiftT0` is a pure axis shift. `ChirpCorrect` is a contract slot: it
parses, validates and hashes like any step, its input check refuses a signal that is not
2-D before anything runs, and applying it raises `NotYetAvailableError`. It is a member of
the closed PrepStep union but is not registered, so no door offers a tool that always fails.
"""

import math
from functools import partial
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator

from spectrafit.errors import NotYetAvailableError
from spectrafit.prep.base import (
    PrepInputError,
    PrepPreview,
    SignalDocument,
    prepared_signal,
    preview,
)
from spectrafit.project.hashing import ContentHash
from spectrafit.project.tiers import PreparedSignal
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step

TIME_UNIT: Final = "ps"
"""Unit of the time axis these steps shift."""

CHIRP_PLAN: Final = "a later release"
"""Where chirp correction is planned."""

CHIRP_ISSUE: Final = "chirp correction of time-resolved maps"
"""What the plan covers, in words."""


@register_step
class ShiftT0(Step):
    """Move time zero: every time point becomes ``t + shift_ps``; values stay bit for bit.

    Attributes:
        step (Literal['shift_t0']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        shift_ps (float): Shift in ps, finite.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "shift_t0"
    summary = (
        "Shift the time axis (ps) of a stored signal by a constant, t -> t + shift_ps; "
        "the values are not changed."
    )
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["shift_t0"] = "shift_t0"
    source: ContentHash
    shift_ps: float = Field(allow_inf_nan=False)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        """Preview the shifted signal; delegates to `preview` and `shift_t0`.

        Args:
            fetch (FetchDocument | None): Reads `source`.
            door (Door): Unused: the output records no door.

        Returns:
            PrepPreview: The shifted signal and the id it would be stored under.
        """
        return preview(self, self.source, fetch, partial(shift_t0, self))


def shift_t0(step: ShiftT0, signal: SignalDocument) -> PreparedSignal:
    """Add ``step.shift_ps`` to every time point of a signal in ps.

    Args:
        step (ShiftT0): The step.
        signal (SignalDocument): The input signal; its content id must be ``step.source``.

    Returns:
        PreparedSignal: The shifted axis and the unchanged values.

    Raises:
        PrepInputError: The axis is not time in ps, or the signal is not ``step.source``.
    """  # the lineage error is raised by prepared_signal
    if signal.axis_unit != TIME_UNIT:
        unit = signal.axis_unit
        problem = f"shift_t0 shifts a time axis in {TIME_UNIT}; this axis is in {unit!r}"
        raise PrepInputError(problem, f"pass a signal whose axis is time in {TIME_UNIT}")
    return prepared_signal(
        step,
        step.source,
        signal,
        signal.axis + step.shift_ps,
        signal.values,
        sigma=signal.sigma,
    )


class ChirpModel(BaseModel):
    """Time zero as a polynomial in wavelength, ``t0(lambda) = sum_k c_k (lambda - lambda0)^k``.

    Attributes:
        kind (Literal['polynomial']): The model family; a tabulated family may follow.
        reference_nm (PositiveFloat): lambda0 of the expansion, in nm, finite.
        coefficients_ps (tuple[float, ...]): c_0 to c_5 in ps/nm^k, 1 to 6 finite entries;
            c_0 is the global shift of time zero.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["polynomial"] = "polynomial"
    reference_nm: PositiveFloat = Field(allow_inf_nan=False)
    coefficients_ps: tuple[float, ...] = Field(min_length=1, max_length=6)

    @field_validator("coefficients_ps")
    @classmethod
    def _finite(cls, coefficients: tuple[float, ...]) -> tuple[float, ...]:
        """Refuse NaN and infinite coefficients.

        Args:
            coefficients (tuple[float, ...]): The coefficients as given.

        Returns:
            tuple[float, ...]: The same coefficients.

        Raises:
            ValueError: A coefficient is not finite.
        """
        if not all(math.isfinite(c) for c in coefficients):
            message = "every chirp coefficient must be finite"
            raise ValueError(message)
        return coefficients


class ChirpCorrect(Step):
    """Correct the wavelength-dependent time zero of a 2-D transient map (contract only).

    Not registered: no door offers it, since this version does not implement it.

    Attributes:
        step (Literal['chirp_correct']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input map.
        time_dim (str): Name of the time dimension.
        wavelength_dim (str): Name of the wavelength dimension.
        model (ChirpModel): The chirp t0(lambda).
        resample (Literal['linear', 'none']): Resample onto a common time grid, or shift
            every row's axis and stay ragged.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "chirp_correct"
    summary = "Correct the wavelength-dependent time zero (chirp) of a 2-D transient map."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["chirp_correct"] = "chirp_correct"
    source: ContentHash
    time_dim: str = Field(default="time", min_length=1)
    wavelength_dim: str = Field(default="wavelength", min_length=1)
    model: ChirpModel
    resample: Literal["linear", "none"] = "linear"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        """Preview the corrected map; delegates to `preview` and `checked_chirp_correct`.

        Args:
            fetch (FetchDocument | None): Reads `source`.
            door (Door): Unused: the output records no door.

        Returns:
            PrepPreview: Never returned in 2.0; the input check refuses every 1-D signal.
        """
        return preview(self, self.source, fetch, partial(checked_chirp_correct, self))


def check_chirp_input(step: ChirpCorrect, signal: SignalDocument) -> None:
    """Refuse every signal that is not a 2-D map with both dimensions, before anything runs.

    Stored signals are 1-D in 2.0, so this refuses all of them.

    Args:
        step (ChirpCorrect): The step.
        signal (SignalDocument): The input signal.

    Raises:
        PrepInputError: The signal is 1-D.
    """
    del signal  # every stored signal is 1-D in 2.0
    problem = (
        f"chirp_correct needs a 2-D map with dimensions {step.time_dim!r} and "
        f"{step.wavelength_dim!r}; this signal is 1-D"
    )
    raise PrepInputError(problem, "apply it to a 2-D transient-absorption map")


def chirp_correct(step: ChirpCorrect, signal: SignalDocument) -> PreparedSignal:
    """The chirp-correction numerics, not part of this version.

    Args:
        step (ChirpCorrect): The step.
        signal (SignalDocument): The input map.

    Raises:
        NotYetAvailableError: Always, naming the feature, its plan and what it covers.
    """
    del signal  # no numerics in 2.0
    raise NotYetAvailableError(step.kind, CHIRP_PLAN, CHIRP_ISSUE)


def checked_chirp_correct(step: ChirpCorrect, signal: SignalDocument) -> PreparedSignal:
    """Check the input first, then run `chirp_correct`; what `ChirpCorrect.run` applies.

    Args:
        step (ChirpCorrect): The step.
        signal (SignalDocument): The input signal.

    Returns:
        PreparedSignal: Never in 2.0.

    Raises:
        PrepInputError: The signal is not a 2-D map (every signal in 2.0).
        NotYetAvailableError: For a 2-D map.
    """  # noqa: DOC502  # raised by check_chirp_input and chirp_correct
    check_chirp_input(step, signal)
    return chirp_correct(step, signal)
