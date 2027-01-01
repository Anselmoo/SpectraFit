"""SubtractBackground: the contract slot of the static background subtraction.

Fitting the background together with the peaks is the default, and a subtraction done in another
program is declared on the data. This version does not subtract: the step parses, validates and
hashes like any other, and running it raises `NotYetAvailableError` for every method, ``linear``
and ``polynomial`` included, before anything is read. It is a member of the closed PrepStep union
but is not registered, so no door offers a tool that always fails.

The slot fixes the method, the background windows and the polynomial degree. It names four
methods. The others, which all need the generic baseline operators of the engine, and the parameters
of every method that runs on an engine operator are not part of this version.
"""

from typing import ClassVar, Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import NotYetAvailableError
from spectrafit.prep.base import PrepPreview
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, FetchDocument, Step, Unit

SUBTRACTION_PLAN: Final = "a later release"
"""Where the subtraction is planned."""

SUBTRACTION_ISSUE: Final = "static background subtraction"
"""What the plan covers, in words."""

type BackgroundMethod = Literal["linear", "polynomial", "shirley", "tougaard"]
"""The methods the slot names, spelled as in the closed list of a declared subtraction."""

WINDOWED_METHODS: Final[frozenset[BackgroundMethod]] = frozenset({"linear", "polynomial"})
"""The methods that fit a curve to the points of user-given background windows."""


class BackgroundWindow(BaseModel):
    """An x range without peaks, ends included.

    Attributes:
        lo (float): Lower x end, finite.
        hi (float): Upper x end, finite and above ``lo``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lo: float = Field(allow_inf_nan=False)
    hi: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require a window of positive width.

        Returns:
            Self: The unchanged window.

        Raises:
            ValueError: If ``hi`` is not above ``lo``.
        """
        if not self.lo < self.hi:
            message = "a background window needs lo < hi"
            raise ValueError(message)
        return self


class SubtractBackground(Step):
    """Subtract a background estimated from the data before the fit (contract only in 2.0).

    Not registered: no door offers it until the methods are implemented.

    Attributes:
        step (Literal['subtract_background']): Discriminator of the PrepStep union.
        source (ContentHash): Content id of the stored input signal.
        method (BackgroundMethod): The subtraction method, from a closed list.
        windows (tuple[BackgroundWindow, ...]): The x ranges the background is fitted on, as
            their union; at least one for ``linear`` and ``polynomial``, none for the others.
        degree (int | None): Degree of the polynomial, 0 to 3; given exactly for ``polynomial``.
    """

    unit: ClassVar[Unit] = "prepare"
    kind = "subtract_background"
    summary = "Subtract a background estimated from a stored signal before the fit."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["subtract_background"] = "subtract_background"
    source: ContentHash
    method: BackgroundMethod
    windows: tuple[BackgroundWindow, ...] = ()
    degree: int | None = Field(default=None, ge=0, le=3)

    @model_validator(mode="after")
    def _parameters_fit_the_method(self) -> Self:
        """Require exactly the parameters the method takes.

        Returns:
            Self: The unchanged step.

        Raises:
            ValueError: If windows are missing for a method that fits on them or given for
                another one, or a degree is missing for ``polynomial`` or given for another one.
        """
        if (self.method in WINDOWED_METHODS) != bool(self.windows):
            message = "linear and polynomial need background windows; no other method takes them"
            raise ValueError(message)
        if (self.method == "polynomial") != (self.degree is not None):
            message = "polynomial needs a degree; no other method takes one"
            raise ValueError(message)
        return self

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        """Refuse to run: no method is available in 2.0.

        Args:
            fetch (FetchDocument | None): Unused: nothing is read.
            door (Door): Unused: nothing is recorded.

        Raises:
            NotYetAvailableError: Always, naming the step, its plan and what it covers.
        """
        raise NotYetAvailableError(self.kind, SUBTRACTION_PLAN, SUBTRACTION_ISSUE)
