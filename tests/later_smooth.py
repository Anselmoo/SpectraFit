"""The smooth step as a later version could have it: with two fields that projects did not store.

`LaterSmooth` leaves the defaults of its new fields out of the record, `PlainSmooth` has plain
optional fields. `install` puts such a class in the place of `Smooth`, so a test can read a project
of today with the step of tomorrow. Run as a script with the name of a class, this file is
`spectrafit.project._replay` of that version, since a commit replays in a fresh process that knows
nothing of the test's own.
"""

import sys
from pathlib import Path
from typing import Final, Literal, override

import pytest
from pydantic import Field

from spectrafit.prep.base import ReportedPreview
from spectrafit.prep.smooth import MovingAverage, Smooth, SmoothReport
from spectrafit.project.replay import main
from spectrafit.steps import _REGISTRY, Door, FetchDocument, Step, registered_steps

SCRIPT: Final = Path(__file__)
"""This file, for a test that starts it as the replay process."""

type MaskPolicy = Literal["raise", "per_segment"]
"""The type of `Smooth.mask_policy`."""

type Edge = Literal["keep", "drop"]
"""What the invented option says; no value changes the calculation."""


def keeps(edge: Edge) -> bool:
    """Tell whether the option says no more than a record without it.

    Args:
        edge (Edge): The option.

    Returns:
        bool: True for ``keep``.
    """
    return edge == "keep"


class LaterAverage(MovingAverage):
    """A moving average that gained an option.

    Attributes:
        edge (Edge): The option; ``keep`` is what the step always did.
    """

    edge: Edge = Field(default="keep", exclude_if=keeps)


class LaterSmooth(Smooth):
    """The step with one new option of its own and one in its method.

    Attributes:
        method (LaterAverage): The method.
        edge (Edge): The option; ``keep`` is what the step always did.
    """

    method: LaterAverage
    edge: Edge = Field(default="keep", exclude_if=keeps)


class PlainAverage(MovingAverage):
    """A moving average that gained a plain option.

    Attributes:
        edge (Edge): The option; ``keep`` is what the step always did.
    """

    edge: Edge = "keep"


class PlainSmooth(Smooth):
    """The step with one new plain option of its own and one in its method.

    Attributes:
        method (PlainAverage): The method.
        edge (Edge): The option; ``keep`` is what the step always did.
    """

    method: PlainAverage
    edge: Edge = "keep"


class DoublingSmooth(Smooth):
    """The step whose new option got a default that changes the calculation, against the rules.

    Attributes:
        edge (Edge): The option; ``drop`` doubles the values.
    """

    edge: Edge = "drop"

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[SmoothReport]:
        """Smooth, then double the values if the option says ``drop``.

        Args:
            fetch (FetchDocument | None): Reads the signal.
            door (Door): Passed on.

        Returns:
            ReportedPreview[SmoothReport]: The signal and its report.
        """
        made = super().run(fetch, door=door)
        if self.edge == "keep":
            return made
        doubled = [2.0 * value for value in made.signal.values]
        return made.model_copy(
            update={"signal": made.signal.model_copy(update={"values": doubled})}
        )


def install(patch: pytest.MonkeyPatch, step: type[Step]) -> None:
    """Register a class as the step of its kind.

    Args:
        patch (pytest.MonkeyPatch): Takes it back.
        step (type[Step]): The class.
    """
    registered_steps()
    patch.setitem(_REGISTRY, step.kind, step)


LATER: Final = (LaterSmooth, PlainSmooth, DoublingSmooth)
"""The versions the script can be."""


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as context:
        install(context, {c.__name__: c for c in LATER}[sys.argv[1]])
        code, out, err = main(sys.stdin.buffer.read())
    sys.stdout.write(out)
    sys.stderr.write(err)
    sys.exit(code)
