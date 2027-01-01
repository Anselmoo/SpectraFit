"""A long-running step no registry holds, and the process of its runs.

``python -m tests.mcp_long_step <folder>`` registers the step in that process only and then runs the
request in the folder with the worker of the server, so a test plants a step of any behaviour
without a real batch. The step tells about itself through files in a folder of the test.
"""

import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel

from spectrafit.mcp._run_worker import main
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step

STARTED: Final = "started"
"""The file the step makes when it begins."""
GO_ON: Final = "go-on"
"""The file the step waits for before it answers."""
TICKS: Final = "ticks"
"""The file a process that the step started writes to, again and again."""

_TICKER: Final = """
import sys, time
while True:
    with open(sys.argv[1], "a") as file:
        file.write(".")
    time.sleep(0.02)
"""


class LongOut(BaseModel):
    """What the planted step returns.

    Attributes:
        values (tuple[int, ...]): As many numbers as asked for.
    """

    values: tuple[int, ...]


class LongStep(Step):
    """Start a helper process, wait for a file and count.

    Attributes:
        folder (Path): The folder of the test.
        count (int): How many numbers to return.
        ending (Literal['answer', 'break', 'exit']): Answer, raise an error no client may read, or
            end the process without a word.
    """

    unit: ClassVar[Unit] = "fit"
    kind: ClassVar[str] = "planted_batch"
    summary: ClassVar[str] = "Count for a long time."
    output_model: ClassVar[type[BaseModel]] = LongOut
    effect: ClassVar[Effect] = "operation"
    long_running: ClassVar[bool] = True

    folder: Path
    count: int = 3
    ending: Literal["answer", "break", "exit"] = "answer"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> LongOut:
        ticks = str(self.folder / TICKS)
        helper = subprocess.Popen([sys.executable, "-I", "-c", _TICKER, ticks])  # noqa: S603  # our own interpreter
        try:
            (self.folder / STARTED).touch()
            while not (self.folder / GO_ON).exists():
                time.sleep(0.02)
        finally:
            helper.kill()
            helper.wait()
        if self.ending == "break":
            message = f"a secret of {self.folder}"
            raise RuntimeError(message)
        if self.ending == "exit":
            sys.exit(7)
        return LongOut(values=tuple(range(self.count)))


class OtherLongStep(LongStep):
    """A second one, a view: a server with both still has one pair of run tools."""

    kind: ClassVar[str] = "planted_design"
    effect: ClassVar[Effect] = "view"


if __name__ == "__main__":
    register_step(LongStep)
    register_step(OtherLongStep)
    main(Path(sys.argv[1]))
