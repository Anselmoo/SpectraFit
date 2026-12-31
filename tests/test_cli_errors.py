"""An own error class without a row in the exit-code table is found.

The sweep of `tests/test_cli_exit_codes.py` walks every subclass of `SpectraFitError`; here a
subclass is planted in a fresh interpreter, so it stays out of this process, and the same sweep
must fail on it.
"""

import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

pytestmark = []

ROOT: Final = Path(__file__).resolve().parent.parent
SWEEP: Final = """
import sys
from tests.test_cli_exit_codes import test_every_own_error_class_has_exactly_one_entry as sweep
from spectrafit.errors import SpectraFitError

if sys.argv[1] == "planted":
    class Planted(SpectraFitError):
        pass
    Planted.__module__ = "spectrafit.planted"
try:
    sweep()
except AssertionError:
    sys.exit(3)
"""


@pytest.mark.parametrize(("case", "code"), [("clean", 0), ("planted", 3)])
def test_the_sweep_fails_on_an_unmapped_error_class(case: str, code: int) -> None:
    run = subprocess.run(  # noqa: S603  this interpreter, fixed arguments
        [sys.executable, "-c", SWEEP, case],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == code, run.stderr
