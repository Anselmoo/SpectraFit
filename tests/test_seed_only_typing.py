"""A seed-only signal is no fit input for the type checker; a fit-input one is.

`sf.fit` takes its source as a `ContentHash`, a string; the id of a signal a `seed_only` step
made is a `SeedOnlyId`, which is not a string. `ty check` on the checked-in negative file
`tests/typecheck/seed_only_to_fit.py` exits non-zero with the diagnostic on the ``sf.fit`` line;
its positive twin, the same call with a `ContentHash`, exits 0. The runtime refusal, for an id
that arrives as a plain string, is in `tests/test_seed_only_doors.py`.
"""

import subprocess
import sys
from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).resolve().parent.parent
BIN: Final = Path(sys.executable).parent
NEGATIVE: Final = Path("tests/typecheck/seed_only_to_fit.py")
POSITIVE: Final = Path("tests/typecheck/fit_input_to_fit.py")
CALL: Final = "sf.fit(source=seed_only, model=model)"


def _ty(path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``ty check`` on one file of the repository, with this environment's interpreter.

    Args:
        path (Path): The file, relative to the repository root.

    Returns:
        subprocess.CompletedProcess[str]: The finished process with captured output.
    """
    return subprocess.run(  # noqa: S603  # fixed argv: this venv's ty on a checked-in file
        [str(BIN / "ty"), "check", "--python", sys.executable, str(path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_seed_only_signal_passed_to_fit_fails_the_type_check_on_that_line() -> None:
    done = _ty(NEGATIVE)
    line = next(
        number
        for number, text in enumerate((REPO / NEGATIVE).read_text().splitlines(), start=1)
        if text.strip() == CALL
    )
    assert done.returncode != 0, done.stdout
    assert "invalid-argument-type" in done.stdout, done.stdout
    assert f"{NEGATIVE.as_posix()}:{line}:" in done.stdout, done.stdout


def test_a_fit_input_signal_passed_to_fit_passes_the_type_check() -> None:
    done = _ty(POSITIVE)
    assert done.returncode == 0, done.stdout
