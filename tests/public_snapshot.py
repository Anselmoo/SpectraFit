"""The step kinds the committed API snapshot pins, for tests that would else list them again.

`tests/golden/api/public_names.txt` is edited by hand, so a test that compares the
registry with it keeps a hand-written expectation, and a new Step is written down once.
"""

from pathlib import Path
from typing import Final

SNAPSHOT: Final = Path(__file__).resolve().parent / "golden" / "api" / "public_names.txt"
NOT_A_STEP: Final = frozenset({"__version__", "init_project", "open_project", "settings"})
"""The names of the top-level facade that are not the function of a Step."""


def pinned_step_kinds() -> list[str]:
    """Read the step kinds of the ``[spectrafit]`` section, in the order of the file.

    Returns:
        list[str]: Every pinned name of the facade but those of `NOT_A_STEP`.
    """
    section = SNAPSHOT.read_text(encoding="utf-8").split("[spectrafit.prep]", maxsplit=1)[0]
    names = section.removeprefix("[spectrafit]\n").splitlines()
    return [name for name in names if name not in NOT_A_STEP]
