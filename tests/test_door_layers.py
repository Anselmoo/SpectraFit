"""Library code imports none of the three doors.

`tests/test_arch_check.py` plants an import of the `mcp` door; these plants import the other
two, `cli` and `notebook`, into a copy of the source tree and run the same check.
"""

from pathlib import Path

import pytest
from tests.test_arch_check import _append, _check, _copy

pytestmark = [pytest.mark.structural]


@pytest.mark.parametrize("door", ["cli", "notebook"])
def test_a_planted_import_of_a_door_breaks_the_layers(door: str, tmp_path: Path) -> None:
    root = _copy(tmp_path)
    _append(
        root / "src" / "spectrafit" / "errors.py",
        f"def _late() -> None:\n    import spectrafit.{door}\n",
    )
    edge = f"layer-import:src/spectrafit/errors.py -> src/spectrafit/{door}/__init__.py"
    assert _check(root) == (1, [("layer-import", edge)])
