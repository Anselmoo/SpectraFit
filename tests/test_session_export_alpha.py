"""A converted project in an earlier format exports its session as commands of today.

The log keeps the lines an earlier version wrote, with the old names of the solver options. The
kept steps are read under the names of today, and so are the lines the export reads.
"""

import json
import shlex
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import spectrafit as sf
from spectrafit.errors import LogError
from spectrafit.fitting.fit_step import Fit
from spectrafit.project.operation_log import Operation
from spectrafit.project.session_export import session_script


class _Alpha(BaseModel):
    """The files of a project an older version wrote (`tests.make_model_1_project`).

    Attributes:
        files (dict[str, str]): The text of every project file by its path.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    files: dict[str, str]


_ALPHA: Final = _Alpha.model_validate_json(
    (Path(__file__).parent / "data" / "model_1_project.json").read_bytes()
)
_OLD: Final = {"solver": "kind", "max_iterations": "iteration_limit"}
_OLD_TOLERANCE: Final = ("tolerance", "convergence_tolerance")


@pytest.fixture
def alpha(tmp_path: Path) -> Path:
    """Write the project of the earlier version and convert it.

    Returns:
        Path: Its root.
    """
    root = tmp_path / "alpha"
    for name, text in _ALPHA.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    sf.init_project(root)
    return root


def _fits(root: Path) -> list[Operation]:
    entries = sf.open_project(root).operations.entries()
    return [line for line in entries if line.kind == Fit.kind]


def test_a_converted_alpha_project_exports_every_fit_with_its_recorded_values(alpha: Path) -> None:
    session = sf.open_project(alpha)
    before = session.operations.path.read_bytes()
    script = session_script(session.operations.entries())
    commands = [shlex.split(line) for line in script.splitlines() if line.startswith("sf fit fit ")]
    fits = _fits(alpha)
    assert fits
    assert len(commands) == len(fits)
    for words, line in zip(commands, fits, strict=True):
        written = next(w for w in words if w.startswith("--settings="))
        settings = json.loads(written.removeprefix("--settings="))
        recorded = json.loads(line.parameters_json)["settings"]
        names = {**_OLD, _OLD_TOLERANCE[0]: _OLD_TOLERANCE[1]}
        assert set(recorded) == set(names), "the line has the old names"
        assert settings == {names[name]: value for name, value in recorded.items()}
    assert session.operations.path.read_bytes() == before


def test_a_line_with_other_settings_is_still_refused(alpha: Path) -> None:
    line = _fits(alpha)[0]
    parameters = json.loads(line.parameters_json)
    del parameters["settings"]["tolerance"]
    damaged = line.model_copy(update={"parameters_json": json.dumps(parameters)})
    with pytest.raises(LogError, match="holds no valid fit"):
        session_script((damaged,))
