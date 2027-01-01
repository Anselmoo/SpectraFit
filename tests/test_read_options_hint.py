"""A cell that is not a number names the table options by the path the read step accepts.

The read step refuses top-level ``delimiter`` or ``header_rows``; they live under ``table``, so
the next step of the refusal names ``table.delimiter``, ``table.decimal`` and
``table.header_rows``, and following it reads the file.
"""

from pathlib import Path

import pytest
from pydantic import JsonValue

from spectrafit.project.session import PROJECT_ENV, init_project, open_project, resolve_step_paths
from spectrafit.reading._files import ReadError
from spectrafit.reading.read_step import Read
from spectrafit.steps.paths import PathPolicy

_ROWS = 50


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with ``spectrum.csv``: one header line and 50 numeric rows.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    rows = [f"{7100.0 + 0.5 * n:.1f},{0.01 * n:.4f}" for n in range(_ROWS)]
    text = "energy_eV,intensity\n" + "\n".join(rows) + "\n"
    (folder / "spectrum.csv").write_text(text, encoding="utf-8")
    init_project(folder)
    return folder


def _run(root: Path, options: dict[str, JsonValue]) -> Read:
    step = Read.model_validate({"path": "spectrum.csv", "options": options})
    return resolve_step_paths(step, project=open_project(root, policy=PathPolicy.LOCATE))


def test_the_refusal_names_the_table_options(root: Path) -> None:
    options: dict[str, JsonValue] = {
        "axis_unit": "eV",
        "value_unit": "1",
        "table": {"delimiter": ","},
    }
    with pytest.raises(ReadError) as caught:
        _run(root, options).run()
    assert caught.value.problem == "line 1: cell 'energy_eV' is not a number"
    assert caught.value.next_step == (
        "check the table.delimiter, table.decimal and table.header_rows options"
    )


def test_the_named_options_are_accepted_and_read_the_file(root: Path) -> None:
    table: dict[str, JsonValue] = {"delimiter": ",", "decimal": ".", "header_rows": 1}
    options: dict[str, JsonValue] = {"axis_unit": "eV", "value_unit": "1", "table": table}
    signals = _run(root, options).run().signals
    assert len(signals) == 1
    assert len(signals[0].axis) == _ROWS
