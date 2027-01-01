"""A CLI user goes from ``sf read read`` to ``sf fit fit`` by the signal's label, with no hash.

The porcelain of a read names the next step with the label the header gave the column
(``next: sf fit fit --source <label> --model ...``) and shows no content id; the
fit takes that label as its ``--source``. A label that two stored signals share is refused and
the refusal lists both candidates; an unknown label is refused naming the labels that exist.
"""

from pathlib import Path
from typing import Final

import numpy as np
import pytest

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitResult
from spectrafit.fitting.values import values_of
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.project.session import PROJECT_ENV, init_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat

OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
BACKGROUND: Final = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        BACKGROUND,
    )
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _csv(folder: Path, name: str, seed: int) -> None:
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3
    y = y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``a.csv`` and ``b.csv``, each with the header ``energy,intensity``.

    Returns:
        Path: The folder, initialised as a project.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    _csv(folder, "a.csv", 7)
    _csv(folder, "b.csv", 8)
    return folder


def _read(root: Path, name: str, capsys: pytest.CaptureFixture[str]) -> str:
    args = ["read", "read", "--project", str(root), "--path", name]
    assert run_cli(app, [*args, "--options", OPTIONS.model_dump_json(), "--yes"]) == codes.OK
    return capsys.readouterr().out


def _fit(root: Path, label: str) -> int:
    args = ["fit", "fit", "--project", str(root), "--source", label]
    return run_cli(app, [*args, "--model", MODEL.model_dump_json(), "--yes", "--json"])


def test_the_read_porcelain_names_the_fit_by_label_and_the_fit_takes_it(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _read(root, "a.csv", capsys)
    assert "next: sf fit fit --source intensity --model" in out
    assert "sha256:" not in out
    assert _fit(root, "intensity") == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    assert result.outcome.success


def test_a_label_two_stored_signals_share_is_refused_listing_both(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _read(root, "a.csv", capsys)
    _read(root, "b.csv", capsys)
    assert _fit(root, "intensity") != codes.OK
    err = capsys.readouterr().err
    assert "intensity" in err
    assert "a.csv" in err
    assert "b.csv" in err


def test_an_unknown_label_is_refused_naming_the_labels_that_exist(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _read(root, "a.csv", capsys)
    assert _fit(root, "counts") != codes.OK
    err = capsys.readouterr().err
    assert "counts" in err
    assert "intensity" in err


def test_a_headed_csv_read_with_default_table_options_names_the_fit_of_its_column(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Delimiter ``"auto"`` with ``header_rows=0``: the detected header still names the columns.

    Column ``A`` sits on a level of 3.0 and ``B`` on 0.3, so the background the printed fit of
    ``B`` finds shows that it fitted ``B``'s data and not ``A``'s.
    """
    x = np.linspace(7100.0, 7120.0, 201)
    peak = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2)
    noise = np.random.default_rng(9).normal(0.0, 0.05, x.size)
    rows = (
        f"{e:.3f},{a:.6f},{b:.6f}"
        for e, a, b in zip(x, peak + 3.0 + noise, peak + 0.3 + noise, strict=True)
    )
    (root / "t.csv").write_text("\n".join(["E,A,B", *rows]) + "\n", encoding="utf-8")
    default = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
    args = ["read", "read", "--project", str(root), "--path", "t.csv"]
    assert run_cli(app, [*args, "--options", default.model_dump_json(), "--yes"]) == codes.OK
    out = capsys.readouterr().out
    assert "next: sf fit fit --source A --model" in out
    assert "next: sf fit fit --source B --model" in out
    assert _fit(root, "B") == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    assert values_of(result, BACKGROUND).c.value == pytest.approx(0.3, abs=0.05)
