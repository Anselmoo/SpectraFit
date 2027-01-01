"""A project folder with committed targets for the Longhand tests.

`make_project` writes a noisy Gaussian on a linear background as a data file, reads it, stores
the raw signal, regrids it and commits the regridded signal (`commit_result`, a fresh-process
replay), then fits both the regridded signal and the raw signal and stores both results. A
second data file may lie outside the project. The start values are far from the optimum, so a
standalone file that skipped its solver would land many standard uncertainties away.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting import (
    FitRequest,
    FitResult,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.regrid import Regrid
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.ledger import RunLedger
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.recipe import PlanStore, Workspace, document_of
from spectrafit.project.session import init_project
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, OperationRef, PreparedSignal, RawSignal
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.report.longhand.export import LonghandText, export_longhand
from spectrafit.report.longhand.ir import Flavour, Form
from spectrafit.report.verify import ColumnsSource

OPTIONS = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.2, min=0.0),
            center=ParameterSpec(value=7118.5),
            sigma=ParameterSpec(value=1.8, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
OPERATION = OperationRef(name="fit", digest="sha256:" + "cd" * 32)


class Fitted(BaseModel):
    """One stored fit.

    Attributes:
        result (FitResult): The fit.
        stored (ModelledResult): Its stored result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    result: FitResult
    stored: ModelledResult


class Project(BaseModel):
    """A project with a committed raw signal, prepared signal and two fits.

    Attributes:
        root (Path): The project folder.
        workspace (Workspace): Store and plan store inside the folder.
        ledger (RunLedger): The run ledger.
        sources (tuple[ColumnsSource, ...]): How the data files are read.
        raw (RawSignal): The stored raw signal.
        prepared (PreparedSignal): The committed regridded signal.
        fit_prepared (Fitted): The fit of the prepared signal.
        fit_raw (Fitted): The fit of the raw signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    root: Path
    workspace: Workspace
    ledger: RunLedger
    sources: tuple[ColumnsSource, ...]
    raw: RawSignal
    prepared: PreparedSignal
    fit_prepared: Fitted
    fit_raw: Fitted

    @property
    def project(self) -> ProjectRoot:
        """The project root.

        Returns:
            ProjectRoot: The root.
        """
        return ProjectRoot(root=self.root)


def table(seed: int = 20261129) -> bytes:
    """Write the data file: a Gaussian on a slope with noise.

    Args:
        seed (int): Noise seed.

    Returns:
        bytes: The file's bytes.
    """
    rng = np.random.default_rng(seed)
    axis = np.linspace(7100.0, 7140.0, 161)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = values + rng.normal(0.0, 0.02, axis.size)
    lines = ["# energy intensity"]
    lines += [repr(a) + " " + repr(v) for a, v in zip(axis.tolist(), values.tolist(), strict=True)]
    return ("\n".join(lines) + "\n").encode("ascii")


def _fit(signal: RawSignal | PreparedSignal, store: ObjectStore) -> Fitted:
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(signal)))
    stored = modelled_result(
        result,
        parents=(content_hash(signal),),
        operation=OPERATION,
        parent_conditions=(signal.conditions,),
    )
    store.put(stored)
    return Fitted(result=result, stored=stored)


def make_project(tmp_path: Path, *, outside: bool = False) -> Project:
    """Build the project; with ``outside`` the data file lies beside the project folder.

    Args:
        tmp_path (Path): A fresh folder.
        outside (bool): Put the data file outside the project.

    Returns:
        Project: The project.
    """
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    data_file = tmp_path / "elsewhere.dat" if outside else root / "data" / "fe_k.dat"
    data_file.write_bytes(table())
    source_path = "elsewhere.dat" if outside else "data/fe_k.dat"
    init_project(root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    raw = read_columns(data_file.read_bytes(), path=source_path, options=OPTIONS).signals[0]
    store.put(raw)
    workspace = workspace.with_document(raw)
    step = Regrid(
        source=content_hash(raw),
        method="linear",
        target=UniformAxis(start=7105.0, stop=7135.0, step=0.25),
    )
    workspace, output = workspace.run(step)
    prepared = document_of(output)
    assert isinstance(prepared, PreparedSignal)
    ledger = RunLedger(path=root / ".spectrafit" / "runs.jsonl")
    assert commit_result(prepared, workspace, ledger).stored
    return Project(
        root=root,
        workspace=workspace,
        ledger=ledger,
        sources=(ColumnsSource(file=data_file, options=OPTIONS),),
        raw=raw,
        prepared=prepared,
        fit_prepared=_fit(prepared, store),
        fit_raw=_fit(raw, store),
    )


def export(  # noqa: PLR0913  # one keyword per handler input the tests vary
    project: Project,
    target: str,
    *,
    flavour: Flavour = "api",
    form: Form = "script",
    fit: FitResult | None = None,
    redacted: bool = False,
) -> LonghandText:
    """Export a target of the project.

    Args:
        project (Project): The project.
        target (str): Content id of the target.
        flavour (Flavour): The flavour.
        form (Form): The form.
        fit (FitResult | None): The fit of a fit target.
        redacted (bool): A redacted export.

    Returns:
        LonghandText: The export.
    """
    return export_longhand(
        target,
        flavour=flavour,
        form=form,
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
        fit=fit,
        redacted=redacted,
    )


def save(project: Project, text: LonghandText) -> Path:
    """Write an export into the project's longhand folder, as the writer would.

    Args:
        project (Project): The project.
        text (LonghandText): The export.

    Returns:
        Path: The file.
    """
    folder = project.root / "longhand"
    folder.mkdir(exist_ok=True)
    path = folder / text.file_name
    path.write_text(text.text, encoding="utf-8")
    return path


def run_file(path: Path, *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a script with ``python -I`` in a fresh process.

    Args:
        path (Path): The script.
        cwd (Path | None): Working folder; the script's folder by default.

    Returns:
        subprocess.CompletedProcess[str]: The finished run.
    """
    return subprocess.run(  # noqa: S603  the test's own interpreter on a file it just wrote
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd or path.parent,
        timeout=600,
    )


def run_code(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run code with ``python -I -c`` in a fresh process.

    Args:
        code (str): The code.
        cwd (Path): Working folder.

    Returns:
        subprocess.CompletedProcess[str]: The finished run.
    """
    return subprocess.run(  # noqa: S603  the test's own interpreter, the notebook's own code
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
        timeout=600,
    )
