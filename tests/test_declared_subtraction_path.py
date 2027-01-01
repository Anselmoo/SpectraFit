"""A static subtraction declared at read time survives the project path.

A user reads a file whose background another program already subtracted and declares it in the
read options. The raw signal stores the declaration, the prep pump carries it to every prepared
signal, the fit derives it from the fitted signal (`fit_data_from_signal`), the stored result
keeps a copy, and `CloseReport` and its verification file replay a request that carries it, so
the report flag is never lost on the way. A stored result whose copy disagrees with its
lineage is refused by the commit replay, the close and the verification replay.
"""

import json
from pathlib import Path
from typing import Final, get_args

import numpy as np
import pytest

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitRequest, FitResult
from spectrafit.model.background import (
    DeclaredSubtraction,
    SubtractionMethod,
    static_subtraction_flag,
)
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.mask import ValueRange
from spectrafit.project.commit import commit_result
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project
from spectrafit.project.tiers import (
    ModelledResult,
    PreparedSignal,
    RawSignal,
    SubtractionMethodName,
    SubtractionMismatchError,
    SubtractionRecord,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report import close_step as close_step_module
from spectrafit.report import verify as verify_module
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import (
    EXIT_ERROR,
    EXIT_VERIFIED,
    VerificationPlan,
    verify_plan,
)
from spectrafit.steps.paths import ProjectPath

RECORD: Final = SubtractionRecord(method="tougaard", program="QUASES", version="7.0")
DECLARED: Final = DeclaredSubtraction(method="tougaard", program="QUASES", version="7.0")
TABLE: Final = TableFormat(delimiter=",", header_rows=1)
OPTIONS: Final = ColumnsOptions(
    table=TABLE, axis_unit="eV", value_unit="a.u.", static_subtraction=RECORD
)
PLAIN: Final = ColumnsOptions(table=TABLE, axis_unit="eV", value_unit="a.u.")
SCAN: Final = ProjectPath.model_validate("scan.csv")
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``scan.csv``: a header line, then a Gaussian on a line with noise.

    Returns:
        Path: The folder, initialised as a project.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3 + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(3).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "scan.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def _plan_of(script: Path) -> VerificationPlan:
    """Read the plan a written verification script embeds in its ``PLAN = '...'`` line.

    The close writes the plan's JSON as an ASCII Python literal (`ascii`), so the line is
    decoded by its escapes, as Python reads it.

    Args:
        script (Path): The written script.

    Returns:
        VerificationPlan: The embedded plan.
    """
    prefix = "PLAN = '"
    (line,) = (
        line for line in script.read_text(encoding="ascii").splitlines() if line.startswith(prefix)
    )
    literal = line.removeprefix(prefix).removesuffix("'")
    return VerificationPlan.model_validate_json(literal.encode("ascii").decode("unicode_escape"))


def _fitted(session: ProjectSession, options: ColumnsOptions = OPTIONS) -> FitResult:
    """Read ``scan.csv`` with ``options`` and fit its signal through the doors' library path.

    Args:
        session (ProjectSession): The bound project.
        options (ColumnsOptions): The read options.

    Returns:
        FitResult: The fit, with its stored form and content id.
    """
    signals = sf.read(path=SCAN, options=options, project=session)
    (source,) = signals.content_ids
    return sf.fit(source=source, model=MODEL, project=session)


def test_a_declaration_read_with_the_file_reaches_the_closed_report_and_its_replay(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read, fit, commit and close: every hop carries the declaration and the flag it makes."""
    session = sf.open_project(root)
    (source_id,) = sf.read(path=SCAN, options=OPTIONS, project=session).content_ids
    raw = session.fetch(source_id)
    assert isinstance(raw, RawSignal)
    assert raw.static_subtraction == RECORD
    result = sf.fit(source=source_id, model=MODEL, project=session)
    assert result.request.data.static_subtraction == DECLARED
    assert result.result is not None
    assert result.result.static_subtraction == RECORD
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    stored = session.store.get(ModelledResult, result.result_id, REGISTRY).document
    assert stored.static_subtraction == RECORD

    refits: list[FitRequest] = []
    real_fit = close_step_module.fit_spectrum

    def recording(request: FitRequest) -> FitResult:
        refits.append(request)
        return real_fit(request)

    monkeypatch.setattr(close_step_module, "fit_spectrum", recording)
    source = LonghandSource(path=SCAN, options=OPTIONS)
    closed = sf.close_report(
        target=result.result_id, sources=(source,), model=MODEL, project=session
    )
    (refit,) = refits
    assert refit.data.static_subtraction == DECLARED
    flag = static_subtraction_flag(refit.model, refit.data.static_subtraction)
    assert flag is not None
    assert "QUASES" in flag.message

    script = root / closed.files[0].path
    plan = _plan_of(script)
    assert plan.static_subtraction == RECORD
    replayed: list[FitRequest] = []
    real_verify_fit = verify_module.fit_spectrum

    def replaying(request: FitRequest) -> FitResult:
        replayed.append(request)
        return real_verify_fit(request)

    monkeypatch.setattr(verify_module, "fit_spectrum", replaying)
    assert verify_plan(plan, script.parent).exit_code == EXIT_VERIFIED
    (request,) = replayed
    assert request.data.static_subtraction == DECLARED
    assert static_subtraction_flag(request.model, request.data.static_subtraction) == flag


def test_the_cli_door_no_longer_loses_the_declaration_between_read_and_close(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI reads, fits, commits and closes with no declaration parameter but the read option.

    A declaration lost on the way would show as a report without the flag.
    """
    project = ("--project", str(root))
    read = ("read", "read", *project, "--path", "scan.csv", "--options", OPTIONS.model_dump_json())
    assert run_cli(app, [*read, "--yes", "--json"]) == codes.OK
    (source,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    fit = ("fit", "fit", *project, "--source", source, "--model", MODEL.model_dump_json())
    assert run_cli(app, [*fit, "--yes", "--json"]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    assert result.request.data.static_subtraction == DECLARED
    assert result.result_id is not None
    commit = ("project", "commit", *project, "--target", result.result_id)
    assert run_cli(app, [*commit, "--yes", "--json"]) == codes.OK
    capsys.readouterr()
    sources = json.dumps([{"path": "scan.csv", "options": json.loads(OPTIONS.model_dump_json())}])
    close = ("report", "close-report", *project, "--target", result.result_id)
    arguments = [*close, "--sources", sources, "--model", MODEL.model_dump_json()]
    assert run_cli(app, [*arguments, "--yes", "--json"]) == codes.OK
    (script,) = (root / "verification").glob("*.py")
    assert _plan_of(script).static_subtraction == RECORD


def test_a_prepared_signal_carries_the_declaration_of_its_raw_signal_to_the_fit(
    root: Path,
) -> None:
    session = sf.open_project(root)
    (source,) = sf.read(path=SCAN, options=OPTIONS, project=session).content_ids
    preview = sf.mask(
        source=source, methods=(ValueRange(hi=1e9),), reason="all kept", project=session
    )
    assert isinstance(preview.signal, PreparedSignal)
    assert preview.signal.static_subtraction == RECORD
    prepared = session.store.put(preview.signal)
    result = sf.fit(source=prepared, model=MODEL, project=session)
    assert result.request.data.static_subtraction == DECLARED
    assert result.result is not None
    assert result.result.static_subtraction == RECORD


def _prepared_and_committed(session: ProjectSession) -> tuple[str, FitResult, ModelledResult]:
    """Read the declared scan, mask it, commit the prepared signal, fit it and commit the fit.

    The prepared signal is committed with `sf.commit`, not only put into the store: the close
    refuses a fitted signal without a ``stored`` run-ledger entry.

    Every hop is asserted to keep the declaration read with the file, so a hop that drops or
    changes it fails here and not only at the close.

    Args:
        session (ProjectSession): The bound project.

    Returns:
        tuple[str, FitResult, ModelledResult]: The prepared signal's content id, the fit and the
            committed result.
    """
    (source,) = sf.read(path=SCAN, options=OPTIONS, project=session).content_ids
    raw = session.fetch(source)
    assert isinstance(raw, RawSignal)
    assert raw.static_subtraction == RECORD
    preview = sf.mask(
        source=source, methods=(ValueRange(hi=1e9),), reason="all kept", project=session
    )
    assert preview.signal.static_subtraction == RECORD
    prepared = preview.content_id
    sf.commit(target=prepared, project=session)
    stored_signal = session.store.get(PreparedSignal, prepared, REGISTRY).document
    assert isinstance(stored_signal, PreparedSignal)
    assert stored_signal.static_subtraction == RECORD
    result = sf.fit(source=prepared, model=MODEL, project=session)
    assert result.request.data.static_subtraction == DECLARED
    assert result.result is not None
    assert result.result.static_subtraction == RECORD
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    stored = session.store.get(ModelledResult, result.result_id, REGISTRY).document
    assert stored.static_subtraction == RECORD
    return prepared, result, stored


def test_a_declaration_survives_the_prep_hop_to_the_closed_report_and_its_replay(
    root: Path,
) -> None:
    """Read, mask, store, fit, commit and close: the copy equals the declaration at every hop."""
    session = sf.open_project(root)
    _, result, _ = _prepared_and_committed(session)
    assert result.result_id is not None
    source = LonghandSource(path=SCAN, options=OPTIONS)
    closed = sf.close_report(
        target=result.result_id, sources=(source,), model=MODEL, project=session
    )
    script = root / closed.files[0].path
    plan = _plan_of(script)
    assert plan.static_subtraction == RECORD
    assert verify_plan(plan, script.parent).exit_code == EXIT_VERIFIED


def test_the_cli_close_refuses_a_prepared_fit_whose_copy_was_tampered(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stored result fitted from a prepared signal, its copy changed, closes with exit 65."""
    session = sf.open_project(root)
    _, _, stored = _prepared_and_committed(session)
    other = SubtractionRecord(method="shirley", program="Quillfit", version="2.3")
    target = session.store.put(stored.model_copy(update={"static_subtraction": other}))
    capsys.readouterr()
    sources = json.dumps([{"path": "scan.csv", "options": json.loads(OPTIONS.model_dump_json())}])
    close = ("report", "close-report", "--project", str(root), "--target", target)
    arguments = [*close, "--sources", sources, "--model", MODEL.model_dump_json()]
    assert run_cli(app, [*arguments, "--yes", "--json"]) == codes.DATA == 65
    assert "shirley" in capsys.readouterr().err
    assert not (root / "verification").exists() or not any((root / "verification").iterdir())


def test_an_undeclared_read_keeps_its_bytes_and_has_no_declaration(root: Path) -> None:
    session = sf.open_project(root)
    result = _fitted(session, PLAIN)
    assert result.request.data.static_subtraction is None
    assert result.result is not None
    assert result.result.static_subtraction is None
    assert "static_subtraction" not in PLAIN.model_dump()
    assert "static_subtraction" not in result.result.model_dump(exclude_defaults=True)


def _committed(root: Path) -> tuple[ProjectSession, FitResult, ModelledResult]:
    """Read, fit and commit a declared scan; return the session, the fit and its stored result.

    Args:
        root (Path): The project.

    Returns:
        tuple[ProjectSession, FitResult, ModelledResult]: The session, the fit and the stored
            result.
    """
    session = sf.open_project(root)
    result = _fitted(session)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    stored = session.store.get(ModelledResult, result.result_id, REGISTRY).document
    return session, result, stored


def test_the_commit_replay_refuses_a_result_whose_copy_disagrees_with_its_lineage(
    root: Path,
) -> None:
    session, _, stored = _committed(root)
    tampered = stored.model_copy(update={"static_subtraction": None})
    with pytest.raises(SubtractionMismatchError, match="lineage"):
        commit_result(tampered, session.workspace, session.runs)


def test_the_close_refuses_a_stored_result_whose_copy_disagrees_with_its_lineage(
    root: Path,
) -> None:
    session, _, stored = _committed(root)
    other = SubtractionRecord(method="shirley", program="Quillfit", version="2.3")
    tampered = stored.model_copy(update={"static_subtraction": other})
    target = session.store.put(tampered)
    source = LonghandSource(path=SCAN, options=OPTIONS)
    with pytest.raises(SubtractionMismatchError, match="shirley"):
        sf.close_report(target=target, sources=(source,), model=MODEL, project=session)
    assert not (root / "verification").exists() or not any((root / "verification").iterdir())


def test_the_verification_replay_refuses_a_plan_whose_copy_disagrees_with_its_lineage(
    root: Path,
) -> None:
    session, result, _ = _committed(root)
    assert result.result_id is not None
    source = LonghandSource(path=SCAN, options=OPTIONS)
    closed = sf.close_report(
        target=result.result_id, sources=(source,), model=MODEL, project=session
    )
    script = root / closed.files[0].path
    plan = _plan_of(script).model_copy(update={"static_subtraction": None})
    outcome = verify_plan(plan, script.parent)
    assert outcome.exit_code == EXIT_ERROR
    assert "static subtraction" in outcome.message


def test_the_stored_and_the_model_method_lists_are_one_list() -> None:
    """The stored record and the fit input name the same methods: a test pins them."""
    stored = get_args(SubtractionMethodName.__value__)
    declared = get_args(SubtractionMethod.__value__)
    assert stored == declared
