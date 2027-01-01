"""A refusal or a question of a project names the next step that can be taken.

Each test reads the whole text a user sees from Python, ``sf`` or MCP. None of the texts names a
content id of the project; where one is needed, they say where it is found.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from pydantic import JsonValue, ValidationError

import spectrafit as sf
from spectrafit.errors import SpecError, spec_error
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.joint_step import Joint
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    LinearBackground,
    ParameterSpec,
)
from spectrafit.model.mossbauer import Doublet, MossbauerModel
from spectrafit.modules.loss_axis import find_elastic_line, loss_spectrum
from spectrafit.prep.mask import Mask
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import SavitzkyGolay, Smooth
from spectrafit.project import labels as label_index
from spectrafit.project import paths as paths_module
from spectrafit.project import recipe as recipe_module
from spectrafit.project.claim_ledger import FalsificationRule, SelectClaim
from spectrafit.project.commit_step import ProjectCommit
from spectrafit.project.hashing import known_epochs
from spectrafit.project.operations import DryRun, commit_step, consent_text, plan_step_writes
from spectrafit.project.paths import StoredStep
from spectrafit.project.proposals import ProposalError, check_open
from spectrafit.project.recipe import LineageError, PlanStore, convert_plans
from spectrafit.project.session import (
    PROJECT_ENV,
    PathOutsideProjectError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.settings import SettingsError, effective_settings
from spectrafit.project.staleness import Supersede
from spectrafit.project.tiers import RawSignal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.reading.read_step import Read
from spectrafit.steps import Step
from spectrafit.steps.paths import PathPolicy, ProjectPath

OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
ID: Final = "sha256:" + "ab" * 32
LINE: Final = FitModel(
    components=(
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
LEVEL: Final = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
STORE_ID: Final = (
    "give the sha256: id, not a label; the output of the read holds it and find_documents "
    "lists the ids"
)
AGAIN: Final = "run the step again; report it if it repeats"
STORED_RAW: Final = "the read already stored a raw signal; commit takes the result id of a fit"
NOT_STORABLE: Final = (
    "such a spectrum cannot be stored in a project yet, as no step of a project makes it; "
    "the result stays usable in Python"
)
RESULT_ID: Final = (
    "give the sha256: id of the result, not a label; the output of the step that made it holds "
    "it (--json at the command line)"
)
ANY_ID: Final = "give the sha256: id, not a label"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _write(root: Path, name: str = "a.csv", seed: int = 1) -> None:
    x = np.linspace(0.0, 10.0, 41)
    y = 0.3 * x + 1.0 + np.random.default_rng(seed).normal(0.0, 0.1, x.size)
    rows = "".join(f"{a:.4f},{b:.6f}\n" for a, b in zip(x, y, strict=True))
    (root / name).write_text(f"energy,signal\n{rows}", encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return folder


def _project(root: Path) -> ProjectSession:
    return sf.open_project(root)


def _read(project: ProjectSession, name: str = "a.csv") -> str:
    path = ProjectPath.model_validate(name)
    (made,) = sf.read(path=path, options=OPTIONS, project=project).content_ids
    return made


@pytest.mark.parametrize(
    ("step", "given", "path", "field"),
    [
        (Mask, {"source": ID, "methods": [{"kind": "ranges"}], "reason": "x"}, "methods[0]", None),
        (Smooth, {"source": ID, "method": {}}, "method", None),
        (Regrid, {"source": ID, "method": "linear", "target": {}}, "target", "kind"),
    ],
)
def test_a_missing_union_tag_names_its_field(
    step: type[Mask | Smooth | Regrid], given: dict[str, object], path: str, field: str | None
) -> None:
    name = field or "method"
    with pytest.raises(SpecError) as caught:
        _validate(step, given)
    assert f"{path}.{name}: {name} is required (add the {name} field)" in str(caught.value)


def _validate(step: type[Step], given: dict[str, object]) -> None:
    try:
        step.model_validate(given)
    except ValidationError as error:
        raise spec_error(error, given) from error


def test_a_label_where_only_an_id_is_taken_says_where_the_id_is() -> None:
    with pytest.raises(SpecError) as caught:
        sf.seed_peaks(source="signal")
    text = str(caught.value)
    assert f"source: String should match pattern '^sha256:[0-9a-f]{{64}}$' ({STORE_ID})" in text


@pytest.mark.parametrize(
    ("step", "given", "path"),
    [
        (ProjectCommit, {"target": "signal"}, "target"),
        (
            SelectClaim,
            {"claims": ["one", "two"], "runs": ["signal", ID], "reason": "x"},
            "runs[0]",
        ),
    ],
)
def test_a_label_where_a_result_id_is_taken_does_not_send_to_the_read(
    step: type[Step], given: dict[str, object], path: str
) -> None:
    with pytest.raises(SpecError) as caught:
        _validate(step, given)
    (problem,) = [one for one in caught.value.problems if one.path == path]
    assert problem.suggestion == RESULT_ID


def test_a_label_where_any_document_id_is_taken_names_no_source_of_it() -> None:
    with pytest.raises(SpecError) as caught:
        _validate(Supersede, {"old": "signal", "new": ID})
    (problem,) = caught.value.problems
    assert (problem.path, problem.suggestion) == ("old", ANY_ID)


@pytest.mark.parametrize("given", [{"sources": ["signal", ID]}, {"selection": "signal"}])
def test_a_label_in_a_list_of_signals_says_where_the_id_is(given: dict[str, object]) -> None:
    if "selection" in given:
        given = {"selection": {"content_ids": [given["selection"]]}}
    with pytest.raises(SpecError) as caught:
        _validate(Joint, {**given, "model": LEVEL, "shared": []})
    suggestions = [one.suggestion for one in caught.value.problems if "sha256" in one.expected]
    assert suggestions == [STORE_ID]


def test_a_text_of_another_pattern_keeps_the_general_suggestion() -> None:
    with pytest.raises(SpecError) as caught:
        sf.new_claim(
            name="Not A Name",
            statement="x",
            falsification=FalsificationRule(criterion="aic", margin=10.0),
            scope=(ID,),
        )
    assert "(write a value that matches the pattern)" in str(caught.value)


def test_a_model_that_only_builds_a_fit_model_says_how_to_build_it() -> None:
    sites = MossbauerModel(
        sites=(
            Doublet(id="a", isomer_shift=0.3, quadrupole_splitting=1.0, linewidth=0.3, depth=1.0),
        ),
        baseline=10.0,
    )
    with pytest.raises(SpecError) as caught:
        _validate(Fit, {"source": ID, "model": sites})
    assert "model: Input should be an object (call .fit_model())" in str(caught.value)


def test_a_model_of_a_wrong_type_keeps_the_general_suggestion() -> None:
    with pytest.raises(SpecError) as caught:
        _validate(Fit, {"source": ID, "model": 3})
    assert "model: Input should be an object (write a value of the expected type)" in str(
        caught.value
    )


def test_an_ambiguous_label_says_that_the_source_takes_an_id(root: Path) -> None:
    project = _project(root)
    for seed, name in enumerate(("a.csv", "b.csv")):
        _write(root, name, seed)
        _read(project, name)
    with pytest.raises(label_index.AmbiguousLabelError) as caught:
        label_index.resolve_label("signal", project)
    assert caught.value.next_step == (
        "pass the id of the signal you mean: the output of the read holds it (--json at the "
        "command line) and find_documents lists the ids; or give the column a header unique in "
        "the project and read its file again"
    )
    assert "sha256" not in str(caught.value)


def test_an_unknown_label_says_where_the_ids_are(root: Path) -> None:
    project = _project(root)
    with pytest.raises(label_index.UnknownLabelError) as caught:
        label_index.resolve_label("signal", project)
    assert caught.value.next_step == (
        "pass the file the signal was read from, or take the id from the output of the read "
        "(--json at the command line) or from find_documents"
    )
    _write(root)
    _read(project)
    with pytest.raises(label_index.UnknownLabelError) as caught:
        label_index.resolve_label("sginal", project)
    assert caught.value.next_step == (
        "pass one of these labels, the file the signal was read from, or the id of the signal: the "
        "output of the read holds it (--json at the command line) and find_documents lists the ids"
    )


def _commit_refusal(project: ProjectSession, target: str) -> LineageError:
    with pytest.raises(LineageError) as caught:
        sf.commit(target=target, project=project)
    assert "was not stored (broken_lineage)" in caught.value.problem
    return caught.value


def test_a_refused_commit_of_a_raw_signal_says_that_the_read_stored_it(root: Path) -> None:
    project = _project(root)
    _write(root)
    refused = _commit_refusal(project, _read(project))
    assert refused.next_step == STORED_RAW


def _loss_spectrum_id(root: Path, project: ProjectSession) -> str:
    x = np.linspace(0.0, 10.0, 201)
    y = 100.0 * np.exp(-0.5 * ((x - 5.0) / 0.3) ** 2) + 2.0
    y += np.random.default_rng(3).normal(0.0, 0.2, x.size)
    rows = "".join(f"{a:.4f},{b:.6f}\n" for a, b in zip(x, y, strict=True))
    (root / "a.csv").write_text(f"energy,signal\n{rows}", encoding="utf-8")
    measured = project.workspace.fetch(_read(project))
    assert isinstance(measured, RawSignal)
    spectrum = loss_spectrum(measured, find_elastic_line(measured)).signal
    return project.store.put(spectrum)


@pytest.mark.parametrize("of", ["the spectrum", "a fit of it"])
def test_a_refused_commit_on_a_loss_axis_says_that_it_cannot_be_stored_yet(
    root: Path, of: str
) -> None:
    project = _project(root)
    target = _loss_spectrum_id(root, project)
    if of == "a fit of it":
        fitted = sf.fit(source=target, model=LEVEL, project=project).result_id
        assert fitted is not None
        target = fitted
    refused = _commit_refusal(project, target)
    assert refused.next_step == NOT_STORABLE


def test_another_refused_commit_still_says_to_run_the_step_again(root: Path) -> None:
    project = _project(root)
    _write(root)
    source = _read(project)
    smoothed = sf.smooth(
        source=source,
        method=SavitzkyGolay(window=5, polyorder=2),
        project=project,
    )
    forged = smoothed.signal.model_copy(update={"values": smoothed.signal.values + 1.0})
    target = project.store.put(type(forged).model_validate(forged.model_dump()))
    with pytest.raises(LineageError) as caught:
        sf.commit(target=target, project=project)
    assert caught.value.next_step == AGAIN


def test_a_refused_commit_of_a_step_output_without_its_step_says_to_run_it_again(
    root: Path,
) -> None:
    project = _project(root)
    _write(root)
    smoothed = sf.smooth(
        source=_read(project),
        method=SavitzkyGolay(window=5, polyorder=2),
        project=project,
    )
    target = project.store.put(smoothed.signal)
    refused = _commit_refusal(_project(root), target)
    assert refused.next_step == AGAIN


@pytest.mark.parametrize(
    ("made", "next_step"),
    [
        ("raw signal", STORED_RAW),
        ("loss spectrum", NOT_STORABLE),
        ("fit of a loss spectrum", NOT_STORABLE),
    ],
)
@pytest.mark.parametrize("door", ["cli", "mcp"])
def test_the_commit_question_of_a_door_names_the_same_next_step(
    root: Path, made: str, next_step: str, door: Literal["cli", "mcp"]
) -> None:
    project = _project(root)
    if made == "raw signal":
        _write(root)
        target = _read(project)
    else:
        target = _loss_spectrum_id(root, project)
    if made == "fit of a loss spectrum":
        fitted = sf.fit(source=target, model=LEVEL, project=project).result_id
        assert fitted is not None
        target = fitted
    with pytest.raises(LineageError) as caught:
        plan_step_writes(ProjectCommit(target=target), project=project, door=door)
    assert caught.value.next_step == next_step
    assert caught.value.problem.startswith("the lineage of the result is broken: ")
    assert "sha256:" not in str(caught.value)


def test_the_question_of_a_read_counts_the_stored_documents_and_no_files(root: Path) -> None:
    project = open_project(root, policy=PathPolicy.LOCATE)
    _write(root)
    step = Read.model_validate({"path": "a.csv", "options": OPTIONS})
    dry = commit_step(step, approval=DryRun(), project=project, gate=None, door="cli")
    asked = consent_text(dry, Read.summary, blob=None)
    assert (
        "It stores 1 document(s) in the project store, counting those already there."
        in asked.splitlines()
    )
    assert "file(s)" not in asked


@pytest.mark.parametrize(
    ("policy", "error"),
    [(PathPolicy.LOCATE, ValueError), (PathPolicy.STRICT, PathOutsideProjectError)],
)
@pytest.mark.parametrize("given", [None, "other.lock"], ids=["default", "named"])
def test_a_snapshot_without_a_lockfile_names_the_option(
    root: Path, policy: PathPolicy, error: type[Exception], given: str | None
) -> None:
    _write(root)
    source = _read(_project(root))
    session = open_project(root, policy=policy)
    with pytest.raises(error) as caught:
        _snapshot(session, source, given)
    assert str(caught.value).endswith(
        "Next step: lockfile (--lockfile): give the uv.lock this environment was installed from."
    )


def _snapshot(session: ProjectSession, source: str, lockfile: str | None) -> None:
    if lockfile is None:
        sf.snapshot(name="s1", revisions=(source,), project=session)
    else:
        given = ProjectPath.model_validate(lockfile)
        sf.snapshot(name="s1", revisions=(source,), lockfile=given, project=session)


def test_an_unknown_document_type_is_refused_with_the_known_ones(root: Path) -> None:
    with pytest.raises(SpecError) as caught:
        sf.find_documents(doc_type="raw_signl", project=_project(root))
    text = str(caught.value)
    assert "doc_type: must be one of " in text
    assert "raw_signal" in text
    assert "modelled_result" in text
    assert "raw_signl" not in text


@pytest.mark.parametrize(
    ("given", "problem", "next_step"),
    [
        (
            {"show.dpi": -5},
            "show.dpi is outside its range (argument)",
            "give show.dpi a value of at least 1",
        ),
        (
            {"show.dpi": "abc"},
            "show.dpi must be an int (argument)",
            "write show.dpi as an int",
        ),
        (
            {"show.color": "blue"},
            "show.color is outside its range (argument)",
            "give show.color one of 'auto', 'always', 'never'",
        ),
    ],
)
def test_a_refused_setting_names_the_values_it_takes(
    root: Path, given: dict[str, int | str], problem: str, next_step: str
) -> None:
    with pytest.raises(SettingsError) as caught:
        effective_settings(project_root=root, arguments=given)
    assert (caught.value.problem, caught.value.next_step) == (problem, next_step)


def test_a_closed_proposal_says_where_the_id_comes_from(root: Path) -> None:
    with pytest.raises(ProposalError) as caught:
        check_open(_project(root), "cd" * 32)
    assert caught.value.next_step == (
        "take the id from the agent's proposal; the open ones are listed in the MCP resource "
        "spectrafit://project/proposals"
    )


@pytest.mark.skipif(shutil.which("sh") is None, reason="the script needs a POSIX shell")
def test_a_session_with_a_claim_selection_replays_in_a_fresh_folder(
    root: Path, tmp_path: Path
) -> None:
    project = _project(root)
    _write(root)
    source = _read(project)
    runs = []
    for model in (LINE, LEVEL):
        made = sf.fit(source=source, model=model, project=project).result_id
        assert made is not None
        sf.commit(target=made, project=project)
        runs.append(made)
    for name in ("line", "level"):
        sf.new_claim(
            name=name,
            statement=f"the spectrum needs a {name}",
            falsification=FalsificationRule(criterion="aic", margin=10.0),
            scope=(source,),
            project=project,
        )
    verdict = sf.select_claim(claims=("line", "level"), runs=tuple(runs), project=project)
    script = tmp_path / "session.sh"
    script.write_text(sf.session_export(project=project).text, encoding="utf-8")
    assert "--verdict" not in script.read_text(encoding="utf-8")

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    shutil.copy(root / "a.csv", fresh / "a.csv")
    path = os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
    done = subprocess.run(  # noqa: S603  # our own script and interpreter
        ["sh", str(script), str(fresh)],  # noqa: S607  # the shell of the system
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": path},
        timeout=240,
    )
    assert done.returncode == 0, done.stderr
    (again,) = sf.list_claims(project=sf.open_project(fresh)).verdicts
    assert (again.verdict.winner.claim, again.verdict.loser.claim) == (
        verdict.winner.claim,
        verdict.loser.claim,
    )
    assert again.verdict.difference == verdict.difference


@pytest.mark.parametrize("epoch", known_epochs())
def test_a_step_file_is_written_as_canonical_text_once_and_found_at_every_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoch: int
) -> None:
    step = StoredStep(epoch=epoch, kind="smooth", parameters={"window": 5})
    folder = tmp_path / "plans"
    folder.mkdir()
    name = step.digest().removeprefix("sha256:")
    (folder / f"{name}.json").write_text(
        '{"format": 1, "kind": "smooth", "parameters": {"window": 5}}', encoding="utf-8"
    )
    written: list[object] = []
    for module in (recipe_module, paths_module):
        original = module.canonical_json

        def counting(value: JsonValue, original: Callable[[JsonValue], bytes] = original) -> bytes:
            if value == step.parameters:
                written.append(value)
            return original(value)

        monkeypatch.setattr(module, "canonical_json", counting)
    plans = PlanStore(root=tmp_path / "objects")
    found = recipe_module._plan_file(folder / f"{name}.json")  # noqa: SLF001  # the one reader
    assert len(written) == 1
    assert found == step
    assert convert_plans(folder, plans) == (step.digest(),)
