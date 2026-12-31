"""Work on a fit result stored before the solver options had SpectraFit's own names.

`ModelledResult` 2-0-0 renames the stored solver options. A content id includes the
MODEL, so a result stored at MODEL 1 keeps an id that hashing the document again does
not give. The fixture rewrites a committed fit, and the kept step that made it, as an older
release left them on disk; every reader of a stored result must find it under its old id.

The second half reads ``data/model_1_project.json``, a project whose fits a version of
MODEL 1 committed itself (`tests.make_model_1_project`), at every format of MODEL 1.
"""

import hashlib
import math
from pathlib import Path
from typing import Final, Literal

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from tests import make_model_1_project as parent
from tests.longhand_project import MODEL, Project, export, make_project, run_file, save

import spectrafit as sf
from spectrafit.fitting import FitSettings, LmSettings, TrfSettings, modelled_result
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.run import fit_signal
from spectrafit.project import REGISTRY, export_parameters_csv
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash, known_under, stored_id
from spectrafit.project.recipe import Lineage, LineageError, convert_plans, lineage_of
from spectrafit.project.session import ProjectSession
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, OperationRef, PreparedSignal, RawSignal
from spectrafit.report.longhand.export import LonghandRefusedError
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import VerificationRefusedError, close_report
from spectrafit.schema import canonical_json, dump_body, parse_json

_TOLERANCE: Final = TrfSettings().convergence_tolerance

#: The solver options of the fit `old` makes here with the defaults, under the names of MODEL 1.
_OLD: dict[str, JsonValue] = {"max_iterations": 200, "solver": "trf", "tolerance": _TOLERANCE}


class OldProject(BaseModel):
    """A project whose fit of the prepared signal is stored as MODEL 1 left it.

    Attributes:
        project (Project): The project; its own MODEL 2 copy of the fit is removed.
        content_id (str): The old id of the fit result.
        plan_id (str): The operation digest of the fit step under the old option names.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    project: Project
    content_id: str
    plan_id: str


def _sha256(preimage: bytes) -> str:
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


def _put_model_1(store: ObjectStore, body: dict[str, JsonValue], version: str) -> str:
    """Store a result as a release of MODEL 1 did: under the id of its body at MODEL 1.

    Args:
        store (ObjectStore): The store.
        body (dict[str, JsonValue]): The body, with the old option names.
        version (str): The schema version of the release.

    Returns:
        str: The content id.
    """
    content_id = _sha256(b"spectrafit/content/v1\nmodelled_result\n1\n" + canonical_json(body))
    path = store.object_path(content_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope: dict[str, JsonValue] = {
        "doc_type": "modelled_result",
        "schema_version": version,
        "body": body,
    }
    path.write_bytes(canonical_json(envelope))
    return content_id


@pytest.fixture
def old(tmp_path: Path) -> OldProject:
    """Rewrite the stored fit and its kept step by the formats MODEL 1 used.

    Returns:
        OldProject: The project.
    """
    project = make_project(tmp_path)
    store, plans = project.workspace.store, project.workspace.plans
    assert store is not None
    assert plans is not None
    step = Fit(source=content_hash(project.prepared), model=MODEL)
    parameters = step.model_dump(mode="json") | {"settings": _OLD}
    epoch = str(NUMERICS_EPOCH).encode()
    preimage = b"spectrafit/plan/v1\nfit\n" + epoch + b"\n" + canonical_json(parameters)
    plan_id = _sha256(preimage)
    plan: dict[str, JsonValue] = {"format": 1, "kind": "fit", "parameters": parameters}
    name = plan_id.removeprefix("sha256:")
    left = project.root / ".spectrafit" / "plans"
    left.mkdir(parents=True)
    (left / name).with_suffix(".json").write_bytes(canonical_json(plan))
    convert_plans(left, plans)

    new = project.fit_prepared.stored
    store.object_path(content_hash(new)).unlink()
    body: dict[str, JsonValue] = {
        **dump_body(new),
        "fit_settings": _OLD,
        "operation": {"name": "fit", "digest": plan_id},
    }
    content_id = _put_model_1(store, body, "1-1-4")
    return OldProject(project=project, content_id=content_id, plan_id=plan_id)


def _tail(old: OldProject) -> str:
    return old.content_id.removeprefix("sha256:")[:12]


def _read(old: OldProject) -> ModelledResult:
    """Read the old result from the store.

    Returns:
        ModelledResult: The migrated document.
    """
    store = old.project.workspace.store
    assert store is not None
    stored = store.get(ModelledResult, old.content_id, REGISTRY)
    assert stored.migrated
    assert content_hash(stored.document) != old.content_id
    fetched = store.fetch(old.content_id, REGISTRY)
    assert isinstance(fetched, ModelledResult)
    assert stored_id(fetched) == old.content_id
    return fetched


def test_the_longhand_export_finds_an_old_result_under_its_id(old: OldProject) -> None:
    text = export(old.project, old.content_id, fit=old.project.fit_prepared.result)
    assert text.file_name == f"longhand-{_tail(old)}.py"
    ran = run_file(save(old.project, text))
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout.startswith("reproduced: the ResultDigest is ")


def test_the_report_of_an_old_result_closes_and_verifies(old: OldProject) -> None:
    project = old.project
    closed = close_report(
        project.fit_prepared.result,
        _read(old),
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
    )
    assert [file.relative for file in closed.files] == [f"verification/verify-{_tail(old)}.py"]


@pytest.mark.parametrize("which", ["none", "unknown", "another document"])
def test_an_id_that_is_not_the_old_results_is_refused(old: OldProject, which: str) -> None:
    project = old.project
    body = ModelledResult.model_validate(dump_body(_read(old)))
    given = {
        "none": content_hash(body),
        "unknown": "sha256:" + "0" * 64,
        "another document": content_hash(project.fit_raw.stored),
    }[which]
    with pytest.raises(VerificationRefusedError, match="not committed"):
        close_report(
            project.fit_prepared.result,
            known_under(body, given),
            project=project.project,
            workspace=project.workspace,
            ledger=project.ledger,
            sources=project.sources,
        )


def test_both_report_doors_take_an_old_target(old: OldProject) -> None:
    """The notebook functions name the fit by its old id, model and renamed settings."""
    session = sf.open_project(old.project.root)
    source = LonghandSource.model_validate(
        {"path": "data/fe_k.dat", "options": old.project.sources[0].options}
    )
    text = sf.export_longhand(
        target=old.content_id,
        sources=(source,),
        model=MODEL,
        settings=TrfSettings(),
        project=session,
    )
    assert _tail(old) in str(text)
    files = sf.close_report(
        target=old.content_id,
        sources=(source,),
        model=MODEL,
        settings=TrfSettings(),
        project=session,
    )
    assert f"verify-{_tail(old)}.py" in str(files)


def test_the_csv_names_the_id_the_result_is_stored_under(old: OldProject) -> None:
    result = _read(old)
    rows = export_parameters_csv(result).splitlines()[1:]
    assert rows
    assert all(f",{old.content_id}," in row for row in rows)
    fresh = old.project.fit_raw.stored
    assert f",{content_hash(fresh)}," in export_parameters_csv(fresh)


def test_the_recipe_of_an_old_result_is_read_from_its_kept_step(old: OldProject) -> None:
    found = lineage_of(_read(old), old.project.workspace)
    assert isinstance(found, Lineage)
    fit = found.recipe.steps[-1]
    assert (fit.kind, fit.parameters["settings"]) == (
        "fit",
        {"kind": "trf", "iteration_limit": 200, "convergence_tolerance": _TOLERANCE},
    )


def test_committing_an_old_result_again_says_why_it_cannot_and_keeps_it(old: OldProject) -> None:
    """It is not called irreproducible: only the recorded names differ, not the numbers."""
    session = sf.open_project(old.project.root)
    with pytest.raises(LineageError, match="recorded with other names for its solver options"):
        sf.commit(target=old.content_id, project=session)
    assert session.runs.entries()[-1].status == "broken_lineage"
    assert session.store.get(ModelledResult, old.content_id, REGISTRY).migrated


def test_an_altered_old_step_is_still_refused(old: OldProject) -> None:
    """The digest is checked over the parameters as written, before any name is changed."""
    plans = old.project.workspace.plans
    assert plans is not None
    path = plans.store.object_path(old.plan_id)
    kept = parse_json(path.read_bytes())
    assert isinstance(kept, dict)
    body = kept["body"]
    assert isinstance(body, dict)
    parameters = body["parameters"]
    assert isinstance(parameters, dict)
    parameters["settings"] = _OLD | {"max_iterations": 201}
    path.write_bytes(canonical_json(kept))
    with pytest.raises(LineageError, match="does not match its digest"):
        plans.get(old.plan_id)


type FitName = Literal["lm", "trf"]

_DATA: Final = Path(__file__).parent / "data" / "model_1_project.json"
_HISTORY: Final = Path(__file__).parent / "golden" / "schema_history"
_JSON: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])

#: The settings each committed fit ran with, under the names of today; ``trf`` ran with the
#: defaults of that release, whose tolerance was 1e-8, looser than today's.
_SETTINGS: Final[dict[FitName, FitSettings]] = {
    "trf": TrfSettings(convergence_tolerance=1e-8),
    "lm": LmSettings(iteration_limit=150, convergence_tolerance=1e-9),
}


class ParentBundle(BaseModel):
    """What `tests.make_model_1_project` wrote under a version of MODEL 1.

    Attributes:
        raw (str): The id of the raw signal.
        binned (str): The id of the binned signal.
        fits (dict[FitName, str]): The id of each committed fit by its solver.
        files (dict[str, str]): The text of every project file by its path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw: str
    binned: str
    fits: dict[FitName, str]
    files: dict[str, str]


_PARENT: Final = ParentBundle.model_validate_json(_DATA.read_bytes())


def _unpacked(folder: Path) -> ProjectSession:
    """Write the project the older release left, bring it up to date and open it.

    Args:
        folder (Path): A fresh folder.

    Returns:
        ProjectSession: The bound project.
    """
    for name, text in _PARENT.files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    sf.init_project(folder)
    return sf.open_project(folder)


def _committed_body(session: ProjectSession, name: FitName) -> dict[str, JsonValue]:
    """Read the stored body of a committed fit as the older release wrote it.

    Returns:
        dict[str, JsonValue]: The body, before any migration.
    """
    envelope = _JSON.validate_json(session.store.object_path(_PARENT.fits[name]).read_bytes())
    assert envelope["schema_version"] == "1-1-4"
    return _JSON.validate_python(envelope["body"])


def _refitted_body(session: ProjectSession, name: FitName) -> dict[str, JsonValue]:
    """Fit the same signal here and write the body as the older release would have.

    A close compares every bit, and a fit repeats its bits within one platform class alone.
    In the class that wrote the project this is the committed body itself; elsewhere it
    differs from it in the last digits only, which
    `test_a_fit_made_here_is_what_the_older_release_committed` checks.

    Returns:
        dict[str, JsonValue]: The body, with the old option names and without the verdict on
            correlated residuals, which no format before 2-0-0 has.
    """
    committed = _read_fit(session, name)
    signal = session.fetch(committed.parents[0])
    assert isinstance(signal, RawSignal | PreparedSignal)
    again = modelled_result(
        fit_signal(signal, parent.MODEL, _SETTINGS[name]),
        parents=committed.parents,
        operation=OperationRef(name="fit", digest=committed.operation.digest),
        parent_conditions=(signal.conditions,),
    )
    body = dump_body(again)
    assert body.pop("residual_correlation") is not None
    return body | {"fit_settings": _committed_body(session, name)["fit_settings"]}


def _read_fit(session: ProjectSession, name: FitName) -> ModelledResult:
    """Read a committed fit under its old id.

    Returns:
        ModelledResult: The migrated document.
    """
    stored = session.store.get(ModelledResult, _PARENT.fits[name], REGISTRY)
    assert stored.migrated
    return stored.document


def _at_version(body: dict[str, JsonValue], version: str) -> dict[str, JsonValue]:
    """Keep the fields a release of an older format knew, and check them by its schema.

    Args:
        body (dict[str, JsonValue]): The body at 1-1-4.
        version (str): The older format.

    Returns:
        dict[str, JsonValue]: The body that release would have written.
    """
    schema = _JSON.validate_json((_HISTORY / f"modelled_result-{version}.schema.json").read_bytes())
    properties = _JSON.validate_python(schema["properties"])
    known = _JSON.validate_python(_JSON.validate_python(properties["body"])["properties"])
    kept = {name: value for name, value in body.items() if name in known}
    Draft202012Validator(schema).validate(
        {"doc_type": "modelled_result", "schema_version": version, "body": kept}
    )
    return kept


def _leaves(value: JsonValue, path: str = "") -> dict[str, JsonValue]:
    """Flatten a JSON value to its leaves by path.

    Returns:
        dict[str, JsonValue]: The leaves.
    """
    if isinstance(value, dict):
        items = [(str(key), item) for key, item in value.items()]
    elif isinstance(value, list):
        items = [(str(index), item) for index, item in enumerate(value)]
    else:
        return {path: value}
    return {leaf: v for key, item in items for leaf, v in _leaves(item, f"{path}/{key}").items()}


def _source() -> LonghandSource:
    return LonghandSource.model_validate({"path": parent.DATA, "options": parent.OPTIONS})


@pytest.mark.parametrize("name", ["lm", "trf"])
def test_a_fit_an_older_release_committed_reads_under_its_id(tmp_path: Path, name: FitName) -> None:
    """Every value is the committed one, the options have today's names, the file is untouched."""
    session = _unpacked(tmp_path)
    path = session.store.object_path(_PARENT.fits[name])
    before = path.read_bytes()
    document = _read_fit(session, name)
    body = _committed_body(session, name)
    renamed = _SETTINGS[name].model_dump(mode="json")
    assert parse_json(canonical_json(dump_body(document))) == body | {"fit_settings": renamed}
    assert document.solver == name
    assert path.read_bytes() == before
    with pytest.raises(LineageError, match=r"earlier calculation \(numerics epoch 3, now \d+\)"):
        lineage_of(document, session.workspace)


@pytest.mark.parametrize("name", ["lm", "trf"])
def test_a_fit_made_here_is_what_the_older_release_committed(tmp_path: Path, name: FitName) -> None:
    """The same fields and words, and every number to 1e-6 of it, on any platform.

    The uncertainties are the exception. The older release took the derivative by the peak position
    with a step of the position's size, 0.043 of an axis unit for this peak at 7120 of width 2.5;
    its relative error is at most the square of the step over the width, 3.0e-4, and
    the step now taken from the peak width removed it. An entry of a covariance is compared relative
    to the two standard errors.
    """
    session = _unpacked(tmp_path)
    made = _leaves(parse_json(canonical_json(_refitted_body(session, name))))
    kept = _leaves(_committed_body(session, name))
    assert made.keys() == kept.keys()
    numbers = {path for path, value in kept.items() if type(value) in {int, float}}
    assert {p: v for p, v in made.items() if p not in numbers} == {
        p: v for p, v in kept.items() if p not in numbers
    }
    moved = {path for path in numbers if path.startswith("/uncertainty/")}
    assert {p: made[p] for p in numbers - moved} == pytest.approx(
        {p: kept[p] for p in numbers - moved}, rel=1e-6, abs=1e-12
    )
    old_step_error = (7120.0 * math.ulp(1.0) ** (1 / 3) / 2.49) ** 2
    for path in moved:
        new, old = made[path], kept[path]
        assert isinstance(new, int | float)
        assert isinstance(old, int | float)
        size = abs(old)
        if "/matrix/" in path:
            matrix, row, column = path.rsplit("/", 2)
            diagonal = [kept[f"{matrix}/{k}/{k}"] for k in (row, column)]
            size = math.sqrt(math.prod(float(str(value)) for value in diagonal))
        assert abs(new - old) <= max(old_step_error * size, 1e-12), path


@pytest.mark.parametrize(
    ("name", "version"),
    [
        *(("trf", f"1-0-{n}") for n in (5, 6)),
        *(("trf", f"1-1-{n}") for n in range(5)),
    ],
)
def test_a_committed_fit_of_every_format_with_settings_closes_and_exports(
    tmp_path: Path, name: FitName, version: str
) -> None:
    """Both report doors name the files after the old id and the files reproduce the fit."""
    session = _unpacked(tmp_path)
    body = _at_version(_refitted_body(session, name), version)
    target = _put_model_1(session.store, body, version)
    tail = target.removeprefix("sha256:")[:12]
    text = sf.export_longhand(
        target=target,
        sources=(_source(),),
        model=parent.MODEL,
        settings=_SETTINGS[name],
        project=session,
    )
    assert text.file_name == f"longhand-{tail}.py"
    (tmp_path / "longhand").mkdir()
    script = tmp_path / "longhand" / text.file_name
    script.write_text(text.text, encoding="utf-8")
    ran = run_file(script)
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout.startswith("reproduced: the ResultDigest is ")
    sf.close_report(
        target=target,
        sources=(_source(),),
        model=parent.MODEL,
        settings=_SETTINGS[name],
        project=session,
    )
    assert (tmp_path / "verification" / f"verify-{tail}.py").is_file()


def test_a_fit_of_a_signal_prepared_under_an_earlier_epoch_is_refused_by_name(
    tmp_path: Path,
) -> None:
    """This version may prepare the signal otherwise, so neither door says the fit is the same.

    The fit of the raw signal above has no kept step before it and still closes.
    """
    session = _unpacked(tmp_path)
    body = _at_version(_refitted_body(session, "lm"), "1-1-4")
    target = _put_model_1(session.store, body, "1-1-4")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    for door in (sf.export_longhand, sf.close_report):
        with pytest.raises(LineageError, match="numerics epoch 3") as refused:
            door(
                target=target,
                sources=(_source(),),
                model=parent.MODEL,
                settings=_SETTINGS["lm"],
                project=session,
            )
        assert "delete" not in str(refused.value)
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("version", ["1-0-1", "1-0-2", "1-0-3", "1-0-4"])
def test_a_fit_stored_without_its_settings_reads_and_is_refused_as_before(
    tmp_path: Path, version: str
) -> None:
    """Formats before 1-0-5 record no settings, so no report can show the fit is the same.

    A version of MODEL 1 refuses the same documents in the same words.
    """
    session = _unpacked(tmp_path)
    body = _at_version(_refitted_body(session, "trf"), version)
    target = _put_model_1(session.store, body, version)
    document = session.store.get(ModelledResult, target, REGISTRY).document
    assert parse_json(canonical_json(dump_body(document))) == body
    assert document.fit_settings is None
    reason = "the fit result is not the one the stored result was made from"
    with pytest.raises(LonghandRefusedError, match=reason):
        sf.export_longhand(target=target, sources=(_source(),), model=parent.MODEL, project=session)
    with pytest.raises(VerificationRefusedError, match=reason):
        sf.close_report(target=target, sources=(_source(),), model=parent.MODEL, project=session)
