"""`sf show result` beside stored results that cannot be read, in every door.

A stored result is damaged when its file is missing, cut off or changed, when another valid
object stands in its place, when its type has another name, or when a signal it was fitted from
is damaged. Whatever happened to it, the command line, Python and an agent get the same: the
newest result is never replaced by an older one, a name that may mean a damaged result is
refused, and every shown result says how many others cannot be read.
"""

import functools
import json
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from tests.test_settings_state import _bare_logging
from tests.test_show_result import MODEL, OPTIONS, _bound, _peak, _show, _write_csv
from tests.test_show_result_repairs import _fit, _joint, _object, _project

from spectrafit import _facade as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.mcp import build_server
from spectrafit.notebook._render import _short, stored_fit_view
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import ModelledResult, PreparedSignal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.show.result_step import StoredFit, UnreadableResultError
from spectrafit.steps.paths import PathPolicy, ProjectPath

pytestmark = [
    pytest.mark.anyio,
]

type Damage = Literal["deleted", "cut off", "altered", "another object", "another type"]
DAMAGES: Final[tuple[Damage, ...]] = (
    "deleted",
    "cut off",
    "altered",
    "another object",
    "another type",
)
ONE: Final = "1 stored result of this project cannot be read (missing or damaged)"
TWO: Final = "2 stored results of this project cannot be read (missing or damaged)"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _no_project_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)


def _damage(root: Path, content_id: str, damage: Damage) -> None:
    """Damage a stored result.

    Args:
        root (Path): The project folder.
        content_id (str): The result.
        damage (Damage): What happens to its file; the last two leave a file that ends like a
            whole object of another type.
    """
    stored = _object(root, content_id)
    data = stored.read_bytes()
    match damage:
        case "deleted":
            stored.unlink()
        case "cut off":
            stored.write_bytes(data[:100])
        case "altered":
            stored.write_bytes(data.replace(b'"a.u."', b'"b.u."', 1))
        case "another object":
            (signal, *_) = (
                path
                for path in stored.parents[1].rglob("*.json")
                if b'"doc_type":"raw_signal"' in path.read_bytes()
            )
            stored.write_bytes(signal.read_bytes())
        case "another type":
            changed = data.replace(b'"doc_type":"modelled_result"', b'"doc_type":"derived_table"')
            assert changed != data
            stored.write_bytes(changed)


@functools.lru_cache(maxsize=1)
def _server(root: Path) -> FastMCP:
    """Build the server of a project once; every call reads the files again.

    Args:
        root (Path): The project folder.

    Returns:
        FastMCP: The server.
    """
    return build_server(project=open_project(root, policy=PathPolicy.STRICT))


async def _by_agent(root: Path, target: str) -> StoredFit | str:
    """Call the tool of the agent door.

    Args:
        root (Path): The project folder.
        target (str): The target; empty for none.

    Returns:
        StoredFit | str: The result, or the text of the refusal.
    """
    async with Client(_server(root), mode="auto") as client:
        try:
            answer = await client.call_tool("show_result", {"step": {"target": target}})
        except ToolError as error:
            return str(error)
    return StoredFit.model_validate(answer.structured_content)


async def _refused(root: Path, capsys: pytest.CaptureFixture[str], target: str = "") -> str:
    """Require that all doors refuse a target with the same words and show nothing.

    Args:
        root (Path): The project folder.
        capsys (pytest.CaptureFixture[str]): Reads the output.
        target (str): The target; empty for none.

    Returns:
        str: The refusal.
    """
    args = ("--target", target) if target else ()
    with pytest.raises(UnreadableResultError) as refusal:
        sf.result(target=target, project=_bound(root))
    for form in ((), ("--json",)):
        code, out, err = _show(root, capsys, *args, *form)
        assert (code, out) == (codes.IO_ERROR, "")
        assert str(refusal.value) in err
    assert await _by_agent(root, target) == str(refusal.value)
    return str(refusal.value)


async def _shown(
    root: Path, capsys: pytest.CaptureFixture[str], content_id: str, target: str = ""
) -> tuple[StoredFit, str, str]:
    """Require that all doors show the same result.

    Args:
        root (Path): The project folder.
        capsys (pytest.CaptureFixture[str]): Reads the output.
        content_id (str): The result that is meant.
        target (str): The target; empty for none.

    Returns:
        tuple[StoredFit, str, str]: The result as JSON holds it, and the text on standard output
            and standard error of the command without ``--json``.
    """
    args = ("--target", target) if target else ()
    code, out, _ = _show(root, capsys, *args, "--json")
    assert code == 0
    shown = StoredFit.model_validate_json(out)
    assert shown.content_id == content_id
    in_python = sf.result(target=target, project=_bound(root))
    assert StoredFit.model_validate_json(in_python.model_dump_json()) == shown
    assert await _by_agent(root, target) == shown
    with pytest.MonkeyPatch.context() as patch:
        _bare_logging(patch)
        code, out, err = _show(root, capsys, *args)
    assert code == 0
    assert out.splitlines()[1 : len(shown.lines()) + 1] == shown.lines()
    in_notebook = [row.text for row in stored_fit_view(in_python).rows]
    assert in_notebook[: len(shown.lines())] == [_short(line) for line in shown.lines()]
    return shown, out, err


def _two_columns(root: Path) -> tuple[ProjectSession, tuple[str, str]]:
    """Fit both columns of a file without a header, which one name means.

    Args:
        root (Path): The project folder.

    Returns:
        tuple[ProjectSession, tuple[str, str]]: The project, and the two results in the order
            they were stored.
    """
    init_project(root)
    _write_csv(root, "bare.csv", [("u", _peak(7110.0, 6)), ("v", _peak(7111.0, 7))])
    text = (root / "bare.csv").read_text(encoding="utf-8").split("\n", 1)[1]
    (root / "bare.csv").write_text(text, encoding="utf-8")
    session = _bound(root)
    options = ColumnsOptions(table=TableFormat(delimiter=","), axis_unit="eV", value_unit="a.u.")
    read = sf.read(path=ProjectPath.model_validate("bare.csv"), options=options, project=session)
    first, second = (_fit(session, source) for source in read.content_ids)
    return session, (first, second)


# The newest result


@pytest.mark.parametrize("damage", DAMAGES)
async def test_a_damaged_newest_result_is_refused_in_every_door(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: Damage
) -> None:
    session = _project(tmp_path, "a", "b")
    older, newest = _fit(session, "a"), _fit(session, "b")
    _damage(tmp_path, newest, damage)
    with pytest.raises(UnreadableResultError):
        sf.result(project=session)
    for target in ("", "b", "b.csv", "nothing"):
        said = await _refused(tmp_path, capsys, target)
        assert newest in said
        assert f"sf show result --target {older}" in said
    assert newest in await _refused(tmp_path, capsys, newest)


# An older result


@pytest.mark.parametrize("damage", DAMAGES)
async def test_every_shown_result_says_that_an_older_one_cannot_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: Damage
) -> None:
    session = _project(tmp_path, "a", "b")
    older, newest = _fit(session, "a"), _fit(session, "b")
    _damage(tmp_path, older, damage)
    for target in ("", "b", newest):
        shown, out, err = await _shown(tmp_path, capsys, newest, target)
        assert (shown.unreadable_results, shown.stored_results) == (1, 1)
        assert ONE in out.splitlines()
        assert older not in out
        assert (older in err) is (target != newest)
    assert older in await _refused(tmp_path, capsys, "a")


@pytest.mark.parametrize("damage", DAMAGES)
async def test_an_older_damaged_fit_of_the_same_signal_does_not_hide_the_newest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: Damage
) -> None:
    session = _project(tmp_path, "a", "b")
    older = _fit(session, "a", MODEL.model_copy(update={"components": MODEL.components[1:]}))
    newest = _fit(session, "a")
    _damage(tmp_path, older, damage)
    shown, out, _ = await _shown(tmp_path, capsys, newest, "a")
    assert (shown.unreadable_results, shown.stored_results) == (1, 1)
    assert ONE in out.splitlines()


async def test_the_count_holds_every_result_that_cannot_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b", "c")
    lost = [_fit(session, "a"), _fit(session, "b")]
    newest = _fit(session, "c")
    shown, out, err = await _shown(tmp_path, capsys, newest)
    assert (shown.unreadable_results, shown.stored_results) == (0, 3)
    assert "cannot be read" not in out + err
    for content_id, damage in zip(lost, ("deleted", "another object"), strict=True):
        _damage(tmp_path, content_id, damage)
    shown, out, err = await _shown(tmp_path, capsys, newest)
    assert (shown.unreadable_results, shown.stored_results) == (2, 1)
    assert TWO in out.splitlines()
    assert all(content_id in err for content_id in lost)


async def test_a_result_whose_signal_is_damaged_counts_as_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    older, newest = _fit(session, "a"), _fit(session, "b")
    fitted = session.fetch(older)
    assert isinstance(fitted, ModelledResult)
    (signal,) = fitted.parents
    _object(tmp_path, signal).unlink()
    for target in ("", "b", newest):
        shown, _, _ = await _shown(tmp_path, capsys, newest, target)
        assert shown.unreadable_results == 1
    assert older in await _refused(tmp_path, capsys, "a")


async def test_a_damaged_signal_that_was_stored_is_no_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The log says which step made the lost object: a mask makes no result of a fit."""
    session = _project(tmp_path, "a")
    fitted = _fit(session, "a")
    (source,) = sf.read(
        path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=session
    ).content_ids
    regions = Ranges(ranges=(XRange(lo=7100.0, hi=7101.95),))
    preview = sf.mask(source=source, methods=(regions,), reason="edge", project=session)
    assert isinstance(preview.signal, PreparedSignal)
    prepared = session.store.put(preview.signal)
    sf.commit(target=prepared, project=session)
    for damaged in (False, True):
        if damaged:
            _object(tmp_path, prepared).unlink()
        shown, _, err = await _shown(tmp_path, capsys, fitted)
        assert (shown.unreadable_results, err) == (0, "")


# A name that may mean the damaged result


@pytest.mark.parametrize("damage", DAMAGES)
async def test_a_damaged_newer_result_of_another_signal_does_not_block_a_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: Damage
) -> None:
    session = _project(tmp_path, "a", "b")
    meant, newest = _fit(session, "a"), _fit(session, "b")
    _damage(tmp_path, newest, damage)
    for target in ("a", "a.csv"):
        shown, out, err = await _shown(tmp_path, capsys, meant, target)
        assert (shown.unreadable_results, shown.stored_results) == (1, 1)
        assert ONE in out.splitlines()
        assert newest in err
    assert newest in await _refused(tmp_path, capsys, "b")


async def test_a_damaged_joint_fit_blocks_the_names_of_its_spectra_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b", "c")
    fits = {name: _fit(session, name) for name in ("a", "b", "c")}
    joint = _joint(session, "b", "c")
    _damage(tmp_path, joint, "deleted")
    await _shown(tmp_path, capsys, fits["a"], "a")
    for name in ("b", "c"):
        said = await _refused(tmp_path, capsys, name)
        assert joint in said
        assert f"sf show result --target {fits[name]}" in said


async def test_a_damaged_newer_fit_of_the_same_signal_is_not_replaced_by_the_older(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    older = _fit(session, "a", MODEL.model_copy(update={"components": MODEL.components[1:]}))
    newer, last = _fit(session, "a"), _fit(session, "b")
    _damage(tmp_path, newer, "deleted")
    said = await _refused(tmp_path, capsys, "a")
    assert newer in said
    assert f"sf show result --target {older}" in said
    await _shown(tmp_path, capsys, last, "b")


async def test_a_newer_lost_result_that_nobody_knows_blocks_every_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    _fit(session, "a")
    newest = _fit(session, "b")
    (tmp_path / ".spectrafit" / "operations.jsonl").unlink()
    _damage(tmp_path, newest, "deleted")
    assert newest in await _refused(tmp_path, capsys, "a")


@pytest.mark.parametrize("damage", DAMAGES)
async def test_a_name_of_two_signals_is_refused_when_one_result_is_damaged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: Damage
) -> None:
    _, (older, newest) = _two_columns(tmp_path)
    _damage(tmp_path, older, damage)
    said = await _refused(tmp_path, capsys, "bare.csv")
    assert older in said
    assert f"sf show result --target {newest}" in said
    shown, _, _ = await _shown(tmp_path, capsys, newest, newest)
    assert shown.unreadable_results == 1


async def test_a_damaged_single_fit_is_not_replaced_by_the_joint_fit_of_its_signal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    single, joint = _fit(session, "a"), _joint(session, "a", "b")
    _damage(tmp_path, single, "deleted")
    said = await _refused(tmp_path, capsys, "a")
    assert single in said
    assert joint in said
    shown, _, _ = await _shown(tmp_path, capsys, joint, "b")
    assert shown.unreadable_results == 1


async def test_a_lost_result_that_no_line_of_the_log_made_may_be_any_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    older, newest = _fit(session, "a"), _fit(session, "b")
    (tmp_path / ".spectrafit" / "operations.jsonl").unlink()
    _damage(tmp_path, older, "deleted")
    assert older in await _refused(tmp_path, capsys, "b")
    shown, _, _ = await _shown(tmp_path, capsys, newest)
    assert shown.unreadable_results == 1


@pytest.mark.parametrize("signal_lost", [False, True])
async def test_a_lost_fit_of_an_earlier_content_of_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, signal_lost: bool
) -> None:
    """A file read again after a change is one signal; with the old signal lost, nobody can tell."""
    session = _project(tmp_path, "a")
    (source,) = sf.find_documents(doc_type="raw_signal", project=session).documents
    older = _fit(session, "a")
    _write_csv(tmp_path, "a.csv", [("a", _peak(7108.0, 9))])
    read = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=session)
    newest = _fit(session, read.content_ids[0])
    _damage(tmp_path, older, "deleted")
    if signal_lost:
        _object(tmp_path, source.content_id).unlink()
        assert older in await _refused(tmp_path, capsys, "a")
    else:
        shown, _, _ = await _shown(tmp_path, capsys, newest, "a")
        assert shown.unreadable_results == 1


# The names of the spectra


async def test_the_notes_of_a_joint_fit_name_each_spectrum_by_label_and_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    joint = _joint(_project(tmp_path, "a", "b"), "a", "b")
    shown, out, _ = await _shown(tmp_path, capsys, joint)
    spectra = [line for line in out.splitlines() if line.startswith(("  s0 (", "  s1 ("))]
    assert sorted(line.split("(")[1].split(")")[0] for line in spectra) == [
        "'a' from a.csv",
        "'b' from b.csv",
    ]
    assert set(spectra) <= set(shown.notes)
    assert "content id" not in "\n".join(shown.notes)
    assert "content id" not in json.dumps(shown.model_dump(mode="json")["notes"])


async def test_a_spectrum_without_a_label_keeps_its_id_in_the_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The file alone would name both columns alike."""
    session, _ = _two_columns(tmp_path)
    ids = tuple(
        document.content_id
        for document in sf.find_documents(doc_type="raw_signal", project=session).documents
    )
    fitted = sf.joint(sources=ids, model=MODEL, project=session)
    assert fitted.result_id is not None
    sf.commit(target=fitted.result_id, project=session)
    shown, _, _ = await _shown(tmp_path, capsys, fitted.result_id)
    assert "\n".join(shown.notes).count("content id") == np.size(ids)
