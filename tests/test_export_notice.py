"""An export that carries notes says so once, and nothing else about it changes.

The exports are found in the code, as in ``tests/test_annotation_log_formats.py``: each one that
carries the annotation log is made here and must give the notice exactly once. A second search
finds every function that takes the log for an export, whatever its name is, and fails for one
that does not tell of the notes.
"""

import ast
import asyncio
import contextlib
import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from fastmcp import Client, FastMCP
from pydantic import BaseModel, JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.longhand_project import make_project
from tests.test_annotation_log_exports import AWKWARD, _filled, _note
from tests.test_annotation_log_formats import (
    _EXCUSED,
    CASES,
    FOUND,
    SOURCE,
    Bench,
    _two_pixels,
    bench,
)
from tests.test_prep_2d_export import _full
from tests.test_project_collections import LOCK, rev
from tests.test_recipe_doors import _fresh_project
from tests.test_report_verify import _close_over_mcp, _door_step

import spectrafit as sf
from spectrafit.cli import app, run_cli
from spectrafit.errors import warnings_on_stderr
from spectrafit.fitting.map_fit import map_fit_csv
from spectrafit.mcp import build_server
from spectrafit.mcp._adapter import _Bounds
from spectrafit.mcp._bounds import ResultCache
from spectrafit.modules.map_export import map_to_long, map_to_nexus
from spectrafit.notebook import install
from spectrafit.project import AnnotationLog
from spectrafit.project.annotation_export import (
    NOTICE_LOGGER,
    log_bytes,
    notices_heard,
    tell_of_notes,
)
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.recipe_views import RecipeForm, RecipeViewError
from spectrafit.project.session import PROJECT_ENV, STATE_FOLDER, ProjectSession, open_project
from spectrafit.steps import registered_steps
from spectrafit.steps.paths import PathPolicy

__all__ = ["bench"]


_TREE: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
REPO: Final = Path(__file__).resolve().parents[1]
STARTS: Final = "this export carries the annotation log of the project: "
"""How the notice begins; it stands once in the output of a door."""

CARRIERS: Final = frozenset({"log_bytes", "log_comments", "log_lines"})
"""The functions that hand the log to an export and say nothing by themselves."""

TOLD_ELSEWHERE: Final = {
    "project/annotation_export.py::log_comments": "a carrier itself",
    "project/annotation_export.py::log_lines": "a carrier itself",
    "project/snapshots.py::TakeSnapshot.run": "a plan; check_written tells after the commit",
    "report/bundle.py::bundle_contents": "the bytes only; write_bundle and check_written tell",
    "report/verify.py::_log_of": "read for close_report, which tells, and for the plan of the step",
}
"""The functions that take the log and tell nothing, each with the reason."""

NOTED: Final = {
    "map_fit_csv": "7710bbfe5387fd6bd9351c3513c59ce0c53ae6d917e79fb7536d7c26d63349af",
    "map_to_long": "aab8f93d4d7f229d81a7585a9aab1d3f0dca008c782f7ce8ed5d76be3905a74a",
    "map_to_nexus": "5634b3179d11b5342a112fd3b6c8f1cf6cafdf2870d4aa4aed13113183fbfa5e",
    "toml": "683e1018855780962f8d43ce35f7748948a9d810859e5a8e731329ed8ad2563f",
    "python": "bb4f25c8f169c69be33bb70c450fcf94e89a5ab07544e301748adb07162035c7",
    "mcp": "62a69d3791e0e7e120f19566cb45bb37ce36d75442582e966b5df50f36dfa8c1",
    "graph": "e1478987b75fdb45166890fe9c5a1083bf79537983d14e049238db8b6285210b",
}
"""SHA-256 of exports with notes. The notice is told beside an export and changes no byte of it."""


def _told(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Take the notices logged since the last call.

    Args:
        caplog (pytest.LogCaptureFixture): The log.

    Returns:
        list[str]: Their texts.
    """
    told = [r.getMessage() for r in caplog.records if r.name == NOTICE_LOGGER.name]
    caplog.clear()
    return told


def _counts(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [text.removeprefix(STARTS).partition(" out")[0] for text in _told(caplog)]


@pytest.mark.structural
@pytest.mark.parametrize("name", sorted(FOUND - _EXCUSED))
def test_every_export_in_the_code_that_carries_notes_says_so_once(
    name: str, bench: Bench, caplog: pytest.LogCaptureFixture
) -> None:
    assert name in CASES, f"{name} is a new export: give it the log, the notice and a case"
    CASES[name](bench)
    (told,) = _told(caplog)
    assert told.startswith(STARTS + "7 notes go out with it")
    assert "names and sample data" in told
    for word in ("anselm", "Müller", "Grüße", "11" * 32, "plain", str(bench.folder)):
        assert word not in told


def _silent(root: Path) -> set[str]:
    """Find the functions that take the log for an export and do not tell of its notes.

    Args:
        root (Path): The package folder.

    Returns:
        set[str]: ``<module path>::<name>``, a method as ``<class>.<name>``.
    """
    found: set[str] = set()
    for path in root.rglob("*.py"):
        body = ast.parse(path.read_text(encoding="utf-8")).body
        named: list[tuple[str, ast.stmt]] = [(getattr(node, "name", ""), node) for node in body]
        for node in body:
            if isinstance(node, ast.ClassDef):
                named.remove((node.name, node))
                named += [(f"{node.name}.{getattr(item, 'name', '')}", item) for item in node.body]
        for name, node in named:
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            if used & CARRIERS and "tell_of_notes" not in used:
                found.add(f"{path.relative_to(root).as_posix()}::{name}")
    return found


@pytest.mark.structural
def test_no_function_takes_the_log_for_an_export_without_the_notice(tmp_path: Path) -> None:
    """A planted function and a planted method are found, so the search is no empty one."""
    assert _silent(SOURCE) == TOLD_ELSEWHERE.keys()
    (tmp_path / "planted.py").write_text(
        "def odd(log): return log_bytes(log)\n"
        "def good(log): tell_of_notes(log_bytes(log).decode())\n"
        "class Odd:\n    def run(self, log): return annotation_export.log_lines(log)\n"
    )
    assert _silent(tmp_path) == {"planted.py::odd", "planted.py::Odd.run"}


@pytest.mark.parametrize(
    ("notes", "said"),
    [(0, []), (1, ["1 note goes"]), (2, ["2 notes go"])],
)
def test_the_notice_counts_the_notes(
    notes: int, said: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    for minute in range(notes):
        log.append(_note('"doc_type":"annotation"\n"doc_type":"annotation"', minute))
    map_fit_csv(_two_pixels(), annotations=log)
    assert _counts(caplog) == said


def test_a_withdrawn_note_counts_and_its_withdrawal_does_not(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    assert len(log.read()) == len(AWKWARD) + 1
    tell_of_notes(log_bytes(log).decode())
    assert _counts(caplog) == [f"{len(AWKWARD)} notes go"]
    map_fit_csv(_two_pixels())
    assert _told(caplog) == []


@pytest.fixture
def noted(tmp_path: Path) -> tuple[ProjectSession, str]:
    """Make a project with a lockfile, one smoothed signal and the awkward notes.

    Args:
        tmp_path (Path): A fresh folder.

    Returns:
        tuple[ProjectSession, str]: The project and the content id of the signal.
    """
    session, ids = _fresh_project(tmp_path, "project")
    (session.project.root / "uv.lock").write_text(LOCK)
    _filled(session.annotations.path)
    return session, rev(session, ids["a"], 3)


def _sha(made: str | bytes) -> str:
    return hashlib.sha256(made if isinstance(made, bytes) else made.encode()).hexdigest()


def test_an_export_with_notes_is_byte_for_byte_the_one_before_the_notice(
    noted: tuple[ProjectSession, str],
) -> None:
    session, target = noted
    log = session.annotations
    made = {
        "map_fit_csv": _sha(map_fit_csv(_two_pixels(), annotations=log)),
        "map_to_long": _sha(map_to_long(_full(1), annotations=log)),
        "map_to_nexus": _sha(map_to_nexus(_full(1), annotations=log)),
    }
    forms: tuple[RecipeForm, ...] = ("toml", "python", "mcp", "graph")
    for form in forms:
        made[form] = _sha(sf.recipe_export(target=target, to=form, project=session).text)
    assert made == NOTED


def test_a_refused_export_says_nothing(
    noted: tuple[ProjectSession, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session, target = noted
    monkeypatch.setattr("spectrafit.project.recipe_step.MAX_TOML_BYTES", 10)
    with pytest.raises(RecipeViewError):
        sf.recipe_export(target=target, project=session)
    assert _told(caplog) == []


def _sf(root: Path, *words: str) -> "subprocess.CompletedProcess[str]":
    argv = (sys.executable, "-I", "-m", "spectrafit", "project", *words, "--project", str(root))
    done = subprocess.run(  # noqa: S603  fixed argv
        argv, cwd=REPO, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return done


def test_sf_says_it_once_on_standard_error(noted: tuple[ProjectSession, str]) -> None:
    session, target = noted
    root = session.project.root
    text = sf.recipe_export(target=target, project=session).text
    shown = _sf(root, "recipe-export", f"--target={target}")
    assert shown.stdout.rstrip("\n") == text.rstrip("\n")
    assert shown.stderr.count(STARTS) == 1
    as_json = _sf(root, "recipe-export", f"--target={target}", "--json")
    assert STARTS not in as_json.stdout
    assert json.loads(as_json.stdout) == {"text": text}
    assert as_json.stderr.count(STARTS) == 1


def test_a_snapshot_says_it_when_it_is_written_and_stores_nothing_of_it(
    noted: tuple[ProjectSession, str],
) -> None:
    session, target = noted
    root = session.project.root
    words = ("snapshot", "--name=noted", f"--revisions={json.dumps([target])}")
    assert STARTS not in _sf(root, *words, "--dry-run").stderr
    done = _sf(root, *words, "--yes")
    assert (done.stdout.count(STARTS), done.stderr.count(STARTS)) == (0, 1)
    files = [path for path in root.rglob("*") if path.is_file()]
    assert any(
        path.name == "annotations.jsonl" and STATE_FOLDER not in path.parts for path in files
    )
    assert not [path for path in files if STARTS.encode() in path.read_bytes()]


def test_a_project_without_a_note_exports_in_silence(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    done = _sf(session.project.root, "recipe-export", f"--target={rev(session, ids['a'], 3)}")
    assert done.stderr == ""


def test_a_closed_report_says_it_once_from_the_command_line_and_mcp(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both forms are written, planned first and committed then: still one notice per door."""
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    for door in ("cli", "mcp"):
        project = make_project(tmp_path / door)
        _filled(project.root / STATE_FOLDER / "annotations.jsonl")
        forms: list[JsonValue] = ["notebook", "script"]
        step: dict[str, JsonValue] = {**_door_step(project), "forms": forms}
        words = [
            f"--{key}={value if key == 'target' else json.dumps(value)}"
            for key, value in step.items()
        ]
        if door == "cli":
            where = ["report", "close-report", "--project", str(project.root)]
            assert run_cli(app, [*where, *words, "--yes"]) == 0
        else:
            asyncio.run(_close_over_mcp(project.root, step))
        assert _counts(caplog) == [f"{len(AWKWARD)} notes go"]
        assert STARTS not in capsys.readouterr().out


async def _mcp_texts(session: ProjectSession, target: str) -> dict[str, list[str]]:
    """Export a recipe, show it, and plan and commit a snapshot through the MCP server.

    Args:
        session (ProjectSession): The project.
        target (str): The content id of the exported result.

    Returns:
        dict[str, list[str]]: The text blocks of each answer, without its structured content.
    """
    step: dict[str, JsonValue] = {"name": "noted", "revisions": [target]}
    file_tool_proposal(session, "project_snapshot", step)
    texts: dict[str, list[str]] = {}
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:

        async def call(label: str, tool: str, **arguments: JsonValue) -> dict[str, JsonValue]:
            answer = await client.call_tool(tool, arguments)
            assert answer.structured_content is not None
            assert STARTS not in json.dumps(answer.structured_content)
            texts[label] = [b.text for b in answer.content if getattr(b, "type", "") == "text"]
            return _TREE.validate_python(answer.structured_content)

        given = await call("export", "project_recipe_export", step={"target": target})
        assert given["text"] == sf.recipe_export(target=target, project=session).text
        await call("show", "project_recipe_show", step={"target": target})
        dry = await call("plan", "project_snapshot_commit", step=step)
        token = dry["confirm_token"]
        await call("commit", "project_snapshot_commit", step=step, confirm_token=token)
    return texts


def test_the_mcp_server_sends_it_beside_the_result(noted: tuple[ProjectSession, str]) -> None:
    session = open_project(noted[0].project.root, policy=PathPolicy.STRICT)
    texts = asyncio.run(_mcp_texts(session, noted[1]))
    sent = {name: sum(text.startswith(STARTS) for text in given) for name, given in texts.items()}
    assert sent == {"export": 1, "show": 0, "plan": 0, "commit": 1}


class _Said(BaseModel):
    """The answer of a planted tool.

    Attributes:
        size (int): The length of the table.
    """

    size: int


def test_two_mcp_calls_at_once_do_not_hear_each_other(tmp_path: Path) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    server = FastMCP("plant")
    server.add_middleware(_Bounds(ResultCache()))
    entered = asyncio.Event()
    left = asyncio.Event()

    @server.tool
    async def noted_table() -> _Said:
        await entered.wait()
        text = map_fit_csv(_two_pixels(), annotations=log)
        left.set()
        return _Said(size=len(text))

    @server.tool
    async def plain_table() -> _Said:
        entered.set()
        await left.wait()
        return _Said(size=len(map_fit_csv(_two_pixels())))

    async def both() -> list[int]:
        async with Client(server) as client:
            answers = await asyncio.gather(
                client.call_tool("noted_table", {}), client.call_tool("plain_table", {})
            )
        return [str(answer.content).count(STARTS) for answer in answers]

    assert asyncio.run(both()) == [1, 0]


def test_notices_are_heard_only_inside_the_block(tmp_path: Path) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    with notices_heard() as heard:
        map_fit_csv(_two_pixels(), annotations=log)
        with notices_heard() as inner:
            pass
    map_fit_csv(_two_pixels(), annotations=log)
    assert (len(heard), inner) == (1, [])


class _Formatter:
    def for_type(self, kind: type, printer: Callable[[BaseModel], object]) -> None:
        """Take a printer, as IPython does.

        Args:
            kind (type): The type.
            printer (Callable[[BaseModel], object]): Its printer.
        """


class _Display:
    mimebundle_formatter = _Formatter()


class _Shell:
    display_formatter = _Display()


def _bare_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give logging the handlers of a fresh kernel for this test.

    Args:
        monkeypatch (pytest.MonkeyPatch): Puts the handlers back.
    """
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(logging.getLogger("spectrafit"), "handlers", [logging.NullHandler()])
    monkeypatch.setattr(NOTICE_LOGGER, "handlers", [])


def test_a_notebook_with_the_views_shows_it_once_below_the_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Silent before the views are loaded, one line after, none beside a handler of the user."""
    log = _filled(tmp_path / "annotations.jsonl")
    _bare_logging(monkeypatch)
    map_fit_csv(_two_pixels(), annotations=log)
    assert capsys.readouterr() == ("", "")
    install(_Shell())
    install(_Shell())
    map_fit_csv(_two_pixels(), annotations=log)
    out, err = capsys.readouterr()
    assert (out, err.count(STARTS), err.count("\n")) == ("", 1, 1)
    logging.getLogger("spectrafit").addHandler(logging.StreamHandler(sys.stderr))
    map_fit_csv(_two_pixels(), annotations=log)
    out, err = capsys.readouterr()
    assert (out, err.count(STARTS)) == ("", 1)


def test_a_closed_stream_of_an_earlier_cell_stops_no_later_export(
    noted: tuple[ProjectSession, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A cell sent its standard error to a file and closed it; the next cells export as before."""
    session, target = noted
    _bare_logging(monkeypatch)
    install(_Shell())
    kept = tmp_path / "cell.txt"
    with kept.open("w", encoding="utf-8") as file, contextlib.redirect_stderr(file):
        map_fit_csv(_two_pixels(), annotations=session.annotations)
    assert kept.read_text(encoding="utf-8").count(STARTS) == 1
    text = map_fit_csv(_two_pixels(), annotations=session.annotations)
    assert _sha(text) == NOTED["map_fit_csv"]
    assert capsys.readouterr().err.count(STARTS) == 1
    sf.snapshot(name="later", revisions=(target,), project=session)
    assert sf.show_snapshot(name="later", project=session).manifest
    assert capsys.readouterr().err.count(STARTS) == 1


@pytest.mark.parametrize("door", ["notebook", "program"])
def test_a_standard_error_that_is_closed_now_stops_no_export(
    door: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`logging` reports a failed write on the same closed stream, which raises once more."""
    log = _filled(tmp_path / "annotations.jsonl")
    _bare_logging(monkeypatch)
    closed = (tmp_path / "closed.txt").open("w", encoding="utf-8")
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed)
    if door == "notebook":
        install(_Shell())
    shown = contextlib.nullcontext() if door == "notebook" else warnings_on_stderr()
    with shown, notices_heard() as heard:
        text = map_fit_csv(_two_pixels(), annotations=log)
    assert (_sha(text), len(heard)) == (NOTED["map_fit_csv"], 1)


@pytest.mark.parametrize(
    ("level", "below"),
    [
        (logging.WARNING - 1, 0),
        (logging.WARNING, 0),
        (logging.WARNING + 1, 1),
        (logging.CRITICAL, 1),
    ],
)
def test_a_handler_that_leaves_warnings_out_does_not_hide_it_in_a_notebook(
    level: int,
    below: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _filled(tmp_path / "annotations.jsonl")
    _bare_logging(monkeypatch)
    install(_Shell())
    kept = tmp_path / "kept.log"
    handler = logging.FileHandler(kept, encoding="utf-8")
    handler.setLevel(level)
    logging.getLogger().addHandler(handler)
    map_fit_csv(_two_pixels(), annotations=log)
    handler.close()
    in_file = kept.read_text(encoding="utf-8").count(STARTS)
    assert (capsys.readouterr().err.count(STARTS), in_file) == (below, 1 - below)


def test_the_steps_that_carry_the_log_do_not_run_in_the_background() -> None:
    """A background run of the MCP server is another process, whose notices no call would hear."""
    kinds = {name.partition(" ")[0] for name in FOUND - _EXCUSED if "::" not in name}
    steps = {step.kind: step for step in registered_steps()}
    assert kinds == {
        "close_report",
        "export_longhand",
        "recipe_export",
        "session_export",
        "snapshot",
        "write_report",
    }
    assert not [kind for kind in kinds if steps[kind].long_running]
