"""Every option that takes a stored signal takes its name; what is recorded is the id."""

import importlib
import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._commands import holds_id
from spectrafit.cli._manifest import MANIFEST
from spectrafit.mcp import build_server
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec, qualified
from spectrafit.project import labels as label_index
from spectrafit.project.hashing import ContentHash, SourceRef
from spectrafit.project.operation_log import Operation
from spectrafit.project.session import (
    PROJECT_ENV,
    STATE_FOLDER,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import PathPolicy

BACKGROUND: Final = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
MODEL: Final = FitModel(components=(BACKGROUND,)).model_dump_json()
OPTIONS: Final = ColumnsOptions(
    axis_unit="eV", value_unit="a.u.", table=TableFormat(delimiter=",", header_rows=1)
).model_dump_json()

BY_NAME: Final = {
    "fit fit": ("--source",),
    "fit joint": ("--sources",),
    "fit seed-peaks": ("--source",),
    "prepare calibrate-velocity": ("--source", "--reference"),
    "prepare combine": ("--source", "--other"),
    "prepare derivative": ("--source",),
    "prepare despike": ("--source",),
    "prepare mask": ("--source",),
    "prepare merge": ("--sources",),
    "prepare regrid": ("--source",),
    "prepare shift-t0": ("--source",),
    "prepare smooth": ("--source",),
    "project dataset-revisions": ("--source",),
    "project find-documents": ("--parent",),
    "project move-member": ("--member", "--to"),
    "project new-claim": ("--scope",),
    "project new-collection": ("--members",),
    "project run-states": ("--target",),
    "project snapshot": ("--revisions",),
    "project supersede": ("--old", "--new"),
    "report build-report": ("--source",),
}
"""The options that take a signal; a name in them stands for the id of the signal."""

RESULTS_ONLY: Final = {
    "assess audit-consistency": ("--runs",),
    "fit fit": ("--seeded-from",),
    "project commit": ("--target",),
    "project recipe-export": ("--target",),
    "project recipe-show": ("--target",),
    "project replay": ("--target", "--replaces"),
    "project select-claim": ("--runs",),
    "report build-report": ("--target",),
    "report close-report": ("--target",),
    "report export-longhand": ("--target",),
}
"""The options that take the id of a result or a run, which has no name."""


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _cli(capsys: pytest.CaptureFixture[str], root: Path, *args: str) -> tuple[int, str, str]:
    code = run_cli(app, [*args, "--project", str(root)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _read(root: Path, capsys: pytest.CaptureFixture[str], name: str, label: str) -> str:
    """Write one spectrum with its own noise and read it into the project.

    Returns:
        str: Its content id.
    """
    x = np.linspace(0.0, 10.0, 41)
    y = 1.0 + np.random.default_rng(sum(name.encode())).normal(0.0, 0.05, x.size)
    rows = "".join(f"{a:.4f},{b:.6f}\n" for a, b in zip(x, y, strict=True))
    (root / name).write_text(f"energy,{label}\n{rows}", encoding="utf-8")
    args = ("read", "read", "--path", name, "--options", OPTIONS, "--yes", "--json")
    code, out, err = _cli(capsys, root, *args)
    assert code == codes.OK, err
    (signal,) = json.loads(out)["planned"]["documents"]
    return str(signal)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return folder


def _options(kept: bool) -> dict[str, tuple[str, ...]]:  # noqa: FBT001  a test helper
    """List the options of the registry whose type holds a content id.

    Args:
        kept (bool): Those that take a signal, or those that do not.

    Returns:
        dict[str, tuple[str, ...]]: The flags by command.
    """
    found: dict[str, tuple[str, ...]] = {}
    for entry in MANIFEST:
        step_cls = getattr(importlib.import_module(entry.module), entry.class_name)
        schema = step_cls.model_json_schema()
        flags = tuple(
            option.flag
            for option in entry.options
            if _asks_for_an_id(schema["properties"][option.field], schema.get("$defs", {}))
            and option.names_signal is kept
        )
        if flags:
            found[f"{entry.unit} {entry.command}"] = flags
    return found


def _asks_for_an_id(schema: dict[str, JsonValue], definitions: dict[str, JsonValue]) -> bool:
    """Look for the pattern of a content id in a field, a choice of it or the items of a list.

    Args:
        schema (dict[str, JsonValue]): The JSON Schema of the field.
        definitions (dict[str, JsonValue]): The definitions of its step.

    Returns:
        bool: True if a text of the field, but of no object inside it, is a content id.
    """
    if "sha256:" in str(schema.get("pattern", "")):
        return True
    name = str(schema.get("$ref", "")).removeprefix("#/$defs/")
    choices = schema.get("anyOf")
    listed = choices if isinstance(choices, list) else []
    parts = [definitions.get(name), schema.get("items"), *listed]
    return any(isinstance(part, dict) and _asks_for_an_id(part, definitions) for part in parts)


def test_every_option_that_holds_an_id_takes_a_name_or_is_known_to_take_a_result() -> None:
    """A new command with such an option appears here, so nobody forgets to decide."""
    assert _options(kept=True) == BY_NAME
    assert _options(kept=False) == RESULTS_ONLY


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (ContentHash, True),
        (ContentHash | None, True),
        (tuple[ContentHash, ...], True),
        (tuple[ContentHash, ...] | None, True),
        (SourceRef, True),
        (str, False),
        (int | None, False),
    ],
)
def test_the_type_of_a_field_says_whether_it_holds_an_id(
    annotation: object, *, expected: bool
) -> None:
    assert holds_id(annotation) is expected


SMOOTH: Final = ("prepare", "smooth", "--method", '{"method": "moving_average", "window": 5}')
JOINT: Final = (
    "fit",
    "joint",
    "--model",
    MODEL,
    "--shared",
    json.dumps([qualified(BACKGROUND, "c")]),
)


def _operations(root: Path) -> list[Operation]:
    """List the recorded operations without their place in the log.

    Returns:
        list[Operation]: The entries, each as number 1.
    """
    entries = open_project(root, policy=PathPolicy.LOCATE).operations.entries()
    return [entry.model_copy(update={"operation_id": 1}) for entry in entries]


MASK: Final = ("prepare", "mask", "--reason", "x", "--methods")
RANGE: Final = '[{"method": "ranges", "ranges": [{"lo": 1.0, "hi": 2.0}]}]'
CASES: Final = {
    "smooth": (SMOOTH, "--source", "{one}"),
    "mask": ((*MASK, RANGE), "--source", "{one}"),
    "joint": (JOINT, "--sources", '["{one}", "{two}"]'),
}


@pytest.mark.parametrize("case", CASES)
def test_a_name_and_the_id_give_the_same_answer_and_the_same_record(
    root: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    ids = {
        "one": _read(root, capsys, "a.csv", "scan1"),
        "two": _read(root, capsys, "b.csv", "scan2"),
    }
    names = {"one": "scan1", "two": "scan2"}
    args, flag, text = CASES[case]
    before = len(_operations(root))
    answers = []
    for named in (ids, names):
        value = text.replace("{one}", named["one"]).replace("{two}", named["two"])
        code, out, err = _cli(capsys, root, *args, flag, value, "--yes", "--json")
        assert code == codes.OK, err
        answers.append(out)
    assert answers[0] == answers[1]
    by_id, by_name = _operations(root)[before:]
    assert by_id == by_name
    assert by_id.plan_hash == by_name.plan_hash
    assert ids["one"] in by_name.parameters_json
    assert "scan1" not in by_name.parameters_json


def test_names_and_ids_are_mixed_in_a_joint_fit_and_a_signal_given_twice_is_refused(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one, two = _read(root, capsys, "a.csv", "scan1"), _read(root, capsys, "b.csv", "scan2")
    code, _, err = _cli(capsys, root, *JOINT, "--sources", json.dumps(["scan1", two]), "--yes")
    assert code == codes.OK, err
    errors = []
    for pair in (["scan1", one], [one, one]):
        code, _, err = _cli(capsys, root, *JOINT, "--sources", json.dumps(pair), "--yes")
        errors.append((code, err))
    assert errors[0] == errors[1]
    assert "takes each signal once" in errors[0][1]


def test_an_option_of_another_unit_takes_a_name(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one, two = _read(root, capsys, "a.csv", "scan1"), _read(root, capsys, "b.csv", "scan2")
    args = ("prepare", "combine", "--source", "scan1", "--other", "scan2", "--operation")
    code, out, err = _cli(
        capsys, root, *args, "difference", "--ratio-floor", "0.1", "--yes", "--json"
    )
    assert code == codes.OK, err
    parents = json.loads(out)["signal"]["parents"]
    assert set(parents) == {one, two}
    found = [
        _cli(capsys, root, "project", "find-documents", "--parent", json.dumps(given), "--json")
        for given in ("scan1", one)
    ]
    assert found[0] == found[1]
    assert found[0][0] == codes.OK


@pytest.mark.parametrize("project", ["bound", "missing"])
def test_a_mistake_in_another_option_is_told_before_a_name_is_looked_up(
    root: Path, capsys: pytest.CaptureFixture[str], project: str
) -> None:
    folder = root if project == "bound" else root / "missing"
    method = '{"method": "moving_average", "window": "wide"}'
    args = ("prepare", "smooth", "--source", "absent", "--method", method, "--yes")
    code, out, err = _cli(capsys, folder, *args)
    assert (code, out) == (codes.USAGE, "")
    assert "window" in err
    assert "sha256:" not in err


def test_a_name_given_twice_is_refused_as_two_equal_ids_are(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    signal = _read(root, capsys, "a.csv", "scan")
    told = {
        _cli(capsys, root, *JOINT, "--sources", json.dumps([first, second]), "--yes")
        for first in ("scan", signal)
        for second in ("scan", signal)
    }
    ((code, out, err),) = told
    assert (code, out) == (codes.USAGE, "")
    assert "takes each signal once" in err


def test_a_name_of_several_signals_is_refused_with_their_files_and_the_way_to_the_ids(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = {_read(root, capsys, "a.csv", "scan"), _read(root, capsys, "b.csv", "scan")}
    for args, flag, value in ((SMOOTH, "--source", "scan"), (JOINT, "--sources", '["scan"]')):
        code, out, err = _cli(capsys, root, *args, flag, value, "--yes")
        assert (code, out) == (codes.DATA, "")
        assert "2 stored signals" in err
        assert "of a.csv" in err
        assert "of b.csv" in err
        assert "find_documents" in err
        assert "--json" in err
    _, listed, _ = _cli(capsys, root, "project", "find-documents", "--json")
    assert all(signal in listed for signal in ids)


ROWS_A: Final = "".join(f"{k},{1.0 + 0.1 * (k % 3)}\n" for k in range(1, 12))
ROWS_B: Final = "".join(f"{k},{2.0 + 0.1 * (k % 4)}\n" for k in range(1, 12))
PLAIN: Final = OPTIONS.replace('"header_rows":1', '"header_rows":0')
"""How a file without a header line is read: its signals get no label."""


NO_NAME: Final = "have no unique label; the same command with --json lists their ids"


def _plain(
    root: Path, capsys: pytest.CaptureFixture[str], name: str, rows: str, said: str
) -> tuple[str, ...]:
    path = root / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(rows, encoding="utf-8")
    args = ("read", "read", "--path", name, "--options", PLAIN, "--yes")
    code, out, err = _cli(capsys, root, *args)
    assert (code, err) == (codes.OK, "")
    assert said in out
    assert "sha256" not in out
    assert out.count("next:") == ("next:" in said)
    _, listed, _ = _cli(capsys, root, *args, "--json")
    return tuple(str(signal) for signal in json.loads(listed)["planned"]["documents"])


def _smoothed(root: Path, capsys: pytest.CaptureFixture[str], name: str) -> tuple[int, str, str]:
    code, out, err = _cli(capsys, root, *SMOOTH, "--source", name, "--yes", "--json")
    parent = str(json.loads(out)["signal"]["parents"][0]) if code == codes.OK else ""
    return code, parent, err


def test_a_file_without_a_header_line_is_a_name_by_its_path_and_its_file_name(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (first,) = _plain(root, capsys, "data/a.txt", ROWS_A, "next: sf fit fit --source a.txt --model")
    (second,) = _plain(root, capsys, "my b.txt", ROWS_B, "next: sf fit fit --source 'my b.txt'")
    for name, signal in (("a.txt", first), ("data/a.txt", first), ("my b.txt", second)):
        assert _smoothed(root, capsys, name) == (codes.OK, signal, "")
    code, _, err = _smoothed(root, capsys, "other/a.txt")
    assert code != codes.OK
    assert "'other/a.txt'" in err


def test_two_stored_spectra_of_one_file_name_are_refused_with_both_ids(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (first,) = _plain(root, capsys, "one/a.txt", ROWS_A, "next: sf fit fit --source a.txt")
    (second,) = _plain(root, capsys, "two/a.txt", ROWS_B, "next: sf fit fit --source two/a.txt")
    code, _, err = _smoothed(root, capsys, "a.txt")
    assert code == codes.DATA
    assert f"{first} from one/a.txt" in err
    assert f"{second} from two/a.txt" in err
    assert _smoothed(root, capsys, "one/a.txt") == (codes.OK, first, "")
    (third,) = _plain(root, capsys, "one/a.txt", ROWS_B + "12,2.5\n", NO_NAME)
    code, _, err = _smoothed(root, capsys, "one/a.txt")
    assert code == codes.DATA
    assert f"{first} from one/a.txt" in err
    assert f"{third} from one/a.txt" in err


def test_a_label_is_taken_before_a_file_of_the_same_name(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labelled = _read(root, capsys, "one.csv", "a.txt")
    _plain(root, capsys, "a.txt", ROWS_B, NO_NAME)
    assert _smoothed(root, capsys, "a.txt") == (codes.OK, labelled, "")


def test_the_columns_of_a_file_without_a_header_line_need_their_ids(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = "".join(f"{k},{2 * k + k % 3},{3 * k}\n" for k in range(1, 9))
    signals = _plain(root, capsys, "two.txt", rows, f"2 of 2 stored signals {NO_NAME}")
    code, _, err = _smoothed(root, capsys, "two.txt")
    assert code == codes.DATA
    assert len(signals) == 2
    assert all(signal in err for signal in signals)


@pytest.mark.parametrize("count", [1, 10, 11, 12])
def test_an_unknown_name_is_refused_with_every_name_there_is(root: Path, count: int) -> None:
    session = open_project(root, policy=PathPolicy.LOCATE)
    _index(session, [f"scan{number:02d}" for number in range(count)])
    with pytest.raises(label_index.UnknownLabelError) as caught:
        label_index.resolve_label("sacn", session)
    text = str(caught.value)
    assert all(repr(f"scan{number:02d}") in text for number in range(count))


def _index(session: ProjectSession, names: list[str]) -> None:
    lines = [
        label_index.LabelledSignal(
            content_id=f"sha256:{at:064x}", label=name, column=2, path="a.csv", read_at="now"
        ).model_dump_json()
        for at, name in enumerate(names)
    ]
    path = session.project.root / STATE_FOLDER / label_index.LABELS_FILE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_an_unknown_name_without_a_project_and_in_one_is_refused_before_anything_runs(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _read(root, capsys, "a.csv", "scan1")
    before = _operations(root)
    code, out, err = _cli(capsys, root, *SMOOTH, "--source", "sacn1", "--yes")
    assert (code, out) == (codes.NOT_FOUND, "")
    assert "'scan1'" in err
    assert _operations(root) == before
    assert run_cli(app, [*SMOOTH, "--source", "scan1"]) == codes.NOT_FOUND
    assert "no project is bound" in capsys.readouterr().err


@pytest.mark.parametrize("wrong", ["sha256:abc", "", "x" * 129])
def test_a_text_that_is_neither_id_nor_name_is_refused_as_before(
    root: Path, capsys: pytest.CaptureFixture[str], wrong: str
) -> None:
    code, _, err = _cli(capsys, root, *SMOOTH, "--source", wrong, "--yes")
    assert code == codes.USAGE
    assert "source: String should match pattern" in err


def test_a_result_option_takes_no_name(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _read(root, capsys, "a.csv", "scan1")
    code, _, err = _cli(capsys, root, "project", "commit", "--target", "scan1", "--yes")
    assert code == codes.USAGE
    assert "id of the result" in err


def test_the_help_says_which_option_takes_a_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_cli(app, ["prepare", "smooth", "--help"]) == codes.OK
    assert "name or id of a stored signal" in " ".join(
        capsys.readouterr().out.replace("│", " ").split()
    )


@given(
    content_id=st.from_regex(r"sha256:[0-9a-f]{64}", fullmatch=True),
    other=st.one_of(st.none(), st.booleans(), st.integers()),
)
def test_an_id_and_a_value_that_is_no_text_stay_as_they_are(
    content_id: str, other: int | None
) -> None:
    both: list[JsonValue] = [content_id, other]
    assert label_index.resolve_names(both, None) == both
    assert label_index.resolve_names(content_id, None) == content_id
    assert label_index.resolve_names(other, None) == other


@pytest.mark.anyio
async def test_the_tools_of_an_agent_still_ask_for_the_id() -> None:
    schemas = {t.name: json.dumps(t.parameters) for t in await build_server().list_tools()}
    assert '"^sha256:[0-9a-f]{64}$"' in schemas["prep_smooth"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
