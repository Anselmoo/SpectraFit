"""A read warns when the column taken as the axis looks like the wrong one, and changes nothing.

The reader takes columns by position, so a file `intensity,energy_eV` is read with the intensity
as the axis. The read says so when the axis goes up and down while a value column runs in one
direction, at every door, in a field of its own. Signals, ids and the digest stay as they are.
"""

import html
import json
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli.watch import submit_with
from spectrafit.fitting import run_batch
from spectrafit.fitting.batch import BatchItem
from spectrafit.fitting.types import FitData
from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import ResultCache, bound
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.notebook.views import mime_bundle
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.operations import commit_step, consent_text, planned_documents
from spectrafit.project.session import ProjectSession, open_project, resolve_step_paths
from spectrafit.project.watch import TickReport, watch_loop
from spectrafit.reading._files import ReadError
from spectrafit.reading.columns import ColumnsOptions, ColumnsRead, TableFormat, read_columns
from spectrafit.reading.read_step import Read
from spectrafit.steps.paths import PathPolicy, ProjectPath

type Columns = tuple[tuple[float, ...], ...]

KIND: Final = "axis_may_be_wrong_column"
COMMA: Final = TableFormat(delimiter=",", header_rows=1)
SWAPPED: Final = ColumnsOptions(axis_unit="eV", value_unit="a.u.", table=COMMA)
_OBJECT: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_X: Final = np.linspace(700.0, 710.0, 41)
_Y: Final = 0.2 + np.exp(-0.5 * ((_X - 705.0) / 0.8) ** 2)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=1.0),
            center=ParameterSpec(value=705.0),
            sigma=ParameterSpec(value=0.8),
        ),
    )
)


def _csv(header: str, *columns: tuple[float, ...]) -> bytes:
    rows = (",".join(repr(float(cell)) for cell in row) for row in zip(*columns, strict=True))
    return "\n".join([header, *rows, ""]).encode()


SWAPPED_FILE: Final = _csv("intensity,energy_eV", tuple(_Y), tuple(_X))
RIGHT_FILE: Final = _csv("energy_eV,intensity", tuple(_X), tuple(_Y))


def _read(columns: Columns, options: ColumnsOptions | None = None) -> ColumnsRead:
    header = ",".join(f"c{n}" for n in range(1, len(columns) + 1))
    return read_columns(_csv(header, *columns), path="t.csv", options=options or SWAPPED)


def _warns(*columns: tuple[float, ...]) -> bool:
    return bool(_read(columns).axis_warnings)


@pytest.fixture
def session(tmp_path: Path) -> ProjectSession:
    """Make a project with the swapped file and the same file in the right order.

    Returns:
        ProjectSession: The session.
    """
    sf.init_project(tmp_path)
    (tmp_path / "swapped.csv").write_bytes(SWAPPED_FILE)
    (tmp_path / "right.csv").write_bytes(RIGHT_FILE)
    return open_project(tmp_path, policy=PathPolicy.STRICT)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _step(session: ProjectSession, name: str) -> Read:
    step = Read(path=ProjectPath.model_validate(name), options=SWAPPED)
    return resolve_step_paths(step, project=session)


def _names_both_columns(text: str) -> bool:
    return all(
        part in text
        for part in (
            KIND,
            "column 1 ('intensity') was read as the axis (axis_index 0)",
            "column 2 ('energy_eV') runs in one direction",
            "axis_index 1",
        )
    )


UP: Final = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
DOWN: Final = UP[::-1]
PEAK: Final = (0.0, 2.0, 9.0, 8.0, 3.0, 1.0)


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        pytest.param((PEAK, UP), True, id="swapped"),
        pytest.param((PEAK, DOWN), True, id="swapped-falling-axis"),
        pytest.param((PEAK, (1.0, 2.0, 3.0, 3.0, 4.0, 5.0)), True, id="swapped-one-point-twice"),
        pytest.param((PEAK, UP, PEAK), True, id="axis-in-the-middle"),
        pytest.param((PEAK, PEAK[::-1], UP), True, id="axis-last"),
        pytest.param((UP, PEAK), False, id="right"),
        pytest.param((DOWN, PEAK), False, id="right-falling"),
        pytest.param((UP, DOWN), False, id="both-in-one-direction"),
        pytest.param(((1.0, 1.0, 2.0, 2.0, 3.0, 3.0), UP), False, id="axis-with-equal-neighbours"),
        pytest.param(((1.0, 2.0, 3.0, 3.0, 2.0, 1.0), PEAK), False, id="scan-up-and-down"),
        pytest.param(((1.0, 2.0, 3.0, 1.0, 2.0, 3.0), PEAK), False, id="two-scans"),
        pytest.param(
            ((1.0, 2.0, 3.0, 1.0, 2.0, 3.0), PEAK, (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)),
            False,
            id="two-scans-with-the-scan-number",
        ),
        pytest.param((PEAK, (7.0,) * 6), False, id="constant-value-column"),
        pytest.param(((7.0,) * 6, UP), False, id="constant-axis"),
        pytest.param((PEAK, PEAK[::-1]), False, id="no-column-in-one-direction"),
    ],
)
def test_the_read_warns_only_when_the_axis_turns_and_a_value_column_does_not(
    columns: Columns, *, expected: bool
) -> None:
    """Axis turns and a value column runs in one direction: warn. Every other row: say nothing.

    ===========  ==============================  =======
    axis turns   a value column runs one way     warning
    ===========  ==============================  =======
    yes          yes, and moves at most steps    yes
    yes          yes, but mostly stands still    no
    yes          no                              no
    no           either                          no
    ===========  ==============================  =======
    """
    assert _warns(*columns) == expected


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    ("last", "expected"),
    [(99.0, False), (float(np.nextafter(99.0, 0.0)), True), (98.0, True), (99.5, False)],
    ids=["at-the-limit", "just-beyond", "beyond", "within"],
)
def test_an_axis_that_falls_back_by_one_percent_of_its_range_still_runs_in_one_direction(
    last: float, sign: float, *, expected: bool
) -> None:
    axis = (0.0, 100.0 * sign, last * sign)
    assert _warns(axis, (1.0, 2.0, 3.0)) == expected


def test_a_readback_that_trembles_beside_its_set_point_is_an_axis() -> None:
    set_point = np.linspace(700.0, 710.0, 201)
    readback = set_point + 0.03 * np.where(np.arange(201) % 2 == 0, 1.0, -1.0)
    assert (np.diff(readback) < 0.0).any()
    assert not _warns(tuple(readback), tuple(set_point))


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        pytest.param((1.0, 2.0, 2.0, 3.0), True, id="moves-in-2-of-3-steps"),
        pytest.param((1.0, 2.0, 2.0, 3.0, 3.0), False, id="moves-in-2-of-4-steps"),
        pytest.param((1.0, 2.0, 3.0, 4.0, 4.0), True, id="moves-in-3-of-4-steps"),
        pytest.param((1.0, 2.0, 3.0, 2.9999999, 4.0), False, id="turns-back-a-little"),
    ],
)
def test_the_value_column_never_turns_back_and_moves_in_most_steps(
    column: tuple[float, ...], *, expected: bool
) -> None:
    assert _warns((0.0, 5.0, 1.0, 4.0, 2.0)[: len(column)], column) == expected


def test_a_table_of_two_points_cannot_turn_and_gives_no_warning() -> None:
    assert not _warns(PEAK[1:3], UP[:2])


@pytest.mark.parametrize("value_indices", [(2,), (1, 2), (9,)])
def test_a_wrong_value_index_beside_a_turning_axis_is_refused_by_its_number(
    value_indices: tuple[int, ...],
) -> None:
    options = ColumnsOptions(
        axis_unit="eV", value_unit="a.u.", value_indices=value_indices, table=COMMA
    )
    with pytest.raises(ReadError, match=rf"value index {value_indices[-1]} is out of range"):
        _read(((1.0, 5.0, 2.0, 6.0), (1.0, 2.0, 3.0, 4.0)), options)


@pytest.mark.parametrize(
    ("raw", "orientation"),
    [(b"0.0\n0.0", "rows"), (b"0.0,1.0\n", "columns")],
    ids=["rows", "columns"],
)
def test_a_table_with_labels_and_no_point_is_refused_as_too_short(
    raw: bytes, orientation: Literal["rows", "columns"]
) -> None:
    options = ColumnsOptions(
        axis_unit="eV",
        value_unit="a.u.",
        orientation=orientation,
        label_index=0,
        label_name="delay",
        label_unit="ps",
        table=TableFormat(delimiter=","),
    )
    with pytest.raises(ReadError, match="needs at least 2 points, got 0"):
        read_columns(raw, path="scan.csv", options=options)


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        ((-1.7e308, 1.7e308, -1.7e308), True),
        ((-1.7e308, 1.0, 1.7e308), False),
        ((0.0, 1e-300, 0.0), True),
    ],
)
@pytest.mark.filterwarnings("error")
def test_the_largest_and_smallest_numbers_are_compared_without_overflow(
    axis: tuple[float, ...], *, expected: bool
) -> None:
    assert _warns(axis, (0.0, 1e-100, 1e308)) == expected


_PEAKS: Final = st.tuples(
    st.integers(min_value=5, max_value=60), st.floats(0.2, 0.8), st.floats(0.05, 0.3), st.booleans()
)


@given(peak=_PEAKS)
def test_property_a_swapped_peak_is_seen_and_the_same_peak_in_order_is_not(
    peak: tuple[int, float, float, bool],
) -> None:
    points, centre, width, falling = peak
    x = np.linspace(0.0, 1.0, points)
    y = np.exp(-0.5 * ((x - centre) / width) ** 2)
    x = x[::-1] if falling else x
    top = int(np.argmax(y))
    turns = min(y[top] - y[0], y[top] - y[-1]) > 0.011 * np.ptp(y)
    if turns:
        assert _warns(tuple(y), tuple(x))
    assert not _warns(tuple(x), tuple(y))


@given(
    axis=st.lists(st.floats(-1e6, 1e6), min_size=2, max_size=30, unique=True).map(sorted),
    data=st.data(),
)
def test_property_an_axis_in_one_direction_never_warns(
    axis: list[float], data: st.DataObject
) -> None:
    values = data.draw(st.lists(st.floats(-1e6, 1e6), min_size=len(axis), max_size=len(axis)))
    assert not _warns(tuple(axis), tuple(values))
    assert not _warns(tuple(reversed(axis)), tuple(values))


def test_only_a_column_that_is_read_as_values_counts() -> None:
    """A field loop with a time column is right; reading only the signal gives no warning."""
    field = (0.0, 1.0, 2.0, 1.0, 0.0, -1.0)
    options = SWAPPED.model_copy(update={"value_indices": (1,)})
    assert _read((field, PEAK, UP)).axis_warnings
    assert _read((field, PEAK, UP), options).axis_warnings == ()


def test_the_warning_names_the_columns_and_what_to_do() -> None:
    read = read_columns(SWAPPED_FILE, path="data/swapped.csv", options=SWAPPED)
    (warning,) = read.axis_warnings
    assert (warning.kind, warning.orientation) == (KIND, "columns")
    assert (warning.axis_index, warning.candidates, warning.more) == (0, (1,), 0)
    assert warning.message == (
        "data/swapped.csv: column 1 ('intensity') was read as the axis (axis_index 0), but its "
        "numbers go up and down, while column 2 ('energy_eV') runs in one direction. If that is "
        "the axis, read the file again with axis_index 1. Nothing was changed: if column 1 "
        "('intensity') is the axis, the read is right. axis_index counts from 0."
    )


def test_a_given_value_index_must_change_with_the_axis() -> None:
    options = SWAPPED.model_copy(update={"value_indices": (1,)})
    (warning,) = _read((PEAK, UP), options).axis_warnings
    assert "with axis_index 1 and other value_indices." in warning.message


def test_many_candidates_are_counted_and_three_are_named() -> None:
    (warning,) = _read((PEAK, *(UP,) * 5)).axis_warnings
    assert (warning.candidates, warning.more) == ((1, 2, 3), 2)
    assert "column 2 ('c2'), column 3 ('c3'), column 4 ('c4') and 2 more run in one" in (
        warning.message
    )
    assert "If one of them is the axis, read the file again with axis_index 1, 2 or 3." in (
        warning.message
    )


def test_exactly_three_candidates_leave_none_out() -> None:
    (warning,) = _read((PEAK, *(UP,) * 3)).axis_warnings
    assert (warning.candidates, warning.more) == ((1, 2, 3), 0)
    assert " more" not in warning.message


def test_a_table_in_rows_names_rows_and_no_header() -> None:
    raw = "\n".join(",".join(map(str, row)) for row in (PEAK, UP)).encode()
    options = ColumnsOptions(
        axis_unit="eV", value_unit="a.u.", table=TableFormat(delimiter=","), orientation="rows"
    )
    (warning,) = read_columns(raw, path="t.csv", options=options).axis_warnings
    assert warning.orientation == "rows"
    assert "row 1 was read as the axis" in warning.message
    assert "row 2 runs in one direction" in warning.message


def test_a_header_that_does_not_fit_the_table_names_no_column() -> None:
    raw = SWAPPED_FILE.replace(b"intensity,energy_eV", b"energy_eV")
    (warning,) = read_columns(raw, path="t.csv", options=SWAPPED).axis_warnings
    assert "energy_eV" not in warning.message
    assert "column 1 was read as the axis" in warning.message


def test_a_long_header_cell_is_cut_in_the_message() -> None:
    raw = SWAPPED_FILE.replace(b"intensity", b"i" * 5000)
    (warning,) = read_columns(raw, path="t.csv", options=SWAPPED).axis_warnings
    assert len(warning.message) < 600


def test_a_tab_file_of_counts_and_energy_warns(session: ProjectSession) -> None:
    """A file with counts, then energy, with tabs and no header."""
    rng = np.random.default_rng(1)
    counts = rng.poisson(200.0 + 900.0 * _Y)
    text = "".join(f"{c}\t{x:.2f}\n" for c, x in zip(counts, _X, strict=True))
    (session.project.root / "swapped.txt").write_text(text, encoding="utf-8")
    options = ColumnsOptions(axis_unit="eV", value_unit="counts")
    read = sf.read(path=ProjectPath.model_validate("swapped.txt"), options=options, project=session)
    (warning,) = read.axis_warnings
    assert "column 1 was read as the axis (axis_index 0)" in warning.message
    assert read.warnings == ()
    np.testing.assert_array_equal(read.signals[0].axis, counts)


def test_the_warning_changes_no_signal_id_or_digest(
    session: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    warned = _step(session, "swapped.csv").run()
    monkeypatch.setattr("spectrafit.reading.columns.axis_warnings", lambda *_, **__: ())
    silent = _step(session, "swapped.csv").run()
    assert warned.axis_warnings
    assert "axis_warnings" not in silent.model_dump(mode="json")
    assert warned.model_dump(exclude={"axis_warnings"}) == silent.model_dump()
    plans = [planned_documents(read) for read in (warned, silent)]
    assert plans[0].preview_digest == plans[1].preview_digest
    assert plans[0].model_dump(exclude={"axis_warnings"}) == plans[1].model_dump()


def test_a_committed_read_stores_no_word_of_the_warning(session: ProjectSession) -> None:
    read = sf.read(path=ProjectPath.model_validate("swapped.csv"), options=SWAPPED, project=session)
    assert read.axis_warnings
    held = [f for f in session.project.root.rglob("*") if f.is_file() and f.suffix != ".csv"]
    assert held
    for file in held:
        assert b"axis_may_be" not in file.read_bytes()
        assert b"axis_warnings" not in file.read_bytes()


def test_a_file_in_order_has_no_new_field(session: ProjectSession) -> None:
    read = _step(session, "right.csv").run()
    assert "axis_warnings" not in read.model_dump(mode="json")
    assert "axis_warnings" not in planned_documents(read).model_dump(mode="json")


def test_the_notebook_view_shows_the_warning_whole(session: ProjectSession) -> None:
    views = {}
    for name in ("swapped.csv", "right.csv"):
        read = sf.read(path=ProjectPath.model_validate(name), options=SWAPPED, project=session)
        bundle = mime_bundle(read)
        assert bundle is not None
        views[name] = bundle
    assert _names_both_columns(views["swapped.csv"].plain)
    assert _names_both_columns(html.unescape(views["swapped.csv"].html))
    assert views["swapped.csv"].plain.count(KIND) == 1
    assert "axis_warnings" not in views["right.csv"].plain
    assert KIND not in views["right.csv"].plain


def _cli(session: ProjectSession, *flags: str, name: str = "swapped.csv") -> list[str]:
    root = str(session.project.root)
    options = SWAPPED.model_dump_json()
    return ["read", "read", "--project", root, "--path", name, "--options", options, *flags]


@pytest.mark.parametrize("flag", ["--dry-run", "--yes"])
def test_the_command_line_shows_the_warning_as_text(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    assert run_cli(app, _cli(session, flag)) == codes.OK
    lines = capsys.readouterr().out.splitlines()
    (shown,) = [line for line in lines if line.startswith(f"  {KIND}: ")]
    assert _names_both_columns(shown)
    assert run_cli(app, _cli(session, flag, name="right.csv")) == codes.OK
    assert KIND not in capsys.readouterr().out


def test_the_command_line_json_has_the_warning_in_a_field_of_its_own(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(app, _cli(session, "--yes", "--json")) == codes.OK
    planned = json.loads(capsys.readouterr().out)["planned"]
    assert planned["warnings"] == []
    (warning,) = planned["axis_warnings"]
    assert (warning["kind"], warning["candidates"]) == (KIND, [1])


def test_the_question_before_a_commit_shows_the_columns_and_no_word_of_the_file(
    session: ProjectSession,
) -> None:
    ask = {}
    for name in ("swapped.csv", "right.csv"):
        step = _step(session, name)
        dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
        ask[name] = consent_text(dry, Read.summary, blob=None)
    question = ask["swapped.csv"]
    assert (
        f"Warning ({KIND}): column 1 (axis_index 0) was read as the axis, but its numbers go up "
        "and down, while column 2 (axis_index 1) runs in one direction."
    ) in question
    assert "intensity" not in question
    assert "Warning" not in ask["right.csv"]


def test_the_question_counts_the_candidates_it_does_not_name(session: ProjectSession) -> None:
    raw = _csv("a,b,c,d,e", PEAK, UP, UP, UP, UP)
    (session.project.root / "swapped.csv").write_bytes(raw)
    step = _step(session, "swapped.csv")
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    question = consent_text(dry, Read.summary, blob=None)
    assert "column 3 (axis_index 2), column 4 (axis_index 3), 1 more run in one" in question


@pytest.mark.anyio
async def test_the_agent_gets_the_warning_from_the_view_and_the_commit(
    session: ProjectSession,
) -> None:
    step = _OBJECT.validate_json(_step(session, "swapped.csv").model_dump_json())
    file_tool_proposal(session, "read_read_commit", step)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=session, gate=gate)) as client:
        view = await client.call_tool("read_read", {"step": step})
        dry = await client.call_tool("read_read_commit", {"step": step})
        assert view.structured_content is not None
        assert dry.structured_content is not None
        again = {"step": step, "confirm_token": dry.structured_content["confirm_token"]}
        done = await client.call_tool("read_read_commit", again)
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"
    for planned in (
        view.structured_content,
        dry.structured_content["planned"],
        done.structured_content["planned"],
    ):
        (warning,) = planned["axis_warnings"]
        assert _names_both_columns(f"{warning['kind']}: {warning['message']}")


def test_the_summary_of_an_answer_too_large_to_send_keeps_the_warning_of_every_file() -> None:
    """Several plans in one answer: one warning per file, none hidden by another."""
    plans: list[JsonValue] = []
    for name in ("a.csv", "b.csv"):
        read = read_columns(SWAPPED_FILE, path=name, options=SWAPPED)
        entries: list[JsonValue] = [w.model_dump(mode="json") for w in read.axis_warnings]
        plans.append({"warnings": [], "axis_warnings": entries})
    tree: dict[str, JsonValue] = {"plans": plans, "long": ["x" * 200] * 600}
    summary = bound(tree, [], cache=ResultCache(), uri_prefix="read")
    assert summary is not None
    assert [w.kind for w in summary.warnings] == [KIND, KIND]
    assert [w.message.split(":")[0] for w in summary.warnings] == ["a.csv", "b.csv"]


def _watched(session: ProjectSession, options: ColumnsOptions) -> tuple[TickReport, ...]:
    return watch_loop(
        open_project(session.project.root, policy=PathPolicy.LOCATE),
        "incoming",
        submit_with(session, options, MODEL),
        interval=0.1,
        ticks=4,
        sleep=lambda _: None,
    )


def test_the_watch_warns_for_each_swapped_file_and_for_no_other(session: ProjectSession) -> None:
    """Many files in one folder, one of them too short to fit: every swapped file is named."""
    folder = session.project.root / "incoming"
    folder.mkdir()
    for name, raw in {"a": SWAPPED_FILE, "b": RIGHT_FILE, "c": SWAPPED_FILE}.items():
        (folder / f"{name}.csv").write_bytes(raw + f"# {name}\n".encode())
    (folder / "short.csv").write_bytes(_csv("intensity,energy_eV", PEAK[1:4], UP[:3]))
    reports = _watched(session, SWAPPED)
    told = [w for report in reports for w in report.waiting]
    assert [w.path for w in told] == ["a.csv", "c.csv", "short.csv"]
    assert all(_names_both_columns(w.reason) for w in told)
    assert [f.path for report in reports for f in report.submitted] == ["b.csv"]
    assert all(w.kind != KIND for report in reports for w in report.warned_signals)


def test_the_watch_leaves_a_stored_swapped_file_as_it_is(session: ProjectSession) -> None:
    """A file fitted with the wrong axis before stays stored and is skipped with other options."""
    folder = session.project.root / "incoming"
    folder.mkdir()
    (folder / "a.csv").write_bytes(SWAPPED_FILE)
    path = ProjectPath.model_validate("incoming/a.csv")
    (source,) = sf.read(path=path, options=SWAPPED, project=session).content_ids
    level = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=700.0)),))
    fitted = sf.fit(source=source, model=level, project=session)
    assert fitted.result_id is not None
    sf.commit(target=fitted.result_id, project=session)
    for options in (SWAPPED, SWAPPED.model_copy(update={"axis_index": 1})):
        reports = _watched(session, options)
        assert all(not (r.waiting or r.submitted or r.failed) for r in reports)
        assert reports[-1].decisions[0].reason.startswith("already in the store")
    assert len(session.runs.entries()) == 1


def test_the_proposal_of_a_batch_asks_for_the_right_column_before_it_says_to_sort() -> None:
    (signal,) = read_columns(SWAPPED_FILE, path="t.csv", options=SWAPPED).signals
    item = BatchItem(
        label="t",
        data=FitData(
            x=tuple(signal.axis), y=tuple(signal.values), axis_unit="eV", value_unit="a.u."
        ),
    )
    (row,) = run_batch((item,), MODEL, seed_policy="propose").rows
    assert row.reason is not None
    assert "axis_index" in row.reason
    assert row.reason.index("right column") < row.reason.index("sort x")
