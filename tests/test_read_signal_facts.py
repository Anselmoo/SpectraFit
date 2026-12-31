"""The plan of a read says what each content id is: label, units and number of points.

An agent sees a read through its plan, not through the signals. The facts are no part of the
digest an approval binds, and a commit call of many signals leaves them out, so that its answer,
with the confirm token, stays inline.
"""

import json
from typing import Final

import pytest
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw

from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import MAX_INLINE_BYTES
from spectrafit.project.approval import ApprovalGate, DryRun, HumanApproval
from spectrafit.project.hashing import content_hash
from spectrafit.project.operations import ReadSignals, commit_step, planned_documents
from spectrafit.project.session import ProjectSession
from spectrafit.reading.read_step import Read
from spectrafit.steps.files import MAX_PLANNED_SIGNALS, PlannedSignal

type Tree = dict[str, JsonValue]

POINTS: Final = 5
_TREE: Final[TypeAdapter[Tree]] = TypeAdapter(Tree)
_SIZES: Final = (MAX_PLANNED_SIGNALS - 1, MAX_PLANNED_SIGNALS, MAX_PLANNED_SIGNALS + 1, 200)


def _table(project: ProjectSession, columns: int, *, header: bool = True) -> Tree:
    """Write a table and give the step that reads it.

    Returns:
        Tree: The ``step`` argument of the read tools.
    """
    rows = [["x", *(f"c{n}" for n in range(1, columns + 1))]] if header else []
    rows += [
        [str(float(i)), *(str(float(i * n + n)) for n in range(1, columns + 1))]
        for i in range(POINTS)
    ]
    text = "\n".join(",".join(row) for row in rows) + "\n"
    (project.project.root / "t.csv").write_text(text, encoding="utf-8")
    table: Tree = {"delimiter": ",", "header_rows": int(header)}
    return {"path": "t.csv", "options": {"table": table, "axis_unit": "eV", "value_unit": "cts"}}


async def _call(project: ProjectSession, step: Tree) -> tuple[Tree, Tree, Tree]:
    """Read through the view, the dry run and the commit of the MCP door.

    Returns:
        tuple[Tree, Tree, Tree]: The structured answers.
    """
    file_tool_proposal(project, "read_read_commit", step)
    gate = ApprovalGate(agent_commits=True)
    async with Client(build_server(project=project, gate=gate)) as client:
        view = await client.call_tool("read_read", {"step": step})
        dry = await client.call_tool("read_read_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool("read_read_commit", {"step": step, "confirm_token": token})
    answers = (view.structured_content, dry.structured_content, done.structured_content)
    given_view, given_dry, given_done = (_TREE.validate_python(answer) for answer in answers)
    return given_view, given_dry, given_done


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("header", [True, False])
async def test_an_agent_gets_label_units_and_points_of_each_id(
    mcp_project: ProjectSession, *, header: bool
) -> None:
    view, dry, done = await _call(mcp_project, _table(mcp_project, 2, header=header))
    ids = view["documents"]
    assert isinstance(ids, list)
    facts: Tree = {"axis_unit": "eV", "value_unit": "cts", "n_points": POINTS}
    labels = ["c1", "c2"] if header else [None, None]
    expected = [
        {"content_id": cid, "label": label, **facts} for cid, label in zip(ids, labels, strict=True)
    ]
    assert view["signals"] == expected
    for answer in (dry, done):
        planned = answer["planned"]
        assert isinstance(planned, dict)
        assert (planned["documents"], planned["signals"]) == (ids, expected)


@pytest.mark.anyio
@pytest.mark.parametrize("count", _SIZES)
async def test_the_confirm_token_of_a_read_of_many_signals_stays_inline(
    mcp_project: ProjectSession, count: int
) -> None:
    """The view names every signal; a commit call does so up to the limit."""
    view, dry, done = await _call(mcp_project, _table(mcp_project, count))
    if count <= MAX_PLANNED_SIGNALS + 1:  # 200 come back as a summary with pages
        signals = view["signals"]
        assert isinstance(signals, list)
        assert len(signals) == count
    for answer in (dry, done):
        planned = answer["planned"]
        assert isinstance(planned, dict)
        documents = planned["documents"]
        assert isinstance(documents, list)
        assert len(documents) == count
        assert ("signals" in planned) is (count <= MAX_PLANNED_SIGNALS)
        assert ("signals_left_out" in planned) is (count > MAX_PLANNED_SIGNALS)
    assert isinstance(dry["confirm_token"], str)
    assert 2 * len(json.dumps(dry)) < MAX_INLINE_BYTES


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("unit", "label", "listed"),
    [
        ("cts", "c", True),
        ("cts", "\u9244" * 40, True),
        ("u" * 1000, "c", False),
        ("u" * 5000, "c", False),
        ("cts", "\U0001f600" * 126, False),
        ("cts", "\\" * 100, False),
    ],
    ids=["plain", "kanji", "long unit", "very long unit", "emoji", "backslashes"],
)
async def test_long_units_and_labels_leave_the_token_inline(
    mcp_project: ProjectSession, unit: str, label: str, *, listed: bool
) -> None:
    """The list has a budget in bytes too; what is left out is said, with the tool that has it."""
    head = [f"{label}{n}" for n in range(MAX_PLANNED_SIGNALS)]
    rows = [["x", *head], *([str(i)] * (MAX_PLANNED_SIGNALS + 1) for i in range(POINTS))]
    text = "\n".join(",".join(row) for row in rows) + "\n"
    (mcp_project.project.root / "t.csv").write_text(text, encoding="utf-8")
    table: Tree = {"delimiter": ",", "header_rows": 1}
    options: Tree = {"table": table, "axis_unit": "eV", "value_unit": unit}
    _, dry, done = await _call(mcp_project, {"path": "t.csv", "options": options})
    assert done["status"] == "committed"
    for answer in (dry, done):
        planned = answer["planned"]
        assert isinstance(planned, dict)
        assert ("signals" in planned) is listed
        said = str(planned.get("signals_left_out"))
        assert said == "None" if listed else ("50 signals" in said and "read_read" in said)


def test_only_the_mcp_door_shortens_the_plan(mcp_project: ProjectSession) -> None:
    """No other door has a limit on the size of its answer."""
    count = MAX_PLANNED_SIGNALS + 1
    step = Read.model_validate_json(json.dumps(_table(mcp_project, count)))
    for approval in (DryRun(), HumanApproval(preview_digest=None)):
        planned = commit_step(
            step, approval=approval, project=mcp_project, gate=None, door="library"
        ).planned
        assert planned is not None
        assert len(planned.signals) == count
        assert planned.signals_left_out is None


@given(lengths=st.lists(st.integers(2, 6), min_size=1, max_size=5), labelled=st.booleans())
def test_the_facts_follow_the_signals_and_stay_out_of_the_digest(
    lengths: list[int], *, labelled: bool
) -> None:
    """One entry per signal in signal order, also where two signals are the same document."""
    signals = tuple(raw(range(n), range(n)) for n in lengths)
    ids = tuple(map(content_hash, signals))
    names = tuple(f"s{n}" for n in range(len(signals))) if labelled else ()
    columns = tuple(range(2, 2 + len(names)))
    planned = planned_documents(
        ReadSignals(content_ids=ids, signals=signals, labels=names, columns=columns)
    )
    assert planned.signals == tuple(
        PlannedSignal(content_id=cid, label=label, axis_unit="eV", value_unit="a.u.", n_points=n)
        for cid, label, n in zip(ids, names or (None,) * len(ids), lengths, strict=True)
    )
    plain = planned_documents(ReadSignals(content_ids=ids, signals=signals))
    assert planned.preview_digest == plain.preview_digest
