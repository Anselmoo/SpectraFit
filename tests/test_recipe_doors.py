"""Notebook, MCP and TOML give one step: equal node digests for every registered prepare kind.

Each case writes the same step three ways, the doors: as the keyword call of the notebook function,
as the JSON argument of the MCP commit tool and as a TOML table. Every door runs in its own
fresh project on the same raw signals; the result of the run is turned into a step list with
`lineage_of` and `step_list_of`, and the node digests of that list (`node_digests`, which
read the list alone) are compared. The contract: one step written through any door is one
node of the recipe graph, so the three doors yield the same step list and equal node digests.
The raw entries are fixed per signal, so a digest differs only if a door built a different step.
"""

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from pydantic import BaseModel, JsonValue
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw
from tests.step_examples import (
    StepExample,
    examples_of_new_kinds,
    notebook_call,
    signal_of,
    toml_table,
)

import spectrafit as sf
from spectrafit.mcp import build_server
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.prep.derivative import SavitzkyGolay
from spectrafit.prep.despike import Hampel
from spectrafit.prep.mask import ValueRange
from spectrafit.prep.regrid import BinFactor
from spectrafit.prep.smooth import GaussianKernel
from spectrafit.prep.union import load_step_toml
from spectrafit.project.approval import ApprovalGate, HumanApproval
from spectrafit.project.hashing import content_hash
from spectrafit.project.operations import commit_step
from spectrafit.project.recipe import Lineage, lineage_of
from spectrafit.project.replay_artefact import step_list_of
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.step_list import RawEntry, node_digests
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps import registered_steps
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

type Ids = dict[str, str]
"""Content id of each raw signal, by the name the cases use: ``a``, ``b`` and ``k``."""

type Notebook = Callable[[Ids, ProjectSession], PreparedSignal]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Case(BaseModel):
    """One prepare kind written for the three doors.

    Attributes:
        mcp (dict[str, JsonValue]): The ``step`` argument of the MCP tool; ``@a`` and ``@b``
            are replaced by the content ids of the raw signals.
        toml (str): The TOML table; ``{a}``, ``{b}`` and ``{k}`` are replaced likewise.
    """

    mcp: dict[str, JsonValue]
    toml: str


def _scan(seed: int) -> RawSignal:
    values = np.random.default_rng(seed).normal(0.0, 1.0, 40)
    return raw(np.arange(40.0), values, np.ones(40))


def _kinetic() -> RawSignal:
    return raw([-1.0, 0.0, 0.5, 2.0], [0.0, 0.1, 0.8, 0.4], axis_unit="ps", value_unit="mOD")


def _velocities(seed: int) -> RawSignal:
    values = np.random.default_rng(seed).normal(1e3, 30.0, 40)
    return raw(np.linspace(-10.0, 10.0, 40), values, axis_unit="mm/s", value_unit="counts")


SIGNALS: Final[dict[str, RawSignal]] = {
    "a": _scan(1),
    "b": _scan(2),
    "k": _kinetic(),
    "sample": _velocities(3),
    "iron": _velocities(4),
}
"""The raw signals every door starts from; ``k`` is the only one with a picosecond axis and the
last two, a sample and its velocity standard, have one in mm/s."""

CALIBRATION: Final = VelocityCalibration(
    reference=content_hash(SIGNALS["iron"]),
    gain=1.02,
    offset=0.05,
    gain_sigma=1e-3,
    offset_sigma=2e-3,
    correlation=0.0,
    resolved_lines=6,
)

NOTEBOOK: Final[dict[str, Notebook]] = {
    "calibrate_velocity": lambda ids, session: (
        sf.calibrate_velocity(
            source=ids["sample"], reference=ids["iron"], calibration=CALIBRATION, project=session
        ).signal
    ),
    "combine": lambda ids, session: (
        sf.combine(
            source=ids["a"],
            other=ids["b"],
            operation="difference",
            ratio_floor=1e-9,
            project=session,
        ).signal
    ),
    "derivative": lambda ids, session: (
        sf.derivative(
            source=ids["a"], method=SavitzkyGolay(window=5, polyorder=2), project=session
        ).signal
    ),
    "despike": lambda ids, session: (
        sf.despike(source=ids["a"], method=Hampel(window_x=10.0), project=session).signal
    ),
    "mask": lambda ids, session: (
        sf.mask(
            source=ids["a"], methods=(ValueRange(hi=1.0),), reason="clip", project=session
        ).signal
    ),
    "merge": lambda ids, session: (
        sf.merge(sources=(ids["a"], ids["b"]), weighting="equal", project=session).signal
    ),
    "regrid": lambda ids, session: (
        sf.regrid(
            source=ids["a"], method="bin_mean", target=BinFactor(factor=(4,)), project=session
        ).signal
    ),
    "shift_t0": lambda ids, session: (
        sf.shift_t0(source=ids["k"], shift_ps=0.5, project=session).signal
    ),
    "smooth": lambda ids, session: (
        sf.smooth(source=ids["a"], method=GaussianKernel(sigma_points=1.5), project=session).signal
    ),
}
"""The keyword call of the notebook function of each registered prepare kind."""

CASES: Final[dict[str, Case]] = {
    "calibrate_velocity": Case(
        mcp={
            "source": "@sample",
            "reference": "@iron",
            "calibration": {
                "reference": "@iron",
                "gain": 1.02,
                "offset": 0.05,
                "gain_sigma": 1e-3,
                "offset_sigma": 2e-3,
                "correlation": 0.0,
                "resolved_lines": 6,
            },
        },
        toml='source = "{sample}"\nreference = "{iron}"\n[calibration]\n'
        'reference = "{iron}"\ngain = 1.02\n'
        "offset = 0.05\ngain_sigma = 1e-3\noffset_sigma = 2e-3\ncorrelation = 0.0\n"
        "resolved_lines = 6\n",
    ),
    "combine": Case(
        mcp={
            "source": "@a",
            "other": "@b",
            "operation": "difference",
            "ratio_floor": 1e-9,
        },
        toml='source = "{a}"\nother = "{b}"\noperation = "difference"\nratio_floor = 1e-9\n',
    ),
    "derivative": Case(
        mcp={
            "source": "@a",
            "method": {"method": "savitzky_golay", "window": 5, "polyorder": 2},
        },
        toml='source = "{a}"\n[method]\nmethod = "savitzky_golay"\nwindow = 5\npolyorder = 2\n',
    ),
    "despike": Case(
        mcp={"source": "@a", "method": {"method": "hampel", "window_x": 10.0}},
        toml='source = "{a}"\n[method]\nmethod = "hampel"\nwindow_x = 10.0\n',
    ),
    "mask": Case(
        mcp={"source": "@a", "methods": [{"method": "value_range", "hi": 1.0}], "reason": "clip"},
        toml='source = "{a}"\nreason = "clip"\n[[methods]]\nmethod = "value_range"\nhi = 1.0\n',
    ),
    "merge": Case(
        mcp={"sources": ["@a", "@b"], "weighting": "equal"},
        toml='sources = ["{a}", "{b}"]\nweighting = "equal"\n',
    ),
    "regrid": Case(
        mcp={
            "source": "@a",
            "method": "bin_mean",
            "target": {"kind": "factor", "factor": [4]},
        },
        toml='source = "{a}"\nmethod = "bin_mean"\n[target]\nkind = "factor"\nfactor = [4]\n',
    ),
    "shift_t0": Case(
        mcp={"source": "@k", "shift_ps": 0.5}, toml='source = "{k}"\nshift_ps = 0.5\n'
    ),
    "smooth": Case(
        mcp={"source": "@a", "method": {"method": "gaussian", "sigma_points": 1.5}},
        toml='source = "{a}"\n[method]\nmethod = "gaussian"\nsigma_points = 1.5\n',
    ),
}
"""MCP and TOML: the same step as a JSON argument and as a TOML table, per prepare kind."""

WRITTEN: Final = frozenset(CASES)
"""The prepare kinds written by hand above, in every notation."""

NEW: Final = examples_of_new_kinds(WRITTEN)
"""Every later kind, with the example of its own test module (`StepExample`)."""


def _new_case(example: StepExample) -> Case:
    """Write an example as a case; the braces of its inline TOML tables survive `_fill`.

    Args:
        example (StepExample): The example.

    Returns:
        Case: The JSON argument and the TOML table.
    """
    table = toml_table(example).replace("{", "{{").replace("}", "}}")
    return Case(mcp=example.step, toml=re.sub(r'"@(\w+)"', r'"{\1}"', table))


def _new_notebook(kind: str, example: StepExample) -> Notebook:
    return lambda ids, session: signal_of(notebook_call(kind, example, ids, session))


CASES.update({kind: _new_case(example) for kind, example in NEW.items()})
NOTEBOOK.update({kind: _new_notebook(kind, example) for kind, example in NEW.items()})

REGISTERED: Final = tuple(sorted(cls.kind for cls in registered_steps() if cls.unit == "prepare"))
DOORS: Final = ("notebook", "mcp", "toml")


def _fresh_project(base: Path, door: str) -> tuple[ProjectSession, Ids]:
    """Bind a new project and store the raw signals in it.

    Args:
        base (Path): The test's folder.
        door (str): The door the project is for; names its folder.

    Returns:
        tuple[ProjectSession, Ids]: The session and the content id of each raw signal.
    """
    root = base / door
    root.mkdir()
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    return session, {name: session.store.put(signal) for name, signal in SIGNALS.items()}


def _made(session: ProjectSession, ids: Ids) -> PreparedSignal:
    """Take the one prepared signal the session made.

    Args:
        session (ProjectSession): The session after one door ran one step.
        ids (Ids): The raw signals, which are stored and not made.

    Returns:
        PreparedSignal: The document the step made.
    """
    made = [
        doc
        for content_id, doc in session.workspace.documents.items()
        if content_id not in ids.values()
    ]
    assert len(made) == 1
    assert isinstance(made[0], PreparedSignal)
    return made[0]


def _node_digests_of(
    session: ProjectSession, ids: Ids, prepared: PreparedSignal
) -> tuple[str, ...]:
    """Write a step list from the lineage of a result and take its node digests.

    Args:
        session (ProjectSession): The session that ran the step.
        ids (Ids): The raw signals by name.
        prepared (PreparedSignal): The result.

    Returns:
        tuple[str, ...]: One node digest per step of the lineage.
    """
    lineage = lineage_of(prepared, session.workspace)
    assert isinstance(lineage, Lineage)
    names = {content_id: name for name, content_id in ids.items()}
    entries = tuple(
        RawEntry(
            file=f"{names[root.content_id]}.dat",
            source_path=f"raw/{names[root.content_id]}.dat",
            reader="columns",
            options={},
            signal=0,
            sha256=hashlib.sha256(names[root.content_id].encode()).hexdigest(),
        )
        for root in lineage.recipe.roots
    )
    return node_digests(step_list_of(lineage.recipe, entries))


def _fill(text: str, ids: Ids) -> str:
    return text.format(**ids)


def _fill_json(value: JsonValue, ids: Ids) -> JsonValue:
    """Replace ``@name`` strings of an MCP argument by content ids.

    Args:
        value (JsonValue): The argument.
        ids (Ids): The raw signals by name.

    Returns:
        JsonValue: The argument with the ids written in.
    """
    if isinstance(value, str) and value.startswith("@"):
        return ids[value[1:]]
    if isinstance(value, list):
        return [_fill_json(item, ids) for item in value]
    if isinstance(value, dict):
        return {key: _fill_json(item, ids) for key, item in value.items()}
    return value


async def _run_door(base: Path, kind: str, door: str) -> tuple[str, tuple[str, ...]]:
    """Run one kind through one door in a fresh project.

    Args:
        base (Path): The test's folder.
        kind (str): The prepare kind.
        door (str): ``notebook``, ``mcp`` or ``toml``.

    Returns:
        tuple[str, tuple[str, ...]]: The content id of the result and the node digests of its
            step list.
    """
    session, ids = _fresh_project(base, door)
    case = CASES[kind]
    returned: PreparedSignal | None = None
    if door == "notebook":
        returned = NOTEBOOK[kind](ids, session)
    elif door == "mcp":
        arguments = {"step": _fill_json(case.mcp, ids)}
        async with Client(
            build_server(project=session, gate=ApprovalGate(agent_commits=True))
        ) as client:
            file_tool_proposal(session, f"prep_{kind}", arguments["step"])
            dry = await client.call_tool(f"prep_{kind}_commit", arguments)
            assert dry.structured_content is not None
            token = dry.structured_content["confirm_token"]
            await client.call_tool(f"prep_{kind}_commit", {**arguments, "confirm_token": token})
    else:
        step = load_step_toml(f'step = "{kind}"\n' + _fill(case.toml, ids))
        commit_step(
            step,
            approval=HumanApproval(preview_digest=None),
            project=session,
            gate=None,
            door="library",
        )
    prepared = _made(session, ids)
    assert prepared.operation.name == kind
    assert returned is None or content_hash(returned) == content_hash(prepared)
    return content_hash(prepared), _node_digests_of(session, ids, prepared)


def test_the_cases_are_exactly_the_registered_prepare_kinds() -> None:
    """Nine kinds are written by hand; a later one brings its own example."""
    assert len(WRITTEN) == 9
    assert set(CASES) == set(NOTEBOOK) == set(REGISTERED)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(kind, id=f"{kind}-{n}of{len(REGISTERED)}")
        for n, kind in enumerate(REGISTERED, 1)
    ],
)
async def test_notebook_mcp_and_toml_give_equal_node_digests(kind: str, tmp_path: Path) -> None:
    """Per kind: an MCP tool and a TOML table exist, and the three doors give one node list."""
    session, _ = _fresh_project(tmp_path, "tools")
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert {f"prep_{kind}", f"prep_{kind}_commit"} <= names
    ids = {name: content_hash(signal) for name, signal in SIGNALS.items()}
    table = load_step_toml(f'step = "{kind}"\n' + _fill(CASES[kind].toml, ids))
    assert table.kind == kind
    results = {door: await _run_door(tmp_path, kind, door) for door in DOORS}
    digests = {door: result[1] for door, result in results.items()}
    assert len(digests["notebook"]) >= 1
    assert all(len(digest) == 64 for digest in digests["notebook"])
    assert digests["mcp"] == digests["notebook"]
    assert digests["toml"] == digests["notebook"]
    assert {result[0] for result in results.values()} == {results["notebook"][0]}


async def test_two_kinds_never_share_a_node_digest(tmp_path: Path) -> None:
    """A digest names the step: the last node of each kind differs from every other kind's."""
    last = {}
    for kind in REGISTERED:
        base = tmp_path / kind
        base.mkdir()
        last[kind] = (await _run_door(base, kind, "notebook"))[1][-1]
    assert len(set(last.values())) == len(REGISTERED)
