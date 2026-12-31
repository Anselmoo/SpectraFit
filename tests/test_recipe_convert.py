"""Recipe views convert losslessly: TOML, Python, MCP calls and the graph.

A notebook calls the prepare functions in a fresh project; the recipe of its last result is read
from the lineage and exported through the doors (`sf.recipe_export`, the ``project_recipe_export``
MCP tool, ``sf recipe export`` and ``sf recipe show``). The TOML text is read back, turned into
Python, and that Python is executed in another fresh project holding the same raw signals; the TOML
of its result must be the same bytes and the same recipe hash. The recipe hash is the content id of
the step list; the raw entries of a step list are not recorded in a live project, so the tests hold
them fixed per raw signal, and a hash differs only where the steps, their inputs or their names
differ.
"""

import contextlib
import enum
import hashlib
import io
import json
import math
import runpy
import tempfile
import tomllib
from collections.abc import Callable, Generator
from pathlib import Path
from typing import ClassVar, Final, Literal

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw
from tests.step_examples import StepExample, examples_of_new_kinds, notebook_call

import spectrafit as sf
from spectrafit.cli._adapter import app, run_cli
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.types import FitResult
from spectrafit.mcp import build_server
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.prep.derivative import CentralDifference, SavitzkyGolay
from spectrafit.prep.despike import Hampel
from spectrafit.prep.mask import ValueRange
from spectrafit.prep.regrid import BinFactor
from spectrafit.prep.smooth import GaussianKernel, MovingAverage
from spectrafit.prep.smooth import SavitzkyGolay as SmoothingSavitzkyGolay
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.operations import run_view_step
from spectrafit.project.recipe import (
    Binding,
    Lineage,
    Recipe,
    RecipeRoot,
    RecipeStep,
    RootRef,
    StepRef,
    lineage_of,
)
from spectrafit.project.recipe_views import (
    RecipeGraph,
    RecipeViewError,
    _toml_value,
    load_recipe_toml,
    named_recipe,
    recipe_graph,
    recipe_mcp,
    recipe_python,
    recipe_toml,
)
from spectrafit.project.replay_artefact import step_list_of
from spectrafit.project.session import (
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.step_list import RawEntry, effective_names, node_digests
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.schema import Document
from spectrafit.steps import Effect, Step, TextView, Unit, registered_steps
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

type Chained = Callable[[str, ProjectSession], BaseModel]
"""One notebook call that reads the signal of the given content id in the given project."""


def _id(output: BaseModel) -> str:
    """Take the content id of a prepare step's output.

    Args:
        output (BaseModel): What a notebook call returned.

    Returns:
        str: The id of the signal it made.
    """
    content_id = getattr(output, "content_id", None)
    assert isinstance(content_id, str)
    return content_id


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _scan(seed: int) -> RawSignal:
    """Build a 40-point picosecond scan, so every prepare kind, ``shift_t0`` too, can read it.

    Args:
        seed (int): The noise seed.

    Returns:
        RawSignal: The scan.
    """
    axis = np.linspace(-2.0, 6.0, 40)
    values = np.random.default_rng(seed).normal(1.0, 0.3, 40)
    return raw(axis, values, np.ones(40), axis_unit="ps", value_unit="mOD")


def _velocities(seed: int) -> RawSignal:
    """Build a scan on a velocity axis, the only one ``calibrate_velocity`` reads.

    Args:
        seed (int): The noise seed.

    Returns:
        RawSignal: 40 points in mm/s.
    """
    values = np.random.default_rng(seed).normal(1.0, 0.3, 40)
    return raw(np.linspace(-9.0, 9.0, 40), values, np.ones(40), axis_unit="mm/s", value_unit="mOD")


SIGNALS: Final[dict[str, RawSignal]] = {
    "a": _scan(1),
    "b": _scan(2),
    "sample": _velocities(3),
    "iron": _velocities(4),
}
"""The raw signals every project starts from, by the name the raw entries use."""

IDS: Final[dict[str, str]] = {name: content_hash(signal) for name, signal in SIGNALS.items()}

CHAINED: Final[dict[str, tuple[Chained, ...]]] = {
    "derivative": (
        lambda s, p: sf.derivative(
            source=s, method=SavitzkyGolay(window=5, polyorder=2), project=p
        ),
        lambda s, p: sf.derivative(source=s, method=CentralDifference(), project=p),
    ),
    "despike": (lambda s, p: sf.despike(source=s, method=Hampel(window_x=4.0, k=50.0), project=p),),
    "mask": (
        lambda s, p: sf.mask(source=s, methods=(ValueRange(hi=1e6),), reason="clip", project=p),
        lambda s, p: sf.mask(source=s, methods=(ValueRange(lo=-1e6),), reason="floor", project=p),
    ),
    "regrid": (
        lambda s, p: sf.regrid(
            source=s, method="bin_mean", target=BinFactor(factor=(2,)), project=p
        ),
    ),
    "shift_t0": (
        lambda s, p: sf.shift_t0(source=s, shift_ps=0.5, project=p),
        lambda s, p: sf.shift_t0(source=s, shift_ps=-0.25, project=p),
    ),
    "smooth": (
        lambda s, p: sf.smooth(source=s, method=MovingAverage(window=3), project=p),
        lambda s, p: sf.smooth(source=s, method=GaussianKernel(sigma_points=1.5), project=p),
    ),
}
"""The single-input kinds, each with valid parameter choices, called on the previous result."""

FIRST: Final[dict[str, Callable[[ProjectSession], BaseModel]]] = {
    "calibrate_velocity": lambda p: sf.calibrate_velocity(
        source=IDS["sample"],
        reference=IDS["iron"],
        calibration=VelocityCalibration(
            reference=IDS["iron"],
            gain=1.02,
            offset=0.05,
            gain_sigma=1e-3,
            offset_sigma=2e-3,
            correlation=0.0,
            resolved_lines=6,
        ),
        project=p,
    ),
    "combine": lambda p: sf.combine(
        source=IDS["a"], other=IDS["b"], operation="difference", ratio_floor=1e-9, project=p
    ),
    "merge": lambda p: sf.merge(sources=(IDS["a"], IDS["b"]), weighting="equal", project=p),
    "raw": lambda p: sf.smooth(source=IDS["a"], method=MovingAverage(window=5), project=p),
}
"""The first step: one of the two-input kinds on both raw signals, or a smooth of one."""

WRITTEN: Final = frozenset({*CHAINED, *FIRST} - {"raw"})
"""The prepare kinds written by hand above."""

NEW: Final = examples_of_new_kinds(WRITTEN)
"""Every later kind, with the example of its own test module (``@k`` is ``a`` here)."""


def _new_first(kind: str, example: StepExample) -> Callable[[ProjectSession], BaseModel]:
    return lambda p: notebook_call(kind, example, {**IDS, "k": IDS["a"]}, p)


def _new_chained(kind: str, example: StepExample) -> tuple[Chained, ...]:
    return (lambda s, p: notebook_call(kind, example, {**IDS, "a": s}, p),)


CHAINED.update({k: _new_chained(k, example) for k, example in NEW.items() if example.chains})
FIRST.update({k: _new_first(k, example) for k, example in NEW.items() if not example.chains})

_NO_TIME: Final[dict[str, set[str]]] = {
    name: {"shift_t0"}
    if name == "calibrate_velocity" or (name in NEW and "@sample" in str(NEW[name].step))
    else set()
    for name in FIRST
}
"""The chained kinds that cannot read the axis a first step leaves."""

type Drawn = Callable[[str, ProjectSession, float], BaseModel]
"""One notebook call with a drawn number in one of its parameters."""

DRAWN: Final[dict[str, tuple[tuple[float, float], Drawn]]] = {
    "despike": (
        (20.0, 100.0),
        lambda s, p, x: sf.despike(source=s, method=Hampel(window_x=4.0, k=x), project=p),
    ),
    "mask": (
        (1e5, 1e7),
        lambda s, p, x: sf.mask(source=s, methods=(ValueRange(hi=x),), reason="clip", project=p),
    ),
    "shift_t0": ((-1.0, 1.0), lambda s, p, x: sf.shift_t0(source=s, shift_ps=x, project=p)),
    "smooth": (
        (0.5, 1.5),
        lambda s, p, x: sf.smooth(source=s, method=GaussianKernel(sigma_points=x), project=p),
    ),
}
"""The kinds whose numbers the notebook draws, each with the range that keeps it valid."""

FIRST_DRAWN: Final[
    dict[str, tuple[tuple[float, float], Callable[[ProjectSession, float], BaseModel]]]
] = {
    "combine": (
        (0.5, 2.0),
        lambda p, x: sf.combine(
            source=IDS["a"],
            other=IDS["b"],
            operation="sum",
            scale=x,
            ratio_floor=1e-9,
            project=p,
        ),
    ),
}
"""The first steps whose numbers the notebook draws."""

PREPARE: Final = tuple(sorted(cls.kind for cls in registered_steps() if cls.unit == "prepare"))
FORMS: Final = ("toml", "python", "mcp", "graph")


class Plan(BaseModel):
    """A notebook to run: the first step and the chained calls, by kind and choice.

    Attributes:
        first (str): A key of `FIRST`.
        chain (tuple[tuple[str, int, float | None], ...]): Kind, choice index into `CHAINED`
            and a drawn number for `DRAWN` (None: the fixed choice), in order.
        number (float | None): A drawn number for `FIRST_DRAWN`; None takes `FIRST`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    first: str
    chain: tuple[tuple[str, int, float | None], ...]
    number: float | None = None


@st.composite
def _plans(draw: st.DrawFn) -> Plan:
    """Draw a notebook of 1 to 8 steps over the 9 registered prepare kinds.

    Every step reads the result of the one before, so each is an ancestor of the last; at
    most one ``regrid`` keeps at least 20 points for the windows of the later steps.

    Args:
        draw (st.DrawFn): Hypothesis's draw.

    Returns:
        Plan: The notebook.
    """
    first = draw(st.sampled_from(sorted(FIRST)))
    # a velocity axis is not the picosecond axis shift_t0 reads
    kinds = st.sampled_from(sorted(set(CHAINED) - _NO_TIME[first]))
    length = draw(st.integers(min_value=0, max_value=7))
    chain: list[tuple[str, int, float | None]] = []
    for _ in range(length):
        kind = draw(kinds.filter(lambda k: k != "regrid" or [c[0] for c in chain].count(k) < 1))
        chain.append(
            (kind, draw(st.integers(0, len(CHAINED[kind]) - 1)), _number(draw, kind, DRAWN))
        )
    return Plan(first=first, chain=tuple(chain), number=_number(draw, first, FIRST_DRAWN))


def _number[T](
    draw: st.DrawFn, kind: str, table: dict[str, tuple[tuple[float, float], T]]
) -> float | None:
    """Draw a number for a kind that has a range, or None to keep its fixed choice.

    Args:
        draw (st.DrawFn): Hypothesis's draw.
        kind (str): The kind.
        table (dict[str, tuple[tuple[float, float], T]]): Ranges and calls by kind.

    Returns:
        float | None: The number, or None.
    """
    if kind not in table:
        return None
    low, high = table[kind][0]
    return draw(st.none() | st.floats(min_value=low, max_value=high, allow_nan=False))


@contextlib.contextmanager
def _project() -> Generator[ProjectSession]:
    """Bind a fresh project in a folder of its own that holds the raw signals.

    Yields:
        ProjectSession: The session, bound as the notebook binds it.
    """
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        init_project(root)
        session = open_project(root, policy=PathPolicy.LOCATE)
        for signal in SIGNALS.values():
            session.store.put(signal)
        yield session


def _run_plan(plan: Plan, session: ProjectSession) -> str:
    """Run a notebook and return the content id of its last result.

    Args:
        plan (Plan): The notebook.
        session (ProjectSession): The bound project.

    Returns:
        str: The id of the last result.
    """
    if plan.number is None:
        current = _id(FIRST[plan.first](session))
    else:
        current = _id(FIRST_DRAWN[plan.first][1](session, plan.number))
    for kind, choice, number in plan.chain:
        if number is None:
            current = _id(CHAINED[kind][choice](current, session))
        else:
            current = _id(DRAWN[kind][1](current, session, number))
    return current


def _raw_entry(name: str) -> RawEntry:
    return RawEntry(
        file=f"{name}.dat",
        source_path=f"raw/{name}.dat",
        reader="columns",
        options={},
        signal=0,
        sha256=hashlib.sha256(name.encode()).hexdigest(),
    )


def recipe_hash(recipe: Recipe) -> str:
    """The content id of the recipe's step list, with each raw signal's entry held fixed.

    Args:
        recipe (Recipe): The recipe.

    Returns:
        str: The recipe hash.
    """
    names = {content_id: name for name, content_id in IDS.items()}
    entries = tuple(_raw_entry(names[root.content_id]) for root in recipe.roots)
    return content_hash(step_list_of(recipe, entries))


def _lineage(session: ProjectSession, target: str) -> Lineage:
    found = lineage_of(session.fetch(target), session.workspace)
    assert isinstance(found, Lineage)
    return found


def _execute(python: str, session: ProjectSession) -> ProjectSession:
    """Execute a Python view in the folder of a bound project, as a user runs the script.

    Args:
        python (str): The script.
        session (ProjectSession): The project; the script binds it again by its folder.

    Returns:
        ProjectSession: The session the script bound, holding what it made.
    """
    script = session.project.root / "recipe.py"
    script.write_text(python, encoding="utf-8")
    with contextlib.chdir(session.project.root):
        namespace = runpy.run_path(str(script))
    bound = namespace["project"]
    assert isinstance(bound, ProjectSession)
    return bound


def _last_made(bound: ProjectSession, recipe: Recipe) -> str:
    """The content id of the one made document that no other made document reads.

    Args:
        bound (ProjectSession): The session after the script ran.
        recipe (Recipe): The recipe the script was made from.

    Returns:
        str: The id of the last result.
    """
    made = {
        cid: doc
        for cid, doc in bound.workspace.documents.items()
        if isinstance(doc, PreparedSignal)
    }
    read = {parent for doc in made.values() for parent in doc.parents}
    last = [cid for cid in made if cid not in read]
    assert len(last) == 1, (len(last), len(recipe.steps))
    return last[0]


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(plan=_plans())
def test_notebook_toml_python_toml_keeps_the_hash(plan: Plan) -> None:
    """Notebook -> TOML -> Python -> execute -> TOML: same bytes, same recipe hash."""
    with _project() as session:
        target = _run_plan(plan, session)
        lineage = _lineage(session, target)
        assert len(lineage.recipe.steps) == 1 + len(plan.chain)
        first = sf.recipe_export(target=target, to="toml", project=session).text
        loaded = load_recipe_toml(first, session.fetch)
        python = recipe_python(loaded)
        assert python == sf.recipe_export(target=target, to="python", project=session).text
        with _project() as other:
            bound = _execute(python, other)
            again = _last_made(bound, loaded)
            second = sf.recipe_export(target=again, to="toml", project=bound).text
            replayed = _lineage(bound, again).recipe
    assert second == first
    assert again == target
    assert recipe_hash(replayed) == recipe_hash(loaded) == recipe_hash(lineage.recipe)


def _single(kind: str, session: ProjectSession) -> str:
    """Run one notebook that holds the given kind twice where it can, and return its result.

    Args:
        kind (str): A registered prepare kind.
        session (ProjectSession): The bound project.

    Returns:
        str: The id of the last result.
    """
    if kind in FIRST:
        current = _id(FIRST[kind](session))
        return _id(CHAINED["smooth"][0](current, session))
    current = _id(FIRST["raw"](session))
    for choice in range(len(CHAINED[kind])):
        current = _id(CHAINED[kind][choice](current, session))
    return _id(CHAINED[kind][0](current, session)) if len(CHAINED[kind]) == 1 else current


KIND_PARAMS: Final = [
    pytest.param(kind, id=f"{kind}-{n}of{len(PREPARE)}") for n, kind in enumerate(PREPARE, 1)
]


def test_the_cases_are_the_registered_prepare_kinds() -> None:
    assert len(WRITTEN) == 9
    assert {"calibrate_velocity", "combine", "merge"} == WRITTEN - set(CHAINED)
    assert set(PREPARE) == WRITTEN | set(NEW) == set(CHAINED) | (set(FIRST) - {"raw"})


@pytest.mark.parametrize("kind", KIND_PARAMS)
def test_every_kind_reads_back_from_toml_and_python(kind: str) -> None:
    """Per kind: TOML reads back to the named recipe; Python executes to the same TOML."""
    with _project() as session:
        target = _single(kind, session)
        recipe = named_recipe(_lineage(session, target).recipe)
        text = recipe_toml(recipe)
        assert load_recipe_toml(text, session.fetch) == recipe
        assert f'kind = "{kind}"' in text
        with _project() as other:
            bound = _execute(recipe_python(recipe), other)
            again = _last_made(bound, recipe)
            assert recipe_toml(named_recipe(_lineage(bound, again).recipe)) == text
    names = effective_names(
        step_list_of(recipe, tuple(_raw_entry(n) for n in ("a", "b")[: len(recipe.roots)]))
    )
    assert sorted(names) == sorted({*names})
    if kind not in FIRST:
        assert sum(step.kind == kind for step in recipe.steps) >= 2


async def _replay_mcp(calls: JsonValue, session: ProjectSession) -> None:
    """Send each tool call of an MCP view: its dry run, then its commit with the token.

    Args:
        calls (JsonValue): The MCP view, a list of ``{tool, arguments}``.
        session (ProjectSession): The project the server binds.
    """
    assert isinstance(calls, list)
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        for call in calls:
            assert isinstance(call, dict)
            tool, arguments = call["tool"], call["arguments"]
            assert isinstance(tool, str)
            assert isinstance(arguments, dict)
            assert "confirm_token" not in arguments
            file_tool_proposal(session, tool, arguments["step"])
            dry = await client.call_tool(tool, arguments)
            assert dry.structured_content is not None
            token = dry.structured_content["confirm_token"]
            await client.call_tool(tool, {**arguments, "confirm_token": token})


@pytest.mark.parametrize("kind", [*KIND_PARAMS, pytest.param("chain", id="chain-of-8")])
async def test_the_mcp_calls_replayed_through_the_mcp_door_keep_the_hash(kind: str) -> None:
    """``--to mcp`` is a list of tool calls; replayed through the MCP server, same recipe hash."""
    with _project() as session:
        if kind == "chain":
            plan = Plan(
                first="merge",
                chain=(
                    ("smooth", 0, None),
                    ("derivative", 1, None),
                    ("despike", 0, None),
                    ("mask", 0, None),
                    ("regrid", 0, None),
                    ("shift_t0", 0, None),
                    ("smooth", 1, None),
                ),
            )
            target = _run_plan(plan, session)
        else:
            target = _single(kind, session)
        lineage = _lineage(session, target)
        text = sf.recipe_export(target=target, to="mcp", project=session).text
        calls = json.loads(text)
        assert calls == json.loads(
            json.dumps([c.model_dump(mode="json") for c in recipe_mcp(lineage)])
        )
        assert len(calls) == len(lineage.recipe.steps)
        with _project() as other:
            mcp_session = open_project(other.project.root, policy=PathPolicy.STRICT)
            await _replay_mcp(calls, mcp_session)
            replayed = _lineage(mcp_session, target)
    assert recipe_hash(replayed.recipe) == recipe_hash(lineage.recipe)
    assert replayed.step_outputs == lineage.step_outputs


async def test_the_mcp_calls_of_a_fit_leave_out_an_unset_seed_and_keep_a_set_one() -> None:
    """A fit's parameters hold ``seeded_from`` only when it is set; its calls replay either way."""
    with _project() as session:
        _stored_fit_target(session)
        first = str(session.runs.entries()[-1].content_id)
        recorded = _lineage(session, first).recipe
        fit = Fit.model_validate(
            {**recorded.steps[-1].parameters, "source": _lineage(session, first).step_outputs[-2]}
        )
        seeded = fit.model_copy(update={"seeded_from": first})
        again = run_view_step(seeded, FitResult, project=session, door="library")
        assert again.result_id is not None
        plain = recipe_mcp(_lineage(session, first))[-1].arguments["step"]
        kept = recipe_mcp(_lineage(session, again.result_id))[-1].arguments["step"]
        assert isinstance(plain, dict)
        assert isinstance(kept, dict)
        assert "seeded_from" not in plain
        assert kept["seeded_from"] == first
        assert Fit.model_validate(plain) == fit
        assert Fit.model_validate(kept) == seeded
        calls = json.loads(sf.recipe_export(target=first, to="mcp", project=session).text)
        with _project() as other:
            mcp_session = open_project(other.project.root, policy=PathPolicy.STRICT)
            await _replay_mcp(calls, mcp_session)
            assert _lineage(mcp_session, first).recipe.spec_key() == recorded.spec_key()


def _cli(arguments: list[str]) -> str:
    """Run the ``sf`` CLI in process and return what it wrote to standard output.

    Args:
        arguments (list[str]): The command line after ``sf``.

    Returns:
        str: Standard output, without the final newline.
    """
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = run_cli(app, arguments)
    assert code == 0, out.getvalue()
    return out.getvalue().removesuffix("\n")


def _stored_fit_target(session: ProjectSession) -> str:
    """Run a notebook ending in a committed fit, so the store keeps the lineage for a new process.

    Args:
        session (ProjectSession): The bound project.

    Returns:
        str: The id of the stored fitted signal's lineage head: the fit input.
    """
    from spectrafit.model.components import (  # noqa: PLC0415  # only this test fits
        FitModel,
        GaussianPeak,
        LinearBackground,
        ParameterSpec,
    )

    moved = _id(CHAINED["shift_t0"][0](IDS["a"], session))
    shifted = _id(CHAINED["mask"][0](moved, session))
    model = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=0.5),
                center=ParameterSpec(value=2.0),
                sigma=ParameterSpec(value=1.0),
            ),
            LinearBackground(
                id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=1.0)
            ),
        )
    )
    result = sf.fit(source=shifted, model=model, project=session)
    assert result.result is not None
    assert result.result.parents == (shifted,)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    return shifted


def test_the_graph_is_the_step_list_one_to_one_and_show_prints_the_toml() -> None:
    """``--to graph``: nodes and edges are the list's nodes and inputs; ``show`` prints TOML."""
    plan = Plan(
        first="combine",
        chain=(
            ("smooth", 0, None),
            ("smooth", 1, None),
            ("regrid", 0, None),
            ("derivative", 0, None),
        ),
    )
    with _project() as session:
        target = _run_plan(plan, session)
        recipe = named_recipe(_lineage(session, target).recipe)
        graph = RecipeGraph.model_validate_json(
            sf.recipe_export(target=target, to="graph", project=session).text
        )
        shown = sf.recipe_show(target=target, project=session).text
        stored = step_list_of(recipe, (_raw_entry("a"), _raw_entry("b")))
    names = effective_names(stored)
    assert graph == recipe_graph(recipe)
    assert [node.id for node in graph.roots] == [f"raw:{i}" for i in range(len(stored.raw))]
    assert [root.content_id for root in graph.roots] == [IDS["a"], IDS["b"]]
    assert [(node.id, node.kind) for node in graph.steps] == [
        (name, step.kind) for name, step in zip(names, stored.steps, strict=True)
    ]
    expected = {
        (
            f"raw:{node.index}" if node.origin == "raw" else names[node.index],
            names[number],
            binding.field,
            slot,
        )
        for number, step in enumerate(stored.steps)
        for binding in step.inputs
        for slot, node in enumerate(binding.nodes)
    }
    edges = [(edge.producer, edge.consumer, edge.field, edge.slot) for edge in graph.edges]
    assert len(edges) == len(set(edges)) == len(expected)
    assert set(edges) == expected
    assert names == ("combine", "smooth_1", "smooth_2", "regrid", "derivative")
    assert shown == recipe_toml(recipe)
    assert shown.startswith("version = 1\n")
    assert len(node_digests(stored)) == len(graph.steps)
    with _project() as session:
        stored_target = _stored_fit_target(session)
        printed = _cli(
            ["recipe", "show", "--target", stored_target, "--project", str(session.project.root)]
        )
        lineage = _lineage(session, stored_target)
    assert printed == recipe_toml(lineage.recipe)
    assert printed.startswith('version = 1\n\n[steps.shift_t0]\nkind = "shift_t0"\n')


def test_show_prints_the_toml_at_the_cli_and_every_door_gives_one_text() -> None:
    """CLI, notebook and MCP give the same text for every form; ``sf recipe show`` is TOML."""
    with _project() as session:
        target = _stored_fit_target(session)
        root = str(session.project.root)
        notebook = {
            form: sf.recipe_export(target=target, to=form, project=session).text for form in FORMS
        }
        cli = {
            form: json.loads(
                _cli(
                    [
                        "recipe",
                        "export",
                        "--target",
                        target,
                        "--to",
                        form,
                        "--project",
                        root,
                        "--json",
                    ]
                )
            )["text"]
            for form in FORMS
        }
        grouped = {
            form: json.loads(
                _cli(
                    [
                        "project",
                        "recipe-export",
                        "--target",
                        target,
                        "--to",
                        form,
                        "--project",
                        root,
                        "--json",
                    ]
                )
            )["text"]
            for form in FORMS
        }
        shown = _cli(["recipe", "show", "--target", target, "--project", root])
    assert cli == notebook == grouped
    assert shown == notebook["toml"]
    assert shown.startswith('version = 1\n\n[steps.shift_t0]\nkind = "shift_t0"\n')
    assert "[steps.mask]" in shown


async def test_the_mcp_tools_give_the_notebook_text() -> None:
    with _project() as session:
        target = _single("smooth", session)
        expected = {
            form: sf.recipe_export(target=target, to=form, project=session).text for form in FORMS
        }
        strict = open_project(session.project.root, policy=PathPolicy.STRICT)
        strict.replace_workspace(session.workspace)
        async with Client(build_server(project=strict)) as client:
            names = {tool.name for tool in await client.list_tools()}
            got = {}
            for form in FORMS:
                answer = await client.call_tool(
                    "project_recipe_export", {"step": {"target": target, "to": form}}
                )
                assert answer.structured_content is not None
                got[form] = answer.structured_content["text"]
            shown = await client.call_tool("project_recipe_show", {"step": {"target": target}})
    assert {"project_recipe_show", "project_recipe_export"} <= names
    assert "project_recipe_export_commit" not in names
    assert got == expected
    assert shown.structured_content is not None
    assert shown.structured_content["text"] == expected["toml"]


ROOT: Final = RecipeRoot(content_id=IDS["a"], result_digest="sha256:" + "0" * 64)


def _smooth_step(**update: JsonValue) -> RecipeStep:
    parameters: dict[str, JsonValue] = {
        "step": "smooth",
        "method": {"method": "moving_average", "window": 3},
        "mask_policy": "raise",
        "short_run": "copy_unsmoothed",
    }
    return RecipeStep(
        kind="smooth",
        parameters={**parameters, **update},
        inputs=(Binding(field="source", nodes=(RootRef(root=0),), many=False),),
    )


def _fetch(content_id: str) -> Document:
    return SIGNALS["a"] if content_id == IDS["a"] else SIGNALS["b"]


def test_a_toml_with_an_unknown_kind_is_refused() -> None:
    text = f'version = 1\n\n[steps.x]\nkind = "no_such_kind"\ninputs = ["{IDS["a"]}"]\n'
    with pytest.raises(RecipeViewError, match="no_such_kind"):
        load_recipe_toml(text, _fetch)


def test_a_toml_input_that_names_a_later_or_unknown_step_is_refused() -> None:
    text = (
        'version = 1\n\n[steps.smooth]\nkind = "smooth"\ninputs = ["later"]\n'
        'method = { method = "moving_average", window = 3 }\n'
    )
    with pytest.raises(RecipeViewError, match="later"):
        load_recipe_toml(text, _fetch)


def test_a_toml_that_is_not_toml_or_has_no_steps_is_refused() -> None:
    with pytest.raises(RecipeViewError):
        load_recipe_toml("version = [", _fetch)
    with pytest.raises(RecipeViewError):
        load_recipe_toml("version = 1\n", _fetch)


@pytest.mark.parametrize(
    "steps",
    [
        '[steps.undo]\nkind = "undo"\ninputs = []\noperation_id = 1\n',
        (
            '[steps.undo]\nkind = "undo"\ninputs = []\noperation_id = 1\n\n'
            '[steps.smooth]\nkind = "smooth"\ninputs = ["undo"]\n'
            'method = { method = "moving_average", window = 3 }\n'
        ),
    ],
    ids=["alone", "read-by-a-later-step"],
)
def test_a_toml_without_any_raw_signal_is_refused(steps: str) -> None:
    """The step takes no input, so ``inputs = []`` is right for it but nothing can be replayed."""
    with pytest.raises(RecipeViewError, match="no step reads a stored raw signal: undo") as caught:
        load_recipe_toml(f"version = 1\n\n{steps}", _fetch)
    assert "content id" in caught.value.next_step


def test_a_toml_whose_parameters_the_step_refuses_is_refused() -> None:
    text = (
        f'version = 1\n\n[steps.smooth]\nkind = "smooth"\ninputs = ["{IDS["a"]}"]\n'
        'method = { method = "moving_average", window = 4 }\n'
    )
    with pytest.raises(RecipeViewError, match="smooth"):
        load_recipe_toml(text, _fetch)


def test_a_toml_input_that_is_no_raw_signal_is_refused() -> None:
    with _project() as session:
        made = _id(FIRST["raw"](session))
        text = (
            f'version = 1\n\n[steps.smooth]\nkind = "smooth"\ninputs = ["{made}"]\n'
            'method = { method = "moving_average", window = 3 }\n'
        )
        with pytest.raises(RecipeViewError, match="raw signal"):
            load_recipe_toml(text, session.fetch)


def test_a_value_toml_cannot_write_is_refused_and_every_other_is_written_exactly() -> None:
    """No registered kind dumps these values yet; the writer still refuses or writes them."""
    with pytest.raises(RecipeViewError, match="null"):
        _toml_value([1, None], "x")
    with pytest.raises(RecipeViewError, match="64 bits"):
        _toml_value(2**63, "x")
    assert _toml_value(-(2**63), "x") == str(-(2**63))
    with pytest.raises(RecipeViewError, match="surrogate"):
        _toml_value("\ud800", "x")
    value: JsonValue = {
        "a": None,
        "b": [1.5, float("inf"), float("-inf"), True, False],
        "c d": '\x7f\t\b\f\r\n"\\\x01',
        "e": {},
    }
    text = _toml_value(value, "x")
    assert text == (
        "{ b = [1.5, inf, -inf, true, false], "
        '"c d" = "\\u007F\\t\\b\\f\\r\\n\\"\\\\\\u0001", e = {} }'
    )
    back = tomllib.loads(f"v = {text}")["v"]
    assert back == {key: item for key, item in value.items() if item is not None}
    assert math.isnan(tomllib.loads(f"v = {_toml_value(float('nan'), 'x')}")["v"])


def test_a_parameter_that_is_not_the_canonical_dump_is_refused() -> None:
    recipe = Recipe(roots=(ROOT,), steps=(_smooth_step(mask_policy="nonsense"),))
    with pytest.raises(RecipeViewError):
        recipe_toml(recipe)


def test_a_step_name_python_cannot_bind_or_a_chosen_name_is_refused_by_the_python_view() -> None:
    keyword = Recipe(roots=(ROOT,), steps=(_smooth_step().model_copy(update={"name": "is"}),))
    with pytest.raises(RecipeViewError, match="name"):
        recipe_python(keyword)
    chosen = Recipe(roots=(ROOT,), steps=(_smooth_step().model_copy(update={"name": "clip"}),))
    assert "[steps.clip]" in recipe_toml(chosen)
    with pytest.raises(RecipeViewError, match="name"):
        recipe_python(chosen)


def test_a_step_no_lineage_reaches_is_refused_by_the_python_view() -> None:
    first = _smooth_step()
    second = _smooth_step(method={"method": "moving_average", "window": 5})
    recipe = named_recipe(Recipe(roots=(ROOT,), steps=(first, second)))
    with pytest.raises(RecipeViewError, match="lineage"):
        recipe_python(recipe)


def test_a_toml_name_survives_toml_and_the_graph() -> None:
    step = _smooth_step().model_copy(update={"name": "clip"})
    recipe = Recipe(roots=(ROOT,), steps=(step,))
    text = recipe_toml(recipe)
    assert load_recipe_toml(text, _fetch).steps[0].name == "clip"
    assert [node.id for node in recipe_graph(recipe).steps] == ["clip"]


def test_the_doors_refuse_a_raw_target_and_an_unbound_call() -> None:
    with _project() as session, pytest.raises(RecipeViewError, match="raw signal"):
        sf.recipe_export(target=IDS["a"], to="toml", project=session)
    with pytest.raises(ProjectBindingError):
        sf.recipe_show(target=IDS["a"])


def test_a_recipe_step_list_has_one_input_order() -> None:
    """A combine's two inputs keep their fields: swapped, the recipe hash differs."""
    with _project() as session:
        target = _id(FIRST["combine"](session))
        recipe = named_recipe(_lineage(session, target).recipe)
    text = recipe_toml(recipe)
    swapped = text.replace(f'"{IDS["a"]}", "{IDS["b"]}"', f'"{IDS["b"]}", "{IDS["a"]}"')
    assert swapped != text
    other = load_recipe_toml(swapped, _fetch)
    assert recipe_hash(other) != recipe_hash(recipe)
    assert other.steps[0].inputs == (
        Binding(field="source", nodes=(RootRef(root=0),), many=False),
        Binding(field="other", nodes=(RootRef(root=1),), many=False),
    )
    assert isinstance(other.steps[0].inputs[0].nodes[0], RootRef)
    assert not isinstance(other.steps[0].inputs[0].nodes[0], StepRef)


def test_two_equal_steps_or_a_parameter_given_as_an_input_are_refused() -> None:
    twin = Recipe(roots=(ROOT,), steps=(_smooth_step(), _smooth_step()))
    with pytest.raises(RecipeViewError, match="not a valid step list"):
        recipe_toml(twin)
    text = (
        f'version = 1\n\n[steps.smooth]\nkind = "smooth"\ninputs = ["{IDS["a"]}"]\n'
        f'source = "{IDS["b"]}"\nmethod = {{ method = "moving_average", window = 3 }}\n'
    )
    with pytest.raises(RecipeViewError, match="input field source"):
        load_recipe_toml(text, _fetch)


def test_bindings_out_of_field_order_or_parameters_short_of_the_dump_are_refused() -> None:
    source = Binding(field="source", nodes=(RootRef(root=0),), many=False)
    other = Binding(field="other", nodes=(RootRef(root=1),), many=False)
    parameters: dict[str, JsonValue] = {
        "step": "combine",
        "operation": "difference",
        "scale": 1.0,
        "ratio_floor": 1e-09,
    }
    roots = (ROOT, RecipeRoot(content_id=IDS["b"], result_digest=ROOT.result_digest))
    swapped = RecipeStep(kind="combine", parameters=parameters, inputs=(other, source))
    with pytest.raises(RecipeViewError, match="binds"):
        recipe_toml(Recipe(roots=roots, steps=(swapped,)))
    short = RecipeStep(
        kind="combine",
        parameters={k: v for k, v in parameters.items() if k != "scale"},
        inputs=(source, other),
    )
    with pytest.raises(RecipeViewError, match="own form"):
        recipe_toml(Recipe(roots=roots, steps=(short,)))


@pytest.mark.parametrize(
    ("table", "match"),
    [
        pytest.param('[steps.Bad]\nkind = "smooth"\ninputs = []\n', "not a step name", id="name"),
        pytest.param("[steps.smooth]\ninputs = []\n", "kind as a string", id="kind"),
        pytest.param('[steps.smooth]\nkind = "smooth"\ninputs = "x"\n', "inputs", id="inputs"),
        pytest.param(
            '[steps.combine]\nkind = "combine"\ninputs = ["{a}"]\n', "gives 1 inputs", id="count"
        ),
        pytest.param(
            '[steps.merge]\nkind = "merge"\ninputs = ["{a}", "{a}", "{b}"]\n'
            '[steps.smooth]\nkind = "smooth"\ninputs = ["{a}", "{b}"]\n',
            "gives 2 inputs",
            id="spare",
        ),
    ],
)
def test_a_malformed_step_table_is_refused(table: str, match: str) -> None:
    text = "version = 1\n\n" + table.replace("{a}", IDS["a"]).replace("{b}", IDS["b"])
    with pytest.raises(RecipeViewError, match=match):
        load_recipe_toml(text, _fetch)


def test_roots_keep_the_lineage_order_where_it_differs_from_the_first_use() -> None:
    """In ``combine(source=b, other=smooth(a))`` the file reads ``a`` first, the lineage ``b``."""
    with _project() as session:
        smoothed = _id(FIRST["raw"](session))
        target = _id(
            sf.combine(
                source=IDS["b"], other=smoothed, operation="sum", ratio_floor=1e-9, project=session
            )
        )
        recipe = named_recipe(_lineage(session, target).recipe)
        text = recipe_toml(recipe)
        loaded = load_recipe_toml(text, session.fetch)
        with _project() as other:
            bound = _execute(recipe_python(loaded), other)
            again = _last_made(bound, loaded)
            replayed = named_recipe(_lineage(bound, again).recipe)
    assert [root.content_id for root in recipe.roots] == [IDS["b"], IDS["a"]]
    assert text.index(IDS["a"]) < text.index(IDS["b"])
    assert loaded == recipe
    assert recipe_toml(replayed) == text
    assert recipe_hash(replayed) == recipe_hash(recipe)


def test_two_classes_of_one_name_are_imported_under_two_names() -> None:
    """``smooth.SavitzkyGolay`` and ``derivative.SavitzkyGolay`` in one script, both executed."""
    with _project() as session:
        smoothed = _id(
            sf.smooth(
                source=IDS["a"],
                method=SmoothingSavitzkyGolay(window=5, polyorder=2),
                project=session,
            )
        )
        target = _id(CHAINED["derivative"][0](smoothed, session))
        recipe = named_recipe(_lineage(session, target).recipe)
        python = recipe_python(recipe)
        with _project() as other:
            bound = _execute(python, other)
            again = _last_made(bound, recipe)
    assert "from spectrafit.prep.smooth import SavitzkyGolay\n" in python
    assert "import SavitzkyGolay as derivative_SavitzkyGolay\n" in python
    assert "method=derivative_SavitzkyGolay(window=5, polyorder=2)" in python
    assert again == target


class _Speed(enum.StrEnum):
    FAST = "fast"
    SLOW = "slow"


class _Inner(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    level: int = 0
    label: str = "x"


class _Holder:
    class Nested(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

        flag: bool = False


class _Planted(Step):
    """A step of value types no registered kind has, planted in a test registry.

    Attributes:
        step (Literal['planted']): The discriminator.
        source (ContentHash): The input.
        speed (_Speed): An enumeration.
        inner (_Inner): A nested model.
        table (dict[str, int]): A mapping.
        pair (tuple[int, ...]): A tuple.
        scale (float | int): A number whose default is the integer 1.
        maybe (list[float | None]): A list that may hold a null.
        big (int): An integer without bound.
        tags (frozenset[str]): A set.
        nested (_Holder.Nested): A model that is no top-level class.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted"
    summary: ClassVar[str] = "A planted step."
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    step: Literal["planted"] = "planted"
    source: ContentHash
    speed: _Speed = _Speed.FAST
    inner: _Inner = _Inner()
    table: dict[str, int] = Field(default_factory=dict)
    pair: tuple[int, ...] = ()
    scale: float | int = 1
    maybe: list[float | None] = Field(default_factory=list)
    big: int = 0
    tags: frozenset[str] = frozenset()
    nested: _Holder.Nested = _Holder.Nested()


class _PlantedInputs(Step):
    """A step with a field named like a key of the TOML view, planted in a test registry.

    Attributes:
        source (ContentHash): The input.
        inputs (str): The field.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_inputs"
    summary: ClassVar[str] = "A planted step."
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    source: ContentHash
    inputs: str = ""


def _planted(**fields: JsonValue) -> Recipe:
    """Build a one-step recipe of the planted kind.

    Args:
        **fields (JsonValue): Parameters that differ from the defaults.

    Returns:
        Recipe: The recipe with the step's canonical parameters.
    """
    step = _Planted.model_validate({"source": IDS["a"], **fields})
    parameters = TypeAdapter(dict[str, JsonValue]).validate_json(
        step.model_dump_json(exclude={"source"})
    )
    binding = Binding(field="source", nodes=(RootRef(root=0),), many=False)
    return Recipe(
        roots=(ROOT,), steps=(RecipeStep(kind="planted", parameters=parameters, inputs=(binding,)),)
    )


@pytest.fixture
def planted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "spectrafit.steps._REGISTRY", {"planted": _Planted, "planted_inputs": _PlantedInputs}
    )


@pytest.mark.structural
@pytest.mark.usefixtures("planted")
def test_every_value_type_is_written_as_python_and_read_back_from_toml() -> None:
    recipe = _planted(
        speed="slow", inner={"level": 2}, table={"a": 1}, pair=[3], scale=2.5, maybe=[1.0], big=7
    )
    text = recipe_toml(recipe)
    assert load_recipe_toml(text, _fetch).steps == recipe.steps
    python = recipe_python(recipe)
    assert (
        f"planted = sf.planted(source={IDS['a']!r}, speed=_Speed.SLOW, inner=_Inner(level=2), "
        "table={'a': 1}, pair=(3,), scale=2.5, maybe=[1.0], big=7, project=project)"
    ) in python
    assert f"from {_Speed.__module__} import _Inner, _Speed\n" in python


@pytest.mark.usefixtures("planted")
def test_a_parameter_named_like_a_toml_key_is_refused_by_the_toml_view() -> None:
    binding = Binding(field="source", nodes=(RootRef(root=0),), many=False)
    step = RecipeStep(kind="planted_inputs", parameters={"inputs": ""}, inputs=(binding,))
    with pytest.raises(RecipeViewError, match="key of the TOML view"):
        recipe_toml(Recipe(roots=(ROOT,), steps=(step,)))


@pytest.mark.usefixtures("planted")
@pytest.mark.parametrize(
    ("fields", "form", "match"),
    [
        pytest.param({"maybe": [1.0, None]}, "toml", "null", id="null-item"),
        pytest.param({"big": 2**64}, "toml", "64 bits", id="big"),
        pytest.param({"tags": ["x"]}, "python", "frozenset", id="set"),
        pytest.param({"scale": 1.0}, "python", "does not come back", id="int-default"),
        pytest.param({"nested": {"flag": True}}, "python", "imported by name", id="nested"),
    ],
)
def test_a_value_a_view_cannot_write_is_refused(
    fields: dict[str, JsonValue], form: str, match: str
) -> None:
    recipe = _planted(**fields)
    write = recipe_toml if form == "toml" else recipe_python
    with pytest.raises(RecipeViewError, match=match):
        write(recipe)
