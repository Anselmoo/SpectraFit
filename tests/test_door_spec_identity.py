"""One fit, three doors, one SpecKey; the TOML view is that spec.

The same synthetic fit (a Gaussian on a line, seeded noise, one CSV) is set up in a fresh project
through the notebook (``sf.read``, ``sf.fit``), the CLI (``sf read read``, ``sf fit fit``) and the
MCP tools (``read_read_commit``, ``fit_fit_commit``). Each door then names the SpecKey of the fit's
recipe by committing it (``sf.commit``, ``sf project commit``, MCP ``project_commit_commit``);
the run ledger of each project holds the SpecKey, the stored recipe is read back from the store, and
the notebook commit returns the key too. The expected key is
written out by hand below: the RFC 8785 text of the spec and the preimage ``spectrafit/spec/v1``,
the numerics epoch and that text, hashed with hashlib. The TOML view is exported from the stored
recipe and read back; each edit of it is loaded again and must change exactly the edited field.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from pydantic import BaseModel, JsonValue
from tests.agent_proposals import file_tool_proposal

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.project.recipe import Lineage, Recipe, lineage_of
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_toml, recipe_toml
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import PathPolicy, ProjectPath

pytestmark = [pytest.mark.anyio]

OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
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


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _project(base: Path, door: str) -> Path:
    folder = base / door
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(7).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


PARAMETER: Final = '{{"max":null,"min":{lo},"value":{value},"vary":true}}'
"""One parameter in the RFC 8785 form: keys sorted, ``4.0`` written ``4``, ``1e-08`` ``1e-8``."""


def _canonical_spec(root_digest: str) -> bytes:
    """Write the spec of the fit by hand, in the RFC 8785 form, never through our code.

    Args:
        root_digest (str): The answer identity of the stored raw signal.

    Returns:
        bytes: The canonical text of ``{version, roots, steps}``.
    """
    amplitude = PARAMETER.format(lo="null", value="4")
    center = PARAMETER.format(lo="null", value="7109.5")
    sigma = PARAMETER.format(lo="0.01", value="1")
    zero = PARAMETER.format(lo="null", value="0")
    gaussian = (
        f'{{"amplitude":{amplitude},"center":{center},"id":"p1","kind":"gaussian","sigma":{sigma}}}'
    )
    line = f'{{"id":"bg","intercept":{zero},"kind":"linear","slope":{zero}}}'
    settings = '{"convergence_tolerance":1e-12,"iteration_limit":200,"kind":"trf"}'
    binding = '{"field":"source","many":false,"nodes":[{"root":0}]}'
    parameters = f'{{"model":{{"components":[{gaussian},{line}]}},"settings":{settings}}}'
    step = f'{{"inputs":[{binding}],"kind":"fit","parameters":{parameters}}}'
    return f'{{"roots":["{root_digest}"],"steps":[{step}],"version":1}}'.encode()


def _hand_key(root_digest: str) -> str:
    preimage = b"spectrafit/spec/v1\n" + str(NUMERICS_EPOCH).encode() + b"\n"
    return "sha256:" + hashlib.sha256(preimage + _canonical_spec(root_digest)).hexdigest()


class _Planned(BaseModel):
    """The ``planned`` part of a commit answer.

    Attributes:
        documents (tuple[str, ...]): The content ids the commit made.
    """

    documents: tuple[str, ...]


class _Done(BaseModel):
    """The part of a commit answer this test reads.

    Attributes:
        planned (_Planned | None): What the commit made.
    """

    planned: _Planned | None = None


class Door(BaseModel):
    """What one door made.

    Attributes:
        spec_key (str | None): The SpecKey the door's commit view names.
        result_id (str): The content id of the fit result.
        root (Path): The project folder.
    """

    spec_key: str | None
    result_id: str
    root: Path


def _ledger_key(root: Path) -> str | None:
    """Read the SpecKey the run ledger of the project recorded for its one stored run.

    Args:
        root (Path): The project folder, read in a fresh session.

    Returns:
        str | None: The SpecKey of the run.
    """
    (run,) = sf.open_project(root).runs.entries()
    assert run.status == "stored"
    return run.spec_key


def _recipe_of(door: Door) -> tuple[ProjectSession, Recipe]:
    """Read the recipe of the stored result of a door in a fresh session.

    Args:
        door (Door): A door after its commit.

    Returns:
        tuple[ProjectSession, Recipe]: The bound session and the lineage's recipe.
    """
    session = sf.open_project(door.root)
    lineage = lineage_of(session.fetch(door.result_id), session.workspace)
    assert isinstance(lineage, Lineage)
    return session, lineage.recipe


def _notebook(base: Path) -> Door:
    root = _project(base, "notebook")
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert result.result_id is not None
    committed = sf.commit(target=result.result_id, project=session)
    assert committed.spec_key == _ledger_key(root)
    return Door(spec_key=_ledger_key(root), result_id=result.result_id, root=root)


def _cli(base: Path, capsys: pytest.CaptureFixture[str]) -> Door:
    root = _project(base, "cli")
    read = ("read", "read", "--project", str(root), "--path", "spectrum.csv")
    assert (
        run_cli(app, [*read, "--options", OPTIONS.model_dump_json(), "--yes", "--json"]) == codes.OK
    )
    (source,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    fit = ("fit", "fit", "--project", str(root), "--source", source)
    assert run_cli(app, [*fit, "--model", MODEL.model_dump_json(), "--yes", "--json"]) == codes.OK
    result_id = str(json.loads(capsys.readouterr().out)["result_id"])
    commit = ("project", "commit", "--project", str(root), "--target", result_id)
    assert run_cli(app, [*commit, "--yes", "--json"]) == codes.OK
    return Door(spec_key=_ledger_key(root), result_id=result_id, root=root)


async def _mcp_commit(
    client: Client[FastMCPTransport],
    session: ProjectSession,
    tool: str,
    step: dict[str, JsonValue],
) -> _Done:
    """Call a commit tool as an agent does: once for the token, once with it.

    Args:
        client (Client[FastMCPTransport]): The MCP client.
        session (ProjectSession): The project the server binds; it gets the proposal.
        tool (str): The ``*_commit`` tool.
        step (dict[str, JsonValue]): The ``step`` argument.

    Returns:
        _Done: The structured answer of the second call.
    """
    file_tool_proposal(session, tool, step)
    dry = await client.call_tool(tool, {"step": step})
    assert dry.structured_content is not None
    done = await client.call_tool(
        tool, {"step": step, "confirm_token": dry.structured_content["confirm_token"]}
    )
    assert done.structured_content is not None
    return _Done.model_validate(done.structured_content)


async def _mcp(base: Path) -> Door:
    root = _project(base, "mcp")
    session = open_project(root, policy=PathPolicy.STRICT)
    options = json.loads(OPTIONS.model_dump_json())
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        read = await _mcp_commit(
            client, session, "read_read_commit", {"path": "spectrum.csv", "options": options}
        )
        assert read.planned is not None
        (source,) = read.planned.documents
        model = json.loads(MODEL.model_dump_json())
        await _mcp_commit(client, session, "fit_fit_commit", {"source": source, "model": model})
        (result_id,) = session.operations.entries()[-1].result_ids
        await _mcp_commit(client, session, "project_commit_commit", {"target": result_id})
    return Door(spec_key=_ledger_key(root), result_id=result_id, root=root)


def _root_digest(recipe: Recipe) -> str:
    (root,) = recipe.roots
    return root.result_digest


async def test_one_fit_through_python_cli_and_mcp_has_one_spec_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The three doors name one SpecKey, and it is the hand-hashed key of the written-out spec."""
    notebook = _notebook(tmp_path)
    cli = _cli(tmp_path, capsys)
    mcp = await _mcp(tmp_path)
    keys = {notebook.spec_key, cli.spec_key, mcp.spec_key}
    assert len(keys) == 1
    (key,) = keys
    assert key is not None
    recipes = [_recipe_of(door)[1] for door in (notebook, cli, mcp)]
    assert recipes[0].spec() == recipes[1].spec() == recipes[2].spec()
    assert [recipe.spec_key() for recipe in recipes] == [key, key, key]
    assert key == _hand_key(_root_digest(recipes[0]))


EDITS: Final = {
    "start value": (
        r"amplitude = \{ value = 4\.0,",
        "amplitude = { value = 4.5,",
        "steps.0.parameters.model.components.0.amplitude.value",
    ),
    "lower bound": (
        r"min = 0\.01,",
        "min = 0.02,",
        "steps.0.parameters.model.components.0.sigma.min",
    ),
    "vary flag": (
        r"(center = \{ value = 7109\.5, vary = )true",
        r"\1false",
        "steps.0.parameters.model.components.0.center.vary",
    ),
    "iteration cap": (
        r"iteration_limit = 200",
        "iteration_limit = 201",
        "steps.0.parameters.settings.iteration_limit",
    ),
    "tolerance": (
        r"convergence_tolerance = [^,\s]+",
        "convergence_tolerance = 1e-7",
        "steps.0.parameters.settings.convergence_tolerance",
    ),
    "component id": (r'id = "bg"', 'id = "base"', "steps.0.parameters.model.components.1.id"),
    "solver": (r'kind = "trf"', 'kind = "lm"', "steps.0.parameters.settings.kind"),
}
"""One edit of the TOML view per spec field class: regex, replacement, the field it changes."""

KEEPS: Final = {
    "step name": ("[steps.fit]", "[steps.the_first_fit]"),
    "comment": ("version = 1\n", "# a note\nversion = 1\n"),
    "blank lines": ("\n[steps.fit]", "\n\n\n[steps.fit]"),
}
"""Edits that are no part of the spec: a step's name, comments, blank lines."""


def _key_of_text(text: str, session: ProjectSession) -> str:
    return load_recipe_toml(text, session.fetch).spec_key()


@pytest.fixture
def exported(tmp_path: Path) -> tuple[Door, ProjectSession, str]:
    door = _notebook(tmp_path)
    session, recipe = _recipe_of(door)
    return door, session, recipe_toml(recipe)


def test_the_toml_view_reads_back_to_a_spec_with_the_same_spec_key(
    exported: tuple[Door, ProjectSession, str],
) -> None:
    """Export, read back: the same spec, the same SpecKey, and the key the door stored."""
    door, session, text = exported
    _, recipe = _recipe_of(door)
    back = load_recipe_toml(text, session.fetch)
    assert back.spec() == recipe.spec()
    assert back.spec_key() == recipe.spec_key() == door.spec_key
    assert door.spec_key == _hand_key(_root_digest(back))


def test_a_recipe_file_refuses_an_option_of_another_solver_with_every_other_error(
    exported: tuple[Door, ProjectSession, str],
) -> None:
    """The file a person edits is refused with all its errors at once."""
    _, session, text = exported
    edited, edits = re.subn(
        r"settings = \{[^}]*\}",
        'settings = { kind = "trf", initial_trust_radius = 2.0, iteration_limit = 0, '
        'convergence_tolerance = "tight", max_iterations = 5 }',
        text,
    )
    assert edits == 1
    with pytest.raises(RecipeViewError) as caught:
        load_recipe_toml(edited, session.fetch)
    _, _, errors = caught.value.problem.partition("refuses its parameters: ")
    assert errors.split("; ") == [
        (
            "settings.iteration_limit: Input should be greater than or equal to 1 "
            "(choose a value inside the allowed range)"
        ),
        (
            "settings.convergence_tolerance: Input should be a valid number "
            "(write a value of the expected type)"
        ),
        (
            "settings.initial_trust_radius: 'initial_trust_radius' is no option of the selected "
            "solver trf (remove the option or fix its spelling)"
        ),
        (
            "settings.max_iterations: 'max_iterations' is no option of the selected solver trf "
            "(remove the option or fix its spelling)"
        ),
    ]


def _flat(value: JsonValue, prefix: str = "") -> dict[str, JsonValue]:
    """Flatten a spec to leaf paths; a list is keyed by index.

    Args:
        value (JsonValue): The spec or a part of it.
        prefix (str): The path so far.

    Returns:
        dict[str, JsonValue]: Leaf path to value, ``steps.0.parameters.settings.kind``.
    """
    if isinstance(value, dict):
        out: dict[str, JsonValue] = {}
        for key, item in value.items():
            out.update(_flat(item, f"{prefix}.{key}" if prefix else key))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(_flat(item, f"{prefix}.{index}" if prefix else str(index)))
        return out
    return {prefix: value}


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_editing_the_toml_changes_the_spec_key(
    exported: tuple[Door, ProjectSession, str], edit: str
) -> None:
    """An edited value is that one value of the spec: the SpecKey changes, no other field does."""
    door, session, text = exported
    pattern, new, field = EDITS[edit]
    edited, count = re.subn(pattern, new, text)
    assert count == 1
    before = load_recipe_toml(text, session.fetch)
    after = load_recipe_toml(edited, session.fetch)
    assert after.spec_key() != before.spec_key() == door.spec_key
    old, now = _flat(before.spec()), _flat(after.spec())
    changed = {path for path in old.keys() | now.keys() if old.get(path) != now.get(path)}
    assert changed == {field}


@pytest.mark.parametrize("edit", sorted(KEEPS))
def test_what_the_spec_does_not_hold_leaves_the_spec_key(
    exported: tuple[Door, ProjectSession, str], edit: str
) -> None:
    """A step's name, a comment and blank lines are text, not spec: the SpecKey stays."""
    door, session, text = exported
    old, new = KEEPS[edit]
    assert text.count(old) == 1
    assert _key_of_text(text.replace(old, new), session) == door.spec_key
