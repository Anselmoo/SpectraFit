"""The contract and the registry of technique modules.

The three reference modules are read from the registry and run through one contract test. The
door test sends the slots of each module through the CLI, the notebook and MCP by the steps the
doors already have, and scans the module code for door imports. Expected positions, slot names
and the oracle (`scipy.optimize.curve_fit` on hand-written line shapes) are written here, not
taken from the modules.
"""

import ast
import asyncio
import json
import pickle
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from importlib.util import resolve_name
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
import typer
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from scipy.optimize import curve_fit
from tests.agent_proposals import file_proposal
from tests.mcp_pages import read_oversize
from typer._click.core import Command
from typer.core import TyperGroup

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.types import FitRequest
from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import OversizeSummary
from spectrafit.model.catalogue import kernel_catalogue
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec, ParamRef
from spectrafit.model.templates import (
    TemplateNameClashError,
    library,
    resolve_template,
    template_entries,
)
from spectrafit.model.templates.techniques import CU_K_ALPHA, CU_K_EDGE, RIXS_LOSS_CUT
from spectrafit.modules import (
    TechniqueModule,
    module_entries,
    register_module,
    registry,
    run_example,
    technique_module,
)
from spectrafit.modules.contract import (
    SLOTS,
    ExampleCheck,
    LensDerived,
    LensParameter,
    LensRowError,
    ModuleContractError,
    ReaderPreset,
    Slot,
    lens_units,
    read_lens,
    slot_problem,
)
from spectrafit.modules.examples import ExampleNotFoundError, _failures, example_table
from spectrafit.modules.recipes import UNBOUND, PrepRecipe, RecipeInputError, bind_step, chain
from spectrafit.modules.registry import ModuleNameClashError, UnknownModuleError, registered_modules
from spectrafit.prep.derivative import CentralDifference, Derivative
from spectrafit.prep.despike import Despike, Hampel
from spectrafit.prep.mask import Mask, Ranges, XRange
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import BinFactor, Regrid
from spectrafit.prep.time import ChirpCorrect, ChirpModel
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.commit_step import ProjectCommit
from spectrafit.project.hashing import content_hash
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.project.step_list import StepBinding, StepEntry, StepNode
from spectrafit.reading.columns import ColumnsOptions, TableFormat, read_columns
from spectrafit.reading.read_step import Read
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import Report, ReportError
from spectrafit.report.synthetic_steps import Simulate
from spectrafit.steps import UNIT_PACKAGE, UNIT_PREFIX, Step, registered_steps
from spectrafit.steps.paths import PathPolicy, ProjectPath
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.spec import SyntheticSignal

PACKAGE: Final = Path(registry.__file__).parent
SOURCE_ROOT: Final = PACKAGE.parents[1]
TEMPLATES: Final = PACKAGE.parent / "model" / "templates" / "techniques.py"
OUTPUT: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
DOORS: Final = ("spectrafit.cli", "spectrafit.mcp", "spectrafit.notebook", "spectrafit._facade")
EDGE: Final = ParamRef(kind="arctan_step", id="edge", param="center")
_EDGE_CENTER: Final = f"{EDGE.id}.{EDGE.param}"

EXPECTED: Final[dict[str, dict[Slot, tuple[str, ...]]]] = {
    "mossbauer": {
        "kernels": ("lorentzian", "constant"),
        "readers": ("velocity_counts_sigma",),
        "prep_recipes": (),
        "starting_values": ("fe57_doublet", "alpha_iron_sextet"),
        "report_lenses": ("doublet_lines", "sextet_lines"),
        "example_data": ("doublet", "alpha_iron"),
    },
    "rixs": {
        "kernels": ("gaussian", "lorentzian", "pseudo_voigt", "true_voigt", "constant", "linear"),
        "readers": ("loss_cut", "map_rows"),
        "prep_recipes": ("loss_window",),
        "starting_values": ("rixs_loss_cut",),
        "report_lenses": ("loss_feature",),
        "example_data": ("loss_cut",),
    },
    "xas": {
        "kernels": (
            "arctan_step",
            "erfc_step",
            "tanh_step",
            "gaussian",
            "lorentzian",
            "pseudo_voigt",
            "true_voigt",
            "constant",
            "linear",
            "quadratic",
        ),
        "readers": ("energy_mu_sigma",),
        "prep_recipes": ("deglitch",),
        "starting_values": ("cu_k_edge",),
        "report_lenses": ("edge_and_white_line",),
        "example_data": ("cu_k_edge",),
    },
    "xes": {
        "kernels": ("lorentzian", "gaussian", "pseudo_voigt", "true_voigt", "constant", "linear"),
        "readers": ("energy_counts_sigma",),
        "prep_recipes": ("despike_and_bin",),
        "starting_values": ("cu_k_alpha",),
        "report_lenses": ("main_line",),
        "example_data": ("cu_k_alpha",),
    },
}
"""The modules SpectraFit ships and the names in their six slots, in slot order."""


@pytest.fixture
def own_registry(monkeypatch: pytest.MonkeyPatch) -> dict[str, TechniqueModule]:
    """Give the test its own registry and added templates, so what it registers is gone after.

    Returns:
        dict[str, TechniqueModule]: The copy, with the shipped modules in it.
    """
    copy = {module.name: module for module in registered_modules()}
    monkeypatch.setattr(registry, "_REGISTRY", copy)
    monkeypatch.setattr(library, "_ADDED", {})
    return copy


def _listing() -> dict[str, dict[Slot, tuple[str, ...]]]:
    """Give the public listing as slots by module name.

    Returns:
        dict[str, dict[Slot, tuple[str, ...]]]: The entries by slot, by module.
    """
    return {
        entry.name: {slot.slot: slot.entries for slot in entry.slots} for entry in module_entries()
    }


def _without(slot: Slot, module: TechniqueModule) -> TechniqueModule:
    """Build the module again with one slot left out.

    Returns:
        TechniqueModule: A new, validated module.
    """
    given_slots = {name: getattr(module, name) for name in SLOTS if name != slot}
    return TechniqueModule.model_validate({"name": "plug", "title": "Plug", **given_slots})


@pytest.mark.usefixtures("own_registry")
def test_the_registry_lists_the_six_slots_and_refuses_a_module_without_kernels() -> None:
    """Each installed module is listed with six slots; no kernels is a typed error naming them."""
    assert _listing() == EXPECTED
    assert [[slot.slot for slot in entry.slots] for entry in module_entries()] == [list(SLOTS)] * 4
    assert len(SLOTS) == 6

    # an installed module that fills only the required slot is listed with all six too
    register_module(TechniqueModule(name="plug", title="Plug", kernels=("gaussian",)))
    plug: dict[Slot, tuple[str, ...]] = {
        "kernels": ("gaussian",),
        "readers": (),
        "prep_recipes": (),
        "starting_values": (),
        "report_lenses": (),
        "example_data": (),
    }
    assert _listing() == {**EXPECTED, "plug": plug}

    # kernels missing: refused whether the other slots are filled or not, and not listed
    for module in (
        TechniqueModule(name="bare", title="Bare"),
        _without("kernels", technique_module("xas")).model_copy(update={"name": "bare"}),
    ):
        with pytest.raises(ModuleContractError, match="slot kernels: it is required") as refused:
            register_module(module)
        assert refused.value.slot == "kernels"
        assert refused.value.module == "bare"
        assert _listing() == {**EXPECTED, "plug": plug}


def _contract_failures(module: TechniqueModule) -> list[str]:
    """Run the one contract test on a module: its slots, then every example through them.

    Returns:
        list[str]: What fails; empty for a module that passes.
    """
    failures: list[str] = []
    problem = slot_problem(module)
    if problem is not None:
        failures.append(f"{problem.slot}: {problem.problem}")
        return failures
    failures += [f"{slot} is empty" for slot in SLOTS if not getattr(module, slot)]
    for example in module.example_data:
        run = run_example(module, example.name)
        failures += run.failures
        if run.reading is None:
            failures.append(f"{example.name} is read by no lens")
            continue
        failures += [
            f"{row.name} has no sigma" for row in run.reading.parameters if row.sigma is None
        ]
        failures += [f"{row.name} has no value" for row in run.reading.derived if row.value is None]
    return failures


def test_the_three_reference_modules_pass() -> None:
    """XAS, XES and RIXS pass the same contract test: 3 modules, 0 failures."""
    modules = [technique_module(name) for name in ("xas", "xes", "rixs")]
    results = [(module.name, _contract_failures(module)) for module in modules]
    assert results == [("xas", []), ("xes", []), ("rixs", [])]
    assert [module.starting_values for module in modules] == [
        (CU_K_EDGE,),
        (CU_K_ALPHA,),
        (RIXS_LOSS_CUT,),
    ]


@pytest.mark.parametrize(
    ("name", "points", "masked"),
    [
        ("xas", 401, ()),
        # 801 file lines are 800 points below one header line; bins of two
        ("xes", 400, ()),
        # -2 to 6 eV in steps of 0.02: point 50 is at -1 eV and point 300 at 4 eV, both kept
        ("rixs", 401, (*range(50), *range(301, 401))),
    ],
)
def test_the_recipe_prepares_exactly_the_points_the_fit_is_meant_to_see(
    name: str, points: int, masked: tuple[int, ...]
) -> None:
    """A changed window or bin of a recipe moves a point, which the fit alone would not show."""
    module = technique_module(name)
    data = run_example(module, module.example_data[0].name).fit.request.data
    assert (len(data.x), tuple(data.masked)) == (points, masked)


def test_the_contract_test_fails_a_module_whose_example_misses_its_value() -> None:
    xas = technique_module("xas")
    example = xas.example_data[0]
    off = example.tests[0].model_copy(update={"expected": 8981.5})
    wrong = xas.model_copy(update={"example_data": (example.model_copy(update={"tests": (off,)}),)})
    (failure,) = _contract_failures(wrong)
    assert _EDGE_CENTER in failure
    assert "8981.5" in failure
    empty = xas.model_copy(update={"example_data": ()})
    assert _contract_failures(empty) == ["example_data is empty"]


type _Vector = npt.NDArray[np.float64]


def _xas_curve(x: _Vector, a: float, c: float, s: float, h: float, p: float, w: float, b: float) -> _Vector:  # fmt: skip  # noqa: E501, PLR0913, PLR0917  # curve_fit passes one number per parameter
    step = a * (0.5 + np.arctan((x - c) / s) / np.pi)
    return step + h * np.exp(-0.5 * ((x - p) / w) ** 2) + b


def _xes_curve(x: _Vector, h: float, c: float, s: float, b: float) -> _Vector:
    main = h / (1.0 + ((x - c) / s) ** 2)
    return main + 0.5 * h / (1.0 + ((x - c + 19.95) / s) ** 2) + b


def _rixs_curve(x: _Vector, a: float, c: float, s: float, h: float, p: float, w: float, b: float) -> _Vector:  # fmt: skip  # noqa: E501, PLR0913, PLR0917  # curve_fit passes one number per parameter
    elastic = a * np.exp(-0.5 * ((x - c) / s) ** 2)
    return elastic + h * np.exp(-0.5 * ((x - p) / w) ** 2) + b


type _Names = tuple[tuple[str, str], ...]
"""Component id and parameter, in the order of the curve's arguments."""

ORACLES: Final[dict[str, tuple[Callable[..., _Vector], tuple[float, ...], _Names]]] = {
    "xas": (
        _xas_curve,
        (1.0, 8979.0, 1.5, 0.5, 8995.0, 3.0, 0.0),
        (
            ("edge", "amplitude"),
            ("edge", "center"),
            ("edge", "sigma"),
            ("white_line", "amplitude"),
            ("white_line", "center"),
            ("white_line", "sigma"),
            ("level", "c"),
        ),
    ),
    "xes": (
        _xes_curve,
        (500.0, 8047.78, 1.5, 1.0),
        (("ka_major", "amplitude"), ("ka_major", "center"), ("ka_major", "sigma"), ("level", "c")),
    ),
    "rixs": (
        _rixs_curve,
        (100.0, 0.0, 0.1, 50.0, 1.0, 0.2, 0.0),
        (
            ("elastic", "amplitude"),
            ("elastic", "center"),
            ("elastic", "sigma"),
            ("loss", "amplitude"),
            ("loss", "center"),
            ("loss", "sigma"),
            ("level", "c"),
        ),
    ),
}
"""Hand-written curve, start values and the fitted names they stand for, by module."""


@pytest.mark.parametrize("name", sorted(ORACLES))
def test_each_reference_fit_agrees_with_scipy_curve_fit(name: str) -> None:
    """The module's fit of its prepared example equals scipy's on hand-written line shapes."""
    module = technique_module(name)
    fit = run_example(module, module.example_data[0].name).fit
    curve, start, names = ORACLES[name]
    data = fit.request.data
    keep = np.ones(len(data.x), dtype=bool)
    keep[list(data.masked)] = False
    assert data.sigma is not None
    x, y, sigma = (np.asarray(column)[keep] for column in (data.x, data.y, data.sigma))
    best, covariance = curve_fit(curve, x, y, p0=start, sigma=sigma, absolute_sigma=True)
    errors = np.sqrt(np.diag(covariance))
    values = {tuple(p.name.split(".")): p.value for p in fit.outcome.parameters}
    sigmas = {tuple(p.name.split(".")): p.engine_sigma for p in fit.outcome.parameters}
    for parameter, value, error in zip(names, best, errors, strict=True):
        assert values[parameter] == pytest.approx(value, abs=1e-3 * error), parameter
        assert sigmas[parameter] == pytest.approx(error, rel=1e-3), parameter


def _docstrings(tree: ast.Module) -> set[int]:
    """Give the ids of the string nodes that are docstrings or texts of no effect.

    Returns:
        set[int]: ``id`` of each constant that is a statement of its own.
    """
    return {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}


def _folded(node: ast.expr | None) -> str | None:
    """Give the text of a string expression made of literals only.

    Returns:
        str | None: The text; None for anything that is known only at run time.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    parts: list[str | None] = [None]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [_folded(node.left), _folded(node.right)]
    elif isinstance(node, ast.FormattedValue):
        parts = [_folded(node.value)]
    elif isinstance(node, ast.JoinedStr):
        parts = [_folded(value) for value in node.values]
    known = [part for part in parts if part is not None]
    return "".join(known) if len(known) == len(parts) else None


DYNAMIC: Final = "a module named at run time"


def _imported_by_call(node: ast.Call, package: str) -> str | None:
    """Give the module an ``import_module`` or ``__import__`` call imports.

    Returns:
        str | None: The absolute name, `DYNAMIC` when it is no literal, None for another call.
    """
    function = node.func
    called = function.attr if isinstance(function, ast.Attribute) else None
    called = function.id if isinstance(function, ast.Name) else called
    if called not in {"import_module", "__import__"}:
        return None
    given = {str(keyword.arg): keyword.value for keyword in node.keywords}
    name = _folded(node.args[0] if node.args else given.get("name"))
    if name is None:
        return DYNAMIC
    anchor = _folded(node.args[1] if len(node.args) > 1 else given.get("package"))
    return resolve_name(name, anchor or package)


def _imports(source: str, package: str) -> list[str]:
    """Find every import of a source text, by statement or by call.

    Args:
        source: The source text.
        package: The package the file is in, to resolve relative imports.

    Returns:
        The absolute names, and `DYNAMIC` per import of a name known only at run time.
    """
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names += [f"{base}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Call):
            names += filter(None, [_imported_by_call(node, package)])
    return names


def _below(name: str, packages: tuple[str, ...]) -> bool:
    """Tell whether a dotted name is one of the packages or lies in one.

    Returns:
        bool: True for the package itself and everything below it.
    """
    return any(name == package or name.startswith(f"{package}.") for package in packages)


def _door_references(source: str, package: str) -> list[str]:
    """Find every reference of a module's code to a door: imports, and texts that name one.

    Args:
        source: The source text.
        package: The package the file is in, to resolve relative imports.

    Returns:
        The distinct absolute names below a door package and `DYNAMIC` for an import that the
        scan cannot resolve.
    """
    tree = ast.parse(source)
    texts = _docstrings(tree)
    strings = [
        text
        for node in ast.walk(tree)
        if isinstance(node, ast.expr) and id(node) not in texts
        if (text := _folded(node)) is not None
    ]
    names = dict.fromkeys((*_imports(source, package), *strings))
    return [name for name in names if name == DYNAMIC or _below(name, DOORS)]


def _package_of(path: Path) -> str:
    """Give the package a source file is in.

    Returns:
        str: Its dotted name, e.g. ``spectrafit.model.templates``.
    """
    return ".".join(path.relative_to(SOURCE_ROOT).parent.parts)


@pytest.mark.structural
@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import spectrafit.cli\n", "spectrafit.cli"),
        ("from spectrafit.mcp import serve\n", "spectrafit.mcp.serve"),
        ("from spectrafit import mcp\n", "spectrafit.mcp"),
        ("from ..cli import app\n", "spectrafit.cli.app"),
        ("from .. import mcp\n", "spectrafit.mcp"),
        ("def late():\n    import spectrafit.mcp._adapter\n", "spectrafit.mcp._adapter"),
        ("importlib.import_module('spectrafit.cli')\n", "spectrafit.cli"),
        ("import_module('.cli', 'spectrafit')\n", "spectrafit.cli"),
        ("import_module(name='.cli', package='spectrafit')\n", "spectrafit.cli"),
        ("import_module('..cli', __package__)\n", "spectrafit.cli"),
        ("import_module('spectrafit.' + 'cli')\n", "spectrafit.cli"),
        ("import_module(f'spectrafit.{\"mcp\"}')\n", "spectrafit.mcp"),
        ("name = 'spectrafit.' + 'cli'\n", "spectrafit.cli"),
        ("__import__('spectrafit.cli')\n", "spectrafit.cli"),
        ("import_module(name)\n", DYNAMIC),
        ("import_module('spectrafit.' + name)\n", DYNAMIC),
    ],
)
def test_the_scan_finds_a_planted_door_import(source: str, found: str) -> None:
    assert _door_references(source, "spectrafit.modules") == [found]


@pytest.mark.structural
def test_the_scan_resolves_a_relative_import_from_the_package_of_the_file() -> None:
    """Three dots reach a door from one package deeper, as in ``model/templates``."""
    assert _package_of(TEMPLATES) == "spectrafit.model.templates"
    for package in (_package_of(TEMPLATES), "spectrafit.modules.deeper"):
        assert _door_references("from ...cli import app\n", package) == ["spectrafit.cli.app"]
        assert _door_references("from ..cli import app\n", package) == []


@pytest.mark.structural
def test_the_scan_leaves_other_names_alone() -> None:
    source = '"""spectrafit.cli is a door."""\nfrom spectrafit.client import x\nimport json\n'
    assert _door_references(source, "spectrafit.modules") == []


_FRESH: Final = """
import json, sys
import spectrafit
from spectrafit.steps import registered_steps
kinds = [step.kind for step in registered_steps()]
from spectrafit.modules import module_entries
names = [entry.name for entry in module_entries()]
doors = [name for name in sys.modules if name.startswith(tuple(sys.argv[1:]))]
added = sorted({step.kind for step in registered_steps()} - set(kinds))
print(json.dumps({"names": names, "doors": doors, "added": added}))
"""


@pytest.mark.structural
def test_loading_every_module_loads_no_door_and_registers_no_step() -> None:
    """In a fresh process, whatever way an import is written."""
    run = subprocess.run(  # noqa: S603  # this interpreter on the text above
        [sys.executable, "-c", _FRESH, *DOORS], capture_output=True, text=True, check=True
    )
    names = ["mossbauer", "rixs", "xas", "xes"]
    assert json.loads(run.stdout) == {"names": names, "doors": [], "added": []}


def _command_names(command: Command) -> set[str]:
    """Give the names of a command and of every command below it.

    Returns:
        set[str]: The names, hyphens as underscores.
    """
    below = command.commands.values() if isinstance(command, TyperGroup) else ()
    return {str(command.name).replace("-", "_")}.union(*(_command_names(each) for each in below))


@pytest.mark.structural
def test_no_door_knows_a_module(tmp_path: Path) -> None:
    """No door imports the modules, and no command, tool or function is named after one."""
    doors = [
        path
        for door in ("cli", "mcp", "notebook")
        for path in (PACKAGE.parent / door).rglob("*.py")
    ]
    doors.append(PACKAGE.parent / "_facade.py")
    assert len(doors) > 4
    importing = {
        path.name
        for path in doors
        for name in _imports(path.read_text("utf-8"), _package_of(path))
        if _below(name, ("spectrafit.modules",))
    }
    assert importing == set()

    init_project(tmp_path)
    server = build_server(project=open_project(tmp_path, policy=PathPolicy.STRICT))

    async def tools() -> set[str]:
        async with Client(server) as client:
            return {tool.name for tool in await client.list_tools()}

    commands = _command_names(typer.main.get_command(app))
    offered = commands | asyncio.run(tools()) | set(sf.__all__)
    assert {step.kind for step in registered_steps()} <= commands
    assert {"report_build_report", "build_report"} <= offered
    own = {
        name
        for module, slots in EXPECTED.items()
        for name in (module, *(n for slot in SLOTS[1:] for n in slots[slot]))
    }
    assert {(one, name) for one in offered for name in own if name in one} == set()


type _Run = Callable[[Step], dict[str, JsonValue]]
"""Run one step at a door, committing it when it writes, and give its output as JSON."""


def _notebook(root: Path) -> _Run:
    session = sf.open_project(root)

    def run(step: Step) -> dict[str, JsonValue]:
        fields = {name: getattr(step, name) for name in type(step).model_fields}
        made = getattr(sf, step.kind)(**fields, project=session)
        assert isinstance(made, BaseModel)
        return OUTPUT.validate_json(made.model_dump_json())

    return run


def _command_line(root: Path, capsys: pytest.CaptureFixture[str]) -> _Run:
    """Run each step as its own ``sf`` command.

    Every command starts a new session, so a prepared signal is stored with ``sf project
    commit``, as a user does, before the next command names it.

    Returns:
        _Run: The runner.
    """

    def run(step: Step) -> dict[str, JsonValue]:
        arguments = [step.unit, step.kind.replace("_", "-"), "--project", str(root), "--json"]
        for name, value in step.model_dump(mode="json").items():
            if name in {"step", "static_subtraction"}:
                continue
            text = value if isinstance(value, str) else json.dumps(value)
            arguments += [f"--{name.replace('_', '-')}", text]
        if step.effect != "view":
            arguments.append("--yes")
        capsys.readouterr()
        code = run_cli(app, arguments)
        shown = capsys.readouterr()
        assert code == codes.OK, shown.err
        made = OUTPUT.validate_json(shown.out)
        if step.unit == "prepare":
            run(ProjectCommit(target=str(made["content_id"])))
        return made

    return run


def _mcp(root: Path) -> _Run:
    session = open_project(root, policy=PathPolicy.STRICT)
    server = build_server(project=session, gate=ApprovalGate(agent_commits=True))

    async def call(step: Step) -> dict[str, JsonValue]:
        tool = f"{UNIT_PREFIX[step.unit]}_{step.kind}"
        given_step = {"step": step.model_dump(mode="json")}
        async with Client(server) as client:
            view = await client.call_tool(tool, given_step)
            shown = view.structured_content
            assert shown is not None
            if set(shown) == set(OversizeSummary.model_fields):
                shown = await read_oversize(client, shown)
            if step.effect != "view":
                file_proposal(session, step)
                dry = await client.call_tool(f"{tool}_commit", given_step)
                assert dry.structured_content is not None
                token = {"confirm_token": dry.structured_content["confirm_token"]}
                await client.call_tool(f"{tool}_commit", given_step | token)
        return OUTPUT.validate_python(shown)

    return lambda step: asyncio.run(call(step))


class _AtDoor(BaseModel):
    """What one door gave for the example of a module.

    Attributes:
        kernels (tuple[float, ...]): The sum of one component per kernel, without noise.
        other_readers (dict[str, tuple[str, ...]]): Content ids by reader no example uses.
        prepared (str): Content id of the fitted signal.
        values (tuple[tuple[str, float], ...]): The fitted parameters.
        report (Report): The report, its door metadata made equal.
        kinds (tuple[str, ...]): The step kinds that were run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kernels: tuple[float, ...]
    other_readers: dict[str, tuple[str, ...]]
    prepared: str
    values: tuple[tuple[str, float], ...]
    report: Report
    kinds: tuple[str, ...]


def _stored_signals(read: dict[str, JsonValue]) -> tuple[str, ...]:
    """Give the content ids of the signals a read stored.

    Args:
        read: The signals (notebook), the plan of the files step (MCP view) or the outcome of
            its commit, which holds the plan (CLI).

    Returns:
        The content ids, in file order.
    """
    plan = read.get("planned", read)
    assert isinstance(plan, dict)
    ids = plan.get("documents", plan.get("content_ids"))
    assert isinstance(ids, list)
    return tuple(str(stored) for stored in ids)


MAP: Final = b"0 0.0 0.5 1.0 1.5\n8979.0 9 4 2 1\n8981.5 8 5 3 1\n8984.0 7 6 4 1\n"
"""A 3 x 4 RIXS map: energy loss in the first row, the incident energy in the first column."""

FILES: Final[dict[str, bytes]] = {"map_rows": MAP}
"""A file for each shipped reader that no example uses."""


def _every_kernel(module: TechniqueModule) -> FitModel:
    """Build a model with one component of each kind the kernels slot lists.

    Returns:
        FitModel: The sum, every parameter 1.
    """
    parameters = {entry.kind: entry.parameters for entry in kernel_catalogue()}
    return FitModel.model_validate(
        {
            "components": [
                {"kind": kind, "id": f"c_{kind}"}
                | {name: ParameterSpec(value=1.0) for name in parameters[kind]}
                for kind in module.kernels
            ]
        }
    )


def _through_a_door(module: TechniqueModule, root: Path, run: _Run) -> _AtDoor:
    """Send the six slots of a module through one door: simulate, read, prepare, fit, report.

    Every kernel is simulated and every reader reads a file, not only those of the example.

    Returns:
        _AtDoor: What came back.
    """
    (example,) = module.example_data
    (recipe,) = module.prep_recipes
    (template,) = module.starting_values
    (lens,) = module.report_lenses
    readers = {item.name: item for item in module.readers}
    steps: list[Step] = []

    def ran(step: Step) -> dict[str, JsonValue]:
        steps.append(step)
        return run(step)

    def simulated(model: FitModel) -> SyntheticSignal:
        spec = example.spec.model_copy(update={"model": model})
        return SyntheticSignal.model_validate_json(json.dumps(ran(Simulate(spec=spec))))

    def stored(name: str, table: bytes, reader: str) -> tuple[str, ...]:
        (root / name).write_bytes(table)
        path = ProjectPath.model_validate(name)
        return _stored_signals(ran(Read(path=path, options=readers[reader].options)))

    kernels = simulated(_every_kernel(module)).clean
    others = {
        name: stored(f"{name}.dat", FILES[name], name) for name in readers if name != example.reader
    }
    table = example_table(simulated(example.spec.model), readers[example.reader])
    (raw,) = stored(example.name, table, example.reader)
    ids: list[str] = []
    for entry in recipe.steps:
        ids.append(str(ran(bind_step(entry, (raw,), tuple(ids)))["content_id"]))
    fit = ran(Fit(source=ids[-1], model=template.model))
    request = FitRequest.model_validate_json(json.dumps(fit["request"]))
    built = ran(ReportBuild(request=request, title=lens.title, units=lens_units(lens, template)))
    built["door"] = {"door": "library"}
    outcome = fit["outcome"]
    assert isinstance(outcome, dict)
    parameters = outcome["parameters"]
    assert isinstance(parameters, list)
    values = tuple((p["name"], p["value"]) for p in parameters if isinstance(p, dict))
    return _AtDoor.model_validate(
        {
            "kernels": kernels,
            "other_readers": others,
            "prepared": ids[-1],
            "values": values,
            "report": Report.model_validate_json(json.dumps(built)),
            "kinds": tuple(step.kind for step in steps),
        }
    )


@pytest.mark.structural
@pytest.mark.parametrize("name", ["xas", "xes", "rixs"])
def test_a_module_has_no_door_code(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slots reach three doors by the units' steps alone; module code imports no door.

    The six slots of the module run at the CLI, the notebook and MCP through registered steps,
    each of which lives in the package of one of the eight units, and give one result. No
    registered step comes from module code, and the AST scan of that code finds 0 door imports.
    """
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    module = technique_module(name)
    doors: dict[str, _AtDoor] = {}
    for door in ("cli", "notebook", "mcp"):
        root = tmp_path / door
        root.mkdir()
        init_project(root)
        run = {
            "cli": lambda folder: _command_line(folder, capsys),
            "notebook": _notebook,
            "mcp": _mcp,
        }[door](root)
        doors[door] = _through_a_door(module, root, run)
    assert doors["cli"] == doors["notebook"] == doors["mcp"]

    # every slot arrived: the library gives the same signal, values and lens rows
    (example,) = module.example_data
    ran = run_example(module, example.name)
    spec = example.spec.model_copy(update={"model": _every_kernel(module)})
    assert doors["cli"].kernels == generate(spec).clean
    assert doors["cli"].other_readers == {
        item.name: tuple(
            content_hash(signal)
            for signal in read_columns(
                FILES[item.name], path=f"{item.name}.dat", options=item.options
            ).signals
        )
        for item in module.readers
        if item.name != example.reader
    }
    assert doors["cli"].prepared == ran.content_id
    assert doors["cli"].values == tuple((p.name, p.value) for p in ran.fit.outcome.parameters)
    fitted = dict(doors["cli"].values)
    for test in example.tests:
        value = fitted[f"{test.parameter.id}.{test.parameter.param}"]
        assert abs(value - test.expected) <= test.tolerance
    (lens,) = module.report_lenses
    (template,) = module.starting_values
    assert read_lens(lens, template, doors["cli"].report) == ran.reading

    # only by existing steps: each lives in a package of the eight units, none in module code
    units = {f"spectrafit.{package}" for package in UNIT_PACKAGE.values()}
    homes = {step.kind: step.__module__ for step in registered_steps()}
    assert all(any(home.startswith(f"{unit}.") for unit in units) for home in homes.values())
    assert set(doors["cli"].kinds) <= set(homes)

    # 0 imports of a door in module code
    files = sorted(PACKAGE.rglob("*.py"))
    assert {path.stem for path in files} >= {"xas", "xes", "rixs", "registry", "contract"}
    references = {
        path.name: found
        for path in (*files, TEMPLATES)
        if (found := _door_references(path.read_text("utf-8"), _package_of(path)))
    }
    # the registry imports the files of its own package by name; what that loads is checked in
    # test_loading_every_module_loads_no_door_and_registers_no_step
    assert references == {"registry.py": [DYNAMIC]}


def test_a_name_is_registered_once_and_an_unknown_one_is_refused(
    own_registry: dict[str, TechniqueModule],
) -> None:
    xas = own_registry["xas"]
    with pytest.raises(ModuleNameClashError, match="xas"):
        register_module(xas)
    assert own_registry["xas"] is xas
    with pytest.raises(UnknownModuleError, match="use one of mossbauer, rixs, xas, xes"):
        technique_module("xps")


def test_registration_validates_a_module_again() -> None:
    broken = technique_module("xas").model_copy(update={"name": "Not A Name"})
    with pytest.raises(ValidationError):
        register_module(broken)


def test_the_contract_error_survives_pickling() -> None:
    error = ModuleContractError("xps", "kernels", "it is required and empty", "name a kind")
    again = pickle.loads(pickle.dumps(error))  # noqa: S301  # bytes made one line above
    assert (again.module, again.slot, str(again)) == (error.module, error.slot, str(error))


def test_a_shipped_module_uses_the_template_the_library_resolves_by_name() -> None:
    for module in registered_modules():
        for template in module.starting_values:
            assert resolve_template(f"module:{template.name}") is template
            assert resolve_template(template.name) is template


def _changed(module: TechniqueModule, slot: Slot, update: Mapping[str, object]) -> TechniqueModule:
    """Change fields of the first entry of a slot.

    Returns:
        TechniqueModule: The changed module, not yet checked.
    """
    first, *rest = getattr(module, slot)
    return module.model_copy(update={slot: (first.model_copy(update=update), *rest)})


CHIRP: Final = ChirpCorrect(
    source=UNBOUND, model=ChirpModel(reference_nm=500.0, coefficients_ps=(0.1,))
)
LABELLED: Final = ColumnsOptions(
    table=TableFormat(delimiter="whitespace"),
    value_indices=(1,),
    sigma_indices=(2,),
    label_index=0,
    label_name="t",
    label_unit="K",
    axis_unit="eV",
    value_unit="1",
)
ROWS: Final = ColumnsOptions(orientation="rows", value_indices=(1,), axis_unit="eV", value_unit="1")
EVERY_COLUMN: Final = ColumnsOptions(axis_unit="eV", value_unit="1")
TWO_COLUMNS: Final = ColumnsOptions(value_indices=(1, 2), axis_unit="eV", value_unit="1")
OTHER_UNIT: Final = ColumnsOptions(value_indices=(1,), axis_unit="keV", value_unit="1")
OTHER_VALUE: Final = ColumnsOptions(value_indices=(1,), axis_unit="eV", value_unit="counts")


def _merged_recipe() -> PrepRecipe:
    nodes = (StepNode(origin="raw", index=0), StepNode(origin="raw", index=1))
    merge = Merge(sources=(UNBOUND, UNBOUND))
    return PrepRecipe(
        name="deglitch",
        summary="Merge two scans.",
        steps=(
            StepEntry(
                kind="merge",
                parameters=merge.model_dump(mode="json", exclude={"sources"}),
                inputs=(StepBinding(field="sources", many=True, nodes=nodes),),
            ),
        ),
    )


@pytest.mark.parametrize(
    ("slot", "update", "problem"),
    [
        ("kernels", {"kernels": ("gaussian", "no_such")}, "'no_such' is no component kind"),
        ("kernels", {"kernels": ("gaussian", "gaussian")}, "more than once"),
        ("starting_values", {"kernels": ("gaussian", "constant")}, "uses arctan_step"),
        ("report_lenses", {"starting_values": ()}, "no template cu_k_edge"),
        ("example_data", {"readers": ()}, "no reader energy_mu_sigma"),
        ("example_data", {"prep_recipes": ()}, "no recipe deglitch"),
        ("example_data", {"prep_recipes": (_merged_recipe(),)}, "no recipe deglitch of one"),
        ("example_data", {"report_lenses": ()}, "no lens edge_and_white_line"),
        (
            "example_data",
            {"report_lenses": (), "starting_values": ()},
            "no template cu_k_edge",
        ),
        (
            "prep_recipes",
            {"prep_recipes": (PrepRecipe(name="late", summary="x", steps=chain(CHIRP)),)},
            "chirp_correct, which no door runs",
        ),
    ],
)
def test_a_slot_that_does_not_fit_is_refused_by_name(
    slot: Slot, update: dict[str, object], problem: str
) -> None:
    module = technique_module("xas").model_copy(update={"name": "plug", **update})
    with pytest.raises(ModuleContractError, match=problem) as refused:
        register_module(module)
    assert refused.value.slot == slot


@pytest.mark.parametrize(
    ("slot", "update", "problem"),
    [
        ("readers", {"options": LABELLED}, "reads no plain column file"),
        ("readers", {"options": ROWS}, "reads no plain column file"),
        ("readers", {"options": EVERY_COLUMN}, "exactly one value column"),
        ("readers", {"options": TWO_COLUMNS}, "exactly one value column"),
        ("readers", {"options": OTHER_UNIT}, "other units"),
        ("readers", {"options": OTHER_VALUE}, "other units"),
        (
            "report_lenses",
            {"parameters": (LensParameter(parameter=EDGE, unit="eV", meaning="e"),) * 2},
            "one parameter twice",
        ),
        (
            "report_lenses",
            {"derived": (LensDerived(component="edge", quantity="area", meaning="a"),)},
            "no peak 'edge' with a area",
        ),
        (
            "report_lenses",
            {
                "parameters": (
                    LensParameter(
                        parameter=EDGE.model_copy(update={"id": "gone"}), unit="", meaning="e"
                    ),
                )
            },
            "gone",
        ),
        (
            "example_data",
            {
                "tests": (
                    ExampleCheck(
                        parameter=EDGE.model_copy(update={"kind": "gaussian"}),
                        expected=1.0,
                        tolerance=1.0,
                    ),
                )
            },
            "is a arctan_step component, not 'gaussian'",
        ),
        (
            "example_data",
            {
                "tests": (
                    ExampleCheck(
                        parameter=EDGE.model_copy(update={"param": "gone"}),
                        expected=1.0,
                        tolerance=1.0,
                    ),
                )
            },
            "no parameter 'gone'",
        ),
    ],
)
def test_an_entry_that_does_not_fit_the_others_is_refused(
    slot: Slot, update: dict[str, object], problem: str
) -> None:
    module = _changed(technique_module("xas"), slot, update).model_copy(update={"name": "plug"})
    with pytest.raises(ModuleContractError, match=problem) as refused:
        register_module(module)
    assert refused.value.slot == ("example_data" if slot == "readers" else slot)


def test_an_example_takes_only_a_lens_of_its_own_template() -> None:
    """With two templates in the module, the lens of the other one is refused."""
    xas = technique_module("xas")
    (edge,) = xas.starting_values
    other = edge.model_copy(update={"name": "other_edge"})
    module = _changed(xas, "example_data", {"template": "other_edge"}).model_copy(
        update={"name": "plug", "starting_values": (edge, other)}
    )
    with pytest.raises(ModuleContractError, match="no lens edge_and_white_line of template other"):
        register_module(module)


def test_example_data_outside_the_kernels_slot_is_refused() -> None:
    xas = technique_module("xas")
    (example,) = xas.example_data
    kernels = tuple(kind for kind in xas.kernels if kind != "lorentzian")
    foreign = technique_module("xes").example_data[0].spec.model
    spec = example.spec.model_copy(update={"model": foreign})
    module = _changed(xas, "example_data", {"spec": spec}).model_copy(
        update={"name": "plug", "kernels": kernels}
    )
    with pytest.raises(ModuleContractError, match="its data uses lorentzian"):
        register_module(module)


@pytest.mark.parametrize("slot", SLOTS[1:])
def test_every_slot_but_the_kernels_may_stay_empty(slot: Slot) -> None:
    """Only kernels are required; what depends on the empty slot is left out with it."""
    keep = {name for name in SLOTS[1:4] if name != slot}
    xas = technique_module("xas")
    filled = {name: getattr(xas, name) for name in keep}
    module = TechniqueModule.model_validate(
        {"name": "plug", "title": "Plug", "kernels": xas.kernels, **filled}
    )
    assert slot_problem(module) is None


def test_a_recipe_chain_reads_the_raw_signal_and_then_each_earlier_output() -> None:
    (recipe,) = technique_module("xes").prep_recipes
    raw, first = "sha256:" + "ab" * 32, "sha256:" + "cd" * 32
    assert recipe.raw_inputs == 1
    assert bind_step(recipe.steps[0], (raw,), ()) == Despike(
        source=raw, method=Hampel(window_x=2.0)
    )
    assert bind_step(recipe.steps[1], (raw,), (first,)) == Regrid(
        source=first, method="bin_mean", target=BinFactor(factor=(2,))
    )
    with pytest.raises(RecipeInputError, match="step signal 0, 0 given"):
        bind_step(recipe.steps[1], (raw,), ())


def test_the_third_step_of_a_chain_reads_the_second_not_the_first() -> None:
    bins = Regrid(source=UNBOUND, method="bin_mean", target=BinFactor(factor=(2,)))
    nodes = [entry.inputs[0].nodes for entry in chain(bins, bins, bins)]
    assert nodes == [
        (StepNode(origin="raw", index=0),),
        (StepNode(origin="step", index=0),),
        (StepNode(origin="step", index=1),),
    ]


def test_a_recipe_may_fan_in_and_binds_each_position() -> None:
    recipe = _merged_recipe()
    ids = ("sha256:" + "1" * 64, "sha256:" + "2" * 64)
    assert recipe.raw_inputs == 2
    assert bind_step(recipe.steps[0], ids, ()) == Merge(sources=ids)
    with pytest.raises(RecipeInputError, match="raw signal 1, 1 given"):
        bind_step(recipe.steps[0], ids[:1], ())
    with pytest.raises(RecipeInputError, match="more than one signal"):
        chain(Merge(sources=ids))


def _mask_entry(index: int, origin: str = "step") -> StepEntry:
    (entry,) = chain(
        Mask(source=UNBOUND, methods=(Ranges(ranges=(XRange(lo=0.0, hi=1.0),)),), reason="r")
    )
    node = StepNode.model_validate({"origin": origin, "index": index})
    return entry.model_copy(
        update={"inputs": (StepBinding(field="source", many=False, nodes=(node,)),)}
    )


@pytest.mark.parametrize(
    ("second", "problem"),
    [
        (
            _mask_entry(0).model_copy(
                update={
                    "inputs": (
                        StepBinding(
                            field="source",
                            many=False,
                            nodes=(
                                StepNode(origin="raw", index=0),
                                StepNode(origin="raw", index=1),
                            ),
                        ),
                    )
                }
            ),
            "binds 2 signals to source, which reads one",
        ),
        (_mask_entry(1), "does not come before it"),
        (_mask_entry(2), "does not come before it"),
        (_mask_entry(0).model_copy(update={"kind": "fit"}), "is no PrepStep"),
        (_mask_entry(0).model_copy(update={"kind": "smooth"}), "is no PrepStep"),
        (
            _mask_entry(0).model_copy(
                update={"parameters": {**_mask_entry(0).parameters, "step": "smooth"}}
            ),
            "write out every parameter",
        ),
        (
            _mask_entry(0).model_copy(
                update={
                    "parameters": {
                        "step": "mask",
                        "reason": "r",
                        "methods": [{"method": "nonfinite"}, {"method": "value_range", "hi": 1.0}],
                    }
                }
            ),
            "write out every parameter",
        ),
        (
            _mask_entry(0).model_copy(
                update={
                    "parameters": {**_mask_entry(0).parameters, "source": UNBOUND},
                    "inputs": (),
                }
            ),
            "must bind source by position",
        ),
    ],
)
def test_a_recipe_refuses_an_entry_that_is_no_prep_step_on_earlier_signals(
    second: StepEntry, problem: str
) -> None:
    first = _mask_entry(0, "raw")
    assert PrepRecipe(name="ok", summary="x", steps=(first, _mask_entry(0))).raw_inputs == 1
    with pytest.raises(ValidationError, match=problem):
        PrepRecipe(name="bad", summary="x", steps=(first, second))


def test_the_xas_recipe_masks_a_planted_glitch_and_the_edge_stays() -> None:
    """One point 0.3 above the curve is masked; nothing else is, the edge points included."""
    xas = technique_module("xas")
    signal = generate(xas.example_data[0].spec)
    values = [*signal.values]
    values[300] += 0.3
    table = example_table(signal.model_copy(update={"values": tuple(values)}), xas.readers[0])
    (raw,) = read_columns(table, path="g.dat", options=xas.readers[0].options).signals
    step = bind_step(xas.prep_recipes[0].steps[0], (source := content_hash(raw),), ())
    made = step.run({source: raw}.__getitem__).model_dump()
    assert made["signal"]["masked"] == (300,)


def test_the_rixs_map_reader_gives_one_cut_per_incident_energy() -> None:
    """A 3 x 4 map: the axis is the energy loss and the label column the incident energy."""
    reader = next(r for r in technique_module("rixs").readers if r.name == "map_rows")
    cuts = read_columns(MAP, path="map.dat", options=reader.options).signals
    assert [tuple(cut.axis) for cut in cuts] == [(0.0, 0.5, 1.0, 1.5)] * 3
    assert [tuple(cut.values) for cut in cuts] == [(9, 4, 2, 1), (8, 5, 3, 1), (7, 6, 4, 1)]
    assert [(c.name, c.value, c.unit) for cut in cuts for c in cut.conditions] == [
        ("incident_energy", 8979.0, "eV"),
        ("incident_energy", 8981.5, "eV"),
        ("incident_energy", 8984.0, "eV"),
    ]


def test_the_example_file_has_the_layout_of_its_reader() -> None:
    xes = technique_module("xes")
    signal = generate(xes.example_data[0].spec)
    lines = example_table(signal, xes.readers[0]).decode().splitlines()
    assert lines[0] == "axis,value,sigma"
    assert len(lines) == 801
    assert lines[1] == f"8000.0,{signal.values[0]!r},{signal.sigma[0]!r}"


@given(
    columns=st.permutations(range(5)),
    marks=st.sampled_from(
        [("whitespace", "."), (",", "."), (";", ","), ("\t", ","), ("auto", ".")]
    ),
    header=st.integers(min_value=0, max_value=3),
    prefix=st.sampled_from(["#", "a", "axis", "valu", "unus", "sigm", "_"]),
    with_sigma=st.booleans(),
)
def test_reading_the_example_file_gives_the_signal_bit_for_bit(
    columns: list[int], marks: tuple[str, str], header: int, prefix: str, *, with_sigma: bool
) -> None:
    """Round trip over columns, delimiter, decimal mark, header, comment prefix and sigma."""
    axis, value, sigma = columns[:3]
    reader = ReaderPreset(
        name="any",
        summary="x",
        options=ColumnsOptions.model_validate(
            {
                "table": {
                    "delimiter": marks[0],
                    "decimal": marks[1],
                    "header_rows": header,
                    "comment_prefix": prefix,
                },
                "axis_index": axis,
                "value_indices": (value,),
                "sigma_indices": (sigma,) if with_sigma else None,
                "axis_unit": "eV",
                "value_unit": "counts",
            }
        ),
    )
    signal = generate(
        technique_module("rixs")
        .example_data[0]
        .spec.model_copy(
            update={
                "model": FitModel(
                    components=(ConstantBackground(id="c", c=ParameterSpec(value=1e-7)),)
                )
            }
        )
    )
    (read,) = read_columns(
        example_table(signal, reader), path="x.dat", options=reader.options
    ).signals
    assert tuple(read.axis) == signal.axis
    assert tuple(read.values) == signal.values
    assert (read.sigma is None) == (not with_sigma)
    if read.sigma is not None:
        assert tuple(read.sigma) == signal.sigma


def test_an_example_runs_without_recipe_and_lens() -> None:
    rixs = technique_module("rixs")
    plain = _changed(rixs, "example_data", {"recipe": None, "lens": None})
    run = run_example(plain, "loss_cut")
    assert run.reading is None
    assert run.failures == ()
    assert run.fit.request.data.masked == ()
    assert run.content_id != run_example(rixs, "loss_cut").content_id
    with pytest.raises(ExampleNotFoundError, match="use one of: loss_cut"):
        run_example(rixs, "gone")
    with pytest.raises(ExampleNotFoundError, match="use another module"):
        run_example(rixs.model_copy(update={"example_data": ()}), "gone")


def test_a_value_at_the_tolerance_passes_and_one_past_it_fails() -> None:
    """The bound is inclusive: the distance itself passes, the next smaller tolerance fails."""
    xas = technique_module("xas")
    (example,) = xas.example_data
    fitted = run_example(xas, example.name).fit.outcome.parameters
    value = next(p.value for p in fitted if p.name == _EDGE_CENTER)
    distance = abs(value - 8980.5)
    for tolerance, failed in (
        (np.nextafter(distance, 1.0), 0),
        (distance, 0),
        (np.nextafter(distance, 0.0), 1),
    ):
        check = ExampleCheck(parameter=EDGE, expected=8980.5, tolerance=float(tolerance))
        module = _changed(xas, "example_data", {"tests": (check,)})
        assert len(run_example(module, example.name).failures) == failed


def test_a_fit_that_does_not_end_at_a_minimum_fails_the_example() -> None:
    """Values within tolerance do not save a fit whose engine or stationarity check says no."""
    xas = technique_module("xas")
    (example,) = xas.example_data
    fit = run_example(xas, example.name).fit
    stopped = fit.outcome.model_copy(update={"success": False})
    moving = fit.stationarity.model_copy(update={"passed": False})
    said = ("the fit after recipe deglitch did not end at a minimum",)
    assert _failures(example.tests, fit, "deglitch") == ()
    for update in ({"outcome": stopped}, {"stationarity": moving}):
        assert _failures(example.tests, fit.model_copy(update=update), "deglitch") == said


def test_a_lens_that_states_another_unit_than_the_data_fails_the_example() -> None:
    """The lens types its units by hand; the report refuses one the data does not have."""
    xas = technique_module("xas")
    row = LensParameter(parameter=EDGE, unit="keV", meaning="edge energy")
    wrong = _changed(xas, "report_lenses", {"parameters": (row,)})
    with pytest.raises(ReportError, match="keV"):
        run_example(wrong, "cu_k_edge")


def test_a_lens_refuses_the_report_of_another_model() -> None:
    xas, xes = technique_module("xas"), technique_module("xes")
    run = run_example(xes, "cu_k_alpha")
    report = ReportBuild(request=run.fit.request, title="t").run()
    with pytest.raises(LensRowError, match=re.escape(_EDGE_CENTER)):
        read_lens(xas.report_lenses[0], xas.starting_values[0], report)


def _renamed(module: TechniqueModule) -> TechniqueModule:
    return module.model_copy(update={"name": "plug"})


_CLAIM: Final = """
from spectrafit.errors import SpectraFitError
from spectrafit.modules import TechniqueModule, module_entries, register_module, technique_module
for name in ("xas", "xes", "rixs", "mossbauer"):
    try:
        register_module(TechniqueModule(name=name, title="Mine", kernels=("gaussian",)))
    except SpectraFitError as error:
        print(type(error).__name__)
print([entry.name for entry in module_entries()], len(technique_module("xas").kernels))
"""


def test_a_plugin_cannot_take_the_name_of_a_shipped_module_that_is_not_loaded_yet() -> None:
    """In a fresh process the plugin comes first: it is refused and the listing still works."""
    run = subprocess.run(  # noqa: S603  # this interpreter on the text above
        [sys.executable, "-c", _CLAIM], capture_output=True, text=True, check=True
    )
    assert run.stdout.splitlines() == [
        *["ModuleNameClashError"] * 4,
        "['mossbauer', 'rixs', 'xas', 'xes'] 10",
    ]


@pytest.mark.structural
def test_each_shipped_module_is_in_the_file_of_its_name() -> None:
    """The registry finds the shipped module of a name by its file."""
    for module in registered_modules():
        assert (PACKAGE / f"{module.name}.py").is_file()


def test_registration_validates_every_nested_entry_again(
    own_registry: dict[str, TechniqueModule],
) -> None:
    """A copy with an infinite tolerance would pass any expectation; it is refused."""
    xas = technique_module("xas")
    (example,) = xas.example_data
    check = example.tests[0].model_copy(update={"expected": 5000.0, "tolerance": float("inf")})
    wide = _renamed(_changed(xas, "example_data", {"tests": (check,)}))
    with pytest.raises(ValidationError, match="finite number"):
        register_module(wide)
    table = xas.readers[0].options.table.model_copy(update={"header_rows": -1})
    options = xas.readers[0].options.model_copy(update={"table": table})
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        register_module(_renamed(_changed(xas, "readers", {"options": options})))
    assert set(own_registry) == {"mossbauer", "rixs", "xas", "xes"}


def test_registration_keeps_the_value_a_check_converts(
    own_registry: dict[str, TechniqueModule],
) -> None:
    """A text that a copy put in place of a number is stored as the number."""
    xas = technique_module("xas")
    (example,) = xas.example_data
    check = example.tests[0].model_copy(update={"tolerance": "0.05"})
    registered = register_module(_renamed(_changed(xas, "example_data", {"tests": (check,)})))
    assert registered.example_data[0].tests[0].tolerance == pytest.approx(0.05)
    assert own_registry["plug"] is registered


def _with_table(**update: str | int) -> TechniqueModule:
    xas = technique_module("xas")
    options = xas.readers[0].options
    table = options.table.model_copy(update=update)
    return _renamed(
        _changed(xas, "readers", {"options": options.model_copy(update={"table": table})})
    )


@pytest.mark.usefixtures("own_registry")
def test_a_header_that_looks_like_a_comment_does_not_cost_a_point() -> None:
    """The header starts with ``axis``; a reader with that comment prefix still reads 401."""
    module = register_module(_with_table(header_rows=1, comment_prefix="axis"))
    run = run_example(module, "cu_k_edge")
    assert len(run.fit.request.data.x) == 401
    assert run.failures == ()


@pytest.mark.parametrize(
    ("update", "problem"),
    [
        ({"max_rows": 400}, "401 numeric rows"),
        ({"max_signals": 2}, "max_signals"),
        ({"max_bytes": 1000}, "max_bytes"),
        # 8940 to 8999.75 eV start with an 8 and are comments to this reader
        ({"comment_prefix": "8"}, "does not read back the points"),
    ],
)
def test_a_reader_that_loses_or_refuses_the_example_is_refused(
    update: dict[str, str | int], problem: str, own_registry: dict[str, TechniqueModule]
) -> None:
    with pytest.raises(ModuleContractError, match=problem) as refused:
        register_module(_with_table(**update))
    assert refused.value.slot == "example_data"
    assert "plug" not in own_registry


@pytest.mark.usefixtures("own_registry")
def test_a_reader_cap_of_exactly_the_example_is_accepted() -> None:
    assert register_module(_with_table(max_rows=401, max_signals=3)).name == "plug"


def test_running_an_example_whose_reader_drops_points_is_refused() -> None:
    """An unregistered module is checked by the run too, before anything is fitted."""
    with pytest.raises(ModuleContractError, match="does not read back the points"):
        run_example(_with_table(comment_prefix="8"), "cu_k_edge")


def test_a_lens_unit_that_the_example_does_not_have_is_refused(
    own_registry: dict[str, TechniqueModule],
) -> None:
    row = LensParameter(parameter=EDGE, unit="keV", meaning="edge energy")
    wrong = _changed(technique_module("xas"), "report_lenses", {"parameters": (row,)})
    with pytest.raises(ModuleContractError, match=r"edge\.center in 'keV'.*'eV'") as refused:
        register_module(_renamed(wrong))
    assert refused.value.slot == "report_lenses"
    assert "plug" not in own_registry


@pytest.mark.usefixtures("own_registry")
def test_a_lens_unit_is_compared_with_the_prepared_signal_not_the_raw_one() -> None:
    """A first derivative turns an amplitude of ``1`` into ``1/eV``; the lens must say so."""
    xas = technique_module("xas")
    (recipe,) = xas.prep_recipes
    slope = recipe.model_copy(
        update={"steps": chain(Derivative(source=UNBOUND, method=CentralDifference()))}
    )
    jump = ParamRef(kind="arctan_step", id="edge", param="amplitude")
    for unit, accepted in (("1", False), ("1/eV", True)):
        row = LensParameter(parameter=jump, unit=unit, meaning="edge jump")
        module = _renamed(
            _changed(xas, "report_lenses", {"parameters": (row,)}).model_copy(
                update={"prep_recipes": (slope,)}
            )
        )
        if accepted:
            assert register_module(module).name == "plug"
        else:
            with pytest.raises(ModuleContractError, match=r"edge\.amplitude in '1'"):
                register_module(module)


def test_a_lens_refuses_a_row_in_another_unit() -> None:
    """The report of the same model fitted to data in keV does not answer a lens in eV."""
    xas = technique_module("xas")
    data = run_example(xas, "cu_k_edge").fit.request.data.model_copy(update={"axis_unit": "keV"})
    request = FitRequest(model=xas.starting_values[0].model, data=data)
    report = ReportBuild(request=request, title="t").run()
    with pytest.raises(LensRowError, match=r"edge\.center in 'keV', not in 'eV'"):
        read_lens(xas.report_lenses[0], xas.starting_values[0], report)


def test_the_template_library_lists_and_resolves_the_templates_of_a_registered_module(
    own_registry: dict[str, TechniqueModule],
) -> None:
    edge = CU_K_EDGE.model_copy(update={"name": "thirdparty_edge"})
    module = TechniqueModule(
        name="plug", title="Plug", kernels=technique_module("xas").kernels, starting_values=(edge,)
    )
    assert "thirdparty_edge" not in {entry.name for entry in template_entries()}
    register_module(module)
    assert "module:thirdparty_edge" in {entry.qualified for entry in template_entries()}
    assert resolve_template("module:thirdparty_edge") is edge
    assert own_registry["plug"].starting_values[0] is edge

    # another module may use the same template, but not the name for another one
    register_module(module.model_copy(update={"name": "again"}))
    for name in ("thirdparty_edge", "cu_k_edge"):
        other = edge.model_copy(update={"name": name, "description": "Another edge."})
        fresh = edge.model_copy(update={"name": "fresh_edge"})
        taken = module.model_copy(update={"name": "late", "starting_values": (fresh, other)})
        with pytest.raises(TemplateNameClashError, match=name):
            register_module(taken)
    assert "late" not in own_registry
    assert "fresh_edge" not in {entry.name for entry in template_entries()}
