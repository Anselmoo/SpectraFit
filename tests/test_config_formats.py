"""Human-written files are TOML, JSON is a machine format, YAML is not read at all.

Oracles are hand-written: the TOML text of each entry point, the list of refused suffixes,
ruff's own report on a planted import and a Python AST scan of ``src/``.
"""

import ast
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from pydantic import BaseModel
from tests.prep_signals import raw
from tests.replay_chain import build_chain, read_entry

import spectrafit as sf
from spectrafit.cli._exit_codes import exit_code_of_class
from spectrafit.prep.smooth import MovingAverage
from spectrafit.project.external_data import (
    ExternalManifest,
    ExternalTarget,
    load_manifest,
    load_target,
)
from spectrafit.project.hashing import content_hash
from spectrafit.project.recipe import Lineage, Recipe, lineage_of
from spectrafit.project.recipe_views import (
    RecipeViewError,
    load_recipe_file,
    load_recipe_toml,
    named_recipe,
    recipe_toml,
)
from spectrafit.project.replay_artefact import export_replay_artefact
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal
from spectrafit.schema.human_files import HumanFileFormatError, require_toml_name
from spectrafit.steps.paths import PathPolicy

ROOT: Final = Path(__file__).resolve().parent.parent
SRC: Final = ROOT / "src" / "spectrafit"

REFUSED: Final = (".yaml", ".yml", ".json")
"""The three suffixes that no reader takes."""

MANIFEST: Final = """\
schema = "spectrafit.data-sources"
schema_version = "1-0-0"
root_env = "SPECTRAFIT_DATA_ROOT"
root_default = "/data"

[[source]]
id = "source-1"
paper = "synthetic2026"
path = "source-a/run-1"
files = 2
bytes = 70
"""
TARGET: Final = (
    'id = "target-1"\n\n[[files]]\npath = "a/1.dat"\nbytes = 3\nsha256 = "' + "ab" * 32 + '"\n'
)

type Reader = Callable[[Path], BaseModel]


def _signal() -> RawSignal:
    axis = np.linspace(-2.0, 6.0, 40)
    return raw(axis, np.random.default_rng(1).normal(1.0, 0.3, 40), np.ones(40), axis_unit="ps")


@pytest.fixture
def session() -> Generator[ProjectSession]:
    """Bind a fresh project that holds one raw signal.

    Yields:
        ProjectSession: The session.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        bound = open_project(Path(folder), policy=PathPolicy.LOCATE)
        bound.store.put(_signal())
        yield bound


def _recipe_text(session: ProjectSession) -> tuple[str, Reader, Recipe]:
    """Make a recipe by one real smooth step and its TOML view.

    Args:
        session (ProjectSession): The bound project.

    Returns:
        tuple[str, Reader, Recipe]: The TOML text, the file reader and the
            recipe the text must read back to.
    """
    out = sf.smooth(source=content_hash(_signal()), method=MovingAverage(window=3), project=session)
    found = lineage_of(session.fetch(out.content_id), session.workspace)
    assert isinstance(found, Lineage)
    recipe = named_recipe(found.recipe)
    return (
        recipe_toml(recipe),
        lambda path: load_recipe_file(path, session.fetch),
        recipe,
    )


def _entry_points(session: ProjectSession) -> dict[str, tuple[str, Reader, BaseModel]]:
    """List every entry point that reads a human-written file by path.

    Args:
        session (ProjectSession): The bound project.

    Returns:
        dict[str, tuple[str, Reader, BaseModel]]: Per entry point: valid TOML text, its reader and
            the value that text must read back to (a callable check for models).
    """
    text, reader, recipe = _recipe_text(session)
    return {
        "recipe": (text, reader, recipe),
        "data manifest (project)": (
            MANIFEST,
            load_manifest,
            ExternalManifest.model_validate(tomllib.loads(MANIFEST)),
        ),
        "data target (project)": (
            TARGET,
            load_target,
            ExternalTarget.model_validate(tomllib.loads(TARGET)),
        ),
    }


@pytest.mark.parametrize("suffix", [*REFUSED, ".YAML", ".Yml", ".JSON"])
def test_every_entry_point_refuses_yaml_and_json_and_accepts_the_same_content_as_toml(
    session: ProjectSession, tmp_path: Path, suffix: str
) -> None:
    """Per entry point and refused suffix: typed error naming TOML, class code 65; .toml reads."""
    points = _entry_points(session)
    assert len(points) == 3
    for name, (text, reader, expected) in points.items():
        refused = tmp_path / f"{name.split()[0]}{suffix}"
        refused.write_text(text, encoding="utf-8")
        with pytest.raises(HumanFileFormatError) as error:
            reader(refused)
        shown = str(error.value)
        assert "TOML" in shown, name
        assert f"is a {'JSON' if suffix.lower() == '.json' else 'YAML'} file" in shown, name
        assert refused.name in shown
        assert exit_code_of_class(type(error.value)) == 65
        accepted = tmp_path / f"{name.split()[0]}-ok.toml"
        accepted.write_text(text, encoding="utf-8")
        assert reader(accepted) == expected, name


def test_a_refused_file_is_refused_before_it_is_read(
    session: ProjectSession, tmp_path: Path
) -> None:
    """A `.json` name that does not exist is still the format error, never a missing-file error."""
    for name, (_, reader, _) in _entry_points(session).items():
        with pytest.raises(HumanFileFormatError):
            reader(tmp_path / "absent.json")
        assert name


@pytest.mark.parametrize(
    ("name", "refused"),
    [
        ("a.toml", False),
        ("a.toml.json", True),
        ("a.json.toml", False),
        (".json", True),
        ("json", False),
        ("a.jsonl", False),
        ("a.yaml", True),
        ("a.yml", True),
        ("a.yam", False),
        ("a.ymll", False),
        ("A.YML", True),
        ("a.json ", True),
        ("a.json.", True),
        ("a.yaml. .", True),
        ("a.toml.", False),
        ("", False),
    ],
)
def test_the_name_check_at_its_boundaries(name: str, *, refused: bool) -> None:
    """The end of the name decides: only the three suffixes, any case, never a longer one."""
    if refused:
        with pytest.raises(HumanFileFormatError):
            require_toml_name(Path("dir") / name)
    else:
        require_toml_name(Path("dir") / name)


def test_the_message_names_toml_and_the_fix() -> None:
    """The exact words: the format found, TOML, and the file name to use."""
    with pytest.raises(HumanFileFormatError) as error:
        require_toml_name(Path("fit.yaml"))
    assert str(error.value) == (
        "fit.yaml is a YAML file, but files you write are TOML only. "
        "Next step: write the same content as TOML and name the file fit.toml."
    )
    with pytest.raises(HumanFileFormatError) as other:
        require_toml_name(Path(".json"))
    assert other.value.next_step.endswith("name the file input.toml")


def test_a_recipe_text_in_a_json_file_is_not_read_as_a_recipe(
    session: ProjectSession, tmp_path: Path
) -> None:
    """The refusal is by name: the accepted twin of the same bytes is the same recipe."""
    text, _, recipe = _recipe_text(session)
    refused = tmp_path / "recipe.json"
    refused.write_text(text, encoding="utf-8")
    with pytest.raises(HumanFileFormatError):
        load_recipe_file(refused, session.fetch)
    assert load_recipe_toml(text, session.fetch) == recipe


_IMPORTERS: Final = {
    "import_module",
    "importlib.import_module",
    "__import__",
    "builtins.__import__",
}


def _imports(source: str) -> set[str]:
    """Collect the top-level package of every import in a source text.

    Dynamic importers (``importlib.import_module``, ``__import__``) count with a literal first
    argument, also under an import alias or a plain ``name = importer`` assignment.

    Args:
        source (str): Python source.

    Returns:
        set[str]: The package names.
    """
    tree = ast.parse(source)
    names = _import_names(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            found.add(node.module.split(".")[0])
        elif (
            isinstance(node, ast.Call)
            and _dotted(node.func, names) in _IMPORTERS
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            found.add(node.args[0].value.split(".")[0])
    return found


def _ruff(source: str, name: str) -> subprocess.CompletedProcess[str]:
    """Run the repo's ruff on one stdin file as if it lay at ``name``.

    Args:
        source (str): The file's text.
        name (str): Its path relative to the repo root.

    Returns:
        subprocess.CompletedProcess[str]: The finished run.
    """
    return subprocess.run(  # noqa: S603  fixed argv, repo's own ruff
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--no-cache",
            "--select",
            "TID251",
            "--output-format",
            "concise",
            "--stdin-filename",
            name,
            "-",
        ],
        input=source,
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


@pytest.mark.structural
def test_ruff_banned_api_finds_no_yaml_or_ruamel_in_src() -> None:
    """Ruff's banned-api over all of src/ has 0 findings, and no module imports them."""
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "--select", "TID251", "src"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stdout
    banned = {"yaml", "ruamel"}
    hits = {
        str(path.relative_to(ROOT)): sorted(_imports(path.read_text(encoding="utf-8")) & banned)
        for path in SRC.rglob("*.py")
        if _imports(path.read_text(encoding="utf-8")) & banned
    }
    assert hits == {}


@pytest.mark.structural
@pytest.mark.parametrize(
    "line",
    [
        "import yaml",
        "from yaml import safe_load",
        "import ruamel.yaml",
        "from ruamel.yaml import YAML",
    ],
)
def test_ruff_and_the_scan_each_catch_a_planted_yaml_import(line: str) -> None:
    """A planted import is 1 finding of TID251 in src/ and is seen by the AST scan."""
    done = _ruff(line + "\n", "src/spectrafit/planted.py")
    assert done.returncode == 1, done.stdout
    assert done.stdout.count("banned-api") == 1
    assert _imports(line) & {"yaml", "ruamel"}


@pytest.mark.structural
def test_the_scan_sees_dynamic_imports() -> None:
    assert _imports('import importlib\nimportlib.import_module("yaml")') >= {"yaml"}
    assert _imports('__import__("ruamel.yaml")') >= {"ruamel"}
    assert _imports("import yaml") == {"yaml"}
    assert _imports("import json\nfrom pathlib import Path") == {"json", "pathlib"}


# One entry per file that parses JSON text in src/: the number of sites, why the file reads
# JSON and what the JSON is. "document" is the one machine-document import (stored objects,
# export bundles, schemas); every other class is an internal channel, never a human file.
DOCUMENT: Final = "document"
CHANNEL: Final = "channel"
OWN: Final = "own-output"
OPTION: Final = "option-value"
JSON_SITES: Final[dict[str, tuple[int, str]]] = {
    "schema/canonical.py": (3, DOCUMENT),
    "schema/io.py": (2, DOCUMENT),
    "schema/strict_json.py": (1, OWN),
    "project/replay_artefact.py": (1, OWN),
    "project/agent_actions.py": (2, OWN),
    "project/recipe.py": (1, OWN),
    "project/commit_step.py": (2, OWN),
    "project/proposals.py": (1, OWN),
    "project/labels.py": (1, OWN),
    "project/metadata.py": (1, OWN),
    "project/ledger.py": (2, OWN),
    "project/operation_log.py": (2, OWN),
    "project/operations.py": (1, OWN),
    "project/external_data.py": (1, OWN),
    "project/dataset_revisions.py": (1, OWN),
    "project/gc_roots.py": (2, OWN),
    "project/annotations.py": (1, OWN),
    "project/claim_ledger.py": (2, OWN),
    "project/collection_steps.py": (2, OWN),
    "project/document_index.py": (1, OWN),
    "project/snapshots.py": (2, OWN),
    "project/saved_actions.py": (1, OWN),
    "project/session_export.py": (1, OWN),
    "project/staleness.py": (3, OWN),
    "project/undo.py": (1, OWN),
    "project/watch.py": (1, OWN),
    "report/synthetic_steps.py": (3, OWN),
    "report/verify.py": (4, OWN),
    "report/build.py": (1, OWN),
    "report/longhand/layout.py": (1, OWN),
    "assess/audit.py": (3, OWN),
    "fitting/batch.py": (1, OWN),
    "fitting/map_fit.py": (1, OWN),
    "model/templates/library.py": (1, OWN),
    "fitting/_core.py": (1, CHANNEL),
    "fitting/_shard.py": (2, CHANNEL),
    "fitting/_run_directory.py": (1, CHANNEL),
    "fitting/_worker.py": (2, CHANNEL),
    "fitting/executors.py": (3, CHANNEL),
    "mcp/_run_worker.py": (1, CHANNEL),
    "project/replay.py": (2, CHANNEL),
    "reading/_child.py": (1, CHANNEL),
    "reading/_hdf5_child.py": (2, CHANNEL),
    "reading/_pdf_render.py": (2, CHANNEL),
    "reading/_pdf_text.py": (3, CHANNEL),
    "reading/hdf5.py": (1, CHANNEL),
    "cli/_adapter.py": (3, OPTION),
}
"""Every file that parses JSON text: site count and class (see the block comment above)."""

_PARSERS: Final = {"model_validate_json", "validate_json", "parse_raw", "parse_json"}
_JSON_FUNCTIONS: Final = {"json.load", "json.loads", "pydantic_core.from_json"}


def _dotted(expr: ast.expr, names: dict[str, str]) -> str:
    """Resolve a name or attribute chain through the alias map; empty for anything else.

    Args:
        expr (ast.expr): The expression, usually the callee of a call.
        names (dict[str, str]): The result of ``_import_names`` for its module.

    Returns:
        str: ``J.loads`` with ``J -> json`` gives ``json.loads``; a bare unknown name gives
            itself.
    """
    if isinstance(expr, ast.Name):
        return names.get(expr.id, expr.id)
    if isinstance(expr, ast.Attribute):
        head = _dotted(expr.value, names)
        return f"{head}.{expr.attr}" if head else ""
    return ""


def _import_names(tree: ast.AST) -> dict[str, str]:
    """Map each name bound by an import or a plain alias assignment to what it stands for.

    Args:
        tree (ast.AST): A parsed module; imports and assignments at any depth count.

    Returns:
        dict[str, str]: ``import json as J`` gives ``J -> json``; ``from json import loads as L``
            gives ``L -> json.loads``; ``parse = L`` gives ``parse -> json.loads`` (chains of
            assignments, in source order, are followed).
    """
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.name if alias.asname is not None else alias.name.split(".")[0]
                names[alias.asname if alias.asname is not None else bound] = bound
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            for alias in node.names:
                bound = alias.asname if alias.asname is not None else alias.name
                names[bound] = f"{node.module}.{alias.name}"
    for node in sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.Assign)), key=lambda n: n.lineno
    ):
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name | ast.Attribute)
        ):
            names[node.targets[0].id] = _dotted(node.value, names)
    return names


def _parser_name(call: ast.Call, names: dict[str, str]) -> str:
    """Name the JSON parser a call invokes, resolving aliases; empty when it is none.

    Args:
        call (ast.Call): The call node.
        names (dict[str, str]): The result of ``_import_names`` for its module.

    Returns:
        str: The parser's real last name when the callee is a JSON parser, else ``""``.
    """
    dotted = _dotted(call.func, names)
    name = dotted.rpartition(".")[2]
    return name if name in _PARSERS or dotted in _JSON_FUNCTIONS else ""


def _json_sites_in(source: str) -> list[tuple[int, str]]:
    """Find the JSON parse calls in one module's source.

    Args:
        source (str): Python source text.

    Returns:
        list[tuple[int, str]]: Line and callee name of each call to ``json.load(s)``,
            ``pydantic_core.from_json`` (also under an alias or a ``from`` import),
            ``parse_json`` or a Pydantic JSON validator.
    """
    tree = ast.parse(source)
    names = _import_names(tree)
    return [
        (node.lineno, name)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (name := _parser_name(node, names))
    ]


def _json_sites() -> dict[str, list[tuple[int, str]]]:
    """Find every call that parses JSON text in src/, by file.

    Returns:
        dict[str, list[tuple[int, str]]]: Per file (relative to ``spectrafit``) the sites of
            ``_json_sites_in``.
    """
    found: dict[str, list[tuple[int, str]]] = {}
    for path in sorted(SRC.rglob("*.py")):
        sites = _json_sites_in(path.read_text(encoding="utf-8"))
        if sites:
            found[str(path.relative_to(SRC))] = sites
    return found


_PLANTS: Final = {
    "literal": 'import json\njson.loads("{}")',
    "module alias": 'import json as J\nJ.loads("{}")',
    "from import": 'from json import loads\nloads("{}")',
    "from import alias": 'from json import loads as L\nL("{}")',
    "pydantic_core from": 'from pydantic_core import from_json\nfrom_json("{}")',
    "pydantic_core alias": 'import pydantic_core as pc\npc.from_json("{}")',
    "pydantic_core dotted": 'import pydantic_core\npydantic_core.from_json("{}")',
    "json.load": 'import json\njson.load(open("f"))',
    "validator": 'M.model_validate_json("{}")',
}


@pytest.mark.structural
@pytest.mark.parametrize("source", list(_PLANTS.values()), ids=list(_PLANTS))
def test_the_json_scan_sees_every_spelling_of_a_json_read(source: str) -> None:
    """A JSON read is found however it is imported."""
    assert len(_json_sites_in(source)) == 1


@pytest.mark.structural
def test_the_json_scan_ignores_other_calls_named_load() -> None:
    """``loads`` of another module, ``dumps`` and a local ``loads`` are no JSON read."""
    assert _json_sites_in("import tomllib\ntomllib.loads('')") == []
    assert _json_sites_in("import json\njson.dumps({})") == []
    assert _json_sites_in("def loads(x): ...\nloads('')") == []
    assert _json_sites_in("from pydantic_core import to_json\nto_json({})") == []


@pytest.mark.structural
def test_two_places_read_json_documents_and_every_other_json_site_is_listed() -> None:
    """The 2 document readers are listed and every other JSON site is classified.

    They are the schema import (and its stored-object, export and annotation callers) and the
    MCP adapter, which leaves parsing to fastmcp and calls no JSON parser.

    Every file that parses JSON text is in the table with its site count; a new site fails here
    until it is classified. What the test proves is the closed list of files (a parse call
    under any import alias, also a plain ``name = parser`` assignment) and the absence of a JSON
    parse call in the MCP adapter and the human-file readers. It does not prove which of the
    other files read an input document: the class label of a file (document, own-output,
    channel, option-value) is a reviewed judgement, and a call counter cannot tell a generated
    file from a newly accepted input (for example ``report/verify.py`` reads the ``.ipynb`` that
    Jupyter saved, a notebook and no human-written config). The document files are the parser
    itself and the one module that calls it for documents
    (`test_one_function_parses_the_json_of_a_document`). That no other function takes an envelope
    apart is `test_no_other_function_parses_a_stored_document`; what the command line may read is
    `test_the_command_line_reads_json_only_as_the_value_of_an_option`.
    """
    sites = _json_sites()
    assert {name: len(found) for name, found in sites.items()} == {
        name: count for name, (count, _) in JSON_SITES.items()
    }
    mcp = [name for name in sites if name.startswith("mcp/")]
    assert mcp == ["mcp/_run_worker.py"], "a door parses JSON; the worker reads its own server"
    assert sorted(name for name, (_, kind) in JSON_SITES.items() if kind == DOCUMENT) == [
        "schema/canonical.py",
        "schema/io.py",
    ]
    lexers = {
        name for name, found in sites.items() if any(n in {"load", "loads"} for _, n in found)
    }
    assert lexers == {
        "schema/canonical.py",
        "schema/strict_json.py",  # scans the text it has just written for NaN tokens
        "report/verify.py",
        "report/longhand/layout.py",
    }


def _callers(callee: str) -> dict[str, set[str]]:
    """Name the functions of src/ that call a function, by file.

    Args:
        callee (str): The last name of the callee, also under an import alias.

    Returns:
        dict[str, set[str]]: Per file, the outermost functions and methods with such a call.
    """
    found: dict[str, set[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = _import_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(call, ast.Call)
                and _dotted(call.func, names).rpartition(".")[2] == callee
                for call in ast.walk(node)
            ):
                found.setdefault(path.relative_to(SRC).as_posix(), set()).add(node.name)
    return found


@pytest.mark.structural
def test_one_function_parses_the_json_of_a_document() -> None:
    """`read_envelope` is the one importer of machine documents; each user of it is named."""
    assert _callers("parse_json")["schema/io.py"] == {"read_envelope"}
    assert _callers("parse_json")["schema/canonical.py"] == {"normalised", "canonical_bytes"}
    assert _callers("read_envelope") == {
        "project/annotations.py": {"_read_line"},
        "project/document_index.py": {"record_of"},
        "project/gc.py": {"_object"},
        "project/replay_artefact.py": {"load_step_list"},
        "project/session.py": {"_read_manifest"},
        "project/snapshots.py": {"_text_places"},
        "project/store.py": {
            "_hash_of_canonical_envelope",
            "_require_same_after_migration",
            "get_any",
            "stored_answer",
        },
        "schema/io.py": {"read_stored"},
    }


_ENVELOPE_KEYS: Final = {"doc_type", "schema_version", "body"}
_ENVELOPE_PLANTS: Final = {
    "takes the envelope apart": 'def f(raw):\n    return parse_json(raw)["body"]',
    "asks for the type": 'def f(raw):\n    return json.loads(raw).get("doc_type")',
    "parses what the store gives": "def f(store, i):\n    return parse_json(store.envelope(i))",
    "finds ids in what the store gives": "def f(s, i):\n    return json_ids(s.envelope(i))",
}


def _envelope_parsers(source: str) -> set[str]:
    """Name the functions that parse JSON text and handle a stored document as text or by key.

    Args:
        source (str): Python source text.

    Returns:
        set[str]: Each function that calls a JSON parser (`json_ids` among them) and either names
            a key of the envelope or asks a store for the bytes of one.
    """
    tree = ast.parse(source)
    names = _import_names(tree)
    found: set[str] = set()
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        nodes = list(ast.walk(function))
        calls = [node for node in nodes if isinstance(node, ast.Call)]
        parses = any(
            _parser_name(call, names) or _dotted(call.func, names).rpartition(".")[2] == "json_ids"
            for call in calls
        )
        by_key = any(isinstance(n, ast.Constant) and n.value in _ENVELOPE_KEYS for n in nodes)
        from_store = any(
            isinstance(call.func, ast.Attribute) and call.func.attr == "envelope" for call in calls
        )
        if parses and (by_key or from_store):
            found.add(function.name)
    return found


@pytest.mark.structural
def test_no_other_function_parses_a_stored_document() -> None:
    """Outside `read_envelope` nothing in src/ parses JSON and takes an envelope apart."""
    found = {
        path.relative_to(SRC).as_posix(): names
        for path in sorted(SRC.rglob("*.py"))
        if (names := _envelope_parsers(path.read_text(encoding="utf-8")))
    }
    assert found == {}


@pytest.mark.structural
@pytest.mark.parametrize("source", list(_ENVELOPE_PLANTS.values()), ids=list(_ENVELOPE_PLANTS))
def test_the_scan_sees_a_second_parser_of_stored_documents(source: str) -> None:
    """Each way round `read_envelope` is found; a parser of other JSON is not."""
    assert _envelope_parsers(source) == {"f"}
    assert _envelope_parsers("def f(raw):\n    return parse_json(raw)") == set()


@pytest.mark.structural
def test_the_command_line_reads_json_only_as_the_value_of_an_option() -> None:
    """``--model @file.json`` is the value of an option, no document reader.

    A field of a model type takes JSON on the command line,
    written out or in a file, and the Step model validates it. So the file is read for an option
    alone, and what is parsed is that value and the input made of all of them.
    """
    assert _callers("_read_json_file") == {"cli/_adapter.py": {"_json_option"}}
    assert _callers("_json_option") == {"cli/_adapter.py": {"_option_value", "_model_option"}}
    assert _callers("_option_value") == {"cli/_adapter.py": {"_step_input"}}
    tree = ast.parse((SRC / "cli" / "_adapter.py").read_text(encoding="utf-8"))
    names = _import_names(tree)
    parsing = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        and any(_parser_name(c, names) for c in ast.walk(function) if isinstance(c, ast.Call))
    }
    assert parsing == {"_json_value", "_model_option", "_checked_step"}
    assert _callers("_checked_step") == {"cli/_adapter.py": {"_step_input"}}


@pytest.mark.structural
def test_a_new_json_site_is_not_in_the_table() -> None:
    """The ratchet fires on a planted site and on a vanished one."""
    planted = {**{k: v[0] for k, v in JSON_SITES.items()}, "project/new.py": 1}
    assert planted != {k: len(v) for k, v in _json_sites().items()}
    fewer = {k: v[0] for k, v in JSON_SITES.items() if k != "schema/io.py"}
    assert fewer != {k: len(v) for k, v in _json_sites().items()}


_HUMAN_READERS: Final = {
    "project/recipe_views.py": {"load_recipe_file", "load_recipe_toml", "_toml_file", "_parse"},
    "prep/union.py": {"load_step_toml"},
    "project/external_data.py": {"_load_toml", "load_manifest", "load_target"},
}


@pytest.mark.structural
def test_no_human_file_reader_calls_a_json_parser() -> None:
    """The functions that read recipe, project and config files contain no JSON parse call."""
    for rel, names in _HUMAN_READERS.items():
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        defs = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in names
        }
        assert set(defs) == names, rel
        imports = _import_names(tree)
        for node in defs.values():
            for call in (c for c in ast.walk(node) if isinstance(c, ast.Call)):
                assert not _parser_name(call, imports), (rel, node.name)


def test_json_in_a_toml_named_file_is_not_a_recipe(session: ProjectSession, tmp_path: Path) -> None:
    """JSON text named ``.toml`` is no TOML: the recipe reader refuses it as one."""
    path = tmp_path / "recipe.toml"
    path.write_text(json.dumps({"version": 1, "steps": {}}), encoding="utf-8")
    with pytest.raises(RecipeViewError, match="not TOML") as error:
        load_recipe_file(path, session.fetch)
    assert re.search(r"not TOML", str(error.value))


@pytest.mark.parametrize("suffix", REFUSED)
def test_the_replay_export_refuses_a_manifest_with_a_refused_name(
    tmp_path: Path, suffix: str
) -> None:
    """A manifest named ``sources.<refused>`` fails by name and nothing is written."""
    chain = build_chain(tmp_path)
    refused = tmp_path / f"sources{suffix}"
    refused.write_bytes(chain.manifest.read_bytes())
    for manifest in (refused, tmp_path / f"absent{suffix}"):
        with pytest.raises(HumanFileFormatError, match="TOML"):
            export_replay_artefact(
                chain.lineage,
                chain.raw,
                manifest=manifest,
                catalog=chain.catalog,
                data_root=chain.data_root,
                reader=read_entry,
                freeze_dir=chain.freeze,
            )
    assert list(chain.freeze.iterdir()) == []


def test_a_refused_name_is_refused_before_any_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a readable refused file is never opened: the guard runs before the read."""
    refused = tmp_path / "recipe.json"
    refused.write_text("x", encoding="utf-8")
    seen: list[Path] = []
    original = Path.read_bytes

    def spy(self: Path) -> bytes:
        seen.append(self)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    monkeypatch.setattr(Path, "read_text", lambda self, *_, **__: str(seen.append(self)))
    monkeypatch.setattr(Path, "open", lambda self, *_, **__: seen.append(self))
    monkeypatch.setattr(Path, "is_file", lambda self: bool(seen.append(self)))
    monkeypatch.setattr(Path, "exists", lambda self: bool(seen.append(self)))
    for reader in (load_manifest, load_target):
        with pytest.raises(HumanFileFormatError):
            reader(refused)
    assert seen == []


@pytest.mark.structural
@pytest.mark.parametrize(
    "source",
    [
        "from json import loads\nparse = loads\nparse(x)",
        "import json\nparse = json.loads\nparse(x)",
        "import json as J\nparse = J.load\nparse(f)",
        "from json import loads\na = loads\nb = a\nb(x)",
        "v = M.model_validate_json\nv(x)",
    ],
)
def test_the_json_scan_follows_a_plain_assignment_alias(source: str) -> None:
    """A parser bound to another name by ``name = parser`` is still a JSON read."""
    assert len(_json_sites_in(source)) == 1


@pytest.mark.structural
@pytest.mark.parametrize(
    "source",
    [
        'from importlib import import_module as load\nload("yaml")',
        'import importlib as il\nil.import_module("ruamel.yaml")',
        'import importlib\nload = importlib.import_module\nload("yaml")',
        'import builtins\nbuiltins.__import__("yaml")',
    ],
)
def test_the_import_scan_sees_an_aliased_dynamic_import(source: str) -> None:
    """The scan resolves aliases of the importers."""
    assert _imports(source) & {"yaml", "ruamel"}
