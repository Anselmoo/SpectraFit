"""No engine vocabulary in user documents; solver options typed per solver.

The engine names are no list of ours: spectrafit-core's are read from the installed wheel's
`FitOptions`, lmfit's from ``tests/data/lmfit_minimize_keywords.json``, which holds the command
that generated it (lmfit is no dependency). The expected refusals are written by hand.

A document here is what a person writes (the input of every registered step, which a recipe in
TOML holds as well) and every stored document with a schema under ``schemas/``.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Final, Literal

import pytest
import spectrafit_core
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    WrapValidator,
)

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpecProblem, spec_error
from spectrafit.fitting import LmSettings, TrfSettings
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.types import _name_the_selected_solver
from spectrafit.mcp import build_server
from spectrafit.steps import registered_steps

type Json = dict[str, JsonValue]

_ROOT: Final = Path(__file__).parents[1]
_JSON: Final[TypeAdapter[Json]] = TypeAdapter(Json)
_LMFIT: Final = _ROOT / "tests" / "data" / "lmfit_minimize_keywords.json"

_SETTINGS_OF: Final = {"lm": LmSettings, "trf": TrfSettings}

#: The words an engine list and a user document may share; none sets an option of
#: a solver.
_SHARED_WORDS: Final = {"method", "schema_version", "seed"}


def _engine_names() -> set[str]:
    """Collect the option names of both engines.

    Returns:
        set[str]: The fields of core's `FitOptions` and the keywords of lmfit's ``minimize``.
    """
    lmfit = _JSON.validate_json(_LMFIT.read_bytes())["names"]
    assert isinstance(lmfit, list)
    return set(spectrafit_core.FitOptions.model_fields) | {str(name) for name in lmfit}


def _fields(node: JsonValue, owner: str) -> Iterator[tuple[str, str]]:
    """Walk a JSON Schema and give every field name with the object that holds it.

    Args:
        node (JsonValue): A part of the schema.
        owner (str): The title of the object the part belongs to.

    Yields:
        tuple[str, str]: The field name and its owner.
    """
    if isinstance(node, list):
        for item in node:
            yield from _fields(item, owner)
    elif isinstance(node, dict):
        properties = node.get("properties")
        title = node.get("title")
        if isinstance(properties, dict):
            owner = title if isinstance(title, str) else owner
            for name, schema in properties.items():
                yield name, owner
                yield from _fields(schema, owner)
        for key, value in node.items():
            if key != "properties":
                yield from _fields(value, owner)


def _step_schemas() -> dict[str, Json]:
    """Give the JSON Schema of every registered step's input.

    Returns:
        dict[str, Json]: The schemas by step kind.
    """
    return {
        step.kind: _JSON.validate_python(step.model_json_schema()) for step in registered_steps()
    }


def _stored_schemas() -> dict[str, Json]:
    """Read the published JSON Schema of every stored document.

    Returns:
        dict[str, Json]: The schemas by file name.
    """
    paths = sorted((_ROOT / "schemas").glob("*.schema.json"))
    return {path.name: _JSON.validate_json(path.read_bytes()) for path in paths}


def test_the_generated_lists_are_the_engines_lists() -> None:
    """Known names of the engines are in them, so an empty list cannot pass."""
    core = set(spectrafit_core.FitOptions.model_fields)
    assert {"solver", "max_iterations", "tolerance", "delta0", "eta", "seed"} <= core
    assert {"max_nfev", "scale_covar", "method", "nan_policy"} <= _engine_names() - core


def _shared_with_an_engine(documents: dict[str, Json]) -> set[str]:
    """Collect the field names, at any depth of the documents, that an engine's list holds too.

    Args:
        documents (dict[str, Json]): The schemas by name.

    Returns:
        set[str]: The names.
    """
    names = {name for title, schema in documents.items() for name, _ in _fields(schema, title)}
    return names & _engine_names()


def test_no_engine_option_names() -> None:
    """The documents share only `method`, `schema_version` and `seed` with the engines."""
    documents = {**_step_schemas(), **_stored_schemas()}
    assert {"fit", "smooth", "modelled_result.schema.json"} <= set(documents)
    assert _shared_with_an_engine(documents) == {"method", "schema_version", "seed"}


@pytest.mark.parametrize("word", sorted(_engine_names() - _SHARED_WORDS))
def test_any_other_engine_word_would_be_found(word: str) -> None:
    """A fourth shared word, planted in the settings of a real document, fails the test above."""
    documents = _step_schemas()
    definitions = documents["fit"]["$defs"]
    assert isinstance(definitions, dict)
    settings = definitions["TrfSettings"]
    assert isinstance(settings, dict)
    properties = settings["properties"]
    assert isinstance(properties, dict)
    properties[word] = {"type": "number"}
    assert _shared_with_an_engine({**documents, **_stored_schemas()}) == _SHARED_WORDS | {word}


def test_the_fit_document_has_no_engine_option_name_at_all() -> None:
    """Of the document that selects a solver, no field name at any depth is an engine's."""
    names = {name for name, _ in _fields(_step_schemas()["fit"], "fit")}
    assert {"settings", "kind", "iteration_limit", "convergence_tolerance", "amplitude"} <= names
    assert names & _engine_names() == set()


def _spec(settings: Json) -> Json:
    """Write a document of the fit step with the given settings.

    Args:
        settings (Json): The solver settings.

    Returns:
        Json: The document, valid in every other part.
    """
    start: Json = {"value": 1.0}
    return {
        "source": "signal",
        "model": {"components": [{"kind": "constant", "id": "bg", "c": start}]},
        "settings": settings,
    }


def _problems(settings: Json) -> tuple[SpecProblem, ...]:
    """Validate a fit document and return its path errors.

    Args:
        settings (Json): The solver settings of the document.

    Returns:
        tuple[SpecProblem, ...]: The errors.
    """
    spec = _spec(settings)
    with pytest.raises(ValidationError) as caught:
        Fit.model_validate(spec)
    return spec_error(caught.value, spec).problems


def _refusal(option: str, selected: str) -> SpecProblem:
    """Write the expected path error of an option the selected solver does not have.

    Args:
        option (str): The option.
        selected (str): The solver the document selects.

    Returns:
        SpecProblem: The error.
    """
    return SpecProblem(
        path=f"settings.{option}",
        expected=f"{option!r} is no option of the selected solver {selected}",
        suggestion="remove the option or fix its spelling",
    )


class _OtherSettings(BaseModel):
    """A solver made up for these tests, with one option that ``lm`` and ``trf`` lack.

    Attributes:
        kind (Literal['other']): The solver name.
        iteration_limit (int): An option every solver has.
        first_step (float): The option of its own.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["other"] = "other"
    iteration_limit: int = 200
    first_step: float = 1.0


class _ThreeSolvers(BaseModel):
    """A document with the settings rule of a fit, over the two solvers and the made-up one.

    Attributes:
        settings (LmSettings | TrfSettings | _OtherSettings): The settings.
    """

    settings: Annotated[
        LmSettings | TrfSettings | _OtherSettings,
        Field(discriminator="kind"),
        WrapValidator(_name_the_selected_solver),
    ]


def test_an_option_of_another_solver_is_refused() -> None:
    """Every ordered pair of solvers is tried; an option the second lacks is refused by its path.

    ``lm`` and ``trf`` have the same options today, so between them nothing can be foreign. A
    made-up third solver with one option of its own goes through the same rule, and the fit
    document itself refuses an option that only a solver SpectraFit does not offer would have.
    """
    schema = TypeAdapter(Fit).json_schema()["$defs"]["FitSettings"]
    assert schema["discriminator"]["propertyName"] == "kind"
    assert set(schema["discriminator"]["mapping"]) == set(_SETTINGS_OF)
    assert set(LmSettings.model_fields) == set(TrfSettings.model_fields)
    own: Json = {"kind": "other", "first_step": 0.5}
    assert _ThreeSolvers.model_validate({"settings": own}).settings == _OtherSettings(
        first_step=0.5
    )
    for selected in _SETTINGS_OF:
        spec: Json = {"settings": {"kind": selected, "first_step": 0.5}}
        with pytest.raises(ValidationError) as caught:
            _ThreeSolvers.model_validate(spec)
        assert spec_error(caught.value, spec).problems == (_refusal("first_step", selected),)
        got = _problems({"kind": selected, "initial_trust_radius": 2.0})
        assert got == (_refusal("initial_trust_radius", selected),)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {"kind": "trf", "initial_trust_radius": 2.0},
            _refusal("initial_trust_radius", "trf").line(),
        ),
        ({"kind": "dogleg"}, "settings.kind: kind must be one of 'lm', 'trf'"),
    ],
    ids=["foreign-option", "dogleg"],
)
async def test_the_command_line_and_mcp_refuse_it_with_the_same_words(
    capsys: pytest.CaptureFixture[str], settings: Json, expected: str
) -> None:
    spec = _spec(settings)
    args = ["fit", "fit", "--source", "signal", "--model", json.dumps(spec["model"])]
    code = run_cli(app, [*args, "--settings", json.dumps(spec["settings"])])
    assert code == codes.USAGE
    assert expected in capsys.readouterr().err
    async with Client(build_server()) as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool("fit_fit", {"step": spec})
    assert expected in str(caught.value)


_PLANTED: Final[Json] = {
    "initial_trust_radius": 1.0,
    "iteration_limit": 0,
    "convergence_tolerance": "tight",
    "max_iterations": 5,
}
"""An option of a solver not offered, a value out of range, one of a wrong type, an engine name."""


@pytest.mark.parametrize(
    ("key", "shown"),
    [("a\nb", r"'a\nb'"), ("k" * 500, "'" + "k" * 79 + "… (500 characters)")],
    ids=["newline", "long"],
)
def test_an_unknown_option_is_echoed_on_one_line_and_cut(key: str, shown: str) -> None:
    (problem,) = _problems({"kind": "lm", key: 1})
    assert problem.expected == f"{shown} is no option of the selected solver lm"


@given(st.sets(st.sampled_from(sorted(_PLANTED)), min_size=1))
def test_the_other_errors_of_the_settings_are_reported_with_it(chosen: set[str]) -> None:
    """Any mix of errors in one settings object comes at once."""
    got = _problems({"kind": "lm", **{name: _PLANTED[name] for name in chosen}})
    by_path = {problem.path: problem.expected for problem in got}
    assert len(got) == len(by_path)
    expected = {
        "settings.initial_trust_radius": _refusal("initial_trust_radius", "lm").expected,
        "settings.iteration_limit": "Input should be greater than or equal to 1",
        "settings.convergence_tolerance": "Input should be a valid number",
        "settings.max_iterations": _refusal("max_iterations", "lm").expected,
    }
    assert by_path == {f"settings.{name}": expected[f"settings.{name}"] for name in chosen}


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"kind": "bfgs"}, "kind must be one of 'lm', 'trf'"),
        ({"kind": "dogleg"}, "kind must be one of 'lm', 'trf'"),
        ({"iteration_limit": 5}, "kind is required"),
        ({"solver": "lm"}, "kind is required"),
    ],
    ids=["unknown-solver", "dogleg", "no-solver", "engine-name"],
)
def test_settings_name_one_known_solver(settings: Json, expected: str) -> None:
    assert [(p.path, p.expected) for p in _problems(settings)] == [("settings.kind", expected)]


@pytest.mark.parametrize("settings", [{}, {"initial_trust_radius": 2.0}, {"iteration_limit": 5}])
def test_the_published_schema_refuses_settings_without_a_solver_as_reading_does(
    settings: Json,
) -> None:
    schema = Draft202012Validator(_step_schemas()["fit"])
    assert not schema.is_valid(_spec(settings))
    for kind in _SETTINGS_OF:
        assert schema.is_valid(_spec({"kind": kind}))
    assert [problem.path for problem in _problems(settings)] == ["settings.kind"]
