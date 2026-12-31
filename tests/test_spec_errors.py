"""A user document with several errors is refused once, with every error and its path.

The document is the input of the ``fit`` step: ``source``, ``model`` and ``settings``. Five
independent errors are planted at known places, each of a different kind, and the
expected paths, messages and suggestions below are written by hand from where each error was
planted, not read from the code under test. The library, the notebook, the command line and the
MCP server must then name the same five paths in the same order, in the same text.
"""

import copy
import json
import pickle
from typing import Annotated, Final, Literal

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpecError, SpecProblem, spec_error, spec_path
from spectrafit.fitting.fit_step import Fit
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel

type Document = dict[str, JsonValue]

PATTERN: Final = "String should match pattern '^(sha256:[0-9a-f]{64}|[^:]{1,128})$'"

#: The five planted errors, in the field order of the document: path, expected, suggestion.
PLANTED: Final = (
    ("source", PATTERN, "write a value that matches the pattern"),
    (
        "model.components[0].amplitude.value",
        "Input should be a valid number",
        "write a value of the expected type",
    ),
    (
        "model.components[0].sigma.maxx",
        "no such field in this document",
        "remove the key or fix its spelling",
    ),
    ("model.components[1].intercept", "a value is required", "add the field"),
    (
        "settings.iteration_limit",
        "Input should be greater than or equal to 1",
        "choose a value inside the allowed range",
    ),
)


def _spec() -> Document:
    """Return a valid document of the fit step: a Gaussian on a line.

    Returns:
        Document: The input as a client would send it.
    """
    start: Document = {"value": 1.0}
    return {
        "source": "signal",
        "model": {
            "components": [
                {
                    "kind": "gaussian",
                    "id": "g",
                    "amplitude": dict(start),
                    "center": dict(start),
                    "sigma": dict(start),
                },
                {"kind": "linear", "id": "bg", "slope": dict(start), "intercept": dict(start)},
            ]
        },
        "settings": {"kind": "trf"},
    }


def _plant(spec: Document, number: int) -> None:
    """Plant error ``number`` of `PLANTED` into a document.

    Args:
        spec (Document): The document, changed in place.
        number (int): Index into `PLANTED`.
    """
    model = spec["model"]
    assert isinstance(model, dict)
    components = model["components"]
    assert isinstance(components, list)
    first, second = components
    assert isinstance(first, dict)
    assert isinstance(second, dict)
    settings = spec["settings"]
    assert isinstance(settings, dict)
    match number:
        case 0:
            spec["source"] = "sha256:zz"
        case 1:
            first["amplitude"] = {"value": "tall"}
        case 2:
            first["sigma"] = {"value": 1.0, "maxx": 3}
        case 3:
            del second["intercept"]
        case _:
            settings["iteration_limit"] = 0


def _planted(numbers: tuple[int, ...] = (0, 1, 2, 3, 4)) -> Document:
    """Return a document with the given planted errors.

    Args:
        numbers (tuple[int, ...]): Which errors of `PLANTED`.

    Returns:
        Document: The document.
    """
    spec = _spec()
    for number in numbers:
        _plant(spec, number)
    return spec


def _report(spec: Document) -> SpecError:
    """Validate a document as the fit step and return the report of its errors.

    Args:
        spec (Document): The document.

    Returns:
        SpecError: The report.
    """
    with pytest.raises(ValidationError) as caught:
        Fit.model_validate(spec)
    return spec_error(caught.value, spec)


def _cli(capsys: pytest.CaptureFixture[str], spec: Document) -> tuple[int, str, str]:
    """Run ``sf fit fit`` with the three fields of a document as options.

    Args:
        capsys (pytest.CaptureFixture[str]): The capture.
        spec (Document): The document.

    Returns:
        tuple[int, str, str]: The exit code, standard output and standard error.
    """
    args = ["fit", "fit", "--source", str(spec["source"])]
    args += ["--model", json.dumps(spec["model"]), "--settings", json.dumps(spec["settings"])]
    code = run_cli(app, args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_valid_base_document_has_no_error() -> None:
    assert Fit.model_validate(_spec()).source == "signal"


def test_all_errors_at_once_with_paths() -> None:
    """Five planted errors are listed at once; ``source`` is a malformed reference.

    The bad reference is one that breaks the pattern of a reference. A well-formed reference to a
    document that does not exist is not a validation error of the document: it fails when the
    step fetches it, so this test does not claim that kind.
    """
    report = _report(_planted())
    assert isinstance(report, SpecError)
    assert [(p.path, p.expected, p.suggestion) for p in report.problems] == list(PLANTED)
    text = str(report)
    assert text.startswith("the input has 5 errors: ")
    for path, expected, suggestion in PLANTED:
        assert f"{path}: {expected} ({suggestion})" in text
    assert text.endswith("Next step: fix every path listed, then run it again.")
    assert "tall" not in text  # the value the user wrote is never echoed


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_three_doors_report_the_same_paths(
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = _planted()
    expected = str(_report(spec))
    paths = [path for path, _, _ in PLANTED]

    with pytest.raises(SpecError) as notebook:
        sf.fit(**spec)  # ty: ignore[invalid-argument-type]  a client's untyped document
    code, out, err = _cli(capsys, spec)
    async with Client(build_server()) as client:
        with pytest.raises(ToolError) as mcp:
            await client.call_tool("fit_fit", {"step": spec})
        with pytest.raises(ToolError) as mcp_commit:
            await client.call_tool("fit_fit_commit", {"step": spec})

    assert [p.path for p in notebook.value.problems] == paths
    assert (code, out) == (codes.USAGE, "")
    assert err == expected + "\n"
    assert str(notebook.value) == str(mcp.value) == str(mcp_commit.value) == expected
    assert "Traceback" not in err


@pytest.mark.parametrize("number", range(5), ids=lambda n: PLANTED[n][0])
def test_each_error_alone_is_reported_with_its_path(number: int) -> None:
    report = _report(_planted((number,)))
    assert [(p.path, p.expected, p.suggestion) for p in report.problems] == [PLANTED[number]]
    assert str(report).startswith("the input has 1 error: ")


@given(st.sets(st.integers(0, 4), min_size=1))
def test_any_subset_of_errors_is_reported_whole_in_document_order(chosen: set[int]) -> None:
    report = _report(_planted(tuple(sorted(chosen))))
    assert [p.path for p in report.problems] == [PLANTED[n][0] for n in sorted(chosen)]


def test_a_list_that_is_empty_only_because_every_item_failed_is_not_reported_twice() -> None:
    spec = _planted((1, 3))
    model = spec["model"]
    assert isinstance(model, dict)
    components = model["components"]
    assert isinstance(components, list)
    components[:] = [components[0], components[1]]
    report = _report(spec)
    assert [p.path for p in report.problems] == [PLANTED[1][0], PLANTED[3][0]]


def test_a_bound_that_the_value_breaks_is_named_by_the_parameter_path() -> None:
    spec = _spec()
    model = spec["model"]
    assert isinstance(model, dict)
    components = model["components"]
    assert isinstance(components, list)
    first = components[0]
    assert isinstance(first, dict)
    first["center"] = {"value": 5.0, "min": 0.0, "max": 3.0}
    report = _report(spec)
    assert [(p.path, p.expected) for p in report.problems] == [
        ("model.components[0].center", "start value 5.0 lies outside [0.0, 3.0]")
    ]


@pytest.mark.parametrize(
    ("loc", "document", "path"),
    [
        (("model", "components", 2, "center", "max"), None, "model.components[2].center.max"),
        ((), None, "value"),
        (("a",), None, "a"),
        ((0, 1), None, "[0][1]"),
        (
            ("model", "components", 0, "gaussian", "center"),
            None,
            "model.components[0].gaussian.center",
        ),
        (
            ("model", "components", 0, "gaussian", "center"),
            {"model": {"components": [{"kind": "gaussian"}]}},
            "model.components[0].center",
        ),
        (
            ("model", "components", 0, "gaussian"),
            {"model": {"components": [{"kind": "gaussian"}]}},
            "model.components[0].gaussian",
        ),
        (
            ("model", "components", 0, "kind"),
            {"model": {"components": [{"kind": "kind"}]}},
            "model.components[0].kind",
        ),
        (
            ("c", "center", "value"),
            {"c": {"kind": "center", "center": {"value": 1}}},
            "c.center.value",
        ),
        (("x" * 81,), None, "x" * 80 + "\u2026 (81 characters)"),
        (("x" * 80,), None, "x" * 80),
    ],
    ids=[
        "deep",
        "empty",
        "one",
        "indices",
        "tag-kept-without-document",
        "tag-dropped",
        "tag-last-part-kept",
        "field-called-kind",
        "field-named-like-its-kind",
        "key-over-limit",
        "key-at-limit",
    ],
)
def test_spec_path(loc: tuple[int | str, ...], document: object, path: str) -> None:
    assert spec_path(loc, document) == path


def test_only_the_named_argument_is_cut_off_the_front() -> None:
    class Wrapper(BaseModel):
        step: Fit

    with pytest.raises(ValidationError) as caught:
        Wrapper.model_validate({"step": {"source": "sha256:zz"}})
    cut = spec_error(caught.value, None, "step")
    kept = spec_error(caught.value, None, "other")
    assert next(p.path for p in cut.problems) == "source"
    assert next(p.path for p in kept.problems) == "step.source"


def test_a_report_pickles_and_a_problem_needs_a_suggestion() -> None:
    report = _report(_planted((0, 3)))
    again = pickle.loads(pickle.dumps(report))  # noqa: S301  our own error, round trip
    assert isinstance(again, SpecError)
    assert again.problems == report.problems
    assert str(again) == str(report)
    with pytest.raises(ValidationError):
        SpecProblem(path="a", expected="b", suggestion="")


def test_the_spec_error_exits_with_the_usage_code() -> None:
    assert codes.exit_code_of_class(SpecError) == codes.USAGE


def test_a_valid_document_is_untouched_by_the_copy_helpers() -> None:
    assert _spec() == copy.deepcopy(_spec())


class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str


class _Moving(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["moving"]
    window: int = Field(ge=1)


class _Gauss(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["gauss"]
    width: float


class _Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: tuple[_Item, ...] = Field(min_length=2)
    smooth: Annotated[_Moving | _Gauss, Field(discriminator="method")] | None = None


def _paths(data: Document, model: type[BaseModel] = _Doc) -> list[str]:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(data)
    return [p.path for p in spec_error(caught.value, data).problems]


def test_a_list_with_too_few_items_is_an_error_of_its_own_beside_the_failed_item() -> None:
    assert _paths({"sources": [{}]}) == ["sources[0].id", "sources"]


def test_a_list_that_is_short_only_because_its_items_failed_is_not_reported() -> None:
    assert _paths({"sources": [{}, {"id": 1}]}) == ["sources[0].id", "sources[1].id"]


@pytest.mark.parametrize(
    ("smooth", "paths"),
    [
        ({"method": "moving", "window": 0}, ["smooth.window"]),
        ({"method": "gauss", "width": "w", "extra": 1}, ["smooth.width", "smooth.extra"]),
        ({"method": "moving", "window": 0, "moving": 1}, ["smooth.window", "smooth.moving"]),
        ({"method": "nothing"}, ["smooth.method"]),
        ({"window": 1}, ["smooth.method"]),
    ],
    ids=["tag-dropped", "tag-and-extra", "extra-named-like-the-tag", "bad-tag", "no-tag"],
)
def test_union_tags_leave_the_path_whatever_the_discriminator_is_called(
    smooth: Document, paths: list[str]
) -> None:
    assert _paths({"sources": [{"id": "a"}, {"id": "b"}], "smooth": smooth}) == paths


def test_a_wrong_union_tag_lists_the_allowed_tags_and_not_the_one_given() -> None:
    data: Document = {"sources": [{"id": "a"}, {"id": "b"}], "smooth": {"method": "SECRET"}}
    with pytest.raises(ValidationError) as caught:
        _Doc.model_validate(data)
    (problem,) = spec_error(caught.value, data).problems
    assert (problem.path, problem.expected) == (
        "smooth.method",
        "method must be one of 'moving', 'gauss'",
    )
    assert problem.suggestion == "use one of the listed kinds"
    assert "SECRET" not in str(spec_error(caught.value, data))


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (("model",), "model"),
        (("model", "components"), "model.components"),
        (("settings",), "settings"),
    ],
    ids=str,
)
def test_json_and_python_input_word_a_wrong_container_alike(
    change: tuple[str, ...], path: str
) -> None:
    spec = _spec()
    node: Document = spec
    for key in change[:-1]:
        child = node[key]
        assert isinstance(child, dict)
        node = child
    node[change[-1]] = 3 if change[-1] != "settings" else "x"
    with pytest.raises(ValidationError) as python:
        Fit.model_validate(spec)
    with pytest.raises(ValidationError) as from_json:
        Fit.model_validate_json(json.dumps(spec))
    assert [(p.path, p.expected) for p in spec_error(python.value, spec).problems] == [
        (p.path, p.expected) for p in spec_error(from_json.value, spec).problems
    ]
    assert next(p.path for p in spec_error(python.value, spec).problems) == path


def test_a_key_with_a_newline_stays_on_one_line() -> None:
    spec = _spec()
    settings = spec["settings"]
    assert isinstance(settings, dict)
    settings["a\nb"] = 1
    assert "\n" not in str(_report(spec))
    assert "settings.a\\nb" in str(_report(spec))


def test_the_notebook_lists_a_top_level_unknown_key_with_the_nested_errors() -> None:
    with pytest.raises(SpecError) as caught:
        sf.fit(source="sha256:zz", bogus=1, settings={"kind": "trf", "iteration_limit": 0})  # ty: ignore[unknown-argument, invalid-argument-type, missing-argument]  a client's untyped document
    assert [p.path for p in caught.value.problems] == [
        "source",
        "model",
        "settings.iteration_limit",
        "bogus",
    ]
    assert "no such field in this document" in str(caught.value)


def test_the_notebook_lists_every_missing_top_level_field() -> None:
    with pytest.raises(SpecError) as caught:
        sf.fit()  # ty: ignore[missing-argument]  a call without its fields
    assert [(p.path, p.suggestion) for p in caught.value.problems] == [
        ("source", "add the field"),
        ("model", "add the field"),
    ]


def test_a_positional_argument_stays_a_plain_type_error() -> None:
    with pytest.raises(TypeError, match="positional"):
        sf.fit("signal")  # ty: ignore[missing-argument, too-many-positional-arguments]  by design


def test_the_command_line_lists_every_missing_option_with_the_nested_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(app, ["fit", "fit", "--settings", '{"kind": "trf", "iteration_limit": 0}'])
    err = capsys.readouterr().err
    assert code == codes.USAGE
    assert err.startswith("the input has 3 errors: source: a value is required (add the field); ")
    assert "model: a value is required (add the field)" in err
    assert "settings.iteration_limit: " in err


@pytest.mark.anyio
@pytest.mark.parametrize("arguments", [{}, {"step": 5}], ids=["missing", "wrong-type"])
async def test_a_missing_or_mistyped_step_argument_is_named_step(
    arguments: dict[str, JsonValue],
) -> None:
    async with Client(build_server()) as client:
        with pytest.raises(ToolError) as caught:
            await client.call_tool("fit_fit", arguments)
    assert str(caught.value).startswith("the input has 1 error: step: ")


type Ref = dict[str, JsonValue]


def _ref(component: str, param: str = "center", kind: str = "gaussian") -> Ref:
    return {"kind": kind, "id": component, "param": param}


def _peak(component: str) -> Document:
    """Return a Gaussian with fixed parameters, so that any of them may be tied."""
    held: Document = {"value": 1.0, "vary": False}
    return {"kind": "gaussian", "id": component, "amplitude": held, "center": held, "sigma": held}


def _offset(target: Ref, source: Ref) -> Document:
    return {"kind": "offset", "target": target, "source": source, "delta": 1.0}


def _tied(*ties: Document, components: list[JsonValue] | None = None) -> Document:
    """Return a document of the fit step whose model has the peaks a, b and c and some ties.

    Args:
        *ties (Document): The ties.
        components (list[JsonValue] | None): Other components; None for the three peaks.

    Returns:
        Document: The document.
    """
    given = [_peak("a"), _peak("b"), _peak("c")] if components is None else components
    return {"source": "signal", "model": {"components": [*given], "ties": [*ties]}}


def _area(target: str, source: str) -> Document:
    return {
        "kind": "area_ratio",
        "target_component": target,
        "source_component": source,
        "factor": 0.5,
    }


LACKS: Final = "which the model does not have"
GOOD: Final = _offset(_ref("b"), _ref("a"))
ABSENT: Final[dict[str, tuple[Document, str, str]]] = {
    "target": (
        _offset(_ref("y"), _ref("a")),
        "target",
        f"a tie names the component 'y', {LACKS}",
    ),
    "source": (
        _offset(_ref("b"), _ref("z")),
        "source",
        f"a tie names the component 'z', {LACKS}",
    ),
    "ratio": (
        {"kind": "ratio", "target": _ref("b"), "source": _ref("z"), "factor": 2.0},
        "source",
        f"a tie names the component 'z', {LACKS}",
    ),
    "kind": (
        _offset(_ref("b"), _ref("a", kind="lorentzian")),
        "source",
        "a tie names 'a' as lorentzian, but it is gaussian",
    ),
    "parameter": (
        _offset(_ref("b", param="width"), _ref("a")),
        "target",
        "a tie names a parameter 'width' that b does not have",
    ),
    "term": (
        {
            "kind": "linear",
            "target": _ref("b"),
            "terms": [
                {"source": _ref("a"), "factor": 1.0},
                {"source": _ref("z"), "factor": 1.0},
            ],
        },
        "terms[1].source",
        f"a tie names the component 'z', {LACKS}",
    ),
    "area target": (
        _area("y", "a"),
        "target_component",
        f"an area tie names 'y', {LACKS}",
    ),
    "area source": (
        _area("b", "z"),
        "source_component",
        f"an area tie names 'z', {LACKS}",
    ),
}
"""Ties that name something absent: the tie, the field that names it and the message."""


def _found(spec: Document) -> list[tuple[str, str]]:
    """Return path and message of every error, the same from Python and from JSON input."""
    python = [(p.path, p.expected) for p in _report(spec).problems]
    with pytest.raises(ValidationError) as caught:
        Fit.model_validate_json(json.dumps(spec))
    assert [(p.path, p.expected) for p in spec_error(caught.value, spec).problems] == python
    return python


@pytest.mark.parametrize(("tie", "field", "message"), ABSENT.values(), ids=ABSENT)
def test_a_tie_that_names_something_absent_has_its_own_path(
    tie: Document, field: str, message: str
) -> None:
    assert _found(_tied(tie)) == [(f"model.ties[0].{field}", message)]
    assert _found(_tied(GOOD, tie)) == [(f"model.ties[1].{field}", message)]


@given(st.lists(st.sampled_from(sorted(ABSENT)), min_size=1, max_size=6))
def test_every_tie_that_names_something_absent_is_reported(names: list[str]) -> None:
    ties = [ABSENT[name] for name in names]
    assert _found(_tied(*(tie for tie, _, _ in ties))) == [
        (f"model.ties[{place}].{field}", message) for place, (_, field, message) in enumerate(ties)
    ]


def test_both_ends_of_one_tie_are_reported() -> None:
    assert [path for path, _ in _found(_tied(_offset(_ref("y"), _ref("z"))))] == [
        "model.ties[0].target",
        "model.ties[0].source",
    ]


def test_field_errors_and_absent_names_come_together_in_document_order() -> None:
    spec = _tied(
        _offset(_ref("b"), _ref("z")) | {"delta": "x"},
        GOOD,
        _offset(_ref("y"), _ref("a")),
        components=[_peak("a") | {"sigma": {"value": "wide"}}, _peak("b")],
    )
    spec["source"] = "sha256:zz"
    spec["settings"] = {"kind": "trf", "iteration_limit": 0}
    assert [path for path, _ in _found(spec)] == [
        "source",
        "model.components[0].sigma.value",
        "model.ties[0].delta",
        "model.ties[0].source",
        "model.ties[2].target",
        "settings.iteration_limit",
    ]


def test_another_fault_of_a_tie_is_kept_beside_an_absent_name() -> None:
    """The first tie sets a free parameter, the second one names no component."""
    free: Document = {**_peak("b"), "center": {"value": 1.0}}
    spec = _tied(GOOD, _offset(_ref("c"), _ref("z")), components=[_peak("a"), free, _peak("c")])
    found = _found(spec)
    assert [path for path, _ in found] == ["model.ties[1].source", "model"]
    assert "needs vary=False" in found[1][1]


def test_two_components_of_one_id_are_reported_beside_an_absent_name() -> None:
    spec = _tied(_offset(_ref("b"), _ref("z")), components=[_peak("a"), _peak("b"), _peak("b")])
    assert [path for path, _ in _found(spec)] == ["model.ties[0].source", "model"]


@pytest.mark.parametrize(
    ("component", "path"),
    [
        ({"id": 5}, "model.components[1].id"),
        ({"id": "no id"}, "model.components[1].id"),
        ({"kind": "gaussain"}, "model.components[1].kind"),
    ],
    ids=["id-no-text", "id-bad-text", "kind-unknown"],
)
def test_a_component_that_cannot_be_read_leads_to_no_guess_about_its_ties(
    component: Document, path: str
) -> None:
    """The tie may mean the component whose id or kind is wrong, so only that is reported."""
    spec = _tied(GOOD, components=[_peak("a"), _peak("b") | component])
    assert [found for found, _ in _found(spec)] == [path]


@pytest.mark.parametrize(
    "given_ties",
    [5, [5], [{"kind": "offset"}], [{"kind": "tie"}], [{"kind": {"value": 1}}]],
    ids=str,
)
def test_a_tie_that_cannot_be_read_is_reported_as_before(given_ties: JsonValue) -> None:
    spec = _tied()
    model = spec["model"]
    assert isinstance(model, dict)
    model["ties"] = given_ties
    assert all(path.startswith("model.ties") for path, _ in _found(spec))


def test_a_field_that_the_tie_does_not_have_is_an_unknown_field_only() -> None:
    surplus: Document = {**GOOD, "terms": [{"source": _ref("z"), "factor": 1.0}]}
    assert _found(_tied(surplus)) == [("model.ties[0].terms", "no such field in this document")]


def test_the_target_of_a_linear_tie_is_read_also_where_its_terms_cannot_be() -> None:
    tie: Document = {"kind": "linear", "target": _ref("y"), "terms": 5}
    assert [path for path, _ in _found(_tied(tie))] == [
        "model.ties[0].terms",
        "model.ties[0].target",
    ]


def test_strict_json_still_reads_a_model_with_ties() -> None:
    """The MCP server reads JSON strictly, where a list is no tuple unless JSON says so."""
    linear, _, _ = ABSENT["term"]
    good: Document = {**linear, "terms": [{"source": _ref("a"), "factor": 1.0}]}
    text = json.dumps(_tied(good)["model"])
    model = FitModel.model_validate_json(text, strict=True)
    assert model == FitModel.model_validate_json(text)
    assert FitModel.model_validate(model) == model
    with pytest.raises(ValidationError, match="valid tuple"):
        FitModel.model_validate(json.loads(text), strict=True)


@pytest.mark.anyio
async def test_every_door_reports_every_absent_name(capsys: pytest.CaptureFixture[str]) -> None:
    spec = _tied(ABSENT["source"][0], ABSENT["area target"][0])
    spec["settings"] = {"kind": "trf"}
    expected = str(_report(spec))
    assert expected.startswith("the input has 2 errors: model.ties[0].source: ")
    with pytest.raises(SpecError) as notebook:
        sf.fit(**spec)  # ty: ignore[invalid-argument-type]  a client's untyped document
    code, _, err = _cli(capsys, spec)
    async with Client(build_server()) as client:
        with pytest.raises(ToolError) as mcp:
            await client.call_tool("fit_fit", {"step": spec})
    assert (code, err) == (codes.USAGE, expected + "\n")
    assert str(notebook.value) == str(mcp.value) == expected
