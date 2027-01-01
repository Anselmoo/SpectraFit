"""The PrepStep budget: at most 16 kinds, 6 methods per kind, a cap of code lines, 3 tests per kind.

Binning is `Regrid(method="bin_mean")`, not a kind of its own.
Lines are code lines of every module in `spectrafit.prep`: blank
lines, comment-only lines and docstrings do not count. The 11 kinds of 2.0 and all shared code stay
within 2,056 lines. A kind added after them brings 190 lines of its own, so that a new filter is
possible without a new cap; the kinds of 2.0 take 31 to 259 lines, median 186.
"""

import ast
import enum
import io
import os
import re
import tokenize
import types
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Annotated, Literal, Union, get_args, get_origin

import pytest
from pydantic import BaseModel

import spectrafit.prep
from spectrafit.prep.union import PrepStepSpec
from spectrafit.steps import Step

MAX_KINDS = 16
MAX_METHODS = 6
MAX_LINES = 2_056
LINES_PER_NEW_KIND = 190
KINDS_OF_2_0 = frozenset(
    {
        "calibrate_velocity",
        "chirp_correct",
        "combine",
        "derivative",
        "despike",
        "mask",
        "merge",
        "regrid",
        "shift_t0",
        "smooth",
        "subtract_background",
    }
)
MIN_TESTS = 3
NON_CODE_TOKENS = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
)
TESTS = Path(__file__).resolve().parent
PREP = Path(spectrafit.prep.__file__).parent
#: The kinds whose tests stand in a module of another name than `test_prep_<kind>.py`.
SHARED_TEST_FILE = {
    "shift_t0": "test_prep_time.py",
    "chirp_correct": "test_prep_time.py",
    "calibrate_velocity": "test_prep_velocity.py",
}


def _kinds() -> dict[str, type[Step]]:
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    return {member.kind: member for member in members}


def _choices(annotation: object) -> int:
    """Count the choices an annotation offers: Literal values, union models, enum members.

    Args:
        annotation: A field annotation, possibly a `type` alias, `Annotated`, an optional or a
            container whose first argument holds the choices.

    Returns:
        The number of choices; None in a union is no choice, a plain type offers none.
    """
    value = getattr(annotation, "__value__", annotation)  # a `type` alias
    origin = get_origin(value)
    if origin is Literal:
        return len(get_args(value))
    if origin is Union or origin is types.UnionType:
        return sum(_choices(member) for member in get_args(value) if member is not type(None))
    if origin is not None:  # Annotated[...] or tuple[...]: the first argument holds the choices
        return _choices(get_args(value)[0])
    if isinstance(value, type) and issubclass(value, enum.Enum):
        return len(value)
    return 1 if isinstance(value, type) and issubclass(value, BaseModel) else 0


def _field_choices(step: type[BaseModel]) -> dict[str, int]:
    """Count the choices of every field of a step, whatever the field is called.

    Args:
        step: A step class or a model.

    Returns:
        The count by field name; the `step` tag of the union, `Literal[kind]`, is left out.
    """
    return {
        name: _choices(field.annotation)
        for name, field in step.model_fields.items()
        if not (name == "step" and _choices(field.annotation) == 1)
    }


def test_there_are_at_most_16_kinds_and_none_is_bin() -> None:
    kinds = _kinds()
    assert len(kinds) <= MAX_KINDS
    assert "bin" not in kinds
    assert "regrid" in kinds


def test_no_kind_has_more_than_6_methods() -> None:
    for kind, step in _kinds().items():
        over = {name: n for name, n in _field_choices(step).items() if n > MAX_METHODS}
        assert over == {}, f"{kind} offers more than {MAX_METHODS} choices in {over}"


def test_an_optional_literal_counts_by_its_members() -> None:
    class Planted(BaseModel):
        weighting: Literal["a", "b", "c", "d", "e", "f", "g"] | None = None

    assert _field_choices(Planted) == {"weighting": 7}


SEVEN = Literal["a", "b", "c", "d", "e", "f", "g"]


class _PlantedMethod(BaseModel):
    method: SEVEN = "a"


class _PlantedWeighting(BaseModel):
    weighting: SEVEN = "a"


class _PlantedOther(BaseModel):
    anything: SEVEN | None = None


@pytest.mark.parametrize("planted", [_PlantedMethod, _PlantedWeighting, _PlantedOther])
def test_a_field_with_seven_choices_breaks_the_cap_whatever_its_name(
    planted: type[BaseModel],
) -> None:
    assert max(_field_choices(planted).values()) > MAX_METHODS


def test_models_enums_and_containers_count_their_members() -> None:
    class A(BaseModel):
        pass

    class Choice(enum.Enum):
        ONE = 1
        TWO = 2

    assert _choices(A | None) == 1
    assert _choices(Choice) == 2
    assert _choices(Annotated[tuple[Literal["x", "y"], ...], "meta"]) == 2


def test_the_method_counts_are_the_ones_the_drafts_name() -> None:
    counts = {
        kind: _choices(step.model_fields[name].annotation)
        for kind, step in _kinds().items()
        if kind in KINDS_OF_2_0
        for name in ("method", "methods")
        if name in step.model_fields
    }
    assert counts == {
        "mask": 5,
        "smooth": 3,
        "regrid": 3,
        "derivative": 2,
        "despike": 4,
        "subtract_background": 4,
    }


def _token_rows(source: str) -> set[int]:
    """Return the rows that some token other than a comment or layout token touches.

    A token that spans several rows, such as a multi-line string, touches each of them.
    """
    rows: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in NON_CODE_TOKENS:
            rows.update(range(token.start[0], token.end[0] + 1))
    return rows


def _docstring_rows(source: str) -> set[int]:
    """Return the rows of every module, class and function docstring.

    A docstring that shares its row with code, as in `def f(): "x"; return 1`, drops
    that row.
    """
    rows: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            rows.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return rows


def _code_lines(source: str) -> int:
    """Count the lines of `source` that are neither blank, comment-only nor docstring.

    Args:
        source: Python source text.

    Returns:
        The number of code lines.
    """
    return len(_token_rows(source) - _docstring_rows(source))


def _planted_module(code_lines: int, docstring_lines: int = 0) -> str:
    """Build a module of assignments with a docstring, comments and blanks.

    Args:
        code_lines: Number of assignment lines.
        docstring_lines: Number of prose lines inside the module docstring; none, no docstring.

    Returns:
        The source text.
    """
    docstring = (
        ['"""Planted module.', *["prose"] * docstring_lines, '"""'] if docstring_lines else []
    )
    body = [f"x{index} = {index}" for index in range(code_lines)]
    return "\n".join([*docstring, "# a comment", "", *body, "", "# another comment"]) + "\n"


def _package_code_lines(root: Path) -> int:
    """Count the code lines of every module below a package directory, subpackages included.

    Args:
        root: The package directory.

    Returns:
        The number of code lines.
    """
    return sum(_code_lines(path.read_text(encoding="utf-8")) for path in root.rglob("*.py"))


@pytest.mark.skipif(
    "MUTANT_UNDER_TEST" in os.environ, reason="mutmut's trampolines are not prep's code"
)
@pytest.mark.structural
def test_prep_is_within_its_budget_of_code_lines() -> None:
    """The budget holds for the source tree; mutmut's trampolines would count as code."""
    kinds = _kinds()
    total, budget = _package_code_lines(PREP), _line_budget(kinds)
    assert total <= budget, f"prep has {total} code lines, the budget is {budget}"
    old = total - _lines_of_new_kinds(PREP, kinds)
    assert old <= MAX_LINES, (
        f"prep has {old} code lines beside the new kinds, more than {MAX_LINES}"
    )


def _line_budget(kinds: Collection[str]) -> int:
    """Give the most code lines `spectrafit.prep` may have.

    Args:
        kinds: The kinds of the union.

    Returns:
        `MAX_LINES`, and `LINES_PER_NEW_KIND` more for each kind 2.0 does not have; a kind that
        replaces one of 2.0 adds nothing, since the lines of the old one are free.
    """
    return MAX_LINES + LINES_PER_NEW_KIND * max(0, len(kinds) - len(KINDS_OF_2_0))


def _lines_of_new_kinds(root: Path, kinds: Mapping[str, type[BaseModel]]) -> int:
    """Count the code lines that exist for the kinds 2.0 does not have.

    Args:
        root: The package directory.
        kinds: The classes by kind.

    Returns:
        The lines of each module that defines new kinds only, and the lines of the generated
        union that name them. A new kind in a module of an old one counts as old code.
    """
    names = {kind in KINDS_OF_2_0: set[str]() for kind in kinds}
    for kind, step in kinds.items():
        names[kind in KINDS_OF_2_0].add(step.__name__)
    new, old = names.get(False, set()), names.get(True, set())
    lines = 0
    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        defined = {node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
        if path.name == "union.py":
            lines += sum(not new.isdisjoint(re.findall(r"\w+", row)) for row in source.splitlines())
        elif defined & new and not defined & old:
            lines += _code_lines(source)
    return lines


def test_the_kinds_of_2_0_get_no_line_more() -> None:
    assert _line_budget(KINDS_OF_2_0) == MAX_LINES == 2_056
    assert _line_budget(KINDS_OF_2_0 - {"mask"}) == 2_056
    assert _line_budget((KINDS_OF_2_0 - {"mask"}) | {"new"}) == 2_056


@pytest.mark.parametrize(("new", "lines"), [(1, 2_246), (2, 2_436), (5, 3_006)])
def test_each_new_kind_brings_190_lines(new: int, lines: int) -> None:
    assert _line_budget([*KINDS_OF_2_0, *(f"new{i}" for i in range(new))]) == lines


class _OldKind(BaseModel):
    pass


class _NewKind(BaseModel):
    pass


@pytest.mark.structural
@pytest.mark.parametrize(
    ("where", "lines"),
    [("new.py", 5 + 2), ("old.py", 2)],
    ids=["a module of its own", "in the module of an old kind"],
)
def test_only_a_module_of_its_own_counts_for_a_new_kind(
    tmp_path: Path, where: str, lines: int
) -> None:
    """Five lines of the new kind and two of the union; an old module that grows stays old code."""
    (tmp_path / "base.py").write_text(_planted_module(code_lines=9), encoding="utf-8")
    (tmp_path / "old.py").write_text("class _OldKind:\n    a = 1\n", encoding="utf-8")
    with (tmp_path / where).open("a", encoding="utf-8") as module:
        module.write("class _NewKind:\n    a = 1\n    b = 2\n\n\nx = 1\ny = 2\n")
    imports = "from new import _NewKind\nfrom old import _OldKind\n"
    union = f"{imports}\ntype T = (\n    _NewKind\n    | _OldKind\n)\n"
    (tmp_path / "union.py").write_text(union, encoding="utf-8")
    kinds = {"mask": _OldKind, "new": _NewKind}
    assert _lines_of_new_kinds(tmp_path, kinds) == lines
    assert _lines_of_new_kinds(tmp_path, {"mask": _OldKind}) == 0


def test_a_module_in_a_subpackage_counts_toward_the_budget(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.py").write_text(_planted_module(code_lines=MAX_LINES + 1))
    (tmp_path / "top.py").write_text(_planted_module(code_lines=3))
    assert _package_code_lines(tmp_path) == MAX_LINES + 4
    assert _package_code_lines(tmp_path) > MAX_LINES


def test_blank_and_comment_only_lines_are_not_code() -> None:
    assert _code_lines("\n# a comment\n    # an indented comment\n\n") == 0


def test_a_trailing_comment_leaves_its_code_line_counted() -> None:
    assert _code_lines("x = 1  # why\n") == 1


def test_module_class_and_function_docstrings_are_dropped() -> None:
    source = (
        '"""Module\ndocstring."""\n'
        "class C:\n"
        '    """Class\n    docstring."""\n'
        "    def f(self) -> int:\n"
        '        """Method docstring."""\n'
        "        return 1\n"
        "async def g() -> int:\n"
        '    """Async docstring."""\n'
        "    return 2\n"
    )
    assert _code_lines(source) == 5


def test_a_string_that_is_not_a_docstring_counts_every_line() -> None:
    source = 'x = """one\ntwo\nthree"""\ny = 1\n'
    assert _code_lines(source) == 4


def test_a_string_statement_after_the_first_statement_is_not_a_docstring() -> None:
    assert _code_lines('x = 1\n"""not a docstring\nover two lines"""\n') == 3


def test_a_hash_inside_a_multi_line_string_still_counts() -> None:
    assert _code_lines('x = """\n# not a comment\n"""\n') == 3


def test_a_docstring_heavy_module_counts_only_its_code_lines() -> None:
    lines = _code_lines(_planted_module(code_lines=1_000, docstring_lines=3_000))
    assert lines == 1_000
    assert lines <= MAX_LINES


def test_a_planted_block_one_code_line_over_the_cap_is_over_the_budget() -> None:
    lines = _code_lines(_planted_module(code_lines=MAX_LINES + 1))
    assert lines == MAX_LINES + 1
    assert lines > MAX_LINES


def _names_kind(node: ast.AST, step: type[Step]) -> bool:
    """Say whether a test body builds or runs a kind: it names the class or the kind id.

    Args:
        node: A test function.
        step: The step class of the kind.

    Returns:
        True if the body holds the class name or the string of the registered kind.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id == step.__name__:
            return True
        if isinstance(child, ast.Attribute) and child.attr == step.__name__:
            return True
        if isinstance(child, ast.Constant) and child.value == step.kind:
            return True
    return False


def _tests_of_kind(source: str, step: type[Step]) -> list[str]:
    """List the tests of a module that construct or run a kind.

    Args:
        source: The test module text.
        step: The step class of the kind.

    Returns:
        The names of the test functions that name the class or the kind id.
    """
    return [
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
        and _names_kind(node, step)
    ]


def test_every_kind_has_three_tests() -> None:
    for kind, step in _kinds().items():
        name = SHARED_TEST_FILE.get(kind, f"test_prep_{kind}.py")
        found = _tests_of_kind((TESTS / name).read_text(encoding="utf-8"), step)
        assert len(found) >= MIN_TESTS, f"{kind} has {len(found)} tests in {name}"


def test_a_test_that_only_has_the_kind_in_a_variable_name_does_not_count() -> None:
    source = "\n".join(f"def test_{i}() -> None:\n    masked = 1\n" for i in range(3))
    assert _tests_of_kind(source, _kinds()["mask"]) == []


def test_a_test_that_names_the_class_or_the_kind_id_counts() -> None:
    source = (
        "def test_a() -> None:\n    Mask(methods=())\n"
        "def test_b() -> None:\n    prep.Mask\n"
        'def test_c() -> None:\n    call("mask")\n'
        "def helper() -> None:\n    Mask()\n"
    )
    assert _tests_of_kind(source, _kinds()["mask"]) == ["test_a", "test_b", "test_c"]
