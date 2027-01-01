"""No `Any` or `object` in Pydantic model fields and type aliases.

ruff ANN401 covers bare `Any` in function signatures; `tools/check_no_any.py` covers what
it cannot see: model fields and type aliases. Every rule fails on a planted file in a
temporary tree.
"""

import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from tools.check_no_any import find_any_uses, main

REPO = Path(__file__).resolve().parents[1]
BIN: Final = Path(sys.executable).parent
"""The folder of the locked environment's `ruff` and `ty`."""

HEADER = (
    "from typing import Annotated, Any, Callable, Literal, Optional, TypeAlias\n"
    "from pydantic import BaseModel, Field, RootModel\n\n"
)


def model(field: str, *imports: str) -> str:
    # The field sits on line len(imports) + 4 of the returned source.
    head = "".join(f"{line}\n" for line in imports)
    return f"{head}from pydantic import BaseModel\n\nclass M(BaseModel):\n    {field}\n"


FIELD = "Any in field 'x' of model 'M'"
OBJECT = "object in field 'x' of model 'M'"

PLANTED = {
    "dict_str_any": (model("x: dict[str, Any]", "from typing import Any"), 5, FIELD),
    "type_statement_object": ("type J = object\n", 1, "object in type alias 'J'"),
    "annotated_first_argument": (
        HEADER + "class M(BaseModel):\n    x: Annotated[Any, Field(description='d')]\n",
        5,
        FIELD,
    ),
    "annotated_metadata": (
        HEADER + "class M(BaseModel):\n    x: Annotated[int, Field(default_factory=object)]\n",
        5,
        OBJECT,
    ),
    "from_import_alias": (model("x: list[A]", "from typing import Any as A"), 5, FIELD),
    "typing_extensions_from_import_alias": (
        model("x: A", "from typing_extensions import Any as A"),
        5,
        FIELD,
    ),
    "module_alias_attribute": (model("x: t.Any", "import typing as t"), 5, FIELD),
    "typing_extensions_attribute": (
        model("x: typing_extensions.Any", "import typing_extensions"),
        5,
        FIELD,
    ),
    "type_alias_annotation": (
        "from typing import TypeAlias\n\nX: TypeAlias = list[object]\n",
        3,
        "object in type alias 'X'",
    ),
    "type_alias_attribute": (
        "import typing as t\n\nX: t.TypeAlias = list[object]\n",
        3,
        "object in type alias 'X'",
    ),
    "type_alias_type_positional": (
        "from typing import Any, TypeAliasType\n\nY = TypeAliasType('Y', dict[str, Any])\n",
        3,
        "Any in type alias 'Y' (TypeAliasType)",
    ),
    "type_alias_type_keyword": (
        "from typing_extensions import TypeAliasType as T\n\nZ = T('Z', value=list[object])\n",
        3,
        "object in type alias 'Z' (TypeAliasType)",
    ),
    "type_alias_type_attribute": (
        "import typing\n\nZ = typing.TypeAliasType('Z', list[object])\n",
        3,
        "object in type alias 'Z' (TypeAliasType)",
    ),
    "string_field": (model("x: 'dict[str, Any]'", "from typing import Any"), 5, FIELD),
    "string_inside_subscript": (model("x: list['object']"), 4, OBJECT),
    "quoted_any_inside_subscript": (
        model("x: dict[str, 'Any']", "from typing import Any"),
        5,
        FIELD,
    ),
    "string_alias": ("type S = 'list[object]'\n", 1, "object in type alias 'S'"),
    "unreadable_string": (
        model("x: 'dict[str,'"),
        4,
        "unreadable annotation in field 'x' of model 'M'",
    ),
    "union": (model("x: int | object"), 4, OBJECT),
    "optional_and_callable": (
        HEADER + "class M(BaseModel):\n    x: Optional[Callable[[Any], int]]\n",
        5,
        FIELD,
    ),
    "field_with_default": (
        HEADER + "class M(BaseModel):\n    x: object = None\n",
        5,
        OBJECT,
    ),
    "root_model_subscript_base": (
        HEADER + "class R(RootModel[int]):\n    root: object\n",
        5,
        "object in field 'root' of model 'R'",
    ),
    "dotted_base": (
        "import pydantic\n\nclass M(pydantic.BaseModel):\n    x: object\n",
        4,
        OBJECT,
    ),
    "model_in_function": (
        "from pydantic import BaseModel\n\ndef f():\n    class M(BaseModel):\n        x: object\n",
        5,
        OBJECT,
    ),
    "alias_in_function": (
        "from typing import Any\n\ndef f() -> None:\n    type K = Any\n",
        4,
        "Any in type alias 'K'",
    ),
    "alias_in_class": ("class C:\n    type K = object\n", 2, "object in type alias 'K'"),
    "implicit_subscript": (
        "from typing import Any\n\nPayload = dict[str, Any]\n",
        3,
        "Any in implicit type alias 'Payload'",
    ),
    "implicit_bare_any": (
        "from typing import Any\n\nA = Any\n",
        3,
        "Any in implicit type alias 'A'",
    ),
    "implicit_attribute_any": (
        "import typing\n\nA = typing.Any\n",
        3,
        "Any in implicit type alias 'A'",
    ),
    "implicit_imported_as_alias": (
        "from typing_extensions import Any as T\n\nA = T\n",
        3,
        "Any in implicit type alias 'A'",
    ),
    "implicit_object": ("J = object\n", 1, "object in implicit type alias 'J'"),
    "implicit_union": ("U = int | object\n", 1, "object in implicit type alias 'U'"),
    "implicit_used_by_a_field": (
        "from typing import Any\n\nPayload = dict[str, Any]\n\nclass M:\n    x: Payload\n",
        3,
        "Any in implicit type alias 'Payload'",
    ),
    # Pydantic resolves a quoted `Any` to `typing.Any`: quoting hides nothing.
    "implicit_quoted_any_in_subscript": (
        "from typing import Any\n\nP = dict[str, 'Any']\n",
        3,
        "Any in implicit type alias 'P'",
    ),
    "implicit_quoted_object_in_union": (
        "U = int | 'object'\n",
        1,
        "object in implicit type alias 'U'",
    ),
    "implicit_string_constant": (
        "from typing import Any\n\nS = 'dict[str, Any]'\n",
        3,
        "Any in implicit type alias 'S'",
    ),
    "implicit_lookup_with_any_key": (
        "from typing import Any\n\nMAPPING = {}\nK = MAPPING['Any']\n",
        4,
        "Any in implicit type alias 'K'",
    ),
    # ruff ANN401 only sees a bare `Any`; nested and quoted ones are caught here.
    "parameter_nested": (
        "from typing import Any\n\ndef f(x: dict[str, Any]) -> None:\n    pass\n",
        3,
        "Any in parameter 'x' of function 'f'",
    ),
    "parameter_quoted": (
        "from typing import Any\n\ndef f(x: 'dict[str, Any]') -> None:\n    pass\n",
        3,
        "Any in parameter 'x' of function 'f'",
    ),
    "kwargs_nested": (
        "import typing\n\ndef f(**kw: dict[str, typing.Any]) -> None:\n    pass\n",
        3,
        "Any in parameter 'kw' of function 'f'",
    ),
    "return_nested": (
        "from typing import Any\n\ndef f(\n    x: int,\n) -> list[Any]:\n    return []\n",
        5,
        "Any in return type of function 'f'",
    ),
    "async_method": (
        (
            "from typing import Any\n\nclass C:\n    async def m(self, x: list[Any]) -> None:\n"
            "        pass\n"
        ),
        4,
        "Any in parameter 'x' of function 'm'",
    ),
    "method_of_a_model": (
        HEADER + "class M(BaseModel):\n    def f(self) -> dict[str, Any]:\n        return {}\n",
        5,
        "Any in return type of function 'f'",
    ),
    "unreadable_parameter": (
        "def f(x: 'dict[str,') -> None:\n    pass\n",
        1,
        "unreadable annotation in parameter 'x' of function 'f'",
    ),
    "local_variable": (
        "from typing import Any\n\ndef f() -> None:\n    y: dict[str, Any] = {}\n",
        4,
        "Any in variable 'y'",
    ),
    "module_variable": (
        "from typing import Any\n\nCACHE: dict[str, Any] = {}\n",
        3,
        "Any in variable 'CACHE'",
    ),
    "non_model_class_attribute": (
        "from typing import Any\n\nclass C:\n    x: Any\n",
        4,
        "Any in variable 'x'",
    ),
    "type_alias_any_once": (
        "from typing import Any, TypeAlias\n\nX: TypeAlias = dict[str, Any]\n",
        3,
        "Any in type alias 'X'",
    ),
    "type_parameter_bound": ("type X[T: object] = list[T]\n", 1, "object in type alias 'X'"),
    "type_parameter_default": ("type X[T = object] = list[T]\n", 1, "object in type alias 'X'"),
}


def scan(tmp_path: Path, source: str) -> list[tuple[int, str]]:
    (tmp_path / "planted.py").write_text(source, encoding="utf-8")
    return [(use.line, use.detail) for use in find_any_uses([tmp_path])]


@pytest.mark.parametrize(("source", "line", "detail"), PLANTED.values(), ids=PLANTED.keys())
def test_planted_use_is_flagged_once(tmp_path: Path, source: str, line: int, detail: str) -> None:
    assert scan(tmp_path, source) == [(line, detail)]


def test_finding_carries_the_file_path(tmp_path: Path) -> None:
    module = tmp_path / "planted.py"
    module.write_text("type J = object\n", encoding="utf-8")
    assert [use.path for use in find_any_uses([tmp_path])] == [str(module)]
    assert [use.path for use in find_any_uses([module])] == [str(module)]


def test_subclass_of_a_model_from_another_file(tmp_path: Path) -> None:
    (tmp_path / "a_base.py").write_text(
        "from pydantic import BaseModel\n\nclass Base(BaseModel):\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "b_mid.py").write_text(
        "from a_base import Base\n\nclass Mid(Base):\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "c_leaf.py").write_text(
        "from b_mid import Mid\n\nclass Leaf(Mid):\n    x: object\n", encoding="utf-8"
    )
    uses = find_any_uses([tmp_path])
    assert [(Path(use.path).name, use.line, use.detail) for use in uses] == [
        ("c_leaf.py", 4, "object in field 'x' of model 'Leaf'")
    ]


def test_subclass_is_not_a_model_without_a_scanned_base(tmp_path: Path) -> None:
    (tmp_path / "leaf.py").write_text(
        "from elsewhere import Base\n\nclass Leaf(Base):\n    x: object\n", encoding="utf-8"
    )
    assert find_any_uses([tmp_path]) == ()


def test_any_and_object_in_one_field_are_two_findings_and_repeats_collapse(tmp_path: Path) -> None:
    source = (
        "from typing import Any\nfrom pydantic import BaseModel\n\n"
        "class M(BaseModel):\n    x: dict[Any, Any] | object | list[object]\n"
    )
    assert scan(tmp_path, source) == [
        (5, "Any in field 'x' of model 'M'"),
        (5, "object in field 'x' of model 'M'"),
    ]


def test_every_parameter_kind_is_checked(tmp_path: Path) -> None:
    source = (
        "from typing import Any\n\n"
        "def f(a: list[Any], /, b: list[Any], *c: list[Any], d: list[Any], **e: list[Any]):\n"
        "    pass\n"
    )
    assert scan(tmp_path, source) == [
        (3, f"Any in parameter '{name}' of function 'f'") for name in "abcde"
    ]


def test_object_stays_legal_outside_fields_and_aliases(tmp_path: Path) -> None:
    source = (
        "from typing import Any\n\n"
        "def f(x: object, *a: object, **k: object) -> list[object]:\n"
        "    y: dict[str, object] = {}\n"
        "    return [y]\n\n"
        "Z: object = None\n"
    )
    assert scan(tmp_path, source) == []


def test_findings_are_ordered_by_line(tmp_path: Path) -> None:
    source = "type B = object\n\nclass M:\n    pass\n\ntype A = object\n"
    assert [line for line, _ in scan(tmp_path, source)] == [1, 6]


def test_alias_inside_a_model_is_reported_once_as_an_alias(tmp_path: Path) -> None:
    source = (
        "from typing import TypeAlias\nfrom pydantic import BaseModel\n\n"
        "class M(BaseModel):\n    K: TypeAlias = object\n"
    )
    assert scan(tmp_path, source) == [(5, "object in type alias 'K'")]


def test_alias_without_a_value_is_empty(tmp_path: Path) -> None:
    assert scan(tmp_path, "from typing import TypeAlias\n\nX: TypeAlias\n") == []


def test_type_alias_type_without_a_value_is_empty(tmp_path: Path) -> None:
    assert scan(tmp_path, "from typing import TypeAliasType\n\nY = TypeAliasType('Y')\n") == []


CLEAN = {
    "function_parameter_and_return": "def f(x: object) -> object:\n    return x\n",
    "dunder_eq": "class C:\n    def __eq__(self, other: object) -> bool:\n        return True\n",
    "kwargs": "def f(**kwargs: object) -> None:\n    pass\n",
    "function_local": "def f() -> None:\n    y: object = 1\n    z: object\n",
    "call_base": "class C(make()):\n    x: object\n",
    "non_model_class_field": "class C:\n    x: object\n    y: list[object]\n",
    "json_value": model("x: JsonValue", "from pydantic import JsonValue"),
    "field_named_any": model("Any_count: int\n    objects: list[str]"),
    "unimported_any": model("x: Any"),
    "local_class_named_any": model("x: Any", "class Any:\n    pass\n"),
    "any_from_elsewhere": model("x: Any", "from other import Any"),
    "relative_import": model("x: Any", "from . import Any"),
    "import_other_module": model("x: os.Any", "import os"),
    "literal_strings": HEADER
    + "class M(BaseModel):\n    x: Literal['Any', 'object']\n    y: typing.Literal['object']\n",
    "annotated_metadata_string": HEADER
    + "class M(BaseModel):\n    x: Annotated[int, Field(description='any object')]\n"
    + "    y: Annotated[int, 'object']\n",
    "model_methods_and_config": (
        "from pydantic import BaseModel, ConfigDict\n\n"
        "class M(BaseModel):\n    model_config = ConfigDict(frozen=True)\n    x: int\n\n"
        "    def f(self, y: object) -> object:\n        z: object = y\n        return z\n"
    ),
    "plain_alias": "type Number = int | float\nfrom typing import TypeAlias\nN: TypeAlias = int\n",
    "plain_type_parameter": (
        "type X[T] = list[T]\ntype Y[**P] = list[int]\ntype Z[*Ts] = tuple[*Ts]\n"
    ),
    "plain_alias_type": "from typing import TypeAliasType\n\nY = TypeAliasType('Y', int)\n",
    "implicit_prose_strings": (
        "from typing import Any\n\nMSG = 'Any value is fine'\nV = '1.0'\nNAME = 'spectrafit'\n"
    ),
    "implicit_sentinel_call": "_SENTINEL = object()\n",
    "implicit_typevar_call": "from typing import TypeVar\n\nT = TypeVar('T', bound=int)\n",
    "implicit_literals": "N = 3\nNAMES = ['a', 'b']\nD = {'a': 1}\nX = 1 + 2\n",
    "implicit_lookup": (
        "MAPPING = {}\nM = MAPPING['x']\nK = MAPPING['Any']\nL = MAPPING['log level']\n"
    ),
    "implicit_plain_name": "class A:\n    pass\n\nB = A\nC = os.path\nD = a.b[0]\n",
    "implicit_unimported_any": "A = Any\n",
    "implicit_function_local": "from typing import Any\n\ndef f():\n    x = dict[str, Any]\n",
    "implicit_class_level": "from typing import Any\n\nclass C:\n    x = dict[str, Any]\n",
    "implicit_multi_target": "from typing import Any\n\nA = B = Any\n",
    "implicit_non_name_target": "from typing import Any\n\nobj.a = Any\nitems[0] = Any\n",
    "plain_call_assignment": "from typing import TypeAliasType\n\nv = make('v', object)\n",
}


@pytest.mark.parametrize("source", CLEAN.values(), ids=CLEAN.keys())
def test_out_of_scope_code_is_not_flagged(tmp_path: Path, source: str) -> None:
    assert scan(tmp_path, source) == []


def test_main_prints_findings_and_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "bad.py"
    module.write_text("type J = object\n", encoding="utf-8")
    assert main([str(tmp_path)]) == 1
    assert capsys.readouterr().out == f"{module}:1: object in type alias 'J'\n"


def test_main_returns_zero_when_clean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "ok.py").write_text("type J = int\n", encoding="utf-8")
    assert main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.structural
def test_repository_has_no_any_or_object_in_fields_and_aliases() -> None:
    assert main([str(REPO / "src"), str(REPO / "tools"), str(REPO / "tests")]) == 0


def _run_in_repo(*argv: str) -> "subprocess.CompletedProcess[str]":
    """Run a command in the repository root, as the lint task does.

    Args:
        *argv (str): The program and its arguments.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    return subprocess.run(argv, cwd=REPO, capture_output=True, text=True, check=False)  # noqa: S603  fixed argv


@pytest.mark.structural
def test_the_tree_has_no_any_or_object() -> None:
    done = _run_in_repo(sys.executable, "-m", "tools.check_no_any", "src", "tools", "tests")
    assert (done.returncode, done.stdout) == (0, "")


@pytest.mark.structural
def test_ruff_ann401_reports_nothing_in_src() -> None:
    done = _run_in_repo(str(BIN / "ruff"), "check", "--no-cache", "--select", "ANN401", "src")
    assert done.returncode == 0, done.stdout


@pytest.mark.structural
def test_ty_with_every_rule_reports_nothing_in_src() -> None:
    done = _run_in_repo(str(BIN / "ty"), "check", "src")
    assert done.returncode == 0, done.stdout
