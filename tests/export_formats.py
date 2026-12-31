"""Find the export formats of SpectraFit in its code.

An export turns what a project holds into a text or a file for a reader outside it. Two places make
one, and both are read from the code, so a new export is found without a list being kept:

- `writers`: a public function or method of a public module that gives bytes or a ``DataTree``;
  that takes a file and gives nothing, so it can only have written; or that has a word of
  `WRITER_WORDS` in its name and gives text, a file or nothing, or takes a file. One whose name
  starts with a word of `READER_WORDS` is a reader and is left out;
- `step_forms`: a registered step that plans files or gives a text, once per form its fields name,
  since a door offers every one of them.
"""

import ast
import re
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from typing import Final, Literal, TypeAliasType, get_args, get_origin

import spectrafit
from spectrafit.steps import Step
from spectrafit.steps.files import FileContents

SOURCE: Final = Path(spectrafit.__file__).parent

WRITER_WORDS: Final = re.compile(
    r"bundle|cif|csv|datatree|dump|export|graph|hdf|html|ipynb|json|jsonl|"
    r"latex|long|markdown|mcp|md|netcdf|nexus|notebook|npz|parquet|pdf|png|"
    r"python|render|save|script|svg|table|tex|toml|tsv|txt|write|xlsx|xml|"
    r"yaml|yml|zip"
)
"""Words that name a format or the act of writing one."""

READER_WORDS: Final = re.compile(r"check|load|parse|read|resolve|verify")

_FILE_TYPES: Final = frozenset(
    {"BinaryIO", "BytesIO", "IO", "Path", "PathLike", "ProjectPath", "StringIO", "TextIO"}
)
"""The types of a parameter that names or is an open file."""

_FILE_NAMES: Final = re.compile(r"destination|directory|file|filename|folder|path")
"""Words of a parameter that names a file by a plain text."""

_FILE_ENDINGS: Final = ("Bundle", "Contents", "File", "Files", "Longhand", "Text", "TextView")
"""How the models end that hold or name a written text or file."""


def _words(annotation: ast.expr | None) -> frozenset[str]:
    """Give the names in an annotation, also in a quoted one.

    Args:
        annotation (ast.expr | None): The annotation.

    Returns:
        frozenset[str]: Its names.
    """
    if annotation is None:
        return frozenset()
    names: set[str] = set()
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(re.findall(r"\w+", node.value))
    return frozenset(names)


def _takes_file(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Tell whether a function takes a path or an open file.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The function.

    Returns:
        bool: True if a parameter has a file type or a file word in its name.
    """
    given = function.args
    return any(
        _words(parameter.annotation) & _FILE_TYPES
        or any(_FILE_NAMES.fullmatch(word) for word in parameter.arg.split("_"))
        for parameter in (*given.posonlyargs, *given.args, *given.kwonlyargs)
    )


def _writes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Tell whether a function has the signature of a writer.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The function.

    Returns:
        bool: As the module says.
    """
    words = function.name.split("_")
    given = _words(function.returns)
    if not words[0] or READER_WORDS.fullmatch(words[0]):
        return False
    if given & {"bytes", "DataTree"}:
        return True
    takes_file = _takes_file(function)
    silent = function.returns is None or ast.unparse(function.returns) in {"None", "'None'"}
    if silent and takes_file:
        return True
    filed = bool(given & {"str", "Path"}) or any(name.endswith(_FILE_ENDINGS) for name in given)
    named = any(WRITER_WORDS.fullmatch(word) for word in words)
    return named and (filed or silent or takes_file)


def writers(root: Path = SOURCE) -> frozenset[str]:
    """Find the functions and methods that write a format.

    Args:
        root (Path): The package folder.

    Returns:
        frozenset[str]: ``<module path>::<name>``, a method as ``<class>.<name>``.
    """
    found: set[str] = set()
    for path in root.rglob("*.py"):
        place = path.relative_to(root)
        if any(part.startswith("_") and part != "__init__.py" for part in place.parts):
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _writes(node):
                found.add(f"{place.as_posix()}::{node.name}")
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                found |= {
                    f"{place.as_posix()}::{node.name}.{item.name}"
                    for item in node.body
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and _writes(item)
                }
    return frozenset(found)


def _choices(annotation: object) -> tuple[str, ...]:
    """Give the texts a field of a step chooses from.

    Args:
        annotation (object): The annotation of the field.

    Returns:
        tuple[str, ...]: The values of its ``Literal``, also of the items of a tuple; none for any
            other field.
    """
    if isinstance(annotation, TypeAliasType):
        return _choices(annotation.__value__)
    if get_origin(annotation) is Literal:
        return tuple(str(value) for value in get_args(annotation))
    if get_origin(annotation) is tuple:
        return _choices(get_args(annotation)[0])
    return ()


def step_forms(steps: Iterable[type[Step]]) -> frozenset[str]:
    """Find the forms the export steps offer.

    Args:
        steps (Iterable[type[Step]]): The registered steps.

    Returns:
        frozenset[str]: ``<kind>`` and the chosen form of each of its fields, joined by blanks.
    """
    found: set[str] = set()
    for step in steps:
        given = step.output_model
        text = given.model_fields.get("text")
        if step.effect != "files" and given is not FileContents and text is None:
            continue
        fields = {
            name: choices
            for name, info in step.model_fields.items()
            if (choices := _choices(info.annotation))
        }
        for chosen in product(*fields.values()):
            found.add(" ".join((step.kind, *chosen)))
    return frozenset(found)
