"""Generate the checked-in caches of the CLI and notebook doors from the step registry.

These are written from the steps and never edited by hand (a new step is one file and
one test; this cache is regenerated, not authored):

* `src/spectrafit/cli/_manifest.py`: the command table `MANIFEST`, one `CommandEntry` per step,
  so `sf --help` imports no unit module;
* `src/spectrafit/_facade.py`: one typed function `sf.<kind>(...)` per step whose keyword
  parameters are the step's fields and whose return type is its `output_model`; the body
  imports the step module only when called and runs the step with ``door="notebook"``;
* in `src/spectrafit/prep/union.py`: the imports of the step modules and the members of the
  closed union `PrepStepSpec`, one per PrepStep of the prepare unit, the contract
  slots that are not registered included (`prep_steps`). The rest of that file is authored;
* in `docs/manual/prepare.md`: the line of each command of the prepare unit that has none yet, from
  the step's summary. A line that is there is kept, so its words may be improved by hand.

``--check`` regenerates all of them in memory and fails on any difference, so a stale cache cannot
reach main (`poe lint`). The output is formatted by ruff before it is compared or written.
"""

import argparse
import ast
import enum
import importlib
import keyword
import math
import pkgutil
import re
import subprocess
import sys
import textwrap
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

import spectrafit
import spectrafit.prep
from spectrafit.cli._commands import OptionEntry, command_entry
from spectrafit.steps import Step, registered_steps

REPO: Final = Path(__file__).resolve().parents[1]
MANIFEST_PATH: Final = REPO / "src" / "spectrafit" / "cli" / "_manifest.py"
FACADE_PATH: Final = REPO / "src" / "spectrafit" / "_facade.py"
ROOT_PATH: Final = REPO / "src" / "spectrafit" / "__init__.py"
UNION_PATH: Final = REPO / "src" / "spectrafit" / "prep" / "union.py"
CHAPTER_PATH: Final = REPO / "docs" / "manual" / "prepare.md"
UNION_NAME: Final = "PrepStepSpec"

type Target = Literal["cli", "facade", "prep", "manual"]

_TARGETS: Final[Mapping[str, tuple[Target, ...]]] = MappingProxyType(
    {
        "cli": ("cli",),
        "facade": ("facade",),
        "prep": ("prep",),
        "manual": ("manual",),
        "all": ("cli", "facade", "prep", "manual"),
    }
)
"""The files each ``--target`` choice handles."""

_BUILTIN_TYPES: Final = frozenset({str, int, float, bool, bytes})
_RESERVED: Final = frozenset({"open_project", "init_project", "settings"})
"""Facade names kept for the lifecycle functions; no step kind may take them.
`read`, `fit` and `commit` are the kinds of the read, fit and commit Steps."""

_LIFECYCLE: Final = ("init_project", "open_project", "settings")
"""The facade functions that are no step: they create or bind the project."""

_PROJECT_KEYWORD: Final = "project"
"""The facade keyword that passes the bound project; no step field may take it."""

_START_CHECK_KEYWORD: Final = "start_check"
"""The facade keyword that leaves out the repeats of a single fit; no step field may take it."""


class GenerationError(Exception):
    """A step cannot be put into a door: its name clashes or a type cannot be written."""


class Rendered(BaseModel):
    """Source text of one type with the imports it needs.

    Attributes:
        text (str): The type expression.
        imports (frozenset[tuple[str, str]]): ``(module, name)`` pairs to import.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    imports: frozenset[tuple[str, str]] = frozenset()


def _join(parts: Sequence[Rendered], separator: str) -> Rendered:
    """Join rendered types with a separator, uniting their imports.

    Args:
        parts (Sequence[Rendered]): The parts.
        separator (str): Text between the parts.

    Returns:
        Rendered: The joined text.
    """
    return Rendered(
        text=separator.join(part.text for part in parts),
        imports=_union(part.imports for part in parts),
    )


def _union(groups: Iterable[frozenset[tuple[str, str]]]) -> frozenset[tuple[str, str]]:
    """Unite sets of imports.

    Args:
        groups (Iterable[frozenset[tuple[str, str]]]): The sets.

    Returns:
        frozenset[tuple[str, str]]: Every import of any set.
    """
    united: set[tuple[str, str]] = set()
    for group in groups:
        united |= group
    return frozenset(united)


def _render_class(model_class: type) -> Rendered:
    """Write a class by name, a parametrised Pydantic generic with its arguments.

    Args:
        model_class (type): The class.

    Returns:
        Rendered: Its name and import.
    """
    if model_class in _BUILTIN_TYPES:
        return Rendered(text=model_class.__name__)
    metadata = getattr(model_class, "__pydantic_generic_metadata__", None)
    if isinstance(metadata, dict) and metadata.get("origin") is not None:
        origin = render_type(metadata["origin"])
        arguments = _join([render_type(argument) for argument in metadata["args"]], ", ")
        return Rendered(
            text=f"{origin.text}[{arguments.text}]", imports=origin.imports | arguments.imports
        )
    name = model_class.__qualname__
    return Rendered(text=name, imports=frozenset({(model_class.__module__, name)}))


def render_type(annotation: object) -> Rendered:
    """Write a field or output annotation as Python source.

    `Annotated` metadata is dropped: the step model validates the value, the facade only
    names its type.

    Args:
        annotation (object): The annotation.

    Returns:
        Rendered: Its source text and imports.

    Raises:
        GenerationError: A type alias without a module; any other form this generator does
            not write raises it from `_render_form`.
    """
    if annotation is None or annotation is type(None):
        return Rendered(text="None")
    if isinstance(annotation, typing.TypeAliasType):
        module = annotation.__module__
        if module is None:
            message = f"the type alias {annotation.__name__} has no module"
            raise GenerationError(message)
        return Rendered(
            text=annotation.__name__, imports=frozenset({(module, annotation.__name__)})
        )
    origin = typing.get_origin(annotation)
    if origin is None and isinstance(annotation, type):
        return _render_class(annotation)
    return _render_form(annotation, origin, typing.get_args(annotation))


def _render_form(annotation: object, origin: object, arguments: tuple[object, ...]) -> Rendered:
    """Write a subscripted form: Annotated, a union, Literal or tuple.

    Args:
        annotation (object): The annotation, for the error message.
        origin (object): Its `typing.get_origin`.
        arguments (tuple[object, ...]): Its `typing.get_args`.

    Returns:
        Rendered: Its source text and imports.

    Raises:
        GenerationError: The form is none of these.
    """
    if origin is typing.Annotated:
        return render_type(arguments[0])
    if origin in {types.UnionType, typing.Union}:
        return _join([render_type(argument) for argument in arguments], " | ")
    if origin is Literal:
        text = ", ".join(repr(argument) for argument in arguments)
        return Rendered(text=f"Literal[{text}]", imports=frozenset({("typing", "Literal")}))
    if origin is tuple:
        parts = [
            Rendered(text="...") if argument is Ellipsis else render_type(argument)
            for argument in arguments
        ]
        inner = _join(parts, ", ")
        return Rendered(text=f"tuple[{inner.text}]", imports=inner.imports)
    message = f"cannot write the type {annotation!r}"
    raise GenerationError(message)


def literal_default(value: object) -> str | None:
    """Write a default that is a plain literal; None when it is not one.

    Args:
        value (object): The field default.

    Returns:
        str | None: Its source text, or None for a default the facade leaves to the model.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    if isinstance(value, float) and math.isfinite(value):
        return repr(value)
    if value == ():
        return "()"
    return None


class _Parameter(BaseModel):
    """One keyword parameter of a facade function.

    Attributes:
        name (str): The field name.
        annotation (Rendered): Its type, ``| Unset`` added for a default left to the model.
        default (str | None): The default's source text; None for a required field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    annotation: Rendered
    default: str | None


def _parameter(name: str, field: FieldInfo) -> _Parameter:
    """Describe the facade parameter of one step field.

    Args:
        name (str): The field name.
        field (FieldInfo): The field.

    Returns:
        _Parameter: The parameter.
    """
    rendered = render_type(field.annotation)
    if field.is_required():
        return _Parameter(name=name, annotation=rendered, default=None)
    literal = None if field.default is PydanticUndefined else literal_default(field.default)
    if literal is not None:
        return _Parameter(name=name, annotation=rendered, default=literal)
    return _Parameter(
        name=name,
        annotation=Rendered(text=f"{rendered.text} | Unset", imports=rendered.imports),
        default="UNSET",
    )


def _names_taken() -> frozenset[str]:
    """Return the names a facade function may not take.

    Returns:
        frozenset[str]: Every submodule of `spectrafit`, the reserved verbs and the package's
            own public names that are not facade functions.
    """
    modules = {info.name for info in pkgutil.iter_modules(spectrafit.__path__)}
    return frozenset(modules | _RESERVED | {"__version__"})


def _checked_kinds(steps: Sequence[type[Step]]) -> None:
    """Refuse a step whose kind or field cannot be put into the facade.

    Args:
        steps (Sequence[type[Step]]): The steps.

    Raises:
        GenerationError: A kind is a Python keyword, a submodule of `spectrafit` or reserved,
            or a field takes the keyword ``project`` of the bound project or ``start_check`` of
            the repeats of a single fit.
    """
    taken = _names_taken()
    for step_cls in steps:
        if keyword.iskeyword(step_cls.kind) or step_cls.kind in taken:
            message = f"the step kind {step_cls.kind!r} cannot be a name of the spectrafit facade"
            raise GenerationError(message)
        if _PROJECT_KEYWORD in step_cls.model_fields:
            message = (
                f"the field {_PROJECT_KEYWORD!r} of {step_cls.kind} would be the facade keyword "
                "of the bound project"
            )
            raise GenerationError(message)
        if _START_CHECK_KEYWORD in step_cls.model_fields:
            message = (
                f"the field {_START_CHECK_KEYWORD!r} of {step_cls.kind} would be the facade "
                "keyword that switches the repeats of a fit"
            )
            raise GenerationError(message)


_FACADE_HEAD: Final = '''\
"""The notebook door: one typed function per registered step.

Generated by `tools/gen_doors.py` from `registered_steps()`; never edit by hand, run
`uv run poe facade`. `import spectrafit as sf` exports each function; ``sf.<kind>(...)`` takes
the step's fields as keyword arguments, validates them into the step model and runs it with
``door="notebook"``, whatever the frontend. A function imports its step's module only when
called, so `import spectrafit` stays light. A parameter typed ``| Unset`` keeps the
step's own default when left out.

The keyword ``project`` passes a project bound with `open_project`; the facade
keeps no bound project of its own. A step reads stored documents only from a bound project. A
writing step called with a project commits as origin ``human``: the call is the user's own
act. `init_project` and `open_project` are the two functions that are no step. The keyword
``start_check`` of a single fit switches its repeats from other start values; it is no field.
"""

from __future__ import annotations

import enum
import functools
import inspect
from typing import TYPE_CHECKING, Final, cast

'''

_FACADE_RUNTIME: Final = '''

class Unset(enum.Enum):
    """The marker of a parameter left out: the step keeps the field's default."""

    UNSET = "unset"


UNSET: Final = Unset.UNSET
"""The default of a parameter whose field default is not a plain literal."""


def _validated(step_cls: type[Step], given: dict[str, object]) -> Step:
    """Validate the given fields into a step; refuse with every error at once.

    Fields that do not validate raise a `SpecError` that lists every error with its path;
    an expression field over a limit of `spectrafit.model.ir.limits` raises its own
    `ExpressionLimitError`, not wrapped.

    Args:
        step_cls (type[Step]): The step class.
        given (dict[str, object]): The field values, `UNSET` ones already left out.

    Returns:
        Step: The validated step.
    """
    from pydantic import ValidationError

    from spectrafit.errors import raised_in_validation, spec_error
    from spectrafit.model.ir.limits import ExpressionLimitError

    try:
        return step_cls.model_validate(given)
    except ValidationError as error:
        limit = raised_in_validation(error, ExpressionLimitError)
        if limit is None:
            report = spec_error(error, given)
            raise report from error
        raise limit from error


def _every_error[**P, R](module: str, name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Make a facade function report a missing or unknown keyword with the other errors.

    Python raises a `TypeError` for a missing or unknown keyword before the function runs, one
    at a time and without the errors of the values given. When the call does not fit the
    signature, the keywords given are validated as the step model, which names every missing
    field, every unknown key and every bad value in one `SpecError`. A call that fails
    for any other reason, a positional argument for one, keeps its `TypeError`.

    Args:
        module (str): The module of the step class.
        name (str): The qualified name of the step class in it.

    Returns:
        Callable[[Callable[P, R]], Callable[P, R]]: The decorator, which keeps the signature.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                if not args:
                    import importlib

                    step_cls = cast("type[Step]", getattr(importlib.import_module(module), name))
                    ours = {"project", "start_check"} & signature.parameters.keys()
                    fields = {key: value for key, value in kwargs.items() if key not in ours}
                    _validated(step_cls, {k: v for k, v in fields.items() if v is not UNSET})
                raise
            return function(*args, **kwargs)

        return call

    return decorate


def _run[O: BaseModel](
    step_cls: type[Step], output: type[O], project: ProjectSession | None, /, **fields: object
) -> O:
    """Validate the given fields into a step and run it from the notebook door.

    The step runs once through the library runner `_run_notebook_step`, with the bound
    project's fetch and its path check. A writing step commits with `HumanApproval` and no
    preview: an `operation` only with a project (unbound it stays the dry run it
    is today), a `files` step always, so unbound it raises `ProjectBindingError`.
    The output returned is the committed run's, so its ids are the ids the session keeps.

    Fields that do not validate as the step model raise a `SpecError` that lists every error
    with its path. An expression field over a limit of `spectrafit.model.ir.limits` raises
    its `ExpressionLimitError` instead, not wrapped.

    Args:
        step_cls (type[Step]): The step class.
        output (type[O]): Its output model.
        project (ProjectSession | None): The bound project; None is unbound.
        **fields (object): The field values; `UNSET` ones are left out.

    Returns:
        O: The step's output.
    """
    from spectrafit.project.operations import _run_notebook_step

    given = {name: value for name, value in fields.items() if value is not UNSET}
    step = _validated(step_cls, given)
    return _run_notebook_step(step, output, project=project)


def init_project(path: Path | str) -> ProjectRoot:
    """Make an existing folder a SpectraFit project: create its ``.spectrafit`` folder.

    The notebook door of `spectrafit.project.session.init_project`. A folder that
    is already a project keeps its state and only gets a missing part.

    Args:
        path (Path | str): The project folder; it must exist.

    Returns:
        ProjectRoot: The project, root resolved.
    """
    from pathlib import Path

    from spectrafit.project.session import init_project as initialise

    return initialise(Path(path))


def open_project(path: Path | str) -> ProjectSession:
    """Bind a project for notebook calls; pass the result as ``project=``.

    The notebook door of `spectrafit.project.session.open_project`, under
    `PathPolicy.LOCATE`: a path a step names is read as at the CLI, inside or outside the
    project. Binding writes nothing; a folder that is no project raises `ProjectBindingError`.

    Args:
        path (Path | str): The project folder.

    Returns:
        ProjectSession: The bound project.
    """
    from pathlib import Path

    from spectrafit.project.session import open_project as bind
    from spectrafit.steps.paths import PathPolicy

    return bind(Path(path), policy=PathPolicy.LOCATE)


def settings(
    project: ProjectSession | None = None, arguments: Mapping[str, SettingValue] | None = None
) -> SettingsReport:
    """Print-ready effective settings: each value with the level it came from.

    The notebook door of `spectrafit.project.settings.effective_settings`: the explicit
    ``arguments``, then the environment, the ``spectrafit.toml`` of the project, the user
    folder and the built-in default. ``sf config show`` and the MCP settings resource give the
    same value, source and state (in effect, no effect yet, fit step default). Reading writes
    nothing.

    Args:
        project (ProjectSession | None): The bound project whose ``spectrafit.toml`` is read.
        arguments (Mapping[str, SettingValue] | None): Explicit values by ``unit.name``.

    Returns:
        SettingsReport: One entry per setting; ``.lines()`` prints them.
    """
    from spectrafit.project.settings import effective_settings

    return effective_settings(
        project_root=None if project is None else project.project.root, arguments=arguments
    )


def step_function(kind: str) -> Callable[..., BaseModel]:
    """Return the facade function of a step registered at run time, e.g. by a plugin.

    The in-tree steps have generated functions; this serves a step this file does not list,
    untyped statically, typed by its model at run time. The name of a submodule is refused
    before the registry is read, so ``from spectrafit import errors`` imports no unit; the
    root module refuses a private name before it loads this module.

    Args:
        kind (str): The step kind.

    Returns:
        Callable[..., BaseModel]: Takes the step's fields as keyword arguments.

    Raises:
        AttributeError: The name is a submodule, or no registered step has this kind.
    """
    message = f"module 'spectrafit' has no attribute {kind!r}"
    if kind in _submodules():
        raise AttributeError(message)
    from spectrafit.steps import registered_steps

    for step_cls in registered_steps():
        if step_cls.kind == kind:
            return _bound(step_cls)
    raise AttributeError(message)


def _submodules() -> frozenset[str]:
    """Name the direct submodules of `spectrafit`, without importing any of them.

    Returns:
        frozenset[str]: Their names.
    """
    import pkgutil

    import spectrafit

    return frozenset(info.name for info in pkgutil.iter_modules(spectrafit.__path__))


def _bound(step_cls: type[Step]) -> Callable[..., BaseModel]:
    """Bind a step class into a facade function.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        Callable[..., BaseModel]: Takes the step's fields and ``project`` as keyword arguments.
    """

    def call(*, project: ProjectSession | None = None, **fields: object) -> BaseModel:
        return _run(step_cls, step_cls.output_model, project, **fields)

    call.__name__ = call.__qualname__ = step_cls.kind
    call.__doc__ = step_cls.summary
    return call
'''


_START_CHECK_TEXT: Final = (
    "        start_check (bool): Repeat the fit from 8 other start values and warn if one ends "
    "clearly\n            lower (``.start_check``); the result stays the same. False leaves it out."
)
"""The entry of the switch in the docstring of a facade function; the switch is no step field."""


def _function(step_cls: type[Step]) -> tuple[str, frozenset[tuple[str, str]]]:
    """Write the facade function of one step.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        tuple[str, frozenset[tuple[str, str]]]: The function's source and the imports its
            annotations need.
    """
    parameters = [_parameter(name, field) for name, field in step_cls.model_fields.items()]
    output = render_type(step_cls.output_model)
    signature = ", ".join(
        f"{p.name}: {p.annotation.text}" + ("" if p.default is None else f" = {p.default}")
        for p in parameters
    )
    arguments = "\n".join(
        f"        {p.name} ({p.annotation.text}): The step's field ``{p.name}``."
        for p in parameters
    )
    runtime = sorted({(step_cls.__module__, step_cls.__qualname__)} | output.imports)
    lazy = "\n".join(f"    from {module} import {name}" for module, name in runtime)
    calls = ", ".join(["project", *(f"{p.name}={p.name}" for p in parameters)])
    own = ["project: ProjectSession | None = None"]
    told = ["        project (ProjectSession | None): The bound project; None is unbound."]
    call = f"_run({step_cls.__qualname__}, {output.text}, {calls})"
    if step_cls.repeats_starts:
        own.append("start_check: bool = True")
        told.append(_START_CHECK_TEXT)
        lazy += "\n    from spectrafit.fitting.start_check import with_start_check"
        call = f"made = {call}\n    return with_start_check(made) if start_check else made"
    else:
        call = f"return {call}"
    signature = ", ".join([*filter(None, [signature]), *own])
    arguments = "\n".join([*filter(None, [arguments]), *told])
    body = textwrap.fill(
        f"{step_cls.summary} The step is `{step_cls.__module__}.{step_cls.__qualname__}`.",
        width=96,
        initial_indent="    ",
        subsequent_indent="    ",
        break_on_hyphens=False,
    )
    source = f'''

@_every_error({step_cls.__module__!r}, {step_cls.__qualname__!r})
def {step_cls.kind}(*, {signature}) -> {output.text}:
    """Run the {step_cls.unit} step ``{step_cls.kind}`` from the notebook door.

{body}

    Args:
{arguments}

    Returns:
        {output.text}: The step's output.
    """
{lazy}

    {call}
'''
    imports = _union([*(p.annotation.imports for p in parameters), output.imports])
    return source, imports


def _exported(steps: Sequence[type[Step]]) -> list[str]:
    """Name every facade function: one per step and the lifecycle functions, sorted.

    Args:
        steps (Sequence[type[Step]]): The steps.

    Returns:
        list[str]: The names.
    """
    return sorted([*(step_cls.kind for step_cls in steps), *_LIFECYCLE])


def render_facade(steps: Sequence[type[Step]]) -> str:
    """Write `spectrafit/_facade.py` for the given steps, before formatting.

    Args:
        steps (Sequence[type[Step]]): The steps, sorted by kind.

    Returns:
        str: The module source.
    """
    _checked_kinds(steps)
    functions = [_function(step_cls) for step_cls in steps]
    imports = sorted(_union(found for _, found in functions))
    always = [
        ("collections.abc", "Callable"),
        ("collections.abc", "Mapping"),
        ("pathlib", "Path"),
        ("pydantic", "BaseModel"),
        ("spectrafit.project.paths", "ProjectRoot"),
        ("spectrafit.project.session", "ProjectSession"),
        ("spectrafit.project.settings", "SettingValue"),
        ("spectrafit.project.settings", "SettingsReport"),
        ("spectrafit.steps", "Step"),
    ]
    typing_block = "".join(
        f"    from {module} import {name}\n"
        for module, name in sorted({*imports, *always})
        if module != "typing"
    )
    literal = any(module == "typing" for module, _ in imports)
    head = _FACADE_HEAD
    if literal:
        head = head.replace("TYPE_CHECKING, Final, cast", "TYPE_CHECKING, Final, Literal, cast")
    names = ", ".join(repr(name) for name in _exported(steps))
    return (
        head
        + (f"if TYPE_CHECKING:\n{typing_block}\n" if typing_block else "")
        + f"__all__ = [{names}]\n"
        + _FACADE_RUNTIME
        + "".join(source for source, _ in functions)
    )


def string_literal(text: str, indent: int) -> str:
    """Write a string literal that fits the line length, split into adjacent parts.

    Args:
        text (str): The string.
        indent (int): Columns before the literal.

    Returns:
        str: One literal, or a parenthesised run of literals that concatenate to ``text``.
    """
    width = 96 - indent
    if len(repr(text)) <= width:
        return repr(text)
    parts = textwrap.wrap(text, width=width - 4, drop_whitespace=False)
    pad = " " * (indent + 4)
    inner = "\n".join(f"{pad}{part!r}" for part in parts)
    return f"(\n{inner}\n{' ' * indent})"


def _option_source(option: OptionEntry) -> str:
    """Write one `OptionEntry` as source, without the fields that say nothing.

    Args:
        option (OptionEntry): The option.

    Returns:
        str: A constructor call with keyword arguments; a long default stands on several lines.
    """
    short = repr(option.model_copy(update={"default": ""}))
    short = short.replace(", names_signal=False", "").replace(", default=''", "")
    if not option.default:
        return short
    return f"{short[:-1]}, default={string_literal(option.default, 20)})"


def _entry_source(step_cls: type[Step]) -> str:
    """Write the `CommandEntry` of one step as source.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        str: A constructor call with keyword arguments.
    """
    entry = command_entry(step_cls)
    options = "".join(f"            {_option_source(option)},\n" for option in entry.options)
    extra = entry.requires_extra
    marked = "" if extra is None else f"        requires_extra={extra!r},\n"
    marked += "        repeats_starts=True,\n" if entry.repeats_starts else ""
    return (
        "    CommandEntry(\n"
        f"        unit={entry.unit!r},\n"
        f"        kind={entry.kind!r},\n"
        f"        command={entry.command!r},\n"
        f"        summary={string_literal(entry.summary, 16)},\n"
        f"        module={entry.module!r},\n"
        f"        class_name={entry.class_name!r},\n"
        f"        options=(\n{options}        ),\n"
        f"        view_only={entry.view_only!r},\n"
        f"{marked}"
        "    )"
    )


_ROOT_HEAD: Final = '''\
"""SpectraFit 2: spectrum fitting on spectrafit-core.

From a data file to a project with a report and its plot: `init_project`, `open_project`, `read`,
`fit`, `commit`, `write_report`, in this order.

`import spectrafit as sf` is the notebook door: ``sf.<kind>(...)`` runs a registered step with
``door="notebook"``, one typed function per step, defined in `spectrafit._facade` and loaded on
first use, so `import spectrafit` imports only `logging` for the package's NullHandler: a program
sees the log records of the library once it sets up `logging`. A step registered at run time (a
plugin) is found by name the same way.
Generated by `tools/gen_doors.py` from `registered_steps()`; never edit by hand, run
`uv run poe facade`.
"""

from __future__ import annotations

import importlib as _importlib
import logging as _logging
from importlib.metadata import version as _version
from typing import TYPE_CHECKING

_logging.getLogger("spectrafit").addHandler(_logging.NullHandler())

'''

_ROOT_TAIL: Final = '''

__version__: str = _version("SpectraFit")

del annotations, TYPE_CHECKING  # they serve this file only; `sf.` lists what a user can call


def __dir__() -> list[str]:
    """List the facade functions with the module's own names, for completion and `dir`.

    Returns:
        list[str]: Every name of `__all__` and every global of this module, sorted.
    """
    return sorted({*__all__, *globals()})


def __getattr__(name: str) -> Callable[..., BaseModel]:
    """Load the facade function of a step on first use.

    Args:
        name (str): The attribute, a step kind.

    Returns:
        Callable[..., BaseModel]: The step's facade function.

    Raises:
        AttributeError: The name is private, so nothing is imported for a probe such as
            ``hasattr(sf, "__wrapped__")``; other names that are no step raise it from
            `spectrafit._facade.step_function`.
    """
    if name.startswith("_"):
        message = f"module 'spectrafit' has no attribute {name!r}"
        raise AttributeError(message)
    facade = _importlib.import_module("spectrafit._facade")
    if name in __all__:
        return getattr(facade, name)
    return facade.step_function(name)
'''


def render_root(steps: Sequence[type[Step]]) -> str:
    """Write `spectrafit/__init__.py` for the given steps, before formatting.

    Args:
        steps (Sequence[type[Step]]): The steps, sorted by kind.

    Returns:
        str: The module source.
    """
    _checked_kinds(steps)
    exported = _exported(steps)
    exports = "".join(f"    from spectrafit._facade import {name} as {name}\n" for name in exported)
    names = ", ".join(repr(name) for name in ("__version__", *exported))
    return (
        _ROOT_HEAD
        + "if TYPE_CHECKING:\n"
        + "    from collections.abc import Callable\n\n"
        + "    from pydantic import BaseModel\n\n"
        + exports
        + f"\n__all__ = [{names}]\n"
        + _ROOT_TAIL
    )


def render_manifest(steps: Iterable[type[Step]]) -> str:
    """Write `spectrafit/cli/_manifest.py` for the given steps, before formatting.

    Args:
        steps (Iterable[type[Step]]): The steps, sorted by kind.

    Returns:
        str: The module source.
    """
    entries = ",\n".join(_entry_source(step_cls) for step_cls in steps)
    return (
        '"""The command table of the `sf` CLI: one entry per registered step.\n\n'
        "Generated by `tools/gen_doors.py` from `registered_steps()`; never edit by hand, run\n"
        "`uv run poe cli-manifest`. Reading it imports no unit module.\n"
        '"""\n\n'
        "from typing import Final\n\n"
        "from spectrafit.cli._commands import CommandEntry, OptionEntry\n\n"
        f"MANIFEST: Final[tuple[CommandEntry, ...]] = (\n{entries},\n)\n"
        '"""Every in-tree step command, sorted by kind."""\n'
    )


def prep_steps() -> tuple[type[Step], ...]:
    """Find every PrepStep the modules of `spectrafit.prep` define.

    The registry is not enough: a contract slot (ChirpCorrect, SubtractBackground) is a member of
    the union and is not registered, so that no door offers a tool that always fails.

    Returns:
        tuple[type[Step], ...]: The classes with ``unit = "prepare"`` and the discriminator
            field ``step``, sorted by kind.
    """
    found: set[type[Step]] = set()
    for info in pkgutil.iter_modules(spectrafit.prep.__path__, "spectrafit.prep."):
        for member in vars(importlib.import_module(info.name)).values():
            if (
                isinstance(member, type)
                and issubclass(member, Step)
                and getattr(member, "unit", None) == "prepare"
                and "step" in member.model_fields
            ):
                found.add(member)
    return tuple(sorted(found, key=lambda step_cls: step_cls.kind))


def _is_step_import(node: ast.stmt) -> bool:
    """Tell whether a statement of the union module imports from a module of the prepare unit.

    Args:
        node (ast.stmt): A top-level statement.

    Returns:
        bool: True for ``from spectrafit.prep.<module> import ...``.
    """
    return isinstance(node, ast.ImportFrom) and (node.module or "").startswith("spectrafit.prep.")


def render_union(steps: Iterable[type[Step]], current: str) -> str:
    """Write the step imports and the union members into the source of the union module.

    Args:
        steps (Iterable[type[Step]]): The members, in the order they are written.
        current (str): The module as it stands; every other statement is kept as it is.

    Returns:
        str: The module source, before formatting.

    A step module that is renamed or deleted leaves an import that fails before the generator
    runs: that one line of the union module is then taken out by hand.

    Raises:
        GenerationError: Two members have one class name, or ``current`` has no step import or
            no type alias `UNION_NAME` to write to.
    """
    members = tuple(steps)
    modules = {step_cls.__name__: step_cls.__module__ for step_cls in members}
    if len(modules) != len(members):
        message = f"two members of {UNION_NAME} have the same class name"
        raise GenerationError(message)
    body = ast.parse(current).body
    imports = [node for node in body if _is_step_import(node)]
    aliases = [
        node for node in body if isinstance(node, ast.TypeAlias) and node.name.id == UNION_NAME
    ]
    if not imports or not aliases:
        message = f"the union module has no step import or no type alias {UNION_NAME}"
        raise GenerationError(message)
    lines = current.splitlines(keepends=True)
    text = {
        aliases[0].lineno: f"type {UNION_NAME} = Annotated[\n    "
        + "\n    | ".join(modules)
        + ',\n    Field(discriminator="step"),\n]\n',
        imports[0].lineno: "".join(
            f"from {module} import {name}\n" for name, module in modules.items()
        ),
    }
    replaced = {
        number
        for node in (*imports, aliases[0])
        for number in range(node.lineno, (node.end_lineno or node.lineno) + 1)
    }
    return "".join(
        text.get(number, "") + ("" if number in replaced else line)
        for number, line in enumerate(lines, 1)
    )


def render_chapter(steps: Iterable[type[Step]], current: str) -> str:
    """Write the command list of the prepare chapter: one line per registered command, sorted.

    Args:
        steps (Iterable[type[Step]]): The registered steps; those of other units are left out.
        current (str): The chapter as it stands. Its lines are kept, but for a command that is
            gone; all other text is kept as it is.

    Returns:
        str: The chapter; a new command gets the first clause of its step's summary.

    Raises:
        GenerationError: ``current`` lists no command, so there is no place for the lines.
    """
    lines = current.splitlines(keepends=True)
    listed = {
        match[1]: number
        for number, line in enumerate(lines)
        if (match := re.match(r"- `sf prepare ([a-z0-9-]+)`", line))
    }
    if not listed:
        message = "the prepare chapter of the manual lists no command"
        raise GenerationError(message)
    written = {
        command_entry(step_cls).command: _command_line(step_cls)
        for step_cls in steps
        if step_cls.unit == "prepare"
    }
    written |= {name: lines[number] for name, number in listed.items() if name in written}
    first, numbers = min(listed.values()), set(listed.values())
    kept = [line for number, line in enumerate(lines) if number not in numbers]
    return "".join([*kept[:first], *(written[name] for name in sorted(written)), *kept[first:]])


def _command_line(step_cls: type[Step]) -> str:
    """Write the manual's line of one command from the first clause of the step's summary.

    Args:
        step_cls (type[Step]): The step.

    Returns:
        str: ``- `sf prepare smooth`: smooth a stored signal.`` and a line end.
    """
    clause = re.split(r"[:;(]|, |\. ", step_cls.summary)[0].strip().rstrip(".")
    command = command_entry(step_cls).command
    return f"- `sf prepare {command}`: {clause[:1].lower()}{clause[1:]}.\n"


def formatted(source: str, path: Path) -> str:
    """Format source with the locked ruff, as `poe lint` expects it.

    Args:
        source (str): The source.
        path (Path): The file it goes to; ruff reads its settings for that path.

    Returns:
        str: The formatted source.

    A refusal of ruff raises `GenerationError` from `_ruff`.
    """
    sorted_source = _ruff(["check", "--select", "I", "--fix", "--quiet"], source, path)
    return _ruff(["format"], sorted_source, path)


def _ruff(command: Sequence[str], source: str, path: Path) -> str:
    """Run one ruff command on source text and return the text it writes.

    Args:
        command (Sequence[str]): The ruff subcommand and its options.
        source (str): The source.
        path (Path): The file it goes to; ruff reads its settings for that path.

    Returns:
        str: The source ruff returns.

    Raises:
        GenerationError: ruff fails.
    """
    done = subprocess.run(  # noqa: S603  fixed argv, the interpreter's own ruff
        [sys.executable, "-m", "ruff", *command, "--stdin-filename", str(path), "-"],
        input=source,
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    if done.returncode != 0:
        message = f"ruff cannot process the generated {path.name}: {done.stderr.strip()}"
        raise GenerationError(message)
    return done.stdout


def generated(target: Target, steps: Sequence[type[Step]]) -> tuple[tuple[Path, str], ...]:
    """Return the path and formatted text of each file of one target.

    Args:
        target (Target): ``cli`` for the manifest; ``facade`` for the facade and the root
            module that exports it; ``prep`` for the closed union of the PrepSteps; ``manual``
            for the command list of the prepare chapter.
        steps (Sequence[type[Step]]): The steps of the two doors; the union reads `prep_steps`.

    Returns:
        tuple[tuple[Path, str], ...]: Where each file goes and what it holds.
    """
    match target:
        case "cli":
            return ((MANIFEST_PATH, formatted(render_manifest(steps), MANIFEST_PATH)),)
        case "facade":
            return (
                (FACADE_PATH, formatted(render_facade(steps), FACADE_PATH)),
                (ROOT_PATH, formatted(render_root(steps), ROOT_PATH)),
            )
        case "prep":
            union = render_union(prep_steps(), UNION_PATH.read_text(encoding="utf-8"))
            return ((UNION_PATH, formatted(union, UNION_PATH)),)
        case "manual":
            chapter = render_chapter(steps, CHAPTER_PATH.read_text(encoding="utf-8"))
            return ((CHAPTER_PATH, chapter),)
        case _:
            typing.assert_never(target)


class Mode(enum.Enum):
    """What `main` does with the generated text."""

    WRITE = "write"
    CHECK = "check"


def run(targets: Sequence[Target], mode: Mode, steps: Sequence[type[Step]]) -> list[str]:
    """Write or check the generated files.

    Args:
        targets (Sequence[Target]): The files to handle.
        mode (Mode): `WRITE` writes them, `CHECK` compares them.
        steps (Sequence[type[Step]]): The steps.

    Returns:
        list[str]: One line per stale file in `CHECK` mode; empty after a write.
    """
    stale: list[str] = []
    for target in targets:
        for path, text in generated(target, steps):
            current = path.read_text(encoding="utf-8") if path.exists() else None
            if mode is Mode.WRITE:
                if current != text:
                    path.write_text(text, encoding="utf-8")
            elif current != text:
                stale.append(f"{path.relative_to(REPO)} is stale; run `uv run {_task(target)}`")
    return stale


def _task(target: Target) -> str:
    """Name the command that regenerates a target.

    Args:
        target (Target): The target.

    Returns:
        str: What follows ``uv run``.
    """
    match target:
        case "cli":
            return "poe cli-manifest"
        case "facade":
            return "poe facade"
        case "prep":
            return "python -m tools.gen_doors --target prep"
        case "manual":
            return "python -m tools.gen_doors --target manual"
        case _:
            typing.assert_never(target)


def main(argv: Sequence[str]) -> int:
    """Regenerate or check the door caches from the command line.

    Args:
        argv (Sequence[str]): Command-line arguments.

    Returns:
        int: 1 if ``--check`` finds a stale file or a step cannot be generated, else 0. A
            usage error exits with 2 through argparse.
    """
    parser = argparse.ArgumentParser(prog="gen_doors", description=__doc__)
    parser.add_argument("--target", choices=tuple(_TARGETS), default="all")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(argv)
    targets = _TARGETS[options.target]
    try:
        stale = run(targets, Mode.CHECK if options.check else Mode.WRITE, registered_steps())
    except GenerationError as error:
        print(f"gen_doors: {error}", file=sys.stderr)
        return 1
    for line in stale:
        print(line, file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
