"""Typed steps: one Pydantic model per step, discovered by the doors.

A new step is one module in the package of its activity unit with one
`@register_step` class that names the unit; every door (MCP, CLI and notebook) generates its entry
point from the model. This package holds only the base class and the registry, no steps.
"""

import importlib
import importlib.util
import json
import pkgutil
import typing
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    StringConstraints,
    TypeAdapter,
    field_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

from spectrafit.errors import SpectraFitError
from spectrafit.steps.extras import Extra

type Unit = Literal["read", "prepare", "model", "fit", "assess", "show", "report", "project"]
"""One of the eight activity units."""

UNITS: Final[tuple[Unit, ...]] = (
    "read",
    "prepare",
    "model",
    "fit",
    "assess",
    "show",
    "report",
    "project",
)
"""The activity units in their fixed order."""

UNIT_PACKAGE: Final[Mapping[Unit, str]] = MappingProxyType(
    {
        "read": "reading",
        "prepare": "prep",
        "model": "model",
        "fit": "fitting",
        "assess": "assess",
        "show": "show",
        "report": "report",
        "project": "project",
    }
)
"""Subpackage of `spectrafit` that holds each unit; prepare lives in `spectrafit.prep`."""

UNIT_PREFIX: Final[Mapping[Unit, str]] = MappingProxyType(
    {unit: "prep" if unit == "prepare" else unit for unit in UNITS}
)
"""Tool prefix of each unit: its name, except that prepare is the `prep_*` group; the
read and fit units live in `spectrafit.reading` and `spectrafit.fitting` and keep their prefix."""

_REGISTRY: dict[str, type["Step"]] = {}

STEP_NAME_PATTERN: Final = r"^[a-z](?:_?[a-z0-9])*$"
"""The pattern of `StepName`, for checks outside Pydantic."""

type StepName = Annotated[str, StringConstraints(pattern=STEP_NAME_PATTERN, max_length=64)]
"""A step's name in a recipe: lower snake case, no leading, trailing or double underscore.

The pattern forbids ``__``, so a factor ``<name>__<parameter>`` splits unambiguously.
Every registered kind matches it, so a kind is always a valid name.
"""


type Door = Literal["library", "cli", "notebook", "mcp"]
"""The door that started a step: metadata the door injects into `Step.run`, never a step field.

`library` is a direct call of a unit function, `cli` the `sf` command line, `mcp` the MCP
server and `notebook` any call through the `spectrafit` facade, whatever the frontend. A door
passes it like it passes `fetch`; no client can set it, so it is not in `plan_hash` and never
part of a stored document or a verification plan.
"""

type Intent = Literal["fit_input", "seed_only"]
"""What a prepared signal may be used for: `fit_input` signals can be fitted;
`seed_only` ones (and everything derived from them) can only seed start values, never be fitted."""

type Effect = Literal["view", "operation", "files"]
"""What a step's commit does: `view` has no commit, `operation` appends one
Operation, `files` writes the files its `run` plans into the bound project, then one Operation."""

type Blob = Literal["add", "remove", "restore"]
"""What an `operation` commit also does to raw files: `add` writes the bytes of a proposal inside
`.spectrafit/` before the Operation, `remove` deletes one after it, `restore` writes a
kept working copy back to ``datasets/`` and ``claims/``."""

type FetchDocument = Callable[[str], BaseModel]
"""Read the verified document stored under a content id.

The door passes one to `Step.run` explicitly, like the approval gate and the operation log;
a step never finds a store on its own. The project unit makes one over its object store.
"""


_PARAMETERS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])

ABSENT_MEANS: Final = "absent-means"
"""Key of a field's ``json_schema_extra``: the value a record without the field stands for.

A plain optional field that a step gains names its default there, so that a later version with
another default refuses the records made before the field instead of reading them as something else:
``edge: Edge = Field(default="keep", json_schema_extra={ABSENT_MEANS: "keep"})``.
"""


def absence_means(info: FieldInfo, value: object) -> bool | None:
    """Tell whether a field says that its absence from a record means a value.

    Args:
        info (FieldInfo): The field.
        value (object): The value, as the field holds it.

    Returns:
        bool | None: True or False for a field that says what its absence means, by
            `ABSENT_MEANS` or by an ``exclude_if`` that keeps some values out of the record; None
            for a field that says nothing.
    """
    said: list[bool] = []
    if info.exclude_if is not None:
        said.append(info.exclude_if(value))
    if isinstance(info.json_schema_extra, dict) and ABSENT_MEANS in info.json_schema_extra:
        said.append(to_jsonable_python(value) == info.json_schema_extra[ABSENT_MEANS])
    return all(said) if said else None


def _only_defaults_unsaid(value: object) -> bool:
    """Tell whether every field a record left out holds what its absence means, at any depth.

    Args:
        value (object): A validated model, or a value of one of its fields.

    Returns:
        bool: False if a field that was not given holds something else than its default, or a
            default that is not what the field says its absence means.
    """
    if isinstance(value, BaseModel):
        return all(
            _only_defaults_unsaid(getattr(value, name))
            if name in value.model_fields_set
            else _is_plain_default(info, getattr(value, name), vars(value))
            for name, info in type(value).model_fields.items()
        )
    if isinstance(value, tuple | list):
        return all(_only_defaults_unsaid(item) for item in value)
    if isinstance(value, Mapping):
        return all(_only_defaults_unsaid(item) for item in value.values())
    return True


def _is_plain_default(info: FieldInfo, value: object, fields: dict[str, object]) -> bool:
    if absence_means(info, value) is False:
        return False
    default = info.get_default(call_default_factory=True, validated_data=fields)
    return bool(to_jsonable_python(value) == to_jsonable_python(default))


def _same_json(one: JsonValue, other: JsonValue) -> bool:
    """Tell whether two JSON values are written alike in canonical JSON.

    Args:
        one (JsonValue): A value.
        other (JsonValue): Another one.

    Returns:
        bool: True for equal values; ``1`` equals ``1.0`` but not ``true``.
    """
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(_same_json(one[k], other[k]) for k in one)
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_same_json, one, other))
    return isinstance(one, bool) == isinstance(other, bool) and one == other


class Step(BaseModel):
    """Base class of every step.

    A step's module lives in the package of its unit, `spectrafit.<UNIT_PACKAGE[unit]>`.

    Attributes:
        unit (ClassVar[Unit]): The activity unit the step belongs to; it sets the tool prefix.
        kind (ClassVar[str]): Stable snake_case identifier, used in tool names and hashes.
        summary (ClassVar[str]): One English sentence used as the tool description.
        output_model (ClassVar[type[BaseModel]]): Type returned by `run`.
        effect (ClassVar[Effect]): What a commit does; `operation` by default. A `files` step's
            `run` returns `FileContents`, the files its commit writes.
        view_only (ClassVar[bool]): Derived, ``effect == "view"``: its view tool is generated,
            its commit tool is not, and `commit_step` refuses it. A subclass sets `effect`.
        blob (ClassVar[Blob | None]): What its `operation` commit also does to raw files of the
            project; None by default.
        committable (ClassVar[bool]): False for a step that no door commits (the promote
            record): `commit_step` refuses it at every door and with every approval.
        requires_extra (ClassVar[Extra | None]): The optional extra the step needs, or None.
            The MCP door hides the step's tools while the extra is missing.
        long_running (ClassVar[bool]): False by default. True for a step whose view may take longer
            than an agent waits: the MCP door then has ``<prefix>_<kind>_start`` in place of the
            blocking view tool. The view runs in a process of its own, which finds
            the step by its `kind`, and its output must read back from its JSON.
        repeats_starts (ClassVar[bool]): False by default. True for a step that fits one signal and
            returns its `FitResult`: every door then repeats the fit it shows from other start
            values, unless it is told not to. The switch belongs to the door and the call; it is no
            field, so it is in no record, no recipe and no `plan_hash`.
        intent (ClassVar[Intent]): `fit_input` by default. A prepare step that sets `seed_only`
            makes signals that `Fit` refuses, and so does every step applied after it. A class
            attribute, not a field, so it is no part of `plan_hash`.
        _read_as (str | None): What `as_recorded` tied the step to; None for a step that records
            every parameter.

    A step read from a record may have optional fields the record does not know. `as_recorded`
    makes it remember that, so `recorded_parameters`, and with it `plan_hash`, stay those of the
    record; the step itself holds the defaults.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    unit: ClassVar[Unit]
    kind: ClassVar[str]
    summary: ClassVar[str]
    output_model: ClassVar[type[BaseModel]]
    effect: ClassVar[Effect] = "operation"
    view_only: ClassVar[bool] = False
    blob: ClassVar[Blob | None] = None
    committable: ClassVar[bool] = True
    requires_extra: ClassVar[Extra | None] = None
    long_running: ClassVar[bool] = False
    repeats_starts: ClassVar[bool] = False
    intent: ClassVar[Intent] = "fit_input"

    _read_as: str | None = PrivateAttr(default=None)

    def repeated[O: BaseModel](self, output: O) -> O:
        """Repeat the fit of a step that ``repeats_starts`` from other start values.

        Args:
            output (O): The step's output.

        Returns:
            O: The output with the outcome beside it; here, unchanged. A step that sets
                ``repeats_starts`` overrides this.
        """
        return output

    @classmethod
    @override
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        """Derive `view_only` from `effect`; a subclass that sets `view_only` itself is refused.

        Args:
            **kwargs (object): Class keywords; a step takes none.

        Raises:
            TypeError: The subclass sets `view_only` instead of `effect`.
        """
        if "view_only" in vars(cls):
            message = f"{cls.__qualname__} sets view_only; set effect = 'view' instead"
            raise TypeError(message)
        cls.view_only = cls.effect == "view"
        if kwargs:
            message = f"{cls.__qualname__} takes no class keywords"
            raise TypeError(message)

    def as_recorded(self, parameters: JsonValue) -> Self | None:
        """Tie this step, just read from a record, to exactly what the record says.

        Call it on the step `model_validate` gave for the record, before anything else reads it.

        Args:
            parameters (JsonValue): The recorded parameters, a JSON object, under the names of
                today.

        Returns:
            Self | None: This step, if it holds the recorded values and beyond them only defaults
                of optional fields the record does not know; None if it is another step: a value
                reads as another one, or a field says by `ABSENT_MEANS` or ``exclude_if`` that
                its absence means something else than its default.
        """
        written, given = self._written(), self._given()
        if _same_json(written, parameters):
            return self
        if not _same_json(given, parameters) or not _only_defaults_unsaid(self):
            return None
        self._read_as = json.dumps((written, given))
        return self

    def _written(self) -> dict[str, JsonValue]:
        return _PARAMETERS.validate_python(self.model_dump(mode="json"))

    def _given(self) -> dict[str, JsonValue]:
        return _PARAMETERS.validate_python(self.model_dump(mode="json", exclude_unset=True))

    def recorded_parameters(self) -> dict[str, JsonValue]:
        """Give the parameters a record of this step holds, the ones its plan hash covers.

        Returns:
            dict[str, JsonValue]: Every parameter with its default; for a step `as_recorded` tied
                to a record, the parameters of that record. A copy that was given a value is a new
                step and records every parameter.
        """
        written = self._written()
        if self._read_as is None:
            return written
        given = self._given()
        return given if json.dumps((written, given)) == self._read_as else written

    def stored_form(self) -> "Step":
        """Give the step the Operation and the plan hash record; the step itself by default.

        A step whose input holds bytes that must never enter a record (a proposal's code)
        returns a step without them.

        Returns:
            'Step': The step to record.
        """
        return self

    def check_written(self, paths: tuple[Path, ...]) -> None:
        """Check the files a `files` commit has just written; accept them by default.

        The commit calls it after the planned bytes are on disk and before it appends the
        Operation, never on a dry run. A step whose files must pass a check that
        needs them on disk (the verification file runs in a fresh process) overrides it
        and raises; the commit then removes every file and folder it created and appends no
        Operation.

        Args:
            paths (tuple[Path, ...]): The written files, absolute, in write order.
        """

    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        """Run the step on its own inputs without side effects.

        Args:
            fetch (FetchDocument | None): Reads the stored documents the parameters name by
                content id; None when the door has no project open. Steps without such
                parameters ignore it.
            door (Door): The door that started the step; steps whose output does not record
                it ignore it.

        Returns:
            BaseModel: An instance of `output_model`.

        Raises:
            NotImplementedError: The subclass does not override `run`.
        """
        raise NotImplementedError


def register_step[S: Step](step_cls: type[S]) -> type[S]:
    """Add a step class to the registry.

    Args:
        step_cls (type[S]): The step class; its `kind` must be unused.

    Returns:
        type[S]: The same class, so this works as a decorator.

    Raises:
        ValueError: Another step already uses the `kind`.
    """
    if step_cls.kind in _REGISTRY:
        msg = f"step kind {step_cls.kind!r} is already registered"
        raise ValueError(msg)
    _REGISTRY[step_cls.kind] = step_cls
    return step_cls


def registered_steps() -> tuple[type[Step], ...]:
    """Import the modules below each existing unit package and list the registered steps.

    A module whose name starts with an underscore holds no step and is not imported: some of
    them need the package of an extra as soon as they are loaded.

    Returns:
        tuple[type[Step], ...]: Step classes sorted by `kind`.
    """
    # Plugin discovery: the unit packages are imported by name at run time. import-linter
    # builds its graph from import statements, so it does not see these imports, by design;
    # the module cache imports each module once.
    for unit in UNITS:
        package = f"spectrafit.{UNIT_PACKAGE[unit]}"
        spec = importlib.util.find_spec(package)
        if spec is None or spec.submodule_search_locations is None:
            continue
        for module in pkgutil.walk_packages(spec.submodule_search_locations, f"{package}."):
            if "._" not in module.name:
                importlib.import_module(module.name)
    return tuple(_REGISTRY[kind] for kind in sorted(_REGISTRY))


def intent_of_kind(kind: str) -> Intent:
    """Give the intent of the registered step of a kind.

    Args:
        kind (str): A step kind, as stored in an `OperationRef`.

    Returns:
        Intent: The step's `intent`; `fit_input` for a kind no step registers (an operation
            recorded by a step that has since been removed cannot be classed, so it is not
            refused).
    """
    for step_cls in registered_steps():
        if step_cls.kind == kind:
            return step_cls.intent
    return "fit_input"


class TextView(BaseModel):
    """A step output that is one text a user reads or saves as it is, such as a recipe view.

    The CLI prints `text` itself where it prints a porcelain line for any other output;
    ``--json`` still prints the whole model. Used as the `output_model` itself, never
    subclassed.

    Attributes:
        text (str): The text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str


VERDICT_CODES: Final[tuple[int, ...]] = (0, *range(2, 12))
"""The codes a verdict may carry: 0, and 2 to 11, the verification codes."""


class VerdictView(BaseModel):
    """A step output that is a verdict: a text and the exit code it ends the CLI with.

    `sf verify` passes the verification codes through unchanged: they are values
    the library returns, not errors, so the CLI prints `text` (or ``--json`` the whole model)
    and then exits with `exit_code`, with no verify logic of its own. Used as the
    `output_model` itself, never subclassed.

    Attributes:
        exit_code (int): 0, or one of the verification codes 2 to 11.
        text (str): One line per checked item and a closing summary line, each passed through
            `terminal_line`, because the doors print it as it is.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    exit_code: int
    text: str = Field(min_length=1)

    @field_validator("exit_code")
    @classmethod
    def _verdict_code(cls, code: int) -> int:
        """Refuse 1, which is the aborted prompt of the CLI and no verdict.

        Args:
            code (int): The code as given.

        Returns:
            int: The same code.

        Raises:
            ValueError: If the code is not in `VERDICT_CODES`.
        """
        if code not in VERDICT_CODES:
            message = f"a verdict exits 0 or 2 to 11, not {code}"
            raise ValueError(message)
        return code


class StepOutputError(SpectraFitError, TypeError):
    """A step returned, or was asked for, another type than its `output_model`."""


def run_step[O: BaseModel](
    step: Step, output: type[O], fetch: FetchDocument | None, *, door: Door = "library"
) -> O:
    """Run a step and return its output as the type the caller names, checked, never cast.

    The one handler every door calls: the generated notebook function and the MCP tool
    name the step's `output_model` as ``output``, so the static type of the result is exact.

    Args:
        step (Step): The step.
        output (type[O]): The step class's `output_model`; any other type is refused.
        fetch (FetchDocument | None): Reads the documents the step names by content id.
        door (Door): The door that called; passed on to `Step.run` unchanged.

    Returns:
        O: The step's output.

    Raises:
        StepOutputError: If ``output`` is not the step's `output_model`, or the step returned
            something else. An instance of the generic origin of ``output`` (Pydantic builds
            ``G(...)`` as ``G`` even where the static type is ``G[R]``) is revalidated as
            ``output``, so the caller gets exactly ``O``.
    """
    expected = type(step).output_model
    if output is not expected:
        message = f"{step.kind} outputs {expected.__name__}, not {output.__name__}"
        raise StepOutputError(message, "pass the step class's output_model")
    made = step.run(fetch, door=door)
    if isinstance(made, output):
        return made
    origin = output.__pydantic_generic_metadata__["origin"]
    if origin is None or not isinstance(made, origin):
        message = f"{step.kind} returned {type(made).__name__}, not {output.__name__}"
        raise StepOutputError(message, "make run return an instance of output_model")
    return output.model_validate(made)


def output_annotation_problem(step_cls: type[Step]) -> str | None:
    """Say why a step class's `run` is not annotated with its `output_model`, if it is not.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        str | None: The problem in words, or None if ``run`` returns exactly `output_model`.
    """
    hints = typing.get_type_hints(step_cls.run)
    returned = hints.get("return")
    if returned is not step_cls.output_model:
        model = step_cls.output_model.__name__
        return f"the run of {step_cls.kind} returns {returned!r}, its output_model is {model}"
    return None
