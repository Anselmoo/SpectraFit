"""Class shape of every class in `spectrafit`: depth, bases, state and ports.

Rules, each a pure function from a class to findings so that the real tree and the planted
violations below run the same code:

- depth: a class sits at most one level below the nearest allowed root (`BaseModel`,
  `Document`, `SpectraFitError`, `Step`); a pydantic parametrisation such as
  `PeakParams[ParamRef]` is made at run time, not declared, so it counts at the level of its
  generic origin;
- bases: no multiple inheritance and no mixin, except a built-in exception next to a
  `SpectraFitError` subclass and `Enum`/`StrEnum` as sole base of an enumeration;
- root: a class that is not under a root, a protocol or an enumeration inherits from nothing;
- state: a class that is not a model, exception, protocol or enumeration and holds instance
  state is on the named-state list;
- protocol: a `typing.Protocol` exists only in `ALLOWED_PROTOCOLS`, or in `spectrafit.sdk`.

The exception table only shrinks: an entry that no longer violates fails.
"""

import ast
import importlib
import inspect
import pkgutil
import textwrap
from enum import Enum, IntEnum, StrEnum
from typing import Final, Literal, Protocol, get_args
from typing import is_protocol as typing_is_protocol

import pytest
from pydantic import BaseModel, ConfigDict
from tests.model_results import every_kind

import spectrafit
from spectrafit.errors import SpectraFitError
from spectrafit.model.components import (
    ComponentModel,
    FittedParameter,
    PeakParams,
    component_parameters,
    qualified,
)
from spectrafit.schema.document import Document
from spectrafit.steps import Step

type Rule = Literal["depth", "bases", "root", "state", "protocol", "writes"]

ROOTS: Final[tuple[type, ...]] = (BaseModel, Document, SpectraFitError, Step)
"""Allowed inheritance roots."""

NAMED_STATE: Final[frozenset[str]] = frozenset(
    {
        "spectrafit.project.store.ObjectStore",
        "spectrafit.project.operation_log.OperationLog",
        "spectrafit.project.session.ProjectSession",
        "spectrafit.project.ledger.RunLedger",
        "spectrafit.mcp._runs.RunTable",
        "spectrafit.mcp._runs._Run",
        "spectrafit.project.approval.ApprovalGate",
        "spectrafit.schema.document.Registry",
        "spectrafit.project.saved_actions.ActionStore",
        "spectrafit.project.refs.RefStore",
        "spectrafit.mcp._bounds.ResultCache",
        "spectrafit.mcp._adapter._Bounds",
        "spectrafit.fitting.joint._JointEngine",
        "spectrafit.notebook._cells.CellRuns",
    }
)
"""Classes allowed to hold state; a class
that writes files must be here.
The step registry is the module-level `spectrafit.steps._REGISTRY`, not a class, so it has no
entry here."""

WRITER_EXCEPTIONS: Final[frozenset[str]] = frozenset(
    {
        "spectrafit.project.paths.ProjectRoot",
        "spectrafit.project.annotations.AnnotationLog",
    }
)
"""Classes that write files but are not on the named-state list; shrink-only by review."""

FILE_WRITES: Final[frozenset[str]] = frozenset(
    {
        "write_new_file",
        "write_bytes",
        "write_text",
        "mkdir",
        "mkstemp",
        "copyfile",
        "os.open",
        "os.link",
        "os.replace",
        "os.rename",
    }
)
"""Calls that create or change a file; a class whose source calls one writes files."""

ALLOWED_PROTOCOLS: Final[frozenset[str]] = frozenset(
    {
        "spectrafit.fitting.engine.Engine",
        "spectrafit.fitting.engine.ImageSolver",
        "spectrafit.fitting.values.HasValues",
        "spectrafit.synthetic.gate.IntervalEstimateLike",
        "spectrafit.synthetic.gate.ParameterIntervalLike",
    }
)
"""Protocols that may exist. `Engine` is the port of the fits.
`ImageSolver` is the same port for
images: `CoreEngine` and the scipy oracle `ScipyEngine` of `tests/oracle` implement both, and
`tests/test_prep_2d_image.py` compares their image fits. `HasValues` is not a port:
it is a typing-only structural protocol that lets `values_of` infer the view type from the
component. It is an exception to the rule that otherwise allows a
protocol only as a port with two implementations or as a plugin contract in
`SDK_PACKAGE`. A protocol below `SDK_PACKAGE` is accepted without an entry.
`IntervalEstimateLike` and `ParameterIntervalLike` are the coverage gate's port:
two implementations, the gate's own interval models and the assess unit's interval estimate,
which satisfies the port by its field names alone."""

SDK_PACKAGE: Final = "spectrafit.sdk"

DEPTH_EXCEPTIONS: Final[dict[str, str]] = {}
"""class -> reason. The ratchet: entries only leave this table (tiers.py is flat)."""

FRAMEWORK_BASES: Final[dict[str, str]] = {
    "spectrafit.mcp._adapter._Bounds": "fastmcp.server.middleware.middleware.Middleware",
    "spectrafit.mcp._adapter._SpecErrors": "fastmcp.server.middleware.middleware.Middleware",
}
"""class -> its one base outside the roots. `Middleware` is no root: another class under
it, or another base of these two, is a finding."""


class Finding(BaseModel):
    """One violated shape rule.

    Attributes:
        rule (Rule): The violated rule.
        name (str): Qualified class name.
        detail (str): What is wrong.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: Rule
    name: str
    detail: str


def qualified_name(cls: type) -> str:
    """Name a class by module and qualified name.

    Args:
        cls (type): The class.

    Returns:
        str: ``module.QualName``.
    """
    return f"{cls.__module__}.{cls.__qualname__}"


def is_protocol(cls: type) -> bool:
    """Tell whether a class is a `typing.Protocol`.

    Args:
        cls (type): The class.

    Returns:
        bool: True for protocol classes; the wrapper keeps type checkers from narrowing `cls`.
    """
    return typing_is_protocol(cls)


def is_exception(cls: type) -> bool:
    """Tell whether a class is an exception.

    Args:
        cls (type): The class.

    Returns:
        bool: True for subclasses of `BaseException`.
    """
    return issubclass(cls, BaseException)


def real_bases(cls: type) -> tuple[type, ...]:
    """List the declared bases, without the implicit `Generic` of PEP 695 type parameters.

    Args:
        cls (type): The class.

    Returns:
        tuple[type, ...]: The bases in declaration order.
    """
    return tuple(base for base in cls.__bases__ if base.__module__ != "typing" or is_protocol(base))


def parametrised_origin(cls: type) -> type | None:
    """Give the generic class a pydantic parametrisation was made from.

    Args:
        cls (type): The class.

    Returns:
        type | None: ``PeakParams`` for ``PeakParams[ParamRef]``; None for any other class.
    """
    metadata = getattr(cls, "__pydantic_generic_metadata__", None)
    if metadata is None:
        return None
    origin = metadata["origin"]
    return origin if isinstance(origin, type) else None


def levels_below_root(cls: type) -> int | None:
    """Count the steps along the first base from a class up to its nearest root.

    A pydantic parametrisation such as ``PeakParams[ParamRef]`` is made at run time and has its
    generic class as first base. It is not declared inheritance, so it counts at the level of
    its origin and adds no step. A class written as
    ``class Bad(PeakParams[int])`` still counts one step for itself.

    Args:
        cls (type): The class.

    Returns:
        int | None: 0 for a root itself, None when no root is on the first-base chain.
    """
    steps = 0
    current = cls
    while current not in ROOTS:
        origin = parametrised_origin(current)
        if origin is not None:
            current = origin
            continue
        bases = real_bases(current)
        if not bases or bases[0] is object:
            return None
        current = bases[0]
        steps += 1
    return steps


def depth_findings(cls: type) -> list[Finding]:
    """Flag a class more than one level below its nearest root.

    Args:
        cls (type): The class.

    Returns:
        list[Finding]: At most one `depth` finding.
    """
    levels = levels_below_root(cls)
    if levels is None or levels <= 1:
        return []
    detail = f"{levels} levels below its root, at most 1"
    return [Finding(rule="depth", name=qualified_name(cls), detail=detail)]


def _exception_bases_allowed(bases: tuple[type, ...]) -> bool:
    """Allow `SpectraFitError` subclass alone or next to one built-in exception.

    Args:
        bases (tuple[type, ...]): The real bases of an exception class.

    Returns:
        bool: True when the bases follow the base rules.
    """
    if len(bases) == 1:
        return True
    return (
        len(bases) == 2
        and issubclass(bases[0], SpectraFitError)
        and bases[1].__module__ == "builtins"
        and issubclass(bases[1], Exception)
    )


def _enum_findings(cls: type, bases: tuple[type, ...]) -> list[Finding]:
    """Allow `Enum` or `StrEnum` as the sole base of an enumeration.

    Args:
        cls (type): An enumeration class.
        bases (tuple[type, ...]): Its real bases.

    Returns:
        list[Finding]: At most one `bases` finding.
    """
    if bases in ((Enum,), (StrEnum,)):
        return []
    detail = f"enumeration bases {[b.__name__ for b in bases]}, only Enum or StrEnum alone"
    return [Finding(rule="bases", name=qualified_name(cls), detail=detail)]


def _plain_findings(cls: type, bases: tuple[type, ...]) -> list[Finding]:
    """Check an exception or model: bases follow the base rules and a root is above the class.

    Args:
        cls (type): A class that is not a protocol or an enumeration.
        bases (tuple[type, ...]): Its real bases.

    Returns:
        list[Finding]: At most one `bases` or `root` finding.
    """
    name = qualified_name(cls)
    names = [b.__name__ for b in bases]
    if is_exception(cls) and not _exception_bases_allowed(bases):
        return [Finding(rule="bases", name=name, detail=f"exception bases {names}")]
    if not is_exception(cls) and len(bases) > 1:
        return [Finding(rule="bases", name=name, detail=f"multiple inheritance {names}")]
    if levels_below_root(cls) is None and bases != (object,):
        return [Finding(rule="root", name=name, detail=f"bases {names} are under no root")]
    return []


def base_findings(cls: type) -> list[Finding]:
    """Flag multiple inheritance, mixins and classes outside every root.

    Args:
        cls (type): The class.

    Returns:
        list[Finding]: `bases` and `root` findings.
    """
    if is_protocol(cls):
        return []
    bases = real_bases(cls)
    if issubclass(cls, Enum):
        return _enum_findings(cls, bases)
    return _plain_findings(cls, bases)


def _assigns_self_attribute(cls: type) -> bool:
    """Look for ``self.<x> = ...`` in the source of a class.

    Args:
        cls (type): The class; its source must be available.

    Returns:
        bool: True when a method stores an attribute on ``self``.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    return any(
        isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        for node in ast.walk(tree)
    )


def has_instance_state(cls: type) -> bool:
    """Tell whether a class defines `__init__` or `__slots__` or assigns on ``self``.

    Args:
        cls (type): The class.

    Returns:
        bool: True when instances can hold state.
    """
    own = vars(cls)
    return "__init__" in own or "__slots__" in own or _assigns_self_attribute(cls)


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        owner = function.value
        if isinstance(owner, ast.Name) and owner.id == "os":
            return "os." + function.attr
        return function.attr
    return ""


def writes_files(cls: type) -> bool:
    """Tell whether the source of a class calls one of `FILE_WRITES`.

    Args:
        cls (type): The class; its source must be available.

    Returns:
        bool: True when a method creates or changes a file.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    return any(
        isinstance(node, ast.Call) and _call_name(node) in FILE_WRITES for node in ast.walk(tree)
    )


def writer_findings(cls: type, named: frozenset[str], exceptions: frozenset[str]) -> list[Finding]:
    """Flag a class that writes files but is neither named state nor an exception.

    Args:
        cls (type): The class.
        named (frozenset[str]): Qualified names allowed to hold state.
        exceptions (frozenset[str]): Writers not yet decided.

    Returns:
        list[Finding]: At most one `writes` finding.
    """
    name = qualified_name(cls)
    if name in named or name in exceptions or not writes_files(cls):
        return []
    detail = "writes files but is not on the named-state list"
    return [Finding(rule="writes", name=name, detail=detail)]


def state_findings(cls: type, named: frozenset[str]) -> list[Finding]:
    """Flag a stateful plain class that is not on the named-state list.

    Args:
        cls (type): The class.
        named (frozenset[str]): Qualified names allowed to hold state.

    Returns:
        list[Finding]: At most one `state` finding.
    """
    exempt = (
        issubclass(cls, (BaseModel, BaseException, Enum))
        or is_protocol(cls)
        or qualified_name(cls) in named
    )
    if exempt or not has_instance_state(cls):
        return []
    detail = "holds instance state but is not on the named-state list"
    return [Finding(rule="state", name=qualified_name(cls), detail=detail)]


def protocol_findings(cls: type, allowed: frozenset[str]) -> list[Finding]:
    """Flag a protocol outside the allowed ports and outside `spectrafit.sdk`.

    Args:
        cls (type): The class.
        allowed (frozenset[str]): Qualified names of the allowed ports.

    Returns:
        list[Finding]: At most one `protocol` finding.
    """
    name = qualified_name(cls)
    in_sdk = cls.__module__ == SDK_PACKAGE or cls.__module__.startswith(f"{SDK_PACKAGE}.")
    if not is_protocol(cls) or name in allowed or in_sdk:
        return []
    return [Finding(rule="protocol", name=name, detail="a port needs a second implementation")]


def shape_findings(cls: type) -> list[Finding]:
    """Apply every rule to one class with the repository's lists.

    Args:
        cls (type): The class.

    Returns:
        list[Finding]: All findings, exceptions not yet removed.
    """
    return [
        *depth_findings(cls),
        *base_findings(cls),
        *state_findings(cls, NAMED_STATE),
        *writer_findings(cls, NAMED_STATE, WRITER_EXCEPTIONS),
        *protocol_findings(cls, ALLOWED_PROTOCOLS),
    ]


def tree_classes() -> dict[str, type]:
    """Import every module below `spectrafit` and collect the classes defined there.

    Returns:
        dict[str, type]: Qualified name -> class.
    """
    found: dict[str, type] = {}
    for info in pkgutil.walk_packages(spectrafit.__path__, prefix="spectrafit."):
        if info.name.endswith("__main__"):
            continue
        module = importlib.import_module(info.name)
        for _, value in inspect.getmembers(module, inspect.isclass):
            if value.__module__ == info.name:
                found[qualified_name(value)] = value
    return found


def has_its_framework_base(cls: type, allowed: dict[str, str]) -> bool:
    """Tell whether the bases of a class are exactly the one base the table gives it.

    Args:
        cls (type): The class.
        allowed (dict[str, str]): Class name to the name of its base.

    Returns:
        bool: True for a listed class with that base alone.
    """
    return [qualified_name(base) for base in real_bases(cls)] == [allowed.get(qualified_name(cls))]


def test_every_class_has_the_allowed_shape() -> None:
    findings = [
        finding
        for cls in tree_classes().values()
        for finding in shape_findings(cls)
        if not (finding.rule == "depth" and finding.name in DEPTH_EXCEPTIONS)
        and not (finding.rule == "root" and has_its_framework_base(cls, FRAMEWORK_BASES))
    ]
    assert findings == []


@pytest.mark.structural
def test_framework_bases_are_still_needed() -> None:
    classes = tree_classes()
    for name in FRAMEWORK_BASES:
        assert "root" in _rules(base_findings(classes[name]))
        assert has_its_framework_base(classes[name], FRAMEWORK_BASES)


@pytest.mark.structural
def test_a_framework_base_is_allowed_for_the_named_class_only() -> None:
    base, under_it = qualified_name(_Mixin), qualified_name(_SubclassedPlain)
    assert has_its_framework_base(_SubclassedPlain, {under_it: base})
    assert not has_its_framework_base(_SubclassedPlain, {})
    assert not has_its_framework_base(_SubclassedPlain, {"another.Class": base})
    assert not has_its_framework_base(_SubclassedPlain, {under_it: "another.Base"})


def test_depth_exceptions_are_still_needed() -> None:
    classes = tree_classes()
    stale = sorted(
        name
        for name in DEPTH_EXCEPTIONS
        if name not in classes or not depth_findings(classes[name])
    )
    assert stale == []


def test_named_state_classes_exist() -> None:
    assert sorted(NAMED_STATE - set(tree_classes())) == []


def test_writer_exceptions_still_write_and_are_not_named() -> None:
    classes = tree_classes()
    stale = sorted(
        name
        for name in WRITER_EXCEPTIONS
        if name not in classes or name in NAMED_STATE or not writes_files(classes[name])
    )
    assert stale == []


def test_a_writer_dropped_from_the_named_list_is_flagged() -> None:
    classes = tree_classes()
    for name in (
        "spectrafit.project.store.ObjectStore",
        "spectrafit.project.ledger.RunLedger",
        "spectrafit.project.operation_log.OperationLog",
        "spectrafit.project.saved_actions.ActionStore",
    ):
        findings = writer_findings(classes[name], NAMED_STATE - {name}, WRITER_EXCEPTIONS)
        assert _rules(findings) == ["writes"]
        assert writer_findings(classes[name], NAMED_STATE, WRITER_EXCEPTIONS) == []


def test_allowed_protocols_exist_and_are_protocols() -> None:
    classes = tree_classes()
    stale = sorted(
        name for name in ALLOWED_PROTOCOLS if name not in classes or not is_protocol(classes[name])
    )
    assert stale == []


def test_the_tree_has_classes_in_every_category() -> None:
    classes = tree_classes().values()
    assert any(issubclass(cls, Step) and cls is not Step for cls in classes)
    assert any(issubclass(cls, Document) and cls is not Document for cls in classes)
    assert any(is_exception(cls) for cls in classes)
    assert any(issubclass(cls, StrEnum) for cls in classes)
    assert any(is_protocol(cls) for cls in classes)


# ---- planted violations: each rule fires, each allowed shape stays quiet --------------------


class _Level1(BaseModel):
    """One level below BaseModel: allowed."""


class _Level2(_Level1):
    """Two levels below BaseModel."""


class _DocLevel1(Document):
    """One level below Document: allowed."""


class _DocLevel2(_DocLevel1):
    """Two levels below Document."""


class _DocLevel3(_DocLevel2):
    """Three levels below Document."""


class _Mixin:
    """A plain mixin."""


class _Mixed(BaseModel, _Mixin):
    """Model with a mixin as second base."""


class _SubclassedPlain(_Mixin):
    """Plain class below a plain class: under no root."""


class _ForeignError(RuntimeError):
    """Exception outside `SpectraFitError`."""


class _TwoBuiltinsError(SpectraFitError, ValueError, RuntimeError):
    """Exception with two built-in bases."""


class _BuiltinFirstError(ValueError, SpectraFitError):
    """Built-in exception before `SpectraFitError`."""


class _GoodError(SpectraFitError, ValueError):
    """Allowed: a `SpectraFitError` next to a built-in exception."""


class _PlainError(SpectraFitError):
    """Allowed: a `SpectraFitError` alone."""


class _GoodEnum(StrEnum):
    """Allowed: `StrEnum` alone."""

    A = "a"


class _PlainEnum(Enum):
    """Allowed: `Enum` alone."""

    A = 1


class _IntEnum(IntEnum):
    """Not allowed: only `Enum` and `StrEnum` are sole bases."""

    A = 1


class _EnumMixin(_Mixin, Enum):
    """Not allowed: enumeration with a mixin."""

    A = 1


class _StatelessPlain:
    """Allowed: a plain class without state."""

    def compute(self, value: float) -> float:
        return value * 2.0


class _InitState:
    """Plain class with `__init__`."""

    def __init__(self) -> None:
        self._items: list[int] = []


class _LateState:
    """Plain class that stores on self outside `__init__`."""

    def remember(self, value: int) -> None:
        self.value = value


class _SlotState:
    """Plain class with `__slots__`."""

    __slots__ = ("value",)


class _Port(Protocol):
    """A protocol outside the allowed ports."""

    def go(self) -> None: ...


class _SdkPort(Protocol):
    """A protocol that will live in `spectrafit.sdk`."""

    def go(self) -> None: ...


_SdkPort.__module__ = "spectrafit.sdk.ports"


def _rules(findings: list[Finding]) -> list[Rule]:
    return [finding.rule for finding in findings]


def test_planted_depth_below_base_model_is_flagged() -> None:
    assert _rules(depth_findings(_Level2)) == ["depth"]
    assert depth_findings(_Level1) == []


class _BadView(PeakParams[int]):
    """Hand-written subclass of a parametrisation: declared inheritance, two levels."""


def test_a_hand_written_subclass_of_a_parametrisation_is_flagged() -> None:
    assert levels_below_root(_BadView) == 2
    assert _rules(depth_findings(_BadView)) == ["depth"]


def test_a_pydantic_parametrisation_counts_at_the_level_of_its_origin() -> None:
    assert levels_below_root(PeakParams) == 1
    assert levels_below_root(PeakParams[int]) == 1
    assert depth_findings(PeakParams[int]) == []


def test_the_run_time_views_of_every_component_are_not_too_deep() -> None:
    components = every_kind()
    assert {type(c) for c in components} == set(get_args(ComponentModel.__value__))
    for component in components:
        cells = {
            name: FittedParameter(name=qualified(component, name), value=1.0)
            for name, _ in component_parameters(component)
        }
        assert depth_findings(type(component.ref)) == []
        assert depth_findings(type(component.values(cells))) == []


def test_planted_depth_below_document_counts_from_document() -> None:
    assert depth_findings(_DocLevel1) == []
    assert _rules(depth_findings(_DocLevel2)) == ["depth"]
    assert _rules(depth_findings(_DocLevel3)) == ["depth"]


def test_roots_are_their_own_root() -> None:
    assert [levels_below_root(root) for root in ROOTS] == [0, 0, 0, 0]
    assert levels_below_root(Document) == 0
    assert levels_below_root(Step) == 0


def test_planted_mixin_is_flagged() -> None:
    assert _rules(base_findings(_Mixed)) == ["bases"]


def test_planted_plain_subclass_is_flagged_as_under_no_root() -> None:
    assert _rules(base_findings(_SubclassedPlain)) == ["root"]


@pytest.mark.parametrize("cls", [_ForeignError])
def test_planted_exception_outside_spectrafit_error_is_flagged(cls: type) -> None:
    assert _rules(base_findings(cls)) == ["root"]


@pytest.mark.parametrize("cls", [_TwoBuiltinsError, _BuiltinFirstError, _IntEnum, _EnumMixin])
def test_planted_bad_exception_and_enum_bases_are_flagged(cls: type) -> None:
    assert _rules(base_findings(cls)) == ["bases"]


@pytest.mark.parametrize(
    "cls",
    [_GoodError, _PlainError, _GoodEnum, _PlainEnum, _Level1, _DocLevel1, _StatelessPlain, _Port],
)
def test_allowed_shapes_have_no_base_findings(cls: type) -> None:
    assert base_findings(cls) == []


@pytest.mark.parametrize("cls", [_InitState, _LateState, _SlotState])
def test_planted_stateful_plain_class_is_flagged(cls: type) -> None:
    assert _rules(state_findings(cls, frozenset())) == ["state"]


def test_named_state_class_is_accepted() -> None:
    named = frozenset({qualified_name(_InitState)})
    assert state_findings(_InitState, named) == []


@pytest.mark.parametrize("cls", [_StatelessPlain, _Level1, _GoodError, _GoodEnum, _Port])
def test_stateless_and_exempt_classes_have_no_state_findings(cls: type) -> None:
    assert state_findings(cls, frozenset()) == []


def test_planted_protocol_outside_the_allowed_set_is_flagged() -> None:
    assert _rules(protocol_findings(_Port, frozenset())) == ["protocol"]


def test_protocol_on_the_allowed_list_or_in_sdk_is_accepted() -> None:
    assert protocol_findings(_Port, frozenset({qualified_name(_Port)})) == []
    assert protocol_findings(_SdkPort, frozenset()) == []


def test_non_protocols_have_no_protocol_findings() -> None:
    assert protocol_findings(_StatelessPlain, frozenset()) == []
