"""Document base class and the registry of document types."""

import itertools
import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import (
    Annotated,
    ClassVar,
    Final,
    ForwardRef,
    Literal,
    Self,
    TypeAliasType,
    get_args,
    get_origin,
    override,
)

import typing_extensions
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr
from pydantic.config import JsonDict

from spectrafit.schema.version import SchemaVer

type Migration = Callable[[dict[str, JsonValue]], dict[str, JsonValue]]
"""Turns a stored body of one version into a body of the next version of the same type."""

# On Python 3.13 typing_extensions.TypeAliasType (used by pydantic.JsonValue) is a
# different class from typing.TypeAliasType; both are walked.
_ALIAS_TYPES: Final = (TypeAliasType, typing_extensions.TypeAliasType)
_DOC_TYPE: Final = re.compile(r"[a-z][a-z0-9_]*")


def body_field(name: str) -> str:
    """Point to a top-level field of a document, for `reinterprets`.

    Args:
        name (str): The field name in the document's class.

    Returns:
        str: The JSON pointer into the document's schema, ``/properties/body/properties/<name>``.
    """
    return f"/properties/body/properties/{name}"


def model_field(model: str, name: str) -> str:
    """Point to a field of a model nested in a document, for `reinterprets`.

    Args:
        model (str): The class name of the nested model, its key under ``$defs``.
        name (str): The field name in that class.

    Returns:
        str: The JSON pointer into the document's schema, ``/$defs/<model>/properties/<name>``;
            it holds wherever the document uses the model.
    """
    return f"/$defs/{model}/properties/{name}"


def reinterprets(*pointers: str) -> JsonDict:
    """Declare the existing fields whose reading a new field changes.

    Every field added to a stored document carries this declaration, with no pointer where it
    changes nothing; `tools.check_schemas` refuses a field without it and a pointer that leads
    to no field. The schema classifier calls a new field that names an existing one a REVISION,
    so an older reader refuses the document instead of reading, say, masked points as valid.

    Args:
        *pointers (str): JSON pointers from `body_field` and `model_field`.

    Returns:
        JsonDict: The ``x-reinterprets`` schema key for
            ``Field(json_schema_extra=...)``.
    """
    return {"x-reinterprets": list(pointers)}


class StoredName(BaseModel):
    """The id a store keeps a document under, when the document now hashes to another id.

    A migration step may change the body, so the document read hashes to another id than its
    stored bytes. The stored id stays its name: parents, steps and the run ledger
    were written with it.

    Attributes:
        stored_id (str): The id the stored bytes hash to.
        view_id (str): The id the document read from them hashes to at this code's schema.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stored_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    view_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class Document(BaseModel):
    """Base of every stored SpectraFit document type.

    A concrete type sets both class variables; an intermediate base may leave them unset
    and is then refused by `Registry.register`. Nested models inside a document must also
    be frozen with ``extra="forbid"``: only then does a stored key this code does not know
    surface as an error that the tolerant read can move into ``extensions``. A union of
    nested models needs a discriminator, and the tag field must not have a default:
    `dump_body` leaves defaults out, so a defaulted tag would be written without it and the
    body could not be read back.

    Checked when a subclass is defined: the document and every model nested in its
    fields are frozen with ``extra="forbid"``; no field holds a set, because RFC 8785
    keeps array order and set order depends on PYTHONHASHSEED; every annotation is
    resolved, so nested types are defined before the document.

    Attributes:
        DOC_TYPE (ClassVar[str]): Document type name, ``^[a-z][a-z0-9_]*$``; written as
            ``doc_type`` in the stored envelope.
        SCHEMA_VERSION (ClassVar[SchemaVer]): Version of this code's schema for the type.
        MIGRATABLE (ClassVar[bool]): Whether a stored document of an older version may be
            migrated; True unless a subclass says no. A type that is never migrated (the replay
            step list) cannot be registered with a migration, and the registry
            offers none for it.
        _stored_name (StoredName | None): The stored id of a document whose migration changed
            its body, set by `with_stored_name`; None for every other document. It is in no
            dump, schema or content id. A copy made through the body (pickle, ``deepcopy``)
            loses it and is then known by its own content hash only.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    DOC_TYPE: ClassVar[str]
    SCHEMA_VERSION: ClassVar[SchemaVer]
    MIGRATABLE: ClassVar[bool] = True

    _stored_name: StoredName | None = PrivateAttr(default=None)

    def with_stored_name(self, name: StoredName) -> Self:
        """Give a copy of the document that remembers the id a store keeps it under.

        Args:
            name (StoredName): The stored id and the id this document hashes to.

        Returns:
            Self: The copy; this document is unchanged.
        """
        named = self.model_copy()
        named._stored_name = name  # noqa: SLF001  # the copy is of this class
        return named

    @property
    def stored_name(self) -> StoredName | None:
        """The stored id this document was given, not checked against its body.

        `spectrafit.project.hashing.stored_id` checks it: an edited copy keeps the name.

        Returns:
            StoredName | None: The name; None if the document has none, also for one restored
                from a pickle without private state.
        """
        return None if self.__pydantic_private__ is None else self._stored_name

    @classmethod
    @override
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        """Refuse a document type whose stored body could lose keys or change order.

        Args:
            **kwargs (object): Class keyword arguments, passed on to Pydantic.

        Raises:
            TypeError: If the document or a nested model is not frozen with
                ``extra="forbid"``, a field holds a set, or an annotation is unresolved;
                the message names the field path and the offending type.
        """  # noqa: DOC502  # raised by _check_model
        super().__pydantic_init_subclass__(**kwargs)
        _check_model(cls, cls.__name__, set())


def _check_model(model: type[BaseModel], where: str, seen: set[int]) -> None:
    if id(model) in seen:  # a recursive model is checked once
        return
    seen.add(id(model))
    config = model.model_config
    if config.get("frozen") is not True or config.get("extra") != "forbid":
        message = (
            f"{where}: model {model.__name__} must set frozen=True and extra='forbid' "
            f"(has frozen={config.get('frozen')!r}, extra={config.get('extra')!r})"
        )
        raise TypeError(message)
    for name, field in model.model_fields.items():
        path = f"{where} -> {model.__name__}.{name}"
        if isinstance(field.annotation, ForwardRef | str):
            message = (
                f"{path}: unresolved annotation {field.annotation!r}; define it before the document"
            )
            raise TypeError(message)
        _check_type(field.annotation, path, seen)


def _check_type(annotation: object, where: str, seen: set[int]) -> None:
    """Check one type expression; ``seen`` holds the ids of models and aliases done.

    A string or ForwardRef below a field's top level is skipped: it sits in an alias
    body (Pydantic resolves it) and its target is reached through the alias itself.

    Raises:
        TypeError: If the type holds a set or a nested model that is not frozen with
            ``extra="forbid"``.
    """
    if isinstance(annotation, ForwardRef | str):
        return
    origin = get_origin(annotation)
    target = annotation if origin is None else origin
    if isinstance(target, _ALIAS_TYPES):
        if id(target) not in seen:  # a recursive alias is walked once
            seen.add(id(target))
            _check_type(target.__value__, where, seen)
        return
    if origin is Literal:
        return
    args = get_args(annotation)
    if origin is Annotated:
        args = args[:1]  # the rest is metadata, not types
    if isinstance(target, type) and issubclass(target, AbstractSet):
        message = (
            f"{where}: {annotation!r} is a set; its order is not stable across processes, "
            "so use a sorted tuple"
        )
        raise TypeError(message)
    if isinstance(target, type) and issubclass(target, BaseModel):
        _check_model(target, where, seen)
    for arg in args:
        if arg is not Ellipsis:
            _check_type(arg, where, seen)


class MigrationStep(BaseModel):
    """The migration of one version step of a document type.

    Attributes:
        source (SchemaVer): Version of the bodies the step takes.
        target (SchemaVer): The next version after ``source``: one ADDITION, REVISION or
            MODEL bump, with the lower numbers reset as `SchemaVer.bump` resets them.
        migrate (Migration): Turns a body of ``source`` into a body of ``target``; a step
            that changes no stored key returns the body as it is.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    source: SchemaVer
    target: SchemaVer
    migrate: Migration


class MigrationChain(BaseModel):
    """The migrations of one document type and the version from which they are complete.

    Versions before ``start`` have no migrations, which is allowed before 2.1.0b1. The start is
    written down rather than taken from the first step, so that a forgotten first step is a gap that
    is refused and not an older version that is accepted.

    Attributes:
        start (SchemaVer): The first version whose documents need a complete path of steps.
            An older document of the same MODEL enters the chain here, its body unchecked
            against ``start``. A body valid at its own version is valid at ``start`` if the
            REVISION is the same; from an older REVISION it may break a bound ``start``
            tightened, so the first step must raise on a body it cannot take.
        steps (tuple[MigrationStep, ...]): One migration per version step, in any order; a
            version whose body needs no change has a step that returns it as it is.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    start: SchemaVer
    steps: tuple[MigrationStep, ...] = ()

    def first_gap(self, stored: SchemaVer, code: SchemaVer) -> SchemaVer | None:
        """Find the first version between two versions that no step leaves.

        Stricter than the reader, which lets a version before ``start`` enter the chain there
        with its body unchecked: here such a version has no path.

        Args:
            stored (SchemaVer): The version the path begins at.
            code (SchemaVer): The version it must reach.

        Returns:
            SchemaVer | None: The version without a step, ``stored`` itself if it lies before
                ``start``; None if the path is complete or ``stored`` is not older than
                ``code``.
        """
        if stored >= code:
            return None
        if stored < self.start:
            return stored
        targets = {step.source: step.target for step in self.steps}
        position = stored
        while position < code:
            following = targets.get(position)
            if following is None:
                return position
            position = following
        return None


def _checked_chain(doc_type: str, code: SchemaVer, chain: MigrationChain) -> MigrationChain:
    """Check the chain of one document type and sort its steps by the version they leave.

    The versions of a type form one line, so two steps must not overlap: the later one
    starts at or after the version the earlier one reaches. A missing step is allowed here
    and refused when a document that needs it is read.

    Args:
        doc_type (str): Document type name, for the messages.
        code (SchemaVer): The type's SCHEMA_VERSION, the newest version that exists.
        chain (MigrationChain): The chain, its steps in any order.

    Returns:
        MigrationChain: The chain with its steps oldest first.

    Raises:
        ValueError: If the chain starts past ``code``, a step does not lead forward, skips a
            version, leads past ``code`` or leaves a version before the start, or two
            steps are equal in versions or overlap.
    """
    if chain.start > code:
        message = f"{doc_type}: migration chain starts at {chain.start}, past code version {code}"
        raise ValueError(message)
    steps = chain.steps
    for step in steps:
        name = f"{doc_type}: migration step from {step.source} to {step.target}"
        if step.target <= step.source:
            message = f"{name} does not lead to a newer version"
            raise ValueError(message)
        following = step.source.bump(step.source.kind_to(step.target))
        if step.target != following:
            message = f"{name} skips a version; the next one of that kind is {following}"
            raise ValueError(message)
        if step.target > code:
            message = f"{name} leads past the code version {code}"
            raise ValueError(message)
        if step.source < chain.start:
            message = f"{name} lies before the start of the chain, {chain.start}"
            raise ValueError(message)
    ordered = tuple(sorted(steps, key=lambda step: (step.source, step.target)))
    for earlier, later in itertools.pairwise(ordered):
        if (earlier.source, earlier.target) == (later.source, later.target):
            message = (
                f"{doc_type}: migration step from {later.source} to {later.target} "
                "is registered twice"
            )
            raise ValueError(message)
        if later.source < earlier.target:
            message = (
                f"{doc_type}: ambiguous migration path, the steps {earlier.source} to "
                f"{earlier.target} and {later.source} to {later.target} overlap"
            )
            raise ValueError(message)
    return MigrationChain(start=chain.start, steps=ordered)


class Registry:
    """Document types by ``DOC_TYPE``, each with its migration chain, if it has one.

    A plain class rather than a model: it holds classes and callables, not data.
    """

    def __init__(self) -> None:
        """Create an empty registry."""
        self._models: dict[str, type[Document]] = {}
        self._chains: dict[str, MigrationChain] = {}

    def register(self, model: type[Document], *, chain: MigrationChain | None = None) -> None:
        """Add a document type and the migrations between its versions.

        A type without a chain reads older documents of its own MODEL unchanged.
        A type with a chain needs a step for every version step from the chain's start to its
        SCHEMA_VERSION, also where no stored key changes: `read_stored` refuses a gap.

        Args:
            model (type[Document]): Concrete document type with DOC_TYPE and SCHEMA_VERSION.
            chain (MigrationChain | None): The type's migrations and the version they start
                at; None if it has none.

        Raises:
            ValueError: If the class variables are missing or DOC_TYPE is malformed, the
                DOC_TYPE is already registered, a chain is given for a type that is never
                migrated or starts past SCHEMA_VERSION, or a step leads backwards, skips a
                version, leads past SCHEMA_VERSION, leaves a version before the start, or
                repeats or overlaps another one.
        """
        doc_type: object = getattr(model, "DOC_TYPE", None)
        version: object = getattr(model, "SCHEMA_VERSION", None)
        if not isinstance(doc_type, str) or not isinstance(version, SchemaVer):
            message = f"{model.__name__} must set DOC_TYPE (str) and SCHEMA_VERSION (SchemaVer)"
            raise ValueError(message)  # noqa: TRY004  # a malformed class, not a wrong argument type
        if _DOC_TYPE.fullmatch(doc_type) is None:
            message = f"DOC_TYPE {doc_type!r} of {model.__name__} must match ^[a-z][a-z0-9_]*$"
            raise ValueError(message)
        if doc_type in self._models:
            registered = self._models[doc_type].__name__
            message = f"DOC_TYPE {doc_type!r} is already registered by {registered}"
            raise ValueError(message)
        if chain is not None and not model.MIGRATABLE:
            message = f"{doc_type} is never migrated"
            raise ValueError(message)
        if chain is not None:
            self._chains[doc_type] = _checked_chain(doc_type, version, chain)
        self._models[doc_type] = model

    def model_for(self, doc_type: str) -> type[Document]:
        """Return the registered type of a document type name.

        Args:
            doc_type (str): The ``doc_type`` of a stored envelope.

        Returns:
            type[Document]: The registered document type.

        Raises:
            KeyError: If no type is registered under ``doc_type``.
        """
        try:
            return self._models[doc_type]
        except KeyError:
            message = f"no document type registered under {doc_type!r}"
            raise KeyError(message) from None

    def migration_chain(self, doc_type: str) -> MigrationChain | None:
        """Return the migration chain of a document type, its steps oldest first.

        Args:
            doc_type (str): Document type name.

        Returns:
            MigrationChain | None: The chain; None if the type has none, is never migrated or
                is not registered.
        """
        model = self._models.get(doc_type)
        if model is None or not model.MIGRATABLE:
            return None
        return self._chains.get(doc_type)

    def migration(self, doc_type: str, from_model: int) -> Migration | None:
        """Return the migration that leaves MODEL ``from_model`` for the next one.

        Args:
            doc_type (str): Document type name.
            from_model (int): MODEL of the earlier version.

        Returns:
            Migration | None: The migration of the MODEL step, or None if none is
                registered or the type is never migrated.
        """
        chain = self.migration_chain(doc_type)
        for step in () if chain is None else chain.steps:
            if step.source.model == from_model < step.target.model:
                return step.migrate
        return None

    def types(self) -> tuple[type[Document], ...]:
        """Return every registered type, sorted by DOC_TYPE.

        Returns:
            tuple[type[Document], ...]: The registered document types.
        """
        return tuple(self._models[name] for name in sorted(self._models))
