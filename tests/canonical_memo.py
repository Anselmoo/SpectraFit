"""Answer an equal question once: the memos of the slow test files.

Three kinds of work repeat in them with equal input. Each memo here stands in for pure functions
only, runs the real function at the first question, and lives as long as the fixture that asks
for it. A key holds everything the answer depends on, an answer is immutable or handed out as a
copy, and every memo drops its oldest answers. A function of the library is asked again now and
then and must repeat its answer (`Rechecked`). `tests/test_canonical_memo.py` and
`tests/test_object_store.py` compare each memo with the real functions and plant faults behind it.

**Canonical JSON.** `rfc8785.dumps` writes every number in Python code. A signal of 1e6 points
takes it seconds, and a project hashes that signal again at every read. `write_canonical` is that
writer with lists of numbers written in compiled code; `CanonicalMemo` remembers the texts of
large values. Every new value is written anew, so a wrong hash or a changed value stays visible.
A project writes one array inside many values: the body it hashes, the envelope it stores, the
signal a step makes with the axis of its source. With ``parts`` the memo therefore remembers each
long list on its own. The writer writes the rest of the value with a mark in place of each list,
and the text of the list replaces the mark: in RFC 8785 the text of a value holds the text of
each value inside it unchanged.

**Large stored signals.** `remember_stored_signals` lets equal stored bytes be parsed, checked and
read once. The file itself is read, and its SHA-256 taken, at every call, so an object that is
missing, moved or changed is never answered from the memo.

**The noise-free parts of a fit.** A fit evaluates its model tens of times, and each evaluation
orders the ties, lowers the model to core's graph and writes the axis again. These parts depend
on the model and the axis alone, so 2000 fits of one model repeat them for nothing.
`remember_fit_parts` remembers them. All that reads the data or a parameter value still runs for
every fit: the solve, each evaluation in core's compiled code at its own values, the derivatives,
the checks and the uncertainties.
"""

import hashlib
import itertools
import marshal
import operator
import re
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from importlib import import_module
from typing import Final, cast, override

import numpy as np
import pytest
import rfc8785
import spectrafit_core
from pydantic import BaseModel, JsonValue, TypeAdapter
from spectrafit_core import FitGraph, MeasurementData
from spectrafit_core.data import dump_measurement_json
from spectrafit_core.graph import _dump_params_json

from spectrafit.fitting import _core, run
from spectrafit.fitting.identifiability import IdentifiabilityLint
from spectrafit.fitting.types import FitData
from spectrafit.model import components, mossbauer
from spectrafit.model.components import AnyTie, FitModel, ParameterSpec, TieTerms
from spectrafit.model.mossbauer import Doublet, MossbauerModel, Sextet, SiteMap
from spectrafit.modules import mossbauer_sites
from spectrafit.project import document_index, snapshots, store
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.schema import Document, Registry, Stored, io
from spectrafit.schema.io import Envelope

LARGE_BYTES: Final = 2**20
"""A value whose binary form, or stored text, is smaller than this always goes to the real
functions."""

KEPT: Final = 8
"""The number of large texts held; each takes about 60 MB for a signal of 1e6 points."""

KEPT_PARTS: Final = 24
"""The same with ``parts``, where a text is one array of the signal and takes about 20 MB."""

KEPT_SIGNALS: Final = 3
"""The number of large bodies and of signals held: the two golden ones and one made of them. A
body of 1e6 points takes about 100 MB."""

KEPT_MODELS: Final = 256
"""The answers one memo of the fit parts holds: the models of a few fits with all their ties."""

_LEAST_ITEM_BYTES: Final = 9
"""The binary form of a double: a list with this share of the limit in items is written alone."""

_BINARY_FLOATS_NO_REFERENCES: Final = 2
"""The `marshal` version that writes floats as their 8 bytes and shares no equal objects, so the
form depends on types and values only."""

type Writer = Callable[[JsonValue], bytes]

_SAFE_INTEGER: Final = 2**53 - 1
"""The largest integer RFC 8785 writes."""

_JSON: Final = TypeAdapter(JsonValue)
_WITH_EXPONENT: Final = re.compile(rb"(?<=,)[-0-9.]++e[-+]?[0-9]+")
"""A number that `TypeAdapter.dump_json` writes with an exponent, after the comma before it."""

_REAL_WRITER: Final[Writer] = rfc8785.dumps
"""The writer of the package, whatever a test puts in its place."""


def _are_numbers(value: list[JsonValue]) -> bool:
    """Tell whether a list holds only numbers that RFC 8785 can write.

    Args:
        value (list[JsonValue]): The list.

    Returns:
        bool: True for a list of finite `float` and safe `int` items; False for an empty one and
            where any other type is among them, `bool` included.
    """
    kinds = set(map(type, value))
    if not kinds or not kinds <= {float, int}:
        return False
    if int in kinds and any(type(v) is int and abs(v) > _SAFE_INTEGER for v in value):
        return False
    return bool(np.isfinite(np.array(value, dtype=np.float64)).all())


def _write_numbers(value: list[JsonValue]) -> bytes:
    """Write a list of numbers in the form of RFC 8785.

    Pydantic finds the same shortest digits. Three things differ: it writes ``1.0`` for ``1``,
    ``-0.0`` for ``0``, and it takes an exponent for other magnitudes; those numbers, rare in a
    spectrum, go one by one to the real writer.

    Args:
        value (list[JsonValue]): Numbers that `_are_numbers` accepts.

    Returns:
        bytes: The canonical text.
    """
    text = b"," + _JSON.dump_json(value)[1:-1] + b","
    text = text.replace(b".0,", b",")
    if b"e" in text:
        text = _WITH_EXPONENT.sub(lambda found: _REAL_WRITER(float(found[0])), text)
    for _ in range(2):  # neighbours share a comma, so one pass leaves every second zero
        text = text.replace(b",-0,", b",0,")
    return b"[" + text[1:-1] + b"]"


def write_canonical(value: JsonValue) -> bytes:
    """Write a JSON value in the form of RFC 8785, lists of numbers in compiled code.

    Args:
        value (JsonValue): The value.

    Returns:
        bytes: What `rfc8785.dumps` returns; its errors are raised as they are. A value nested too
            deeply for this function goes to that writer as a whole.
    """
    try:
        return _write_tree(value)
    except RecursionError:
        return _REAL_WRITER(value)


def _write_tree(value: JsonValue) -> bytes:
    """Write a value whose nesting the interpreter can follow.

    Args:
        value (JsonValue): The value.

    Returns:
        bytes: Its canonical text.
    """
    if type(value) is list and value:
        if _are_numbers(value):
            return _write_numbers(value)
        return b"[" + b",".join(map(_write_tree, value)) + b"]"
    if type(value) is dict and value and all(type(key) is str for key in value):
        ordered = sorted(value.items(), key=lambda item: item[0].encode("utf-16be"))
        fields = (_REAL_WRITER(key) + b":" + _write_tree(item) for key, item in ordered)
        return b"{" + b",".join(fields) + b"}"
    return _REAL_WRITER(value)


class CanonicalMemo:
    """A canonical JSON writer that remembers the texts of the last large values.

    The key is the SHA-256 of the value's binary form. That form tells apart what JSON readers
    may not: ``1`` and ``1.0``, ``0.0`` and ``-0.0``, neighbouring doubles, ``True`` and ``1``.
    """

    def __init__(self, write: Writer, *, parts: bool = False) -> None:
        """Wrap a writer.

        Args:
            write (Writer): The real writer.
            parts (bool): Remember the long lists inside an object instead of its whole text.
        """
        self._write = write
        self._parts = parts
        self._size = KEPT_PARTS if parts else KEPT
        self._kept: OrderedDict[bytes, bytes] = OrderedDict()

    def __call__(self, value: JsonValue) -> bytes:
        """Write a value, or give the text of the equal value written before.

        Args:
            value (JsonValue): The value.

        Returns:
            bytes: What the real writer returns for it; an error of that writer is raised as is
                and nothing is kept.
        """
        if self._parts and isinstance(value, dict):
            lists: list[JsonValue] = []
            mark = uuid.uuid4().hex
            try:
                return self._joined(self._marked(value, mark, lists), mark, lists)
            except (ValueError, RecursionError):
                return self._write(value)
        try:
            form = marshal.dumps(value, _BINARY_FLOATS_NO_REFERENCES)
        except ValueError:
            return self._write(value)
        if len(form) < LARGE_BYTES:
            return self._write(value)
        key = hashlib.sha256(form).digest()
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key]
        text = self._kept[key] = self._write(value)
        if len(self._kept) > self._size:
            self._kept.popitem(last=False)
        return text

    def _marked(self, value: JsonValue, mark: str, lists: list[JsonValue]) -> JsonValue:
        """Copy a value with a mark in place of each long list.

        Args:
            value (JsonValue): The value.
            mark (str): A text no value holds; the number of the list follows it.
            lists (list[JsonValue]): Takes the long lists.

        Returns:
            JsonValue: The copy.
        """
        if isinstance(value, dict):
            return {key: self._marked(item, mark, lists) for key, item in value.items()}
        if not isinstance(value, list):
            return value
        if len(value) * _LEAST_ITEM_BYTES < LARGE_BYTES:
            return [self._marked(item, mark, lists) for item in value]
        lists.append(value)
        return f"{mark}{len(lists) - 1}"

    def _joined(self, rest: JsonValue, mark: str, lists: list[JsonValue]) -> bytes:
        """Write a marked value and put the text of each list where its mark is.

        Args:
            rest (JsonValue): What `_marked` gave.
            mark (str): The mark.
            lists (list[JsonValue]): The long lists by number.

        Returns:
            bytes: The canonical text of the whole value.
        """
        pieces = re.split(rf'"{mark}(\d+)"'.encode(), self._write(rest))
        return b"".join(
            self(lists[int(piece)]) if number % 2 else piece for number, piece in enumerate(pieces)
        )


type Key = tuple[int | str | bytes, ...]
"""Object identities, content numbers, texts and digests."""


class Kept[A]:
    """The last answers of one function, each with the objects its question was about."""

    def __init__(self, size: int = KEPT_MODELS) -> None:
        """Start empty.

        Args:
            size (int): The number of answers held.
        """
        self._size = size
        self._held: OrderedDict[Key, tuple[tuple[object, ...], A]] = OrderedDict()

    def answer(self, key: Key, about: tuple[object, ...], work: Callable[[], A]) -> A:
        """Give the answer to a question, worked out at its first call.

        Args:
            key (Key): What tells the question from others.
            about (tuple[object, ...]): The objects whose identities are in ``key``; they are
                held as long as the answer, so no identity is used twice.
            work (Callable[[], A]): Works the answer out; an error is raised as is and not kept.

        Returns:
            A: The answer.
        """
        if key in self._held:
            self._held.move_to_end(key)
            return self._held[key][1]
        made = work()
        self._held[key] = (about, made)
        if len(self._held) > self._size:
            self._forget_oldest()
        return made

    def _forget_oldest(self) -> Key:
        """Drop the answer used longest ago.

        Returns:
            Key: Its key.
        """
        return self._held.popitem(last=False)[0]


class Rechecked[A](Kept[A]):
    """The last answers of a function of the library, worked out again now and then.

    A memo would hide a fault that shows from the second call on, such as an answer that depends
    on an earlier call. So the function runs again at the 2nd, 4th, 8th, ... question of the same
    content and must give an equal answer. For 2000 fits that is eleven calls more.
    """

    def __init__(
        self, size: int = KEPT_MODELS, *, same: Callable[[A, A], bool] = operator.eq
    ) -> None:
        """Start empty.

        Args:
            size (int): The number of answers held.
            same (Callable[[A, A], bool]): Tells whether two answers are equal.
        """
        super().__init__(size)
        self._same = same
        self._asked: Counter[Key] = Counter()

    @override
    def answer(self, key: Key, about: tuple[object, ...], work: Callable[[], A]) -> A:
        """Give the answer to a question, checked against a new one at every doubling.

        Args:
            key (Key): What tells the question from others.
            about (tuple[object, ...]): The objects whose identities are in ``key``.
            work (Callable[[], A]): Works the answer out; an error is raised as is and not kept.

        Returns:
            A: The answer.

        Raises:
            AssertionError: If the function now gives another answer to an equal question.
        """
        held = super().answer(key, about, work)
        self._asked[key] += 1
        doubled = self._asked[key] > 1 and self._asked[key].bit_count() == 1
        if doubled and not self._same(work(), held):
            message = "a remembered function gives another answer to an equal question"
            raise AssertionError(message)
        return held

    @override
    def _forget_oldest(self) -> Key:
        """Drop the answer used longest ago and the count of its questions.

        Returns:
            Key: Its key.
        """
        gone = super()._forget_oldest()
        del self._asked[gone]
        return gone


_SCALARS: Final = frozenset({float, int, str, bool, type(None)})

IMMUTABLE_SIGNALS: Final[frozenset[type[Document]]] = frozenset({RawSignal, PreparedSignal})
"""The document types that are remembered: frozen, and with nothing inside that can change."""


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def copied(value: JsonValue) -> JsonValue:
    """Copy a JSON tree; a list of scalars is copied in one piece.

    Args:
        value (JsonValue): The tree.

    Returns:
        JsonValue: An equal tree that shares no list and no object with it.
    """
    if isinstance(value, dict):
        return {key: copied(item) for key, item in value.items()}
    if isinstance(value, list):
        return value.copy() if _SCALARS.issuperset(map(type, value)) else [*map(copied, value)]
    return value


def with_own_arrays(signal: Document) -> Document:
    """Copy a signal so that each of its arrays is an object of its own.

    The numbers cannot be changed and stay shared; the shape of an array can, also of a
    read-only one.

    Args:
        signal (Document): The signal.

    Returns:
        Document: An equal signal.
    """
    twin = copy(signal)
    views = {name: value.view() for name, value in signal if isinstance(value, np.ndarray)}
    vars(twin).update(views)
    return twin


def same_signal(one: Stored[Document], other: Stored[Document]) -> bool:
    """Compare two reads of a signal, its arrays by every value.

    Args:
        one (Stored[Document]): A read.
        other (Stored[Document]): Another.

    Returns:
        bool: Whether type, id, version, extensions and every field are equal; two missing
            values are.
    """
    around = [read.model_copy(update={"document": None}) for read in (one, other)]
    fields, others = dict(one.document), dict(other.document)
    return (
        around[0] == around[1]
        and type(one.document) is type(other.document)
        and all(
            np.array_equal(value, others[name], equal_nan=True)
            if isinstance(value, np.ndarray)
            else value == others[name]
            for name, value in fields.items()
        )
    )


def remember_stored_signals(patch: pytest.MonkeyPatch) -> None:
    """Let a large stored envelope be parsed, checked and read as a signal once.

    Args:
        patch (pytest.MonkeyPatch): Undoes the memo.

    A parsed body is handed out as a copy, because its lists can be changed. So are the
    extensions of a signal and its array objects. A signal that a migration changed is read anew
    each time, because what a migration does is not in the key.
    """
    bodies: Rechecked[Envelope] = Rechecked(KEPT_SIGNALS)
    checked: Rechecked[None] = Rechecked(16 * KEPT_SIGNALS)
    documents: Rechecked[Stored[Document]] = Rechecked(KEPT_SIGNALS, same=same_signal)
    parse, check, read = io.read_envelope, store.check_envelope, store.read_stored

    def read_envelope(raw: bytes) -> Envelope:
        if len(raw) < LARGE_BYTES:
            return parse(raw)
        held = bodies.answer((_digest(raw),), (), lambda: parse(raw))
        body = {key: copied(item) for key, item in held.body.items()}
        return held.model_copy(update={"body": body})

    def check_envelope(raw: bytes, content_id: str) -> None:
        if len(raw) < LARGE_BYTES:
            check(raw, content_id)
            return
        checked.answer((content_id, _digest(raw)), (), lambda: check(raw, content_id))

    def read_stored[D: Document](
        model: type[D], raw: bytes, registry: Registry, content_id: str
    ) -> Stored[D]:
        if len(raw) < LARGE_BYTES or model not in IMMUTABLE_SIGNALS:
            return read(model, raw, registry, content_id)
        found = documents.answer(
            (id(model), id(registry), content_id, _digest(raw)),
            (model, registry),
            lambda: read(model, raw, registry, content_id),
        )
        if found.migrated:
            return read(model, raw, registry, content_id)
        extensions = {key: copied(item) for key, item in found.extensions.items()}
        own = {"document": with_own_arrays(found.document), "extensions": extensions}
        return cast("Stored[D]", found.model_copy(update=own))

    for module in (io, store, document_index, snapshots):
        patch.setattr(module, "read_envelope", read_envelope)
    for module in (store, snapshots):
        patch.setattr(module, "check_envelope", check_envelope)
    patch.setattr(store, "read_stored", read_stored)


class Contents:
    """Numbers for the contents of frozen objects: equal contents have one number.

    The content of an object is its ``repr``, which names its type and writes every field and
    every double in full. A number is never given to a second content, also after the memo
    dropped the first: a content asked for again then has a new number and is worked out again.
    """

    def __init__(self) -> None:
        """Start without any content."""
        self._unused = itertools.count()
        self._numbers: Kept[int] = Kept(16 * KEPT_MODELS)
        self._known: Kept[int] = Kept(16 * KEPT_MODELS)
        self._models: Kept[Key] = Kept()

    def of(self, part: BaseModel) -> int:
        """Give the number of the content of a frozen object.

        Args:
            part (BaseModel): A component, a tie or a site.

        Returns:
            int: The same number for every object of this type and these field values.
        """
        return self._known.answer(
            (id(part),),
            (part,),
            lambda: self._numbers.answer((repr(part),), (), lambda: next(self._unused)),
        )

    def of_model(self, model: FitModel) -> Key:
        """Name a model by the contents of its components and ties, which are all it holds.

        Args:
            model (FitModel): The model.

        Returns:
            Key: Equal for two models of equal components and ties in the same order.
        """
        return self._models.answer(
            (id(model),),
            (model,),
            lambda: (len(model.components), *map(self.of, (*model.components, *model.ties))),
        )


type MapOf = Callable[[Doublet | Sextet], SiteMap]


def _map_once(site_map: MapOf, contents: Contents) -> MapOf:
    """Let one name of `spectrafit.model.mossbauer.site_map` answer an equal site once.

    Args:
        site_map (MapOf): The function behind the name.
        contents (Contents): Tells equal sites apart from others.

    Returns:
        MapOf: The same function with a memo.
    """
    maps: Rechecked[SiteMap] = Rechecked()

    def map_of(site: Doublet | Sextet) -> SiteMap:
        return maps.answer((contents.of(site),), (site,), lambda: site_map(site))

    return map_of


def remember_ties(patch: pytest.MonkeyPatch, contents: Contents) -> None:
    """Let the parameters and ties of a model and the map of a site be worked out once.

    Args:
        patch (pytest.MonkeyPatch): Undoes the memo.
        contents (Contents): Tells equal models apart from others.
    """
    ordered, terms = components.ordered_ties, components.tie_terms
    listed = components.parameter_specs
    names: Rechecked[tuple[tuple[str, ParameterSpec], ...]] = Rechecked()
    orders: Rechecked[tuple[AnyTie, ...]] = Rechecked()
    read: Rechecked[TieTerms] = Rechecked(16 * KEPT_MODELS)

    def parameter_specs(model: FitModel) -> tuple[tuple[str, ParameterSpec], ...]:
        return names.answer(contents.of_model(model), (model,), lambda: listed(model))

    def ordered_ties(model: FitModel) -> tuple[AnyTie, ...]:
        return orders.answer(contents.of_model(model), (model,), lambda: ordered(model))

    def tie_terms(model: FitModel, tie: AnyTie) -> TieTerms:
        return read.answer(
            (contents.of(tie), *contents.of_model(model)), (model, tie), lambda: terms(model, tie)
        )

    patch.setattr(components, "parameter_specs", parameter_specs)
    patch.setattr(components, "ordered_ties", ordered_ties)
    patch.setattr(components, "tie_terms", tie_terms)
    for module in (mossbauer, mossbauer_sites):
        patch.setattr(module, "site_map", _map_once(module.site_map, contents))


def remember_models(patch: pytest.MonkeyPatch, contents: Contents) -> None:
    """Let the lowering of Moessbauer sites and the lint of a model be worked out once.

    Args:
        patch (pytest.MonkeyPatch): Undoes the memo.
        contents (Contents): Tells equal models apart from others.
    """
    lower, lint = MossbauerModel.fit_model, run.lint_model
    lowered: Rechecked[FitModel] = Rechecked()
    linted: Rechecked[IdentifiabilityLint] = Rechecked()

    def fit_model(self: MossbauerModel) -> FitModel:
        key = (repr(self.baseline), *map(contents.of, self.sites))
        return lowered.answer(key, (self,), lambda: lower(self))

    def lint_model(model: FitModel, axis: Sequence[float]) -> IdentifiabilityLint:
        key = (_bits(tuple(axis)), *contents.of_model(model))
        return linted.answer(key, (model,), lambda: lint(model, axis))

    patch.setattr(MossbauerModel, "fit_model", fit_model)
    patch.setattr(run, "lint_model", lint_model)


_CHANGEABLE: Final = (BaseModel, dict, list)
_NUMBERS: Final = TypeAdapter(list[float])


def _bits(numbers: tuple[float, ...] | list[float] | list[list[float]]) -> bytes:
    """Give the binary form of a list of numbers.

    Args:
        numbers (tuple[float, ...] | list[float] | list[list[float]]): The numbers.

    Returns:
        bytes: It tells neighbouring doubles apart, and ``0.0`` from ``-0.0`` as ``==`` does not.
    """
    return marshal.dumps(numbers, _BINARY_FLOATS_NO_REFERENCES)


def own_copy[P: BaseModel](part: P) -> P:
    """Copy one of core's objects with every object, list and dictionary inside it.

    ``model_copy(deep=True)`` does the same in several times the time.

    Args:
        part (P): A graph or a part of one.

    Returns:
        P: An equal object that shares nothing changeable with it.
    """

    def copy_of(value: object) -> object:
        if isinstance(value, BaseModel):
            return own_copy(value)
        if isinstance(value, dict):
            return {key: copy_of(item) for key, item in value.items()}
        return [*map(copy_of, value)] if isinstance(value, list) else value

    inside = {name: copy_of(value) for name, value in part if isinstance(value, _CHANGEABLE)}
    return part.model_copy(update=inside)


def remember_wire_texts(patch: pytest.MonkeyPatch, contents: Contents) -> None:
    """Let the graph of a model and the axis of a spectrum be made and checked for core once.

    Core's graph and measurement can be changed, so each call gets its own copy, and the texts
    core reads are remembered by what the objects hold at the call.

    Args:
        patch (pytest.MonkeyPatch): Undoes the memo.
        contents (Contents): Tells equal models apart from others.
    """
    to_graph, abscissa, evaluated = (
        _core.to_graph,
        _core.abscissa_measurement,
        spectrafit_core.evaluate,
    )
    graphs: Rechecked[FitGraph] = Rechecked()
    checked: Rechecked[str] = Rechecked()
    axes: Rechecked[MeasurementData] = Rechecked(2)
    axis_texts: Kept[str] = Kept(2)
    compiled = import_module("spectrafit_core._core")

    def graph_of(model: FitModel, values: Mapping[str, float] | None = None) -> FitGraph:
        if values is not None:
            return to_graph(model, values)
        held = graphs.answer(contents.of_model(model), (model,), lambda: to_graph(model))
        return own_copy(held)

    def axis_of(data: FitData) -> MeasurementData:
        about = (data.x, data.y, data.sigma, data.masked)
        held = axes.answer(tuple(map(id, about)), about, lambda: abscissa(data))
        points = [[*point] if isinstance(point, list) else point for point in held.x]
        return held.model_copy(update={"x": points, "y": [*held.y]})

    def evaluate(
        graph: FitGraph,
        params: Mapping[str, object],
        data: MeasurementData,
        *,
        dataset: int | None = None,
    ) -> np.ndarray:
        more = data.model_fields_set - {"x", "y", "sigma"}
        if more or data.sigma is not None or dataset is not None:
            return evaluated(graph, params, data, dataset=dataset)
        text = graph.model_dump_json()
        accepted = checked.answer(
            (text,), (), lambda: FitGraph.model_validate(graph).model_dump_json()
        )
        axis = axis_texts.answer(
            (_bits(data.x), _bits(data.y)), (), lambda: dump_measurement_json(data)
        )
        payload = compiled.evaluate(accepted, _dump_params_json(params), axis)
        return np.asarray(_NUMBERS.validate_json(payload), dtype=float)

    patch.setattr(_core, "to_graph", graph_of)
    patch.setattr(_core, "abscissa_measurement", axis_of)
    patch.setattr(spectrafit_core, "evaluate", evaluate)


def remember_fit_parts(patch: pytest.MonkeyPatch) -> None:
    """Let every part of a fit that depends on the model and the axis alone be worked out once.

    Args:
        patch (pytest.MonkeyPatch): Undoes the memo.
    """
    contents = Contents()
    remember_ties(patch, contents)
    remember_models(patch, contents)
    remember_wire_texts(patch, contents)
