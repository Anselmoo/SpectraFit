"""Every derived map says how it was made, in the text its operation digest is taken from.

A map that a processing step made names its operation and the digest of it. The digest alone tells
nobody which window, step or dark frame was used, so the parameters stand beside it as canonical
JSON in the metadata item ``map_definition``.

`MADE` has one example per operation. `scanned` reads the source of the package, so a new place
that makes a map without its definition fails here before anybody writes an example for it.
"""

import ast
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from tests.image_fixtures import Array, image
from tests.test_rixs_module import plane_of

import spectrafit
from spectrafit.errors import SchemaError
from spectrafit.fitting.map_fit import pixel_signal
from spectrafit.modules.flat_field import FlatField, FlatFieldDefinition, flat_field
from spectrafit.modules.line_straighten import LineSearch, LineShape, fit_line_shape, straighten
from spectrafit.modules.map_definition import derived_by
from spectrafit.modules.map_export import map_to_long, map_to_nexus
from spectrafit.modules.map_reduce import BlockBin, MapReduction, bin_map, reduce_map
from spectrafit.modules.rixs_map import (
    AxisWindow,
    ElasticWindow,
    EnergyTransfer,
    MapCut,
    Normalise,
    PathCut,
    cut_map,
    cut_path,
    energy_transfer_map,
    normalise_map,
)
from spectrafit.prep.base import PrepInputError, merge_annotations
from spectrafit.project import Metadata, content_hash
from spectrafit.project.hashing import ContentHash, recorded_plan_hash
from spectrafit.project.maps import SignalMap
from spectrafit.project.metadata import (
    COUNTS_DECLARATION,
    CUT_DEFINITION,
    MAP_DEFINITION,
    REDUCTION_DEFINITION,
    MetaItem,
    Note,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.schema import canonical_json, dump_body, read_stored
from tools.step_parameters import DEFINITION, DEFINITIONS, breaking_changes, parameters_schema

_SOURCE: Final = Path(spectrafit.__file__).parent
_SPECTRA: Final = frozenset({"rixs_cut", "rixs_path_cut", "map_reduce"})
_READERS: Final = frozenset({"read_detector_map"})
_SECRET: Final = "private-folder"  # noqa: S105  # part of a path, to look for in the stored text
_SAMPLE: Final = MetaItem(key="sample", value="powder", source="user")
_STALE: Final = MetaItem(key=MAP_DEFINITION, value='{"of":"the parent"}', source="reader_derived")
_NOTE: Final = Note(text="kept", source="user")
_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _with_items(plane: SignalMap, *items: MetaItem) -> SignalMap:
    # the same map with a sample, a note and these items
    metadata = Metadata.of(items=(_SAMPLE, *items), notes=(_NOTE,))
    return SignalMap.model_validate({**dict(plane), "metadata": metadata})


def _rixs() -> SignalMap:
    incident, emission = 100.0 + np.arange(4.0), 95.0 + 0.5 * np.arange(20.0)
    values = np.random.default_rng(71).uniform(50.0, 90.0, (4, 20))
    return _with_items(plane_of(incident, emission, values, np.sqrt(values)))


def _frame(name: str, level: float) -> SignalMap:
    noise: Array = np.random.default_rng(int(level)).normal(0.0, 1.0, (4, 6))
    frame = image(level + noise, sigma=np.ones((4, 6)), path=f"{_SECRET}/{name}.dat")
    return _with_items(frame)


_RAW: Final = _frame("raw", 60.0)
_DARK: Final = _frame("dark", 10.0)
_FLAT: Final = _frame("flat", 110.0)
_SHAPE: Final = LineShape(source=content_hash(_FLAT), origin=1.5, coefficients=(2.0, 0.3, 0.01))

MADE: Final[dict[str, tuple[SignalMap, tuple[SignalMap, ...], BaseModel]]] = {
    "rixs_energy_transfer": (
        energy_transfer_map(_rixs(), EnergyTransfer(step=0.7, lo=-1.0, hi=4.0)).map,
        (_rixs(),),
        EnergyTransfer(step=0.7, lo=-1.0, hi=4.0),
    ),
    "rixs_normalise": (
        normalise_map(_rixs(), Normalise(window=AxisWindow(lo=96.0, hi=99.0))).map,
        (_rixs(),),
        Normalise(window=AxisWindow(lo=96.0, hi=99.0)),
    ),
    "map_bin": (
        bin_map(_RAW, BlockBin(pixels=2, points=3)).map,
        (_RAW,),
        BlockBin(pixels=2, points=3),
    ),
    "flat_field": (
        flat_field(_RAW, _DARK, _FLAT, step=FlatField(near_sigmas=7.0)).map,
        (_RAW, _DARK, _FLAT),
        FlatFieldDefinition(near_sigmas=7.0, dark=content_hash(_DARK), flat=content_hash(_FLAT)),
    ),
    "straighten_line": (
        straighten(_RAW, _SHAPE).map,
        (_RAW, _FLAT),
        LineShape(source=content_hash(_FLAT), origin=1.5, coefficients=(2.0, 0.3, 0.01)),
    ),
}
"""Per operation a map it made, the maps it used in order, and what the map must say."""


def _text(metadata: Metadata, key: str = MAP_DEFINITION) -> str:
    item = metadata.get(key)
    assert item is not None
    assert (item.source, item.unit) == ("reader_derived", None)
    assert isinstance(item.value, str)
    return item.value


def test_every_operation_has_an_example() -> None:
    assert MADE.keys() == DEFINITIONS.keys() - _SPECTRA - _READERS


@pytest.mark.parametrize("kind", MADE)
def test_the_stored_text_gives_the_operation_digest(kind: str) -> None:
    made, used, definition = MADE[kind]
    text = _text(made.metadata)
    assert made.operation is not None
    assert made.operation.name == kind
    assert recorded_plan_hash(kind, text) == made.operation.digest
    assert text.encode() == canonical_json(json.loads(text))
    assert type(definition) is DEFINITIONS[kind]
    assert DEFINITIONS[kind].model_validate_json(text) == definition
    assert json.loads(text).keys() == DEFINITIONS[kind].model_fields.keys(), "defaults included"
    assert made.parents == tuple(content_hash(document) for document in used)


@pytest.mark.parametrize("kind", MADE)
def test_the_definition_joins_the_metadata_of_the_map(kind: str) -> None:
    made, _, _ = MADE[kind]
    assert {item.key for item in made.metadata.items} == {"sample", MAP_DEFINITION}
    assert made.metadata.notes == (_NOTE,)
    again = SignalMap.model_validate(dump_body(made))
    assert (content_hash(again), again.metadata) == (content_hash(made), made.metadata)


@pytest.mark.parametrize("kind", MADE)
def test_no_path_enters_a_definition(kind: str) -> None:
    text = _text(MADE[kind][0].metadata)
    assert _SECRET not in text
    assert "maps/" not in text


def _free_strings(node: JsonValue, place: str = "") -> Iterator[str]:
    # every string in a schema that is no fixed word and has no pattern
    if isinstance(node, list):
        for number, item in enumerate(node):
            yield from _free_strings(item, f"{place}/{number}")
    if isinstance(node, dict):
        if node.get("type") == "string" and not {"const", "enum", "pattern"} & node.keys():
            yield place
        for key, value in node.items():
            yield from _free_strings(value, f"{place}/{key}")


@pytest.mark.parametrize("kind", DEFINITIONS)
def test_free_text_can_enter_through_few_fields_only(kind: str) -> None:
    """A path, a name or a message needs such a field; a line that can be used has no warning.

    A read definition names columns of the file and the unit the user gave.
    """
    columns = ("flux_column/anyOf/0", "incident_column", "step_column", "value_unit")
    allowed = {
        "straighten_line": ["/$defs/ImageWarning/properties/message"],
        "read_detector_map": [
            *(f"/$defs/DetectorTableOptions/properties/{column}" for column in columns),
            "/$defs/TableFormat/properties/comment_prefix",
        ],
    }
    found = sorted(_free_strings(parameters_schema(DEFINITIONS[kind])))
    assert found == allowed.get(kind, [])


def test_a_fitted_line_gives_no_message_to_the_definition() -> None:
    line = 2.0 + 900.0 * np.exp(-0.5 * ((np.arange(30.0) - 14.0) / 1.5) ** 2) * np.ones((5, 1))
    plane = image(line, sigma=np.sqrt(line))
    shape = fit_line_shape(plane, LineSearch(lo=8.0, hi=20.0, width=1.5))
    made = straighten(plane, shape).map
    said = LineShape.model_validate_json(_text(made.metadata))
    assert (said, said.warnings, len(said.centres)) == (shape, (), 5)
    few = image(line[:2], sigma=np.sqrt(line[:2]))
    refused = fit_line_shape(few, LineSearch(lo=8.0, hi=20.0, width=1.5))
    assert refused.warnings != ()
    with pytest.raises(PrepInputError, match="no coefficients"):
        straighten(few, refused)


def test_a_chain_keeps_one_definition_per_map() -> None:
    first = normalise_map(_rixs(), Normalise(window=ElasticWindow(half_width=2.0))).map
    second = energy_transfer_map(first, EnergyTransfer(step=1.0)).map
    assert second.parents == (content_hash(first),)
    assert Normalise.model_validate_json(_text(first.metadata)).divisor == "max"
    assert EnergyTransfer.model_validate_json(_text(second.metadata)).step == 1.0


def test_a_map_replaces_the_definition_and_its_spectra_carry_it_on() -> None:
    """In a spectrum the item still says how the map was made that it comes from."""
    first = energy_transfer_map(_with_items(_rixs(), COUNTS_DECLARATION), EnergyTransfer(step=1.0))
    plane = normalise_map(first.map, Normalise(window=ElasticWindow(half_width=2.0))).map
    made = plane.metadata.get(MAP_DEFINITION)
    assert made is not None
    assert plane.metadata.items == (made, _SAMPLE)
    assert made.value == '{"divisor":"max","window":{"half_width":2,"kind":"elastic"}}'
    row = MapCut(held="incident_energy", at=101.0)
    path = PathCut(vertices=((100.0, 2.0), (102.0, 2.0)), n_samples=3)
    whole = MapReduction(over="pixels", combine="mean")
    for signal, key, definition in (
        (cut_map(plane, row).signal, CUT_DEFINITION, row),
        (cut_path(plane, path).signal, CUT_DEFINITION, path),
        (reduce_map(plane, whole).signal, REDUCTION_DEFINITION, whole),
    ):
        text = _text(signal.metadata, key)
        assert text == canonical_json(definition.model_dump(mode="json")).decode()
        assert recorded_plan_hash(signal.operation.name, text) == signal.operation.digest
        assert signal.operation.name in _SPECTRA
        assert {item.key for item in signal.metadata.items} == {key, MAP_DEFINITION, "sample"}
        assert signal.metadata.get(MAP_DEFINITION) == made
    assert pixel_signal(plane, 1).metadata == plane.metadata


def test_the_frames_of_a_correction_have_their_roles() -> None:
    """Dark and flat enter in different ways, and the order of the parents is no name."""
    said = FlatFieldDefinition.model_validate_json(_text(MADE["flat_field"][0].metadata))
    assert (said.dark, said.flat) == (content_hash(_DARK), content_hash(_FLAT))


def test_a_shape_from_the_image_itself_adds_no_parent() -> None:
    own = _SHAPE.model_copy(update={"source": content_hash(_RAW)})
    assert straighten(_RAW, own).map.parents == (content_hash(_RAW),)


def _made_again(parents: tuple[SignalMap, ...], kind: str, text: str) -> ContentHash:
    # carry an operation out again from what is stored: its parents, its name and its definition
    first, by_id = parents[0], {content_hash(parent): parent for parent in parents}
    match kind:
        case "rixs_energy_transfer":
            return energy_transfer_map(first, EnergyTransfer.model_validate_json(text)).content_id
        case "rixs_normalise":
            return normalise_map(first, Normalise.model_validate_json(text)).content_id
        case "map_bin":
            return bin_map(first, BlockBin.model_validate_json(text)).content_id
        case "flat_field":
            said = FlatFieldDefinition.model_validate_json(text)
            step = FlatField(near_sigmas=said.near_sigmas)
            return flat_field(first, by_id[said.dark], by_id[said.flat], step=step).content_id
        case "straighten_line":
            return straighten(first, LineShape.model_validate_json(text)).content_id
        case _:
            pytest.fail(f"{kind} has no way to be made again")


@pytest.mark.parametrize("kind", MADE)
def test_the_stored_map_and_its_parents_are_enough_to_make_it_again(kind: str) -> None:
    """The maps and the text go through their stored form; nothing else is known here."""
    made, used, _ = MADE[kind]
    stored = SignalMap.model_validate(dump_body(made))
    kept = {content_hash(parent): SignalMap.model_validate(dump_body(parent)) for parent in used}
    parents = tuple(kept[name] for name in stored.parents)
    assert stored.operation is not None
    text = _text(stored.metadata)
    assert _made_again(parents, stored.operation.name, text) == content_hash(made)


def _changed(plane: SignalMap, *items: MetaItem) -> SignalMap:
    return SignalMap.model_validate({**dict(plane), "metadata": Metadata.of(items=items)})


def test_a_derived_map_needs_its_definition_and_a_read_map_has_none() -> None:
    made = MADE["map_bin"][0]
    definition = made.metadata.get(MAP_DEFINITION)
    assert definition is not None
    differing = _STALE.model_copy(update={"key": f"{MAP_DEFINITION}[*]"})
    assert _changed(made, definition).metadata.items == (definition,)
    for items in ((), (_SAMPLE,), (differing,)):
        with pytest.raises(ValidationError, match="a derived map needs the item 'map_definition'"):
            _changed(made, *items)
    assert _changed(_RAW, _SAMPLE).metadata.items == (_SAMPLE,)
    for item in (definition, differing):
        with pytest.raises(ValidationError, match="a map read from a file has no 'map_definition'"):
            _changed(_RAW, item)


def test_a_stored_map_without_its_definition_says_what_to_do() -> None:
    """Such a map comes from an older version; its schema would not help the user."""
    body = dump_body(MADE["map_bin"][0])
    body["metadata"] = {}
    raw = canonical_json({"schema_version": "1-0-0", "doc_type": "signal_map", "body": body})
    with pytest.raises(SchemaError) as caught:
        read_stored(SignalMap, raw, REGISTRY, "sha256:" + hashlib.sha256(raw).hexdigest())
    assert str(caught.value).endswith(
        "a derived map needs the item 'map_definition' with its parameters. "
        "Next step: make the map again from its parents."
    )


def test_the_stored_words_and_texts_stay() -> None:
    """The keys and the texts are written out here: stored projects hold them so.

    The text of ``read_definition`` stands in tests/test_detector_map.py.
    """
    row = MapCut(held="incident_energy", at=101.0)
    whole = MapReduction(over="axis", combine="mean")
    documents = (
        MADE["map_bin"][0],
        cut_map(_rixs(), row).signal,
        reduce_map(_rixs(), whole).signal,
    )
    stored = [
        (item.key, item.value)
        for document in documents
        for item in document.metadata.items
        if item.key.endswith("_definition")
    ]
    assert stored == [
        ("map_definition", '{"combine":"mean","pixels":2,"points":3}'),
        (
            "cut_definition",
            (
                '{"at":101,"combine":"mean","held":"incident_energy","over_transfer":false,'
                '"width":0}'
            ),
        ),
        ("reduction_definition", '{"combine":"mean","over":"axis"}'),
    ]


def test_merged_cuts_keep_the_definitions_of_all() -> None:
    """Averaged again with a third cut, the text is still a row of JSON objects."""
    cuts = [cut_map(_rixs(), MapCut(held="incident_energy", at=at)).signal for at in (101.0, 102.0)]
    ids = tuple(content_hash(cut) for cut in cuts)
    items = merge_annotations(ids, cuts)[1].items
    merged = cuts[0].model_copy(update={"metadata": Metadata.of(items=items)})
    again = merge_annotations((content_hash(merged), ids[0]), (merged, cuts[0]))
    item = again[1].get("cut_definition[*]")
    assert item is not None
    texts = [_text(cut.metadata, "cut_definition") for cut in cuts]
    assert item.value == ", ".join((*texts, texts[0]))


def test_the_exports_of_a_derived_map_are_written_and_name_it() -> None:
    """Neither export has metadata; both name the content id, which leads to the definition."""
    for made, _, _ in MADE.values():
        assert map_to_long(made).startswith(f"# map {content_hash(made)}\n")
        assert content_hash(made).encode() in map_to_nexus(made)


_NUMBERS: Final = st.floats(allow_nan=False, allow_infinity=False)


@given(_NUMBERS, st.lists(_NUMBERS, min_size=2, max_size=3), st.sampled_from(["a[*]", "zz"]))
def test_any_parameters_give_text_and_digest_of_one_piece(
    origin: float, coefficients: list[float], key: str
) -> None:
    shape = LineShape(source=content_hash(_RAW), origin=origin, coefficients=tuple(coefficients))
    other = MetaItem(key=key, value=1, source="user")
    made = derived_by("straighten_line", shape, Metadata.of(items=(other, _STALE)))
    text = _text(made.metadata)
    assert recorded_plan_hash("straighten_line", text) == made.operation.digest
    assert LineShape.model_validate_json(text) == shape
    assert made.metadata.get(key) == other
    assert len(made.metadata.items) == 2


def _name(node: ast.expr) -> str:
    return node.id if isinstance(node, ast.Name) else ""


def _derivations(function: ast.AST) -> dict[str, str]:
    # variable -> kind, for each `x = derived_by("kind", ...)`
    return {
        _name(node.targets[0]): str(node.value.args[0].value)
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and _name(node.value.func) == "derived_by"
        and node.value.args
        and isinstance(node.value.args[0], ast.Constant)
    }


def _part(call: ast.Call, field: str) -> str:
    # the variable whose attribute of the same name is passed as this field, or ""
    for keyword in call.keywords:
        value = keyword.value
        if keyword.arg == field and isinstance(value, ast.Attribute) and value.attr == field:
            return _name(value.value)
    return ""


def _is_read(call: ast.Call) -> bool:
    # a map read from a file has a source and nothing that a derived one has
    fields = {keyword.arg for keyword in call.keywords}
    return "source" in fields and not fields & {None, "parents", "operation"}


def _kinds_by_call(tree: ast.Module) -> dict[ast.Call, str]:
    # each derived map with the kind its operation and its metadata come from, or ""
    found: dict[ast.Call, str] = {}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and _name(call.func) == "SignalMap" and not _is_read(call):
            found[call] = ""
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef):
            by = _derivations(function)
            for call in found.keys() & set(ast.walk(function)):
                if _part(call, "operation") == _part(call, "metadata"):
                    found[call] = by.get(_part(call, "operation"), "")
    return found


def _side_doors(tree: ast.Module) -> Iterator[str]:
    # another name of the class, and its class methods, which make a map from a dictionary
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.name == "SignalMap" and node.asname is not None:
            yield f"SignalMap has another name: {node.asname}"
        if (
            isinstance(node, ast.Attribute)
            and _name(node.value) == "SignalMap"
            and node.attr.startswith("model_")
        ):
            yield f"line {node.lineno}: SignalMap.{node.attr}"


def scanned(source: str) -> tuple[list[str], list[str]]:
    """Find the maps that a module derives.

    Args:
        source (str): The text of the module.

    Returns:
        tuple[list[str], list[str]]: The kinds of the derived maps, and one line per place that
            makes a map in a way that can lose its definition.
    """
    tree = ast.parse(source)
    calls = _kinds_by_call(tree)
    lost = [f"line {c.lineno}: a derived map without derived_by" for c, k in calls.items() if not k]
    return [kind for kind in calls.values() if kind], [*lost, *_side_doors(tree)]


@pytest.mark.structural
def test_every_place_that_makes_a_map_writes_its_definition() -> None:
    kinds: list[str] = []
    home = _SOURCE / "project" / "maps.py"  # its methods validate a stored body again
    for path in sorted(set(_SOURCE.rglob("*.py")) - {home}):
        found, faults = scanned(path.read_text(encoding="utf-8"))
        assert faults == [], path
        kinds += found
    assert sorted(kinds) == sorted(MADE)


_GOOD: Final = """
def make(plane, step):
    by = derived_by("new", step, plane.metadata)
    return SignalMap(parents=(1,), operation=by.operation, metadata=by.metadata, axis=plane.axis)
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("metadata=by.metadata, ", ""),
        ("metadata=by.metadata", "metadata=plane.metadata"),
        ("operation=by.operation", "operation=operation_from('new', step)"),
        ("operation=by.operation, metadata=by.metadata", "**fields"),
        ('derived_by("new", step, plane.metadata)', "other(step)"),
        ("SignalMap(parents", "SignalMap.model_validate(parents"),
        ("\ndef make", "\nfrom spectrafit.project.maps import SignalMap as Map\ndef make"),
    ],
)
@pytest.mark.structural
def test_a_new_operation_without_its_definition_is_found(old: str, new: str) -> None:
    assert scanned(_GOOD) == (["new"], [])
    assert old in _GOOD
    assert scanned(_GOOD.replace(old, new))[1] != []


@pytest.mark.parametrize("kind", DEFINITIONS)
def test_a_changed_field_of_a_definition_is_seen(kind: str) -> None:
    """Each field in turn: without it an earlier definition has a key nobody reads."""
    schemas = Path(__file__).resolve().parents[1] / "schemas" / "step-parameters.json"
    name = f"{kind}{DEFINITION}"
    earlier = _OBJECT.validate_python(json.loads(schemas.read_bytes())["steps"][name])
    now = parameters_schema(DEFINITIONS[kind])
    assert breaking_changes({name: earlier}, {name: now}) == ()
    fields = _OBJECT.validate_python(now["properties"])
    assert fields.keys() == DEFINITIONS[kind].model_fields.keys()
    for field in fields:
        fewer = {**now, "properties": {k: v for k, v in fields.items() if k != field}}
        found = breaking_changes({name: earlier}, {name: _OBJECT.validate_python(fewer)})
        assert any(f"{name} /properties/{field}: property removed" in text for text in found)
