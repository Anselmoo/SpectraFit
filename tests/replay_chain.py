"""Synthetic external data for the replay-artefact tests: two scans below a temporary data root.

External data are files outside the project, listed in a manifest and read in place
(`spectrafit.project.external_data`).

Two scans of the synthetic scenario G1 are written as column text below a temporary data
root, with a manifest and a hash catalog. Each is read with `read_columns`, stored, smoothed and
regridded; the two are then merged. `build_chain` returns what the tests need: the recipe of the
merged result, the raw entries that re-read its roots, the documents each step made, and the
store the lineage came from.
"""

import hashlib
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project.conditions import Condition
from spectrafit.project.external_data import ExternalFile
from spectrafit.project.hashing import content_hash
from spectrafit.project.recipe import Lineage, PlanStore, Recipe, Workspace, document_of, lineage_of
from spectrafit.project.step_list import RawEntry
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal, with_conditions
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.schema import Document
from spectrafit.steps import Step
from spectrafit.synthetic import scenario

MANIFEST_TEXT: Final = """schema = "spectrafit.data-manifest"
schema_version = "1"
root_env = "SPECTRAFIT_DATA_ROOT"

[[source]]
id = "synthetic"
path = "scans"
files = 3
bytes = 1
"""
"""A valid data manifest; the exporter copies these bytes, so the text is part of the test."""

SCANS: Final = ("scans/a.dat", "scans/b.dat")
UNUSED: Final = "scans/unused.dat"


class Chain(BaseModel):
    """What `build_chain` made.

    Attributes:
        data_root (Path): The temporary data root.
        manifest (Path): The manifest file, outside the freeze directory.
        freeze (Path): An empty directory for the artefact.
        catalog (dict[str, ExternalFile]): Every file of the data root, one the chain never reads.
        store (ObjectStore): Holds the roots and every step output.
        workspace (Workspace): The session that ran the steps, over the store and a plan store.
        recipe (Recipe): The recipe of the merged result.
        lineage (Lineage): The recipe with the content id of every step output, as stored.
        raw (tuple[RawEntry, ...]): One entry per root of the recipe, in root order.
        root_ids (tuple[str, ...]): Content id of each root, as stored.
        outputs (tuple[Document, ...]): The document each step made, in step order.
        output_ids (tuple[str, ...]): Content id of each output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_root: Path
    manifest: Path
    freeze: Path
    catalog: dict[str, ExternalFile]
    store: ObjectStore
    workspace: Workspace
    recipe: Recipe
    lineage: Lineage
    raw: tuple[RawEntry, ...]
    root_ids: tuple[str, ...]
    outputs: tuple[Document, ...]
    output_ids: tuple[str, ...]


def independent_lineage(chain: Chain) -> Lineage:
    """The lineage of the first three steps of a chain: two independent chains of steps.

    Steps 0 and 1 smooth and regrid the first scan, step 2 smooths the second, which no other
    step reads. The result is the output of step 2, so steps 0 and 1 are not on its path.

    Args:
        chain (Chain): The synthetic chain.

    Returns:
        Lineage: The recipe of the three steps with the content id of each output.
    """
    recipe = Recipe(roots=chain.recipe.roots, steps=chain.recipe.steps[:3])
    return Lineage(recipe=recipe, step_outputs=chain.output_ids[:3])


def column_options() -> ColumnsOptions:
    """Options for the scans: axis, value and sigma columns, in eV and arbitrary units.

    Returns:
        ColumnsOptions: Column 0 is the axis, 1 the values, 2 their sigma.
    """
    return ColumnsOptions(axis_unit="eV", value_unit="a.u.", value_indices=(1,), sigma_indices=(2,))


def read_entry(entry: RawEntry, data: bytes) -> RawSignal:
    """Read one raw entry with the columns reader, the way a door's adapter would.

    Args:
        entry (RawEntry): Names the options, the source path and the signal.
        data (bytes): The verified file bytes.

    Returns:
        RawSignal: The signal the entry selects.
    """
    options = ColumnsOptions.model_validate(entry.options)
    return read_columns(data, path=entry.source_path, options=options).signals[entry.signal]


def _scan_text(replicate: int, scale: float = 1.0) -> bytes:
    signal = scenario("G1", replicate=replicate)
    rows = (
        f"{axis!r} {value * scale!r} {sigma * scale!r}"
        for axis, value, sigma in zip(signal.axis, signal.values, signal.sigma, strict=True)
    )
    return ("# synthetic scan\n" + "\n".join(rows) + "\n").encode()


def _entry(relative: str, source: str, conditions: tuple[Condition, ...]) -> RawEntry:
    entry = RawEntry(
        file=relative,
        source_path=source,
        reader="columns",
        options=column_options().model_dump(mode="json"),
        signal=0,
    )
    return entry.model_copy(update={"conditions": conditions}) if conditions else entry


def _step(workspace: Workspace, step: Step) -> tuple[Workspace, Document]:
    updated, output = workspace.run(step)
    return updated, document_of(output)


def build_chain(base: Path, scale: float = 1.0, conditions: tuple[Condition, ...] = ()) -> Chain:
    """Write the data root, read and prepare two scans, merge them and take the lineage.

    Args:
        base (Path): An empty temporary directory; ``external``, ``store``, ``plans`` and
            ``freeze`` are made below it, the manifest beside them.
        scale (float): Factor of the values and sigma of both scans; 1 by default.
        conditions (tuple[Condition, ...]): Read-time conditions each root joins through
            `with_conditions` before it is stored, and its raw entry carries; none by default.

    Returns:
        Chain: The data, the recipe and every document of the chain.
    """
    data_root = base / "external"
    (data_root / "scans").mkdir(parents=True)
    texts = {
        SCANS[0]: _scan_text(0, scale),
        SCANS[1]: _scan_text(1, scale),
        UNUSED: b"1 2 3\n4 5 6\n",
    }
    catalog: dict[str, ExternalFile] = {}
    for relative, data in texts.items():
        (data_root / relative).write_bytes(data)
        catalog[relative] = ExternalFile(
            path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
    manifest = base / "data-manifest.toml"
    manifest.write_bytes(MANIFEST_TEXT.encode())
    freeze = base / "freeze"
    freeze.mkdir()
    store = ObjectStore(root=base / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=base / "plans"))
    entries = tuple(
        _entry(relative, f"raw/{relative.rsplit('/', 1)[1]}", conditions) for relative in SCANS
    )
    regridded: list[str] = []
    root_ids: list[str] = []
    for entry in entries:
        root = with_conditions(read_entry(entry, texts[entry.file]), conditions)
        root_ids.append(store.put(root))
        workspace = workspace.with_document(root)
        workspace, smoothed = _step(
            workspace, Smooth(source=content_hash(root), method=MovingAverage(window=5))
        )
        workspace, gridded = _step(
            workspace,
            Regrid(
                source=content_hash(smoothed),
                method="linear",
                target=UniformAxis(start=5.0, stop=95.0, step=0.5),
            ),
        )
        regridded.append(content_hash(gridded))
    workspace, merged = _step(workspace, Merge(sources=tuple(regridded)))
    lineage = lineage_of(merged, workspace)
    assert isinstance(lineage, Lineage)
    outputs = tuple(workspace.fetch(content_id) for content_id in lineage.step_outputs)
    for document in outputs:
        store.put(document)
    assert workspace.plans is not None
    for step in workspace.steps.values():
        workspace.plans.put(step)  # kept, so a fresh session can resolve every operation
    stored = lineage_of(merged, Workspace(store=store, plans=workspace.plans))
    assert isinstance(stored, Lineage)
    assert stored == lineage  # the recipe of a fresh session over the store is the session's
    lineage = stored
    return Chain(
        data_root=data_root,
        manifest=manifest,
        freeze=freeze,
        catalog=catalog,
        store=store,
        workspace=workspace,
        recipe=lineage.recipe,
        lineage=lineage,
        raw=entries,
        root_ids=tuple(root_ids),
        outputs=outputs,
        output_ids=lineage.step_outputs,
    )
