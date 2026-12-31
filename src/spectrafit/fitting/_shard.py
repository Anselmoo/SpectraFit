"""A shard of a batch: the work one worker does, and what it returns.

A `Shard` is a list of `WorkItem`s that share models, settings and a stationarity tolerance.
`run_shard` fits them in order and returns one `ShardRow` for every item, always: a failure is a
row, never an abort. With ``halt_on_error`` the items after the first failure are not fitted;
they come back ``cancelled``, so no index is ever missing. The driver in `spectrafit.fitting.batch`
then decides the halt again over the whole batch in input order, so the table does not depend
on how the items were sharded.

A shard crosses a process boundary as JSON, to a pool worker or a Slurm array task. A work item
therefore keeps the spectrum as plain tuples: pydantic reads ``ser_json_inf_nan`` from the
model that is dumped, not from the models nested in it, so only fields of the work item itself
write a NaN at a masked point as the JSON constant ``NaN`` (a ``null`` would not read back). The
result travels as it is, through `FitResult.model_dump_json`. The request inside it still holds
the masked NaN, which that dump writes as ``null``; `FitData` reads a ``null`` at a masked index
back as NaN, so the result reads back and writes the same text again. The core adapter drops
the masked points before it calls the engine, so a masked item is fitted, and its
row is ``ok`` or ``warning``, like any other.

A worker process writes its `ShardResult` inside a `ResultFile`, which names the SHA-256 of
the shard bytes it read (`shard_digest`): the driver accepts the rows only for
the shard it wrote. `write_atomic` creates every file it writes with mode ``0o600``.
`shard_rows` makes the rows one at a time, so that a worker can record each in the run ledger
(`spectrafit.fitting._run_directory`) before the next fit, and takes the rows recorded before.
"""

import hashlib
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveFloat,
    TypeAdapter,
    model_validator,
)

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.engine_words import reworded
from spectrafit.fitting.run import fit_spectrum
from spectrafit.fitting.seed import PeakFinding, SpecPatch, apply_patches, propose, unmasked_xy
from spectrafit.fitting.types import (
    EngineWarning,
    FitData,
    FitRequest,
    FitResult,
    FitSettings,
    IdentifiabilityWarning,
    TrfSettings,
)
from spectrafit.model.background import DeclaredSubtraction
from spectrafit.model.components import FitModel
from spectrafit.project.identities import Digest, RunId, spec_key
from spectrafit.project.metadata import NoiseModel
from spectrafit.project.store import temporary_beside, write_new_file

_LOG = logging.getLogger(__name__)

type ItemStatus = Literal["ok", "warning", "failed", "cancelled", "lost"]
"""The closed set of per-item statuses."""

type SeedPolicy = Literal["template", "propose"]
"""How each item's start values are chosen: the template's as given, or seeded from the peaks of
the item's own spectrum (`spectrafit.fitting.seed.propose`)."""

LABEL_MAX: Final = 200
"""Most characters of an item label."""

RESULTS_FOLDER: Final = "results"
"""The result directory of a run directory: the only place a worker writes to."""

_FROZEN = ConfigDict(frozen=True, extra="forbid")

_OWNER_ONLY: Final = 0o600
"""The mode of every file `write_atomic` creates: read and write for the owner, nothing else."""

_JSON: Final = TypeAdapter(JsonValue)
"""Reads JSON text as a `JsonValue`; built once, since a type adapter is costly to make."""

_PATCHES: Final = TypeAdapter(tuple[SpecPatch, ...])
"""Writes a tuple of spec patches as JSON."""


def json_of(model: BaseModel) -> JsonValue:
    """Read a model back from its JSON text, where a NaN is null.

    Canonical JSON (RFC 8785) has no NaN, and ``model_dump(mode="json")`` would keep it.

    Args:
        model (BaseModel): The model.

    Returns:
        JsonValue: The JSON value of the model.
    """
    return _JSON.validate_json(model.model_dump_json())


def patches_digest(patches: Sequence[SpecPatch]) -> Digest | None:
    """Name a list of spec patches by the canonical JSON of its content.

    Args:
        patches (Sequence[SpecPatch]): The patches, in the order they are applied.

    Returns:
        Digest | None: A `SpecKey` of the patches; None for no patches, so that a run that
            changed nothing has nothing to name.
    """
    if not patches:
        return None
    spec: JsonValue = {
        "kind": "patches",
        "patches": _JSON.validate_json(_PATCHES.dump_json(tuple(patches))),
    }
    return spec_key(spec)


def model_digest(model: FitModel) -> Digest:
    """Name a model by the canonical JSON of its content.

    Args:
        model (FitModel): The model, with its start values and bounds.

    Returns:
        Digest: A `SpecKey` of the model.
    """
    return spec_key({"kind": "model", "model": json_of(model)})


def seed_patches(
    model: FitModel, data: FitData, seed_policy: SeedPolicy, finding: PeakFinding
) -> tuple[SpecPatch, ...]:
    """Seed a template for one spectrum, without fitting anything.

    The masked points are left out before the peaks are searched, so a glitch that the fit
    leaves out cannot seed a peak.

    Args:
        model (FitModel): The template.
        data (FitData): The spectrum.
        seed_policy (SeedPolicy): ``template`` gives no patches; ``propose`` seeds from the peaks.
        finding (PeakFinding): How to find the peaks.

    Returns:
        tuple[SpecPatch, ...]: The patches to apply to the template; empty under ``template``.

    Raises:
        SeedError: Under ``propose``, no peak is found or the template cannot be matched.
    """  # noqa: DOC502  # raised by propose
    if seed_policy == "template":
        return ()
    xs, ys = unmasked_xy(data)
    return propose(xs, ys, template=model, finding=finding).patches


def shard_path(directory: Path, number: int) -> Path:
    """Name the file of shard ``number`` in a run directory.

    Args:
        directory (Path): The run directory.
        number (int): The shard number, which is the array task id.

    Returns:
        Path: ``shard-<number>.json`` in the directory.
    """
    return directory.joinpath(f"shard-{number}").with_suffix(".json")


def result_path(directory: Path, number: int) -> Path:
    """Name the result file of shard ``number`` in a run directory.

    Args:
        directory (Path): The run directory.
        number (int): The shard number, which is the array task id.

    Returns:
        Path: ``results/result-<number>.json`` in the directory.
    """
    return directory.joinpath(RESULTS_FOLDER, f"result-{number}").with_suffix(".json")


def shard_digest(data: bytes) -> Digest:
    """Return the SHA-256 that binds a result file to the shard bytes it answers.

    Args:
        data (bytes): The bytes of a shard file, exactly as written or read.

    Returns:
        Digest: ``sha256:`` and the 64 lowercase hex digits of the SHA-256 of ``data``.
    """
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    """Write a file so that it appears whole or not at all, readable by its owner only.

    The bytes go to a hidden temporary file beside ``path`` and are renamed with `os.replace`,
    so a reader that finds the file finds all of it. The file is created with mode ``0o600``,
    and the rename keeps that mode. Both the worker and the Slurm executor write
    their files with this function.

    Args:
        path (Path): The final file.
        data (bytes): Its content.
    """
    temporary = temporary_beside(path)
    try:
        write_new_file(temporary, data, mode=_OWNER_ONLY)
        os.replace(temporary, path)  # noqa: PTH105  # the same call as the object store makes
    finally:
        temporary.unlink(missing_ok=True)


def halted_reason(index: int, label: str) -> str:
    """Return the reason of a row that was cancelled because an earlier item failed.

    Args:
        index (int): Input position of the item that failed first.
        label (str): Its label.

    Returns:
        str: ``halted after item <index> '<label>' failed (halt_on_error=True)``; the label is
            shown in its bounded repr.
    """
    return f"halted after item {index} {shorten(label)} failed (halt_on_error=True)"


def check_row(status: ItemStatus, reason: str | None, result: FitResult | None) -> None:
    """Check that a row's status matches its result and reason.

    ``ok`` has a result and no reason; ``warning`` has both; every other status has a reason and
    no result.

    Args:
        status (ItemStatus): The row's status.
        reason (str | None): The row's reason.
        result (FitResult | None): The row's result.

    Raises:
        ValueError: The status does not match the result and reason.
    """
    if status == "ok":
        if result is None or reason is not None:
            message = "an ok row has a result and no reason"
            raise ValueError(message)
    elif status == "warning":
        if result is None or reason is None:
            message = "a warning row has a result and a reason"
            raise ValueError(message)
    elif result is not None or reason is None:
        message = f"a {status} row has a reason and no result"
        raise ValueError(message)


def _undeclared(declaration: NoiseModel | DeclaredSubtraction | None) -> bool:
    """Tell whether an item leaves out a declaration, so that its JSON leaves the key out too.

    Args:
        declaration (NoiseModel | DeclaredSubtraction | None): The item's noise model or static
            subtraction.

    Returns:
        bool: True for no declaration.
    """
    return declaration is None


class WorkItem(BaseModel):
    """One spectrum of a shard, with the identity the driver gave it.

    Attributes:
        index (NonNegativeInt): Position in the batch's input order.
        label (str): The item's label, 1 to 200 characters.
        run_id (RunId): The run id of this item's row, made by the driver before dispatch.
        model_index (NonNegativeInt): Which of the shard's models the item is fitted with.
        x (tuple[float, ...]): Abscissa.
        y (tuple[float, ...]): Ordinate; NaN is legal at a masked index.
        sigma (tuple[float, ...] | None): Standard uncertainty of y, if given.
        masked (tuple[NonNegativeInt, ...]): Indices the fit leaves out.
        axis_unit (str): Unit of x, carried to the fit unchanged.
        value_unit (str): Unit of y and sigma, carried likewise.
        noise (NoiseModel | None): The declaration that y are counts, carried likewise; left out
            of the JSON when None.
        static_subtraction (DeclaredSubtraction | None): The background subtraction the data
            passed before, as declared; carried likewise and left out of the JSON when None.
    """

    # "constants" writes a NaN at a masked point as NaN; see the module docstring.
    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    index: NonNegativeInt
    label: str = Field(min_length=1, max_length=LABEL_MAX)
    run_id: RunId
    model_index: NonNegativeInt
    x: tuple[float, ...]
    y: tuple[float, ...]
    sigma: tuple[float, ...] | None = None
    masked: tuple[NonNegativeInt, ...] = ()
    axis_unit: str
    value_unit: str
    noise: NoiseModel | None = Field(default=None, exclude_if=_undeclared)
    static_subtraction: DeclaredSubtraction | None = Field(default=None, exclude_if=_undeclared)

    @model_validator(mode="after")
    def _check_data(self) -> Self:
        """Require that the arrays make a valid spectrum, so a bad shard fails when it is read.

        Returns:
            Self: The unchanged item.
        """
        self.fit_data()
        return self

    def fit_data(self) -> FitData:
        """Rebuild the spectrum.

        Returns:
            FitData: The validated spectrum of this item.
        """
        return FitData(
            x=self.x,
            y=self.y,
            sigma=self.sigma,
            masked=self.masked,
            axis_unit=self.axis_unit,
            value_unit=self.value_unit,
            noise=self.noise,
            static_subtraction=self.static_subtraction,
        )


def work_item(index: int, label: str, run_id: RunId, model_index: int, data: FitData) -> WorkItem:
    """Make the work item of one spectrum.

    Args:
        index (int): Position in the batch's input order.
        label (str): The item's label.
        run_id (RunId): The run id of the item's row.
        model_index (int): Which of the shard's models the item is fitted with.
        data (FitData): The spectrum.

    Returns:
        WorkItem: The item.
    """
    return WorkItem(
        index=index,
        label=label,
        run_id=run_id,
        model_index=model_index,
        x=data.x,
        y=data.y,
        sigma=data.sigma,
        masked=data.masked,
        axis_unit=data.axis_unit,
        value_unit=data.value_unit,
        noise=data.noise,
        static_subtraction=data.static_subtraction,
    )


class Shard(BaseModel):
    """The work of one worker: items that share models, settings and tolerance.

    Attributes:
        format (Literal[1]): The shard file format.
        models (tuple[FitModel, ...]): The models the items refer to by ``model_index``.
        items (tuple[WorkItem, ...]): The items, with strictly increasing indices.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values are chosen.
        finding (PeakFinding): How peaks are found when the policy is ``propose``.
        halt_on_error (bool): Stop fitting after the first failure in this shard.
        tau (PositiveFloat): Stationarity tolerance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    format: Literal[1] = 1
    models: tuple[FitModel, ...] = Field(min_length=1)
    items: tuple[WorkItem, ...] = Field(min_length=1)
    settings: FitSettings = TrfSettings()
    seed_policy: SeedPolicy = "template"
    finding: PeakFinding = PeakFinding()
    halt_on_error: bool = False
    tau: PositiveFloat = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_items(self) -> Self:
        """Require increasing indices and a model for every item.

        Returns:
            Self: The unchanged shard.

        Raises:
            ValueError: An index does not increase, or a model index is out of range.
        """
        indices = [item.index for item in self.items]
        if any(later <= earlier for earlier, later in pairwise(indices)):
            message = "item indices must increase strictly"
            raise ValueError(message)
        if any(item.model_index >= len(self.models) for item in self.items):
            message = f"a model index is outside the {len(self.models)} models of the shard"
            raise ValueError(message)
        return self


class ShardRow(BaseModel):
    """What a worker returns for one work item.

    Attributes:
        index (NonNegativeInt): The item's index.
        label (str): The item's label, as it was given; the driver checks it against its own.
        run_id (RunId): The item's run id, as it was given.
        status (ItemStatus): ``ok``, ``warning``, ``failed`` or ``cancelled``.
        reason (str | None): Why, unless ``ok``.
        result (FitResult | None): What `fit_spectrum` returned, for ``ok`` and ``warning``.
        patches (tuple[SpecPatch, ...]): The patches the item was seeded with, also when the
            fit that followed failed; empty under the ``template`` policy.
    """

    model_config = _FROZEN

    index: NonNegativeInt
    label: str = Field(min_length=1, max_length=LABEL_MAX)
    run_id: RunId
    status: ItemStatus
    reason: str | None = Field(default=None, min_length=1)
    result: FitResult | None = None
    patches: tuple[SpecPatch, ...] = ()

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        """Require the status to match the result and reason.

        Returns:
            Self: The unchanged row.
        """
        check_row(self.status, self.reason, self.result)
        return self


class ShardResult(BaseModel):
    """The rows of one finished shard, one per work item, in item order.

    Attributes:
        format (Literal[1]): The result file format.
        rows (tuple[ShardRow, ...]): The rows.
    """

    model_config = _FROZEN

    format: Literal[1] = 1
    rows: tuple[ShardRow, ...]


class ResultFile(BaseModel):
    """The content of ``result-<k>.json``: the rows of one shard, bound to that shard.

    A worker process writes this file; the driver reads the rows only if ``shard_sha256``
    equals the SHA-256 of the shard bytes the driver wrote or accepted for shard ``k``, so a
    result planted in the work directory, or one computed from a shard swapped while the job
    ran, is refused.

    Attributes:
        format (Literal[1]): The result file format.
        shard_sha256 (Digest): `shard_digest` of the shard bytes the task read.
        result (ShardResult): The rows.
    """

    model_config = _FROZEN

    format: Literal[1] = 1
    shard_sha256: Digest
    result: ShardResult


class ShardLost(BaseModel):
    """What an executor returns for a shard that gave no result.

    Attributes:
        reason (str): Why the shard is lost, e.g. the worker's exit code.
        run_ids (tuple[RunId, ...]): The run ids of the shard's items, in item order, when the
            executor knows them (the pool: those it was given; Slurm: those in the shard file on
            disk). Empty if it does not. The driver gives the ``lost`` rows these ids.
    """

    model_config = _FROZEN

    reason: str = Field(min_length=1)
    run_ids: tuple[RunId, ...] = ()


def round_robin(n_items: int, n_shards: int) -> tuple[tuple[int, ...], ...]:
    """Deal the items out in turn: item ``i`` goes to shard ``i mod n_shards``.

    Args:
        n_items (int): Number of items, not negative.
        n_shards (int): Number of shards, at least 1.

    Returns:
        tuple[tuple[int, ...], ...]: The indices of each shard in increasing order; no shard is
            empty, so there are ``min(n_items, n_shards)`` of them.

    Raises:
        ValueError: ``n_items`` is negative or ``n_shards`` is below 1.

    Examples:
        >>> round_robin(5, 2)
        ((0, 2, 4), (1, 3))
    """
    if n_shards < 1 or n_items < 0:
        message = f"n_shards must be at least 1 and n_items not negative, got {n_shards}, {n_items}"
        raise ValueError(message)
    return tuple(tuple(range(turn, n_items, n_shards)) for turn in range(min(n_items, n_shards)))


def split_shard(shard: Shard, n_shards: int) -> tuple[Shard, ...]:
    """Split a shard into round-robin shards that share its models and settings.

    Args:
        shard (Shard): The shard to split.
        n_shards (int): The most shards to make, at least 1.

    Returns:
        tuple[Shard, ...]: ``min(len(shard.items), n_shards)`` shards; item ``i`` of the shard
            goes to shard ``i mod n_shards``, keeping its index and run id.
    """
    groups = round_robin(len(shard.items), n_shards)
    # Validated, not copied: a shard must keep its own rule (strictly increasing indices).
    return tuple(
        Shard.model_validate(
            {**dict(shard), "items": tuple(shard.items[position] for position in group)}
        )
        for group in groups
    )


_JUDGED: Final[frozenset[str]] = frozenset({"nonpositive_width", "chi2_inconsistent_with_sigma"})
"""The kinds of `FitResult.shown_warnings` that make a row a ``warning`` although no entry of
``FitResult.warnings`` says so: a width at or below zero, and a chi-square that
contradicts the stated sigma, by the test and the limit of the single fit (`CHI2_Z_LIMIT`)."""


def _verdict(result: FitResult) -> tuple[ItemStatus, str | None]:
    """Judge a result by what it already says; nothing is overridden.

    Args:
        result (FitResult): What `fit_spectrum` returned.

    Returns:
        tuple[ItemStatus, str | None]: ``ok`` and None, or ``warning`` and a reason that quotes
            the result's warnings (the engine's, the stationarity warning, the one for a fit that
            stopped on a plateau, the one for correlated residuals, the one for low counts and the
            one for shifted estimates), those of `FitResult.shown_warnings` that `_JUDGED` names
            and the engine's message. The other T0 verdict reasons shown there stay on the
            result's verdict. A finding of the identifiability lint
            stays in the result's warnings: a prediction made before the fit does not judge its
            endpoint.
    """
    parts = [
        w.text if isinstance(w, EngineWarning) else w.message
        for w in result.warnings
        if not isinstance(w, IdentifiabilityWarning)
    ]
    parts += [w.message for w in result.shown_warnings if w.kind in _JUDGED]
    if not result.outcome.success:
        reason = reworded(result) or shorten(result.outcome.message)
        parts.append(f"the engine reported no success: {reason}")
    if not parts:
        return "ok", None
    return "warning", "; ".join(parts)


def _fit_item(shard: Shard, item: WorkItem, engine: Engine | None) -> ShardRow:
    """Seed and fit one work item; a `SpectraFitError` becomes a failed row.

    Args:
        shard (Shard): The shard the item belongs to.
        item (WorkItem): The item.
        engine (Engine | None): The solver; None uses spectrafit-core.

    Returns:
        ShardRow: ``ok``, ``warning`` or ``failed``; the row carries the patches the item was
            seeded with.
    """
    template = shard.models[item.model_index]
    data = item.fit_data()
    patches: tuple[SpecPatch, ...] = ()
    try:
        patches = seed_patches(template, data, shard.seed_policy, shard.finding)
        request = FitRequest(
            model=apply_patches(template, patches), data=data, settings=shard.settings
        )
        result = fit_spectrum(request, engine=engine, tau=shard.tau)
    except SpectraFitError as error:
        _LOG.debug("item %d failed: %s", item.index, error.problem)
        return ShardRow(
            index=item.index,
            label=item.label,
            run_id=item.run_id,
            status="failed",
            reason=str(error),
            patches=patches,
        )
    status, reason = _verdict(result)
    return ShardRow(
        index=item.index,
        label=item.label,
        run_id=item.run_id,
        status=status,
        reason=reason,
        result=result,
        patches=patches,
    )


def shard_rows(
    shard: Shard, *, engine: Engine | None, kept: Mapping[int, ShardRow]
) -> Iterator[ShardRow]:
    """Make the rows of a shard one after the other, fitting only what is not kept.

    A `SpectraFitError` of one item is that item's ``failed`` row. With ``halt_on_error`` the
    items after the first failure, a kept one included, are not fitted; their rows are
    ``cancelled``. Nothing is fitted ahead: an item is fitted when its row is asked for.

    Args:
        shard (Shard): The work.
        engine (Engine | None): The solver; None uses spectrafit-core.
        kept (Mapping[int, ShardRow]): Rows of an earlier run by item index, returned as they are.

    Yields:
        ShardRow: The row of each work item, in item order.
    """
    stopped_by: WorkItem | None = None
    for item in shard.items:
        if stopped_by is not None:
            yield ShardRow(
                index=item.index,
                label=item.label,
                run_id=item.run_id,
                status="cancelled",
                reason=halted_reason(stopped_by.index, stopped_by.label),
            )
            continue
        row = kept[item.index] if item.index in kept else _fit_item(shard, item, engine)
        if shard.halt_on_error and row.status == "failed":
            stopped_by = item
        yield row


def run_shard(shard: Shard, *, engine: Engine | None) -> ShardResult:
    """Fit every item of a shard in order and return one row per item; see `shard_rows`.

    Args:
        shard (Shard): The work.
        engine (Engine | None): The solver; None uses spectrafit-core.

    Returns:
        ShardResult: One row for every work item, in item order, whatever happened.
    """
    return ShardResult(rows=tuple(shard_rows(shard, engine=engine, kept={})))
