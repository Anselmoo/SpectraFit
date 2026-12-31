"""The batch driver: many spectra, one template, one results table.

`run_batch` fits every item with `fit_spectrum` and returns a `ResultsTable`: one `BatchRow` per
item, in input order, each with its own `RunId` and a status from the closed set:

- ``ok``: a result, the engine succeeded and the stationarity check passed;
- ``warning``: a result with a stationarity warning, that stopped on a plateau, with
  correlated residuals, with estimates the bend of the model shifts,
  with a width at or below zero or with engine success false; the reason quotes them;
  the verdicts are carried, never overridden;
- ``failed``: a `SpectraFitError` was raised for this item; the reason is its text with the next
  step;
- ``cancelled``: ``halt_on_error=True`` and an earlier item failed or was lost;
- ``lost``: the executor returned nothing for the item (a worker died).

A failing item never aborts the batch. With ``halt_on_error=True`` the first item in
input order that is ``failed`` or ``lost`` halts the batch: every later row is ``cancelled``, even
if it was already fitted in parallel, so the table is the same whatever the executor.
Anything that is not a `SpectraFitError` is a programming error and is not caught.

The table is an in-memory value and is not stored. Run ids are made before the items are dispatched,
so a cancelled row has one too. The `batch_key` names what was asked for and leaves the run ids out.

Where the work runs is an `Executor` (`spectrafit.fitting.executors`): inline, a local process pool
or a Slurm job array; `run_batch` has one dispatch call, `execute`. A row takes its run id from
what the executor returned, not from the id the driver made. A run id names the item's row in
the shard file of the first run in a Slurm work directory: a restart in the same directory
completes that run, so a ``lost`` row and the later fitted row of the same item share one id by
design. A lost shard carries the run ids of its shard file (`ShardLost.run_ids`); an executor
that gives none leaves the ``lost`` rows the ids of this call. A worker that answers for other
items than its shard (other indices, labels or run ids), is lost; one that answers with a run id
that another row has makes the batch an error rather than a table.

The seed policy is ``template`` (the template's start values as given) or ``propose`` (each
item is seeded from its own peaks; the applied patches and their digest are on the row, so the
model a fit started from can be rebuilt from the template and the patches). Every row carries
the table's tolerance ``tau`` (`BatchRow.at_rest_text`), also a failed, cancelled or lost
row. `plan_batch` (``run_batch(..., dry_run=True)``) seeds without calling any engine.
`results_csv` writes the long view of a table, one status column and full-precision values,
and `read_results_csv` reads it back to the same rows. The long view lists, after the
parameters of a fitted row, the height, area and FWHM of its peaks as rows of kind ``derived``,
each with its sigma or the reason there is none.
"""

import csv
import hashlib
import io
import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal, Self, overload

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

from spectrafit.errors import SpectraFitError, describe, shorten
from spectrafit.fitting._shard import (
    LABEL_MAX,
    ItemStatus,
    SeedPolicy,
    Shard,
    ShardLost,
    ShardResult,
    check_row,
    halted_reason,
    json_of,
    model_digest,
    patches_digest,
    seed_patches,
    work_item,
)
from spectrafit.fitting.engine import Engine
from spectrafit.fitting.executors import Executor, InlineExecutor, execute, shards_for
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.fitting.seed import PeakFinding, SpecPatch, apply_patches
from spectrafit.fitting.stationarity import unseen_shapes
from spectrafit.fitting.stationarity_text import unseen_text
from spectrafit.fitting.types import DerivedQuantity, FitData, FitResult, FitSettings, TrfSettings
from spectrafit.model.components import FitModel
from spectrafit.project.annotation_export import with_log_comments, without_log_comments
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.csv_export import CONDITIONAL_SEPARATOR
from spectrafit.project.identities import Digest, RunId, new_run_id, spec_key
from spectrafit.project.labels import labelled_signals
from spectrafit.project.registry import REGISTRY
from spectrafit.project.selection import Selection
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.project.uncertainty import NoSigma, NoSigmaReason, SigmaMethod
from spectrafit.schema import canonical_json

__all__ = [
    "CONDITIONAL_SEPARATOR",
    "RESULTS_CSV_COLUMNS",
    "BatchError",
    "BatchItem",
    "BatchPlan",
    "BatchRow",
    "ItemStatus",
    "ParameterRow",
    "PlanRow",
    "ResultsTable",
    "RowKind",
    "SeedPolicy",
    "StatusCounts",
    "batch_key",
    "model_digest",
    "parameter_cells",
    "parameter_rows_digest",
    "patches_digest",
    "plan_batch",
    "read_results_csv",
    "replay_selection",
    "results_csv",
    "run_batch",
    "run_selection",
]

_LOG = logging.getLogger(__name__)

_JSON: Final = TypeAdapter(JsonValue)
"""Reads JSON text as a `JsonValue`; built once, since a type adapter is costly to make."""

MAX_RESULTS_CHARACTERS: Final = 2**28
"""Longest CSV text `read_results_csv` reads, about two million parameter rows."""
_RESULTS_NEXT: Final = (
    "read the whole text that results_csv wrote; a file that a spreadsheet program saved again "
    "may not be readable"
)
_ROWS_DOMAIN: Final = b"spectrafit/parameter-rows/v1\n"
"""Separates the digest of parameter rows from every other digest."""

_ROW_COLUMNS: Final = (
    "index",
    "label",
    "run_id",
    "status",
    "reason",
    "patches_digest",
    "name",
    "value",
    "sigma",
    "sigma_method",
    "vary",
    "sigma_withheld",
    "conditional_on",
    "kind",
)
"""The columns that `parameter_cells` fills, one per field of `ParameterRow`."""

RESULTS_CSV_COLUMNS: Final = (*_ROW_COLUMNS, "row_count")
"""The columns of `results_csv`, in order; ``status`` appears once. A column and the field of
`ParameterRow` it holds have one name. ``sigma_method`` names how ``sigma`` was obtained:
the sigma policy's method (``engine_covariance``, or T0's ``t0_covariance_*`` where the
two scales cannot be matched), empty without a sigma. ``sigma_withheld`` is the reason a varied or
tied parameter has no sigma (`ParameterRow.sigma_withheld`), ``conditional_on`` the held parameters
a sigma is conditional on, joined by `CONDITIONAL_SEPARATOR`. ``kind`` tells a fitted
parameter from a derived quantity (`RowKind`).

``row_count`` is the number of lines below the header and is the same on every line, so a file that
was cut off is found (`row_count_problem`). It is a column because a spreadsheet and pandas read a
column like any other, while a line of another form at the end would become a row of the data. It is
the last one, so a cut inside the last line is found too."""

COUNT_COLUMNS: Final[frozenset[str]] = frozenset({"pixel_count", "row_count"})
"""The columns that state how much a whole file holds."""

_RENAMED: Final[Mapping[str, str]] = {"stderr": "sigma", "withheld": "sigma_withheld"}
"""Other names that two of the columns have in some tables, with the names read here."""

_DROPPED: Final = "tau_status"
"""The column that only a table with those other names has."""

OLD_HEADER_PROBLEM: Final = "the table has other column names than the ones read here"
"""What is wrong with a table that `has_old_columns`."""

OLD_HEADER_NEXT: Final = (
    "write the table again; or, if you know that the file is whole, delete the column tau_status, "
    "rename stderr to sigma and withheld to sigma_withheld, and add the last column row_count, "
    "which holds the number of lines below the header on every line"
)
"""How to rename the columns; no number changes. Such a file does not state its length, so the
reader cannot tell whether it is whole and leaves that to the user."""

type RowKind = Literal["parameter", "derived"]
"""What a row of the long view names: a fitted parameter, or a quantity derived from the
parameters of one peak (`spectrafit.fitting.DerivedQuantity`)."""

_STOPPING: Final[frozenset[ItemStatus]] = frozenset({"failed", "lost"})
"""The statuses that halt a batch under ``halt_on_error``."""

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class BatchError(SpectraFitError, ValueError):
    """A batch that cannot be run as asked: no items, repeated labels, a bad tolerance.

    The message names the cause and a next step.
    """


class BatchItem(BaseModel):
    """One spectrum of a batch.

    Attributes:
        label (str): Names the item in the table, 1 to 200 characters, unique in a batch.
        data (FitData): The spectrum.
    """

    model_config = _FROZEN

    label: str = Field(min_length=1, max_length=LABEL_MAX)
    data: FitData


class BatchRow(BaseModel):
    """The outcome of one item.

    Attributes:
        index (NonNegativeInt): Position in the input order.
        label (str): The item's label.
        run_id (RunId): The run id of this fit; distinct in the table.
        status (ItemStatus): ``ok``, ``warning``, ``failed``, ``cancelled`` or ``lost``.
        reason (str | None): Why, unless ``ok``.
        result (FitResult | None): What `fit_spectrum` returned, for ``ok`` and ``warning``.
        patches (tuple[SpecPatch, ...]): The patches the item was seeded with; empty under the
            ``template`` policy and when seeding failed.
        patches_digest (Digest | None): `patches_digest` of the patches; None when there are none.
        tau (PositiveFloat): The table's stationarity tolerance, on every row whatever its status.
    """

    model_config = _FROZEN

    index: NonNegativeInt
    label: str = Field(min_length=1, max_length=LABEL_MAX)
    run_id: RunId
    status: ItemStatus
    reason: str | None = Field(default=None, min_length=1)
    result: FitResult | None = None
    patches: tuple[SpecPatch, ...] = ()
    patches_digest: Digest | None = None
    tau: PositiveFloat = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        """Require the status to match the result and reason, and the digest the patches.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: The status does not match, or the patches_digest is not the digest of
                the patches.
        """
        check_row(self.status, self.reason, self.result)
        if self.patches_digest != patches_digest(self.patches):
            message = "patches_digest is not the digest of the patches"
            raise ValueError(message)
        return self

    def at_rest_text(self) -> str:
        """Say what the stationarity check found for this item.

        Returns:
            str: Pass or fail, the predicted decrease and the tolerance, then the shape
                parameters that were not checked; for a row without a result only the tolerance.
        """
        if self.result is None:
            return f"at rest here: not checked, no result (tolerance {self.tau:.1e})"
        check = self.result.stationarity
        verdict = "yes" if check.passed else "no"
        unseen = unseen_text(unseen_shapes(check), [rule.name for rule in check.rules])
        numbers = f"predicted decrease {check.predicted_decrease:.1e}, tolerance {check.tau:.1e}"
        return " ".join(filter(None, (f"at rest here: {verdict} ({numbers}).", unseen)))


class StatusCounts(BaseModel):
    """How many rows have each status.

    Attributes:
        ok (NonNegativeInt): Rows with status ``ok``.
        warning (NonNegativeInt): Rows with status ``warning``.
        failed (NonNegativeInt): Rows with status ``failed``.
        cancelled (NonNegativeInt): Rows with status ``cancelled``.
        lost (NonNegativeInt): Rows with status ``lost``.
        total (NonNegativeInt): All rows.
    """

    model_config = _FROZEN

    ok: NonNegativeInt
    warning: NonNegativeInt
    failed: NonNegativeInt
    cancelled: NonNegativeInt
    lost: NonNegativeInt
    total: NonNegativeInt


def _is_none(withheld: NoSigmaReason | None) -> bool:
    """Tell whether a parameter row states no withheld reason, so its JSON leaves it out.

    Args:
        withheld (NoSigmaReason | None): The reason.

    Returns:
        bool: True for None: a row with a sigma keeps the bytes it had.
    """
    return withheld is None


def _is_empty(marks: tuple[str, ...]) -> bool:
    """Tell whether a parameter row's sigma is conditional on nothing, so its JSON leaves it out.

    Args:
        marks (tuple[str, ...]): The mark.

    Returns:
        bool: True for ``()``: an unmarked row keeps the bytes it had.
    """
    return not marks


def _is_parameter(kind: RowKind) -> bool:
    """Tell whether a row names a fitted parameter, so its JSON leaves the kind out.

    Args:
        kind (RowKind): The row's kind.

    Returns:
        bool: True for ``parameter``: a parameter row keeps the bytes, and so the digest, it had.
    """
    return kind == "parameter"


class ParameterRow(BaseModel):
    """One fitted parameter, or one derived quantity, of one row: the long view of the table.

    A row that has no result (failed, cancelled, lost) appears once, with no name, value, sigma
    or vary flag, so that every item of the batch is in the long view.

    A row of kind ``derived`` is the height, area or FWHM of a peak (`DerivedQuantity`): it
    has a name and no vary flag, and exactly one of a ``sigma`` (its `Sigma`) and a
    ``sigma_withheld`` reason (its `NoSigma`), so it never stands as a bare number; its value is
    None where the engine derived none.

    Attributes:
        index (NonNegativeInt): Index of the row.
        label (str): Label of the row.
        run_id (RunId): Run id of the row.
        status (ItemStatus): Status of the row.
        reason (str | None): The row's reason, unless ``ok``.
        patches_digest (Digest | None): The row's `patches_digest`.
        name (str | None): Qualified parameter name, or ``<component id>.<quantity>`` for a
            derived row; None for a row without a result.
        value (float | None): The fitted value.
        sigma (float | None): The sigma the fit's sigma policy shows (`FitResult.sigmas`):
            the engine's standard error on T0's degrees of freedom, or T0's own where
            the two scales cannot be matched; None where the policy shows none.
        sigma_method (SigmaMethod | None): How ``sigma`` was obtained, exactly when it is
            set: for a parameter the policy's method (``engine_covariance``, or T0's
            ``t0_covariance_scaled`` or ``t0_covariance_absolute``), for a derived row the
            method of its `Sigma`.
        vary (bool | None): Whether the parameter was varied; None for a derived row.
        sigma_withheld (NoSigmaReason | None): Why a varied or tied parameter has no ``sigma``, as
            the policy states it; None with a sigma or for a fixed parameter, and left out of the
            JSON then.
        conditional_on (tuple[str, ...]): The parameters held at a bound that ``sigma`` is
            conditional on, sorted; left out of the JSON when empty.
        kind (RowKind): ``parameter`` or ``derived``; left out of the JSON for ``parameter``.
    """

    model_config = _FROZEN

    index: NonNegativeInt
    label: str
    run_id: RunId
    status: ItemStatus
    reason: str | None = Field(default=None, min_length=1)
    patches_digest: Digest | None = None
    name: str | None = None
    value: float | None = None
    sigma: float | None = None
    sigma_method: SigmaMethod | None = None
    vary: bool | None = None
    sigma_withheld: NoSigmaReason | None = Field(default=None, exclude_if=_is_none)
    conditional_on: tuple[str, ...] = Field(default=(), exclude_if=_is_empty)
    kind: RowKind = Field(default="parameter", exclude_if=_is_parameter)

    @model_validator(mode="after")
    def _check_parameter(self) -> Self:
        """Require a name, a value and a vary flag together, and a sigma method with a sigma.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: Only some of name, value and vary are given, a sigma stands alone,
                ``sigma_method`` is set without a sigma or missing with one, a withheld reason
                stands beside a sigma, or a mark beside none; for a derived row, see
                `_check_derived`.
        """
        if (self.sigma_method is None) != (self.sigma is None):
            message = "a parameter row has a sigma_method exactly when it has a sigma"
            raise ValueError(message)
        if self.sigma_withheld is not None and self.sigma is not None:
            message = "a parameter row with a sigma has no reason to withhold it"
            raise ValueError(message)
        if self.conditional_on and self.sigma is None:
            message = "a parameter row without a sigma is conditional on nothing"
            raise ValueError(message)
        if self.kind == "derived":
            return self._check_derived()
        unnamed = self.name is None
        if (
            unnamed != (self.value is None)
            or unnamed != (self.vary is None)
            or (unnamed and self.sigma is not None)
        ):
            message = "a parameter row has a name, value and vary together, or none of them"
            raise ValueError(message)
        return self

    def _check_derived(self) -> Self:
        """Require of a derived row a name, no vary flag, and its sigma or its reason.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: The row has no name, has a vary flag, or has neither a sigma nor a
                withheld reason.
        """
        if self.name is None:
            message = "a derived row has a name"
            raise ValueError(message)
        if self.vary is not None:
            message = "a derived row has no vary flag"
            raise ValueError(message)
        if self.sigma is None and self.sigma_withheld is None:
            message = f"derived row {self.name} needs its sigma or the reason it has none"
            raise ValueError(message)
        return self


_PARAMETER_ROWS: Final = TypeAdapter(tuple[ParameterRow, ...])
"""Writes the parameter rows of a table as JSON."""


def _derived_row(row: BatchRow, quantity: DerivedQuantity) -> ParameterRow:
    """Give the long-view row of one derived quantity of a fitted row.

    Args:
        row (BatchRow): The fitted row.
        quantity (DerivedQuantity): One of its derived quantities.

    Returns:
        ParameterRow: Kind ``derived``: the `Sigma` as ``sigma`` with its method and mark, or
            the `NoSigma` reason as ``sigma_withheld``.
    """
    sigma = quantity.sigma
    withheld = sigma.reason if isinstance(sigma, NoSigma) else None
    return ParameterRow(
        index=row.index,
        label=row.label,
        run_id=row.run_id,
        status=row.status,
        reason=row.reason,
        patches_digest=row.patches_digest,
        name=quantity.name,
        value=quantity.value,
        sigma=None if isinstance(sigma, NoSigma) else sigma.value,
        sigma_method=None if isinstance(sigma, NoSigma) else sigma.method,
        sigma_withheld=withheld,
        conditional_on=quantity.conditional_on,
        kind="derived",
    )


def _parameter_rows_of(row: BatchRow) -> tuple[ParameterRow, ...]:
    """List the parameter rows of one row of the table.

    The standard error, the reason there is none and the conditional mark are the fit's sigma
    policy (`FitResult.sigmas`), the rule of the report rows.

    Args:
        row (BatchRow): The row.

    Returns:
        tuple[ParameterRow, ...]: One per fitted parameter, then one per derived quantity, or
            one empty one without a result.
    """
    if row.result is None:
        return (
            ParameterRow(
                index=row.index,
                label=row.label,
                run_id=row.run_id,
                status=row.status,
                reason=row.reason,
                patches_digest=row.patches_digest,
            ),
        )
    rows: list[ParameterRow] = []
    for parameter in row.result.outcome.parameters:
        decided = row.result.sigmas.of(parameter.name)
        withheld = decided.sigma_withheld
        rows.append(
            ParameterRow(
                index=row.index,
                label=row.label,
                run_id=row.run_id,
                status=row.status,
                reason=row.reason,
                patches_digest=row.patches_digest,
                name=parameter.name,
                value=parameter.value,
                sigma=decided.shown,
                sigma_method=decided.method,
                vary=parameter.vary,
                sigma_withheld=None if withheld == "fixed" else withheld,
                conditional_on=decided.conditional_on,
            )
        )
    rows.extend(_derived_row(row, quantity) for quantity in row.result.derived)
    return tuple(rows)


class ResultsTable(BaseModel):
    """The rows of a batch with what it was run with, in memory.

    Attributes:
        batch_key (Digest): `batch_key` of the inputs; run ids are not part of it.
        template (FitModel): The model every item was fitted with.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values were chosen.
        finding (PeakFinding): How peaks were found when the policy is ``propose``.
        halt_on_error (bool): Whether the first failure halted the batch.
        tau (PositiveFloat): The stationarity tolerance.
        executor (Executor): Where the work was run; not part of `batch_key`, since the table
            does not depend on it.
        rows (tuple[BatchRow, ...]): One row per item, in input order.
        selection (Selection | None): The filter and the content ids it resolved to, when the
            items were chosen from a project; row ``i`` is the signal of id ``i``.
            None for a batch of items given directly.
    """

    model_config = _FROZEN

    batch_key: Digest
    template: FitModel
    settings: FitSettings
    seed_policy: SeedPolicy
    finding: PeakFinding
    halt_on_error: bool
    tau: PositiveFloat = Field(allow_inf_nan=False)
    executor: Executor = InlineExecutor()
    rows: tuple[BatchRow, ...] = Field(min_length=1)
    selection: Selection | None = None

    @model_validator(mode="after")
    def _check_rows(self) -> Self:
        """Require what a batch produces: the rows' own rules, positions, distinct ids, halting.

        Returns:
            Self: The unchanged table.

        Raises:
            ValueError: A row breaks its rule, an index is not its position, a row has another
                tau than the table or patches under the template policy, a run id or label
                repeats, a row is cancelled where the halt rule does not allow it, or the
                selection has another count of ids than the table has rows.
        """
        if self.selection is not None and len(self.selection.content_ids) != len(self.rows):
            message = (
                f"the selection holds {len(self.selection.content_ids)} ids, "
                f"the table has {len(self.rows)} rows"
            )
            raise ValueError(message)
        for position, row in enumerate(self.rows):
            check_row(row.status, row.reason, row.result)
            if row.index != position:
                message = f"row {position} has index {row.index}: an index is its position"
                raise ValueError(message)
            if row.tau != self.tau:
                message = f"row {position} has tau {row.tau}, the table has {self.tau}"
                raise ValueError(message)
            if row.patches and self.seed_policy == "template":
                message = f"row {position} has patches, but the seed policy is template"
                raise ValueError(message)
        if len({row.run_id for row in self.rows}) != len(self.rows):
            message = "a run id is used by more than one row"
            raise ValueError(message)
        if len({row.label for row in self.rows}) != len(self.rows):
            message = "a label is used by more than one row"
            raise ValueError(message)
        stop = next((row.index for row in self.rows if row.status in _STOPPING), None)
        for row in self.rows:
            halted = self.halt_on_error and stop is not None and row.index > stop
            if (row.status == "cancelled") != halted:
                message = (
                    f"row {row.index} is {row.status}: a row is cancelled exactly when "
                    "halt_on_error is set and the first failed or lost row came before it"
                )
                raise ValueError(message)
        return self

    def counts(self) -> StatusCounts:
        """Count the rows of each status.

        Returns:
            StatusCounts: One count per status and the total.
        """
        count = Counter(row.status for row in self.rows)
        return StatusCounts(
            ok=count["ok"],
            warning=count["warning"],
            failed=count["failed"],
            cancelled=count["cancelled"],
            lost=count["lost"],
            total=len(self.rows),
        )

    def parameter_rows(self) -> tuple[ParameterRow, ...]:
        """List every fitted parameter of every row, the long view of the table.

        Returns:
            tuple[ParameterRow, ...]: In row order, then model order, each row's derived
                quantities after its parameters. A row without a result gives one row with no
                name, value, sigma or vary flag, so every item appears.
        """
        return tuple(parameter for row in self.rows for parameter in _parameter_rows_of(row))


def batch_key(  # noqa: PLR0913  # the inputs of the batch, one keyword each, as run_batch takes them
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings = TrfSettings(),  # noqa: B008  # a frozen model, never changed
    seed_policy: SeedPolicy = "template",
    finding: PeakFinding | None = None,
    halt_on_error: bool = False,
    tau: float = TAU_DEFAULT,
    selection: Selection | None = None,
) -> Digest:
    """Name what a batch asks for: template, settings, policy, finding, halting, tau and items.

    The run ids are left out, so a restart of the same batch has the same key. The models are
    read back from their JSON text, which writes a NaN at a masked point as null: canonical JSON
    (RFC 8785) has no NaN, and ``model_dump(mode="json")`` would keep it.

    Args:
        items (Sequence[BatchItem]): The items, in input order.
        template (FitModel): The model.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values are chosen.
        finding (PeakFinding | None): How peaks are found under ``propose``; None means the
            default `PeakFinding`.
        halt_on_error (bool): Whether the first failure halts the batch.
        tau (float): The stationarity tolerance.
        selection (Selection | None): The filter and ids the items were chosen by; part of the
            key only when given, so the key of a plain batch is unchanged.

    Returns:
        Digest: The `SpecKey` of the batch.
    """
    spec: dict[str, JsonValue] = {
        "kind": "batch",
        "template": json_of(template),
        "settings": json_of(settings),
        "seed_policy": seed_policy,
        "finding": json_of(PeakFinding() if finding is None else finding),
        "halt_on_error": halt_on_error,
        "tau": tau,
        "items": [{"label": item.label, "data": json_of(item.data)} for item in items],
    }
    if selection is not None:
        spec["selection"] = json_of(selection)
    return spec_key(spec)


def _checked_items(items: Iterable[BatchItem], template: FitModel) -> tuple[BatchItem, ...]:
    """Take the items of a batch, refusing arguments of the wrong kind before they are read.

    Args:
        items (Iterable[BatchItem]): What was passed as the items.
        template (FitModel): What was passed as the model.

    Returns:
        tuple[BatchItem, ...]: The items; empty for none, which `_require_runnable` refuses.

    Raises:
        BatchError: The template is no `FitModel`, or the items are not all `BatchItem`.
    """
    if not isinstance(template, FitModel):
        problem = f"the template is a {type(template).__name__}, not a FitModel"
        raise BatchError(problem, "pass the FitModel every item is fitted with as the template")
    next_step = "read each spectrum and pass BatchItem(label=..., data=...) for it"
    if not isinstance(items, Iterable):
        problem = f"the items are a {type(items).__name__}, not a sequence of BatchItem"
        raise BatchError(problem, next_step)
    batch = tuple(items)
    for index, item in enumerate(batch):
        if not isinstance(item, BatchItem):
            problem = f"item {index} is a {type(item).__name__}, not a BatchItem"
            raise BatchError(problem, next_step)
    return batch


def _require_runnable(items: Sequence[BatchItem], tau: float) -> None:
    """Refuse a batch that cannot be run.

    Args:
        items (Sequence[BatchItem]): The items.
        tau (float): The stationarity tolerance.

    Raises:
        BatchError: No items, a label used twice, or a tolerance that is not positive and finite.
    """
    if not items:
        problem = "there are no items to fit"
        next_step = "pass at least one BatchItem"
        raise BatchError(problem, next_step)
    seen: set[str] = set()
    for item in items:
        if item.label in seen:
            problem = f"the label {shorten(item.label)} is used by more than one item"
            next_step = "give every item its own label"
            raise BatchError(problem, next_step)
        seen.add(item.label)
    if not (math.isfinite(tau) and tau > 0):
        problem = f"tau must be finite and positive, got {tau}"
        next_step = "pass a positive stationarity tolerance"
        raise BatchError(problem, next_step)


def _lost_rows(
    shard: Shard, labels: Sequence[str], reason: str, run_ids: Sequence[RunId] = ()
) -> list[BatchRow]:
    """Make the ``lost`` rows of a shard that gave no usable result.

    Args:
        shard (Shard): The shard.
        labels (Sequence[str]): The labels of all items, by index.
        reason (str): Why the shard is lost.
        run_ids (Sequence[RunId]): The run ids the executor names for the items, in item order;
            used only if there is one per item, else the shard's own ids stand.

    Returns:
        list[BatchRow]: One ``lost`` row per item of the shard.
    """
    named = len(run_ids) == len(shard.items)
    return [
        BatchRow(
            index=item.index,
            label=labels[item.index],
            run_id=run_ids[position] if named else item.run_id,
            status="lost",
            reason=reason,
            tau=shard.tau,
        )
        for position, item in enumerate(shard.items)
    ]


def _rows_of(shard: Shard, done: ShardResult | ShardLost, labels: Sequence[str]) -> list[BatchRow]:
    """Turn what an executor returned for a shard into batch rows.

    Args:
        shard (Shard): The shard that was run.
        done (ShardResult | ShardLost): What came back.
        labels (Sequence[str]): The labels of all items, by index.

    Returns:
        list[BatchRow]: One row per item of the shard. Each takes its run id from the returned
            row, so a restarted Slurm shard keeps the id it was first run with. ``lost`` rows
            when the shard gave nothing usable (with the run ids the executor names, else the
            driver's) or answered for other items than its own, by index or label (with the
            driver's ids; a foreign answer names nothing to trust).
    """
    if isinstance(done, ShardLost):
        return _lost_rows(shard, labels, done.reason, done.run_ids)
    asked = [(item.index, labels[item.index]) for item in shard.items]
    if [(row.index, row.label) for row in done.rows] != asked:
        problem = "a worker answered for other items than the shard it was given"
        reason = str(BatchError(problem, "run the batch again; report it if it repeats"))
        return _lost_rows(shard, labels, reason)
    return [
        BatchRow(
            index=row.index,
            label=labels[row.index],
            run_id=row.run_id,
            status=row.status,
            reason=row.reason,
            result=row.result,
            patches=row.patches,
            patches_digest=patches_digest(row.patches),
            tau=shard.tau,
        )
        for row in done.rows
    ]


def _halt(rows: Sequence[BatchRow]) -> tuple[BatchRow, ...]:
    """Cancel every row after the first ``failed`` or ``lost`` one, in input order.

    Args:
        rows (Sequence[BatchRow]): The rows in input order.

    Returns:
        tuple[BatchRow, ...]: The rows up to and including the first stopping row, then
            ``cancelled`` rows with the halt reason; an unchanged copy when nothing stopped.
    """
    stop = next((row for row in rows if row.status in _STOPPING), None)
    if stop is None:
        return tuple(rows)
    reason = halted_reason(stop.index, stop.label)
    return (
        *rows[: stop.index + 1],
        *(
            BatchRow(
                index=row.index,
                label=row.label,
                run_id=row.run_id,
                status="cancelled",
                reason=reason,
                tau=row.tau,
            )
            for row in rows[stop.index + 1 :]
        ),
    )


class PlanRow(BaseModel):
    """What a dry run says about one item: how it would be seeded.

    Attributes:
        index (NonNegativeInt): Position in the input order.
        label (str): The item's label.
        patches (tuple[SpecPatch, ...]): The patches the item would be seeded with; empty under
            the ``template`` policy and when seeding fails.
        patches_digest (Digest | None): `patches_digest` of the patches; None when there are none.
        model_digest (Digest | None): `model_digest` of the model the fit would start from; None
            when seeding fails.
        reason (str | None): Why seeding fails, with the next step; None when it works.
    """

    model_config = _FROZEN

    index: NonNegativeInt
    label: str = Field(min_length=1, max_length=LABEL_MAX)
    patches: tuple[SpecPatch, ...] = ()
    patches_digest: Digest | None = None
    model_digest: Digest | None = None
    reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _check_plan(self) -> Self:
        """Require the digest to match the patches, and a model digest exactly when seeding works.

        Returns:
            Self: The unchanged row.

        Raises:
            ValueError: The patches_digest is not the digest of the patches, or the model digest
                and the reason do not exclude each other.
        """
        if self.patches_digest != patches_digest(self.patches):
            message = "patches_digest is not the digest of the patches"
            raise ValueError(message)
        if (self.model_digest is None) != (self.reason is not None):
            message = "a plan row has a model digest or a reason, never both and never neither"
            raise ValueError(message)
        return self


class BatchPlan(BaseModel):
    """The plan of a batch: what `run_batch` would start from, without any engine call.

    Attributes:
        batch_key (Digest): `batch_key` of the inputs; the same key as the table of a real run.
        seed_policy (SeedPolicy): How start values are chosen.
        rows (tuple[PlanRow, ...]): One row per item, in input order.
    """

    model_config = _FROZEN

    batch_key: Digest
    seed_policy: SeedPolicy
    rows: tuple[PlanRow, ...] = Field(min_length=1)


def plan_batch(  # noqa: PLR0913  # one keyword per setting of the batch, as run_batch takes them
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings = TrfSettings(),  # noqa: B008  # a frozen model, never changed
    seed_policy: SeedPolicy = "template",
    finding: PeakFinding | None = None,
    halt_on_error: bool = False,
    tau: float = TAU_DEFAULT,
) -> BatchPlan:
    """Seed every item and stop there: no engine is called, nothing is fitted.

    Args:
        items (Sequence[BatchItem]): The spectra, with labels that are unique in the batch.
        template (FitModel): The model, with start values and bounds, for every item.
        settings (FitSettings): Solver settings; part of the batch key.
        seed_policy (SeedPolicy): How start values are chosen.
        finding (PeakFinding | None): How peaks are found under ``propose``; None means the
            default `PeakFinding`.
        halt_on_error (bool): Part of the batch key.
        tau (float): The stationarity tolerance; part of the batch key.

    Returns:
        BatchPlan: The batch key and, per item, the patches and the model a fit would start
            from. An item that cannot be seeded has the reason a run would give it.

    Raises:
        BatchError: No items, an item that is no `BatchItem`, a template that is no `FitModel`, a
            label used twice, or a tolerance that is not positive and finite.
    """  # noqa: DOC502  # raised by _checked_items and _require_runnable
    batch = _checked_items(items, template)
    _require_runnable(batch, tau)
    used = PeakFinding() if finding is None else finding
    rows: list[PlanRow] = []
    for index, item in enumerate(batch):
        try:
            patches = seed_patches(template, item.data, seed_policy, used)
            model = apply_patches(template, patches)
        except SpectraFitError as error:
            rows.append(PlanRow(index=index, label=item.label, reason=str(error)))
            continue
        rows.append(
            PlanRow(
                index=index,
                label=item.label,
                patches=patches,
                patches_digest=patches_digest(patches),
                model_digest=model_digest(model),
            )
        )
    key = batch_key(
        batch,
        template,
        settings=settings,
        seed_policy=seed_policy,
        finding=used,
        halt_on_error=halt_on_error,
        tau=tau,
    )
    return BatchPlan(batch_key=key, seed_policy=seed_policy, rows=tuple(rows))


@overload
def run_batch(
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings = ...,
    seed_policy: SeedPolicy = ...,
    finding: PeakFinding | None = ...,
    halt_on_error: bool = ...,
    engine: Engine | None = ...,
    tau: float = ...,
    executor: Executor = ...,
    dry_run: Literal[True],
) -> BatchPlan: ...


@overload
def run_batch(
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings = ...,
    seed_policy: SeedPolicy = ...,
    finding: PeakFinding | None = ...,
    halt_on_error: bool = ...,
    engine: Engine | None = ...,
    tau: float = ...,
    executor: Executor = ...,
    dry_run: Literal[False] = ...,
) -> ResultsTable: ...


def run_batch(  # noqa: PLR0913  # one keyword per setting of the batch, as the table records them
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings = TrfSettings(),  # noqa: B008  # a frozen model, never changed
    seed_policy: SeedPolicy = "template",
    finding: PeakFinding | None = None,
    halt_on_error: bool = False,
    engine: Engine | None = None,
    tau: float = TAU_DEFAULT,
    executor: Executor = InlineExecutor(),  # noqa: B008  # a frozen model, never changed
    dry_run: bool = False,
) -> ResultsTable | BatchPlan:
    """Fit every item with one template and return one results table.

    Args:
        items (Sequence[BatchItem]): The spectra, with labels that are unique in the batch.
        template (FitModel): The model, with start values and bounds, for every item.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values are chosen: ``template`` as given, or
            ``propose`` from the peaks of each item.
        finding (PeakFinding | None): How peaks are found under ``propose``; None means the
            default `PeakFinding`.
        halt_on_error (bool): Cancel every row after the first failed or lost one.
        engine (Engine | None): The solver; None uses spectrafit-core. Not called in a dry run.
        tau (float): The stationarity tolerance.
        executor (Executor): Where to run the fits; inline in this process by default. Not used
            in a dry run.
        dry_run (bool): Return the `BatchPlan` of `plan_batch` and call no engine.

    Returns:
        ResultsTable | BatchPlan: One row per item, in input order, whatever happened to the
            items; the plan when ``dry_run`` is true.

    Raises:
        BatchError: No items, an item that is no `BatchItem`, a template that is no `FitModel`, a
            label used twice, a tolerance that is not positive and finite, an engine given with a
            pool or Slurm executor (their workers always use spectrafit-core), or a worker that
            repeats a run id of another row.
        SlurmError: The Slurm executor cannot submit, wait or reuse its work directory.

    Examples:
        >>> from spectrafit.fitting import FitData
        >>> from spectrafit.fitting.batch import BatchItem, run_batch
        >>> from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
        >>> model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),))
        >>> y, sigma = (1.0, 1.1, 0.9), (0.1, 0.1, 0.1)
        >>> data = FitData(x=(0.0, 1.0, 2.0), y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> table = run_batch((BatchItem(label="a", data=data),), model)
        >>> table.counts().ok, table.rows[0].index
        (1, 0)
    """  # noqa: DOC502  # SlurmError is raised by `execute`
    if dry_run:
        return plan_batch(
            items,
            template,
            settings=settings,
            seed_policy=seed_policy,
            finding=finding,
            halt_on_error=halt_on_error,
            tau=tau,
        )
    return _fit_batch(
        items,
        template,
        settings=settings,
        seed_policy=seed_policy,
        finding=finding,
        halt_on_error=halt_on_error,
        engine=engine,
        tau=tau,
        executor=executor,
        selection=None,
    )


def _fit_batch(  # noqa: PLR0913  # one keyword per setting of the batch, as run_batch takes them
    items: Sequence[BatchItem],
    template: FitModel,
    *,
    settings: FitSettings,
    seed_policy: SeedPolicy,
    finding: PeakFinding | None,
    halt_on_error: bool,
    engine: Engine | None,
    tau: float,
    executor: Executor,
    selection: Selection | None,
) -> ResultsTable:
    """Fit the items and build the table; the one body of `run_batch` and `run_selection`.

    Args:
        items (Sequence[BatchItem]): The spectra, with labels that are unique in the batch.
        template (FitModel): The model for every item.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values are chosen.
        finding (PeakFinding | None): How peaks are found under ``propose``.
        halt_on_error (bool): Cancel every row after the first failed or lost one.
        engine (Engine | None): The solver; None uses spectrafit-core.
        tau (float): The stationarity tolerance.
        executor (Executor): Where to run the fits.
        selection (Selection | None): What the items were loaded from, one id per item in
            order; recorded on the table and part of its key.

    Returns:
        ResultsTable: One row per item, in input order.

    Raises:
        BatchError: See `run_batch`; also a selection with another count of ids than items.
    """  # raised by _require_runnable and the executors
    batch = _checked_items(items, template)
    _require_runnable(batch, tau)
    if selection is not None and len(selection.content_ids) != len(batch):
        problem = f"the selection holds {len(selection.content_ids)} ids for {len(batch)} items"
        next_step = "load the items from the selection with run_selection"
        raise BatchError(problem, next_step)
    if engine is not None and not isinstance(executor, InlineExecutor):
        problem = f"an engine cannot be used with the {executor.kind} executor"
        next_step = "run inline to use your own engine, or drop the engine to use spectrafit-core"
        raise BatchError(problem, next_step)
    used = PeakFinding() if finding is None else finding
    key = batch_key(
        batch,
        template,
        settings=settings,
        seed_policy=seed_policy,
        finding=used,
        halt_on_error=halt_on_error,
        tau=tau,
        selection=selection,
    )
    labels = [item.label for item in batch]
    shard = Shard(
        models=(template,),
        items=tuple(
            work_item(index, item.label, new_run_id(), 0, item.data)
            for index, item in enumerate(batch)
        ),
        settings=settings,
        seed_policy=seed_policy,
        finding=used,
        halt_on_error=halt_on_error,
        tau=tau,
    )
    shards = shards_for(shard, executor)
    done = execute(shards, executor, engine=engine, batch_key=key)
    if len(done) != len(shards):
        problem = f"the executor returned {len(done)} results for {len(shards)} shards"
        next_step = "report this as a bug of the executor"
        raise BatchError(problem, next_step)
    rows: list[BatchRow] = []
    for shard_run, answer in zip(shards, done, strict=True):
        rows.extend(_rows_of(shard_run, answer, labels))
    rows.sort(key=lambda row: row.index)
    if len({row.run_id for row in rows}) != len(rows):
        problem = "a worker answered with a run id that another row has"
        next_step = "run the batch again in an empty work directory; report it if it repeats"
        raise BatchError(problem, next_step)
    table = ResultsTable(
        batch_key=key,
        template=template,
        settings=settings,
        seed_policy=seed_policy,
        finding=used,
        halt_on_error=halt_on_error,
        tau=tau,
        executor=executor,
        rows=_halt(rows) if halt_on_error else tuple(rows),
        selection=selection,
    )
    _LOG.debug("batch %s: %s", key, table.counts())
    return table


def _labels_of(selection: Selection, project: ProjectSession) -> tuple[str, ...]:
    """Name the signals of a selection, one unique label each.

    A signal is named by the first label of the project's label index, or by its content id where
    it has none or another selected signal has the same label.

    Args:
        selection (Selection): The ids.
        project (ProjectSession): The bound project.

    Returns:
        tuple[str, ...]: One label per id, unique.
    """
    named: dict[str, str] = {}
    for entry in labelled_signals(project):
        named.setdefault(entry.content_id, entry.label)
    count = Counter(named.get(content_id) for content_id in selection.content_ids)
    return tuple(
        content_id if (label := named.get(content_id)) is None or count[label] > 1 else label
        for content_id in selection.content_ids
    )


def _selected_items(
    project: ProjectSession, selection: Selection, labels: Sequence[str]
) -> tuple[BatchItem, ...]:
    """Load the signals of a selection as batch items, in the selection's order.

    Args:
        project (ProjectSession): The bound project.
        selection (Selection): The recorded ids.
        labels (Sequence[str]): One label per id.

    Returns:
        tuple[BatchItem, ...]: One item per id.

    Raises:
        BatchError: An id is not a stored raw or prepared signal.
        StoreError: An id is not stored or its object is damaged.
        FitError: A signal has no unit or a correlated sigma.
    """  # noqa: DOC502  # raised by the store and by fit_data_from_signal
    loaded: list[BatchItem] = []
    for content_id, label in zip(selection.content_ids, labels, strict=True):
        document = project.store.fetch(content_id, REGISTRY)
        if not isinstance(document, RawSignal | PreparedSignal):
            problem = f"{content_id} is a {document.DOC_TYPE}, not a signal"
            raise BatchError(problem, "select signals only")
        loaded.append(BatchItem(label=label, data=fit_data_from_signal(document)))
    return tuple(loaded)


def run_selection(  # noqa: PLR0913  # one keyword per setting of the batch, as run_batch takes them
    project: ProjectSession,
    selection: Selection,
    template: FitModel,
    *,
    settings: FitSettings = TrfSettings(),  # noqa: B008  # a frozen model, never changed
    seed_policy: SeedPolicy = "template",
    finding: PeakFinding | None = None,
    halt_on_error: bool = False,
    engine: Engine | None = None,
    tau: float = TAU_DEFAULT,
    executor: Executor = InlineExecutor(),  # noqa: B008  # a frozen model, never changed
) -> ResultsTable:
    """Fit exactly the signals of a selection with one template.

    The ids of the selection are the batch: the filter is not evaluated here, so a spectrum
    stored after the selection was made is not fitted. The table records the selection, filter
    and ids, and its key covers it.

    Args:
        project (ProjectSession): The bound project holding the signals.
        selection (Selection): What `spectrafit.project.selection.select` returned, or a
            table's recorded selection.
        template (FitModel): The model, with start values and bounds, for every signal.
        settings (FitSettings): Solver settings.
        seed_policy (SeedPolicy): How start values are chosen.
        finding (PeakFinding | None): How peaks are found under ``propose``.
        halt_on_error (bool): Cancel every row after the first failed or lost one.
        engine (Engine | None): The solver; None uses spectrafit-core.
        tau (float): The stationarity tolerance.
        executor (Executor): Where to run the fits.

    Returns:
        ResultsTable: One row per id, in the selection's (ascending id) order.

    Raises:
        BatchError: An id is not a signal, or the batch cannot run (see `run_batch`).
    """  # noqa: DOC502  # raised by _selected_items and run_batch
    return _fit_batch(
        _selected_items(project, selection, _labels_of(selection, project)),
        template,
        settings=settings,
        seed_policy=seed_policy,
        finding=finding,
        halt_on_error=halt_on_error,
        engine=engine,
        tau=tau,
        executor=executor,
        selection=selection,
    )


def replay_selection(
    project: ProjectSession, table: ResultsTable, *, engine: Engine | None = None
) -> ResultsTable:
    """Run a table's batch again from the content ids it recorded, never from its filter.

    The row labels are the recorded ones too, so a label added to the project's index since
    changes neither the rows nor the key, and the index is not read.

    Args:
        project (ProjectSession): The bound project.
        table (ResultsTable): A table made by `run_selection`.
        engine (Engine | None): The solver; None uses spectrafit-core.

    Returns:
        ResultsTable: The same inputs, so the same `batch_key`.

    Raises:
        BatchError: The table has no selection.
    """  # raised by run_selection
    if table.selection is None:
        problem = "the table records no selection, so there are no ids to replay"
        raise BatchError(problem, "run the batch with run_selection first")
    return _fit_batch(
        _selected_items(project, table.selection, [row.label for row in table.rows]),
        table.template,
        settings=table.settings,
        seed_policy=table.seed_policy,
        finding=table.finding,
        halt_on_error=table.halt_on_error,
        engine=engine,
        tau=table.tau,
        executor=table.executor,
        selection=table.selection,
    )


def _cell(number: float | None) -> str:
    """Write a float with full precision, or an empty cell for None.

    Args:
        number (float | None): The number.

    Returns:
        str: ``repr`` of the float, which reads back to the same float; empty for None.
    """
    return "" if number is None else repr(number)


def parameter_cells(row: ParameterRow) -> tuple[str, ...]:
    """Write one row of the long view as the cells of `RESULTS_CSV_COLUMNS` but ``row_count``.

    The number of rows belongs to the table, so whoever writes the table adds it.

    Args:
        row (ParameterRow): The row.

    Returns:
        tuple[str, ...]: One text per column, floats by ``repr``; an absent value is empty.
    """
    return (
        str(row.index),
        row.label,
        row.run_id,
        row.status,
        row.reason or "",
        row.patches_digest or "",
        row.name or "",
        _cell(row.value),
        _cell(row.sigma),
        row.sigma_method or "",
        "" if row.vary is None else str(row.vary).lower(),
        row.sigma_withheld or "",
        CONDITIONAL_SEPARATOR.join(row.conditional_on),
        row.kind,
    )


def results_csv(table: ResultsTable, *, annotations: AnnotationLog | None = None) -> str:
    """Write the long view of a table as CSV text.

    One row per parameter and per derived quantity of every row that has a result, and one
    empty row per item that has none, so every item appears. Values and standard errors are
    written with ``repr``, which reads back to the same float, never as a formatted
    ``value(sigma)`` string; ``sigma_method`` says how each standard error was obtained.
    There is one ``status`` column; ``kind`` tells a parameter
    from a derived quantity; ``row_count`` is the number of rows, on every one of them.

    Args:
        table (ResultsTable): The table.
        annotations (AnnotationLog | None): The annotation log of the project the table comes from;
            a table does not know its project, so without the argument there is no log.

    Returns:
        str: A header row with `RESULTS_CSV_COLUMNS`, then one row per parameter row; newline
            line ends, quoted where a cell needs it. An absent value is an empty cell. The entries
            of the log follow as comment lines after an empty line, which
            `read_results_csv` skips; without an entry the text ends with the last row.
    """
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(RESULTS_CSV_COLUMNS)
    rows = table.parameter_rows()
    writer.writerows((*parameter_cells(row), str(len(rows))) for row in rows)
    return with_log_comments(buffer.getvalue(), annotations)


def has_old_columns(header: Sequence[str], columns: Sequence[str]) -> bool:
    """Tell whether `OLD_HEADER_NEXT` turns the header into the one read here.

    The whole header is compared, so the advice is given only where it helps: a table without the
    column ``kind`` lacks more than these names and the `COUNT_COLUMNS`, and would be refused
    again.

    Args:
        header (Sequence[str]): The first line of a results table or of a report of a map.
        columns (Sequence[str]): The columns that are read here.

    Returns:
        bool: True when it has the dropped column and the old names, and is ``columns`` without the
            `COUNT_COLUMNS` after the repair.
    """
    repaired = [_RENAMED.get(name, name) for name in header if name != _DROPPED]
    known = [name for name in columns if name not in COUNT_COLUMNS]
    return {_DROPPED, *_RENAMED}.issubset(header) and repaired == known


def row_count_problem(counts: Sequence[str]) -> str | None:
    """Tell whether a table has as many lines as its column ``row_count`` states.

    Every line states the number, so any whole line that is left of a file tells how long the file
    was. Lines that contradict each other are a problem too: that is a cut inside the last number,
    or lines of two files.

    Args:
        counts (Sequence[str]): The cell ``row_count`` of every line below the header, as read.

    Returns:
        str | None: What is wrong, in one sentence without its end; None for a whole table.

    Examples:
        >>> row_count_problem(["2", "2"]) is None
        True
        >>> row_count_problem(["3", "3"])
        "the file has 2 lines below its header, but its row_count is '3': it was cut off or changed"
    """
    if not counts:
        return "the file has no line below its header: it was cut off or changed"
    for number, count in enumerate(counts, 2):
        if count != counts[0]:
            return (
                f"line {number} has another row_count than line 2: the file was cut off or changed"
            )
    if counts[0] == str(len(counts)):
        return None
    lines = "1 line" if len(counts) == 1 else f"{len(counts)} lines"
    return (
        f"the file has {lines} below its header, but its row_count is "
        f"{shorten(counts[0])}: it was cut off or changed"
    )


def _doubled_problem(rows: Sequence[ParameterRow]) -> str | None:
    """Find a row that a table has twice, which hides a lost line from ``row_count``.

    A row is known by its index, its kind and its name. A table never writes that twice: an index
    is one spectrum, the parameters and the derived quantities of a fit have names of their own,
    and a spectrum without a result has one row without a name.

    Args:
        rows (Sequence[ParameterRow]): The rows, in file order.

    Returns:
        str | None: What is wrong with the first doubled row; None when there is none.
    """
    seen: dict[tuple[int, str, str | None], int] = {}
    for number, row in enumerate(rows, 2):
        first = seen.setdefault((row.index, row.kind, row.name), number)
        if first != number:
            return f"line {number} is the same row as line {first}: the file was changed"
    return None


def _parameter_row_of(cells: Sequence[str]) -> ParameterRow:
    """Read one parameter row from the cells of a CSV row.

    Args:
        cells (Sequence[str]): One cell per column of `RESULTS_CSV_COLUMNS`; the last one,
            ``row_count``, is left to `row_count_problem`.

    Returns:
        ParameterRow: The row.

    Raises:
        ValueError: There is another number of cells, or a cell does not read as its column's type.
    """
    if len(cells) != len(RESULTS_CSV_COLUMNS):
        message = f"it has {len(cells)} cells, not {len(RESULTS_CSV_COLUMNS)}"
        raise ValueError(message)
    cell = dict(zip(RESULTS_CSV_COLUMNS, cells, strict=True))
    if cell["vary"] not in {"", "true", "false"}:
        message = "vary must be true, false or empty"
        raise ValueError(message)
    return ParameterRow.model_validate(
        {
            "index": int(cell["index"]),
            "label": cell["label"],
            "run_id": cell["run_id"],
            "status": cell["status"],
            "reason": cell["reason"] or None,
            "patches_digest": cell["patches_digest"] or None,
            "name": cell["name"] or None,
            "value": float(cell["value"]) if cell["value"] else None,
            "sigma": float(cell["sigma"]) if cell["sigma"] else None,
            "sigma_method": cell["sigma_method"] or None,
            "vary": cell["vary"] == "true" if cell["vary"] else None,
            "sigma_withheld": cell["sigma_withheld"] or None,
            "conditional_on": (
                tuple(cell["conditional_on"].split(CONDITIONAL_SEPARATOR))
                if cell["conditional_on"]
                else ()
            ),
            "kind": cell["kind"],
        }
    )


def parameter_row_at(number: int, cells: Sequence[str]) -> ParameterRow:
    """Read one parameter row, and name its line when it is none.

    Args:
        number (int): The 1-based position of the row, the header being 1.
        cells (Sequence[str]): Its cells.

    Returns:
        ParameterRow: The row.

    Raises:
        BatchError: The cells are not those of a results table.
    """
    try:
        return _parameter_row_of(cells)
    except ValueError as error:
        problem = f"line {number} is not a row of a results table: {describe(error)}"
        raise BatchError(problem, _RESULTS_NEXT) from error


def read_results_csv(text: str) -> tuple[ParameterRow, ...]:
    """Read the CSV text of `results_csv` back into parameter rows.

    The rows are read one at a time, so the first bad line ends the read. A text that was cut off,
    at the end of a line or inside one, is refused, and so is one with a line less or more
    (`row_count_problem`) or with the same row twice (`_doubled_problem`). The annotation log at the
    end of the text is skipped and does not count towards the length; entries that are missing there
    are not noticed.

    Args:
        text (str): The CSV text, with the header of `RESULTS_CSV_COLUMNS`.

    Returns:
        tuple[ParameterRow, ...]: The rows in file order; their digest equals that of the rows
            that were written, since floats are read back exactly.

    Raises:
        BatchError: ``text`` is no string, such as the path of the file, the text is longer than
            `MAX_RESULTS_CHARACTERS`, is no CSV (a cell over the csv limit of 131 072 characters),
            the header is not `RESULTS_CSV_COLUMNS` (for a table with the other column names of
            `has_old_columns` the error names the columns to change), a row has another number of
            cells, a cell does not read as its column's type, the text does not have the number of
            rows it states, or a row is there twice.
    """
    if not isinstance(text, str):
        problem = f"read_results_csv takes the text of a table, not a {type(text).__name__}"
        raise BatchError(
            problem, 'pass the text of the file: Path(...).read_text(encoding="utf-8")'
        )
    table = without_log_comments(text)
    if len(table) > MAX_RESULTS_CHARACTERS:
        problem = f"the text has {len(table)} characters, more than {MAX_RESULTS_CHARACTERS}"
        raise BatchError(problem, "write the batch as several smaller tables")
    lines = csv.reader(io.StringIO(table, newline=""))
    try:
        header = tuple(next(lines, ()))
        if header != RESULTS_CSV_COLUMNS:
            if has_old_columns(header, RESULTS_CSV_COLUMNS):
                raise BatchError(OLD_HEADER_PROBLEM, OLD_HEADER_NEXT)
            problem = "the text does not start with the header of a results table"
            raise BatchError(problem, _RESULTS_NEXT)
        rows: list[ParameterRow] = []
        counts: list[str] = []
        for number, cells in enumerate(lines, 2):
            rows.append(parameter_row_at(number, cells))
            counts.append(cells[-1])
    except csv.Error as error:
        problem = f"the text is not a CSV table: {error}"
        raise BatchError(problem, _RESULTS_NEXT) from error
    if (missing := row_count_problem(counts) or _doubled_problem(rows)) is not None:
        raise BatchError(missing, _RESULTS_NEXT)
    return tuple(rows)


def parameter_rows_digest(rows: Sequence[ParameterRow]) -> Digest:
    """Name parameter rows by the canonical JSON of their content.

    Args:
        rows (Sequence[ParameterRow]): The rows, in order.

    Returns:
        Digest: ``sha256:`` of a domain tag and the canonical JSON of the rows; every bit of
            every float and the order of the rows count.
    """
    body: JsonValue = {
        "kind": "parameter_rows",
        "rows": _JSON.validate_json(_PARAMETER_ROWS.dump_json(tuple(rows))),
    }
    return "sha256:" + hashlib.sha256(_ROWS_DOMAIN + canonical_json(body)).hexdigest()
