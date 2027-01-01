"""Every exception class SpectraFit defines is a SpectraFitError with a next step.

The message format is "<problem>. Next step: <next step>.", the text a door shows a client;
`describe` turns a caught cause into one client-safe line.
"""

import errno
import importlib
import inspect
import pickle
import pkgutil
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import AfterValidator, BaseModel, ConfigDict, TypeAdapter, ValidationError

import spectrafit
from spectrafit.assess.audit import StaleAuditError
from spectrafit.errors import (
    LogError,
    LogWriteError,
    NotYetAvailableError,
    OutputWriteError,
    SchemaError,
    SpectraFitError,
    StoreError,
    describe,
    location,
    raised_in_validation,
    shorten,
)
from spectrafit.fitting.values import InconsistentResultError
from spectrafit.mcp._bounds import ResultNotFoundError
from spectrafit.mcp._generator import ToolBudgetError, UnitSelectionError
from spectrafit.model.ascii_names import NonAsciiExpressionError, find_violations
from spectrafit.model.components import (
    ComponentKindError,
    QualifiedNameError,
    UnknownComponentError,
    UnknownParameterError,
)
from spectrafit.model.ir.document import IrDocumentError
from spectrafit.model.ir.evaluate import EvaluationError
from spectrafit.model.ir.limits import ExpressionLimitError
from spectrafit.model.ir.text import ExpressionSyntaxError
from spectrafit.model.ir.trace import TracingError
from spectrafit.model.reference_values import UnknownReferenceValueError
from spectrafit.model.templates import (
    TemplateError,
    TemplateNameClashError,
    TemplateNotFoundError,
)
from spectrafit.modules import loss_axis, stacked
from spectrafit.modules.contract import LensRowError, ModuleContractError
from spectrafit.modules.examples import ExampleNotFoundError
from spectrafit.modules.mossbauer_sites import MossbauerError
from spectrafit.modules.recipes import RecipeInputError
from spectrafit.modules.registry import ModuleNameClashError, UnknownModuleError
from spectrafit.prep.base import NoDocumentSourceError, PrepInputError
from spectrafit.project import REGISTRY, RawSignal
from spectrafit.project.approval import ApprovalDeniedError, Reason
from spectrafit.project.claims import ClaimError
from spectrafit.project.commit import CommitSetupError
from spectrafit.project.diff_basis import DiffError
from spectrafit.project.external_data import ExternalDataError, ExternalHashMismatchError
from spectrafit.project.ledger import LedgerBusyError
from spectrafit.project.operations import PlanChangedError
from spectrafit.project.paths import ProjectPathError
from spectrafit.project.recipe import LineageError, SkippedLine
from spectrafit.project.recipe_views import RecipeViewError
from spectrafit.project.replay_artefact import (
    ReplayArtefactError,
    ReplayArtefactWriteError,
    StepListVersionError,
    StoredResultMismatchError,
)
from spectrafit.project.seed_only import SeedOnlyInputError
from spectrafit.project.session import PathOutsideProjectError, ProjectBindingError
from spectrafit.project.store import ObjectStore
from spectrafit.project.watch import WatchError
from spectrafit.reading._child import ChildStopError
from spectrafit.reading._pdf_refusal import GuardRefusal, Refusal
from spectrafit.schema import SchemaVer, read_stored
from spectrafit.signal import AxisError, CoordinateError, NonUniformAxisError
from spectrafit.steps import StepOutputError
from spectrafit.steps.paths import UnresolvedPathError


def _defined_exceptions() -> list[type[BaseException]]:
    found: list[type[BaseException]] = []
    for info in pkgutil.walk_packages(spectrafit.__path__, prefix="spectrafit."):
        if info.name.endswith("__main__"):
            continue
        module = importlib.import_module(info.name)
        for _, value in inspect.getmembers(module, inspect.isclass):
            if issubclass(value, BaseException) and value.__module__ == info.name:
                found.append(value)
    return found


def test_every_defined_exception_is_a_spectrafit_error() -> None:
    offenders = sorted(
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in _defined_exceptions()
        if not issubclass(cls, SpectraFitError)
    )
    assert offenders == []


def test_the_scan_finds_every_defined_exception() -> None:
    names = {f"{cls.__module__}.{cls.__qualname__}" for cls in _defined_exceptions()}
    assert names == {
        "spectrafit.assess.audit.StaleAuditError",
        "spectrafit.assess.datatree.ArvizExtraMissingError",
        "spectrafit.assess.lenses._residuals.ModelNotFiniteError",
        "spectrafit.assess.lenses._residuals.NoScaleError",
        "spectrafit.assess.lenses._residuals.ResidualError",
        "spectrafit.assess.budget.BudgetError",
        "spectrafit.assess.lenses._residuals.TooFewPointsError",
        "spectrafit.assess.lenses.correlation.CorrelationLensError",
        "spectrafit.assess.lenses.cross_check.CrossCheckError",
        "spectrafit.assess.series._matrix.SeriesError",
        "spectrafit.assess.series.quantification.CalibrationError",
        "spectrafit.cli._adapter.ConfirmationNeededError",
        "spectrafit.modules.image_start.ImageExtraMissingError",
        "spectrafit.project.approval.ApprovalDeniedError",
        "spectrafit.model.ascii_names.NonAsciiExpressionError",
        "spectrafit.model.ir.derivative.DerivativeError",
        "spectrafit.model.ir.document.IrDocumentError",
        "spectrafit.model.ir.text.ExpressionSyntaxError",
        "spectrafit.model.ir.limits.ExpressionLimitError",
        "spectrafit.model.ir.trace.TracingError",
        "spectrafit.model.ir.evaluate.EvaluationError",
        "spectrafit.model.background.SpreadError",
        "spectrafit.model.components.ComponentKindError",
        "spectrafit.model.components.QualifiedNameError",
        "spectrafit.model.components.UnknownComponentError",
        "spectrafit.model.components.UnknownParameterError",
        "spectrafit.model.reference_values.lookup.UnknownReferenceValueError",
        "spectrafit.model.templates.library.TemplateError",
        "spectrafit.model.templates.library.TemplateNameClashError",
        "spectrafit.model.templates.library.TemplateNotFoundError",
        "spectrafit.modules.contract.LensRowError",
        "spectrafit.modules.contract.ModuleContractError",
        "spectrafit.modules.examples.ExampleNotFoundError",
        "spectrafit.modules.loss_axis.AxisError",
        "spectrafit.modules.mossbauer_sites.MossbauerError",
        "spectrafit.modules.recipes.RecipeInputError",
        "spectrafit.modules.registry.ModuleNameClashError",
        "spectrafit.modules.registry.UnknownModuleError",
        "spectrafit.modules.stacked.StackedError",
        "spectrafit.project.uncertainty.CorrelationError",
        "spectrafit.project.uncertainty.UncertaintyError",
        "spectrafit.project.staleness.StaleAtBirth",
        "spectrafit.project.working_copy.WorkingCopyError",
        "spectrafit.project.paths.ProjectPathError",
        "spectrafit.project.recipe.LineageError",
        "spectrafit.project.recipe_views.RecipeViewError",
        "spectrafit.project.watch.WatchError",
        "spectrafit.project.commit.CommitSetupError",
        "spectrafit.project.tiers.ConditionError",
        "spectrafit.project.tiers.SubtractionMismatchError",
        "spectrafit.project.operations.ViewOnlyStepError",
        "spectrafit.project.operations.PlanChangedError",
        "spectrafit.project.ledger.LedgerBusyError",
        "spectrafit.project.labels.AmbiguousLabelError",
        "spectrafit.project.labels.LabelIndexError",
        "spectrafit.project.collection_steps.CollectionError",
        "spectrafit.project.snapshots.SnapshotError",
        "spectrafit.project.labels.UnknownLabelError",
        "spectrafit.project.selection.EmptySelectionError",
        "spectrafit.project.selection.MistypedMetadataError",
        "spectrafit.project.session.ProjectBindingError",
        "spectrafit.project.session_export.SessionExportError",
        "spectrafit.project.settings.SettingsError",
        "spectrafit.project.session.PathOutsideProjectError",
        "spectrafit.mcp._bounds.ResultNotFoundError",
        "spectrafit.mcp._generator.ToolBudgetError",
        "spectrafit.mcp._generator.UnitSelectionError",
        "spectrafit.project.agent_actions.ActionProposalError",
        "spectrafit.project.agent_actions.ProposalRequiredError",
        "spectrafit.project.claims.ClaimError",
        "spectrafit.project.diff_basis.DiffError",
        "spectrafit.project.proposals.ProposalError",
        "spectrafit.project.proposals.PromoteRefusedError",
        "spectrafit.steps.paths.UnresolvedPathError",
        "spectrafit.errors.LogError",
        "spectrafit.errors.LogWriteError",
        "spectrafit.errors.NotYetAvailableError",
        "spectrafit.errors.OutputWriteError",
        "spectrafit.errors.SchemaError",
        "spectrafit.errors.SpecError",
        "spectrafit.errors.SpectraFitError",
        "spectrafit.errors.StoreError",
        "spectrafit.fitting.batch.BatchError",
        "spectrafit.fitting.design.DesignError",
        "spectrafit.fitting.doe.ScipyExtraMissingError",
        "spectrafit.fitting.executors.SlurmError",
        "spectrafit.fitting.map_fit.MapFitError",
        "spectrafit.fitting.seed.SeedError",
        "spectrafit.fitting.types.FitError",
        "spectrafit.fitting.values.InconsistentResultError",
        "spectrafit.prep.base.NoDocumentSourceError",
        "spectrafit.prep.base.PrepInputError",
        "spectrafit.reading._files.FrameOverCapError",
        "spectrafit.reading._files.ReadError",
        "spectrafit.reading._child.ChildStopError",
        "spectrafit.reading._pdf_refusal.GuardRefusal",
        "spectrafit.reading.columns.TableTooLargeError",
        "spectrafit.reading.detect.FormatNotDetectedError",
        "spectrafit.reading.pdf_tables.OcrEngineMissingError",
        "spectrafit.reading.pdf_tables.PdfExtraMissingError",
        "spectrafit.reading.pdf_tables.PdfProcessError",
        "spectrafit.reading.pdf_tables.PdfTooLargeError",
        "spectrafit.reading.long.NonRectangularGridError",
        "spectrafit.reading.hdf5.Hdf5ProcessError",
        "spectrafit.reading.nexus.Hdf5ExtraMissingError",
        "spectrafit.reading.nexus.Hdf5TooLargeError",
        "spectrafit.report.experiment.ExperimentError",
        "spectrafit.report.model.ReportError",
        "spectrafit.report.model.ReportWriteError",
        "spectrafit.report.orient.OrientError",
        "spectrafit.report.orient.PolarsExtraMissingError",
        "spectrafit.report.orient.PyarrowExtraMissingError",
        "spectrafit.report.synthetic_steps.SyntheticRecordError",
        "spectrafit.report.verify.VerificationRefusedError",
        "spectrafit.report.longhand.program.LonghandRefusedError",
        "spectrafit.project.numbers.FormatError",
        "spectrafit.show.build.FigureBuildError",
        "spectrafit.show.result_step.AmbiguousResultError",
        "spectrafit.show.result_step.StoredResultError",
        "spectrafit.show.result_step.UnreadableResultError",
        "spectrafit.show.result_step.UnreproducedResultError",
        "spectrafit.show.spec.FigureError",
        "spectrafit.show.validate.FigureRuleError",
        "spectrafit.signal._coords.AxisError",
        "spectrafit.signal._coords.CoordinateError",
        "spectrafit.signal._coords.GridError",
        "spectrafit.signal._coords.NonUniformAxisError",
        "spectrafit.signal.integral.RangeDataError",
        "spectrafit.signal.roots.PolynomialError",
        "spectrafit.synthetic.gate_cases.GateError",
        "spectrafit.synthetic.generate.SyntheticError",
        "spectrafit.synthetic.template.TemplateFitError",
        "spectrafit.project.external_data.ExternalDataError",
        "spectrafit.project.external_data.ExternalHashMismatchError",
        "spectrafit.project.replay_artefact.ReplayArtefactError",
        "spectrafit.project.replay_artefact.ReplayArtefactWriteError",
        "spectrafit.project.replay_artefact.StepListVersionError",
        "spectrafit.project.replay_artefact.StoredResultMismatchError",
        "spectrafit.project.saved_actions.ActionError",
        "spectrafit.project.sameness.MixedEpochsError",
        "spectrafit.project.seed_only.SeedOnlyInputError",
        "spectrafit.steps.StepOutputError",
        "spectrafit.notebook.marimo.MarimoExtraMissingError",
        "spectrafit.steps.plugins.PluginNotInstalledError",
        "spectrafit.schema.human_files.HumanFileFormatError",
    }


@pytest.mark.parametrize(
    ("dotted", "builtin"),
    [
        ("spectrafit.project.store.StoreError", RuntimeError),
        ("spectrafit.project.StoreError", RuntimeError),
        ("spectrafit.schema.io.SchemaError", ValueError),
        ("spectrafit.schema.SchemaError", ValueError),
        ("spectrafit.project.annotations.LogError", ValueError),
        ("spectrafit.project.LogError", ValueError),
    ],
)
def test_builtin_base_is_kept_for_existing_callers(dotted: str, builtin: type[Exception]) -> None:
    module, name = dotted.rsplit(".", 1)
    cls = getattr(importlib.import_module(module), name)
    assert cls is getattr(importlib.import_module("spectrafit.errors"), name)
    assert issubclass(cls, SpectraFitError)
    assert issubclass(cls, builtin)


def test_message_has_a_problem_and_a_next_step() -> None:
    error = SpectraFitError("object x is missing", next_step="check the id")
    assert error.problem == "object x is missing"
    assert error.next_step == "check the id"
    assert error.args == ("object x is missing", "check the id")
    assert str(error) == "object x is missing. Next step: check the id."


@pytest.mark.parametrize("ending", [".", ". ", "..", " ", " . "])
def test_trailing_dots_and_spaces_are_stripped(ending: str) -> None:
    error = SpectraFitError(f"x{ending}", f"do y{ending}")
    assert error.problem == "x"
    assert error.next_step == "do y"
    assert str(error) == "x. Next step: do y."


def test_only_dots_and_spaces_are_stripped() -> None:
    error = SpectraFitError("fix X", "add XX")
    assert str(error) == "fix X. Next step: add XX."


def test_inner_dots_are_kept() -> None:
    error = SpectraFitError("a.b. c", "run x.y")
    assert str(error) == "a.b. c. Next step: run x.y."


def _ascii_error() -> NonAsciiExpressionError:
    return NonAsciiExpressionError(find_violations("μ"))


@pytest.mark.parametrize(
    "error",
    [
        SpectraFitError("p", "n"),
        SchemaError("p", "n"),
        StoreError("p", "n"),
        LogError("p", "n"),
        LogWriteError("p", "n"),
        OutputWriteError("p", "n"),
        ApprovalDeniedError(Reason.PLAN_MISMATCH),
        _ascii_error(),
        ExpressionSyntaxError("p", "n"),
        ExpressionLimitError("depth", 65, 64),
        TracingError("p", "n"),
        EvaluationError("p", "n"),
        IrDocumentError("p", "n"),
        NotYetAvailableError("chirp_correct", "a later release", "chirp correction"),
        PrepInputError("p", "n"),
        NoDocumentSourceError("p", "n"),
        AxisError("p", "n"),
        CoordinateError("p", "n"),
        NonUniformAxisError("p", "n"),
        ExternalDataError("p", "n"),
        ExternalHashMismatchError("p", "n"),
        ReplayArtefactError("p", "n"),
        ReplayArtefactWriteError("p", "n"),
        StepListVersionError("p", "n"),
        StoredResultMismatchError("p", "n"),
        SeedOnlyInputError("p", "n"),
        ProjectPathError("p", "n"),
        LineageError("p", "n"),
        RecipeViewError("p", "n"),
        WatchError("p", "n"),
        CommitSetupError("p", "n"),
        LineageError(
            "p",
            "n",
            skipped=(SkippedLine(operation_id=2, kind="fit", reason="plan_hash_head", why="w"),),
        ),
        UnknownComponentError("p", "n"),
        ComponentKindError("p", "n"),
        UnknownParameterError("p", "n"),
        QualifiedNameError("p", "n"),
        InconsistentResultError("p", "n"),
        UnknownReferenceValueError("p", "n"),
        TemplateError("p", "n"),
        TemplateNameClashError("p", "n"),
        TemplateNotFoundError("p", "n"),
        ModuleContractError("m", "kernels", "p", "n"),
        LensRowError("p", "n"),
        ExampleNotFoundError("p", "n"),
        loss_axis.AxisError("p", "n"),
        MossbauerError("p", "n"),
        RecipeInputError("p", "n"),
        ModuleNameClashError("p", "n"),
        UnknownModuleError("p", "n"),
        stacked.StackedError("p", "n"),
        ChildStopError("deadline", "p"),
        GuardRefusal(Refusal(kind="render_pixels", value=7, page=2)),
        StepOutputError("p", "n"),
        PlanChangedError("p", "n"),
        LedgerBusyError("p", "n"),
        ProjectBindingError("p", "n"),
        PathOutsideProjectError("p", "n"),
        ResultNotFoundError("p", "n"),
        ToolBudgetError("p", "n"),
        UnitSelectionError("p", "n"),
        ClaimError("p", "n"),
        DiffError("p", "n"),
        UnresolvedPathError("p", "n"),
        StaleAuditError("p", "n"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_every_error_class_pickles_to_an_equal_error(error: SpectraFitError) -> None:
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert type(copy) is type(error)
    assert copy.args == error.args
    assert str(copy) == str(error)
    assert (copy.problem, copy.next_step) == (error.problem, error.next_step)
    assert vars(copy) == vars(error)


def test_the_preview_missing_refusal_pickles_with_its_reason() -> None:
    error = ApprovalDeniedError(Reason.PREVIEW_MISSING)
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert copy.reason is Reason.PREVIEW_MISSING
    assert str(copy) == str(error)


def test_the_reader_carriers_have_their_exact_text() -> None:
    """A stopped child and a guard refusal name their next step word for word."""
    assert str(ChildStopError("deadline", "the child passed its deadline")) == (
        "the child passed its deadline. "
        "Next step: check the input, or raise the limit named in the message."
    )
    refusal = GuardRefusal(Refusal(kind="render_pixels", value=7, page=2))
    assert str(refusal) == (
        "the PDF guard refused the read (render_pixels). Next step: turn it into its error."
    )


def test_approval_error_pickles_with_its_reason() -> None:
    copy = pickle.loads(pickle.dumps(ApprovalDeniedError(Reason.EXPIRED)))  # noqa: S301
    assert copy.reason is Reason.EXPIRED


def test_ascii_error_pickles_with_its_violations() -> None:
    error = _ascii_error()
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert copy.violations == error.violations


# ---------------------------------------------------------------- describe


class _Three(BaseModel):
    a: int
    b: int
    c: int
    d: int = 0
    e: int = 0


def _validation_error(data: dict[str, str]) -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        _Three.model_validate(data)
    return caught.value


def test_describe_lists_up_to_three_validation_errors_by_location() -> None:
    error = _validation_error({"a": "x", "b": "y"})
    assert describe(error) == (
        "a: Input should be a valid integer, unable to parse string as an integer; "
        "b: Input should be a valid integer, unable to parse string as an integer; "
        "c: Field required"
    )


def test_describe_counts_the_validation_errors_beyond_three() -> None:
    four = _validation_error({"a": "x", "b": "y", "d": "z"})
    assert describe(four).endswith("; c: Field required (+1 more)")
    five = _validation_error({"a": "x", "b": "y", "d": "z", "e": "w"})
    assert describe(five).endswith("; c: Field required (+2 more)")


def test_describe_names_a_nested_location_with_dots_and_hides_the_input() -> None:
    adapter = TypeAdapter(dict[str, list[int]])
    with pytest.raises(ValidationError) as caught:
        adapter.validate_python({"rows": [1, "secret"]})
    assert describe(caught.value) == (
        "rows.1: Input should be a valid integer, unable to parse string as an integer"
    )


def test_describe_calls_an_empty_location_value() -> None:
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(int).validate_python("x")
    assert describe(caught.value) == (
        "value: Input should be a valid integer, unable to parse string as an integer"
    )


def test_describe_gives_the_os_error_text_without_the_path() -> None:
    error = PermissionError(errno.EACCES, "Permission denied", "/private/secret/file")
    assert describe(error) == "Permission denied"


def test_describe_gives_the_class_name_of_an_os_error_without_text() -> None:
    assert describe(FileNotFoundError()) == "FileNotFoundError"


def test_describe_gives_the_problem_of_a_spectrafit_error() -> None:
    assert describe(SchemaError("bad body.", "fix it")) == "bad body"


def test_describe_gives_the_first_line_of_any_other_error() -> None:
    assert describe(ValueError("first line\nsecond line")) == "first line"


@pytest.mark.parametrize(
    ("error", "name"),
    [(LookupError(), "LookupError"), (ValueError("\nsecond line"), "ValueError")],
)
def test_describe_gives_the_class_name_when_the_first_line_is_empty(
    error: Exception, name: str
) -> None:
    assert describe(error) == name


def test_describe_bounds_a_huge_unknown_key() -> None:
    class _Strict(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

    huge_key = "k" * (4 * 1024 * 1024)
    with pytest.raises(ValidationError) as caught:
        _Strict.model_validate({huge_key: 1})
    shown = describe(caught.value)
    assert len(shown) < BOUNDED, shown[:BOUNDED]
    assert shown == "k" * 80 + "\u2026 (4194304 characters): Extra inputs are not permitted"


# ---------------------------------------------------------------- location


def test_location_joins_the_parts_with_dots() -> None:
    assert location(("rows", 1, "note")) == "rows.1.note"


def test_location_calls_an_empty_location_value() -> None:
    assert location(()) == "value"


def test_location_keeps_a_key_of_exactly_the_limit() -> None:
    assert location(("x" * 80,)) == "x" * 80


def test_location_cuts_a_key_one_past_the_limit_and_counts_its_characters() -> None:
    assert location(("x" * 81, 2)) == "x" * 80 + "\u2026 (81 characters).2"


# ---------------------------------------------------------------- shorten

#: A 4 MiB content id: caller input that must not come back in full.
HUGE_ID = "sha256:" + "a" * (4 * 1024 * 1024)
#: Upper bound of a message that echoes a huge caller value.
BOUNDED = 300


def test_shorten_returns_a_short_repr_unchanged() -> None:
    assert shorten("abc") == "'abc'"


def test_shorten_keeps_a_repr_of_exactly_the_limit() -> None:
    text = "x" * 78  # repr: 80 characters with the quotes
    assert shorten(text) == repr(text)


def test_shorten_cuts_a_repr_one_past_the_limit_and_counts_the_characters() -> None:
    text = "x" * 79  # repr: 81 characters
    assert shorten(text) == "'" + "x" * 79 + "\u2026 (79 characters)"


def test_shorten_takes_another_limit() -> None:
    assert shorten("abcdef", limit=4) == "'abc\u2026 (6 characters)"
    assert shorten("abcdef", limit=8) == "'abcdef'"


def test_shorten_counts_the_text_not_its_repr() -> None:
    text = "\n" * 100  # repr doubles every character
    assert shorten(text) == repr(text)[:80] + "\u2026 (100 characters)"


def _bounded(error: SpectraFitError) -> str:
    message = str(error)
    assert len(message) < BOUNDED, message[:BOUNDED]
    assert shorten(HUGE_ID) in message
    return message


def test_a_huge_content_id_is_bounded_by_the_object_store(tmp_path: Path) -> None:
    with pytest.raises(StoreError) as caught:
        ObjectStore(root=tmp_path).get(RawSignal, HUGE_ID, REGISTRY)
    _bounded(caught.value)


def test_a_huge_content_id_is_bounded_by_read_stored() -> None:
    with pytest.raises(SchemaError) as caught:
        read_stored(RawSignal, b"{}", REGISTRY, HUGE_ID)
    _bounded(caught.value)


def test_a_huge_schemaver_text_is_bounded() -> None:
    with pytest.raises(SchemaError) as caught:
        SchemaVer.parse(HUGE_ID)
    _bounded(caught.value)


def _refuse(text: str) -> str:
    raise ExpressionLimitError(limit="characters", value=len(text), bound=1)


def test_the_error_of_a_validator_is_taken_out_only_if_it_is_the_only_one() -> None:
    adapter = TypeAdapter(list[Annotated[str, AfterValidator(_refuse)]])
    with pytest.raises(ValidationError) as one:
        adapter.validate_python(["ab"])
    with pytest.raises(ValidationError) as two:
        adapter.validate_python(["ab", "abc"])
    found = raised_in_validation(one.value, ExpressionLimitError)
    assert found is not None
    assert found.value == 2
    assert raised_in_validation(one.value, SchemaError) is None
    assert raised_in_validation(two.value, ExpressionLimitError) is None
