"""The exit codes of the `sf` command line: one closed table, the only place they are written.

Codes come from the exact class of a `SpectraFitError`, never from a builtin base, and the table has
no default: `tests/test_cli_exit_codes.py` walks every subclass of `SpectraFitError` in the whole
package and requires an entry for each. An exception outside the hierarchy exits `INTERNAL`. Classes
are keyed by ``(module, qualname)``, so reading the table imports no unit module and `sf --help`
stays light.

`ReportError`, `ReplayArtefactError` and `LogError` stay `DATA`: they are the read and content
side. Each has a write-side sibling class (`ReportWriteError`, `ReplayArtefactWriteError`,
`LogWriteError`) for a refused or failed output place, which is `IO_ERROR`, as
`OutputWriteError` is.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

type ExitCode = Literal[0, 1, 64, 65, 66, 69, 70, 74, 75, 77, 78, 80, 130]
"""Every code the command line itself sets; `sf verify` alone passes 2 to 11 through."""

OK: Final = 0
"""The command ran."""
ABORTED: Final = 1
"""A prompt was aborted, not by Ctrl-C."""
USAGE: Final = 64
"""Wrong usage: an unknown option or command, or a step input that does not validate."""
DATA: Final = 65
"""Bad input data, reading failures included."""
NOT_FOUND: Final = 66
"""A named input was not found."""
UNAVAILABLE: Final = 69
"""Not available: a missing extra, program or feature."""
INTERNAL: Final = 70
"""Internal: a foreign exception, or an own class that means a broken contract."""
IO_ERROR: Final = 74
"""An I/O error of the store or of an output."""
TEMPORARY: Final = 75
"""A temporary failure; a retry may help."""
NOT_PERMITTED: Final = 77
"""Not permitted, or a confirmation is needed."""
SETUP: Final = 78
"""Setup: no project or store is bound."""
NOT_COMPLETED: Final = 80
"""The computation did not complete."""
INTERRUPTED: Final = 130
"""Ctrl-C."""

EXIT_CODES: Final[Mapping[tuple[str, str], ExitCode]] = MappingProxyType(
    {
        ("spectrafit.assess.audit", "StaleAuditError"): 70,
        ("spectrafit.assess.budget", "BudgetError"): 65,
        ("spectrafit.assess.datatree", "ArvizExtraMissingError"): 69,
        ("spectrafit.assess.lenses._residuals", "ModelNotFiniteError"): 80,
        ("spectrafit.assess.lenses._residuals", "NoScaleError"): 80,
        ("spectrafit.assess.lenses._residuals", "ResidualError"): 65,
        ("spectrafit.assess.lenses._residuals", "TooFewPointsError"): 65,
        ("spectrafit.assess.lenses.correlation", "CorrelationLensError"): 65,
        ("spectrafit.assess.lenses.cross_check", "CrossCheckError"): 80,
        ("spectrafit.assess.series._matrix", "SeriesError"): 65,
        ("spectrafit.assess.series.quantification", "CalibrationError"): 65,
        ("spectrafit.cli._adapter", "ConfirmationNeededError"): 77,
        ("spectrafit.errors", "LogError"): 65,
        ("spectrafit.errors", "LogWriteError"): 74,
        ("spectrafit.errors", "NotYetAvailableError"): 69,
        ("spectrafit.errors", "SchemaError"): 65,
        ("spectrafit.errors", "SpecError"): 64,
        ("spectrafit.errors", "StoreError"): 74,
        ("spectrafit.fitting.batch", "BatchError"): 65,
        ("spectrafit.fitting.design", "DesignError"): 65,
        ("spectrafit.fitting.doe", "ScipyExtraMissingError"): 69,
        ("spectrafit.fitting.executors", "SlurmError"): 75,
        ("spectrafit.fitting.map_fit", "MapFitError"): 65,
        ("spectrafit.fitting.seed", "SeedError"): 65,
        ("spectrafit.fitting.types", "FitError"): 80,
        ("spectrafit.fitting.values", "InconsistentResultError"): 70,
        ("spectrafit.mcp._bounds", "ResultNotFoundError"): 66,
        ("spectrafit.mcp._generator", "ToolBudgetError"): 70,
        ("spectrafit.mcp._generator", "UnitSelectionError"): 78,
        ("spectrafit.model.ascii_names", "NonAsciiExpressionError"): 65,
        ("spectrafit.model.background", "SpreadError"): 65,
        ("spectrafit.model.components", "ComponentKindError"): 65,
        ("spectrafit.model.components", "QualifiedNameError"): 65,
        ("spectrafit.model.components", "UnknownComponentError"): 65,
        ("spectrafit.model.components", "UnknownParameterError"): 65,
        ("spectrafit.model.ir.derivative", "DerivativeError"): 65,
        ("spectrafit.model.ir.document", "IrDocumentError"): 65,
        ("spectrafit.model.ir.evaluate", "EvaluationError"): 65,
        ("spectrafit.model.ir.limits", "ExpressionLimitError"): 65,
        ("spectrafit.model.ir.text", "ExpressionSyntaxError"): 65,
        ("spectrafit.model.ir.trace", "TracingError"): 65,
        ("spectrafit.model.reference_values.lookup", "UnknownReferenceValueError"): 66,
        ("spectrafit.model.templates.library", "TemplateError"): 65,
        ("spectrafit.model.templates.library", "TemplateNameClashError"): 65,
        ("spectrafit.model.templates.library", "TemplateNotFoundError"): 66,
        ("spectrafit.modules.contract", "LensRowError"): 65,
        ("spectrafit.modules.contract", "ModuleContractError"): 65,
        ("spectrafit.modules.examples", "ExampleNotFoundError"): 66,
        ("spectrafit.modules.image_start", "ImageExtraMissingError"): 69,
        ("spectrafit.modules.loss_axis", "AxisError"): 65,
        ("spectrafit.modules.mossbauer_sites", "MossbauerError"): 65,
        ("spectrafit.modules.recipes", "RecipeInputError"): 65,
        ("spectrafit.modules.registry", "ModuleNameClashError"): 65,
        ("spectrafit.modules.registry", "UnknownModuleError"): 66,
        ("spectrafit.modules.stacked", "StackedError"): 65,
        ("spectrafit.notebook.marimo", "MarimoExtraMissingError"): 69,
        ("spectrafit.prep.base", "NoDocumentSourceError"): 78,
        ("spectrafit.prep.base", "PrepInputError"): 65,
        ("spectrafit.project.approval", "ApprovalDeniedError"): 77,
        ("spectrafit.project.commit", "CommitSetupError"): 78,
        ("spectrafit.project.ledger", "LedgerBusyError"): 75,
        ("spectrafit.project.numbers", "FormatError"): 65,
        ("spectrafit.project.operations", "PlanChangedError"): 75,
        ("spectrafit.project.operations", "ViewOnlyStepError"): 70,
        ("spectrafit.project.paths", "ProjectPathError"): 66,
        ("spectrafit.project.external_data", "ExternalDataError"): 66,
        ("spectrafit.project.external_data", "ExternalHashMismatchError"): 65,
        ("spectrafit.project.recipe", "LineageError"): 65,
        ("spectrafit.schema.human_files", "HumanFileFormatError"): 65,
        ("spectrafit.project.recipe_views", "RecipeViewError"): 65,
        ("spectrafit.project.replay_artefact", "ReplayArtefactError"): 65,
        ("spectrafit.project.replay_artefact", "ReplayArtefactWriteError"): 74,
        ("spectrafit.project.replay_artefact", "StepListVersionError"): 65,
        ("spectrafit.project.replay_artefact", "StoredResultMismatchError"): 65,
        ("spectrafit.project.session", "PathOutsideProjectError"): 77,
        ("spectrafit.project.watch", "WatchError"): 65,
        ("spectrafit.project.agent_actions", "ActionProposalError"): 65,
        ("spectrafit.project.agent_actions", "ProposalRequiredError"): 77,
        ("spectrafit.project.claims", "ClaimError"): 65,
        ("spectrafit.project.diff_basis", "DiffError"): 65,
        ("spectrafit.project.proposals", "PromoteRefusedError"): 77,
        ("spectrafit.project.proposals", "ProposalError"): 65,
        ("spectrafit.project.labels", "AmbiguousLabelError"): 65,
        ("spectrafit.project.labels", "LabelIndexError"): 65,
        ("spectrafit.project.collection_steps", "CollectionError"): 65,
        ("spectrafit.project.snapshots", "SnapshotError"): 65,
        ("spectrafit.project.labels", "UnknownLabelError"): 66,
        ("spectrafit.project.saved_actions", "ActionError"): 65,
        ("spectrafit.project.seed_only", "SeedOnlyInputError"): 65,
        ("spectrafit.project.sameness", "MixedEpochsError"): 65,
        ("spectrafit.project.selection", "EmptySelectionError"): 65,
        ("spectrafit.project.selection", "MistypedMetadataError"): 65,
        ("spectrafit.project.session", "ProjectBindingError"): 78,
        ("spectrafit.project.session_export", "SessionExportError"): 65,
        ("spectrafit.project.settings", "SettingsError"): 78,
        ("spectrafit.project.staleness", "StaleAtBirth"): 65,
        ("spectrafit.project.tiers", "ConditionError"): 65,
        ("spectrafit.project.tiers", "SubtractionMismatchError"): 65,
        ("spectrafit.project.uncertainty", "CorrelationError"): 80,
        ("spectrafit.project.uncertainty", "UncertaintyError"): 80,
        ("spectrafit.project.working_copy", "WorkingCopyError"): 65,
        ("spectrafit.reading._child", "ChildStopError"): 65,
        ("spectrafit.reading._files", "FrameOverCapError"): 65,
        ("spectrafit.reading._files", "ReadError"): 65,
        ("spectrafit.reading._pdf_refusal", "GuardRefusal"): 70,
        ("spectrafit.reading.columns", "TableTooLargeError"): 65,
        ("spectrafit.reading.detect", "FormatNotDetectedError"): 65,
        ("spectrafit.reading.hdf5", "Hdf5ProcessError"): 65,
        ("spectrafit.reading.long", "NonRectangularGridError"): 65,
        ("spectrafit.reading.nexus", "Hdf5ExtraMissingError"): 69,
        ("spectrafit.reading.nexus", "Hdf5TooLargeError"): 65,
        ("spectrafit.reading.pdf_tables", "OcrEngineMissingError"): 69,
        ("spectrafit.reading.pdf_tables", "PdfExtraMissingError"): 69,
        ("spectrafit.reading.pdf_tables", "PdfProcessError"): 65,
        ("spectrafit.reading.pdf_tables", "PdfTooLargeError"): 65,
        ("spectrafit.report.experiment", "ExperimentError"): 65,
        ("spectrafit.report.model", "ReportError"): 65,
        ("spectrafit.report.model", "ReportWriteError"): 74,
        ("spectrafit.report.orient", "OrientError"): 65,
        ("spectrafit.report.orient", "PolarsExtraMissingError"): 69,
        ("spectrafit.report.orient", "PyarrowExtraMissingError"): 69,
        ("spectrafit.report.longhand.program", "LonghandRefusedError"): 65,
        ("spectrafit.report.synthetic_steps", "SyntheticRecordError"): 65,
        ("spectrafit.report.verify", "VerificationRefusedError"): 65,
        ("spectrafit.show.build", "FigureBuildError"): 65,
        ("spectrafit.show.result_step", "AmbiguousResultError"): 65,
        ("spectrafit.show.result_step", "StoredResultError"): 66,
        ("spectrafit.show.result_step", "UnreproducedResultError"): 65,
        ("spectrafit.show.result_step", "UnreadableResultError"): 74,
        ("spectrafit.show.spec", "FigureError"): 65,
        ("spectrafit.show.validate", "FigureRuleError"): 65,
        ("spectrafit.signal._coords", "AxisError"): 65,
        ("spectrafit.signal._coords", "CoordinateError"): 65,
        ("spectrafit.signal._coords", "GridError"): 65,
        ("spectrafit.signal._coords", "NonUniformAxisError"): 65,
        ("spectrafit.signal.integral", "RangeDataError"): 65,
        ("spectrafit.signal.roots", "PolynomialError"): 65,
        ("spectrafit.steps", "StepOutputError"): 70,
        ("spectrafit.steps.paths", "UnresolvedPathError"): 70,
        ("spectrafit.steps.plugins", "PluginNotInstalledError"): 69,
        ("spectrafit.synthetic.gate_cases", "GateError"): 65,
        ("spectrafit.synthetic.generate", "SyntheticError"): 65,
        ("spectrafit.synthetic.template", "TemplateFitError"): 80,
        ("spectrafit.errors", "OutputWriteError"): 74,
    }
)
"""Exit code by the exact class of an own error, keyed ``(module, qualname)``."""


def class_key(error_class: type[BaseException]) -> tuple[str, str]:
    """Name an exception class the way `EXIT_CODES` keys it.

    Args:
        error_class (type[BaseException]): The class.

    Returns:
        tuple[str, str]: Its module and its qualified name in that module.
    """
    return (error_class.__module__, error_class.__qualname__)


def exit_code_of_class(error_class: type[BaseException]) -> ExitCode:
    """Return the exit code of an exception class: its exact table entry, else `INTERNAL`.

    A subclass does not inherit the code of its base: an own class without an entry is a
    broken contract (a test fails on it), and anything foreign is internal.

    Args:
        error_class (type[BaseException]): The class of the raised error.

    Returns:
        ExitCode: The table entry of exactly that class, or `INTERNAL`.
    """
    return EXIT_CODES.get(class_key(error_class), INTERNAL)
