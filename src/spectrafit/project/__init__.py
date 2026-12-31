"""The project unit: store objects, annotation log, and the write approval flow.

Content hashes and operation digests, frozen arrays, tier documents and the annotation log;
the confirm-token gate (`approval`) and the dry-run/commit flow with its operation log
(`operations`), the project's history. May import from `spectrafit.schema` and
`spectrafit.steps`; neither imports this package.
"""

from spectrafit.project.annotations import (
    Annotation,
    AnnotationLog,
    DecideQc,
    LogEntry,
    LogError,
    QcState,
    Retraction,
    WithdrawQc,
    annotations_for,
    qc_state,
    stale_annotations,
)
from spectrafit.project.arrays import FrozenArray, NullableArray
from spectrafit.project.conditions import Condition
from spectrafit.project.csv_export import export_parameters_csv
from spectrafit.project.hashing import (
    NUMERICS_EPOCH,
    ContentHash,
    content_hash,
    content_hash_of_body,
    plan_hash,
    plan_preimage,
)
from spectrafit.project.metadata import Metadata, MetaItem, Note
from spectrafit.project.registry import REGISTRY
from spectrafit.project.store import ObjectStore, StoreError
from spectrafit.project.tiers import (
    DerivedTable,
    FitSettingsRecord,
    ModelledResult,
    OperationRef,
    ParameterValue,
    PreparedSignal,
    RawSignal,
    ResidualCorrelation,
    ResultRow,
    SolverName,
    SourceFile,
    Tier,
)
from spectrafit.project.uncertainty import CorrelationError, Covariance, corr

__all__ = [
    "NUMERICS_EPOCH",
    "REGISTRY",
    "Annotation",
    "AnnotationLog",
    "Condition",
    "ContentHash",
    "CorrelationError",
    "Covariance",
    "DecideQc",
    "DerivedTable",
    "FitSettingsRecord",
    "FrozenArray",
    "LogEntry",
    "LogError",
    "MetaItem",
    "Metadata",
    "ModelledResult",
    "Note",
    "NullableArray",
    "ObjectStore",
    "OperationRef",
    "ParameterValue",
    "PreparedSignal",
    "QcState",
    "RawSignal",
    "ResidualCorrelation",
    "ResultRow",
    "Retraction",
    "SolverName",
    "SourceFile",
    "StoreError",
    "Tier",
    "WithdrawQc",
    "annotations_for",
    "content_hash",
    "content_hash_of_body",
    "corr",
    "export_parameters_csv",
    "plan_hash",
    "plan_preimage",
    "qc_state",
    "stale_annotations",
]
