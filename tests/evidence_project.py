"""A synthetic project for the every-number walker: read, prep, fit, T0, derived, report.

The chain: a raw signal is read into a bound project, regridded, despiked
and smoothed, committed (a fresh-process replay), fitted (the fit carries its T0 uncertainty
and the height, area and FWHM of the peak), stored as an L2 `ModelledResult` and an L3
`DerivedTable` of the derived quantities, and reported with the recipe's filter responses and
two figures. `stored_documents` reads every object of the store back, so the walker meets what
was really stored, not only what the test put.

No library step writes a `DerivedTable` yet; the project stores one built from the fit's
derived quantities, each value with its sigma (a quantity without a value or a sigma has no
row: a `ResultRow` cannot state the reason, which is why the pair is in the walker's baseline).
"""

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.assess.lenses.filter_response import filter_responses
from spectrafit.fitting import (
    FitRequest,
    FitResult,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.despike import Despike, Hampel
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import SavitzkyGolay, Smooth
from spectrafit.project import REGISTRY
from spectrafit.project.commit import commit_result
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.paths import StoredStep
from spectrafit.project.recipe import Lineage, document_of, documents_on_path, lineage_of
from spectrafit.project.session import init_project, open_project
from spectrafit.project.tiers import (
    DerivedTable,
    OperationRef,
    PreparedSignal,
    RawSignal,
    ResultRow,
    SourceFile,
)
from spectrafit.project.uncertainty import Sigma
from spectrafit.report.build import build_report
from spectrafit.report.model import Report
from spectrafit.schema import Document
from spectrafit.show.builders import fit_figure, qq_figure
from spectrafit.steps.paths import PathPolicy

MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.5, min=0.0),
            center=ParameterSpec(value=7119.0),
            sigma=ParameterSpec(value=2.0, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
FIT = OperationRef(name="fit", digest="sha256:" + "cd" * 32)
DERIVE = OperationRef(name="derive", digest="sha256:" + "ce" * 32)
TEMPERATURE = Condition(name="temperature", value=295.15, sigma=0.5, unit="K")


class EvidenceProject(BaseModel):
    """What the synthetic project left: its store root, its fit and its report.

    Attributes:
        root (Path): The project folder.
        fit (FitResult): The fit of the prepared signal.
        report (Report): The report of the fit, with filters and figures.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    root: Path
    fit: FitResult
    report: Report


def _raw() -> RawSignal:
    """Write the raw signal: a noisy Gaussian on a slope, measured at a stated temperature.

    Returns:
        RawSignal: 161 points from 7100 to 7140 eV, seed 11.
    """
    axis = np.linspace(7100.0, 7140.0, 161)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = values + np.random.default_rng(11).normal(0.0, 0.02, axis.size)
    return RawSignal(
        axis=axis,
        values=values,
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/evidence.dat", sha256="sha256:" + "22" * 32),
        conditions=(TEMPERATURE,),
    )


def _derived_table(fit: FitResult, parent: str) -> DerivedTable:
    """Store the fit's derived quantities that have a value and a sigma as an L3 table.

    Args:
        fit (FitResult): The fit.
        parent (str): Content id of the stored `ModelledResult`.

    Returns:
        DerivedTable: One ``ok`` row per such quantity.
    """
    rows = tuple(
        ResultRow(
            quantity=d.name,
            value=d.value,
            sigma=d.sigma.value,
            unit=d.unit,
            status="ok",
            provenance=parent,
        )
        for d in fit.derived
        if d.value is not None and isinstance(d.sigma, Sigma)
    )
    return DerivedTable(parents=(parent,), rows=rows, operation=DERIVE)


def build_project(root: Path) -> EvidenceProject:
    """Run the chain read, regrid, despike, smooth, commit, fit, store, derive and report.

    Args:
        root (Path): An empty folder that does not exist yet.

    Returns:
        EvidenceProject: The bound project's root, the fit and the report.
    """
    root.mkdir(parents=True)
    init_project(root)
    session = open_project(root, policy=PathPolicy.LOCATE)
    raw = _raw()
    session.store.put(raw)
    workspace = session.workspace.with_document(raw)
    regrid = Regrid(
        source=content_hash(raw),
        method="linear",
        target=UniformAxis(start=7105.0, stop=7135.0, step=0.25),
    )
    workspace, output = workspace.run(regrid)
    despike = Despike(source=content_hash(document_of(output)), method=Hampel(window_x=2.0))
    workspace, output = workspace.run(despike)
    smooth = Smooth(
        source=content_hash(document_of(output)), method=SavitzkyGolay(window=9, polyorder=2)
    )
    workspace, output = workspace.run(smooth)
    session.replace_workspace(workspace)
    prepared = document_of(output)
    assert isinstance(prepared, PreparedSignal)
    assert commit_result(prepared, workspace, session.runs).stored
    fit = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(prepared)))
    stored = modelled_result(
        fit,
        parents=(content_hash(prepared),),
        operation=FIT,
        parent_conditions=(prepared.conditions,),
    )
    result_hash = session.store.put(stored)
    session.store.put(_derived_table(fit, result_hash))
    lineage = lineage_of(prepared, workspace)
    assert isinstance(lineage, Lineage)
    filters = filter_responses(lineage.recipe.steps, documents_on_path(lineage, workspace))
    figures = (
        fit_figure(fit, x_label="energy", x_unit="eV", y_label="intensity", y_unit="a.u."),
        qq_figure(fit),
    )
    report = build_report(
        fit,
        title="Evidence walk",
        conditions=prepared.conditions,
        result_hash=result_hash,
        filters=filters,
        figures=figures,
    )
    return EvidenceProject(root=root, fit=fit, report=report)


def stored_documents(root: Path) -> tuple[Document, ...]:
    """Read every document of a project's store back, verified, in file-name order.

    A kept step is no document and holds no number of a result, so it is left out.

    Args:
        root (Path): The project folder.

    Returns:
        tuple[Document, ...]: Each stored document, of every tier.
    """
    session = open_project(root, policy=PathPolicy.LOCATE)
    store = session.store
    return tuple(
        store.get_any(content_id, REGISTRY).document
        for content_id in store.ids()
        if store.stored_type(content_id) != StoredStep.DOC_TYPE
    )


def l2_l3(documents: tuple[Document, ...]) -> tuple[Document, ...]:
    """Keep the L2 and L3 documents.

    Args:
        documents (tuple[Document, ...]): Stored documents.

    Returns:
        tuple[Document, ...]: Those of tier L2 or L3, in order; a document type declares its
            tier as the class constant ``TIER``, which `Document` itself does not have.
    """
    return tuple(d for d in documents if getattr(type(d), "TIER", None) in {"L2", "L3"})


__all__ = ["EvidenceProject", "build_project", "l2_l3", "stored_documents"]
