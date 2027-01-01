"""A marimo notebook of 20 SpectraFit step cells, the fixture of `tests/test_marimo_adapter.py`.

Each cell calls one step and assigns its output to the name of the cell; a cell names its inputs
by the outputs of the other cells, which is all marimo needs to know the graph. The setup cell
holds the imports and the options; one more cell binds the project of the notebook's folder. The
test copies this file into a project with the two scans ``scan_a.csv`` and ``scan_b.csv``; its
dependency table is written out by hand there.
"""

import marimo

app = marimo.App()

with app.setup:
    import spectrafit as sf
    from spectrafit.assess.audit import ConsistencyAudit
    from spectrafit.fitting.seed import AddPeak
    from spectrafit.fitting.types import FitResult, TrfSettings
    from spectrafit.model.components import (
        FitModel,
        GaussianPeak,
        LinearBackground,
        ParameterSpec,
    )
    from spectrafit.notebook.marimo import notebook_project, show
    from spectrafit.prep.base import ReportedPreview
    from spectrafit.prep.combine import CombineReport
    from spectrafit.prep.despike import DespikeReport, Hampel
    from spectrafit.prep.mask import MaskReport, Ranges, XRange
    from spectrafit.prep.merge import MergeReport
    from spectrafit.prep.regrid import BinFactor, RegridReport
    from spectrafit.prep.smooth import MovingAverage, SmoothReport
    from spectrafit.project.commit_step import CommitCandidate
    from spectrafit.project.operations import ReadSignals
    from spectrafit.project.session import ProjectSession
    from spectrafit.reading.columns import ColumnsOptions, TableFormat
    from spectrafit.steps import TextView
    from spectrafit.steps.paths import ProjectPath

    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    line = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
            ),
        )
    )


@app.cell
def _() -> tuple[ProjectSession]:
    project = notebook_project()
    return (project,)


@app.cell
def _(project: ProjectSession) -> tuple[ReadSignals]:
    scan_a = sf.read(
        path=ProjectPath.model_validate("scan_a.csv"), options=options, project=project
    )
    show(scan_a)
    return (scan_a,)


@app.cell
def _(project: ProjectSession) -> tuple[ReadSignals]:
    scan_b = sf.read(
        path=ProjectPath.model_validate("scan_b.csv"), options=options, project=project
    )
    show(scan_b)
    return (scan_b,)


@app.cell
def _(scan_a: ReadSignals, project: ProjectSession) -> tuple[ReportedPreview[DespikeReport]]:
    clean_a = sf.despike(
        source=scan_a.content_ids[0], method=Hampel(window_x=1.0, k=5.0), project=project
    )
    show(clean_a)
    return (clean_a,)


@app.cell
def _(scan_b: ReadSignals, project: ProjectSession) -> tuple[ReportedPreview[DespikeReport]]:
    clean_b = sf.despike(
        source=scan_b.content_ids[0], method=Hampel(window_x=1.0, k=5.0), project=project
    )
    show(clean_b)
    return (clean_b,)


@app.cell
def _(
    clean_a: ReportedPreview[DespikeReport],
    clean_b: ReportedPreview[DespikeReport],
    project: ProjectSession,
) -> tuple[ReportedPreview[CombineReport]]:
    drift = sf.combine(
        source=clean_a.content_id,
        other=clean_b.content_id,
        operation="difference",
        ratio_floor=0.1,
        project=project,
    )
    show(drift)
    return (drift,)


@app.cell
def _(
    clean_a: ReportedPreview[DespikeReport],
    clean_b: ReportedPreview[DespikeReport],
    project: ProjectSession,
) -> tuple[ReportedPreview[MergeReport]]:
    merged = sf.merge(
        sources=(clean_a.content_id, clean_b.content_id), weighting="equal", project=project
    )
    show(merged)
    return (merged,)


@app.cell
def _(
    merged: ReportedPreview[MergeReport], project: ProjectSession
) -> tuple[ReportedPreview[MaskReport]]:
    cut = sf.mask(
        source=merged.content_id,
        methods=(Ranges(ranges=(XRange(lo=7118.0, hi=7120.0),)),),
        reason="beam drop",
        project=project,
    )
    show(cut)
    return (cut,)


@app.cell
def _(
    cut: ReportedPreview[MaskReport], project: ProjectSession
) -> tuple[ReportedPreview[SmoothReport]]:
    smoothed = sf.smooth(
        source=cut.content_id,
        method=MovingAverage(window=5),
        mask_policy="per_segment",
        project=project,
    )
    show(smoothed)
    return (smoothed,)


@app.cell
def _(
    cut: ReportedPreview[MaskReport], project: ProjectSession
) -> tuple[ReportedPreview[RegridReport]]:
    binned = sf.regrid(
        source=cut.content_id, method="bin_mean", target=BinFactor(factor=(2,)), project=project
    )
    show(binned)
    return (binned,)


@app.cell
def _(project: ProjectSession) -> tuple[FitModel]:
    one_peak = sf.apply_patch(
        template=line,
        patches=(
            AddPeak(
                peak=GaussianPeak(
                    id="p1",
                    amplitude=ParameterSpec(value=4.0),
                    center=ParameterSpec(value=7109.5),
                    sigma=ParameterSpec(value=1.0, min=0.01),
                )
            ),
        ),
        project=project,
    )
    show(one_peak)
    return (one_peak,)


@app.cell
def _(one_peak: FitModel, project: ProjectSession) -> tuple[FitModel]:
    two_peaks = sf.apply_patch(
        template=one_peak,
        patches=(
            AddPeak(
                peak=GaussianPeak(
                    id="p2",
                    amplitude=ParameterSpec(value=2.0),
                    center=ParameterSpec(value=7114.5),
                    sigma=ParameterSpec(value=1.0, min=0.01),
                )
            ),
        ),
        project=project,
    )
    show(two_peaks)
    return (two_peaks,)


@app.cell
def _(
    cut: ReportedPreview[MaskReport], one_peak: FitModel, project: ProjectSession
) -> tuple[FitResult]:
    fit_one = sf.fit(
        source=cut.content_id,
        model=one_peak,
        settings=TrfSettings(iteration_limit=200),
        project=project,
    )
    show(fit_one)
    return (fit_one,)


@app.cell
def _(
    cut: ReportedPreview[MaskReport], two_peaks: FitModel, project: ProjectSession
) -> tuple[FitResult]:
    fit_two = sf.fit(
        source=cut.content_id,
        model=two_peaks,
        settings=TrfSettings(iteration_limit=200),
        project=project,
    )
    show(fit_two)
    return (fit_two,)


@app.cell
def _(
    binned: ReportedPreview[RegridReport], two_peaks: FitModel, project: ProjectSession
) -> tuple[FitResult]:
    fit_binned = sf.fit(
        source=binned.content_id,
        model=two_peaks,
        settings=TrfSettings(iteration_limit=200),
        project=project,
    )
    show(fit_binned)
    return (fit_binned,)


@app.cell
def _(fit_one: FitResult, project: ProjectSession) -> tuple[CommitCandidate]:
    kept_one = sf.commit(target=fit_one.result_id or "", project=project)
    show(kept_one)
    return (kept_one,)


@app.cell
def _(fit_two: FitResult, project: ProjectSession) -> tuple[CommitCandidate]:
    kept_two = sf.commit(target=fit_two.result_id or "", project=project)
    show(kept_two)
    return (kept_two,)


@app.cell
def _(
    kept_one: CommitCandidate, kept_two: CommitCandidate, project: ProjectSession
) -> tuple[ConsistencyAudit]:
    compared = sf.audit_consistency(runs=(kept_one.target, kept_two.target), project=project)
    show(compared)
    return (compared,)


@app.cell
def _(fit_one: FitResult, project: ProjectSession) -> tuple[TextView]:
    recipe_one = sf.recipe_export(target=fit_one.result_id or "", project=project)
    show(recipe_one)
    return (recipe_one,)


@app.cell
def _(fit_two: FitResult, project: ProjectSession) -> tuple[TextView]:
    recipe_two = sf.recipe_export(target=fit_two.result_id or "", project=project)
    show(recipe_two)
    return (recipe_two,)


@app.cell
def _(fit_binned: FitResult, project: ProjectSession) -> tuple[TextView]:
    recipe_binned = sf.recipe_export(target=fit_binned.result_id or "", project=project)
    show(recipe_binned)
    return (recipe_binned,)


if __name__ == "__main__":
    app.run()
