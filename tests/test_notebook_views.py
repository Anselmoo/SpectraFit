"""Every result shows itself in a notebook: one registered mime bundle per type.

The test enumerates the output model of every registered step and the five top-level result
types (`FitResult`, `ResultsTable`, `UncertaintyResult`, `Report`, `FigureSpec`), builds one
real instance of each through the notebook door, and requires its registered bundle to carry
``text/plain`` and ``text/html``, and ``image/svg+xml`` for a figure. A step planted
in a test registry whose output has no view makes the check fail. The bundle embeds the JSON of
the response model the MCP tool returns, byte for byte, and every number in it is written by the
report unit's one `format_value`: an AST scan finds 0 other number formatters in the notebook
door, and the same scan finds each kind of formatter planted in a sample.
"""

import ast
import datetime as dt
import enum
import functools
import html
import math
from collections.abc import Callable, Iterator
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, override

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel
from tests.batch_fixtures import items, template
from tests.prep_signals import raw
from tests.report_fit import gaussian_fit, hand_built, pinned_report
from tests.step_examples import examples_of_new_kinds, notebook_call

import spectrafit as sf
from spectrafit.fitting.autocorrelation import untested_text
from spectrafit.fitting.batch import ResultsTable, run_batch
from spectrafit.fitting.derived import derived_text
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.sigma_policy import parameter_text
from spectrafit.fitting.types import FitResult, IdentifiabilityWarning, JointFitResult
from spectrafit.mcp._generator import _view_handler
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.notebook import (
    RESPONSE_MIME,
    MimeBundle,
    Row,
    field_view,
    install,
    load_ipython_extension,
    mime_bundle,
    missing_views,
    register_view,
    view_for,
)
from spectrafit.notebook._render import MAX_ROWS, _capped, results_table_view
from spectrafit.notebook.views import number_text
from spectrafit.prep.derivative import CentralDifference
from spectrafit.prep.despike import Hampel
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.prep.smooth import MovingAverage
from spectrafit.project.claim_ledger import FalsificationRule
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project
from spectrafit.project.snapshots import Snapshot
from spectrafit.project.tiers import ResidualCorrelation
from spectrafit.project.uncertainty import NoSigma, Sigma, UncertaintyResult
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.reading.nexus import Hdf5Attribute, Hdf5Explain, Hdf5Node, NexusSignal
from spectrafit.report.build import build_report
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.model import ConditionRow, Report
from spectrafit.report.numbers import NotGiven, format_value, render
from spectrafit.show.builders import fit_figure
from spectrafit.show.spec import FigureSpec
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.paths import ProjectPath

NAMED_RESULT_TYPES: Final[tuple[type[BaseModel], ...]] = (
    FitResult,
    ResultsTable,
    UncertaintyResult,
    Report,
    FigureSpec,
)
"""The five top-level result types."""

CALLED_FILTERS: Final = frozenset(
    {
        "calibrate_velocity",
        "combine",
        "derivative",
        "despike",
        "mask",
        "merge",
        "regrid",
        "shift_t0",
        "smooth",
    }
)
"""The filters `samples` calls by hand."""

NOTEBOOK_DOOR: Final = Path(__file__).parents[1] / "src" / "spectrafit" / "notebook"
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
TIME_OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="ps", value_unit="a.u."
)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)


class _Unviewed(BaseModel):
    """An output model no view is registered for.

    Attributes:
        value (float): A number.
    """

    value: float


class _PlantedStep(Step):
    """A step of a test registry whose output model has no view: the planted violation."""

    unit: ClassVar[Unit] = "show"
    kind: ClassVar[str] = "planted_without_view"
    summary: ClassVar[str] = "A step whose output has no notebook view."
    output_model: ClassVar[type[BaseModel]] = _Unviewed
    effect: ClassVar[Effect] = "view"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Unviewed:
        """Return a fixed output.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            _Unviewed: One number.
        """
        del fetch, door
        return _Unviewed(value=1.0)


def _write_spectrum(path: Path, seed: int) -> None:
    """Write a Gaussian on a line with seeded noise as a CSV with a header row.

    Args:
        path (Path): The file to write.
        seed (int): The noise seed.
    """
    x = np.linspace(7100.0, 7120.0, 201)
    peak = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2)
    y = peak + 0.3 + 0.01 * (x - 7100.0) + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    lines = ["axis,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProjectSession]:
    """A project with two energy scans and one time trace, bound for notebook calls.

    Yields:
        ProjectSession: The bound project.
    """
    folder = tmp_path_factory.mktemp("views")
    _write_spectrum(folder / "a.csv", 7)
    _write_spectrum(folder / "b.csv", 8)
    _write_spectrum(folder / "t.csv", 9)
    init_project(folder)
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(PROJECT_ENV, raising=False)
        yield sf.open_project(folder)


def _path(name: str) -> ProjectPath:
    return ProjectPath.model_validate(name)


def _write_nexus(path: Path) -> None:
    """Write a small NeXus file: one NXentry holding an NXdata signal on an energy axis.

    Skips the calling test when h5py (the ``hdf5`` extra) is absent, as the HDF5 tests do.

    Args:
        path (Path): The file to write.
    """
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as handle:
        entry = handle.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        data = entry.create_group("data")
        data.attrs["NX_class"] = "NXdata"
        data.attrs["signal"] = "mu"
        data.attrs["axes"] = ["energy"]
        data.create_dataset("energy", data=np.linspace(7100.0, 7120.0, 5))
        data.create_dataset("mu", data=np.array([0.1, 0.2, 1.0, 0.9, 0.8]))


@pytest.fixture(scope="module")
def samples(session: ProjectSession) -> dict[type[BaseModel], BaseModel]:
    """One real instance of every step output and every named result type, by its type.

    Every step output comes from a call through the notebook door, as a user makes it.

    Returns:
        dict[type[BaseModel], BaseModel]: The instance of each type.
    """
    _write_nexus(Path(session.project.root) / "scan.h5")
    a = sf.read(path=_path("a.csv"), options=OPTIONS, project=session)
    b = sf.read(path=_path("b.csv"), options=OPTIONS, project=session)
    trace = sf.read(path=_path("t.csv"), options=TIME_OPTIONS, project=session)
    first, second = a.content_ids[0], b.content_ids[0]
    sample, iron = (
        session.store.put(
            raw([-1.0, 0.0, 1.0], [level, 2.0, 3.0], axis_unit="mm/s", value_unit="counts")
        )
        for level in (1.0, 4.0)
    )
    seed = sf.seed_peaks(source=first, project=session)
    fit = sf.fit(source=first, model=MODEL, project=session)
    assert fit.result_id is not None
    committed = sf.commit(target=fit.result_id, project=session)
    sources = (LonghandSource(path=_path("a.csv"), options=OPTIONS),)
    smoothed = sf.smooth(source=first, method=MovingAverage(window=5), project=session)
    ids = {"a": first, "b": second, "k": trace.content_ids[0], "sample": sample, "iron": iron}
    made: tuple[BaseModel, ...] = (
        *_new_filters(ids, session),
        a,
        seed,
        fit,
        sf.joint(
            sources=(first, second),
            model=MODEL,
            shared=(qualified(MODEL.components[0], "center"),),
            project=session,
        ),
        committed,
        sf.result(project=session),
        fit.uncertainty,
        fit_figure(fit),
        run_batch(items(2), template()),
        smoothed,
        sf.recipe_show(target=smoothed.content_id, project=session),
        sf.dataset_revisions(source=first, project=session),
        sf.new_collection(name="pair", members=(first, second), project=session),
        sf.list_collections(project=session),
        sf.find_documents(project=session),
        _snapshot(session, first),
        sf.despike(source=first, method=Hampel(window_x=1.0), project=session),
        sf.mask(
            source=first,
            methods=(Ranges(ranges=(XRange(lo=7100.0, hi=7101.0),)),),
            reason="edge glitch",
            project=session,
        ),
        sf.derivative(source=first, method=CentralDifference(), project=session),
        sf.regrid(
            source=first,
            method="linear",
            target=UniformAxis(start=7101.0, stop=7119.0, step=0.5),
            project=session,
        ),
        sf.shift_t0(source=trace.content_ids[0], shift_ps=0.5, project=session),
        sf.merge(sources=(first, second), weighting="equal", project=session),
        sf.combine(
            source=first, other=second, operation="difference", ratio_floor=1e-6, project=session
        ),
        sf.calibrate_velocity(
            source=sample,
            reference=iron,
            calibration=VelocityCalibration(
                reference=iron,
                gain=1.02,
                offset=0.05,
                gain_sigma=1e-3,
                offset_sigma=2e-3,
                correlation=0.0,
                resolved_lines=6,
            ),
            project=session,
        ),
        sf.expression_check(expression="a*x + b"),
        sf.apply_patch(template=MODEL, patches=seed.patches, project=session),
        sf.build_report(request=fit.request, title="One Gaussian", project=session),
        sf.audit_consistency(runs=(fit.result_id,), project=session),
        sf.export_longhand(target=fit.result_id, sources=sources, model=MODEL, project=session),
        sf.close_report(target=fit.result_id, sources=sources, model=MODEL, project=session),
        sf.propose_code(code="x = 1\n", missing_kind="custom_baseline"),
        sf.discard_proposal(proposal_id="ab" * 32),
        sf.propose_action(
            action="expression_check",
            parameters_json='{"expression": "a*x"}',
            rationale="why",
            predicted_outcome="what",
        ),
        sf.reject_action(proposal_id=1),
        sf.undo(project=session),
        sf.supersede(old=first, new=second, project=session),
        sf.run_states(project=session),
        sf.watch_poll_once(folder=".", pattern="*.csv", project=session),
        sf.replay(target=fit.result_id, project=session),
        *_claims(session, second),
        sf.synthetic_scenario(name="G1", replicate=0),
        sf.verify(project=session),
        sf.explain_hdf5(path=_path("scan.h5"), project=session),
    )
    return {type(model): model for model in made}


def _new_filters(ids: dict[str, str], session: ProjectSession) -> tuple[BaseModel, ...]:
    """Call every filter `samples` does not call by hand with its own example.

    Args:
        ids (dict[str, str]): The content ids by the names the examples use.
        session (ProjectSession): The project.

    Returns:
        tuple[BaseModel, ...]: Their outputs; empty while every filter is called by hand.
    """
    new = examples_of_new_kinds(CALLED_FILTERS)
    return tuple(notebook_call(kind, new[kind], ids, session) for kind in new)


def _claims(session: ProjectSession, source: str) -> tuple[BaseModel, ...]:
    """Register two claims about a spectrum and select between them.

    Returns:
        tuple[BaseModel, ...]: A claim, the verdict and the ledger.
    """
    level = FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=0.1)),))
    rule = FalsificationRule(criterion="aic", margin=10.0)
    runs: list[str] = []
    made: list[BaseModel] = []
    for name, model in (("peak", MODEL), ("flat", level)):
        run = sf.fit(source=source, model=model, project=session).result_id
        assert run is not None
        sf.commit(target=run, project=session)
        runs.append(run)
        made.append(
            sf.new_claim(
                name=name, statement="s", falsification=rule, scope=(source,), project=session
            )
        )
    verdict = sf.select_claim(claims=("peak", "flat"), runs=tuple(runs), project=session)
    return made[0], verdict, sf.list_claims(project=session)


def _snapshot(session: ProjectSession, source: str) -> Snapshot:
    core = version("spectrafit-core")
    (session.project.root / "uv.lock").write_text(
        f'version = 1\n[[package]]\nname = "spectrafit-core"\nversion = "{core}"\n'
    )
    sf.snapshot(name="one", revisions=(source,), project=session)
    return sf.show_snapshot(name="one", project=session)


def _row(plain: str, label: str) -> str | None:
    """Read the text of the row with a label from a ``text/plain`` view.

    Args:
        plain (str): The view.
        label (str): The row's label.

    Returns:
        str | None: The text after the label, or None without such a row.
    """
    for line in plain.splitlines():
        head, colon, text = line.strip().partition(":")
        if colon and head == label:
            return text.strip()
    return None


def _enumerated() -> tuple[type[BaseModel], ...]:
    """List the output models of the registered steps and the named result types, once each.

    Returns:
        tuple[type[BaseModel], ...]: The types, steps first, in registry order.
    """
    outputs = tuple(step.output_model for step in registered_steps())
    return tuple(dict.fromkeys((*outputs, *NAMED_RESULT_TYPES)))


def test_every_step_output_and_every_result_type_has_a_registered_view(
    samples: dict[type[BaseModel], BaseModel],
) -> None:
    enumerated = _enumerated()
    assert len(registered_steps()) >= 9
    assert missing_views(registered_steps()) == ()
    assert [kind for kind in enumerated if view_for(kind) is None] == []
    assert [kind.__name__ for kind in enumerated if kind not in samples] == []
    for kind in enumerated:
        bundle = mime_bundle(samples[kind])
        assert bundle is not None, kind.__name__
        data = bundle.data()
        assert data["text/plain"].strip(), kind.__name__
        assert data["text/html"].strip(), kind.__name__
        assert ("image/svg+xml" in data) == (kind is FigureSpec), kind.__name__


def test_a_figure_bundle_holds_the_svg_the_figure_renders(
    samples: dict[type[BaseModel], BaseModel],
) -> None:
    bundle = mime_bundle(samples[FigureSpec])
    assert bundle is not None
    assert bundle.svg is not None
    assert bundle.svg.lstrip().startswith(("<?xml", "<svg"))
    assert "<svg" in bundle.html


def test_a_step_whose_output_has_no_view_makes_the_check_fail() -> None:
    planted = (*registered_steps(), _PlantedStep)
    assert missing_views(planted) == ("planted_without_view",)
    assert view_for(_Unviewed) is None
    assert mime_bundle(_Unviewed(value=1.0)) is None


def test_bundle_equals_mcp_json(
    samples: dict[type[BaseModel], BaseModel], session: ProjectSession
) -> None:
    for step in registered_steps():
        if step.effect != "files":
            handler = _view_handler(step, f"tool_{step.kind}", None)
            assert handler.__annotations__["return"] is step.output_model, step.kind
    check = _view_handler(ExpressionCheckStep, "model_expression_check", None)
    fit = _view_handler(Fit, "fit_fit", session)
    source = sf.read(path=_path("a.csv"), options=OPTIONS, project=session).content_ids[0]
    returned = (
        check(ExpressionCheckStep(expression="a*x + b")),
        fit(Fit(source=source, model=MODEL)),
    )
    for model in (*returned, *samples.values()):
        bundle = mime_bundle(model)
        assert bundle is not None
        assert bundle.response == model.model_dump_json()
        assert bundle.data()[RESPONSE_MIME] == model.model_dump_json()


def test_a_fit_shows_its_parameters_with_units_and_sigma_its_warnings_but_not_its_id(
    samples: dict[type[BaseModel], BaseModel],
) -> None:
    sample = samples[FitResult]
    assert isinstance(sample, FitResult)
    names = (sample.outcome.parameters[0].name,)
    warned = IdentifiabilityWarning(kind="likely_at_bound", parameters=names, message="planted")
    fit = sample.model_copy(update={"warnings": (warned,)})
    bundle = mime_bundle(fit)
    assert bundle is not None
    units = fit.parameter_units
    for parameter in fit.uncertainty.parameters:
        shown = render(
            format_value(parameter.estimate, parameter.sigma, unit=units[parameter.name]),
            "plusminus",
        )
        assert parameter.name in bundle.plain
        assert shown in bundle.plain
        assert html.escape(shown) in bundle.html
    assert "eV" in bundle.plain
    assert _row(bundle.plain, "warnings") == str(len(fit.warnings)) == "1"
    quiet = mime_bundle(fit.model_copy(update={"warnings": ()}))
    assert quiet is not None
    assert _row(quiet.plain, "warnings") == "none"
    assert "<th>warnings</th><td>none</td>" in quiet.html
    assert fit.result_id is not None
    assert fit.result_id not in bundle.plain
    assert fit.result_id not in bundle.html


def test_the_results_table_view_lists_each_items_derived_quantities_with_sigma_or_reason() -> None:
    """Below each fitted item the view shows its height, area and FWHM.

    Each row's text is `derived_text`, the report's; a `NoSigma` shows its reason and a
    conditional sigma names the held parameters. An item without a result has no such rows.
    """
    table = run_batch(items(2), template())
    first = table.rows[0].result
    assert first is not None
    withheld = first.derived[1].model_copy(update={"sigma": NoSigma(reason="at_bound")})
    held = first.derived[0].model_copy(update={"conditional_on": ("g.amplitude_held",)})
    edited = first.model_copy(update={"derived": (held, withheld, first.derived[2])})
    failed = table.rows[1].model_copy(
        update={"status": "failed", "reason": "the engine failed", "result": None}
    )
    forged = table.model_copy(
        update={"rows": (table.rows[0].model_copy(update={"result": edited}), failed)}
    )
    rows = [(row.label, row.text, row.depth) for row in results_table_view(forged).rows]
    start = rows.index(("s0", f"ok; {forged.rows[0].at_rest_text()}", 0))
    lost = "failed: the engine failed; at rest here: not checked, no result (tolerance 1.0e-03)"
    assert rows[start + 1 : start + 4] == [
        (held.name, derived_text(held) + " (conditional on g.amplitude_held)", 1),
        (withheld.name, derived_text(withheld), 1),
        (first.derived[2].name, derived_text(first.derived[2]), 1),
    ]
    assert derived_text(withheld).endswith("(\u03c3 not available: at_bound)")
    assert rows[start + 4 :] == [("s1", lost, 0)]


def test_a_report_view_shows_its_derived_quantities_with_sigma_or_the_no_sigma_reason() -> None:
    """The notebook view of a report lists its height, area and FWHM below a header row.

    Each row is the report's own text, a `NoSigma` with its reason, a conditional sigma with
    the parameters it is conditional on; a report without derived quantities has no such
    rows.
    """
    fit = gaussian_fit()
    withheld = fit.derived[1].model_copy(
        update={"sigma": NoSigma(reason="near_fold"), "conditional_on": ()}
    )
    held = fit.derived[0].model_copy(update={"conditional_on": ("g.amplitude_held",)})
    edited = fit.model_copy(update={"derived": (held, withheld, fit.derived[2])})
    report = build_report(edited, title="derived")
    bundle = mime_bundle(report)
    assert bundle is not None
    assert _row(bundle.plain, "derived") == "3, \u03c3 by engine_covariance for 2"
    rows = {row.name: row for row in report.derived}
    assert _row(bundle.plain, withheld.name) == rows[withheld.name].text
    assert rows[withheld.name].text.endswith("(\u03c3 not available: near_fold)")
    assert (
        _row(bundle.plain, held.name) == f"{rows[held.name].text} (conditional on g.amplitude_held)"
    )
    assert html.escape(rows[withheld.name].text) in bundle.html
    bare = mime_bundle(build_report(fit.model_copy(update={"derived": ()}), title="none"))
    assert bare is not None
    assert _row(bare.plain, "derived") is None


def test_a_fit_shows_the_height_area_and_fwhm_of_its_peak_with_sigma_or_reason() -> None:
    """The notebook view of a fit lists each derived quantity with its value(sigma) text.

    The text is `derived_text`, the one the report shows; a `NoSigma` shows its reason, and a
    sigma conditional on a held parameter names it.
    """
    fit = gaussian_fit()
    assert len(fit.derived) == 3
    bundle = mime_bundle(fit)
    assert bundle is not None
    assert _row(bundle.plain, "derived") == "3, \u03c3 by engine_covariance for 3"
    for quantity in fit.derived:
        assert _row(bundle.plain, quantity.name) == derived_text(quantity)
        assert html.escape(derived_text(quantity)) in bundle.html
    withheld = fit.derived[1].model_copy(
        update={"sigma": NoSigma(reason="near_fold"), "conditional_on": ()}
    )
    held = fit.derived[0].model_copy(update={"conditional_on": ("g.amplitude_held",)})
    edited = fit.model_copy(update={"derived": (held, withheld, fit.derived[2])})
    plain = mime_bundle(edited)
    assert plain is not None
    reason = _row(plain.plain, withheld.name)
    marked = _row(plain.plain, held.name)
    assert reason is not None
    assert reason.endswith("(\u03c3 not available: near_fold)")
    assert marked is not None
    assert marked.endswith("(conditional on g.amplitude_held)")
    shown = mime_bundle(fit.model_copy(update={"derived": ()}))
    assert shown is not None
    assert _row(shown.plain, "derived") is None


def test_the_sigma_headers_name_each_sigma_by_its_own_method() -> None:
    """The parameter and derived headers count each sigma under the method that produced it.

    One parameter's sigma is a T0 scaled covariance and one derived sigma a profile likelihood:
    the fit view and the report view count them under those methods beside the engine's, and a
    fit whose derived sigmas are all profile likelihoods never names the engine.
    """
    fit = gaussian_fit()
    profile = Sigma(value=0.1, method="profile_likelihood")
    scaled = Sigma(value=0.2, method="t0_covariance_scaled")
    first, *rest = fit.sigmas.parameters
    sigmas = fit.sigmas.model_copy(
        update={"parameters": (first.model_copy(update={"sigma": scaled}), *rest)}
    )
    derived = (fit.derived[0].model_copy(update={"sigma": profile}), *fit.derived[1:])
    mixed = fit.model_copy(update={"derived": derived, "sigmas": sigmas})
    fit_bundle = mime_bundle(mixed)
    report_bundle = mime_bundle(build_report(mixed, title="methods"))
    assert fit_bundle is not None
    assert report_bundle is not None
    expected = "3, \u03c3 by engine_covariance for 2, profile_likelihood for 1"
    assert _row(fit_bundle.plain, "derived") == expected
    assert _row(report_bundle.plain, "derived") == expected
    assert _row(fit_bundle.plain, "parameters") == (
        "5, \u03c3 by engine_covariance for 4, t0_covariance_scaled for 1"
    )
    profiled = tuple(d.model_copy(update={"sigma": profile}) for d in fit.derived)
    only = mime_bundle(fit.model_copy(update={"derived": profiled}))
    assert only is not None
    assert _row(only.plain, "derived") == "3, \u03c3 by profile_likelihood for 3"


def test_a_fit_with_a_stationarity_warning_shows_it_in_both_views() -> None:
    warned = hand_built(gaussian_fit().outcome.parameters, passed=False)
    bundle = mime_bundle(warned)
    assert bundle is not None
    (warning,) = warned.warnings
    assert warning.message in bundle.plain
    assert html.escape(warning.message) in bundle.html
    assert _row(bundle.plain, "warnings") == "1"
    assert _row(bundle.plain, "result_id") is None


def test_a_joint_fit_names_each_spectrum_and_the_ones_not_tested(
    samples: dict[type[BaseModel], BaseModel],
) -> None:
    """The parameters stand as in a single fit; a spectrum is its place, never its id."""
    fit = samples[JointFitResult]
    assert isinstance(fit, JointFitResult)
    first, second = fit.spectra
    untested = ResidualCorrelation(verdict="not_tested", level_version="1")
    edited = fit.model_copy(
        update={
            "spectra": (
                first.model_copy(update={"noise_level": 0.25}),
                second.model_copy(update={"noise_level": None, "residual_correlation": untested}),
            )
        }
    )
    bundle = mime_bundle(edited)
    assert bundle is not None
    for parameter in fit.outcome.parameters:
        unit = fit.parameter_units[parameter.name]
        shown = parameter_text(parameter.value, fit.sigmas.of(parameter.name), unit)
        assert (_row(bundle.plain, parameter.name) or "").startswith(shown)
    assert _row(bundle.plain, "spectra") == "2"
    assert _row(bundle.plain, "noise model") == "scale_per_spectrum"
    assert _row(bundle.plain, "s0") == f"201 points, RSS {number_text(first.rss)}, noise 0.25"
    assert _row(bundle.plain, "s1") == f"201 points, RSS {number_text(second.rss)}"
    assert _row(bundle.plain, "residual correlation s0") is None
    assert _row(bundle.plain, "residual correlation s1") == untested_text(untested)
    assert _row(bundle.plain, "warnings") == (str(len(fit.warnings)) if fit.warnings else "none")
    assert first.signal not in bundle.plain


def test_a_dimensionless_parameter_shows_no_unit_as_in_the_report() -> None:
    unitless = hand_built(gaussian_fit().outcome.parameters, passed=True)
    assert set(unitless.parameter_units.values()) == {"1"}
    bundle = mime_bundle(unitless)
    assert bundle is not None
    for row in build_report(unitless, title="unitless").parameters:
        reason = unitless.sigmas.of(row.name).sigma_withheld or "no_covariance"
        shown = f"{row.text}; dependency: not available ({reason})"
        assert f" {row.name}: {shown} " in " ".join(bundle.plain.split())  # a long row is wrapped


def test_text_is_escaped_in_the_html_view() -> None:
    class Note(BaseModel):
        text: str

    register_view(Note, field_view)
    bundle = mime_bundle(Note(text="<b>bold</b> & co"))
    assert bundle is not None
    assert "<b>bold</b>" not in bundle.html
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; co" in bundle.html
    assert "<b>bold</b> & co" in bundle.plain


class _Reading(BaseModel):
    """A model with one float, for the property test.

    Attributes:
        level (float): The number shown.
    """

    level: float


@functools.cache
def _register_reading() -> None:
    register_view(_Reading, field_view)


@given(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e12, max_value=1e12))
def test_a_number_in_a_view_is_the_text_of_format_value(level: float) -> None:
    _register_reading()
    bundle = mime_bundle(_Reading(level=level))
    assert bundle is not None
    expected = render(format_value(level, NotGiven()), "columns").split("\t")[0]
    assert _row(bundle.plain, "level") == expected


def test_a_non_finite_number_is_named_not_formatted() -> None:
    _register_reading()
    for value, text in ((math.nan, "NaN"), (math.inf, "∞"), (-math.inf, "-∞")):
        bundle = mime_bundle(_Reading(level=value))
        assert bundle is not None
        assert _row(bundle.plain, "level") == text


def number_formatters(source: str) -> tuple[str, ...]:
    """Find every way a module could format a number other than `format_value`.

    Format specs and ``!r``/``!a`` conversions in f-strings, ``%`` on a string, the builtins
    ``format``, ``round`` and ``repr``, a ``.format`` call, and `format_value` or `render`
    imported from anywhere but the report unit's `spectrafit.report.numbers` (the figure
    renderer `spectrafit.show.mpl.render` draws a figure and is no number formatter).

    Args:
        source (str): A module's source.

    Returns:
        tuple[str, ...]: One description per finding, with its line.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        found += _finding(node)
    return tuple(found)


def _finding(node: ast.AST) -> list[str]:
    line = getattr(node, "lineno", 0)
    if isinstance(node, ast.FormattedValue) and (
        node.format_spec is not None or node.conversion in {ord("r"), ord("a")}
    ):
        return [f"{line}: f-string format"]
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mod)
        and isinstance(node.left, ast.Constant | ast.JoinedStr)
    ):
        return [f"{line}: % formatting"]
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in {"format", "round", "repr"}:
            return [f"{line}: {node.func.id}()"]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            return [f"{line}: .format()"]
    if isinstance(node, ast.ImportFrom) and node.module != "spectrafit.report.numbers":
        names = {alias.name for alias in node.names}
        if node.module is not None and node.module.endswith(".numbers"):
            names &= {"format_value", "render"}
        else:
            names &= {"format_value"}
        return [f"{line}: {name} from {node.module}" for name in sorted(names)]
    return []


PLANTED_FORMATTERS: Final = """
from spectrafit.project.numbers import format_value
from spectrafit.show.mpl import render
a = f"{x:.3g}"
b = f"{x!r}"
c = "%d" % n
d = format(x, "e")
e = round(x, 2)
f = "{}".format(x)
g = repr(x)
"""


@pytest.mark.structural
def test_the_scan_finds_each_planted_number_formatter() -> None:
    assert len(number_formatters(PLANTED_FORMATTERS)) == 8


@pytest.mark.structural
def test_the_notebook_door_formats_numbers_only_with_format_value() -> None:
    modules = sorted(NOTEBOOK_DOOR.glob("*.py"))
    assert modules
    found = {path.name: number_formatters(path.read_text(encoding="utf-8")) for path in modules}
    assert {name: hits for name, hits in found.items() if hits} == {}
    imports = [
        node
        for path in modules
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module == "spectrafit.report.numbers"
    ]
    assert any("format_value" in {alias.name for alias in node.names} for node in imports)


class _Recorder:
    """A stand-in for IPython's mime-bundle formatter: it records each registration."""

    def __init__(self) -> None:
        self.printers: dict[type, Callable[[BaseModel], dict[str, str]]] = {}

    def for_type(
        self, typ: type, func: Callable[[BaseModel], dict[str, str]]
    ) -> Callable[[BaseModel], dict[str, str]] | None:
        """Record the printer of a type.

        Args:
            typ (type): The type.
            func (Callable[[BaseModel], dict[str, str]]): Its printer.

        Returns:
            Callable[[BaseModel], dict[str, str]] | None: The printer it replaced.
        """
        old = self.printers.get(typ)
        self.printers[typ] = func
        return old


class _Formatters:
    def __init__(self) -> None:
        self.mimebundle_formatter = _Recorder()


class _Shell:
    def __init__(self) -> None:
        self.display_formatter = _Formatters()


def test_install_registers_every_view_with_the_shell(
    samples: dict[type[BaseModel], BaseModel],
) -> None:
    shell = _Shell()
    load_ipython_extension(shell)
    printers = shell.display_formatter.mimebundle_formatter.printers
    for kind in _enumerated():
        registered = [printer for base, printer in printers.items() if issubclass(kind, base)]
        assert registered, kind.__name__
        bundle = mime_bundle(samples[kind])
        assert bundle is not None
        assert registered[0](samples[kind]) == bundle.data()
    install(shell)
    with pytest.raises(TypeError, match="has no display_formatter"):
        install(object())
    assert printers.keys() == shell.display_formatter.mimebundle_formatter.printers.keys()


def test_a_bundle_is_a_typed_model() -> None:
    fit = gaussian_fit()
    bundle = mime_bundle(fit)
    assert isinstance(bundle, MimeBundle)
    assert set(bundle.data()) == {"text/plain", "text/html", RESPONSE_MIME}


class _Many(BaseModel):
    """A model of more nested rows than a view shows.

    Attributes:
        parts (tuple[_Reading, ...]): Three readings, each shown in full.
        names (tuple[str, ...]): Fifty names, shown by their count.
        blob (bytes): Raw bytes, shown by their size.
    """

    parts: tuple[_Reading, ...]
    names: tuple[str, ...]
    blob: bytes


def test_a_long_view_is_cut_with_a_count_and_collections_are_counted() -> None:
    register_view(_Many, field_view)
    many = _Many(parts=(_Reading(level=1.0),) * 3, names=("n",) * 50, blob=b"abc")
    bundle = mime_bundle(many)
    assert bundle is not None
    assert _row(bundle.plain, "names") == "50 values"
    assert _row(bundle.plain, "blob") == "3 bytes"
    assert _row(bundle.plain, "parts") == "3 × _Reading"
    lines = bundle.plain.splitlines()
    assert len(lines) == 1 + 1 + 3 * 2 + 2
    rows = [Row(label=str(n), text="x") for n in range(MAX_ROWS + 5)]
    warning = Row(label="warnings", text="1")
    shown = _capped(rows, [warning])
    assert len(shown) == MAX_ROWS
    assert shown[-1] == warning
    assert shown[-2].text == "… 7 more rows"


class _Colour(enum.Enum):
    """A colour, for the enum row."""

    RED = "red"


class _Kinds(BaseModel):
    """One field of each kind `field_view` writes on one line.

    Attributes:
        colour (_Colour): An enum, shown by its value.
        where (PurePosixPath): A path, shown as text.
        when (dt.date): A date, shown in ISO form.
        table (dict[str, int]): A mapping, shown by its size.
        tags (frozenset[str]): Another collection, shown by its type.
        mixed (tuple[int | _Reading, ...]): Scalars and models together, shown by count.
        deep (tuple[_Many, ...]): Models whose own lists sit below depth 2.
    """

    colour: _Colour
    where: PurePosixPath
    when: dt.date
    table: dict[str, int]
    tags: frozenset[str]
    mixed: tuple[int | _Reading, ...]
    deep: tuple[_Many, ...]


def test_each_kind_of_field_has_its_one_line_text() -> None:
    register_view(_Kinds, field_view)
    inner = _Many(parts=(_Reading(level=2.0),), names=(), blob=b"")
    kinds = _Kinds(
        colour=_Colour.RED,
        where=PurePosixPath("data/a.csv"),
        when=dt.date(2026, 12, 8),
        table={"a": 1, "b": 2},
        tags=frozenset({"x"}),
        mixed=(1, _Reading(level=1.0)),
        deep=(inner,),
    )
    bundle = mime_bundle(kinds)
    assert bundle is not None
    assert _row(bundle.plain, "colour") == "red"
    assert _row(bundle.plain, "where") == "data/a.csv"
    assert _row(bundle.plain, "when") == "2026-12-08"
    assert _row(bundle.plain, "table") == "2 entries"
    assert _row(bundle.plain, "tags") == "frozenset"
    assert _row(bundle.plain, "mixed") == "2 items"
    assert _row(bundle.plain, "parts") == "1 \u00d7 _Reading"
    assert _row(bundle.plain, "level") is None


def test_a_view_refuses_a_model_of_another_type() -> None:
    renderer = view_for(FitResult)
    assert renderer is not None
    with pytest.raises(TypeError, match="the view of FitResult got a _Reading"):
        renderer(_Reading(level=1.0))


def test_a_conditional_sigma_and_report_conditions_are_shown() -> None:
    fit = gaussian_fit()
    first, *rest = fit.uncertainty.parameters
    held = first.model_copy(update={"conditional_on": (rest[0].name,)})
    uncertainty = fit.uncertainty.model_copy(update={"parameters": (held, *rest)})
    bundle = mime_bundle(uncertainty)
    assert bundle is not None
    assert f"(conditional on {rest[0].name})" in bundle.plain
    report = pinned_report(warning=True)
    condition = ConditionRow(
        name="temperature",
        value=300.0,
        unit="K",
        text="300 K",
        provenance="sha256:" + "ab" * 32,
    )
    shown = mime_bundle(report.model_copy(update={"conditions": (condition,)}))
    assert shown is not None
    assert _row(shown.plain, "conditions") == "1"
    assert _row(shown.plain, "temperature") == "300 K"
    assert _row(shown.plain, "warnings") == str(len(report.warnings))


def test_the_derived_header_counts_only_the_quantities_with_sigma() -> None:
    """The header names the sigma method for the rows that have one, and none when none has."""
    fit = gaussian_fit()
    withheld = tuple(
        d.model_copy(update={"sigma": NoSigma(reason="near_fold"), "conditional_on": ()})
        for d in fit.derived
    )
    some = mime_bundle(fit.model_copy(update={"derived": (fit.derived[0], *withheld[1:])}))
    none = mime_bundle(fit.model_copy(update={"derived": withheld}))
    assert some is not None
    assert none is not None
    assert _row(some.plain, "derived") == "3, σ by engine_covariance for 1"
    assert _row(none.plain, "derived") == "3, no σ"


_DIGEST: Final = "sha256:" + "ab12" * 16


def _explained(nodes: tuple[Hdf5Node, ...], sha256: str | None = _DIGEST) -> Hdf5Explain:
    """Build an explanation by hand, with one NXdata signal whose second dimension has no axis.

    Args:
        nodes (tuple[Hdf5Node, ...]): The tree.
        sha256 (str | None): The content hash of the file.

    Returns:
        Hdf5Explain: The explanation.
    """
    signal = NexusSignal(
        group="/entry/data",
        signal="/entry/data/mu",
        shape=(4, 3),
        dtype="float64",
        axes=("/entry/data/energy", None),
    )
    return Hdf5Explain(n_bytes=2048, nodes=nodes, signals=(signal,), sha256=sha256)


_TREE: Final = (
    Hdf5Node(path="/", kind="group"),
    Hdf5Node(
        path="/entry/<b>&",
        kind="group",
        nx_class="NXentry",
        attributes=(
            Hdf5Attribute(name="title", value="<i>Fe & S</i>"),
            Hdf5Attribute(name="origin", value="copied from " + "ab12" * 4),
            Hdf5Attribute(name="parent", value="made from " + "ab12" * 16),
        ),
    ),
    Hdf5Node(
        path="/entry/data/mu",
        kind="dataset",
        shape=(4, 3),
        dtype="float64",
        chunks=(2, 3),
        compression="gzip",
        preview=("0.1", "0.2"),
    ),
    Hdf5Node(path="/entry/scalar", kind="dataset", shape=(), dtype="int32"),
    Hdf5Node(path="/entry/soft", kind="soft_link", target="/entry/data/mu"),
    Hdf5Node(path="/entry/again", kind="group", same_as="/entry"),
)


@pytest.mark.parametrize("sha256", [_DIGEST, None])
def test_an_hdf5_explanation_shows_its_size_signals_and_tree_but_not_its_hash(
    sha256: str | None,
) -> None:
    bundle = mime_bundle(_explained(_TREE, sha256))
    assert bundle is not None
    lines = bundle.plain.splitlines()
    assert lines[0] == "HDF5 file: 6 nodes, 1 NXdata signals"
    assert _row(bundle.plain, "size") == "2048 bytes"
    assert _row(bundle.plain, "signal") == "/entry/data/mu 4 \u00d7 3 float64"
    assert _row(bundle.plain, "axes") == "/entry/data/energy, none"
    assert _row(bundle.plain, "/") == "group"
    assert _row(bundle.plain, "/entry/<b>&") == "group NXentry"
    assert _row(bundle.plain, "title") == "<i>Fe & S</i>"
    assert _row(bundle.plain, "/entry/data/mu") == "dataset 4 \u00d7 3 float64 gzip [0.1, 0.2]"
    assert _row(bundle.plain, "/entry/scalar") == "dataset scalar int32"
    assert _row(bundle.plain, "/entry/soft") == "soft_link \u2192 /entry/data/mu"
    assert _row(bundle.plain, "/entry/again") == "group same as /entry"
    # The file's own text stays as written; only a whole digest standing alone is hidden.
    assert _row(bundle.plain, "origin") == "copied from ab12ab12ab12ab12"
    assert _row(bundle.plain, "parent") == "made from \u2026"
    for text in (bundle.plain, bundle.html):
        assert "sha256" not in text
        assert "ab12" * 5 not in text
    assert "<th>/entry/&lt;b&gt;&amp;</th>" in bundle.html
    assert "<td>&lt;i&gt;Fe &amp; S&lt;/i&gt;</td>" in bundle.html
    assert "<b>" not in bundle.html
    assert bundle.response == _explained(_TREE, sha256).model_dump_json()


def test_an_hdf5_signal_without_dimensions_shows_no_axes() -> None:
    signal = NexusSignal(group="/d", signal="/d/s", shape=(), dtype="float64", axes=())
    bundle = mime_bundle(Hdf5Explain(n_bytes=0, nodes=(), signals=(signal,)))
    assert bundle is not None
    assert bundle.plain.splitlines()[0] == "HDF5 file: 0 nodes, 1 NXdata signals"
    assert _row(bundle.plain, "size") == "0 bytes"
    assert _row(bundle.plain, "signal") == "/d/s scalar float64"
    assert _row(bundle.plain, "axes") == "none"


@pytest.mark.parametrize(
    ("n_nodes", "last"),
    [
        (MAX_ROWS - 2, f"/n{MAX_ROWS - 3}: group"),
        (MAX_ROWS - 1, f"/n{MAX_ROWS - 2}: group"),
        (MAX_ROWS, "\u2026 2 more rows"),
    ],
)
def test_a_large_hdf5_tree_is_cut_at_the_row_cap_with_a_count(n_nodes: int, last: str) -> None:
    nodes = tuple(Hdf5Node(path=f"/n{index}", kind="group") for index in range(n_nodes))
    bundle = mime_bundle(Hdf5Explain(n_bytes=1, nodes=nodes, signals=()))
    assert bundle is not None
    rows = bundle.plain.splitlines()[1:]
    assert len(rows) == min(n_nodes + 1, MAX_ROWS)
    assert " ".join(rows[-1].split()) == last
