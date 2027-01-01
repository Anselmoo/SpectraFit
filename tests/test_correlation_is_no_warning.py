"""Correlated parameters give no warning of a fit, at any door; the check before the fit keeps them.

The check of the model finds that some parameters of three close peaks are likely to end strongly
correlated. It finds the same for peaks two widths apart, which a fit of data with noise of 1 part
in 1000 gives to about 1 %, so as a warning it does not tell a good fit from a bad one. The peaks
here are 1.5 widths apart, where the errors are larger and other warnings stand. The check itself
still finds the correlation, since its hit rate is measured on it, and a stored result that holds
it as a warning opens and says what it said.
"""

import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from mcp_types import TextContent

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    IdentifiabilityWarning,
    fit_spectrum,
)
from spectrafit.fitting.identifiability import lint_model
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import JointInput, JointRequest
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec, qualified
from spectrafit.notebook import mime_bundle
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_html, render_json, render_markdown
from spectrafit.steps.paths import PathPolicy

KIND: Final = "likely_correlated"
CENTRES: Final = (-1.5, 0.0, 1.5)
NOISE: Final = 1e-3
MODEL: Final = FitModel(
    components=tuple(
        GaussianPeak(
            id=f"p{place}",
            amplitude=ParameterSpec(value=1.05, min=0.0),
            center=ParameterSpec(value=centre * 1.05),
            sigma=ParameterSpec(value=1.05, min=0.05),
        )
        for place, centre in enumerate(CENTRES)
    )
)


def _signal() -> RawSignal:
    """Draw the three peaks.

    Returns:
        RawSignal: 81 points with a sigma.
    """
    x = np.linspace(-8.0, 8.0, 81)
    clean = sum(np.exp(-0.5 * (x - centre) ** 2) for centre in CENTRES)
    return RawSignal(
        axis=x,
        values=clean + np.random.default_rng(1).normal(0.0, NOISE, x.size),
        sigma=np.full(x.size, NOISE),
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path="run.csv", sha256="sha256:" + "1" * 64),
    )


def _data() -> FitData:
    """Give the same points as the input of a fit.

    Returns:
        FitData: The points of `_signal`.
    """
    signal = _signal()
    return FitData(
        x=tuple(np.asarray(signal.axis).tolist()),
        y=tuple(np.asarray(signal.values).tolist()),
        sigma=(NOISE,) * len(signal.axis),
        axis_unit="eV",
        value_unit="counts",
    )


@pytest.fixture(scope="module")
def result() -> FitResult:
    return fit_spectrum(FitRequest(model=MODEL, data=_data()))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectSession:
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    init_project(tmp_path)
    return open_project(tmp_path, policy=PathPolicy.STRICT)


def test_the_check_finds_the_correlation_and_the_fit_does_not_warn_of_it(
    result: FitResult,
) -> None:
    found = lint_model(MODEL, result.request.data.x)
    assert KIND in {finding.kind for finding in found.findings}
    kinds = [warning.kind for warning in result.warnings]
    assert KIND not in kinds
    assert "likely_at_bound" in kinds  # every other finding of the check stays
    others = [finding for finding in found.findings if finding.kind != KIND]
    assert [w for w in result.warnings if isinstance(w, IdentifiabilityWarning)] == others
    assert KIND not in {warning.kind for warning in result.shown_warnings}


def test_a_joint_fit_of_one_spectrum_does_not_warn_of_it() -> None:
    spectrum = JointInput(signal="sha256:" + "a" * 64, data=_data())
    joint = fit_joint(JointRequest(spectra=(spectrum,), model=MODEL))
    assert KIND not in {warning.kind for warning in joint.shown_warnings}


def test_no_form_of_a_report_warns_of_it(result: FitResult) -> None:
    report = build_report(result, title="three peaks")
    for text in (render_json(report), render_markdown(report), render_html(report)):
        assert "correlated" not in text.replace("AUTOCORRELATED", "")


@pytest.mark.anyio
async def test_no_door_warns_of_it(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    source = session.store.put(_signal())
    call = ["fit", "fit", "--dry-run", "--project", str(session.project.root)]
    call += ["--source", source, "--model", MODEL.model_dump_json()]
    texts = []
    for form in ((), ("--json",)):
        assert run_cli(app, [*call, *form]) == codes.OK
        texts.append("".join(capsys.readouterr()))
    bundle = mime_bundle(sf.fit(source=source, model=MODEL, project=session))
    assert bundle is not None
    texts += [bundle.plain, bundle.html, bundle.response]
    step = {"source": source, "model": MODEL.model_dump(mode="json")}
    async with Client(build_server(project=session)) as client:
        answer = await client.call_tool("fit_fit", {"step": step})
    texts.append(json.dumps(answer.structured_content))
    texts += [block.text for block in answer.content if isinstance(block, TextContent)]
    name = qualified(MODEL.components[1], "amplitude")
    assert all(name in text for text in texts[:3])
    assert not [text for text in texts if KIND in text or "strongly correlated" in text]


def test_a_result_written_with_the_warning_opens_and_says_what_it_said(
    result: FitResult,
) -> None:
    (told,) = (f for f in lint_model(MODEL, result.request.data.x).findings if f.kind == KIND)
    old = result.model_copy(update={"warnings": (*result.warnings, told)})
    read = FitResult.model_validate_json(old.model_dump_json())
    assert read.warnings == old.warnings
    assert (KIND, told.message) in [(w.kind, w.message) for w in read.shown_warnings]
    shown = [(w.kind, w.message) for w in build_report(read, title="old").warnings]
    assert (KIND, told.message) in shown
