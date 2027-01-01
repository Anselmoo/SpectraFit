"""Profile intervals on request in every door.

One stored signal is fitted in a project of its own through the library step, the notebook
(``sf.fit``), the command line (``sf fit fit``) and the MCP tools. The interval of the straight line
is checked against its closed form, ``slope -+ z * sigma / sqrt(sum((x - mean)^2))``, so four doors
that agree on a wrong number do not pass. The open case is a broad Gaussian on a constant: a wider
one with a larger area draws nearly the same parabola, so the width has no upper edge at 95 %. The
undetermined case is the sum of two constants. The poorly determined case is the sum of two peaks
that lie 0.0005 apart, so the data give the sum of the heights and hardly either one. No fit of this
file makes the engine give up a covariance as ill-conditioned; there its warning is put in the
engine's place. The hint follows the three warnings.
"""

import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Final, get_args

import numpy as np
import pytest
import spectrafit_core
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from mcp_types import TextContent
from pydantic import BaseModel, ConfigDict, JsonValue
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.assess import profile as profile_module
from spectrafit.assess import profile_likelihood
from spectrafit.assess.profile import ProfileNotes, _edge_text, profile_notes
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._adapter import _number_lines
from spectrafit.fitting import FitData, FitResult, fit_spectrum
from spectrafit.fitting._core import WARNING_KINDS, CoreEngine
from spectrafit.fitting.fit_step import Fit, with_profile
from spectrafit.fitting.types import EngineOutcome, EngineWarning, EngineWarningKind, FitRequest
from spectrafit.mcp import build_server
from spectrafit.mcp._bounds import MAX_INLINE_BYTES
from spectrafit.mcp._notes import MAX_NOTE_CHARS, _cut, fit_note, fit_of
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    SaturatingExponential,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project import REGISTRY, ModelledResult
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.hashing import plan_hash, plan_preimage
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal
from spectrafit.project.uncertainty import (
    GATE_LEVELS,
    Interval,
    NoCovariance,
    NoSigma,
    OpenInterval,
    ParameterUncertainty,
    ProfileDiagnostics,
    ProfileTrace,
    UncertaintyError,
    UncertaintyResult,
    Verdict,
)
from spectrafit.steps.paths import PathPolicy

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastmcp.client.transports import FastMCPTransport

pytestmark = [pytest.mark.anyio]

X: Final = np.linspace(-1.0, 1.0, 41)
NOISE: Final = 0.02


def _signal(values: np.ndarray, *, axis: np.ndarray = X) -> RawSignal:
    noise = np.random.default_rng(0).normal(0.0, NOISE, axis.size)
    return raw(axis, values + noise, np.full(axis.size, NOISE))


class _Case(BaseModel):
    """A signal, a model and the parameter to profile.

    Attributes:
        signal (RawSignal): The signal.
        model (FitModel): The model.
        profile (tuple[str, ...]): The parameters to profile.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    signal: RawSignal
    model: FitModel
    profile: tuple[str, ...]


_LINE: Final = LinearBackground(
    id="line", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
)
_PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=0.0, vary=False),
    sigma=ParameterSpec(value=1.0, min=0.05),
)
_A: Final = ConstantBackground(id="a", c=ParameterSpec(value=1.0))
_B: Final = ConstantBackground(id="b", c=ParameterSpec(value=0.0))
SLOPE: Final = qualified(_LINE, "slope")
INTERCEPT: Final = qualified(_LINE, "intercept")
CENTER: Final = qualified(_PEAK, "center")
WIDTH: Final = qualified(_PEAK, "sigma")
FIRST: Final = qualified(_A, "c")
SECOND: Final = qualified(_B, "c")

LINE: Final = _Case(
    signal=_signal(0.5 + 2.0 * X),
    model=FitModel(components=(_LINE,)),
    profile=(SLOPE,),
)
BROAD: Final = _Case(
    signal=_signal(np.exp(-0.5 * X**2) / math.sqrt(2.0 * math.pi)),
    model=FitModel(components=(_PEAK, ConstantBackground(id="bg", c=ParameterSpec(value=0.0)))),
    profile=(WIDTH,),
)
CUT: Final = _Case(
    signal=_signal(np.ones(X.size)),
    model=FitModel(components=(ConstantBackground(id="a", c=ParameterSpec(value=1.0, min=0.999)),)),
    profile=(FIRST,),
)
FLAT: Final = _Case(
    signal=_signal(np.ones(X.size)),
    model=FitModel(components=(_A, _B)),
    profile=(FIRST,),
)


def _height(identifier: str, center: float) -> GaussianPeak:
    return GaussianPeak(
        id=identifier,
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=center, vary=False),
        sigma=ParameterSpec(value=0.3, vary=False),
    )


LEFT: Final = f"{_height('p', 0.0).id}.amplitude"
RIGHT: Final = f"{_height('q', 0.0).id}.amplitude"
TWINS: Final = _Case(
    signal=_signal(2.0 * np.exp(-0.5 * (X / 0.3) ** 2)),
    model=FitModel(components=(_height("p", 0.0), _height("q", 0.0005))),
    profile=(LEFT,),
)
SUM_AND_TWINS: Final = _Case(
    signal=_signal(1.0 + 2.0 * np.exp(-0.5 * (X / 0.3) ** 2)),
    model=FitModel(components=(*FLAT.model.components, *TWINS.model.components)),
    profile=(),
)


class _Seen(BaseModel):
    """What one door gave a user for one fit.

    Attributes:
        result (FitResult): The fit, read back from the door's own output.
        text (str): What the user or the agent reads next to it.
        session (ProjectSession): The project of that door.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    result: FitResult
    text: str
    session: ProjectSession


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _project(base: Path, door: str, case: _Case) -> tuple[ProjectSession, str]:
    folder = base / door
    folder.mkdir()
    init_project(folder)
    session = open_project(folder, policy=PathPolicy.STRICT)
    return session, session.store.put(case.signal)


def _through_json(result: FitResult) -> FitResult:
    read = fit_of(json.loads(result.model_dump_json()))
    assert isinstance(read, FitResult)
    return read


def _library(base: Path, case: _Case, profile: tuple[str, ...]) -> _Seen:
    session, source = _project(base, "library", case)
    result = Fit(source=source, model=case.model, profile=profile).run(session.fetch)
    stored = () if result.result is None else result.result.uncertainty
    notes = profile_notes(result.uncertainty, stored, result.parameter_units, result.warnings)
    text = "\n".join((*notes.interval_lines, *notes.next_lines))
    return _Seen(result=result, text=text, session=session)


def _notebook(base: Path, case: _Case, profile: tuple[str, ...]) -> _Seen:
    session, source = _project(base, "notebook", case)
    result = sf.fit(source=source, model=case.model, profile=profile, project=session)
    bundle = mime_bundle(result)
    assert bundle is not None
    # The view wraps at 100 columns; the words are compared, not the line breaks.
    return _Seen(result=result, text=" ".join(bundle.plain.split()), session=session)


def _cli(
    base: Path, case: _Case, profile: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> _Seen:
    session, source = _project(base, "cli", case)
    call = ["fit", "fit", "--project", str(session.project.root), "--source", source]
    call += ["--model", case.model.model_dump_json()]
    call += ["--profile", json.dumps(profile)] if profile else []
    assert run_cli(app, [*call, "--dry-run"]) == codes.OK
    text = capsys.readouterr().out
    assert run_cli(app, [*call, "--yes", "--json"]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    return _Seen(result=result, text=text, session=session)


async def _mcp(base: Path, case: _Case, profile: tuple[str, ...]) -> _Seen:
    session, source = _project(base, "mcp", case)
    step: dict[str, JsonValue] = {
        "source": source,
        "model": json.loads(case.model.model_dump_json()),
        **({"profile": list(profile)} if profile else {}),
    }
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        shown = await client.call_tool("fit_fit", {"step": step})
        result = FitResult.model_validate(shown.structured_content)
        await _commit(client, session, "fit_fit_commit", step)
        if profile:
            target: dict[str, JsonValue] = {"target": str(result.result_id)}
            await _commit(client, session, "project_commit_commit", target)
    notes = [block.text for block in shown.content if isinstance(block, TextContent)][1:]
    return _Seen(result=result, text="\n".join(notes), session=session)


async def _commit(
    client: "Client[FastMCPTransport]",
    session: ProjectSession,
    tool: str,
    step: dict[str, JsonValue],
) -> None:
    file_tool_proposal(session, tool, step)
    dry = await client.call_tool(tool, {"step": step})
    assert dry.structured_content is not None
    token = dry.structured_content["confirm_token"]
    done = await client.call_tool(tool, {"step": step, "confirm_token": token})
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed"


async def _every_door(
    base: Path, case: _Case, profile: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> dict[str, _Seen]:
    return {
        "library": _library(base, case, profile),
        "notebook": _notebook(base, case, profile),
        "cli": _cli(base, case, profile, capsys),
        "mcp": await _mcp(base, case, profile),
    }


def _profile(result: FitResult) -> UncertaintyResult:
    assert result.result is not None
    t0, profile = result.result.uncertainty
    assert t0 == result.uncertainty
    assert profile.method == "t1_profile_likelihood"
    return profile


def _row(result: FitResult, name: str) -> ParameterUncertainty:
    return next(row for row in _profile(result).parameters if row.name == name)


async def test_every_door_gives_the_same_interval_and_the_same_stored_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = await _every_door(tmp_path, LINE, LINE.profile, capsys)
    first = seen["library"].result
    row = _row(first, SLOPE)
    sd = NOISE / math.sqrt(float(np.sum((X - X.mean()) ** 2)))
    for interval, level in zip(row.intervals, GATE_LEVELS, strict=True):
        z = NormalDist().inv_cdf((1.0 + level) / 2.0)
        assert interval.lower == pytest.approx(row.estimate - z * sd, rel=1e-6)
        assert interval.upper == pytest.approx(row.estimate + z * sd, rel=1e-6)
    target = first.result_id
    assert target is not None
    documents: list[ModelledResult] = []
    for door, given_ in seen.items():
        assert given_.result.result_id == target, door
        assert _row(given_.result, SLOPE) == row, door
        assert "2.0" in given_.text, door
        assert " to " in given_.text, door
        if door in {"notebook", "cli"}:
            sf.commit(target=target, project=sf.open_project(given_.session.project.root))
        if door != "library":
            documents.append(given_.session.store.get(ModelledResult, target, REGISTRY).document)
    assert documents == [first.result] * 3


async def test_the_same_interval_as_the_library_function(tmp_path: Path) -> None:
    result = _library(tmp_path, LINE, LINE.profile).result
    assert _profile(result) == profile_likelihood(result, names=LINE.profile)


def test_the_same_request_in_another_order_is_the_same_step(tmp_path: Path) -> None:
    _, source = _project(tmp_path, "order", LINE)
    both = Fit(source=source, model=LINE.model, profile=(SLOPE, INTERCEPT))
    twice = Fit(source=source, model=LINE.model, profile=(INTERCEPT, SLOPE, SLOPE))
    assert both.profile == (INTERCEPT, SLOPE)
    assert plan_hash(both) == plan_hash(twice)


@given(names=st.lists(st.text(max_size=5), max_size=6))
def test_the_same_names_in_any_order_and_number_are_one_request(names: list[str]) -> None:
    step = Fit(source="a", model=LINE.model, profile=tuple(names))
    again = Fit(source="a", model=LINE.model, profile=tuple(reversed(names + names)))
    assert set(step.profile) == set(names)
    assert again == step


def test_the_same_record_as_before_without_a_profile() -> None:
    step = Fit(source="a", model=LINE.model)
    assert "profile" not in step.model_dump(mode="json")
    assert b"profile" not in plan_preimage(step)


def test_the_same_refusal_for_a_name_without_a_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, source = _project(tmp_path, "refused", BROAD)
    for name, words in ((f"{_PEAK.id}.nothing", "no parameter"), (CENTER, "held fixed")):
        with pytest.raises(UncertaintyError, match=words):
            sf.fit(source=source, model=BROAD.model, profile=(name,), project=session)
        call = ["fit", "fit", "--project", str(session.project.root), "--source", source]
        call += ["--model", BROAD.model.model_dump_json(), "--profile", json.dumps([name])]
        assert run_cli(app, [*call, "--dry-run"]) == 80
        assert words in capsys.readouterr().err
    assert session.operations.entries() == ()


def test_the_same_profile_in_a_process_that_never_named_the_assess_unit(tmp_path: Path) -> None:
    session, source = _project(tmp_path, "fresh", LINE)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from spectrafit.fitting.fit_step import Fit\n"
        "from spectrafit.project.session import open_project\n"
        "from spectrafit.steps.paths import PathPolicy\n"
        "assert 'spectrafit.assess' not in sys.modules\n"
        "step = Fit.model_validate_json(sys.argv[2])\n"
        "session = open_project(Path(sys.argv[1]), policy=PathPolicy.STRICT)\n"
        "print(step.run(session.fetch).result_id)\n"
    )
    step = Fit(source=source, model=LINE.model, profile=LINE.profile)
    done = subprocess.run(  # noqa: S603  the test's own interpreter
        [sys.executable, "-c", code, str(session.project.root), step.model_dump_json()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == step.run(session.fetch).result_id


def _counted(monkeypatch: pytest.MonkeyPatch) -> list[FitRequest]:
    solved: list[FitRequest] = []
    real: Callable[[CoreEngine, FitRequest], EngineOutcome] = CoreEngine.solve

    def solve(self: CoreEngine, request: FitRequest) -> EngineOutcome:
        solved.append(request)
        return real(self, request)

    monkeypatch.setattr(CoreEngine, "solve", solve)
    return solved


async def test_the_hint_names_the_call_in_every_door_and_runs_no_refit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every solve of a door is one `fit_spectrum` makes too; a refit holds a parameter."""
    solved = _counted(monkeypatch)
    plain = _library(tmp_path, FLAT, ()).result
    solved.clear()
    fit_spectrum(plain.request)
    alone = tuple(solved)
    call = json.dumps([FIRST, SECOND])
    assert plain.request in alone
    for door in ("notebook", "cli", "mcp"):
        solved.clear()
        if door == "notebook":
            seen = _notebook(tmp_path, FLAT, ())
            assert len(solved) == len(alone)
        elif door == "cli":
            seen = _cli(tmp_path, FLAT, (), capsys)
        else:
            seen = await _mcp(tmp_path, FLAT, ())
        assert solved, door
        assert all(request in alone for request in solved), door
        assert f"profile={call}" in seen.text, door
        assert f"--profile '{call}'" in seen.text, door
        assert seen.result.result is not None
        assert seen.result.result.uncertainty == (seen.result.uncertainty,)
    solved.clear()
    profile_likelihood(plain, names=FLAT.profile)
    assert not any(request in alone for request in solved)


async def test_the_hint_works_when_followed_and_then_names_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = await _every_door(tmp_path, FLAT, FLAT.profile, capsys)
    for door, given_ in seen.items():
        assert "open at both sides" in given_.text, door
        assert f"profile={json.dumps([SECOND])}" in given_.text, door
        assert "profile_not_closed" in given_.text, door


def test_no_hint_for_a_fit_whose_parameters_are_determined(tmp_path: Path) -> None:
    seen = _library(tmp_path, LINE, ())
    assert seen.text == ""
    assert "next" not in (mime_bundle(seen.result) or pytest.fail("no bundle")).plain


class _Hinted(BaseModel):
    """One verdict of the engine that calls a parameter undetermined.

    Attributes:
        kind (EngineWarningKind): The verdict.
        case (_Case): The fit that gets it.
        names (tuple[str, ...]): The parameters it names.
        planted (bool): Whether the warning is put in the engine's place (`_core_says`).
        words (str): How the next step says it.
    """

    model_config = ConfigDict(frozen=True)

    kind: EngineWarningKind
    case: _Case
    names: tuple[str, ...]
    planted: bool = False
    words: str


NOT: Final = "the data do not determine these parameters; "
POORLY: Final = "the data determine these parameters only poorly, alone or together; "
HINTED: Final = (
    _Hinted(kind="rank_deficient", case=FLAT, names=(FIRST, SECOND), words=NOT),
    _Hinted(kind="parameter_poorly_determined", case=TWINS, names=(LEFT, RIGHT), words=POORLY),
    _Hinted(kind="ill_conditioned", case=LINE, names=(INTERCEPT,), planted=True, words=POORLY),
)
EACH_VERDICT: Final = pytest.mark.parametrize("hinted", HINTED, ids=lambda hinted: hinted.kind)


def _core_says(monkeypatch: pytest.MonkeyPatch, kind: str, names: tuple[str, ...]) -> None:
    """Let every fit of the engine carry this one warning, its numbers unchanged.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.
        kind (str): The engine's own name of the kind.
        names (tuple[str, ...]): The parameters the warning names.
    """
    real = spectrafit_core.fit
    warning = spectrafit_core.ResultWarning.model_validate(
        {"kind": kind, "message": f"the engine doubts {', '.join(names)}", "parameters": names}
    )

    def fit(
        graph: spectrafit_core.FitGraph,
        data: spectrafit_core.MeasurementData,
        options: spectrafit_core.FitOptions,
    ) -> spectrafit_core.FitResult:
        return real(graph, data, options).model_copy(update={"warnings": [warning]})

    monkeypatch.setattr(spectrafit_core, "fit", fit)


def _prepare(monkeypatch: pytest.MonkeyPatch, hinted: _Hinted) -> None:
    if hinted.planted:
        (kind,) = (core for core, ours in WARNING_KINDS.items() if ours == hinted.kind)
        _core_says(monkeypatch, kind, hinted.names)


def _assert_named(hinted: _Hinted, seen: _Seen) -> None:
    """Check that the fit has the verdict and that the text next to it names the call.

    Args:
        hinted (_Hinted): The verdict.
        seen (_Seen): What a door gave.
    """
    (warning,) = (w for w in seen.result.outcome.warnings if w.kind == hinted.kind)
    assert warning.parameters == hinted.names
    call = json.dumps(list(hinted.names))
    assert f"{hinted.words}fit again with profile={call}" in seen.text
    assert f"(sf fit fit ... --profile '{call}')" in seen.text


@EACH_VERDICT
async def test_the_hint_of_each_verdict_names_the_call_in_every_door(
    hinted: _Hinted,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare(monkeypatch, hinted)
    solved = _counted(monkeypatch)
    plain = _library(tmp_path, hinted.case, ())
    alone = tuple(solved)
    _assert_named(hinted, plain)
    base = tmp_path / "again"
    base.mkdir()
    solved.clear()
    for door, seen in (await _every_door(base, hinted.case, (), capsys)).items():
        _assert_named(hinted, seen)
        assert seen.result.result is not None, door
        assert seen.result.result.uncertainty == (seen.result.uncertainty,), door
    assert solved
    assert all(request in alone for request in solved)


@EACH_VERDICT
def test_the_hint_itself_starts_no_engine_call(
    hinted: _Hinted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every door writes the hint of a finished fit; the engine is not called once for it."""
    _prepare(monkeypatch, hinted)
    seen = _library(tmp_path, hinted.case, ())
    solved = _counted(monkeypatch)
    stored = () if seen.result.result is None else seen.result.result.uncertainty
    notes = profile_notes(
        seen.result.uncertainty, stored, seen.result.parameter_units, seen.result.warnings
    )
    shown = mime_bundle(seen.result)
    assert shown is not None
    texts = (
        "\n".join(notes.next_lines),
        " ".join(shown.plain.split()),
        "\n".join(_number_lines(seen.result)),
        fit_note(_through_json(seen.result)) or "",
    )
    for text in texts:
        _assert_named(hinted, seen.model_copy(update={"text": text}))
    assert solved == []


@EACH_VERDICT
def test_the_hint_of_each_verdict_works_when_followed(
    hinted: _Hinted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(monkeypatch, hinted)
    seen = _library(tmp_path, hinted.case, hinted.names)
    diagnostics = _profile(seen.result).diagnostics
    assert isinstance(diagnostics, ProfileDiagnostics)
    assert {trace.name for trace in diagnostics.traces} == set(hinted.names)
    assert "fit again" not in seen.text


def test_the_hint_of_twin_peaks_leads_to_the_closed_form_interval(tmp_path: Path) -> None:
    """Two heights are a linear model, so their interval is ``z`` standard errors wide."""
    row = _row(_library(tmp_path, TWINS, (LEFT, RIGHT)).result, LEFT)
    shape = np.exp(-0.5 * ((X[:, None] - np.array([0.0, 0.0005])) / 0.3) ** 2) / NOISE
    sd = math.sqrt(float(np.linalg.inv(shape.T @ shape)[0, 0]))
    for interval, level in zip(row.intervals, GATE_LEVELS, strict=True):
        z = NormalDist().inv_cdf((1.0 + level) / 2.0)
        assert interval.upper - interval.lower == pytest.approx(2.0 * z * sd, rel=1e-4)


def test_the_hint_tells_not_determined_from_poorly_determined(tmp_path: Path) -> None:
    seen = _library(tmp_path, SUM_AND_TWINS, ())
    found = {w.kind: w.parameters for w in seen.result.outcome.warnings}
    assert found["rank_deficient"] == (FIRST, SECOND)
    call = json.dumps([FIRST, SECOND, LEFT, RIGHT])
    assert (
        f"the data do not determine {FIRST}, {SECOND} and determine {LEFT}, {RIGHT} only poorly, "
        f"alone or together; fit again with profile={call}"
    ) in seen.text


@pytest.mark.parametrize("kind", sorted(set(get_args(EngineWarningKind.__value__))))
def test_the_hint_follows_the_three_verdicts_and_no_other_warning(
    kind: EngineWarningKind, tmp_path: Path
) -> None:
    """Every kind the engine can give, even where it names a parameter."""
    result = _library(tmp_path, LINE, ()).result
    warning = EngineWarning(
        kind=kind,
        parameters=(SLOPE,),
        message="said",
        engine_kind="new" if kind == "other" else None,
    )
    named = profile_notes(result.uncertainty, (), {}, (warning,)).next_step is not None
    assert named == (kind in {hinted.kind for hinted in HINTED})


@pytest.mark.parametrize("kind", ["noise_scale_uncertain", "dof_clamped"])
async def test_a_warning_about_the_whole_fit_gives_no_hint_in_any_door(
    kind: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _core_says(monkeypatch, kind, ())
    for door, seen in (await _every_door(tmp_path, LINE, (), capsys)).items():
        assert [w.kind for w in seen.result.outcome.warnings] == [WARNING_KINDS[kind]], door
        assert "profile" not in seen.text, door


def test_a_hint_leaves_out_what_a_profile_cannot_follow(tmp_path: Path) -> None:
    """A fixed parameter is refused by the call, so a warning that mentions one does not name it."""
    result = _library(tmp_path, BROAD, ()).result
    warning = EngineWarning(
        kind="parameter_poorly_determined", parameters=(CENTER, WIDTH), message="said"
    )
    text = profile_notes(result.uncertainty, (), {}, (warning,)).next_step
    assert text is not None
    assert f"profile={json.dumps([WIDTH])}" in text
    fixed = warning.model_copy(update={"parameters": (CENTER,)})
    assert profile_notes(result.uncertainty, (), {}, (fixed,)).next_step is None
    absent = ParameterUncertainty(name=WIDTH, estimate=1.0, sigma=NoSigma(reason="excluded"))
    t0 = result.uncertainty.model_copy(update={"parameters": (absent,)})
    assert profile_notes(t0, (), {}, (warning,)).next_step is None


def test_a_sigma_withheld_by_t0_gives_the_hint_without_a_warning_of_the_engine(
    tmp_path: Path,
) -> None:
    result = _library(tmp_path, FLAT, ()).result
    text = profile_notes(result.uncertainty, (), {}, ()).next_step
    assert text is not None
    assert text.startswith(f"{NOT}fit again with profile={json.dumps([FIRST, SECOND])}")


async def test_the_hint_names_a_parameter_that_no_longer_changes_the_curve(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The NIST set BoxBOD from start1: called undetermined, so every door names the call.

    The profile starts from a point that is no minimum. The refit with the rate at 0 is refused,
    so no side closes and the verdict says that refits failed.
    The warning ``stopped_on_plateau`` stands beside the call and names the remedy.
    """
    rise = SaturatingExponential(
        id="k", amplitude=ParameterSpec(value=1.0), rate=ParameterSpec(value=1.0)
    )
    rate = qualified(rise, "rate")
    axis = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
    signal = raw(axis, np.array([109.0, 149.0, 149.0, 191.0, 213.0, 224.0]))
    signal = signal.model_copy(update={"sigma": None})
    case = _Case(signal=signal, model=FitModel(components=(rise,)), profile=(rate,))
    doors = await _every_door(tmp_path, case, (), capsys)
    for door, seen in doors.items():
        kinds = {w.kind for w in seen.result.warnings}
        assert {"rank_deficient", "stopped_on_plateau"} <= kinds, door
        assert f"{NOT}fit again with profile={json.dumps([rate])}" in seen.text, door
    fitted = doors["library"].result
    profiled = _with_profile(fitted, rate)
    row = _row(fitted.model_copy(update={"result": profiled}), rate)
    assert (row.intervals, row.open_intervals) == ((), ())
    assert row.sigma == NoSigma(reason="profile_not_closed")
    assert any("profile_refit_failed" in u.verdict.reasons for u in profiled.uncertainty)


def _with_profile(result: FitResult, name: str) -> ModelledResult:
    assert result.result is not None
    return with_profile(result.result, result, (name,))


def test_a_verdict_that_names_no_parameter_gives_no_hint(tmp_path: Path) -> None:
    """T0 can call the covariance ill-conditioned alone; it does not say in which parameter."""
    result = _library(tmp_path, TWINS, ()).result
    assert "ill_conditioned" in result.uncertainty.verdict.reasons
    assert profile_notes(result.uncertainty, (), {}, ()).next_step is None


@given(data=st.data())
def test_a_hint_names_each_undetermined_parameter_once_and_counts_the_rest(
    data: st.DataObject,
) -> None:
    """Any split of nine free parameters: at most six in the call, the not determined ones first."""
    names = [f"c{i}.c" for i in range(9)]
    groups = data.draw(st.lists(st.sampled_from("npb-"), min_size=9, max_size=9))
    missing = [n for n, g in zip(names, groups, strict=True) if g in "nb"]
    poorly = [n for n, g in zip(names, groups, strict=True) if g == "p"]
    warnings = [
        EngineWarning(kind=kind, parameters=tuple(about), message="said")
        for kind, about in (
            (
                "parameter_poorly_determined",
                [n for n, g in zip(names, groups, strict=True) if g in "pb"],
            ),
            ("rank_deficient", missing),
        )
        if about
    ]
    text = profile_notes(_t0_of(names), (), {}, warnings).next_step
    wanted = [*missing, *poorly]
    if not wanted:
        assert text is None
        return
    assert text is not None
    assert f"profile={json.dumps(wanted[:6])} for" in text
    assert ("more parameters are" in text) == (len(wanted) > 6)
    if len(wanted) > 6:
        assert f"; {len(wanted) - 6} more parameters are undetermined" in text
    assert ("not determine" in text) == bool(missing)
    assert ("poorly" in text) == bool(poorly)
    assert ("alone or together" in text) == bool(poorly and len(missing) < 6)


def _t0_of(names: list[str]) -> UncertaintyResult:
    """Give the T0 result of a fit of one line, its rows renamed.

    Args:
        names (list[str]): The names of the rows.

    Returns:
        UncertaintyResult: One determined parameter per name; no covariance to rename.
    """
    data = FitData(x=(0.0, 1.0), y=(1.0, 1.0), sigma=(1.0, 1.0), axis_unit="1", value_unit="1")
    model = FitModel(components=(_A,))
    t0 = fit_spectrum(FitRequest(model=model, data=data)).uncertainty
    (row,) = t0.parameters
    rows = tuple(row.model_copy(update={"name": name}) for name in names)
    return t0.model_copy(update={"parameters": rows})


@EACH_VERDICT
async def test_plant_a_missing_hint_fails_in_every_door(
    hinted: _Hinted,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the hint the check of the doors above fails, for each verdict and each door."""
    _prepare(monkeypatch, hinted)
    monkeypatch.setattr(profile_module, "_next_profile", lambda *_: None)
    for door, seen in (await _every_door(tmp_path, hinted.case, (), capsys)).items():
        assert hinted.kind in {w.kind for w in seen.result.outcome.warnings}, door
        with pytest.raises(AssertionError, match="fit again with profile="):
            _assert_named(hinted, seen)


@pytest.mark.parametrize("hinted", HINTED[1:], ids=lambda hinted: hinted.kind)
async def test_plant_a_door_that_drops_the_warnings_loses_its_hint(
    hinted: _Hinted,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The verdicts only the engine gives reach a door through its warnings alone."""
    _prepare(monkeypatch, hinted)
    real = profile_notes

    def deaf(
        t0: UncertaintyResult,
        stored: tuple[UncertaintyResult, ...],
        units: dict[str, str],
        _warnings: tuple[EngineWarning, ...],
    ) -> ProfileNotes:
        return real(t0, stored, units, ())

    monkeypatch.setattr(profile_module, "profile_notes", deaf)
    seen = await _every_door(tmp_path, hinted.case, (), capsys)
    for door in ("notebook", "cli", "mcp"):
        with pytest.raises(AssertionError, match="fit again with profile="):
            _assert_named(hinted, seen[door])


async def test_an_interval_open_at_one_side_is_shown_as_such_in_every_door(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = await _every_door(tmp_path, BROAD, BROAD.profile, capsys)
    row = _row(seen["library"].result, WIDTH)
    (closed,), (opened,) = row.intervals, row.open_intervals
    assert (closed.level, opened.level) == GATE_LEVELS
    assert opened.upper is None
    assert not opened.at_bound
    assert opened.lower is not None
    assert opened.lower < closed.lower < row.estimate < closed.upper
    for door, given_ in seen.items():
        assert _row(given_.result, WIDTH) == row, door
        assert "95 % from 0." in given_.text, door
        assert "eV, open above" in given_.text, door


async def test_an_open_or_cut_interval_names_its_bound_in_every_door(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = await _every_door(tmp_path, CUT, CUT.profile, capsys)
    row = _row(seen["library"].result, FIRST)
    assert [(i.lower, i.lower_at_bound, i.upper_at_bound) for i in row.intervals] == [
        (0.999, True, False)
    ] * 2
    for door, given_ in seen.items():
        assert _row(given_.result, FIRST) == row, door
        assert given_.text.count("0.999 (parameter bound) to 1.00") == 2, door


def test_an_open_interval_whose_edge_is_a_bound_stores_it(tmp_path: Path) -> None:
    """Two constants, one bounded below: the sum is fixed, so nothing closes the upper side."""
    model = FitModel(
        components=(
            ConstantBackground(id="a", c=ParameterSpec(value=1.0, min=0.9)),
            _B,
        )
    )
    case = _Case(signal=FLAT.signal, model=model, profile=(FIRST,))
    seen = _library(tmp_path, case, case.profile)
    row = _row(seen.result, FIRST)
    assert row.intervals == ()
    assert row.open_intervals == tuple(
        OpenInterval(level=level, lower=0.9, at_bound=True) for level in GATE_LEVELS
    )
    assert "from 0.9 (parameter bound) a.u., open above" in seen.text


async def test_an_open_interval_reaches_an_agent_whose_fit_is_too_large_to_send(
    tmp_path: Path,
) -> None:
    axis = np.linspace(-1.0, 1.0, 2001)
    values = np.exp(-0.5 * axis**2) / math.sqrt(2.0 * math.pi)
    signal = raw(axis, values + np.random.default_rng(0).normal(0.0, 0.14, axis.size))
    signal = signal.model_copy(update={"sigma": None})
    case = _Case(signal=signal, model=BROAD.model, profile=BROAD.profile)
    session, source = _project(tmp_path, "large", case)
    step = {
        "source": source,
        "model": json.loads(case.model.model_dump_json()),
        "profile": [WIDTH],
    }
    async with Client(build_server(project=session)) as client:
        shown = await client.call_tool("fit_fit", {"step": step})
    assert shown.structured_content is not None
    assert shown.structured_content["size_bytes"] > MAX_INLINE_BYTES
    texts = [b.text for b in shown.content if isinstance(b, TextContent)]
    (starts,) = [text for text in texts if text.startswith("other starts: ")]
    summary, values, warned, note = [text for text in texts if text != starts]
    assert json.loads(summary) == shown.structured_content
    assert values.startswith("values of this fit:\n  success: true\n")
    assert "\n  component_not_significant: " in warned
    assert note.startswith(f"profile intervals\n  {WIDTH}: ")


def _shown(row: ParameterUncertainty, unit: str = "eV") -> str:
    """Write one profiled parameter through the notes.

    Returns:
        str: Its text.
    """
    profile = UncertaintyResult(
        method="t1_profile_likelihood",
        parameters=(row,),
        covariance=NoCovariance(reason="not_a_covariance_method"),
        diagnostics=ProfileDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=5,
            max_threshold=4.0,
            traces=(ProfileTrace(name=row.name, values=(row.estimate,), delta_chi2=(0.0,)),),
            n_refits=0,
            n_failed_refits=0,
        ),
        verdict=Verdict.of(()),
    )
    ((_, text),) = profile_notes(profile, (profile,), {row.name: unit}, ()).intervals
    return text


_LOW, _HIGH = GATE_LEVELS

CLOSED: Final = Interval(level=_HIGH, lower=1.0, upper=4.0)


@pytest.mark.parametrize(
    ("closed", "opened", "words"),
    [
        ((CLOSED,), (), "95 % 1 to 4 eV"),
        (
            (CLOSED.model_copy(update={"lower_at_bound": True}),),
            (),
            "95 % 1 (parameter bound) to 4 eV",
        ),
        (
            (CLOSED.model_copy(update={"upper_at_bound": True}),),
            (),
            "95 % 1 to 4 (parameter bound) eV",
        ),
        ((), (OpenInterval(level=_HIGH, lower=1.0),), "95 % from 1 eV, open above"),
        ((), (OpenInterval(level=_HIGH, upper=4.0),), "95 % up to 4 eV, open below"),
        (
            (),
            (OpenInterval(level=_HIGH, lower=1.0, at_bound=True),),
            "95 % from 1 (parameter bound) eV, open above",
        ),
        (
            (),
            (OpenInterval(level=_HIGH, upper=4.0, at_bound=True),),
            "95 % up to 4 (parameter bound) eV, open below",
        ),
        ((), (), "95 % open at both sides"),
    ],
)
def test_an_open_side_and_a_bound_have_their_own_words(
    closed: tuple[Interval, ...], opened: tuple[OpenInterval, ...], words: str
) -> None:
    """The table of a level: closed or open below, above or at both sides, with a bound or not."""
    row = ParameterUncertainty(
        name=WIDTH,
        estimate=2.0,
        sigma=NoSigma(reason="profile_not_closed"),
        intervals=closed,
        open_intervals=opened,
    )
    assert _shown(row) == f"2 eV; 68.27 % open at both sides; {words}"
    assert "eV" not in _shown(row, "1")


@given(
    value=st.floats(min_value=-1e12, max_value=1e12, allow_subnormal=False),
    distance=st.floats(min_value=1e-9, max_value=1e12),
)
def test_a_written_edge_is_right_to_a_hundredth_of_its_distance(
    value: float, distance: float
) -> None:
    """Three digits of the distance: off by at most half a unit of the third, or of the 17th."""
    written = float(_edge_text(value, distance))
    assert abs(written - value) <= max(0.0051 * distance, 0.0051 * abs(value) * 1e-14)


@pytest.mark.parametrize("n_lines", [0, 1, 40, 41, 400])
def test_a_note_ends_at_a_whole_line_and_counts_the_rest(n_lines: int) -> None:
    lines = tuple(f"{i:03d}" + "x" * 97 for i in range(n_lines))
    text = _cut(lines)
    if n_lines == 0:
        assert text is None
        return
    assert text is not None
    assert len(text) <= MAX_NOTE_CHARS
    shown = text.split("\n")
    if n_lines <= 40:
        assert tuple(shown) == lines
    else:
        assert tuple(shown[:-1]) == lines[: len(shown) - 1]
        assert shown[-1] == f"... {n_lines - len(shown) + 1} more lines in the output"


def test_empty_notes_have_no_line() -> None:
    assert (ProfileNotes().interval_lines, ProfileNotes().next_lines) == ((), ())
