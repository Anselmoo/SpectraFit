"""Two verdicts of the engine reach every door in words a user can act on.

A joint fit that does not describe one of its spectra is no success, and a fit that ends with a
tied parameter outside its limits is refused. The engine says both with its own keys and counts
spectra as datasets; no door may show that text. The other wrong inputs the engine refuses never
reach it, since SpectraFit refuses them before.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final, override

import numpy as np
import pytest
import spectrafit_core
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from mcp_types import TextContent
from pydantic import ValidationError

import spectrafit as sf
from spectrafit.assess.profile import MAX_STEPS, fit_profile_notes
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    BatchItem,
    FitData,
    FitError,
    FitRequest,
    fit_spectrum,
    run_batch,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine_words import engine_text, failure_text, tied_limit_error
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.spectrum_names import short_id
from spectrafit.fitting.types import (
    EngineOutcome,
    FitResult,
    JointFitResult,
    JointInput,
    JointRequest,
)
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    AnyTie,
    FitModel,
    GaussianPeak,
    LinearTerm,
    LinearTie,
    ParameterSpec,
    ParamRef,
    RatioTie,
    UnknownComponentError,
    UnknownParameterError,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project.hashing import content_hash
from spectrafit.project.labels import record_labels
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.project.uncertainty import NoSigma, ProfileDiagnostics, Sigma, Verdict
from spectrafit.report.build import build_report
from spectrafit.steps.paths import PathPolicy

AXIS: Final = np.linspace(-5.0, 5.0, 101)
NOISE: Final = 0.01
ENGINE_WORDS: Final = re.compile(
    r"lost_dataset|tied_outside_limits|unsupported_by_solver|evaluation error|\bnode|\bedge|"
    r"\bdataset|terminat|r2=|\d e-\d"
)
"""The engine's own words for these two verdicts."""


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def session(tmp_path: Path) -> ProjectSession:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return open_project(folder, policy=PathPolicy.LOCATE)


def _gauss(center: float, height: float = 2.0, width: float = 0.4) -> np.ndarray:
    return height * np.exp(-0.5 * ((AXIS - center) / width) ** 2)


def _noisy(curve: np.ndarray, seed: int) -> np.ndarray:
    return curve + np.random.default_rng(seed).normal(0.0, NOISE, AXIS.size)


def _data(values: np.ndarray, *, sigma: bool = True) -> FitData:
    return FitData(
        x=tuple(AXIS.tolist()),
        y=tuple(values.tolist()),
        sigma=(NOISE,) * AXIS.size if sigma else None,
        axis_unit="eV",
        value_unit="1",
    )


def _signal(place: int) -> str:
    return "sha256:" + f"{place + 1:x}" * 64


# A line in every spectrum, started at the first one: a line far from there is lost.
LINE: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=-2.0),
    sigma=ParameterSpec(value=0.4),
)
FOUND, FAR = -2.0, 4.0
WIDTH: Final = qualified(LINE, "sigma")


def _several(centers: tuple[float, ...], shared: tuple[str, ...] = (WIDTH,)) -> JointFitResult:
    spectra = tuple(
        JointInput(signal=_signal(k), data=_data(_noisy(_gauss(center), k)))
        for k, center in enumerate(centers)
    )
    return fit_joint(
        JointRequest(spectra=spectra, model=FitModel(components=(LINE,)), shared=shared)
    )


def _width(component: str) -> str:
    return qualified(LINE.model_copy(update={"id": component}), "sigma")


WIDTH_A: Final = _width("a")
HEIGHT_A: Final = qualified(LINE.model_copy(update={"id": "a"}), "amplitude")


def _ref(component: str, name: str = "sigma") -> ParamRef:
    return ParamRef(kind="gaussian", id=component, param=name)


def _pair(
    *,
    high: float | None = None,
    low: float | None = None,
    tie: AnyTie | None = None,
) -> FitModel:
    """Two lines, the width of ``b`` 1.3 times that of ``a``, with limits of its own.

    A tied parameter ignores its start value, which only has to lie inside the limits.

    Returns:
        FitModel: The model.
    """
    start = high if low is None else low
    a = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=1.8),
        center=ParameterSpec(value=-1.0),
        sigma=ParameterSpec(value=0.6),
    )
    b = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=0.9),
        center=ParameterSpec(value=1.5),
        sigma=ParameterSpec(value=start or 0.78, vary=False, min=low, max=high),
    )
    tied = RatioTie(target=_ref("b"), source=_ref("a"), factor=1.3) if tie is None else tie
    return FitModel(components=(a, b), ties=(tied,))


def _limited(side: str, limit: float) -> FitModel:
    return _pair(low=limit) if side == "low" else _pair(high=limit)


PAIR: Final = _noisy(_gauss(-1.0, 2.0, 0.6) + _gauss(1.5, 1.0, 0.78), 3)


def _clean(text: str) -> bool:
    return ENGINE_WORDS.search(text) is None


def _lost_words(signal: str) -> tuple[str, ...]:
    return (
        f"the joint fit does not describe spectrum s1 (content id {short_id(signal)})",
        "no better than a constant",
        "Check the shared values too, because it took part in the fit",
        "fit it alone to see whether the model and the start values suit it",
        "and look whether the curve follows the line",
        "leave it out",
    )


def test_a_lost_spectrum_is_named_with_what_it_means_and_what_to_do() -> None:
    fit = _several((FOUND, FAR))
    assert not fit.outcome.success
    (told,) = [w.message for w in fit.shown_warnings if w.kind == "engine_not_converged"]
    assert all(words in told for words in _lost_words(_signal(1)))
    assert _clean(told)
    assert fit.outcome.message.startswith("lost_dataset (dataset 1: ")


def test_the_sentence_names_every_lost_spectrum() -> None:
    told = failure_text(_several((FOUND, FAR, FOUND, FAR)))
    assert re.search(r"the spectra s1 \(content id 2+\), s3 \(content id 4+\): ", told)
    assert "fit them alone" in told
    assert "Check the shared values too, because they took part in the fit" in told


def test_without_a_shared_value_the_sentence_does_not_speak_of_one() -> None:
    told = failure_text(_several((FOUND, FAR), shared=()))
    assert "spectrum s1" in told
    assert "shared" not in told


def test_when_every_spectrum_is_lost_there_are_no_other_spectra() -> None:
    fit = _several((FOUND, FAR))
    message = fit.outcome.message.replace("dataset 1: ", "dataset 0: r2=0e0, dataset 1: ")
    both = fit.model_copy(update={"outcome": fit.outcome.model_copy(update={"message": message})})
    told = failure_text(both)
    assert "the spectra s0" in told
    assert "The shared values mean nothing either" in told
    assert "Check the shared values" not in told
    assert "fit them alone" in told
    assert "leave them out" not in told


def test_when_every_spectrum_is_lost_and_none_is_shared_the_sentence_names_no_shared_value() -> (
    None
):
    fit = _several((FOUND, FAR), shared=())
    message = fit.outcome.message.replace("dataset 1: ", "dataset 0: r2=0e0, dataset 1: ")
    both = fit.model_copy(update={"outcome": fit.outcome.model_copy(update={"message": message})})
    assert "shared" not in failure_text(both)


def test_a_joint_fit_that_found_every_line_is_a_success_as_before() -> None:
    fit = _several((FOUND, FOUND + 0.1))
    assert fit.outcome.success
    assert engine_text(fit) == fit.outcome.message
    assert "engine_not_converged" not in {w.kind for w in fit.shown_warnings}


@pytest.mark.parametrize(
    ("side", "limit", "words"),
    [("high", 0.6, "above its max of 0.6"), ("low", 0.9, "below its min of 0.9")],
)
def test_a_tied_parameter_outside_its_limit_is_named_with_value_limit_and_source(
    side: str, limit: float, words: str
) -> None:
    with pytest.raises(FitError) as refused:
        fit_spectrum(FitRequest(model=_limited(side, limit), data=_data(PAIR)))
    problem, advice = refused.value.problem, refused.value.next_step
    assert re.match(rf"the fit ended with b\.sigma at 0\.7[78]\d*, {re.escape(words)}\. ", problem)
    assert "b.sigma is tied to a.sigma" in problem
    assert advice == (
        "limit a.sigma instead, so that b.sigma stays inside, change the limit of b.sigma, or "
        "remove the tie and let b.sigma vary"
    )
    assert _clean(problem + advice)


@pytest.mark.parametrize("side", ["low", "high"])
@pytest.mark.parametrize("held", [0.5, 0.6])
def test_the_limit_itself_is_allowed_and_the_next_number_is_not(side: str, held: float) -> None:
    """The source is held, so the tied width is exactly 1.3 times it, whatever the data are."""
    source = (
        _pair().components[0].model_copy(update={"sigma": ParameterSpec(value=held, vary=False)})
    )
    value = 1.3 * held
    step = 1e-9 if side == "low" else -1e-9

    def fit(limit: float) -> FitResult:
        model = _limited(side, limit)
        components = (source, *model.components[1:])
        return fit_spectrum(
            FitRequest(model=FitModel(components=components, ties=model.ties), data=_data(PAIR))
        )

    for allowed in (value, value - step):
        assert fit(allowed).outcome.parameters[-1].value == value
    with pytest.raises(FitError) as refused:
        fit(value + step)
    shown = re.search(r"at (\S+), \w+ its \w+ of (\S+)\. ", refused.value.problem)
    assert shown is not None
    assert shown[1] != shown[2]
    assert refused.value.next_step.startswith("change the value of a.sigma, ")


def test_a_tie_with_several_sources_names_them_all() -> None:
    tie = LinearTie(
        target=_ref("b"),
        terms=(
            LinearTerm(source=_ref("a"), factor=1.0),
            LinearTerm(source=_ref("a", "amplitude"), factor=0.1),
        ),
    )
    with pytest.raises(FitError, match=r"b\.sigma is tied to a\.sigma, a\.amplitude"):
        fit_spectrum(FitRequest(model=_pair(high=0.6, tie=tie), data=_data(PAIR)))


def test_the_advice_follows_a_chain_of_ties_to_the_free_parameter() -> None:
    """A limit on a parameter that is tied itself would again only be checked at the end."""
    pair = _pair()
    c = pair.components[1].model_copy(
        update={
            "id": "c",
            "amplitude": ParameterSpec(value=0.0, vary=False),
            "sigma": ParameterSpec(value=0.6, vary=False, max=0.6),
        }
    )
    model = FitModel(
        components=(*pair.components, c),
        ties=(*pair.ties, RatioTie(target=_ref("c"), source=_ref("b"), factor=1.0)),
    )
    with pytest.raises(FitError) as refused:
        fit_spectrum(FitRequest(model=model, data=_data(PAIR)))
    assert "c.sigma is tied to b.sigma, " in refused.value.problem
    assert refused.value.next_step.startswith("limit a.sigma instead, so that c.sigma stays")


@pytest.mark.parametrize("shared", [(), (_width("a"),)], ids=["own", "shared"])
def test_a_joint_fit_names_a_tied_parameter_as_its_result_does(shared: tuple[str, ...]) -> None:
    spectra = tuple(JointInput(signal=_signal(k), data=_data(PAIR * (k + 1))) for k in range(2))

    asked = JointRequest(spectra=spectra, model=_pair(high=0.6), shared=shared)
    with pytest.raises(FitError) as refused:
        fit_joint(asked)
    source = _width("a") if shared else _width("a_s0")
    assert f"b_s0.sigma is tied to {source}, " in refused.value.problem
    assert refused.value.next_step.startswith(f"limit {source} instead, ")
    assert _clean(str(refused.value))


class _Stopped(CoreEngine):
    """The engine, stopped early with a tied parameter outside its limit."""

    @override
    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit and call the end no success.

        Args:
            request (FitRequest): The request.

        Returns:
            EngineOutcome: The outcome with the message of a spent limit and a broken one.
        """
        message = "max_iterations; tied_outside_limits (b.sigma=7.8e-1 is outside its max of 6e-1)"
        done = super().solve(request)
        return done.model_copy(update={"message": message, "success": False})


def test_a_failed_fit_says_beside_its_reason_that_a_tied_parameter_left_its_limit() -> None:
    told = "max_iterations; b.sigma, tied to a.sigma, ended at 0.78, above its max of 0.6"
    failed = fit_spectrum(FitRequest(model=_pair(high=2.0), data=_data(PAIR)), engine=_Stopped())
    assert failure_text(failed) == f"the engine reports no convergence: {told}"
    assert failed.shown_warnings[0].message == failure_text(failed)
    report = build_report(failed, title="t")
    assert report.statistics.message == told
    batch = run_batch(
        (BatchItem(label="one", data=_data(PAIR)),), _pair(high=2.0), engine=_Stopped()
    )
    assert f"the engine reported no success: {told}" in (batch.rows[0].reason or "")
    bundle = mime_bundle(failed)
    assert bundle is not None
    assert told in bundle.plain
    assert _clean(bundle.plain)


def test_another_refusal_is_not_taken_for_a_tied_parameter() -> None:
    assert tied_limit_error(_pair(), _width("a"), "x") is None


def test_a_refusal_whose_numbers_cannot_be_read_still_names_the_parameter() -> None:
    refused = tied_limit_error(_pair(), _width("b"), "another text")
    assert refused is not None
    assert refused.problem.startswith("the fit ended with b.sigma outside its limits. b.sigma is")


@given(
    value=st.floats(-1e6, 1e6, allow_nan=False),
    steps=st.integers(1, 1000),
    side=st.sampled_from(["min", "max"]),
)
def test_the_two_numbers_never_look_alike(value: float, steps: int, side: str) -> None:
    towards = np.inf if side == "min" else -np.inf
    limit = value
    for _ in range(steps):
        limit = float(np.nextafter(limit, towards))
    text = f"ends at {value!r}, outside its {side} of {limit!r}; and so on"
    refused = tied_limit_error(_pair(), _width("b"), text)
    assert refused is not None
    shown = re.search(r"at (\S+), \w+ its \w+ of (\S+)\. ", refused.problem)
    assert shown is not None
    assert (float(shown[1]) < float(shown[2])) == (side == "min")
    assert shown[1] != shown[2]


def _store(session: ProjectSession, curves: tuple[np.ndarray, ...]) -> list[str]:
    ids: list[str] = []
    for place, values in enumerate(curves):
        signal = RawSignal(
            axis=AXIS,
            values=values,
            axis_unit="eV",
            value_unit="counts",
            source=SourceFile(path=f"run{place}.csv", sha256="sha256:" + f"{place}" * 64),
        )
        ids.append(session.store.put(signal))
        record_labels(session, (ids[-1],), ((f"scan{place}", 2),), (signal,))
    return ids


def _joint_args(session: ProjectSession, ids: list[str], model: FitModel) -> dict[str, str]:
    return {
        "--project": str(session.project.root),
        "--sources": json.dumps(ids),
        "--model": model.model_dump_json(),
    }


def _flat(options: dict[str, str]) -> list[str]:
    return [text for pair in options.items() for text in pair]


@pytest.mark.anyio
async def test_a_lost_spectrum_is_told_at_every_door(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = _store(session, (_noisy(_gauss(FOUND), 0), _noisy(_gauss(FAR), 1)))
    model = FitModel(components=(LINE,))
    options = _joint_args(session, ids, model) | {"--shared": json.dumps([WIDTH])}
    lost = "scan1"
    place = sorted(ids).index(ids[1])

    assert run_cli(app, ["fit", "joint", *_flat(options), "--yes"]) == codes.OK
    fitted = capsys.readouterr().out
    fit = sf.joint(sources=tuple(ids), model=model, shared=(WIDTH,), project=session)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    assert run_cli(app, ["show", "result", "--project", str(session.project.root)]) == codes.OK
    stored = capsys.readouterr().out
    bundle = mime_bundle(fit)
    server = build_server(project=open_project(session.project.root, policy=PathPolicy.STRICT))
    async with Client(server) as client:
        step = {"sources": ids, "model": model.model_dump(mode="json"), "shared": [WIDTH]}
        answer = await client.call_tool("fit_joint", {"step": step})
    agent = "\n".join(b.text for b in answer.content[1:] if isinstance(b, TextContent))
    assert bundle is not None
    for text in (fitted, stored):
        assert f"the joint fit does not describe spectrum s{place} ('{lost}' from run1.csv)" in text
    for text in (bundle.plain, agent):
        assert f"the joint fit does not describe spectrum s{place} (content id " in text
    for text in (fitted, stored, bundle.plain, agent):
        assert "Check the shared values too, because it took part in the fit" in text
        assert "or leave it out" in text
        assert _clean(text)


@pytest.mark.anyio
async def test_a_tied_parameter_outside_its_limit_is_refused_at_every_door(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """Python raises, the notebook shows that error, and the report fits again before it is made."""
    (source,) = _store(session, (PAIR,))
    model = _pair(high=0.6)
    options = {
        "--project": str(session.project.root),
        "--source": source,
        "--model": model.model_dump_json(),
    }
    told: list[str] = []
    assert run_cli(app, ["fit", "fit", *_flat(options), "--dry-run"]) != codes.OK
    told.append(capsys.readouterr().err)
    with pytest.raises(FitError) as refused:
        sf.fit(source=source, model=model, project=session)
    told.append(str(refused.value))
    with pytest.raises(FitError) as unreported:
        sf.build_report(request=FitRequest(model=model, data=_data(PAIR)), title="t")
    told.append(str(unreported.value))
    server = build_server(project=open_project(session.project.root, policy=PathPolicy.STRICT))
    async with Client(server) as client:
        step = {"source": source, "model": model.model_dump(mode="json")}
        with pytest.raises(ToolError) as answered:
            await client.call_tool("fit_fit", {"step": step})
    told.append(str(answered.value))
    batch = run_batch((BatchItem(label="one", data=_data(PAIR)),), model)
    assert batch.rows[0].status == "failed"
    told.append(batch.rows[0].reason or "")
    for text in told:
        assert "the fit ended with b.sigma at 0.78" in text
        assert "above its max of 0.6" in text
        assert "b.sigma is tied to a.sigma" in text
        assert "limit a.sigma instead" in text
        assert "Traceback" not in text
        assert _clean(text)


def _never(*_args: object, **_kwargs: object) -> None:
    pytest.fail("the engine was called")


def _joint(count: int, *shared: str) -> JointRequest:
    spectra = tuple(
        JointInput(signal=_signal(k), data=_data(_noisy(_gauss(FOUND), k))) for k in range(count)
    )
    return JointRequest(spectra=spectra, model=FitModel(components=(LINE,)), shared=shared)


@pytest.mark.parametrize(
    ("ask", "error", "words"),
    [
        (
            lambda: FitData(x=(), y=(), axis_unit="eV", value_unit="1"),
            ValidationError,
            "at least 2 items",
        ),
        (
            lambda: fit_spectrum(
                FitRequest(
                    model=FitModel(components=(LINE,)),
                    data=_data(PAIR).model_copy(update={"masked": tuple(range(AXIS.size))}),
                )
            ),
            FitError,
            "no unmasked points",
        ),
        (lambda: FitModel(components=()), ValidationError, "components"),
        (lambda: _joint(0), ValidationError, "at least 1 item"),
        (lambda: fit_joint(_joint(2, _width("q"))), UnknownComponentError, "'q'"),
        (lambda: fit_joint(_joint(2, "p.sigm")), UnknownParameterError, "'sigm'"),
    ],
    ids=["no points", "all masked", "no component", "no spectrum", "shared id", "shared name"],
)
def test_input_the_engine_refuses_is_refused_before_it_is_asked(
    monkeypatch: pytest.MonkeyPatch, ask: Callable[[], object], error: type[Exception], words: str
) -> None:
    """No points, no component, no spectrum and a misspelt shared name.

    A spectrum number out of range cannot be asked for: SpectraFit gives the numbers itself.
    """
    monkeypatch.setattr(spectrafit_core, "fit", _never)
    with pytest.raises(error, match=words):
        ask()


def _profiled(model: FitModel, seed: int = 3) -> FitResult:
    """Fit two lines whose tied width ends just below 0.8, and profile the width it follows.

    Returns:
        FitResult: The fit with its stored form.
    """
    curve = _gauss(-1.0, 2.0, 0.605) + _gauss(1.5, 1.0, 1.3 * 0.605)
    values = curve + np.random.default_rng(seed).normal(0.0, 5 * NOISE, AXIS.size)
    signal = RawSignal(
        axis=AXIS,
        values=values,
        sigma=np.full(AXIS.size, 5 * NOISE),
        axis_unit="eV",
        value_unit="1",
        source=SourceFile(path="run.csv", sha256="sha256:" + "0" * 64),
    )
    ident = content_hash(signal)
    return Fit(source=ident, model=model, profile=(WIDTH_A, HEIGHT_A)).run(lambda _: signal)


def test_an_interval_left_open_by_a_tied_limit_names_the_limit_and_what_to_do() -> None:
    fit = _profiled(_pair(high=0.8))
    assert fit.outcome.success
    assert any("open above" in line for line in fit_profile_notes(fit).interval_lines)
    told = fit_profile_notes(fit).next_step
    assert told is not None
    assert told.startswith("the profile of a.amplitude, a.sigma stays open because ")
    assert re.search(r"b\.sigma at 0\.8\d*, above its max of 0\.8\. ", told)
    assert "limit a.sigma instead, so that b.sigma stays inside" in told
    assert told.endswith("remove the tie and let b.sigma vary; then fit again")
    assert _clean(told)


def test_a_limit_of_the_source_closes_the_interval_as_the_next_step_says() -> None:
    """Below the limit of the tied width the free one ends at its own bound, and so the edge."""
    pair = _pair(high=0.8)
    free = pair.components[0].model_copy(
        update={"sigma": ParameterSpec(value=0.6, max=0.8 / 1.3 - 1e-9)}
    )
    fit = _profiled(FitModel(components=(free, *pair.components[1:]), ties=pair.ties))
    assert fit_profile_notes(fit).next_step is None
    (row,) = [line for line in fit_profile_notes(fit).interval_lines if WIDTH_A in line]
    assert "open" not in row


@pytest.mark.parametrize("high", [None, 0.9])
def test_a_profile_no_limit_stops_has_no_next_step(high: float | None) -> None:
    fit = _profiled(_pair(high=high))
    assert fit_profile_notes(fit).next_step is None
    assert "open" not in "".join(fit_profile_notes(fit).interval_lines)


def test_a_lower_limit_of_a_tied_parameter_is_named_too() -> None:
    told = fit_profile_notes(_profiled(_pair(low=0.775), seed=0)).next_step
    assert told is not None
    assert re.search(r"b\.sigma at 0\.7\d*, below its min of 0\.775\. ", told)


def test_a_trial_fit_that_fails_for_another_reason_blames_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _profiled(_pair(high=0.8))

    def broken(_engine: CoreEngine, _request: FitRequest) -> EngineOutcome:
        problem = "the model is not finite"
        raise FitError(problem, "change the start values")

    monkeypatch.setattr(CoreEngine, "solve", broken)
    assert fit_profile_notes(fit).next_step is None


def test_only_a_profile_with_a_failed_trial_fit_is_looked_at_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile can also stay open because it is flat, and then no trial fit is run again."""
    fit = _profiled(_pair(high=0.8))
    assert fit.result is not None
    *before, profile = fit.result.uncertainty
    flat = profile.model_copy(update={"verdict": Verdict.of({"profile_not_closed"})})
    kept = fit.result.model_copy(update={"uncertainty": (*before, flat)})
    monkeypatch.setattr(CoreEngine, "solve", _never)
    assert fit_profile_notes(fit.model_copy(update={"result": kept})).next_step is None


def test_a_side_that_used_up_its_trial_fits_blames_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No trial fit ran beyond the last step the walk may take."""
    fit = _profiled(_pair(high=0.8))
    assert fit.result is not None
    *before, profile = fit.result.uncertainty
    diagnostics = profile.diagnostics
    assert isinstance(diagnostics, ProfileDiagnostics)
    traces = []
    for trace in diagnostics.traces:
        t0 = next(r for r in fit.uncertainty.parameters if r.name == trace.name)
        assert isinstance(t0.sigma, Sigma)
        far = MAX_STEPS * t0.sigma.value / 2.0
        row = next(r for r in profile.parameters if r.name == trace.name)
        ends = (row.estimate - far, row.estimate, row.estimate + far)
        update = {"values": ends, "delta_chi2": (3.0, 0.0, 3.0)}
        traces.append(trace.model_copy(update=update))
    walked = profile.model_copy(
        update={"diagnostics": diagnostics.model_copy(update={"traces": tuple(traces)})}
    )
    kept = fit.result.model_copy(update={"uncertainty": (*before, walked)})
    monkeypatch.setattr(CoreEngine, "solve", _never)
    assert fit_profile_notes(fit.model_copy(update={"result": kept})).next_step is None


@pytest.mark.anyio
async def test_the_next_step_of_an_open_profile_stands_at_every_door(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    curve = _gauss(-1.0, 2.0, 0.605) + _gauss(1.5, 1.0, 1.3 * 0.605)
    noisy = curve + np.random.default_rng(3).normal(0.0, 5 * NOISE, AXIS.size)
    (source,) = _store(session, (noisy,))
    model, names = _pair(high=0.8), (WIDTH_A,)
    options = {
        "--project": str(session.project.root),
        "--source": source,
        "--model": model.model_dump_json(),
        "--profile": json.dumps(names),
    }
    assert run_cli(app, ["fit", "fit", *_flat(options), "--yes"]) == codes.OK
    told = [capsys.readouterr().out]
    fit = sf.fit(source=source, model=model, profile=names, project=session)
    bundle = mime_bundle(fit)
    assert bundle is not None
    told.append(" ".join(bundle.plain.split()))
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    assert run_cli(app, ["show", "result", "--project", str(session.project.root)]) == codes.OK
    told.append(capsys.readouterr().out)
    server = build_server(project=open_project(session.project.root, policy=PathPolicy.STRICT))
    async with Client(server) as client:
        step = {"source": source, "model": model.model_dump(mode="json"), "profile": names}
        answer = await client.call_tool("fit_fit", {"step": step})
    told.append("\n".join(b.text for b in answer.content[1:] if isinstance(b, TextContent)))
    for text in told:
        assert "the profile of a.sigma stays open because " in text
        assert "above its max of 0.8" in text
        assert "limit a.sigma instead" in text


def test_a_parameter_the_profile_could_not_trace_is_listed_with_its_reason() -> None:
    fit = _profiled(_pair(high=0.9))
    assert fit.result is not None
    *before, profile = fit.result.uncertainty
    assert isinstance(profile.diagnostics, ProfileDiagnostics)
    traces = tuple(t for t in profile.diagnostics.traces if t.name != HEIGHT_A)
    assert len(traces) == len(profile.diagnostics.traces) - 1
    rows = tuple(
        p.model_copy(update={"sigma": NoSigma(reason="at_bound")}) if p.name == HEIGHT_A else p
        for p in profile.parameters
    )
    diagnostics = profile.diagnostics.model_copy(update={"traces": traces})
    lost = profile.model_copy(update={"parameters": rows, "diagnostics": diagnostics})
    kept = fit.result.model_copy(update={"uncertainty": (*before, lost)})
    told = fit_profile_notes(fit.model_copy(update={"result": kept})).interval_lines
    assert any(HEIGHT_A in line and "no profile (at_bound)" in line for line in told)
