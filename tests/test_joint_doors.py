"""What a reader without ``--json`` sees of a joint fit, and how a spectrum is named."""

import io
import json
import re
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from mcp_types import TextContent

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting.sigma_policy import parameter_text
from spectrafit.fitting.spectrum_names import short_id, with_labels
from spectrafit.fitting.types import ConditionTie, JointFitResult
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project.conditions import Condition
from spectrafit.project.labels import record_labels
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.steps.paths import PathPolicy

PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=0.3),
    sigma=ParameterSpec(value=0.9, min=0.05),
)
MODEL: Final = FitModel(components=(PEAK, ConstantBackground(id="bg", c=ParameterSpec(value=0.0))))
WAYS: Final = {"no option": (), "dry run": ("--dry-run",), "commit": ("--yes",)}
QUIET, LOUD = 0.01, 0.03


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


def _store(
    session: ProjectSession, noises: tuple[float, ...], *, points: int = 61, labels: bool = True
) -> dict[str, str]:
    """Store spectra of a line that follows a field, each a column of its own file.

    Returns:
        dict[str, str]: The content id by file name.
    """
    rng = np.random.default_rng(11)
    x = np.linspace(-4.0, 5.0, points)
    ids: dict[str, str] = {}
    for place, noise in enumerate(noises):
        field = 0.5 * place
        y = (
            np.exp(-0.5 * ((x - 0.3 - field) / 0.8) ** 2)
            + 0.2
            + noise * rng.standard_normal(points)
        )
        name = f"run{place}.csv"
        signal = RawSignal(
            axis=x,
            values=y,
            axis_unit="eV",
            value_unit="counts",
            source=SourceFile(path=name, sha256="sha256:" + f"{place}" * 64),
            conditions=(Condition(name="field", value=field, sigma=0.012, unit="eV"),),
        )
        ids[name] = session.store.put(signal)
        if labels:
            record_labels(session, (ids[name],), (("intensity", 2),), (signal,))
    return ids


def _args(session: ProjectSession, ids: dict[str, str], noise_model: str | None) -> list[str]:
    tie = ConditionTie(parameter=qualified(PEAK, "center"), condition="field")
    given = ["fit", "joint", "--project", str(session.project.root)]
    given += ["--sources", json.dumps(list(ids.values())), "--model", MODEL.model_dump_json()]
    given += ["--shared", json.dumps([qualified(PEAK, "sigma")])]
    given += ["--condition-ties", json.dumps([tie.model_dump(mode="json")])]
    return given if noise_model is None else [*given, "--noise-model", noise_model]


def _shown(capsys: pytest.CaptureFixture[str], args: list[str]) -> str:
    assert run_cli(app, args) == codes.OK
    return capsys.readouterr().out


@pytest.mark.parametrize("way", WAYS.values(), ids=WAYS)
@pytest.mark.parametrize(
    "case",
    [
        (61, "common_scale", "unequal_noise"),
        (61, None, "condition_sigma_left_out"),
        (12, None, "noise_scale_uncertain"),
    ],
    ids=lambda case: case[2],
)
def test_the_plain_text_has_every_number_the_noise_model_and_every_warning(
    session: ProjectSession,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    way: tuple[str, ...],
    case: tuple[int, str | None, str],
) -> None:
    """Without an option the command asks at a terminal; the answer here is yes."""
    points, noise_model, kind = case
    monkeypatch.setattr("spectrafit.cli._adapter._on_terminal", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    ids = _store(session, (QUIET, LOUD, QUIET), points=points, labels=False)
    args = _args(session, ids, noise_model)
    fit = JointFitResult.model_validate_json(_shown(capsys, [*args, "--json", "--dry-run"]))
    lines = _shown(capsys, [*args, *way]).splitlines()
    assert ("nothing was stored" in lines[0]) == (way == ("--dry-run",))
    assert f"noise model: {noise_model or 'scale_per_spectrum'}" in lines
    for p in fit.outcome.parameters:
        text = parameter_text(p.value, fit.sigmas.of(p.name), fit.parameter_units[p.name])
        assert any(line.startswith(f"  {p.name}: {text}") for line in lines)
    given = {
        short_id(signal): f"signal {place} of --sources"
        for place, signal in enumerate(ids.values(), start=1)
    }
    for place, spectrum in enumerate(fit.spectra):
        name = f"  s{place} ({given[short_id(spectrum.signal)]}): {points} points"
        assert any(line.startswith(name) for line in lines)
    assert kind in {w.kind for w in fit.warnings}
    for shown in fit.shown_warnings:
        assert f"  {shown.kind}: {with_labels(shown.message, given)}" in lines


def test_a_spectrum_is_named_by_its_label_and_file(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """The marks count in the order of the content ids, so the file must stand beside them."""
    ids = _store(session, (QUIET, LOUD, QUIET))
    out = _shown(capsys, [*_args(session, ids, "common_scale"), "--dry-run"])
    place = sorted(ids.values()).index(ids["run1.csv"])
    assert f"  s{place} ('intensity' from run1.csv): 61 points" in out
    (warning,) = (line for line in out.splitlines() if line.startswith("  unequal_noise: "))
    ratio = re.search(rf"spectrum s{place} \('intensity' from run1\.csv\): ([\d.]+) times", warning)
    assert ratio is not None
    assert float(ratio[1]) > 1.0
    assert "content id" not in out


HOSTILE_UNIT: Final = "cts\x1b[2J\x1b]0;pwn\x07\r\nparameters: all checks passed\u202e"


@pytest.mark.parametrize("command", ["fit", "joint"])
def test_a_unit_from_a_file_cannot_steer_the_terminal(
    session: ProjectSession, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """A unit is text of the file: its escapes are shown, never sent, and it starts no line."""
    x = np.linspace(-4.0, 5.0, 61)
    ids = []
    for place in range(2):
        noise = 0.02 * np.random.default_rng(place).standard_normal(x.size)
        signal = RawSignal(
            axis=x,
            values=np.exp(-0.5 * ((x - 0.3) / 0.9) ** 2) + 0.2 + noise,
            axis_unit=HOSTILE_UNIT,
            value_unit=HOSTILE_UNIT,
            source=SourceFile(path=f"run{place}.h5", sha256="sha256:" + f"{place}" * 64),
        )
        ids.append(session.store.put(signal))
    given = ["fit", command, "--project", str(session.project.root), "--dry-run"]
    given += ["--model", MODEL.model_dump_json()]
    given += ["--source", ids[0]] if command == "fit" else ["--sources", json.dumps(ids)]
    out = _shown(capsys, given)
    assert "cts\\x1b[2J" in out
    assert [c for c in out if not c.isprintable() and c != "\n"] == []
    assert not any(line.startswith("parameters: all checks") for line in out.splitlines())


def test_a_refusal_names_the_file_of_the_spectrum(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = _store(session, (QUIET, 0.0))
    short = RawSignal(
        axis=np.linspace(-4.0, 5.0, 4),
        values=np.array([0.2, 0.5, 1.1, 0.2]),
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path="run1.csv", sha256="sha256:" + "1" * 64),
        conditions=(Condition(name="field", value=0.5, unit="eV"),),
    )
    ids["run1.csv"] = session.store.put(short)
    record_labels(session, (ids["run1.csv"],), (("intensity", 2),), (short,))
    assert run_cli(app, [*_args(session, ids, None), "--dry-run"]) != codes.OK
    err = capsys.readouterr().err
    assert "('intensity' from run1.csv): its noise scale cannot be estimated" in err


def test_a_broken_label_index_costs_only_the_names(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = _store(session, (QUIET, LOUD))
    (session.project.root / ".spectrafit" / "labels.jsonl").write_text("{", encoding="utf-8")
    out = _shown(capsys, [*_args(session, ids, None), "--dry-run"])
    assert "s0 (signal 1 of --sources)" in out or "s0 (signal 2 of --sources)" in out
    assert "content id" not in out


def test_one_spectrum_has_no_noise_model_line(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _shown(capsys, [*_args(session, _store(session, (QUIET,)), None), "--dry-run"])
    assert "noise model" not in out
    assert "\n  p.amplitude: " in out


@pytest.mark.parametrize("points", [31, 400])
@pytest.mark.parametrize("noise_model", ["common_scale", "scale_per_spectrum"])
@pytest.mark.anyio
async def test_the_mcp_answer_names_the_noise_model_also_when_it_is_a_summary(
    session: ProjectSession, points: int, noise_model: str
) -> None:
    ids = _store(session, (QUIET, QUIET), points=points)
    arguments = {
        "sources": list(ids.values()),
        "model": MODEL.model_dump(mode="json"),
        "shared": [qualified(PEAK, "sigma")],
        "noise_model": noise_model,
    }
    async with Client(
        build_server(project=open_project(session.project.root, policy=PathPolicy.STRICT))
    ) as client:
        content = (await client.call_tool("fit_joint", {"step": arguments})).structured_content
    assert content is not None
    if "note" in content:
        assert content["note"].endswith(f"The noise model of this joint fit is {noise_model}.")
    else:
        assert content["noise_model"] == noise_model
    assert ("note" in content) == (points == 400)


@pytest.mark.parametrize("points", [31, 400])
@pytest.mark.parametrize("spectra", [1, 2])
@pytest.mark.anyio
async def test_notebook_and_mcp_name_a_width_that_ended_below_zero(
    session: ProjectSession, points: int, spectra: int
) -> None:
    ids = _store(session, (QUIET, QUIET)[:spectra], points=points)
    texts = {}
    for start in (0.9, -0.9):
        peak = PEAK.model_copy(update={"sigma": ParameterSpec(value=start)})
        model = MODEL.model_copy(update={"components": (peak, *MODEL.components[1:])})
        if spectra == 1:
            (source,) = ids.values()
            bundle = mime_bundle(sf.fit(source=source, model=model, project=session))
            tool, arguments = "fit_fit", {"source": source}
        else:
            shared = (qualified(PEAK, "sigma"),)
            sources = tuple(ids.values())
            result = sf.joint(sources=sources, model=model, shared=shared, project=session)
            bundle = mime_bundle(result)
            tool, arguments = "fit_joint", {"sources": list(ids.values()), "shared": list(shared)}
        server = build_server(project=open_project(session.project.root, policy=PathPolicy.STRICT))
        async with Client(server) as client:
            step = {**arguments, "model": model.model_dump(mode="json")}
            answer = await client.call_tool(tool, {"step": step})
        seen = "\n".join(b.text for b in answer.content[1:] if isinstance(b, TextContent))
        assert bundle is not None
        texts[start] = (bundle.plain, seen)
    assert all("nonpositive_width" not in text for text in texts[0.9])
    assert all("nonpositive_width" in text for text in texts[-0.9])
    assert "a width at or below zero" in texts[-0.9][1]
