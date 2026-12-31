"""A signal prepared for seeding only cannot be fitted, through every door.

A step with the intent `seed_only` makes signals that `Fit` refuses, and so is everything
derived from them. The refusal is one function, `read_fit_input`, so the library, the notebook
(`sf.fit`), the CLI (``sf fit fit``) and the MCP tool ``fit_fit`` meet the same typed error, also
for an id that arrives as a plain string. The probe step is registered for the test only: no
shipped step has the intent `seed_only` yet.
"""

import json
from pathlib import Path
from typing import ClassVar, Literal, override

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel
from tests.prep_signals import raw
from tests.test_seed_step_door import X, spectrum, template

import spectrafit as sf
from spectrafit import steps
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting.fit_step import Fit, read_fit_input
from spectrafit.mcp import build_server
from spectrafit.prep.base import PrepPreview, prepared_signal, preview
from spectrafit.prep.smooth import GaussianKernel, Smooth
from spectrafit.project.hashing import ContentHash
from spectrafit.project.seed_only import SeedOnlyId, SeedOnlyInputError
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps import Door, FetchDocument, Intent, Step, Unit, intent_of_kind
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

HINT = "fit a signal prepared by steps whose intent is fit_input"


class _SeedProbe(Step):
    """Copy a signal unchanged and mark it for seeding only; registered by the fixture."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "seed_probe"
    summary: ClassVar[str] = "Copy a stored signal for seeding only."
    output_model: ClassVar[type[BaseModel]] = PrepPreview
    intent: ClassVar[Intent] = "seed_only"

    step: Literal["seed_probe"] = "seed_probe"
    source: ContentHash

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        return preview(
            self,
            self.source,
            fetch,
            lambda signal: prepared_signal(
                self, self.source, signal, signal.axis, signal.values, sigma=signal.sigma
            ),
        )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _registered_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(steps._REGISTRY, _SeedProbe.kind, _SeedProbe)  # noqa: SLF001  # test-only step


class Stored(BaseModel):
    """The ids a door test fits: a clean signal, a seed-only copy and a smoothed copy of that.

    Attributes:
        root (Path): The project folder.
        clean (ContentHash): A raw signal.
        seed_only (ContentHash): The probe's copy of ``clean``.
        derived (ContentHash): A fit-input step (smooth) applied to ``seed_only``.
    """

    root: Path
    clean: ContentHash
    seed_only: ContentHash
    derived: ContentHash


@pytest.fixture
def stored(tmp_path: Path) -> Stored:
    """Store a raw signal, its seed-only copy and a smoothed copy of that in a fresh project.

    Returns:
        Stored: The ids.
    """
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    session = sf.open_project(root)
    clean = session.store.put(raw(X, spectrum()))
    probe = _SeedProbe(source=clean).run(session.fetch)
    seed_only = session.store.put(probe.signal)
    smoothed = Smooth(source=seed_only, method=GaussianKernel(sigma_points=1.5)).run(session.fetch)
    derived = session.store.put(smoothed.signal)
    return Stored(root=root, clean=clean, seed_only=seed_only, derived=derived)


def _session(stored: Stored) -> ProjectSession:
    return sf.open_project(stored.root)


def test_the_intent_of_a_kind_is_its_steps_and_a_shipped_kind_is_fit_input() -> None:
    assert intent_of_kind("seed_probe") == "seed_only"
    assert intent_of_kind("smooth") == "fit_input"
    assert intent_of_kind("no_such_kind") == "fit_input"
    assert {step.intent for step in steps.registered_steps() if step.kind != "seed_probe"} == {
        "fit_input"
    }


def test_the_intent_is_no_part_of_the_operation_digest() -> None:
    assert "intent" not in _SeedProbe.model_fields
    assert "intent" not in Smooth.model_fields


def test_the_library_refuses_a_seed_only_input_and_one_derived_from_it(stored: Stored) -> None:
    session = _session(stored)
    for source in (stored.seed_only, stored.derived):
        with pytest.raises(SeedOnlyInputError) as caught:
            read_fit_input(Fit(source=source, model=template()), source, session.fetch)
        assert source in str(caught.value)
        assert "seed_probe" in str(caught.value)
        assert HINT in str(caught.value)
    clean = read_fit_input(Fit(source=stored.clean, model=template()), stored.clean, session.fetch)
    assert isinstance(clean, RawSignal)


def test_the_notebook_refuses_a_seed_only_input_and_fits_the_clean_one(stored: Stored) -> None:
    session = _session(stored)
    for source in (stored.seed_only, stored.derived):
        with pytest.raises(SeedOnlyInputError, match="seeding only"):
            sf.fit(source=source, model=template(), project=session)
    assert session.operations.entries() == ()
    assert sf.fit(source=stored.clean, model=template(), project=session).outcome.success


def test_the_cli_refuses_a_seed_only_input_and_writes_nothing(
    stored: Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    model = template().model_dump_json()
    for source in (stored.seed_only, stored.derived):
        argv = ("fit", "fit", "--project", str(stored.root), "--source", source, "--model", model)
        assert run_cli(app, [*argv, "--yes", "--json"]) == codes.DATA
        assert "seeding only" in capsys.readouterr().err
    assert _session(stored).operations.entries() == ()
    argv = ("fit", "fit", "--project", str(stored.root), "--source", stored.clean, "--model", model)
    assert run_cli(app, [*argv, "--yes", "--json"]) == codes.OK
    assert json.loads(capsys.readouterr().out)["outcome"]["success"]


async def test_the_mcp_tool_refuses_a_seed_only_input(stored: Stored) -> None:
    session = open_project(stored.root, policy=PathPolicy.STRICT)
    model = json.loads(template().model_dump_json())
    async with Client(build_server(project=session)) as client:
        for source in (stored.seed_only, stored.derived):
            with pytest.raises(ToolError, match="seeding only"):
                await client.call_tool("fit_fit", {"step": {"source": source, "model": model}})
        done = await client.call_tool("fit_fit", {"step": {"source": stored.clean, "model": model}})
    assert done.structured_content is not None


def test_a_seed_only_id_is_typed_apart_from_a_fit_input(stored: Stored) -> None:
    session = _session(stored)
    probe = _SeedProbe(source=stored.clean).run(session.fetch)
    marked = SeedOnlyId.of(probe.content_id, probe.signal)
    assert marked.content_id == stored.seed_only
    assert not isinstance(marked, str)
    plain = Smooth(source=stored.clean, method=GaussianKernel(sigma_points=1.5)).run(session.fetch)
    with pytest.raises(SeedOnlyInputError, match="smooth does not make a seed-only signal"):
        SeedOnlyId.of(plain.content_id, plain.signal)


def test_the_stored_signal_of_a_seed_only_step_is_an_ordinary_prepared_signal(
    stored: Stored,
) -> None:
    document = _session(stored).fetch(stored.seed_only)
    assert isinstance(document, PreparedSignal)
    assert document.operation.name == "seed_probe"
