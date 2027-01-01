"""A replaced input makes the runs after it stale, and one replay rebuilds them.

The project holds two files of one spectrum: the raw scan and a corrected one. The chain of the
tests is bin by two, mask a range, fit; each of the three is stored as a run. The oracles are
`numpy` and `scipy.optimize.curve_fit` on the same numbers, the log and the ledger read as plain
JSON, hand-written tables and, for random graphs, a search that follows every path.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from scipy.optimize import curve_fit

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import LogError
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.base import PrepInputError
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.prep.regrid import BinFactor, Regrid
from spectrafit.project import commit, hashing, ledger, operations, replay_step
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.commit_step import Candidate, CommitCandidate
from spectrafit.project.hashing import content_hash
from spectrafit.project.ledger import IsEntry, LedgerBusyError, LineOf
from spectrafit.project.operations import commit_step
from spectrafit.project.recipe import Lineage, LineageError, Recipe, Workspace, document_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import ReplayFailure, ReplayReport
from spectrafit.project.replay_step import Replay, ReplayPlan
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project
from spectrafit.project.staleness import (
    Origin,
    StaleAtBirth,
    StateOfRun,
    in_order,
    lineages,
    states_of,
    successors_in,
    superseded,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, PreparedSignal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps import Door, FetchDocument, Step
from spectrafit.steps.paths import ProjectPath

X: Final = np.linspace(0.0, 19.9, 200)
NOISE: Final = np.random.default_rng(11).normal(0.0, 0.02, X.size)
RAW: Final = 5.0 * np.exp(-0.5 * ((X - 10.0) / 1.5) ** 2) + 0.5 + NOISE
CORRECTED: Final = 4.0 * np.exp(-0.5 * ((X - 9.0) / 1.2) ** 2) + 0.8 + NOISE
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
BLOCKS: Final = BinFactor(factor=(2,))
MASKED: Final = (2.0, 4.0)
START: Final = (4.5, 9.6, 1.4, 0.0, 0.0)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p",
            amplitude=ParameterSpec(value=START[0]),
            center=ParameterSpec(value=START[1]),
            sigma=ParameterSpec(value=START[2], min=0.01),
        ),
        LinearBackground(
            id="b",
            slope=ParameterSpec(value=START[3]),
            intercept=ParameterSpec(value=START[4]),
        ),
    )
)
MISSING: Final = "sha256:" + "0" * 64


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _write(tmp_path, "raw", RAW)
    _write(tmp_path, "corrected", CORRECTED)
    init_project(tmp_path)
    return tmp_path


def _write(folder: Path, name: str, y: np.ndarray) -> None:
    lines = [f"energy,{name}", *(f"{a:.17g},{b:.17g}" for a, b in zip(X, y, strict=True))]
    (folder / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read(project: ProjectSession, name: str) -> str:
    path = ProjectPath.model_validate(f"{name}.csv")
    return sf.read(path=path, options=OPTIONS, project=project).content_ids[0]


def _binned(project: ProjectSession, source: str) -> str:
    return _made(
        project,
        lambda: sf.regrid(source=source, method="bin_mean", target=BLOCKS, project=project),
    )


def _masked(project: ProjectSession, source: str) -> str:
    cut = Ranges(ranges=(XRange(lo=MASKED[0], hi=MASKED[1]),))
    return _made(
        project, lambda: sf.mask(source=source, methods=(cut,), reason="glitch", project=project)
    )


def _made(project: ProjectSession, run: Callable[[], object]) -> str:
    run()
    (made,) = _lines(project)[-1].result_ids
    return made


def _fitted(project: ProjectSession, source: str, *, seed: str | None = None) -> str:
    made = sf.fit(source=source, model=MODEL, seeded_from=seed, project=project).result_id
    assert made is not None
    return made


def _chain(project: ProjectSession, raw: str, *, stored: bool = True) -> tuple[str, str, str]:
    """Bin, mask and fit a signal, and store each of the three as a run.

    Returns:
        tuple[str, str, str]: The content ids of the three runs.
    """
    binned = _binned(project, raw)
    masked = _masked(project, binned)
    runs = (binned, masked, _fitted(project, masked))
    for run in runs if stored else ():
        sf.commit(target=run, project=project)
    return runs


def _state(project: ProjectSession, run: str) -> tuple[str, tuple[str, ...]]:
    (found,) = sf.run_states(target=run, project=project).runs
    return found.state, found.because


class _Line(BaseModel):
    """One line of the operation log, as far as the tests read its JSON."""

    model_config = ConfigDict(extra="ignore")

    kind: str
    parameters_json: str
    result_ids: tuple[str, ...]
    run_id: str | None


class _Run(BaseModel):
    """One line of the run ledger, as far as the tests read its JSON."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    status: str
    content_id: str
    spec_key: str


def _json_lines(project: ProjectSession, name: str) -> list[str]:
    path = project.project.root / ".spectrafit" / name
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _lines(project: ProjectSession) -> list[_Line]:
    return [_Line.model_validate_json(line) for line in _json_lines(project, "operations.jsonl")]


def _runs(project: ProjectSession) -> list[_Run]:
    return [_Run.model_validate_json(line) for line in _json_lines(project, "runs.jsonl")]


def _files(project: ProjectSession) -> dict[str, str]:
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(project.project.root.rglob("*"))
        if path.is_file()
    }


def _expected(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin, mask and fit with numpy and scipy alone.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The binned values, the points kept and the
            fitted amplitude, centre, width, slope and intercept.
    """
    x, binned = X.reshape(-1, 2).mean(axis=1), y.reshape(-1, 2).mean(axis=1)
    kept = (x < MASKED[0]) | (x > MASKED[1])

    def line(at: np.ndarray, *p: float) -> np.ndarray:
        return p[0] * np.exp(-0.5 * ((at - p[1]) / p[2]) ** 2) + p[3] * at + p[4]

    fitted, _ = curve_fit(line, x[kept], binned[kept], p0=START, xtol=1e-12, ftol=1e-12)
    return binned, kept, fitted


def _check_chain(project: ProjectSession, runs: tuple[str, ...], raw: str, y: np.ndarray) -> None:
    """Compare three stored runs with numpy and scipy, and their parents with each other."""
    binned, masked, fit = (project.store.fetch(run, REGISTRY) for run in runs)
    assert isinstance(binned, PreparedSignal)
    assert isinstance(masked, PreparedSignal)
    assert isinstance(fit, ModelledResult)
    assert (binned.parents, masked.parents, fit.parents) == ((raw,), (runs[0],), (runs[1],))
    values, kept, parameters = _expected(y)
    np.testing.assert_allclose(np.asarray(binned.values), values, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(masked.values), values, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(masked.masked), np.flatnonzero(~kept))
    found = [p.value for p in fit.parameters]  # in the order of the model, as START is
    np.testing.assert_allclose(found, parameters, rtol=1e-4, atol=1e-5)


def test_a_run_seeded_from_a_changed_run_is_seed_drifted_and_not_stale(root: Path) -> None:
    project = sf.open_project(root)
    raw, other = _read(project, "raw"), _read(project, "corrected")
    seed = _fitted(project, raw)
    seeded = _fitted(project, other, seed=seed)
    unseeded = _fitted(project, _binned(project, other))
    for run in (seed, seeded, unseeded):
        sf.commit(target=run, project=project)
    assert [r.state for r in sf.run_states(project=project).runs] == ["current"] * 3

    better = _fitted(project, _masked(project, raw))
    sf.supersede(old=seed, new=better, project=project)

    changed = {r.content_id: r for r in sf.run_states(project=project).runs}
    assert list(changed) == [seed, seeded, unseeded]
    assert changed[seed].superseded_by == better
    assert changed[seeded].state == "seed-drifted"
    assert changed[seeded].because == (seed,)
    assert changed[unseeded].state == "current"
    with pytest.raises(LineageError, match="is seed-drifted, so there is nothing to rebuild"):
        sf.replay(target=seeded, project=project)


def test_a_stale_seed_drifts_the_seeded_run_while_the_run_made_from_it_goes_stale(
    root: Path,
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    binned = _binned(project, raw)
    seed = _fitted(project, binned)
    seeded = _fitted(project, _masked(project, corrected), seed=seed)
    sf.supersede(old=raw, new=corrected, project=project)
    assert _state(project, binned) == ("stale", (raw,))
    assert _state(project, seed) == ("stale", (raw,))
    assert _state(project, seeded) == ("seed-drifted", (seed,))


def test_one_replay_rebuilds_a_stale_chain_of_three_runs_in_dependency_order(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw)
    _check_chain(project, old, raw, RAW)
    aside = _fitted(project, old[1], seed=old[2])
    sf.supersede(old=raw, new=corrected, project=project)
    assert [r.state for r in sf.run_states(project=project).runs] == ["stale"] * 3
    log, ledger, kept = len(_lines(project)), len(_runs(project)), _files(project)
    fresh: list[str] = []
    real = commit.replay_fresh

    def counted(recipe: Recipe, store: ObjectStore) -> ReplayReport | ReplayFailure:
        fresh.append("replay")
        return real(recipe, store)

    monkeypatch.setattr(commit, "replay_fresh", counted)
    project = sf.open_project(root)  # as another process: it holds none of the runs
    plan = sf.replay(target=old[2], project=project)

    assert [(run.kind, run.old) for run in plan.batch] == list(
        zip(("regrid", "mask", "fit"), old, strict=True)
    )
    new = tuple(run.new for run in plan.batch)
    assert not set(new) & set(old)
    _check_chain(project, new, corrected, CORRECTED)
    assert fresh == ["replay"]
    (line,) = _lines(project)[log:]
    assert (line.kind, line.result_ids) == ("replay", new)
    assert json.loads(line.parameters_json) == {"target": old[2], "replaces": list(old)}
    entries = _runs(project)[ledger:]
    assert [(e.status, e.content_id) for e in entries] == [("stored", run) for run in new]
    assert entries[-1].run_id == line.run_id
    assert len({e.spec_key for e in entries}) == 3

    states = {run.content_id: run for run in sf.run_states(project=project).runs}
    assert [states[run].state for run in new] == ["current"] * 3
    assert [states[run].superseded_by for run in old] == list(new)
    after = _files(project)
    stored = [path for path in kept if "/store/" in path]
    assert {path: after[path] for path in stored} == {path: kept[path] for path in stored}
    assert _state(project, aside)[0] == "stale"  # downstream, so not part of this closure


def test_a_replay_rebuilds_only_what_is_stale_and_keeps_the_seed(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw, stored=False)
    second = _fitted(project, old[1], seed=old[2])
    better = _binned(project, corrected)
    sf.supersede(old=old[0], new=better, project=project)
    plan = sf.replay(target=second, project=project)
    assert [(run.kind, run.old) for run in plan.batch] == [("mask", old[1]), ("fit", second)]
    rebuilt = project.store.fetch(plan.batch[0].new, REGISTRY)
    assert isinstance(rebuilt, PreparedSignal)
    assert rebuilt.parents == (better,)
    assert [e.content_id for e in _runs(project)] == [plan.batch[1].new]
    assert _state(project, plan.batch[1].new) == ("seed-drifted", (old[2],))


def test_a_run_whose_input_is_already_stale_is_refused_and_nothing_is_written(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    binned, masked, fit = _chain(project, raw, stored=False)
    sf.supersede(old=raw, new=corrected, project=project)
    before = _files(project)
    cut = Ranges(ranges=(XRange(lo=0.0, hi=1.0),))
    attempts: tuple[Callable[[], object], ...] = (
        lambda: sf.fit(source=masked, model=MODEL, project=project),
        lambda: sf.fit(source=binned, model=MODEL, project=sf.open_project(root)),
        lambda: sf.fit(source=raw, model=MODEL, project=project),
        lambda: sf.mask(source=binned, methods=(cut,), reason="x", project=project),
        lambda: sf.commit(target=fit, project=project),
        lambda: commit_step(
            Fit(source=masked, model=MODEL),
            approval=DryRun(),
            project=project,
            gate=ApprovalGate(agent_commits=True),
            door="mcp",
        ),
    )
    for attempt in attempts:
        with pytest.raises(StaleAtBirth, match="stale"):
            attempt()
    assert _files(project) == before


def test_a_fit_seeded_from_a_stale_run_is_made_and_marked(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    seed = _fitted(project, raw)
    sf.supersede(old=raw, new=corrected, project=project)
    sf.supersede(old=seed, new=_fitted(project, corrected), project=project)
    seeded = _fitted(project, corrected, seed=seed)
    sf.commit(target=seeded, project=project)
    assert _state(project, seeded) == ("seed-drifted", (seed,))
    exported = sf.recipe_export(target=seeded, project=project).text
    assert seed in exported


def test_an_input_superseded_while_the_fit_runs_is_refused_at_the_append(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    real = operations.run_step

    def racing[O: BaseModel](
        step: Step, output: type[O], fetch: FetchDocument | None, *, door: Door = "library"
    ) -> O:
        made = real(step, output, fetch, door=door)
        if isinstance(step, Fit):
            sf.supersede(old=raw, new=corrected, project=sf.open_project(root))
        return made

    monkeypatch.setattr(operations, "run_step", racing)
    with pytest.raises(StaleAtBirth):
        _fitted(project, raw)
    assert [line.kind for line in _lines(project)] == ["read", "read", "supersede"]


def test_an_input_superseded_again_while_the_replay_runs_stores_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    fit = _fitted(project, raw)
    sf.supersede(old=raw, new=corrected, project=project)
    real = replay_step.plan_commit

    def racing(candidate: Candidate) -> CommitCandidate:
        sf.supersede(old=corrected, new=raw, project=sf.open_project(root))
        return real(candidate)

    monkeypatch.setattr(replay_step, "plan_commit", racing)
    with pytest.raises(LineageError, match="superseded while the replay ran"):
        sf.replay(target=fit, project=project)
    assert _runs(project) == []
    assert _lines(project)[-1].kind == "supersede"


def test_a_supersession_taken_back_makes_the_old_runs_current_again(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw)
    sf.supersede(old=raw, new=corrected, project=project)
    first = sf.replay(target=old[2], project=project)
    new = tuple(run.new for run in first.batch)
    sf.supersede(old=corrected, new=raw, project=project)
    assert [_state(project, run)[0] for run in new] == ["stale"] * 3
    again = sf.replay(target=old[2], project=project)
    assert [(run.old, run.new) for run in again.batch] == list(zip(new, old, strict=True))
    assert [_state(project, run) for run in old] == [("current", ())] * 3


def test_supersede_refuses_what_cannot_take_the_place(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    binned = _binned(project, raw)
    fit = _fitted(project, binned)
    with pytest.raises(StaleAtBirth, match="would be stale itself"):
        sf.supersede(old=raw, new=binned, project=project)
    with pytest.raises(LineageError, match="is a modelled_result"):
        sf.supersede(old=corrected, new=fit, project=project)
    with pytest.raises(LineageError, match="neither stored nor made by a recorded step"):
        sf.supersede(old=raw, new=MISSING, project=project)
    with pytest.raises(LineageError, match="neither stored nor made by a recorded step"):
        _fitted(project, raw, seed=MISSING)
    with pytest.raises(LineageError, match="is current, so there is nothing to rebuild"):
        sf.replay(target=fit, project=project)
    assert [line.kind for line in _lines(project)] == ["read", "read", "regrid", "fit"]
    sf.supersede(old=raw, new=corrected, project=project)
    with pytest.raises(StaleAtBirth, match="would be stale itself"):
        sf.supersede(old=corrected, new=binned, project=project)
    with pytest.raises(LineageError, match="not the ones this replay names"):
        sf.replay(target=fit, replaces=(fit,), project=project)


def test_the_rebuilt_signals_are_revisions_of_the_corrected_dataset(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw, stored=False)
    sf.supersede(old=raw, new=corrected, project=project)
    new = [run.new for run in sf.replay(target=old[2], project=project).batch]
    listed = sf.dataset_revisions(source=corrected, project=project)
    assert {r.content_id for r in listed.revisions} == {corrected, *new[:2]}


def test_the_three_commands_work_at_the_command_line(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    fit = _fitted(project, raw)

    def run(*words: str) -> tuple[int, str]:
        code = run_cli(app, ["project", *words, "--project", str(root), "--json"])
        return code, capsys.readouterr().out

    assert run("supersede", "--old", raw, "--new", corrected, "--yes")[0] == codes.OK
    shown = json.loads(run("run-states", "--target", json.dumps(fit))[1])
    assert shown["runs"][0]["state"] == "stale"
    assert run("commit", "--target", fit, "--yes")[0] == codes.DATA
    code, out = run("replay", "--target", fit, "--dry-run")
    assert code == codes.OK
    assert json.loads(out)["status"] == "dry_run"
    assert run("replay", "--target", fit, "--yes")[0] == codes.OK
    assert _lines(project)[-1].kind == "replay"


def test_a_fit_without_a_seed_is_recorded_as_before() -> None:
    unseeded = Fit(source=MISSING, model=MODEL)
    assert set(unseeded.model_dump()) == {"source", "model", "settings"}
    assert Fit(source=MISSING, model=MODEL, seeded_from=MISSING).model_dump()["seeded_from"]


# in-state of: the input, the seed -> the state of the run
STATE_TABLE: Final = [
    ("current", "current", "current"),
    ("current", "drifted", "seed-drifted"),
    ("current", "stale", "seed-drifted"),
    ("current", "replaced", "seed-drifted"),
    ("drifted", "current", "seed-drifted"),
    ("drifted", "stale", "seed-drifted"),
    ("stale", "current", "stale"),
    ("stale", "stale", "stale"),
    ("replaced", "current", "stale"),
    ("replaced", "replaced", "stale"),
    ("replaced", "drifted", "stale"),
]
"""The rows left out, drifted/drifted, drifted/replaced and stale/drifted or /replaced, differ from
a row above only in a seed that a stronger or an equal cause already decides."""


def _ids(number: int) -> str:
    return f"sha256:{number:064x}"


@pytest.mark.parametrize(("given_input", "given_seed", "expected"), STATE_TABLE)
def test_the_state_follows_the_table(given_input: str, given_seed: str, expected: str) -> None:
    gone, new = _ids(1), _ids(2)
    origins = {gone: Origin(), new: Origin()}
    successors = {gone: new}

    def upstream(state: str, number: int) -> str:
        content_id = _ids(number)
        origins[content_id] = {
            "current": Origin(),
            "replaced": Origin(),
            "stale": Origin(parents=(gone,)),
            "drifted": Origin(seed=gone),
        }[state]
        if state == "replaced":
            successors[content_id] = new
        return content_id

    run = _ids(9)
    origins[run] = Origin(parents=(upstream(given_input, 3),), seed=upstream(given_seed, 4))
    found = states_of(origins, successors)[run]
    assert found.state == expected
    assert bool(found.because) == (expected != "current")


@st.composite
def _graphs(draw: st.DrawFn) -> tuple[dict[str, Origin], dict[str, str]]:
    size = draw(st.integers(1, 9))
    origins: dict[str, Origin] = {}
    for node in range(size):
        earlier = st.sampled_from([_ids(i) for i in range(node)]) if node else st.nothing()
        parents = draw(st.lists(earlier, max_size=3, unique=True)) if node else []
        seed = draw(st.none() | earlier) if node else None
        epoch = draw(st.none() | st.sampled_from(hashing.known_epochs())) if parents else None
        origins[_ids(node)] = Origin(parents=tuple(parents), seed=seed, epoch=epoch)
    gone = draw(st.sets(st.sampled_from(sorted(origins))))
    return origins, {node: _ids(99) for node in gone}


@given(_graphs())
def test_the_states_of_any_graph_match_a_search_along_every_path(
    graph: tuple[dict[str, Origin], dict[str, str]],
) -> None:
    origins, successors = graph

    def reached(node: str, *, seeds: bool) -> set[str]:
        origin = origins[node]
        found: set[str] = set()
        for step in (*origin.parents, *(origin.seeds() if seeds else ())):
            found |= {step} | reached(step, seeds=seeds)
        return found

    now = hashing.NUMERICS_EPOCH
    for node, state in states_of(origins, successors).items():
        hard = reached(node, seeds=False) & set(successors)
        soft = reached(node, seeds=True) & set(successors)
        rests_on = {node} | reached(node, seeds=False)
        older = {i for i in rests_on if (origins[i].epoch or now) < now}
        expected = "numerics-behind" if older else "seed-drifted" if soft else "current"
        assert state.state == ("stale" if hard else expected)
        if hard or older:
            assert set(state.because) == (hard or older)
    order = in_order({i: o.parents for i, o in origins.items()})
    assert all(order.index(p) < order.index(i) for i, o in origins.items() for p in o.parents)


@given(st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)).filter(lambda p: p[0] != p[1])))
def test_following_the_successors_always_ends_at_the_newest_document(
    swaps: list[tuple[int, int]],
) -> None:
    after: dict[str, str] = {}
    for old, new in swaps:
        after = superseded(after, _ids(old), _ids(new))
        for start in map(_ids, range(6)):
            seen = [start]
            while seen[-1] in after:
                seen.append(after[seen[-1]])
                assert len(seen) <= 6
        assert _ids(new) not in after
        assert after[_ids(old)] == _ids(new)


def test_a_result_of_an_older_epoch_is_numerics_behind_and_stays_valid(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw)
    kept = {path: digest for path, digest in _files(project).items() if "/store/" in path}
    assert [r.state for r in sf.run_states(project=project).runs] == ["current"] * 3

    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    project = sf.open_project(root)  # as a later version: it holds none of the runs
    assert [(r.state, r.because) for r in sf.run_states(project=project).runs] == [
        ("numerics-behind", old[:made]) for made in (1, 2, 3)
    ]
    assert _state(project, raw) == ("current", ())
    assert all(isinstance(project.fetch(run), PreparedSignal | ModelledResult) for run in old)
    after = _files(project)
    assert {path: after[path] for path in kept} == kept

    fresh = _masked(project, _binned(project, raw))
    assert _state(project, fresh) == ("current", ())
    assert _state(project, _masked(project, old[0])) == ("numerics-behind", (old[0],))
    sf.supersede(old=raw, new=corrected, project=project)
    assert _state(project, old[2]) == ("stale", (raw,))


def test_the_kept_step_tells_epoch_and_seed_of_a_result_no_line_recorded(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw = _read(project, "raw")
    seed = _fitted(project, raw)
    step = Fit(source=raw, model=MODEL, seeded_from=seed)
    made = document_of(step.run(project.fetch))
    project.store.put(made)
    assert project.workspace.plans is not None
    project.workspace.plans.put(step)
    run = content_hash(made)
    assert run != seed
    assert _state(project, run) == ("current", ())
    monkeypatch.setattr(hashing, "NUMERICS_EPOCH", hashing.NUMERICS_EPOCH + 1)
    assert _state(sf.open_project(root), run) == ("numerics-behind", (run,))


def test_a_line_of_no_known_epoch_is_not_called_behind(root: Path) -> None:
    project = sf.open_project(root)
    raw = _read(project, "raw")
    _binned(project, raw)
    line = project.operations.entries()[-1]
    foreign = line.model_copy(update={"plan_hash": MISSING})
    (made,) = line.result_ids
    assert lineages(project, (made,), (line,)).origins[made].epoch == hashing.NUMERICS_EPOCH
    assert lineages(project, (made,), (foreign,)).origins[made].epoch is None


def test_a_damaged_log_is_refused(root: Path) -> None:
    with pytest.raises(LogError, match="made from each other"):
        in_order({"a": ["b"], "b": ["a"]})
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    fit = _fitted(project, raw)
    sf.supersede(old=raw, new=corrected, project=project)
    sf.replay(target=fit, project=project)
    *_, replaced, replayed = project.operations.entries()
    for line in (
        replaced.model_copy(update={"parameters_json": "{}"}),
        replayed.model_copy(update={"parameters_json": "[]"}),
        replayed.model_copy(update={"result_ids": ()}),
    ):
        with pytest.raises(LogError, match=f"holds no valid {line.kind}"):
            successors_in((line,))


def test_the_steps_that_make_no_run_are_not_checked(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    sf.supersede(old=raw, new=corrected, project=project)
    assert sf.new_collection(name="old", members=(raw,), project=project).members == (raw,)
    shown = sf.run_states(target=raw, project=project).runs
    assert shown == (StateOfRun(content_id=raw, state="current", superseded_by=corrected),)


def test_a_document_of_unknown_origin_has_no_state_but_does_not_stop_the_work(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    binned = project.workspace.run(Regrid(source=corrected, method="bin_mean", target=BLOCKS))[1]
    signal = document_of(binned)
    assert isinstance(signal, PreparedSignal)
    lost = project.store.put(signal.model_copy(update={"parents": (MISSING,)}))
    sf.supersede(old=raw, new=corrected, project=project)
    with pytest.raises(LineageError, match=f"{MISSING} is neither stored nor made"):
        sf.run_states(target=lost, project=project)
    assert _masked(project, lost)


def test_a_result_superseded_while_its_commit_replays_is_not_stored(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    fit = _fitted(project, raw)
    real = commit.replay_fresh

    def racing(recipe: Recipe, store: ObjectStore) -> ReplayReport | ReplayFailure:
        sf.supersede(old=raw, new=corrected, project=sf.open_project(root))
        return real(recipe, store)

    monkeypatch.setattr(commit, "replay_fresh", racing)
    with pytest.raises(StaleAtBirth):
        sf.commit(target=fit, project=project)
    assert _runs(project) == []
    assert not project.store.contains(fit)


def test_two_inputs_superseded_by_one_document_are_refused_when_they_must_differ(
    root: Path,
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    binned, other = _binned(project, raw), _binned(project, corrected)
    merged = _made(
        project,
        lambda: sf.merge(sources=(raw, corrected), weighting="equal", project=project),
    )
    sf.supersede(old=raw, new=corrected, project=project)
    with pytest.raises(PrepInputError, match="names the same source more than once"):
        sf.replay(target=merged, project=project)
    assert sf.replay(target=binned, project=project).batch[0].new == other


def test_a_replacement_made_and_taken_back_while_the_replay_runs_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(root, "third", CORRECTED + 0.5)
    project = sf.open_project(root)
    raw, corrected, third = (_read(project, name) for name in ("raw", "corrected", "third"))
    fit = _fitted(project, raw)
    for old in (raw, third):
        sf.supersede(old=old, new=corrected, project=project)
    before = successors_in(project.operations.entries())
    real = Replay.run
    used: list[str] = []

    def racing(
        step: Replay, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReplayPlan:
        sf.supersede(old=corrected, new=third, project=sf.open_project(root))
        plan = real(step, fetch, door=door)
        used.extend(plan.commit.documents)
        sf.supersede(old=third, new=corrected, project=sf.open_project(root))
        return plan

    monkeypatch.setattr(Replay, "run", racing)
    with pytest.raises(LineageError, match="superseded while the replay ran"):
        sf.replay(target=fit, project=project)
    assert third in used
    assert successors_in(project.operations.entries()) == before
    assert _runs(project) == []


def test_a_replay_keeps_the_replacement_of_a_run_it_would_make_again(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old, same = _binned(project, raw), _binned(project, corrected)
    fit, better = _fitted(project, old), _masked(project, corrected)
    sf.supersede(old=same, new=better, project=project)
    sf.supersede(old=raw, new=corrected, project=project)
    with pytest.raises(LineageError, match=f"which {better} superseded.*supersede {old} by"):
        sf.replay(target=fit, project=project)
    sf.supersede(old=old, new=better, project=project)
    (rebuilt,) = sf.replay(target=fit, project=project).batch
    document = project.store.fetch(rebuilt.new, REGISTRY)
    assert isinstance(document, ModelledResult)
    assert document.parents == (better,)
    assert _state(project, same)[0] == "current"


def test_two_runs_that_become_one_are_rebuilt_once(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(root, "third", CORRECTED + 0.5)
    project = sf.open_project(root)
    raw, corrected, third = (_read(project, name) for name in ("raw", "corrected", "third"))
    first, second = _binned(project, raw), _binned(project, corrected)
    masked = _masked(project, second)
    joined = _made(
        project,
        lambda: sf.combine(
            source=first, other=masked, operation="sum", ratio_floor=0.1, project=project
        ),
    )
    for old in (raw, corrected):
        sf.supersede(old=old, new=third, project=project)
    ran: list[str] = []
    real = replay_step.run_step

    def counted[O: BaseModel](
        step: Step, output: type[O], fetch: FetchDocument | None, *, door: Door = "library"
    ) -> O:
        ran.append(step.kind)
        return real(step, output, fetch, door=door)

    monkeypatch.setattr(replay_step, "run_step", counted)
    batch = sf.replay(target=joined, project=project).batch
    assert sorted(ran) == ["combine", "mask", "regrid"]
    new = {run.old: run.new for run in batch}
    assert set(new) == {first, second, masked, joined}
    assert new[first] == new[second]
    assert all(_state(project, run) == ("current", ()) for run in new.values())


def test_the_commit_of_a_preview_seeded_from_an_unknown_run_is_refused(root: Path) -> None:
    project = sf.open_project(root)
    step = Fit(source=_read(project, "raw"), model=MODEL, seeded_from=MISSING)
    made = operations.run_view_step(step, FitResult, project=project, door="mcp")
    assert made.result_id is not None
    with pytest.raises(LineageError, match=f"{MISSING} is neither stored nor made"):
        sf.commit(target=made.result_id, project=project)
    assert sf.run_states(project=project).runs == ()


def test_a_replaced_document_is_put_back_in_use_by_naming_it_twice(root: Path) -> None:
    project = sf.open_project(root)
    raw = _read(project, "raw")
    masked = _masked(project, raw)
    fit = _fitted(project, masked)
    with pytest.raises(LineageError, match="nothing took the place of"):
        sf.supersede(old=masked, new=masked, project=project)
    sf.supersede(old=masked, new=raw, project=project)
    assert _state(project, fit) == ("stale", (masked,))
    with pytest.raises(StaleAtBirth, match="one document twice"):
        sf.supersede(old=raw, new=masked, project=project)
    sf.supersede(old=masked, new=masked, project=sf.open_project(root))
    assert _state(project, fit) == ("current", ())


def test_a_batch_whose_ledger_write_fails_records_no_run_at_all(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw)
    sf.supersede(old=raw, new=corrected, project=project)
    runs, lines = _runs(project), _lines(project)

    def busy(*_args: object) -> bytes:
        problem = "the run ledger is busy"
        raise LedgerBusyError(problem, "try again")

    with monkeypatch.context() as patched:
        patched.setattr(ledger, "append_locked", busy)
        with pytest.raises(LedgerBusyError):
            sf.replay(target=old[2], project=project)
    assert (_runs(project), _lines(project)) == (runs, lines)

    real = ledger.append_locked
    writes: list[str] = []

    def once(descriptor: int, path: Path, kind: str, line_of: LineOf, is_entry: IsEntry) -> bytes:
        writes.append(kind)
        return real(descriptor, path, kind, line_of, is_entry)

    monkeypatch.setattr(ledger, "append_locked", once)
    sf.replay(target=old[2], project=project)
    assert writes == ["run ledger"]
    assert len(_runs(project)) == len(runs) + 3


def test_a_commit_overtaken_between_the_store_and_the_log_says_so(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    fit = _fitted(project, raw)
    real = commit._store_path  # noqa: SLF001  # the moment right before the run entry

    def racing(lineage: Lineage, workspace: Workspace, targets: commit._Targets) -> None:
        real(lineage, workspace, targets)
        sf.supersede(old=raw, new=corrected, project=sf.open_project(root))

    monkeypatch.setattr(commit, "_store_path", racing)
    with pytest.raises(StaleAtBirth, match="its Operation was not recorded") as refused:
        sf.commit(target=fit, project=project)
    (run,) = _runs(project)
    assert run.run_id in str(refused.value)
    assert _state(project, fit) == ("stale", (raw,))


def test_the_dataset_lists_rebuilt_signals_in_log_order_and_names_a_lost_one(root: Path) -> None:
    project = sf.open_project(root)
    raw, corrected = _read(project, "raw"), _read(project, "corrected")
    old = _chain(project, raw, stored=False)
    early = _masked(project, corrected)
    sf.supersede(old=raw, new=corrected, project=project)
    new = [run.new for run in sf.replay(target=old[2], project=project).batch]
    late = _binned(project, early)
    listed = sf.dataset_revisions(source=corrected, project=project)
    assert [r.content_id for r in listed.revisions] == [corrected, early, *new[:2], late]
    assert listed.unread_lines == ()
    digest = new[1].removeprefix("sha256:")
    next(project.store.root.rglob(f"{digest}.json")).unlink()
    damaged = sf.dataset_revisions(source=corrected, project=sf.open_project(root))
    replayed = [n for n, line in enumerate(_lines(project), start=1) if line.kind == "replay"]
    assert new[1] not in {r.content_id for r in damaged.revisions}
    assert list(damaged.unread_lines) == replayed
