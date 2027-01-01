"""Fresh-process replay: a fit is bit for bit the same at 1 and N threads.

A result is stored only if it replays bit-identically in a fresh process;
bit identity is asked for within one PlatformClass. spectrafit-core builds a global
Rayon pool at import and runs its point loops on it above a size threshold, so the thread
count could change a result. This module runs every case of `tests.replay.cases` three times,
each in its own process (`tests.replay.worker`):

1. ``RAYON_NUM_THREADS=1``;
2. ``RAYON_NUM_THREADS=N`` (N = the CPU count, at least 2);
3. ``RAYON_NUM_THREADS=N`` again;

each with its own ``PYTHONHASHSEED``, so an order that follows string hashing shows up as
well. All parts of the result (core's outcome, the stationarity block, the warnings, the
storable `ModelledResult` and its content hash) must be equal across the three runs, every
float compared as ``float.hex``.

The answers are also held to the committed ones of `tests.replay.digests`, which another runner
of the same platform class wrote, for all cases but the ``large`` ones (see there). No test here
claims bit identity across runners before two runners of one class have shown it. A runner of a
class without any answers skips that test and proves nothing. Two classes are never compared
here: macOS and Linux are different PlatformClasses.

The main gate replays `GATE_CASES` in fresh processes and fits the 99 cases with a committed answer
once in its own process (about 6 s); the full set of 105 cases is ``poe replay`` (marker
``replay``). With ``SPECTRAFIT_REPLAY_REPORT`` set, the full run writes every replay to that JSON
file.
"""

import json
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
from tests.replay.cases import (
    GATE_CASES,
    LARGE_POINTS,
    all_cases,
    build_request,
    case_by_name,
    parallel_paths,
)
from tests.replay.digests import (
    ReplayDigests,
    answer_of,
    load_digests,
    stable_cases,
    stored_answers,
    with_answers,
)
from tests.replay.worker import exact_text

from spectrafit.project import hashing
from spectrafit.project.platform import platform_class

ROOT = Path(__file__).resolve().parent.parent
N_THREADS = max(2, os.cpu_count() or 2)
#: (RAYON_NUM_THREADS, PYTHONHASHSEED) of the three replays of every case.
RUNS: tuple[tuple[int, int], ...] = ((1, 101), (N_THREADS, 202), (N_THREADS, 303))
#: The parts of a replay that must be equal bit for bit.
PARTS: tuple[str, ...] = (
    "outcome",
    "stationarity",
    "warnings",
    "uncertainty",
    "modelled",
    "content_hash",
    "answer",
)


class Replay(BaseModel):
    """What one fresh process reported for one case (see `tests.replay.worker.main`).

    Attributes:
        case (str): Case name.
        threads (int): ``RAYON_NUM_THREADS`` of the process.
        hash_seed (int): ``PYTHONHASHSEED`` of the process.
        outcome (str): Digest of core's outcome.
        stationarity (str): Digest of the stationarity block.
        warnings (str): Digest of the warnings.
        uncertainty (str): Digest of the T0 uncertainty result.
        modelled (str): Digest of the storable result.
        content_hash (str): Content hash of the storable result.
        answer (str): Digest of the answer (`tests.replay.digests.answer_digest`).
        core_success (bool): Core's verdict.
        stationary (bool): The check's verdict.
        seconds (float): Wall time of the fit.
        busy_threads (int): Threads besides the main one that used CPU (-1: not measured).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: str
    threads: int
    hash_seed: int
    outcome: str
    stationarity: str
    warnings: str
    uncertainty: str
    modelled: str
    content_hash: str
    answer: str
    core_success: bool
    stationary: bool
    seconds: float
    busy_threads: int


def replay(name: str, threads: int, hash_seed: int) -> Replay:
    """Fit one case in a fresh process.

    Args:
        name (str): Case name.
        threads (int): ``RAYON_NUM_THREADS``, set before spectrafit-core is imported.
        hash_seed (int): ``PYTHONHASHSEED``.

    Returns:
        Replay: The process's report.
    """
    env = os.environ | {"RAYON_NUM_THREADS": str(threads), "PYTHONHASHSEED": str(hash_seed)}
    completed = subprocess.run(  # noqa: S603 -- fixed argv: this interpreter and a module
        [sys.executable, "-m", "tests.replay.worker", name],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    reported = json.loads(completed.stdout.splitlines()[-1])
    return Replay.model_validate(reported | {"threads": threads, "hash_seed": hash_seed})


def differences(replays: Sequence[Replay]) -> list[str]:
    """Name every part of a case that differs between its replays.

    Args:
        replays (Sequence[Replay]): The replays of one case.

    Returns:
        list[str]: ``"<case>: <part>"`` per differing part; empty when all are equal.
    """
    first = replays[0]
    return [
        f"{first.case}: {part}"
        for part in PARTS
        if any(getattr(r, part) != getattr(first, part) for r in replays[1:])
    ]


def replay_all(names: Sequence[str], workers: int) -> dict[str, list[Replay]]:
    """Replay every case once per entry of `RUNS`.

    Args:
        names (Sequence[str]): Case names.
        workers (int): Processes run at the same time.

    Returns:
        dict[str, list[Replay]]: The replays of each case, in the order of `RUNS`.
    """
    jobs = [(name, threads, seed) for name in names for threads, seed in RUNS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(lambda job: replay(*job), jobs))
    by_case: dict[str, list[Replay]] = {name: [] for name in names}
    for result in done:
        by_case[result.case].append(result)
    return by_case


def _pool_ran(replays: Sequence[Replay]) -> bool:
    single, *pooled = replays
    return all(r.busy_threads > single.busy_threads for r in pooled)


# ---------------------------------------------------------------- the case set


def test_the_full_set_has_at_least_100_uniquely_named_cases() -> None:
    names = [case.name for case in all_cases()]
    assert len(names) >= 100
    assert len(set(names)) == len(names)
    assert set(GATE_CASES) <= set(names)


def test_the_set_covers_both_solvers_both_sigma_modes_and_all_four_kinds() -> None:
    cases = all_cases()
    assert {c.solver for c in cases} == {"trf", "lm"}
    assert {c.with_sigma for c in cases} == {True, False}
    kinds = {
        component.kind
        for name in ("mixed_trf_0", "mixed_trf_1")
        for component in build_request(case_by_name(name)).model.components
    }
    assert kinds == {"gaussian", "lorentzian", "linear", "constant"}


def test_an_unknown_case_name_is_refused() -> None:
    with pytest.raises(KeyError):
        case_by_name("no_such_case")


@pytest.mark.parametrize("threads", [2, N_THREADS], ids=["two", "all"])
def test_large_cases_cross_both_pool_thresholds_and_small_ones_neither(threads: int) -> None:
    large = build_request(case_by_name("large_trf_0"))
    assert len(large.data.x) == LARGE_POINTS
    assert parallel_paths(large, threads) == (True, True)
    assert parallel_paths(large, 1) == (False, False)
    assert parallel_paths(build_request(case_by_name("mixed_trf_0")), threads) == (False, False)


def test_a_case_is_rebuilt_identically_from_its_name() -> None:
    first = build_request(case_by_name("mixed_lm_3_nosigma"))
    assert first == build_request(case_by_name("mixed_lm_3_nosigma"))
    assert first.data.sigma is None
    assert first.settings.kind == "lm"


# ---------------------------------------------------------------- exact text


def test_exact_text_tells_floats_one_ulp_apart() -> None:
    one = 1.0
    assert exact_text(one) != exact_text(float(np.nextafter(one, 2.0)))
    assert exact_text(0.0) != exact_text(-0.0)
    assert exact_text((float("inf"), float("nan"))) == "[inf,nan]"


def test_exact_text_writes_models_containers_and_scalars() -> None:
    case = case_by_name("width_trf_0")
    text = exact_text(case)
    assert text.startswith("ReplayCase(name='width_trf_0',family='width',seed=0,")
    assert exact_text({"b": 1, "a": (True, None)}) == "{'a':[True,None],'b':1}"


def test_exact_text_refuses_an_unknown_type() -> None:
    with pytest.raises(TypeError, match="no exact text for complex"):
        exact_text(1j)


# ---------------------------------------------------------------- replays


@pytest.mark.parametrize("name", GATE_CASES)
def test_gate_case_replays_bit_identically_in_fresh_processes(name: str) -> None:
    replays = replay_all([name], workers=1)[name]
    assert [(r.threads, r.hash_seed) for r in replays] == list(RUNS)
    assert differences(replays) == []
    if name.startswith("large_") and replays[0].busy_threads >= 0:
        assert _pool_ran(replays), [r.busy_threads for r in replays]


def _stored_here() -> dict[str, str] | None:
    """Take the committed answers of this runner's platform class.

    Returns:
        dict[str, str] | None: Case name to digest; None when no runner of the class wrote any.
    """
    return stored_answers(load_digests(), platform_class(), hashing.NUMERICS_EPOCH)


def test_a_runner_reaches_the_committed_answers_of_its_platform_class() -> None:
    stored = _stored_here()
    if stored is None:
        pytest.skip(f"no runner of {platform_class()} wrote replay digests")
    assert {case.name: answer_of(case) for case in stable_cases()} == stored


def test_the_committed_answers_name_every_case_but_the_large_ones() -> None:
    names = {case.name for case in stable_cases()}
    assert len(names) == 99
    digests = load_digests()
    assert digests.classes != {}
    assert all(set(answers) == names for answers in digests.classes.values())


def test_stored_answers_are_those_of_the_class_and_the_epoch() -> None:
    here, other = platform_class(), "v2-darwin27-arm64-numpy2.5.4-accelerate+py3+cpu-x+core1"
    digests = with_answers(None, {"a": "1"}, other, 5)
    assert stored_answers(digests, here, 5) is None
    digests = with_answers(digests, {"a": "2"}, here, 5)
    assert stored_answers(digests, here, 5) == {"a": "2"}
    assert stored_answers(digests, other, 5) == {"a": "1"}
    with pytest.raises(ValueError, match="at numerics_epoch 5, not 6"):
        stored_answers(digests, here, 6)
    assert with_answers(digests, {"a": "3"}, here, 6) == ReplayDigests(
        numerics_epoch=6, classes={here: {"a": "3"}}
    )


@pytest.mark.replay
def test_every_case_replays_bit_identically_in_fresh_processes() -> None:
    names = [case.name for case in all_cases()]
    by_case = replay_all(names, workers=min(4, N_THREADS))
    report = os.environ.get("SPECTRAFIT_REPLAY_REPORT", "")
    if report != "":
        Path(report).write_text(
            ReplayReport(
                platform=f"{platform.system()} {platform.machine()}",
                python=platform.python_version(),
                spectrafit_core=version("spectrafit-core"),
                numpy=version("numpy"),
                n_threads=N_THREADS,
                replays=tuple(r for name in names for r in by_case[name]),
            ).model_dump_json(indent=1),
            encoding="utf-8",
        )
    assert [d for name in names for d in differences(by_case[name])] == []
    answers = {case.name: by_case[case.name][0].answer for case in stable_cases()}
    assert _stored_here() in (None, answers)
    large = [name for name in names if name.startswith("large_")]
    if by_case[large[0]][0].busy_threads >= 0:
        assert [name for name in large if not _pool_ran(by_case[name])] == []


class ReplayReport(BaseModel):
    """The full run's record (``SPECTRAFIT_REPLAY_REPORT``).

    Attributes:
        platform (str): System and machine: the PlatformClass the run speaks for.
        python (str): Python version.
        spectrafit_core (str): spectrafit-core version.
        numpy (str): NumPy version.
        n_threads (int): N of the pooled replays.
        replays (tuple[Replay, ...]): Every replay, three per case in the order of `RUNS`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    platform: str
    python: str
    spectrafit_core: str
    numpy: str
    n_threads: int
    replays: tuple[Replay, ...]
