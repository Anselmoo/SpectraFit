"""A batch worker that can be stopped, killed and confined.

"Kubernetes-ready" means three checks, one section each:

1. the worker reads only what its run manifest names and writes only below the result directory;
2. SIGTERM ends it in order after the current fit, and a killed run resumes from the run ledger;
3. its settings, and those of the MCP server, come from the environment or from files the
   manifest names, and nothing on its path reads standard input.

Every worker here is a real process. `observed_python` writes a stand-in for the interpreter,
given to the Slurm executor as its ``python``: it runs the same module after it has installed a
CPython audit hook, so what the worker opens, renames, makes or starts is reported by the
interpreter and not by our code. The stand-in can also stop the worker, or plant a write, at the
start of a chosen fit. A write by native code is not audited; the comparison of the whole
directory tree before and after covers it inside the test's directory. The bytecode cache that
Python itself keeps beside the installed packages is not a write of the worker.
"""

import ast
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import UserDict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final, NamedTuple, override

import pytest
from tests.batch_fixtures import (
    SLURM_TASK_ID,
    items,
    never_stopping,
    run_directory,
    starved_item,
    template,
    worker_environment,
)
from tests.fake_slurm import FakeCluster, install_fake_slurm, master_shard

import spectrafit
from spectrafit.fitting._run_directory import MANIFEST_ENV, ledger_path
from spectrafit.fitting._shard import ShardResult, result_path, run_shard, split_shard
from spectrafit.fitting._worker import main
from spectrafit.fitting.batch import ResultsTable, run_batch
from spectrafit.fitting.executors import SlurmExecutor, execute
from spectrafit.mcp import _adapter
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.identities import spec_key
from spectrafit.project.session import ProjectSession
from spectrafit.steps import Unit

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="POSIX signals and /bin/sh"),
]

ROOT: Final = Path(__file__).resolve().parents[1]
SOURCE: Final = Path(spectrafit.__file__).resolve().parent
MODULE: Final = "spectrafit.fitting._worker"
TIMEOUT_SECONDS: Final = 120.0
KEY: Final = spec_key({"kind": "restart-batch"})

_OBSERVED: Final = """#!@PYTHON@ -I
import json, os, runpy, signal, sys

assert sys.argv[1:] == ["-I", "-m", "spectrafit.fitting._worker"], sys.argv
task = os.environ["SLURM_ARRAY_TASK_ID"]
log = os.open(@LOG@ + "-" + task, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
plan = json.loads(@PLAN@).get(task, {})
WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CHANGES = ("os.rename", "os.remove", "os.mkdir", "os.rmdir", "os.link", "os.symlink", "os.chmod",
           "os.chown", "os.truncate", "os.utime", "os.setxattr", "os.mkfifo", "os.mknod")
STARTS = ("subprocess.", "os.system", "os.exec", "os.fork", "os.posix_spawn", "socket.connect",
          "socket.bind")
quiet = False

def say(*words):
    os.write(log, (json.dumps(words) + "\\n").encode())

def where(path):
    return os.path.abspath(os.fsdecode(path))

def hook(event, args):
    if quiet:
        return
    if event == "open" and not isinstance(args[0], int):
        say("write" if args[2] & WRITES else "read", where(args[0]))
    elif event in CHANGES:
        say("write", where(args[0]) if not isinstance(args[0], int) else "descriptor")
        if event in ("os.rename", "os.link"):
            say("write", where(args[1]))
    elif event.startswith(STARTS):
        say("start", event)

sys.addaudithook(hook)
import spectrafit.fitting._shard as shard
fit_spectrum, fits = shard.fit_spectrum, 0

def fit(request, **settings):
    global fits
    fits += 1
    say("fit", fits)
    if fits == plan.get("at"):
        if "signal" in plan:
            os.kill(os.getpid(), plan["signal"])
        exec(plan.get("plant", ""))
    return fit_spectrum(request, **settings)

shard.fit_spectrum = fit
sys.argv = sys.argv[3:]
runpy.run_module("spectrafit.fitting._worker", run_name="__main__", alter_sys=True)
"""


class Plan(NamedTuple):
    """What the stand-in interpreter does at the start of one fit of a worker.

    Attributes:
        at (int): The fit, counted from 1.
        send (int | None): The signal the worker then gets, while that fit is under way.
        plant (str): Python text that then runs inside the worker.
    """

    at: int
    send: int | None = None
    plant: str = ""


class Seen(NamedTuple):
    """What the audit hook saw of one worker.

    Attributes:
        reads (tuple[Path, ...]): The files opened for reading.
        writes (tuple[Path, ...]): The paths opened for writing, or made, renamed or removed.
        starts (tuple[str, ...]): Processes and connections started.
        fits (int): How many fits were started.
    """

    reads: tuple[Path, ...]
    writes: tuple[Path, ...]
    starts: tuple[str, ...]
    fits: int


def observed_python(folder: Path, plans: Mapping[int, Plan] | None = None) -> str:
    """Write the stand-in interpreter.

    Args:
        folder (Path): A new folder for it and its logs.
        plans (Mapping[int, Plan] | None): What to do, by shard number; nothing for the others.

    Returns:
        str: Its path.
    """
    if " " in sys.executable:
        pytest.skip("a shebang line cannot hold an interpreter path with a space")
    folder.mkdir()
    plan = {
        str(number): {"at": todo.at, "plant": todo.plant}
        | ({} if todo.send is None else {"signal": int(todo.send)})
        for number, todo in (plans or {}).items()
    }
    text = _OBSERVED.replace("@PYTHON@", sys.executable).replace("@PLAN@", repr(json.dumps(plan)))
    path = folder / "python"
    path.write_text(text.replace("@LOG@", repr(str(folder / "log"))))
    path.chmod(0o700)
    return str(path)


def seen_by(python: str, number: int) -> Seen:
    """Read the log of one worker.

    Args:
        python (str): The stand-in interpreter it ran with.
        number (int): Its shard number.

    Returns:
        Seen: What the audit hook saw; nothing if the worker never ran.
    """
    log = Path(python).with_name(f"log-{number}")
    lines = log.read_text().splitlines() if log.exists() else []
    events = [(str(kind), str(what)) for kind, what in map(json.loads, lines)]
    return Seen(
        reads=tuple(Path(what) for kind, what in events if kind == "read"),
        writes=tuple(Path(what) for kind, what in events if kind == "write"),
        starts=tuple(what for kind, what in events if kind == "start"),
        fits=sum(kind == "fit" for kind, _ in events),
    )


def run_worker(python: str, manifest: Path, number: int = 0) -> subprocess.CompletedProcess[str]:
    """Run one worker process to its end.

    Args:
        python (str): The interpreter or its stand-in.
        manifest (Path): The absolute path of the manifest.
        number (int): The shard number.

    Returns:
        subprocess.CompletedProcess[str]: What it did.
    """
    return subprocess.run(  # noqa: S603  # our own interpreter and module, no shell
        [python, "-I", "-m", MODULE],
        env={**os.environ, **worker_environment(manifest, number)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )


def tree(folder: Path) -> dict[str, bytes | None]:
    """Read everything below a folder.

    Args:
        folder (Path): The folder.

    Returns:
        dict[str, bytes | None]: The content of each file, None for a folder, by relative path.
    """
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


def strays(seen: Seen, manifest: Path, number: int) -> list[str]:
    """Name what a worker read or wrote that is not allowed.

    Allowed are: reading the manifest, the shard file the manifest names at this position and the
    result directory; reading the Python installation, this package and the system's own tables
    (``/proc``, ``/sys``, ``/etc``, ``/dev``); writing below the result directory.

    Args:
        seen (Seen): What the audit hook saw.
        manifest (Path): The manifest of the run.
        number (int): The worker's shard number.

    Returns:
        list[str]: One line per event that is not allowed.
    """
    named = json.loads(manifest.read_text())
    results = manifest.parent / named["results"]
    inputs = {manifest, manifest.parent / named["shards"][number]}
    installed = tuple(
        Path(place).resolve()
        for place in (sys.prefix, sys.base_prefix, SOURCE, "/proc", "/sys", "/etc", "/dev")
    )
    code = (Path(sys.prefix), Path(sys.base_prefix), *installed[:3])
    stray_reads = [
        path
        for path in seen.reads
        if path not in inputs
        and not path.is_relative_to(results)
        and not any(path.resolve().is_relative_to(place) for place in installed)
    ]
    stray_writes = [
        path
        for path in seen.writes
        if not path.is_relative_to(results)
        and not ("__pycache__" in path.parts and any(map(path.is_relative_to, code)))
    ]
    return [
        *(f"read {path}" for path in stray_reads),
        *(f"wrote {path}" for path in stray_writes),
        *(f"started {event}" for event in seen.starts),
    ]


# 1: inputs from the manifest, writes only below the result directory

PLANTED: Final = {
    "beside the manifest": "open(@RUN@ + '/note.txt', 'w').close()",
    "a shard file": "open(@RUN@ + '/shard-0.json', 'a').close()",
    "above the run": "open(@RUN@ + '/../outside.txt', 'w').close()",
    "through the result directory": "open(@RUN@ + '/results/../late.txt', 'w').close()",
    "a name that starts like it": "os.mkdir(@RUN@ + '/results-2')",
    "moved out": "open(@RUN@ + '/results/a', 'w').close(); "
    "os.rename(@RUN@ + '/results/a', @RUN@ + '/a')",
    "removed": "os.remove(@RUN@ + '/shard-1.json')",
    "a bytecode cache in the run": "os.mkdir(@RUN@ + '/__pycache__')",
    "another process": "import subprocess; subprocess.run(['/bin/true'])",
    "an input the manifest does not name for it": "open(@RUN@ + '/shard-1.json').close()",
    "a settings file": "open(@RUN@ + '/../settings.toml').close()",
}
"""What a worker must not do, as Python text that runs inside it during its second fit."""


@pytest.mark.structural
def test_a_worker_reads_only_what_the_manifest_names_and_writes_only_results(
    tmp_path: Path,
) -> None:
    """The real worker has no stray access, and every planted one is found by the same check.

    Three checks together: the audit events of the process, the directory tree before and
    after, and for each entry of `PLANTED` that the check does report it, so that the check would
    fail a worker that did it.
    """
    (tmp_path / "settings.toml").write_text("")
    shards = split_shard(master_shard(halt_on_error=False, count=6, failing=2), 2)
    manifest = run_directory(tmp_path / "run", shards)
    before = tree(tmp_path / "run")
    python = observed_python(tmp_path / "clean")
    done = run_worker(python, manifest)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    seen = seen_by(python, 0)
    assert seen.fits == 3
    assert {manifest, manifest.parent / "shard-0.json"} <= set(seen.reads)
    assert result_path(manifest.parent, 0) in seen.writes
    assert strays(seen, manifest, 0) == []
    after = tree(tmp_path / "run")
    assert {name: after[name] for name in before} == before
    assert sorted(set(after) - set(before)) == ["results/ledger-0.jsonl", "results/result-0.json"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clean", "run", "settings.toml"]

    found = {}
    for number, (name, text) in enumerate(PLANTED.items()):
        target = run_directory(tmp_path / f"planted-{number}" / "run", shards)
        (target.parent.parent / "settings.toml").write_text("")
        plant = text.replace("@RUN@", repr(str(target.parent)))
        planted = observed_python(tmp_path / f"python-{number}", {0: Plan(at=2, plant=plant)})
        assert run_worker(planted, target).returncode == 0, name
        found[name] = bool(strays(seen_by(planted, 0), target, 0))
    assert found == dict.fromkeys(PLANTED, True)


def test_a_worker_works_when_only_the_result_directory_can_be_written(tmp_path: Path) -> None:
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    manifest = run_directory(tmp_path / "run", (shard,))
    run = manifest.parent
    for path in (manifest, run / "shard-0.json"):
        path.chmod(0o400)
    run.chmod(0o500)
    try:
        assert run_worker(sys.executable, manifest).returncode == 0
        assert result_path(run, 0).is_file()
    finally:
        run.chmod(0o700)


# 2: SIGTERM and kill


def ledger_rows(run: Path, number: int) -> list[str]:
    """Read the rows of one run-ledger file as JSON text, in file order.

    Args:
        run (Path): The run directory.
        number (int): The shard number.

    Returns:
        list[str]: The rows; keys in the order they were written.
    """
    lines = ledger_path(run, number).read_text().splitlines()
    return [json.dumps(json.loads(line)["row"]) for line in lines]


def expected_rows(shard_rows: ShardResult) -> list[str]:
    """Write rows as `ledger_rows` reads them.

    Args:
        shard_rows (ShardResult): Rows of an uninterrupted run.

    Returns:
        list[str]: One JSON text per row.
    """
    return [json.dumps(json.loads(row.model_dump_json())) for row in shard_rows.rows]


def result_rows(run: Path, number: int) -> list[str]:
    """Read the rows of a result file as `ledger_rows` reads those of the ledger.

    Args:
        run (Path): The run directory.
        number (int): The shard number.

    Returns:
        list[str]: One JSON text per row.
    """
    text = result_path(run, number).read_text()
    return [json.dumps(row) for row in json.loads(text)["result"]["rows"]]


def slurm_table(work: Path, python: str) -> ResultsTable:
    """Run the batch of the restart test, 15 items in 3 shards, with the Slurm executor.

    Args:
        work (Path): The work directory.
        python (str): The interpreter of the array tasks.

    Returns:
        ResultsTable: The table.
    """
    batch = [*items(6), starved_item("bad"), *items(8, first=7)]
    executor = SlurmExecutor(work_dir=work, shards=3, python=python, poll_seconds=0.0)
    return run_batch(batch, template(), executor=executor)


def without_ids(table: ResultsTable) -> list[str]:
    """Write the rows of a table without their run ids, to compare two runs.

    Args:
        table (ResultsTable): The table.

    Returns:
        list[str]: One JSON text per row.
    """
    return [row.model_copy(update={"run_id": "-"}).model_dump_json() for row in table.rows]


def test_sigterm_stops_in_order_and_a_killed_run_resumes_from_the_run_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One batch of 3 shards with 5 items each, through fake Slurm binaries and real workers.

    First SIGTERM alone, sent during fit ``at`` of 5: exit code 0, exactly ``at`` fits started and
    recorded, equal to those of an uninterrupted run, and a result file only when the fifth was
    the current one, which is then whole. Then the batch: task 1 is killed with SIGKILL during
    its 4th fit, with half a line left in its ledger, and task 2 gets SIGTERM during its 2nd.
    The same batch again submits these two only, keeps the 3 and 2 recorded rows byte for byte
    and fits the other 2 and 3; the table equals the one of a run without any interruption.
    """
    shard = master_shard(halt_on_error=False, count=5, failing=3)
    expected = expected_rows(run_shard(shard, engine=None))
    for at in (1, 3, 5):
        manifest = run_directory(tmp_path / f"run-{at}", (shard,))
        python = observed_python(tmp_path / f"term-{at}", {0: Plan(at, signal.SIGTERM)})
        done = run_worker(python, manifest)
        assert done.returncode == 0, done.stderr
        assert done.stdout == ""
        assert seen_by(python, 0).fits == at
        assert ledger_rows(manifest.parent, 0) == expected[:at]
        files = sorted(path.name for path in (manifest.parent / "results").iterdir())
        assert files == ["ledger-0.jsonl"] + (["result-0.json"] if at == 5 else [])
        if at == 5:
            assert result_rows(manifest.parent, 0) == expected
        assert done.stderr == (
            "" if at == 5 else f"stopped after {at} of 5 items of shard-0.json; run it again\n"
        )

    fakes = install_fake_slurm(tmp_path)
    monkeypatch.setenv("PATH", f"{fakes}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM_LOG", str(tmp_path / "sbatch.log"))
    work = tmp_path / "work"
    stopped = observed_python(
        tmp_path / "stopped", {1: Plan(4, signal.SIGKILL), 2: Plan(2, signal.SIGTERM)}
    )
    first = slurm_table(work, stopped)
    lost = [row.index for row in first.rows if row.status == "lost"]
    assert lost == [1, 2, 4, 5, 7, 8, 10, 11, 13, 14]
    assert first.rows[1].reason == (
        "result-1.json was not written: the array task did not finish; "
        "3 of 5 items are in its run ledger"
    )
    recorded = {number: ledger_path(work, number).read_bytes() for number in range(3)}
    assert [len(data.splitlines()) for data in recorded.values()] == [5, 3, 2]
    result_0 = result_path(work, 0).read_bytes()
    assert not result_path(work, 1).exists()
    assert not result_path(work, 2).exists()
    with ledger_path(work, 1).open("ab") as ledger:
        ledger.write(recorded[1].splitlines()[0][:100])

    again = observed_python(tmp_path / "again")
    second = slurm_table(work, again)
    arrays = [line.split()[1] for line in (tmp_path / "sbatch.log").read_text().splitlines()]
    assert arrays == ["--array=0,1,2", "--array=1,2"]
    assert [seen_by(again, number).fits for number in range(3)] == [0, 2, 3]
    assert result_path(work, 0).read_bytes() == result_0
    for number in range(3):
        assert ledger_path(work, number).read_bytes().startswith(recorded[number])
        kept = [json.loads(text)["index"] for text in _whole_rows(work, number)]
        assert kept == [number + 3 * step for step in range(5)]  # each item once
    by_index = {
        row["index"]: row
        for data in recorded.values()
        for row in (json.loads(line)["row"] for line in data.splitlines())
    }
    assert len(by_index) == 10
    for index, row in by_index.items():
        assert (
            json.loads(second.rows[index].model_dump_json()).items()
            >= {
                key: row[key] for key in ("index", "run_id", "status", "reason", "label", "result")
            }.items()
        ), index
    whole = slurm_table(tmp_path / "uninterrupted", sys.executable)
    assert without_ids(second) == without_ids(whole)
    assert [row.run_id for row in second.rows] == [row.run_id for row in first.rows]
    assert second.counts().lost == 0


KILLED: Final = {
    "before the result file": (
        "def stop(*_): os.kill(os.getpid(), 9)\nos.replace = stop",
        5,
    ),
    "inside a ledger line": (
        """def half(path, row, digest):
    line = row.model_dump_json().encode()
    with open(path, 'ab') as ledger:
        ledger.write(line[:len(line) // 2])
    os.kill(os.getpid(), 9)
sys.modules['__main__'].record_row = half""",
        4,
    ),
}
"""A SIGKILL while the worker writes, planted in its fifth fit, and the rows it must keep."""


@pytest.mark.parametrize("moment", KILLED)
def test_a_kill_during_a_write_leaves_no_result_file_and_costs_at_most_the_current_fit(
    tmp_path: Path, moment: str
) -> None:
    plant, kept = KILLED[moment]
    shard = master_shard(halt_on_error=False, count=5, failing=3)
    expected = expected_rows(run_shard(shard, engine=None))
    manifest = run_directory(tmp_path / "run", (shard,))
    killed = observed_python(tmp_path / "killed", {0: Plan(5, plant=plant)})
    assert run_worker(killed, manifest).returncode == -signal.SIGKILL
    assert not result_path(manifest.parent, 0).exists()
    lines = ledger_path(manifest.parent, 0).read_bytes().splitlines()
    assert [json.dumps(json.loads(line)["row"]) for line in lines[:kept]] == expected[:kept]
    again = observed_python(tmp_path / "again")
    assert run_worker(again, manifest).returncode == 0
    assert seen_by(again, 0).fits == 5 - kept
    assert result_rows(manifest.parent, 0) == expected


def test_a_shard_that_halts_on_an_error_still_halts_after_a_stop(tmp_path: Path) -> None:
    """Stopped in the fit that fails: the run again fits nothing and cancels the rest."""
    shard = master_shard(halt_on_error=True, count=5, failing=2)
    expected = expected_rows(run_shard(shard, engine=None))
    manifest = run_directory(tmp_path / "run", (shard,))
    stopped = observed_python(tmp_path / "stopped", {0: Plan(3, signal.SIGTERM)})
    assert run_worker(stopped, manifest).returncode == 0
    assert ledger_rows(manifest.parent, 0) == expected[:3]
    assert not result_path(manifest.parent, 0).exists()
    again = observed_python(tmp_path / "again")
    assert run_worker(again, manifest).returncode == 0
    assert seen_by(again, 0).fits == 0
    assert result_rows(manifest.parent, 0) == expected
    statuses = [json.loads(row)["status"] for row in expected]
    assert statuses[2:] == ["failed", "cancelled", "cancelled"]


def _whole_rows(work: Path, number: int) -> Iterator[str]:
    for line in ledger_path(work, number).read_text().splitlines():
        if line.endswith("}"):
            yield json.dumps(json.loads(line)["row"])


def test_sigterm_to_the_batch_process_of_the_script_reaches_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generated ``submit.sh`` with the real interpreter, and a signal from outside."""
    shard = master_shard(halt_on_error=False, count=80, failing=5)
    work = tmp_path / "work"
    FakeCluster(skip=[0]).install(monkeypatch)
    execute((shard,), SlurmExecutor(work_dir=work, shards=1), engine=None, batch_key=KEY)
    command = ["/bin/sh", str(work / "submit.sh")]
    environ = {**os.environ, SLURM_TASK_ID: "0"}
    with subprocess.Popen(command, env=environ, stderr=subprocess.PIPE) as process:  # noqa: S603  # our own script
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while not ledger_path(work, 0).exists() and time.monotonic() < deadline:
            time.sleep(0.002)
        process.send_signal(signal.SIGTERM)
        _, err = process.communicate(timeout=TIMEOUT_SECONDS)
    assert process.returncode == 0, err
    kept = ledger_path(work, 0).read_bytes()
    count = len(kept.splitlines())
    assert 1 <= count < 80
    assert err.decode() == f"stopped after {count} of 80 items of shard-0.json; run it again\n"
    assert not result_path(work, 0).exists()
    assert kept.endswith(b"\n")


# 3: settings from the environment or the manifest's files, and no standard input


class _InputReads(ast.NodeVisitor):
    """Find what reads standard input in a module.

    Attributes:
        calls (list[int]): The lines of ``input(`` calls, also through ``builtins``.
        streams (list[int]): The lines that name ``sys.stdin`` or read descriptor 0.
    """

    def __init__(self) -> None:
        """Start with nothing found."""
        self.calls: list[int] = []
        self.streams: list[int] = []

    @override
    def visit_Call(self, node: ast.Call) -> None:
        """Look at a call.

        Args:
            node (ast.Call): The call.
        """
        called = node.func.attr if isinstance(node.func, ast.Attribute) else None
        called = node.func.id if isinstance(node.func, ast.Name) else called
        if called == "input":
            self.calls.append(node.lineno)
        first = node.args[0] if node.args else None
        reads_zero = isinstance(first, ast.Constant) and first.value in {0, "/dev/stdin"}
        if called in {"open", "fdopen", "read", "readv", "pread", "dup", "dup2"} and reads_zero:
            self.streams.append(node.lineno)
        self.generic_visit(node)

    @override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Look at an attribute.

        Args:
            node (ast.Attribute): The attribute.
        """
        if node.attr in {"stdin", "__stdin__"}:
            self.streams.append(node.lineno)
        self.generic_visit(node)

    @override
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Look at an import from a module.

        Args:
            node (ast.ImportFrom): The import.
        """
        if {alias.name for alias in node.names} & {"stdin", "__stdin__", "input"}:
            self.streams.append(node.lineno)


def input_reads(text: str) -> tuple[list[int], list[int]]:
    """Scan one module.

    Args:
        text (str): Its source.

    Returns:
        tuple[list[int], list[int]]: The lines of ``input(`` calls, and of other reads of
            standard input.
    """
    found = _InputReads()
    found.visit(ast.parse(text))
    return found.calls, found.streams


def worker_modules(manifest: Path) -> dict[str, Path]:
    """List the modules of this package that a worker process has loaded once it has fitted.

    Args:
        manifest (Path): The manifest of a run of one shard.

    Returns:
        dict[str, Path]: The source file by module name, the modules that are only imported for
            a fit included.
    """
    program = (
        f"import json, os, sys; from {MODULE} import main; "
        "assert main([], os.environ, lambda: False) == (0, ''); "
        "print(json.dumps({name: module.__file__ for name, module in sys.modules.items() "
        "if name.split('.')[0] == 'spectrafit'}))"
    )
    done = subprocess.run(  # noqa: S603  # our own interpreter, no shell
        [sys.executable, "-I", "-c", program],
        env={**os.environ, **worker_environment(manifest, 0)},
        capture_output=True,
        text=True,
        check=True,
    )
    return {name: Path(file) for name, file in json.loads(done.stdout).items()}


STDIN_READERS: Final = frozenset(
    {
        "cli/_adapter.py",
        "mcp/_run_worker.py",
        "project/_replay.py",
        "reading/_child.py",
        "reading/_hdf5_child.py",
    }
)
"""The modules that read their own standard input: the CLI, and the entries of child processes
that their parent feeds. No worker loads one."""


class _Recorded(UserDict[str, str]):
    """An environment that remembers which names were asked for.

    Attributes:
        asked (set[str]): The names.
    """

    def __init__(self, variables: Mapping[str, str]) -> None:
        """Keep the variables; nothing is asked for yet.

        Args:
            variables (Mapping[str, str]): The environment.
        """
        super().__init__(variables)
        self.asked: set[str] = set()

    @override
    def __contains__(self, key: object) -> bool:
        """Tell whether a variable is set; every read goes through this test.

        Args:
            key (object): Its name.

        Returns:
            bool: Whether it is set.
        """
        self.asked.add(str(key))
        return super().__contains__(key)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path | None, frozenset[Unit] | None]]:
    """Catch what `serve` would run the MCP server with.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the server builder and clears the variables.

    Returns:
        list[tuple[Path | None, frozenset[Unit] | None]]: Filled with the project root and the
            units of each server.
    """
    runs: list[tuple[Path | None, frozenset[Unit] | None]] = []

    class NoRun:
        """A server that does not listen."""

        def run(self, *, show_banner: bool) -> None:
            """Return at once.

            Args:
                show_banner (bool): Off, as every client reads the output.
            """
            assert not show_banner

    def capture(
        *,
        project: ProjectSession | None,
        gate: ApprovalGate,
        units: frozenset[Unit] | None,
        output_schemas: bool,
    ) -> NoRun:
        assert not gate.agent_commits
        assert not output_schemas
        runs.append((None if project is None else project.project.root, units))
        return NoRun()

    monkeypatch.setattr(_adapter, "build_server", capture)
    for name in ("SPECTRAFIT_PROJECT", "SPECTRAFIT_UNITS"):
        monkeypatch.delenv(name, raising=False)
    return runs


@pytest.mark.structural
def test_settings_come_from_the_environment_or_the_manifest_and_nothing_reads_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served: list[tuple[Path | None, frozenset[Unit] | None]],
) -> None:
    """Every setting of the worker and the MCP server, and 0 reads of standard input."""
    # the worker: two variables, then the shard file; no argument
    shards = split_shard(master_shard(halt_on_error=True, count=4, failing=1), 2)
    manifest = run_directory(tmp_path / "run", shards)
    environ = _Recorded(worker_environment(manifest, 1))
    assert main([], environ, never_stopping) == (0, "")
    assert environ.asked == {MANIFEST_ENV, SLURM_TASK_ID}
    written = json.loads(result_path(manifest.parent, 1).read_text())["result"]["rows"]
    assert [row["status"] for row in written] == ["failed", "cancelled"]  # halt_on_error: the file
    assert main(["--halt"], environ, never_stopping)[0] == 2

    # the MCP server: each option it knows has a variable, and no argument is needed
    assert set(_adapter._OPTIONS) == {"--project", "--units"}  # noqa: SLF001  # the closed list of settings
    root = tmp_path / "project"
    root.mkdir()
    spectrafit.init_project(root)
    monkeypatch.setenv("SPECTRAFIT_PROJECT", str(root))
    monkeypatch.setenv("SPECTRAFIT_UNITS", "fit, prep")
    _adapter.serve([])
    monkeypatch.delenv("SPECTRAFIT_PROJECT")
    monkeypatch.delenv("SPECTRAFIT_UNITS")
    _adapter.serve(["--project", str(root), "--units", "fit,prep"])
    _adapter.serve([])
    assert served == [(root, frozenset({"fit", "prepare"}))] * 2 + [(None, None)]

    # no module of the package asks a question, no module a worker loads reads standard input
    sources = sorted(SOURCE.rglob("*.py"))
    assert len(sources) > 100
    assert {path: calls for path in sources if (calls := input_reads(path.read_text())[0])} == {}
    own = {path for path in sources if re.search(r"\bsys\.(__)?stdin", path.read_text())}
    assert {path.relative_to(SOURCE).as_posix() for path in own} == STDIN_READERS
    whole = (master_shard(halt_on_error=False, count=3, failing=1),)
    modules = worker_modules(run_directory(tmp_path / "loaded", whole))
    assert {"spectrafit.fitting._worker", "spectrafit.fitting._core"} <= set(modules)
    assert own.isdisjoint(modules.values())
    assert {name: input_reads(path.read_text()) for name, path in modules.items()} == dict.fromkeys(
        modules, ([], [])
    )

    # and a worker leaves an open standard input alone
    reading, writing = os.pipe()
    os.write(writing, b"not for you")
    done = subprocess.run(  # noqa: S603  # our own interpreter and module, no shell
        [sys.executable, "-I", "-m", MODULE],
        env={**os.environ, **worker_environment(manifest, 0)},
        stdin=reading,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert done.returncode == 0
    assert os.read(reading, 100) == b"not for you"
    os.close(reading)
    os.close(writing)


@pytest.mark.structural
@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("name = input('name? ')", ([1], [])),
        ("import builtins\nbuiltins.input()", ([2], [])),
        ("import sys\nsys.stdin.read()", ([], [2])),
        ("import sys\nsys.__stdin__.read()", ([], [2])),
        ("from sys import stdin", ([], [1])),
        ("open(0).read()", ([], [1])),
        ("import os\nos.read(0, 1)", ([], [2])),
        ("import os\nos.readv(0, [b])", ([], [2])),
        ("open('/dev/stdin')", ([], [1])),
        ("run(stdin=DEVNULL)\nread_input()\nx = 'input('\nopen(path)", ([], [])),
    ],
)
def test_the_scan_finds_a_planted_read_of_standard_input(
    text: str, found: tuple[list[int], list[int]]
) -> None:
    assert input_reads(text) == found


@pytest.mark.usefixtures("served")
def test_an_option_of_the_mcp_server_wins_over_its_variable(
    monkeypatch: pytest.MonkeyPatch,
    served: list[tuple[Path | None, frozenset[Unit] | None]],
) -> None:
    monkeypatch.setenv("SPECTRAFIT_UNITS", "nope")
    _adapter.serve(["--units", "fit"])
    assert served == [(None, frozenset({"fit"}))]


@pytest.mark.parametrize("value", ["", " , ", "nope", "fit,nope"])
def test_a_bad_unit_variable_stops_the_mcp_server_and_names_the_variable(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    served: list[tuple[Path | None, frozenset[Unit] | None]],
) -> None:
    monkeypatch.setenv("SPECTRAFIT_UNITS", value)
    with pytest.raises(SystemExit) as stopped:
        _adapter.serve([])
    assert stopped.value.code == 78
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("spectrafit mcp: SPECTRAFIT_UNITS names no unit")
    assert "--units" not in captured.err
    assert served == []


def test_the_mcp_server_reads_no_settings_file_that_nobody_named(tmp_path: Path) -> None:
    """A planted ``.env`` changes nothing; a variable and a file named by one do."""
    program = "import spectrafit.mcp, fastmcp; print(fastmcp.settings.transport)"
    (tmp_path / ".env").write_text("FASTMCP_TRANSPORT=sse\n")
    inherited = {name: text for name, text in os.environ.items() if name[:8] != "FASTMCP_"}
    chosen = {}
    for name, extra in {
        "planted": {},
        "variable": {"FASTMCP_TRANSPORT": "http"},
        "named": {"FASTMCP_ENV_FILE": str(tmp_path / ".env")},
    }.items():
        done = subprocess.run(  # noqa: S603  # our own interpreter, no shell
            [sys.executable, "-I", "-c", program],
            cwd=tmp_path,
            env={**inherited, **extra},
            capture_output=True,
            text=True,
            check=True,
        )
        chosen[name] = done.stdout.strip()
    assert chosen == {"planted": "stdio", "variable": "http", "named": "sse"}
