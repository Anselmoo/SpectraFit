"""Write ``tests/data/undescribed_project.json``: results stored before one could be described.

An earlier version whose commit step had no ``description`` wrote the file, so the tests read
what that code left on disk and what its commands said about it, not a copy made by hand. The file
is a fixture: a run of the script with this version writes the present format, not that one. The
script shows how the file was made; here it is only imported, for `ANSWERED`, `AGENT_TARGET` and
`answer`.

The data are multiples of 2^-10 on a grid of 0.25, so the binned signal is exact on every machine.
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Final

from tests.make_model_1_project import DATA, MODEL, OPTIONS, data_file

import spectrafit as sf
from spectrafit.cli import app, run_cli
from spectrafit.prep.regrid import BinFactor
from spectrafit.project.agent_actions import ProposeAction
from spectrafit.project.approval import HumanApproval
from spectrafit.project.commit_step import ProjectCommit
from spectrafit.project.operations import commit_step
from spectrafit.project.session import ProjectSession
from spectrafit.steps.paths import ProjectPath

ANSWERED: Final[tuple[tuple[str, ...], ...]] = (
    ("project", "run-states"),
    ("project", "run-states", "--json"),
    ("project", "session-export"),
    ("project", "find-documents", "--json"),
    ("project", "undo", "--dry-run"),
)
"""The commands whose answers the file holds; each reads a log of the project."""


def answer(root: Path, command: tuple[str, ...]) -> str:
    """Run one command on the project and take down what it prints.

    Args:
        root (Path): The project.
        command (tuple[str, ...]): The words after ``sf``.

    Returns:
        str: What it printed.
    """
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = run_cli(app, [*command, "--project", str(root)])
    assert code == 0
    return printed.getvalue()


def _accept_an_agents_commit(session: ProjectSession, target: str) -> None:
    """File the commit of a result as an agent does and accept it as a person does.

    Args:
        session (ProjectSession): The project.
        target (str): The content id of the result.
    """
    step = ProjectCommit(target=target)
    filed = ProposeAction(
        action=step.kind,
        parameters_json=step.model_dump_json(),
        rationale="the residual is flat",
        predicted_outcome="the result is stored",
    )
    line = session.operations.append(origin="agent", step=filed.stored_form())
    approval = HumanApproval(preview_digest=None, user_asked=True, accepts=line.operation_id)
    commit_step(step, approval=approval, project=session, gate=None, door="notebook")


def write(output: Path) -> None:
    """Make the project in a scratch folder and bundle its files and the answers of `ANSWERED`.

    The binned signal is stored twice by a person, the fit of the raw signal once by a person and
    once for an agent.

    Args:
        output (Path): The bundle to write.
    """
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch) / "project"
        (root / "data").mkdir(parents=True)
        (root / DATA).write_text(data_file(), encoding="ascii", newline="\n")
        sf.init_project(root)
        session = sf.open_project(root)
        path = ProjectPath.model_validate(DATA)
        (raw,) = sf.read(path=path, options=OPTIONS, project=session).content_ids
        binned = sf.regrid(
            source=raw, method="bin_mean", target=BinFactor(factor=(2,)), project=session
        ).content_id
        fit = sf.fit(source=raw, model=MODEL, project=session).result_id
        assert binned is not None
        assert fit is not None
        for target in (binned, fit, binned):
            sf.commit(target=target, project=session)
        _accept_an_agents_commit(session, fit)
        files = {
            found.relative_to(root).as_posix(): found.read_text(encoding="utf-8")
            for found in sorted(root.rglob("*"))
            if found.is_file() and found.parent.name != "cache"
        }
        answers = [answer(root, command) for command in ANSWERED]
    bundle = {"binned": binned, "fit": fit, "files": files, "answers": answers}
    output.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
