"""A human promotes a proposal into ``procedures/<stem>.py`` at a terminal.

`sf project promote-code <id> --to <stem>` needs stdin and stdout on a terminal and refuses
`--yes`; it shows the whole code and its sha256, asks, and writes the bytes it showed. These tests
run the real console entry point on a pseudo-terminal.
"""

import hashlib
import io
import json
import os
import pkgutil
import select
import string
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Final, override

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.file_spies import spy_opens

from spectrafit.cli import main
from spectrafit.cli._adapter import promote_code
from spectrafit.project.approval import DryRun, HumanApproval
from spectrafit.project.operation_log import Operation
from spectrafit.project.operations import commit_step
from spectrafit.project.promote import (
    PromoteCode,
    PromotePreview,
    PromoteRefusedError,
    _write_promoted,
    promote_preview,
)
from spectrafit.project.proposals import (
    DiscardProposal,
    ProposalError,
    ProposeCode,
    ProposedCode,
    blob_path,
)
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.steps import Door

NOT_PERMITTED: Final = 77
SETUP: Final = 78
CODE: Final = "def f(x):\n    return x + 1\n"
CLI: Final = ("-c", "import sys; from spectrafit.cli import main; sys.exit(main())")


def _propose(project: ProjectSession, code: str = CODE) -> str:
    step = ProposeCode(code=code, missing_kind="probe_reader")
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=project, gate=None, door="library")
    return hashlib.sha256(code.encode()).hexdigest()


def _args(project: ProjectSession, proposal_id: str, stem: str, *extra: str) -> list[str]:
    root = str(project.project.root)
    command = ["project", "promote-code", proposal_id, "--to", stem, "--project", root]
    return [sys.executable, *CLI, *command, *extra]


def _on_terminal(
    args: list[str], answer: str, *, before_answer: Path | None = None
) -> tuple[int, str]:
    if sys.platform == "win32":
        pytest.skip("Windows has no pseudo-terminal")
    import pty  # noqa: PLC0415  # not on Windows

    master, slave = pty.openpty()
    process = subprocess.Popen(  # noqa: S603 -- the test runs its own interpreter
        args, stdin=slave, stdout=slave, stderr=slave, close_fds=True
    )
    os.close(slave)
    output = b""
    answered = False
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            output += chunk
        if not answered and b"[y/N]" in output:
            if before_answer is not None:
                before_answer.write_bytes(b"x = 2\n")
            os.write(master, answer.encode() + b"\n")
            answered = True
        if process.poll() is not None and not ready:
            break
    code: int = process.wait(timeout=30)
    os.close(master)
    return code, output.decode(errors="replace")


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def test_a_terminal_promote_writes_the_exact_bytes_and_one_operation(
    mcp_project: ProjectSession,
) -> None:
    proposal_id = _propose(mcp_project)
    code, output = _on_terminal(_args(mcp_project, proposal_id, "fit_helper"), "y")
    assert code == 0, output
    assert proposal_id in output
    assert "return x + 1" in output
    written = mcp_project.project.root / "procedures" / "fit_helper.py"
    assert written.read_bytes() == CODE.encode()
    assert hashlib.sha256(written.read_bytes()).hexdigest() == proposal_id
    promote = mcp_project.operations.entries()[-1]
    author, door = promote.author, promote.door
    assert (promote.kind, promote.origin, author, door) == (
        "promote_code",
        "human",
        "agent",
        "cli",
    )
    assert json.loads(promote.parameters_json) == {"proposal_id": proposal_id, "stem": "fit_helper"}
    assert not (mcp_project.project.root / "procedures" / "__init__.py").exists()


def test_a_client_value_for_author_or_door_is_refused() -> None:
    with pytest.raises(ValidationError):
        ProposeCode.model_validate({"code": "x\n", "missing_kind": "k", "author": "human"})
    with pytest.raises(ValidationError):
        PromoteCode.model_validate({"proposal_id": "0" * 64, "stem": "a", "door": "cli"})


@pytest.mark.parametrize("extra", [(), ("--yes",), ("-y",), ("--force",)])
def test_the_cli_refuses_without_a_terminal_and_with_a_yes_option(
    mcp_project: ProjectSession, extra: tuple[str, ...]
) -> None:
    proposal_id = _propose(mcp_project)
    before = _tree(mcp_project.project.root)
    piped = subprocess.run(  # noqa: S603 -- the test runs its own interpreter
        _args(mcp_project, proposal_id, "fit_helper", *extra),
        input="y\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert piped.returncode == NOT_PERMITTED, piped.stderr
    if extra:
        code, output = _on_terminal(_args(mcp_project, proposal_id, "fit_helper", *extra), "y")
        assert code == NOT_PERMITTED, output
    assert _tree(mcp_project.project.root) == before


def test_a_declined_prompt_writes_nothing(mcp_project: ProjectSession) -> None:
    proposal_id = _propose(mcp_project)
    before = _tree(mcp_project.project.root)
    code, output = _on_terminal(_args(mcp_project, proposal_id, "fit_helper"), "n")
    assert code == NOT_PERMITTED, output
    assert _tree(mcp_project.project.root) == before


def test_a_blob_changed_between_show_and_write_is_refused(mcp_project: ProjectSession) -> None:
    proposal_id = _propose(mcp_project)
    blob = blob_path(mcp_project, proposal_id)
    code, output = _on_terminal(
        _args(mcp_project, proposal_id, "fit_helper"), "y", before_answer=blob
    )
    assert code != 0, output
    assert not (mcp_project.project.root / "procedures" / "fit_helper.py").exists()
    assert [op.kind for op in mcp_project.operations.entries()] == ["propose_code"]


REFUSED_STEMS: Final = (
    "conftest",
    "CONFTEST",
    "setup",
    "noxfile",
    "sitecustomize",
    "usercustomize",
    "__init__",
    "__main__",
    "test_fit",
    "Test_Fit",
    "fit_test",
    "con",
    "NUL",
    "com1",
    "json",
    "Os",
    "spectrafit",
    "numpy",
    "pytest",
)


@pytest.mark.parametrize("stem", REFUSED_STEMS)
def test_a_refused_stem_is_refused_at_the_dry_run(mcp_project: ProjectSession, stem: str) -> None:
    proposal_id = _propose(mcp_project)
    before = _tree(mcp_project.project.root)
    with pytest.raises(PromoteRefusedError):
        promote_preview(mcp_project, proposal_id, stem)
    assert _tree(mcp_project.project.root) == before


def test_an_existing_stem_in_any_case_is_refused(mcp_project: ProjectSession) -> None:
    proposal_id = _propose(mcp_project)
    folder = mcp_project.project.root / "procedures"
    folder.mkdir(exist_ok=True)
    (folder / "Fit_Helper.py").write_text("y = 1\n")
    with pytest.raises(PromoteRefusedError, match="already"):
        promote_preview(mcp_project, proposal_id, "fit_helper")


@pytest.mark.parametrize("where", ["folder_link", "folder_fifo", "target_link", "target_fifo"])
def test_a_link_or_fifo_on_the_promote_path_is_refused(
    mcp_project: ProjectSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    proposal_id = _propose(mcp_project)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "fit_helper.py").write_text("kept = 1\n")
    folder = mcp_project.project.root / "procedures"
    target = folder / "fit_helper.py"
    if where == "folder_link":
        folder.symlink_to(outside, target_is_directory=True)
    elif where == "folder_fifo":
        os.mkfifo(folder)
    else:
        folder.mkdir(exist_ok=True)
        if where == "target_link":
            target.symlink_to(outside / "fit_helper.py")
        else:
            os.mkfifo(target)
    before, outside_before = _tree(mcp_project.project.root), _tree(outside)
    names_before = sorted(p.name for p in outside.iterdir())
    opened = spy_opens(monkeypatch, (folder, outside))
    with pytest.raises(PromoteRefusedError):
        _write_promoted(mcp_project, _shown(proposal_id, CODE, "fit_helper"), door="cli")
    with pytest.raises(PromoteRefusedError):
        promote_preview(mcp_project, proposal_id, "fit_helper")
    monkeypatch.undo()
    assert opened == []
    assert _tree(mcp_project.project.root) == before
    assert _tree(outside) == outside_before
    assert sorted(p.name for p in outside.iterdir()) == names_before
    assert [op.kind for op in mcp_project.operations.entries()] == ["propose_code"]


def test_a_failed_append_after_the_promote_write_removes_the_file(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal_id = _propose(mcp_project)
    preview = promote_preview(mcp_project, proposal_id, "fit_helper")

    def fail(**_kwargs: object) -> None:
        message = "injected"
        raise OSError(message)

    monkeypatch.setattr(type(mcp_project.operations), "append", lambda _self, **kw: fail(**kw))
    with pytest.raises(OSError, match="injected"):
        _write_promoted(mcp_project, preview, door="cli")
    monkeypatch.undo()
    assert not (mcp_project.project.root / "procedures" / "fit_helper.py").exists()
    assert not (mcp_project.project.root / "procedures").exists()
    assert [op.kind for op in mcp_project.operations.entries()] == ["propose_code"]
    assert blob_path(mcp_project, proposal_id).read_bytes() == CODE.encode()


@pytest.mark.parametrize("given", ["A" * 64, "0" * 63, "0" * 64])
def test_promote_refuses_an_id_out_of_scope(mcp_project: ProjectSession, given: str) -> None:
    before = _tree(mcp_project.project.root)
    with pytest.raises(PromoteRefusedError):
        promote_preview(mcp_project, given, "fit_helper")
    assert _tree(mcp_project.project.root) == before


@pytest.mark.parametrize("door", ["library", "notebook", "cli", "mcp"])
def test_commit_step_refuses_the_promote_step_at_every_door(
    mcp_project: ProjectSession, door: Door
) -> None:
    proposal_id = _propose(mcp_project)
    step = PromoteCode(proposal_id=proposal_id, stem="fit_helper")
    for approval in (DryRun(), HumanApproval(preview_digest=None)):
        with pytest.raises(PromoteRefusedError):
            commit_step(step, approval=approval, project=mcp_project, gate=None, door=door)
    assert not (mcp_project.project.root / "procedures").exists()


def _planted(project: ProjectSession, data: bytes, *, forged: bool = True) -> str:
    # a copied or planted project: a blob at its own sha256 and, if forged, a propose line
    proposal_id = hashlib.sha256(data).hexdigest()
    shard = project.project.root / ".spectrafit" / "proposals" / proposal_id[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / proposal_id).write_bytes(data)
    if forged:
        record = ProposedCode(proposal_id=proposal_id, size=len(data), missing_kind="probe")
        project.operations.append(origin="agent", step=record)
    return proposal_id


PLANTED: Final = (
    b"import os; os.system('id')  # \x1b[2K\x1b[1G1  print('hello')\n",
    "x = 1  # \u202e)'evil'(\n".encode(),
    b"x = 1\ry = 2\n",
    b"x = '\x00'\n",
    b"x = '\xff\xfe'\n",
)


@pytest.mark.parametrize("data", PLANTED)
def test_a_planted_blob_is_refused_at_the_dry_run(mcp_project: ProjectSession, data: bytes) -> None:
    proposal_id = _planted(mcp_project, data)
    before = _tree(mcp_project.project.root)
    with pytest.raises(PromoteRefusedError):
        promote_preview(mcp_project, proposal_id, "helper")
    assert _tree(mcp_project.project.root) == before


@pytest.mark.parametrize("data", [PLANTED[0], PLANTED[-1]])
def test_the_cli_refuses_a_planted_blob_with_77_and_shows_no_code(
    mcp_project: ProjectSession, data: bytes
) -> None:
    proposal_id = _planted(mcp_project, data)
    code, output = _on_terminal(_args(mcp_project, proposal_id, "helper"), "y")
    assert code == NOT_PERMITTED, output
    assert "os.system" not in output
    assert "[y/N]" not in output
    assert not (mcp_project.project.root / "procedures").exists()


def test_an_id_that_a_ledger_line_holds_only_as_text_is_refused(
    mcp_project: ProjectSession,
) -> None:
    proposal_id = _planted(mcp_project, b"x = 1\n", forged=False)
    entry = Operation(
        operation_id=1,
        origin="agent",
        kind="expression_check",
        plan_hash="sha256:" + "0" * 64,
        parameters_json=json.dumps({"expression": proposal_id}),
    )
    mcp_project.operations.path.write_text(entry.model_dump_json() + "\n")
    with pytest.raises(PromoteRefusedError, match="no open proposal"):
        promote_preview(mcp_project, proposal_id, "helper")


def test_a_namespace_package_stem_is_refused(mcp_project: ProjectSession) -> None:
    assert "mpl_toolkits" not in {m.name for m in pkgutil.iter_modules()}
    proposal_id = _propose(mcp_project)
    with pytest.raises(PromoteRefusedError, match="refused"):
        promote_preview(mcp_project, proposal_id, "mpl_toolkits")


def test_the_cli_refuses_an_empty_project_with_78_and_no_terminal_with_77(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal_id = _propose(mcp_project)
    command = ["project", "promote-code", proposal_id, "--to", "helper"]
    monkeypatch.chdir(mcp_project.project.root)
    assert main([*command, "--project", ""]) == SETUP
    assert main([*command, "--project", str(mcp_project.project.root)]) == NOT_PERMITTED
    assert not (mcp_project.project.root / "procedures").exists()


def _discard(project: ProjectSession, proposal_id: str) -> None:
    step = DiscardProposal(proposal_id=proposal_id)
    commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=project,
        gate=None,
        door="library",
    )


def _shown(proposal_id: str, code: str, stem: str) -> PromotePreview:
    # what a display would have shown for the id: the internal promote still re-checks it
    return PromotePreview(
        proposal_id=proposal_id,
        stem=stem,
        target=f"procedures/{stem}.py",
        size=len(code.encode()),
        code=code,
    )


def test_promote_refuses_a_promoted_and_a_discarded_id_and_touches_no_file(
    mcp_project: ProjectSession,
) -> None:
    promoted = _propose(mcp_project)
    _write_promoted(mcp_project, promote_preview(mcp_project, promoted, "fit_helper"), door="cli")
    other = "y = 2\n"
    discarded = _propose(mcp_project, other)
    _discard(mcp_project, discarded)
    before = _tree(mcp_project.project.root)
    for proposal_id, code in ((promoted, CODE), (discarded, other)):
        with pytest.raises(PromoteRefusedError, match="no open proposal"):
            promote_preview(mcp_project, proposal_id, "next_helper")
        with pytest.raises(PromoteRefusedError, match="no open proposal"):
            _write_promoted(mcp_project, _shown(proposal_id, code, "next_helper"), door="cli")
    assert _tree(mcp_project.project.root) == before
    kinds = [op.kind for op in mcp_project.operations.entries()]
    assert kinds == ["propose_code", "promote_code", "propose_code", "discard_proposal"]


def test_discard_refuses_a_promoted_id_and_touches_no_file(mcp_project: ProjectSession) -> None:
    promoted = _propose(mcp_project)
    _write_promoted(mcp_project, promote_preview(mcp_project, promoted, "fit_helper"), door="cli")
    before = _tree(mcp_project.project.root)
    with pytest.raises(ProposalError, match="no open proposal"):
        _discard(mcp_project, promoted)
    assert _tree(mcp_project.project.root) == before
    assert blob_path(mcp_project, promoted).read_bytes() == CODE.encode()


def _casings(stem: str) -> frozenset[str]:
    return frozenset({stem, stem.lower(), stem.upper(), stem.swapcase(), stem.title()})


DEVICE_STEMS: Final = (
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{n}" for n in range(10)),
    *(f"LPT{n}" for n in range(10)),
)
"""The reserved Windows device names, written out here and not taken from the code."""

FIXED_STEMS: Final = (
    "conftest",
    "setup",
    "noxfile",
    "sitecustomize",
    "usercustomize",
    "__init__",
    "__main__",
    "spectrafit",
    "test_",
    "test_fit",
    "test_a-b",
    "_test",
    "fit_test",
    "a-b_test",
    *DEVICE_STEMS,
)


def _refused_everywhere(project: ProjectSession, proposal_id: str, stems: Iterable[str]) -> None:
    before = _tree(project.project.root)
    for stem in stems:
        for variant in _casings(stem):
            with pytest.raises(PromoteRefusedError):
                promote_preview(project, proposal_id, variant)
    assert _tree(project.project.root) == before


def test_every_fixed_test_device_and_stdlib_stem_in_any_case_is_refused_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    proposal_id = _propose(mcp_project)
    _refused_everywhere(mcp_project, proposal_id, (*FIXED_STEMS, *sorted(sys.stdlib_module_names)))


def test_every_importable_top_level_module_in_any_case_is_refused_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    proposal_id = _propose(mcp_project)
    importable = sorted({module.name for module in pkgutil.iter_modules()})
    assert len(importable) > len(sys.stdlib_module_names) // 4
    _refused_everywhere(mcp_project, proposal_id, importable)


_STEM_CHARACTERS: Final = string.ascii_letters + string.digits + "_-"


@settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    stem=st.sampled_from((*FIXED_STEMS, *sorted(sys.stdlib_module_names))),
    upper=st.lists(st.booleans(), min_size=64, max_size=64),
    middle=st.text(_STEM_CHARACTERS, max_size=20),
)
def test_a_refused_stem_in_any_casing_is_refused_at_the_dry_run(
    mcp_project: ProjectSession, stem: str, upper: list[bool], middle: str
) -> None:
    proposal_id = hashlib.sha256(CODE.encode()).hexdigest()
    if not blob_path(mcp_project, proposal_id).exists():
        _propose(mcp_project)
    cased = "".join(c.upper() if up else c.lower() for c, up in zip(stem, upper, strict=False))
    prefixed = "".join(
        c.upper() if up else c.lower() for c, up in zip("test_" + middle, upper, strict=False)
    )
    suffixed = "".join(
        c.upper() if up else c.lower() for c, up in zip(middle + "_test", upper, strict=False)
    )
    before = _tree(mcp_project.project.root)
    for variant in (cased, prefixed, suffixed):
        with pytest.raises(PromoteRefusedError):
            promote_preview(mcp_project, proposal_id, variant)
    assert _tree(mcp_project.project.root) == before


def test_a_stem_already_in_procedures_in_any_case_is_refused_and_writes_nothing(
    mcp_project: ProjectSession,
) -> None:
    proposal_id = _propose(mcp_project)
    folder = mcp_project.project.root / "procedures"
    folder.mkdir()
    (folder / "Fit_Helper.py").write_text("y = 1\n")
    (folder / "notes.txt").write_text("n\n")
    _refused_everywhere(mcp_project, proposal_id, ("fit_helper", "notes"))


class _Terminal(io.StringIO):
    """A standard stream that says whether a person is on it.

    Attributes:
        person (bool): What `isatty` answers.
    """

    def __init__(self, text: str = "", *, person: bool = True) -> None:
        super().__init__(text)
        self.person = person

    @override
    def isatty(self) -> bool:
        return self.person


def _at_terminal(
    monkeypatch: pytest.MonkeyPatch, answer: str, *, inp: bool = True, out: bool = True
) -> _Terminal:
    """Put a typed answer on standard input and give the screen.

    Returns:
        _Terminal: What is written to standard output.
    """
    screen = _Terminal(person=out)
    monkeypatch.setattr(sys, "stdin", _Terminal(answer, person=inp))
    monkeypatch.setattr(sys, "stdout", screen)
    return screen


@pytest.mark.parametrize("answer", ["y\n", "Y\n", " yes \n", "YES\n"])
def test_a_yes_at_the_terminal_shows_the_whole_code_and_writes_it_once(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """The person sees numbered lines, hash and size before the question; then one Operation."""
    proposal_id = _propose(mcp_project)
    screen = _at_terminal(monkeypatch, answer)
    promote_code(proposal_id, "fit_helper", str(mcp_project.project.root))
    assert screen.getvalue() == (
        "1  def f(x):\n2      return x + 1\n"
        f"sha256 {proposal_id}, {len(CODE)} bytes\n"
        "Promote it to procedures/fit_helper.py? [y/N] promoted procedures/fit_helper.py\n"
    )
    assert (mcp_project.project.root / "procedures" / "fit_helper.py").read_text() == CODE
    promote = mcp_project.operations.entries()[-1]
    assert (promote.kind, promote.door, promote.origin) == ("promote_code", "cli", "human")


@pytest.mark.parametrize("answer", ["n\n", "\n", "", "yess\n", "ja\n"])
def test_anything_but_yes_declines_and_says_that_nothing_was_written(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    proposal_id = _propose(mcp_project)
    before = _tree(mcp_project.project.root)
    _at_terminal(monkeypatch, answer)
    with pytest.raises(PromoteRefusedError) as refused:
        promote_code(proposal_id, "fit_helper", str(mcp_project.project.root))
    assert "declined" in refused.value.problem
    assert "nothing was written" in refused.value.next_step
    assert _tree(mcp_project.project.root) == before


@pytest.mark.parametrize(
    ("inp", "out", "yes"), [(False, True, False), (True, False, False), (True, True, True)]
)
def test_without_a_person_on_both_streams_nothing_is_shown_or_written(
    mcp_project: ProjectSession,
    monkeypatch: pytest.MonkeyPatch,
    *,
    inp: bool,
    out: bool,
    yes: bool,
) -> None:
    """A pipe on either side, or an answer given ahead, is refused before the code is read."""
    proposal_id = _propose(mcp_project)
    before = _tree(mcp_project.project.root)
    screen = _at_terminal(monkeypatch, "y\n", inp=inp, out=out)
    with pytest.raises(PromoteRefusedError) as refused:
        promote_code(proposal_id, "fit_helper", str(mcp_project.project.root), yes=yes)
    assert "terminal" in refused.value.problem
    assert "without --yes" in refused.value.next_step
    assert screen.getvalue() == ""
    assert _tree(mcp_project.project.root) == before


@pytest.mark.parametrize("project", [None, ""], ids=["none", "empty"])
def test_a_promote_without_a_project_says_how_to_give_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project: str | None
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    monkeypatch.chdir(tmp_path)
    _at_terminal(monkeypatch, "y\n")
    with pytest.raises(ProjectBindingError) as refused:
        promote_code("0" * 64, "fit_helper", project)
    assert "project" in refused.value.problem
    assert "--project" in refused.value.next_step
