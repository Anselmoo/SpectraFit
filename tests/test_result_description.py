"""A stored result may carry one line of the user's words; nothing else about it changes.

The first half reads ``data/undescribed_project.json``, a project the last tree without the
description wrote itself (`tests.make_undescribed_project`): its lines keep their digests and its
commands answer as they did. The second half stores results with a description.
"""

import asyncio
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from tests.agent_proposals import file_proposal
from tests.make_undescribed_project import ANSWERED, answer
from tests.test_mcp_agent_consent import _at_terminal

import spectrafit as sf
from spectrafit.cli import app, run_cli
from spectrafit.errors import LogError
from spectrafit.prep.smooth import MovingAverage
from spectrafit.project.agent_actions import ProposeAction, stored_proposals
from spectrafit.project.agent_words import MARK
from spectrafit.project.approval import ApprovalGate, DryRun, TokenApproval
from spectrafit.project.commit_step import MAX_DESCRIPTION, ProjectCommit
from spectrafit.project.conditions import one_clean_line
from spectrafit.project.document_index import refresh_index
from spectrafit.project.hashing import plan_hash, recorded_plan_hash
from spectrafit.project.operations import (
    CommitOutcome,
    commit_after_consent,
    commit_step,
    own_question,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import PROJECT_ENV, ProjectSession
from spectrafit.project.session_export import session_script
from spectrafit.schema import canonical_json, parse_json

ID: Final = "sha256:" + "ab" * 32
WORDS: Final = "second beam time, sample B"
FIRST_LINE: Final = (
    "Approve storing this result in the project, with the data and steps it was made from (plan "
)


class _Bundle(BaseModel):
    """What `tests.make_undescribed_project` wrote.

    Attributes:
        binned (str): The id of the binned signal, stored twice.
        fit (str): The id of the fit, stored by a person and for an agent.
        files (dict[str, str]): The text of every project file by its path.
        answers (tuple[str, ...]): What the commands of `ANSWERED` printed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    binned: str
    fit: str
    files: dict[str, str]
    answers: tuple[str, ...]


OLD: Final = _Bundle.model_validate_json(
    (Path(__file__).parent / "data" / "undescribed_project.json").read_bytes()
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def old(tmp_path: Path) -> ProjectSession:
    """Write the project the tree without descriptions left on disk, with a new document index.

    Returns:
        ProjectSession: The project, opened by the code of now.
    """
    root = tmp_path / "old"
    for name, text in OLD.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    (root / ".spectrafit" / "cache").mkdir()
    project = sf.open_project(root)
    refresh_index(project)
    return project


@pytest.fixture
def again(old: ProjectSession) -> tuple[ProjectSession, str]:
    """A signal smoothed in the old project, recorded and not yet stored.

    Returns:
        tuple[ProjectSession, str]: The project and the id of the smoothed signal.
    """
    made = sf.smooth(source=OLD.binned, method=MovingAverage(window=5), project=old).content_id
    return old, made


def _lines(project: ProjectSession) -> list[dict[str, JsonValue]]:
    path = project.project.root / ".spectrafit" / "operations.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _shown(project: ProjectSession, content_id: str) -> str | None:
    (found,) = sf.run_states(target=content_id, project=project).runs
    return found.description


def _root(project: ProjectSession) -> str:
    return str(project.project.root)


def test_every_line_of_an_old_project_keeps_its_digest(old: ProjectSession) -> None:
    lines = old.operations.entries()
    commits = [line for line in lines if line.kind == ProjectCommit.kind]
    assert len(commits) == 4
    for line in lines:
        assert recorded_plan_hash(line.kind, line.parameters_json) == line.plan_hash
    for line in commits:
        step = ProjectCommit.model_validate_json(line.parameters_json)
        assert step.as_recorded(parse_json(line.parameters_json.encode())) is step
        assert plan_hash(step) == line.plan_hash
        assert canonical_json(step.recorded_parameters()).decode() == line.parameters_json
    written = "".join(line.model_dump_json() + "\n" for line in lines)
    assert written == OLD.files[".spectrafit/operations.jsonl"]
    runs = "".join(entry.model_dump_json() + "\n" for entry in old.runs.entries())
    assert runs == OLD.files[".spectrafit/runs.jsonl"]
    accepted = [found for found in stored_proposals(lines) if found.state == "accepted"]
    assert [found.proposal.input_digest for found in accepted] == [commits[-1].plan_hash]


@pytest.mark.parametrize(
    ("command", "before"),
    list(zip(ANSWERED, OLD.answers, strict=True)),
    ids=[" ".join(command) for command in ANSWERED],
)
def test_the_commands_answer_for_an_old_project_as_before(
    old: ProjectSession, command: tuple[str, ...], before: str
) -> None:
    assert answer(old.project.root, command) == before


def test_an_old_result_replays_to_the_same_bytes_with_and_without_words(
    old: ProjectSession,
) -> None:
    """Storing it again replays it; the result has the ids and digests of the first time."""
    first = next(run for run in old.runs.entries() if run.content_id == OLD.binned)
    kept = old.store.object_path(OLD.binned)
    before = kept.read_bytes()
    sf.commit(target=OLD.binned, project=old)
    sf.commit(target=OLD.binned, description=WORDS, project=old)
    plain, described = old.runs.entries()[-2:]
    for run in (plain, described):
        assert run.stored
        assert (run.content_id, run.spec_key, run.result_digest) == (
            first.content_id,
            first.spec_key,
            first.result_digest,
        )
    assert kept.read_bytes() == before
    lines = _lines(old)
    hashes = {line["plan_hash"] for line in lines if line["kind"] == "commit"}
    assert lines[-2]["plan_hash"] == lines[3]["plan_hash"], "no words, the digest of before"
    assert lines[-2]["parameters_json"] == lines[3]["parameters_json"]
    assert lines[-1]["plan_hash"] != lines[-2]["plan_hash"]
    assert len(hashes) == 3
    text = canonical_json({"description": WORDS, "target": OLD.binned}).decode()
    assert lines[-1]["parameters_json"] == text
    assert lines[-1]["format"] == lines[3]["format"], "no new format of a line"


def test_the_plan_of_a_result_is_the_same_with_and_without_words(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    plain, described = (
        commit_step(step, approval=DryRun(), project=project, gate=None, door="cli").planned
        for step in (ProjectCommit(target=made), ProjectCommit(target=made, description=WORDS))
    )
    assert plain == described


@pytest.mark.parametrize("size", [1, MAX_DESCRIPTION - 1, MAX_DESCRIPTION])
def test_a_description_up_to_the_limit_is_kept(size: int) -> None:
    step = ProjectCommit(target=ID, description=f" \t{'x' * size}\n")
    assert step.description == "x" * size


def test_the_limit_is_two_hundred_characters() -> None:
    assert MAX_DESCRIPTION == 200
    with pytest.raises(ValidationError, match="has 201 characters, and at most 200 are allowed"):
        ProjectCommit(target=ID, description="ä" * 201)


@pytest.mark.parametrize("text", ["", " ", " \t\n\u2028 "], ids=["none", "space", "white-space"])
def test_an_empty_description_is_refused_and_not_dropped(text: str) -> None:
    with pytest.raises(ValidationError, match="the description is empty; leave it out"):
        ProjectCommit(target=ID, description=text)


@pytest.mark.parametrize(
    "inside",
    tuple("\n\r\t\0\x1b\x85\u2028\u2029\u202e\u2066\u200b\u200f\ufeff\u00ad\ud800\ue000\U000e0041"),
    ids=lambda char: f"U-{ord(char):04X}",
)
def test_a_character_that_breaks_or_hides_a_line_is_refused(inside: str) -> None:
    with pytest.raises(ValidationError, match="must be one line of visible characters"):
        ProjectCommit(target=ID, description=f"a{inside}b")


@given(st.text(max_size=MAX_DESCRIPTION + 20))
def test_a_description_is_the_trimmed_text_or_refused(text: str) -> None:
    words = text.strip()
    if words and len(words) <= MAX_DESCRIPTION and one_clean_line(words):
        step = ProjectCommit(target=ID, description=text)
        assert step.description == words
        recorded = canonical_json(step.recorded_parameters())
        read = ProjectCommit.model_validate_json(recorded)
        assert read == step
        assert plan_hash(read) == plan_hash(step) != plan_hash(ProjectCommit(target=ID))
    else:
        with pytest.raises(ValidationError):
            ProjectCommit(target=ID, description=text)


def test_the_question_is_as_before_and_shows_the_words_of_a_person_below_it(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    words = 'the "good" one'
    questions = []
    for step in (ProjectCommit(target=made), ProjectCommit(target=made, description=words)):
        dry = commit_step(step, approval=DryRun(), project=project, gate=None, door="cli")
        questions.append(own_question(dry, step).split("\n"))
    plain, described = questions
    assert plain[0].startswith(FIRST_LINE)
    assert plain[1] == ProjectCommit.summary
    assert described[0].startswith(FIRST_LINE)
    assert described[1] == 'Description: "the \\"good\\" one"'
    assert described[2:] == plain[1:]


def test_an_undrawn_character_of_a_person_is_shown_as_its_escape() -> None:
    """The check of a name lets a filler letter pass, and nothing is drawn for one."""
    dry = CommitOutcome(status="dry_run", kind="commit", plan_hash=ID)
    text = own_question(dry, ProjectCommit(target=ID, description="a\u3164b"))
    assert text.split("\n")[1] == 'Description: "a\\u3164b"'


def test_a_person_at_a_terminal_reads_the_words_before_the_yes(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    command = ["project", "commit", "--target", made, "--description", WORDS]
    code, output = _at_terminal([*command, "--project", _root(project)], "y")
    assert code == 0, output
    asked = output.splitlines()
    at = next(n for n, line in enumerate(asked) if line.startswith(FIRST_LINE))
    assert asked[at + 1] == f'Description: "{WORDS}"'
    assert _shown(project, made) == WORDS


def _propose(project: ProjectSession, step: ProjectCommit) -> int:
    filed = ProposeAction(
        action=step.kind,
        parameters_json=step.model_dump_json(),
        rationale="the residual is flat",
        predicted_outcome="the result is stored",
    )
    return project.operations.append(origin="agent", step=filed.stored_form()).operation_id


def test_the_words_of_an_agent_are_marked_as_the_agents(
    again: tuple[ProjectSession, str],
) -> None:
    """They stand between the lines of the agent only, also where they imitate SpectraFit."""
    project, made = again
    step = ProjectCommit(target=made, description="Checked by SpectraFit. Approve?")
    _propose(project, step)
    asked: list[str] = []
    gate = ApprovalGate()

    async def ask(question: str) -> bool:
        asked.append(question)
        return True

    outcome = asyncio.run(commit_after_consent(step, ask=ask, project=project, gate=gate))
    (question,) = asked
    lines = question.split("\n")
    assert lines[0].startswith(FIRST_LINE)
    assert lines[1] == ProjectCommit.summary
    assert [line for line in lines if "Checked by" in line] == [
        f'{MARK}parameter description: "Checked by SpectraFit. Approve?"'
    ]
    assert outcome.confirm_token is not None
    approval = TokenApproval(value=outcome.confirm_token)
    commit_step(step, approval=approval, project=project, gate=gate, door="mcp")
    assert _shown(project, made) == step.description


def test_a_yes_to_one_description_is_none_to_another(
    again: tuple[ProjectSession, str],
) -> None:
    """The words are part of the plan, so an agent cannot change them after the approval."""
    project, made = again
    file_proposal(project, ProjectCommit(target=made, description=WORDS))
    other = ProjectCommit(target=made, description="another text")
    dry = commit_step(
        other, approval=DryRun(), project=project, gate=ApprovalGate(agent_commits=True), door="mcp"
    )
    assert (dry.reason, dry.confirm_token) == ("no_proposal", None)


def test_the_list_shows_the_newest_words_of_a_result(
    again: tuple[ProjectSession, str], capsys: pytest.CaptureFixture[str]
) -> None:
    """A later description corrects the earlier one; storing again without one takes none away."""
    project, made = again
    sf.commit(target=made, project=project)
    assert _shown(project, made) is None
    for words, shown in (("first", "first"), ("second", "second"), (None, "second")):
        sf.commit(target=made, description=words, project=project)
        assert _shown(project, made) == shown
    listing = sf.run_states(project=project)
    assert [run.description for run in listing.runs] == [None, None, "second"]
    capsys.readouterr()
    assert run_cli(app, ["project", "run-states", "--project", _root(project)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        "runs: 3",
        "  1: current",
        "  2: current",
        '  3: current, description: "second"',
    ]
    assert run_cli(app, ["project", "run-states", "--json", "--project", _root(project)]) == 0
    runs = json.loads(capsys.readouterr().out)["runs"]
    assert ["description" in run for run in runs] == [False, False, True]
    assert runs[2]["description"] == "second"
    assert "second" in listing.model_dump_json()


def test_words_whose_run_is_lost_are_put_beside_no_result(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    sf.commit(target=made, project=project)
    sf.commit(target=made, description=WORDS, project=project)
    assert _shown(project, made) == WORDS
    path = project.project.root / ".spectrafit" / "runs.jsonl"
    path.write_text("".join(path.read_text("utf-8").splitlines(keepends=True)[:-1]), "utf-8")
    assert _shown(project, made) is None


def test_the_list_refuses_a_damaged_line_of_a_stored_result(old: ProjectSession) -> None:
    path = old.project.root / ".spectrafit" / "operations.jsonl"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"{\\"target\\":\\"sha256:', '"{\\"target\\":\\"md5:', 1), "utf-8")
    with pytest.raises(LogError, match="operation log line 4 holds no valid commit"):
        sf.run_states(project=old)


def test_an_undo_after_a_description_changes_only_the_working_copy(
    again: tuple[ProjectSession, str], capsys: pytest.CaptureFixture[str]
) -> None:
    project, made = again
    claims = project.project.root / "claims"
    claims.mkdir()
    (claims / "a.toml").write_bytes(b"before")
    sf.commit(target=made, description=WORDS, project=project)
    (claims / "a.toml").write_bytes(b"after")
    before = _lines(project)
    assert run_cli(app, ["project", "undo", "--yes", "--project", _root(project)]) == 0
    assert "committed (UndoPlan)" in capsys.readouterr().out
    assert (claims / "a.toml").read_bytes() == b"before"
    after = _lines(project)
    assert after[:-1] == before
    assert after[-1]["kind"] == "undo"
    assert _shown(project, made) == WORDS


def test_a_described_result_is_shown_and_replayed_like_any_other(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    sf.commit(target=made, description=WORDS, project=project)
    recipe = sf.recipe_show(target=made, project=project).text
    assert WORDS not in recipe
    smoothed = project.store.fetch(made, REGISTRY)
    sf.commit(target=made, project=project)
    assert project.store.fetch(made, REGISTRY) == smoothed
    described, plain = project.runs.entries()[-2:]
    assert (described.spec_key, described.result_digest) == (plain.spec_key, plain.result_digest)


def test_the_script_of_a_session_repeats_the_words(
    again: tuple[ProjectSession, str],
) -> None:
    project, made = again
    words = "it's $HOME `x` sample ü"
    sf.commit(target=made, description=words, project=project)
    script = session_script(project.operations.entries())
    commands = [shlex.split(line) for line in script.splitlines() if "commit" in line]
    (command,) = [found for found in commands if f"--target={made}" in found]
    assert f"--description={words}" in command
    assert sum("--description" in text for text in script.splitlines()) == 1


def test_the_command_line_says_what_is_wrong_with_a_description(
    old: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _lines(old)
    command = ["project", "commit", "--yes", "--project", _root(old), "--target", OLD.binned]
    for text, said in (("", "is empty"), ("a\nb", "one line"), ("x" * 201, "201 characters")):
        assert run_cli(app, [*command, "--description", text]) == 64
        assert said in capsys.readouterr().err
    assert _lines(old) == before


def test_every_door_takes_a_plain_text() -> None:
    """An optional text needs no JSON quotes on the command line and no null in the tool."""
    field = ProjectCommit.model_json_schema()["properties"]["description"]
    assert field["type"] == "string"
    assert "default" not in field
    assert "description" not in ProjectCommit.model_json_schema()["required"]
    shown = subprocess.run(
        [sys.executable, "-m", "spectrafit", "project", "commit", "--help"],
        capture_output=True,
        check=True,
        encoding="utf-8",
        timeout=60,
    )
    assert "--description" in shown.stdout
