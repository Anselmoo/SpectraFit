"""Hold the workflows of this repository to the rules that keep an upload safe.

A workflow runs with the rights of the repository, and on a pull request with code of a stranger.
The check reads every ``.yml`` and ``.yaml`` file of the workflow folder and refuses:

* ``pinned``: an action or a reusable workflow without its full commit SHA, or without the version
  as a comment behind it; a container as an action; a local action, because its steps are in a file
  that this check does not read (a local reusable workflow is read); an image of ``container`` or
  ``services`` without its SHA-256 digest;
* ``permissions``: anything but ``contents: read`` for the whole file, and a job that asks for a
  right to write other than ``id-token``;
* ``id-token``: ``id-token: write`` in a job that does not upload with the publishing action of
  PyPI, or that does anything beside it. Only downloading the built files and comparing them with
  ``sha256sum --check --strict FILE`` is allowed there. Such a job and its steps may use the keys of
  `UPLOAD_JOB` and `UPLOAD_STEP` alone, so no variable, container, service, other shell or ignored
  failure gets in; of the variables of the file it may see those of `HARMLESS_ENV`, and the default
  shell is ``bash`` or none;
* ``secret``: any secret except the automatic token, handing secrets on to another workflow, and a
  password for the publishing action, literal or not, because the identity token takes its place;
* ``trigger``: the events of `REFUSED_EVENTS`;
* ``run``: an expression ``${{ ... }}`` in a script or in a ``shell``, whatever it reads. A script
  gets every value through ``env``, so that a name chosen by a stranger never becomes a command;
* ``checkout``: a checkout without ``persist-credentials: false``;
* ``extra-index``: a second place for packages beside the first: ``--extra-index-url`` in every
  length that pip accepts, ``--index`` and ``--find-links`` with an address, and the variables that
  mean the same. ``--index pypi``, ``--extra docs`` and ``--find-links dist`` are harmless;
* ``host``: an address outside `PUBLIC_HOSTS`, and every host that the
  ``[[tool.uv.index]]`` tables of the project file name;
* ``unreadable``: a file that is no workflow.

One file is held to its content instead: `ACCEPTED` names it with its SHA-256 digest. The review of
pull requests starts on comments, writes comments and signs in to its service, which the rules above
refuse for everything else. Any change of it is checked by the rules again.

What it cannot see: what a pinned action does, what a script of the repository does, and the
settings of the repository, such as who must approve an environment. It does not ask where a
download beside an upload takes its files from, nor that they are compared before the upload. A
second index stays unseen when a script reads it from a variable or a file, or behind the short
option ``-f``, which is ``--find-links`` for pip and something harmless for curl and many others.

Usage: ``python -m tools.check_workflows [--project FILE] [FOLDER]``, by default
``.github/workflows`` and ``pyproject.toml``. Without a workflow file it says so and passes, until
`NAMED_REQUIRED` is switched on. Exit codes: 0 clean, 1 a finding.
"""

import argparse
import hashlib
import re
import sys
import tomllib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

type Node = str | list[Node] | dict[str, Node]
"""A value of a workflow file. Every scalar is read as text, so ``on`` and ``false`` stay words."""

_NODE: Final[TypeAdapter[Node]] = TypeAdapter(Node)

type Rule = Literal[
    "pinned",
    "permissions",
    "id-token",
    "secret",
    "trigger",
    "run",
    "checkout",
    "extra-index",
    "host",
    "unreadable",
    "missing",
]
"""The rules of the module docstring, and ``missing`` for a named file that is not there."""

NAMED: Final = ("tests.yml", "testpypi-dev.yml", "release.yml", "review.yml")
"""The workflows of the repository."""

ACCEPTED: Final = {
    "review.yml": "52b768ebda3f4c079f23f70e2cf0d45d369c7735f1b6f4338a32aa9b27430254",
}
"""Files accepted as they are, each by the SHA-256 digest of its bytes."""

NAMED_REQUIRED: Final[bool] = True
"""Whether each file of `NAMED` must exist."""

FOLDER: Final = Path(".github/workflows")
"""Where GitHub reads workflows."""

PUBLIC_HOSTS: Final = frozenset(
    {
        "api.github.com",
        "docs.astral.sh",
        "docs.github.com",
        "docs.pypi.org",
        "files.pythonhosted.org",
        "github.com",
        "pypi.org",
        "test-files.pythonhosted.org",
        "test.pypi.org",
        "upload.pypi.org",
    }
)
"""The only hosts a workflow may name in an address."""

PUBLISH: Final = "pypa/gh-action-pypi-publish"
"""The action that uploads; only a job with it may ask for an identity token."""

REFUSED_EVENTS: Final = {
    "pull_request_target": "pull_request_target runs with the rights of the repository",
    "workflow_run": "workflow_run gives the work of a stranger the rights of the repository",
    "issue_comment": "issue_comment lets anybody who can comment start a run with its rights",
    "release": "a published release must not start a workflow; the tag does",
}
"""The events that must not start a workflow, each with its reason."""

HARMLESS_ENV: Final = frozenset({"NODE_VERSION", "UV_VERSION"})
"""Variables of a whole file that may reach a job with an identity token; no program there reads
them."""

UPLOAD_JOB: Final = frozenset(
    {
        "concurrency",
        "defaults",
        "environment",
        "if",
        "name",
        "needs",
        "permissions",
        "runs-on",
        "steps",
        "timeout-minutes",
        "uses",
    }
)
"""The keys of a job with an identity token. ``defaults`` and ``uses`` have rules of their own."""

UPLOAD_STEP: Final = frozenset({"id", "inputs", "name", "run", "shell", "timeout-minutes", "uses"})
"""The keys of its steps, ``with`` under the name of its field. ``shell`` has a rule of its own."""

_DOWNLOAD: Final = "actions/download-artifact"
_CHECKOUT: Final = "actions/checkout"
_PINNED: Final = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")
_LOCAL_WORKFLOW: Final = re.compile(r"\./\.github/workflows/[\w.-]+\.ya?ml")
_VERSION_BEHIND: Final = re.compile(r"[\"']?\s+#\s*v\d+(?:\.\d+)*\s*\Z")
_SUM_CHECK: Final = re.compile(r"sha256sum --check --strict [\w./][\w./-]*")
_IMAGE: Final = re.compile(r"[\w./:-]+@sha256:[0-9a-f]{64}")
_EXPRESSION: Final = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
_SECRET: Final = re.compile(r"\bsecrets\b(?!\s*\.\s*GITHUB_TOKEN\b)", re.IGNORECASE)
_EXTRA_INDEX: Final = re.compile(
    r"--extra-i|extra[-_]index[-_]url|\b(?:UV_INDEX|(?:UV|PIP)_FIND_LINKS)\b"
    r"|--(?:extra|index|fi(?:n(?:d(?:-[a-z]*)?)?)?)(?:\s+|=)[\"']?(?:[\w.-]+=)?[a-z][a-z0-9+.-]*://",
    re.IGNORECASE,
)
_CONTINUED: Final = re.compile(r"\\\r?\n")
_ADDRESS: Final = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s\"'<>]+", re.IGNORECASE)


class Finding(BaseModel):
    """One broken rule.

    Attributes:
        file (str): The name of the workflow file.
        rule (Rule): The rule.
        text (str): What is wrong; a host is not repeated.
    """

    model_config = ConfigDict(frozen=True)

    file: str
    rule: Rule
    text: str


class ScriptDefaults(BaseModel):
    """How the scripts of a job or a file run; other keys are kept by name.

    Attributes:
        shell (str | None): The shell.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    shell: str | None = None


class Defaults(BaseModel):
    """The table ``defaults``.

    Attributes:
        run (ScriptDefaults): How scripts run.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    run: ScriptDefaults = ScriptDefaults()


class Step(BaseModel):
    """One step of a job; the names of other keys are kept.

    Attributes:
        uses (str | None): The action.
        run (str | None): The script.
        shell (str | None): What runs the script.
        inputs (dict[str, Node]): The table ``with``.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    uses: str | None = None
    run: str | None = None
    shell: str | None = None
    inputs: dict[str, Node] = Field(default={}, alias="with")


class Job(BaseModel):
    """One job of a workflow; the names of other keys are kept.

    Attributes:
        uses (str | None): The reusable workflow it calls instead of steps.
        permissions (Node | None): Its rights; None when it takes those of the file.
        secrets (Node | None): What it hands on to a reusable workflow.
        defaults (Defaults): How its scripts run.
        container (Node | None): The container its steps run in.
        services (Node | None): The containers beside it, by name.
        steps (tuple[Step, ...]): The steps.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    uses: str | None = None
    permissions: Node | None = None
    secrets: Node | None = None
    defaults: Defaults = Defaults()
    container: Node | None = None
    services: Node | None = None
    steps: tuple[Step, ...] = ()


class Workflow(BaseModel):
    """The parts of a workflow file that the rules read.

    Attributes:
        on (str | tuple[str, ...] | dict[str, Node]): The events that start it.
        permissions (Node | None): The rights of every job without its own.
        env (Node | None): The variables of every job.
        defaults (Defaults): How the scripts of every job run.
        jobs (dict[str, Job]): The jobs.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    on: str | tuple[str, ...] | dict[str, Node]
    permissions: Node | None = None
    env: Node | None = None
    defaults: Defaults = Defaults()
    jobs: dict[str, Job] = Field(min_length=1)


class _Index(BaseModel):
    """One package index of a project file.

    Attributes:
        url (str): Its address.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    url: str


class _Uv(BaseModel):
    """The table of uv.

    Attributes:
        index (tuple[_Index, ...]): The indexes.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    index: tuple[_Index, ...] = ()


class _Tools(BaseModel):
    """The tool tables of a project file.

    Attributes:
        uv (_Uv): The table of uv.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    uv: _Uv = _Uv()


class _Project(BaseModel):
    """The part of a project file that names package servers.

    Attributes:
        tool (_Tools): The tool tables.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    tool: _Tools = _Tools()


type Broken = Iterator[tuple[Rule, str]]
"""The findings of one rule, before the name of the file stands with them."""


def _texts(node: Node) -> Iterator[str]:
    """Walk through every key and every scalar of a value.

    Yields:
        str: Each text.
    """
    match node:
        case str():
            yield node
        case list():
            for item in node:
                yield from _texts(item)
        case dict():
            for key, value in node.items():
                yield key
                yield from _texts(value)


def _conditions(node: Node) -> Iterator[str]:
    """Walk through the values of every key ``if``, which are expressions without brackets.

    Yields:
        str: Each condition.
    """
    match node:
        case list():
            for item in node:
                yield from _conditions(item)
        case dict():
            for key, value in node.items():
                if key == "if" and isinstance(value, str):
                    yield value
                yield from _conditions(value)
        case _:
            return


def _action(uses: str) -> str:
    """Give the name of an action without its version, in small letters as GitHub compares it.

    Returns:
        str: The name.
    """
    return uses.partition("@")[0].lower()


def _input(step: Step, name: str) -> Node | None:
    """Give what an action gets under a name, which GitHub compares without its capitals.

    Returns:
        Node | None: The value; None when it is not given.
    """
    return next((value for key, value in step.inputs.items() if key.lower() == name), None)


def _pinned(workflow: Workflow, text: str) -> Broken:
    """Check the version of every action and reusable workflow.

    Yields:
        tuple[Rule, str]: One finding per action that breaks the rule.
    """
    called = [job.uses for job in workflow.jobs.values() if job.uses is not None]
    steps = [
        step.uses for job in workflow.jobs.values() for step in job.steps if step.uses is not None
    ]
    for uses in dict.fromkeys([*called, *steps]):
        if uses in called and _LOCAL_WORKFLOW.fullmatch(uses):
            continue
        if _PINNED.fullmatch(uses) is None:
            yield "pinned", f"{uses!r} is not pinned to a full commit SHA of a public action"
            continue
        behind = [line.partition(uses)[2] for line in text.splitlines() if uses in line]
        if not behind or not all(_VERSION_BEHIND.match(rest) for rest in behind):
            yield "pinned", f"{uses!r} has no version as a comment behind it"


def _permissions(workflow: Workflow) -> Broken:
    """Check the rights of the file and of each job.

    Yields:
        tuple[Rule, str]: One finding per place that asks for more.
    """
    if workflow.permissions != {"contents": "read"}:
        yield "permissions", "the file needs 'permissions: contents: read' on top and nothing else"
    for name, job in workflow.jobs.items():
        if job.permissions is None or job.permissions == "":
            continue
        if not isinstance(job.permissions, dict):
            yield "permissions", f"job {name}: the rights must be named one by one"
            continue
        for right, level in job.permissions.items():
            if level not in {"read", "none"} and (right, level) != ("id-token", "write"):
                yield "permissions", f"job {name}: '{right}: {level}' is not allowed"


def _images(workflow: Workflow) -> Broken:
    """Check that every container of a job is named by its digest.

    Yields:
        tuple[Rule, str]: One finding per job with another image.
    """
    for name, job in workflow.jobs.items():
        beside = job.services if isinstance(job.services, dict) else {"": job.services}
        used = [node for node in (job.container, *beside.values()) if node is not None]
        images = [node.get("image") if isinstance(node, dict) else node for node in used]
        if any(not isinstance(image, str) or not _IMAGE.fullmatch(image) for image in images):
            yield "pinned", f"job {name}: an image is not pinned to its SHA-256 digest"


def _plain_bash(defaults: Defaults) -> bool:
    """Tell whether scripts run in ``bash`` and in the folder of the job.

    Returns:
        bool: True when nothing else is set.
    """
    return defaults.run.model_fields_set <= {"shell"} and defaults.run.shell in {None, "bash"}


def _id_token(workflow: Workflow) -> Broken:
    """Check that a job with an identity token uploads and does nothing else.

    Yields:
        tuple[Rule, str]: One finding per thing it does beside the upload, or that reaches into it.
    """
    holders = {
        name: job
        for name, job in workflow.jobs.items()
        if isinstance(job.permissions, dict) and job.permissions.get("id-token") == "write"
    }
    env = workflow.env
    if holders and env is not None and not (isinstance(env, dict) and env.keys() <= HARMLESS_ENV):
        yield "id-token", "a variable of the whole file reaches the job that uploads"
    if holders and not _plain_bash(workflow.defaults):
        yield "id-token", "the scripts of the whole file, so of the upload too, need plain bash"
    for name, job in holders.items():
        for key in sorted(job.model_fields_set - UPLOAD_JOB):
            yield "id-token", f"job {name}: '{key}' is not allowed in a job that uploads"
        if not _plain_bash(job.defaults):
            yield "id-token", f"job {name}: its scripts need plain bash"
        if PUBLISH not in {_action(step.uses) for step in job.steps if step.uses is not None}:
            yield "id-token", f"job {name}: it has an identity token and uploads nothing"
        for step in job.steps:
            yield from _upload_step(name, step)


def _upload_step(name: str, step: Step) -> Broken:
    """Check one step of a job with an identity token.

    Args:
        name (str): The job.
        step (Step): The step.

    Yields:
        tuple[Rule, str]: One finding per thing that does not belong to an upload.
    """
    for key in sorted(step.model_fields_set - UPLOAD_STEP):
        yield "id-token", f"job {name}: '{key}' is not allowed in a step beside the upload"
    if step.shell not in {None, "bash"}:
        yield "id-token", f"job {name}: a step beside the upload needs plain bash"
    if step.uses is not None and _action(step.uses) not in {PUBLISH, _DOWNLOAD}:
        yield "id-token", f"job {name}: {step.uses!r} must not run beside the upload"
    commands = [line.strip() for line in (step.run or "").splitlines() if line.strip()]
    if any(_SUM_CHECK.fullmatch(line) is None for line in commands):
        yield "id-token", f"job {name}: a script must not run beside the upload"


def _secrets(workflow: Workflow, whole: Node) -> Broken:
    """Check that no secret but the automatic token is read or handed on, and no password is used.

    Yields:
        tuple[Rule, str]: One finding per kind of use.
    """
    read = [part for text in _texts(whole) for part in _EXPRESSION.findall(text)]
    if any(_SECRET.search(part) for part in (*read, *_conditions(whole))):
        yield "secret", "it reads a secret other than the automatic token"
    for name, job in workflow.jobs.items():
        if job.secrets is not None:
            yield "secret", f"job {name}: it hands secrets on to another workflow"
        for step in job.steps:
            uploads = step.uses is not None and _action(step.uses) == PUBLISH
            if uploads and _input(step, "password") is not None:
                yield "secret", f"job {name}: the upload takes a password, not the identity token"


def _trigger(workflow: Workflow) -> Broken:
    """Check the events that start the workflow.

    Yields:
        tuple[Rule, str]: One finding per refused event.
    """
    events = (workflow.on,) if isinstance(workflow.on, str) else tuple(workflow.on)
    for event, why in REFUSED_EVENTS.items():
        if event in events:
            yield "trigger", why


def _steps(workflow: Workflow) -> Broken:
    """Check the scripts, what runs them, and the checkouts.

    Yields:
        tuple[Rule, str]: One finding per place that breaks a rule.
    """
    if "${{" in (workflow.defaults.run.shell or ""):
        yield "run", "an expression chooses the shell of every script"
    for name, job in workflow.jobs.items():
        if "${{" in (job.defaults.run.shell or ""):
            yield "run", f"job {name}: an expression chooses the shell of its scripts"
        for step in job.steps:
            parts = (step.run, step.shell, _input(step, "script"))
            if any("${{" in part for part in parts if isinstance(part, str)):
                yield "run", f"job {name}: an expression stands in a script; pass it through env"
            if (
                step.uses is not None
                and _action(step.uses) == _CHECKOUT
                and step.inputs.get("persist-credentials") != "false"
            ):
                yield "checkout", f"job {name}: a checkout needs 'persist-credentials: false'"


def _addresses(whole: Node, text: str, hosts: Sequence[str]) -> Broken:
    """Check the package indexes and the hosts, those in comments included.

    Yields:
        tuple[Rule, str]: One finding per rule that is broken.
    """
    if any(_EXTRA_INDEX.search(_CONTINUED.sub(" ", part)) for part in _texts(whole)):
        yield "extra-index", "a second index lets anybody answer for a missing package"
    try:
        named = {urlsplit(address).hostname for address in _ADDRESS.findall(text)}
    except ValueError:
        named = {None}
    private = any(host in text.lower() for host in hosts)
    if private or not named <= PUBLIC_HOSTS:
        yield "host", "it names a host that is not on the list of public hosts"


def read_yaml(text: str) -> Node:
    """Read a workflow file, every scalar as text.

    Args:
        text (str): Its content.

    Returns:
        Node: The whole document.
    """
    return _NODE.validate_python(yaml.BaseLoader(text).get_single_data())


def check_text(file: str, text: str, hosts: Sequence[str] = ()) -> tuple[Finding, ...]:
    """Check one workflow.

    Args:
        file (str): Its name, for the findings.
        text (str): Its content.
        hosts (Sequence[str]): Hosts that must not appear, in small letters.

    Returns:
        tuple[Finding, ...]: The broken rules; empty when it is clean.
    """
    try:
        whole = read_yaml(text)
        workflow = Workflow.model_validate(whole)
    except (yaml.YAMLError, ValidationError) as error:
        problem = f"it cannot be read as a workflow ({type(error).__name__})"
        return (Finding(file=file, rule="unreadable", text=problem),)
    broken = (
        *_pinned(workflow, text),
        *_images(workflow),
        *_permissions(workflow),
        *_id_token(workflow),
        *_secrets(workflow, whole),
        *_trigger(workflow),
        *_steps(workflow),
        *_addresses(whole, text, hosts),
    )
    return tuple(Finding(file=file, rule=rule, text=what) for rule, what in broken)


def index_hosts(project: Path) -> tuple[str, ...]:
    """Read the hosts of the package indexes that a project file names.

    Args:
        project (Path): The ``pyproject.toml``.

    Returns:
        tuple[str, ...]: The hosts outside `PUBLIC_HOSTS`, sorted; empty without a file.
    """
    if not project.is_file():
        return ()
    found = _Project.model_validate(tomllib.loads(project.read_text(encoding="utf-8")))
    hosts = {urlsplit(index.url).hostname or "" for index in found.tool.uv.index}
    return tuple(sorted(hosts - PUBLIC_HOSTS - {""}))


def workflow_files(folder: Path) -> tuple[Path, ...]:
    """List the files GitHub would read as workflows.

    Args:
        folder (Path): The workflow folder.

    Returns:
        tuple[Path, ...]: The files, sorted; empty without the folder.
    """
    return tuple(sorted(path for path in folder.glob("*") if path.suffix in {".yml", ".yaml"}))


def missing_files(folder: Path, names: Sequence[str] = NAMED) -> tuple[str, ...]:
    """Name the workflows that should exist and do not.

    Args:
        folder (Path): The workflow folder.
        names (Sequence[str]): The file names.

    Returns:
        tuple[str, ...]: The missing ones in the order given.
    """
    return tuple(name for name in names if not (folder / name).is_file())


def is_accepted(path: Path) -> bool:
    """Tell whether a file is one of `ACCEPTED`, byte for byte.

    Args:
        path (Path): The workflow file.

    Returns:
        bool: Whether its name and its content are the accepted ones.
    """
    return ACCEPTED.get(path.name) == hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str], *, required: bool = NAMED_REQUIRED) -> int:
    """Check a folder of workflows and print each finding.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.
        required (bool): Whether each file of `NAMED` must exist.

    Returns:
        int: 0 when clean, 1 on a finding.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.check_workflows", description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    options = parser.parse_args(argv)
    hosts = index_hosts(options.project)
    files = workflow_files(options.folder)
    found = [
        finding
        for path in files
        if not is_accepted(path)
        for finding in check_text(path.name, path.read_text(encoding="utf-8"), hosts)
    ]
    if required:
        found += [
            Finding(file=name, rule="missing", text="the file does not exist")
            for name in missing_files(options.folder)
        ]
    for finding in found:
        print(f"{finding.file}: {finding.rule}: {finding.text}")
    if files:
        print(f"{len(files)} workflow files, {len(found)} findings")
    else:
        print(f"no workflow file in {options.folder.as_posix()}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
