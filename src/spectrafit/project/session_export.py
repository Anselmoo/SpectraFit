"""The committed steps of a project as a script of ``sf`` commands.

`session_script` writes one command per committed step of the operation log, in log order, with
every parameter as recorded, so the session an agent made is repeated by the CLI alone: in a
folder that holds the same raw files and no ``.spectrafit``, ``sh session.sh <folder>`` makes the
folder a project and commits the same steps as a human. Nothing in the script needs an MCP
client, an agent or a proposal. A line with the old names of the solver options gives a command
with the present names.

Left out, and said so in a comment of the script, are the steps on agent code: the log never
holds the code, and only a human promotes it. The lines that propose or reject an agent action
are left out too, because a human's commit needs no proposal. So is an undo: it changes only the
working copy (``datasets/*.toml``, ``claims/*.toml``), which the script does not hold. So is a tick
of ``sf watch``: it lists the files whose reads, fits and commits have lines of their own. So is a
QC decision or its withdrawal: it changes no result, and no command records one. The annotation log
of the project is no step either; `SessionExport` writes it as comment lines at the end of the
script.

A signal that code put into the object store without a read has no line in the log: the script
stops at the first step that needs it, because the fresh project does not hold it. It also stops at
a recorded fit that this version refuses, such as one that ended with a tied parameter outside its
limits.
"""

import shlex
from typing import ClassVar, Final, override

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from spectrafit.errors import LogError, SpectraFitError
from spectrafit.project.agent_actions import needs_proposal
from spectrafit.project.annotation_export import with_log_comments
from spectrafit.project.annotations import DecideQc, WithdrawQc
from spectrafit.project.claim_ledger import SelectClaim
from spectrafit.project.operation_log import Operation
from spectrafit.project.recipe import step_class, under_current_names
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.project.undo import Undo
from spectrafit.project.watch import WATCH_TICK_KIND
from spectrafit.schema import canonical_json
from spectrafit.steps import (
    Door,
    Effect,
    FetchDocument,
    Step,
    TextView,
    Unit,
    register_step,
)
from spectrafit.steps.options import argument_problem, command_name, option_flag, option_kinds

INLINE_LIMIT: Final = 32_768
"""Most UTF-8 bytes of one JSON option value written into the command; a longer JSON value goes to a
file, because one argument of a process is limited (128 KiB on Linux)."""

_CODE_KINDS: Final = frozenset({"propose_code", "discard_proposal", "promote_code"})
_QC_KINDS: Final = frozenset({DecideQc.kind, WithdrawQc.kind})
_PARAMETERS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_END: Final = "SPECTRAFIT_JSON"
_HEADER: Final = """\
#!/bin/sh
# A SpectraFit session as CLI commands: no MCP client and no agent is needed.
# Run it on a folder that holds the same raw files and no .spectrafit folder yet:
#   sh session.sh <project folder>
set -eu
project=${1:?usage: sh session.sh <project folder>}
values=$(mktemp -d)
trap 'rm -rf "$values"' EXIT
sf project init -- "$project"
"""


class SessionExportError(SpectraFitError):
    """A committed step cannot be written as a command, so the session is not exported."""


def session_script(entries: tuple[Operation, ...]) -> str:
    """Write the committed steps of an operation log as a POSIX shell script.

    Args:
        entries (tuple[Operation, ...]): The lines of the log, in file order.

    Returns:
        str: The script; `step_class` refuses a kind no installed package has, `_command` a
            line it cannot write.
    """
    blocks = [_HEADER]
    for entry in entries:
        if entry.kind in _CODE_KINDS:
            blocks.append(
                f"# operation {entry.operation_id} ({entry.kind}) is left out: agent code"
            )
            continue
        if entry.kind == Undo.kind:
            blocks.append(
                f"# operation {entry.operation_id} (undo) is left out: it changes only "
                "datasets/*.toml and claims/*.toml"
            )
            continue
        if entry.kind == WATCH_TICK_KIND:
            blocks.append(
                f"# operation {entry.operation_id} (watch_tick) is left out: it only lists "
                "the files whose reads, fits and commits stand above"
            )
            continue
        if entry.kind in _QC_KINDS:
            blocks.append(
                f"# operation {entry.operation_id} ({entry.kind}) is left out: no sf command "
                "records a QC decision"
            )
            continue
        step_cls = step_class(entry.kind)
        if needs_proposal(step_cls):
            blocks.append(_command(entry, step_cls))
    return "\n".join(blocks)


def _command(entry: Operation, step_cls: type[Step]) -> str:
    """Write one committed step as its command, with a comment that names its origin.

    The verdict of a claim selection is left out: it names the runs of this project, and a
    fresh project computes its own.

    Args:
        entry (Operation): The line of the log.
        step_cls (type[Step]): The class of its step.

    Returns:
        str: The comment, the files of its long values and the command.

    Raises:
        LogError: The line's parameters are not those of the step.
        SessionExportError: A text of the step fits in no command-line argument.
    """
    try:
        recorded = under_current_names(_PARAMETERS.validate_json(entry.parameters_json))
        step = step_cls.model_validate(recorded)
    except ValidationError as error:
        problem = f"operation log line {entry.operation_id} holds no valid {entry.kind}"
        raise LogError(problem, "restore the log from version control") from error
    refused = argument_problem(step)
    if refused is not None:
        problem = f"operation {entry.operation_id} cannot be written as a command: {refused}"
        raise SessionExportError(problem, "repeat that step with the notebook or a recipe")
    computed = {"verdict"} if isinstance(step, SelectClaim) else None
    parameters = _PARAMETERS.validate_python(step.model_dump(mode="json", exclude=computed))
    proposed = "" if entry.proposal_id is None else f", proposal {entry.proposal_id}"
    lines = [f"# operation {entry.operation_id} ({entry.origin}{proposed})"]
    words = ["sf", step_cls.unit, command_name(step_cls.kind)]
    kinds = option_kinds(step_cls)
    for name, value in parameters.items():
        flag = option_flag(name)
        if kinds.get(name) == "text" and isinstance(value, str):
            words.append(shlex.quote(f"{flag}={value}"))
            continue
        text = canonical_json(value).decode()
        if len(text.encode()) <= INLINE_LIMIT:
            words.append(shlex.quote(f"{flag}={text}"))
            continue
        file = f'"$values"/{entry.operation_id}{flag}'
        lines += [f"cat > {file} <<'{_END}'", text, _END]
        words.append(f"{flag}=@{file}")
    return "\n".join([*lines, f'{" ".join(words)} --project="$project" --yes\n'])


@register_step
class SessionExport(Step):
    """Export the committed steps of the bound project as a script of ``sf`` commands; a view.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``session_export``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `TextView`.
        effect (ClassVar[Effect]): `view`.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "session_export"
    summary: ClassVar[str] = (
        "Export every committed step of the bound project as a shell script of sf commands. The "
        "script repeats the session in a fresh project folder with the CLI alone."
    )
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> TextView:
        """Write the script from the operation log, with the annotation log as comments at its end.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the script is the same from every door.

        Returns:
            TextView: The script.

        Raises:
            ProjectBindingError: No project is bound.
            LogError: A log of the project is damaged.
        """  # noqa: DOC502  # LogError by the logs
        del door
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "a session is exported only from a bound project"
            raise ProjectBindingError(problem, "bind the project of the session")
        script = session_script(session.operations.entries())
        return TextView(text=with_log_comments(script, session.annotations))
