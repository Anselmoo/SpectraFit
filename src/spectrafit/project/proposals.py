"""Agent code proposals: raw blobs inside ``.spectrafit/`` that nothing runs.

An agent stores code only as a proposal. `ProposeCode` takes the text, checks it
byte by byte and stores its UTF-8 bytes exactly as received under
``.spectrafit/proposals/<first two hex>/<id>``, where the id is the sha256 of those bytes; the
blob has no ``.py`` suffix. The Operation records `ProposedCode`, the id, the size and the
missing kind, never the bytes. `DiscardProposal` removes an unpromoted proposal. Only a human
promote (`spectrafit.project.promote`) puts code into the project tree. No path here runs,
imports, compiles or parses a proposal.

The blob writer follows no link and opens no FIFO: the shard folder must be a real folder, the
bytes go to a fresh temporary name opened with ``O_CREAT | O_EXCL | O_NOFOLLOW``, then
``os.link`` puts them at the id name and fails if that name exists. A file system without hard
links refuses propose. Links and junctions on Windows are a known limit.
"""

import hashlib
import io
import os
import re
import secrets
import stat
import tokenize
import unicodedata
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, assert_never, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from spectrafit.errors import SchemaError, SpectraFitError, shorten
from spectrafit.project.agent_actions import log_check
from spectrafit.project.operation_log import Operation, Origin, write_before_append
from spectrafit.project.paths import is_real_folder
from spectrafit.project.session import STATE_FOLDER, ProjectSession
from spectrafit.project.working_copy import WorkingCopy
from spectrafit.steps import (
    UNIT_PREFIX,
    Blob,
    Door,
    Effect,
    FetchDocument,
    Step,
    Unit,
    register_step,
    registered_steps,
)

MAX_PROPOSAL_BYTES: Final = 65_536
"""Most UTF-8 bytes of one proposal, counted before any JSON encoding."""

_COOKIE: Final = r"(?a)^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+"
"""The coding cookie of PEP 263, as `tokenize` reads it."""

MAX_OPEN_PROPOSALS: Final = 256
"""Most proposals that are neither promoted nor discarded."""

MAX_PROPOSE_OPERATIONS: Final = 4_096
"""Most propose Operations a project accepts in its lifetime."""

MAX_LINE_CHARACTERS: Final = 1_000
"""Most characters of one line of a proposal."""

PROPOSALS: Final = "proposals"
"""The folder of the blobs inside the state folder."""

ID_PATTERN: Final = r"^[0-9a-f]{64}$"
"""A proposal id: 64 lowercase hex digits."""

PROMOTE_HINT: Final = (
    "a human promotes it with `sf project promote-code <id> --to <stem>` in a terminal, "
    "or from the notebook promote display; nothing runs it"
)
"""The only next step a propose result names: a human act."""

_INVISIBLE: Final = frozenset({0x034F, 0x115F, 0x1160, 0x3164, 0xFFA0, 0x2028, 0x2029})
_TEMPORARY: Final = ".tmp-"
_READ_FLAGS: Final = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)  # Windows would change the line ends
)
_CREATE_FLAGS: Final = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)  # Windows would change the line ends
)
_PROPOSE_LINE: Final = b'"kind":"propose_code"'
_PARAMETERS: Final = TypeAdapter(dict[str, JsonValue])
_PROMOTE_KIND: Final = "promote_code"
_STORE_NEXT: Final = "check the folder .spectrafit/proposals of the project"


class ProposalError(SpectraFitError):
    """A proposal is refused: a character, the size, a cap, its id or its blob path."""


class PromoteRefusedError(SpectraFitError):
    """A promote is refused: its door, its id, its stem, its path or a changed blob."""


def _refused_character(code: str, index: int) -> bool:
    char = code[index]
    point = ord(char)
    if char == "\r":
        return code[index + 1 : index + 2] != "\n"
    if point < 0x20:  # noqa: PLR2004 -- the C0 controls
        return char not in "\t\n"
    if 0x7F <= point <= 0x9F or point in _INVISIBLE:  # noqa: PLR2004 -- DEL and C1
        return True
    if 0xFE00 <= point <= 0xFE0F or 0xE0100 <= point <= 0xE01EF:  # noqa: PLR2004 -- selectors
        return True
    return unicodedata.category(char) == "Cf" and not (index == 0 and point == 0xFEFF)  # noqa: PLR2004 -- BOM


def check_code(code: str) -> bytes:
    """Check a proposal's text and give its UTF-8 bytes exactly as received.

    Args:
        code (str): The text the agent proposed.

    Returns:
        bytes: Its UTF-8 bytes.

    Raises:
        ProposalError: A refused character (named by code point and line), a line longer than
            `MAX_LINE_CHARACTERS`, a coding cookie other than utf-8, or more than
            `MAX_PROPOSAL_BYTES` bytes.
    """
    line, column = 1, 0
    for index, char in enumerate(code):
        if "\ud800" <= char <= "\udfff" or _refused_character(code, index):
            problem = f"the code holds U+{ord(char):04X} at line {line}"
            raise ProposalError(problem, "remove the character and propose again")
        if char == "\n":
            line, column = line + 1, 0
            continue
        column += char != "\r"
        if column > MAX_LINE_CHARACTERS:
            length = len(code[index - column + 1 :].split("\n", 1)[0].rstrip("\r"))
            problem = f"line {line} is {length} characters; at most {MAX_LINE_CHARACTERS}"
            raise ProposalError(problem, "break the line and propose again")
    data = code.encode("utf-8")
    if len(data) > MAX_PROPOSAL_BYTES:
        problem = f"the code is {len(data)} bytes; at most {MAX_PROPOSAL_BYTES}"
        raise ProposalError(problem, "propose a shorter file")
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    except SyntaxError:
        encoding = "unknown"
    if encoding not in {"utf-8", "utf-8-sig"}:
        problem = f"line {_cookie_line(code)} declares the encoding {shorten(encoding, 32)}"
        raise ProposalError(problem, "declare utf-8 or no encoding")
    return data


def _cookie_line(code: str) -> int:
    # PEP 263: a coding cookie counts only on line 1 or 2
    for number, text in enumerate(code.removeprefix("\ufeff").split("\n")[:2], start=1):
        if re.match(_COOKIE, text) is not None:
            return number
    return 1


class ProposalPlan(BaseModel):
    """What a proposal is: its id and size, and the human act that promotes it.

    Attributes:
        proposal_id (str): The sha256 of its bytes, 64 hex digits.
        size (int): Its size in bytes.
        next_step (str): `PROMOTE_HINT`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str = Field(pattern=ID_PATTERN)
    size: int = Field(ge=0)
    next_step: str = PROMOTE_HINT


class ProposedCode(Step):
    """The stored form of a proposal: id, size and missing kind, never the bytes.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``propose_code``.
        summary (ClassVar[str]): The record's description.
        output_model (ClassVar[type[BaseModel]]): `ProposalPlan`.
        proposal_id (str): The sha256 of the bytes.
        size (int): The size in bytes.
        missing_kind (str): What the registered steps cannot do.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "propose_code"
    summary: ClassVar[str] = "The record of one agent code proposal."
    output_model: ClassVar[type[BaseModel]] = ProposalPlan

    proposal_id: str = Field(pattern=ID_PATTERN)
    size: int = Field(ge=0, le=MAX_PROPOSAL_BYTES)
    missing_kind: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ProposalPlan:
        """Describe the proposal.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            ProposalPlan: Its id and size.
        """
        del fetch, door
        return ProposalPlan(proposal_id=self.proposal_id, size=self.size)


@register_step
class ProposeCode(Step):
    """Propose agent-written Python code; it stays inside `.spectrafit/` until a human promotes it.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``propose_code``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `ProposalPlan`.
        effect (ClassVar[Effect]): `operation`; its commit also writes the blob.
        blob (ClassVar[Blob]): ``add``.
        code (str): The source text; at most `MAX_PROPOSAL_BYTES` UTF-8 bytes.
        missing_kind (str): What the registered steps cannot do, in snake_case words.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "propose_code"
    summary: ClassVar[str] = (
        "Propose agent-written Python code; it is kept inside the project state, never run, and "
        "enters the project only when a human promotes it. Only for what no registered step "
        "does, so prefer a recipe of step tools."
    )
    output_model: ClassVar[type[BaseModel]] = ProposalPlan
    effect: ClassVar[Effect] = "operation"
    blob: ClassVar[Blob | None] = "add"

    code: str = Field(min_length=1, max_length=MAX_PROPOSAL_BYTES)
    missing_kind: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")

    @field_validator("code", mode="before")
    @classmethod
    def _no_lone_surrogate(cls, value: object) -> object:
        # pydantic would not name a surrogate's code point and line; max_length takes long text
        if isinstance(value, str) and len(value) <= MAX_PROPOSAL_BYTES:
            for line, text in enumerate(value.split("\n"), start=1):
                for char in text:
                    if "\ud800" <= char <= "\udfff":
                        problem = f"the code holds U+{ord(char):04X} at line {line}"
                        raise ProposalError(problem, "remove the character and propose again")
        return value

    def data(self) -> bytes:
        """Give the checked bytes the blob holds.

        Returns:
            bytes: The UTF-8 bytes of `code`.
        """
        return check_code(self.code)

    @override
    def stored_form(self) -> Step:
        """Give the record the Operation and the plan hash take: no code bytes in it.

        Returns:
            Step: The `ProposedCode` of this proposal.
        """
        data = self.data()
        return ProposedCode(
            proposal_id=hashlib.sha256(data).hexdigest(),
            size=len(data),
            missing_kind=self.missing_kind,
        )

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ProposalPlan:
        """Check the code and name its id; write nothing, run nothing.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            ProposalPlan: The id, the size and the human next step.

        Raises:
            SchemaError: `missing_kind` is a registered step kind (recipe first).
        """
        del fetch, door
        by_kind = {step_cls.kind: step_cls for step_cls in registered_steps()}
        existing = by_kind.get(self.missing_kind)
        if existing is not None:
            tool = f"{UNIT_PREFIX[existing.unit]}_{existing.kind}"
            problem = f"the step {shorten(self.missing_kind, 64)} is registered"
            raise SchemaError(problem, f"use the tool {tool} in a recipe instead of free code")
        data = self.data()
        return ProposalPlan(proposal_id=hashlib.sha256(data).hexdigest(), size=len(data))


class DiscardPlan(BaseModel):
    """The proposal a discard removes.

    Attributes:
        proposal_id (str): Its id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str = Field(pattern=ID_PATTERN)


@register_step
class DiscardProposal(Step):
    """Discard an unpromoted proposal: its blob is deleted and one Operation records it.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``discard_proposal``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `DiscardPlan`.
        blob (ClassVar[Blob]): ``remove``.
        proposal_id (str): The id, 64 lowercase hex digits.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "discard_proposal"
    summary: ClassVar[str] = "Discard an agent code proposal that was not promoted."
    output_model: ClassVar[type[BaseModel]] = DiscardPlan
    blob: ClassVar[Blob | None] = "remove"

    proposal_id: str = Field(pattern=ID_PATTERN)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> DiscardPlan:
        """Name the proposal; write nothing.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            DiscardPlan: The id.
        """
        del fetch, door
        return DiscardPlan(proposal_id=self.proposal_id)


def _shard(proposal_id: str) -> PurePosixPath:
    return PurePosixPath(STATE_FOLDER, PROPOSALS, proposal_id[:2])


def blob_path(project: ProjectSession, proposal_id: str) -> Path:
    """Give the path of a proposal's blob.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The id.

    Returns:
        Path: ``.spectrafit/proposals/<first two hex>/<id>`` below the root.
    """
    return project.project.root / _shard(proposal_id) / proposal_id


def _real_shard(project: ProjectSession, proposal_id: str) -> Path:
    shard = _shard(proposal_id)
    if not is_real_folder(project.project, shard):
        problem = f"a folder on the way to the proposal {proposal_id[:12]} is a link"
        raise ProposalError(problem, "replace the link with a real folder")
    return project.project.root / shard


def read_proposal(project: ProjectSession, proposal_id: str) -> bytes:
    """Read a proposal's bytes without following a link or opening a FIFO, and check its id.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The id.

    Returns:
        bytes: The bytes, whose sha256 is the id.

    Raises:
        ProposalError: The blob is missing, no regular file, too large or changed, or the
            store cannot be read.
    """
    try:
        return _read_blob(project, proposal_id)
    except OSError as error:
        raise ProposalError(*_store_problem(error)) from None


def _store_problem(error: OSError) -> tuple[str, str]:
    # every file-system failure of the proposal store becomes one typed refusal
    reason = error.strerror or type(error).__name__
    return f"the proposal store cannot be used ({reason})", _STORE_NEXT


def _read_blob(project: ProjectSession, proposal_id: str) -> bytes:
    path = _real_shard(project, proposal_id) / proposal_id
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        problem = f"the proposal {proposal_id[:12]} has no blob"
        raise ProposalError(problem, "propose the code again") from None
    if not stat.S_ISREG(mode):
        problem = f"the blob of the proposal {proposal_id[:12]} is no regular file"
        raise ProposalError(problem, "remove it and propose the code again")
    descriptor = os.open(path, _READ_FLAGS)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size > MAX_PROPOSAL_BYTES:
            problem = f"the blob of the proposal {proposal_id[:12]} is no proposal"
            raise ProposalError(problem, "remove it and propose the code again")
        data = os.read(descriptor, MAX_PROPOSAL_BYTES + 1)
    finally:
        os.close(descriptor)
    if hashlib.sha256(data).hexdigest() != proposal_id:
        problem = f"the blob of the proposal {proposal_id[:12]} changed"
        raise ProposalError(problem, "discard it and propose the code again")
    return data


def _make_shard(project: ProjectSession, proposal_id: str) -> Path:
    root = project.project.root
    for part in (PurePosixPath(STATE_FOLDER, PROPOSALS), _shard(proposal_id)):
        if not is_real_folder(project.project, part):
            problem = f"a folder on the way to the proposal {proposal_id[:12]} is a link"
            raise ProposalError(problem, "replace the link with a real folder")
        (root / part).mkdir(exist_ok=True)
    return root / _shard(proposal_id)


def _write_blob(project: ProjectSession, proposal_id: str, data: bytes) -> bool:
    try:
        return _write_new_blob(project, proposal_id, data)
    except OSError as error:
        raise ProposalError(*_store_problem(error)) from None


def _write_new_blob(project: ProjectSession, proposal_id: str, data: bytes) -> bool:
    shard = _make_shard(project, proposal_id)
    for stale in shard.iterdir():
        if stale.name.startswith(_TEMPORARY) and stat.S_ISREG(stale.lstat().st_mode):
            stale.unlink(missing_ok=True)
    target = shard / proposal_id
    if os.path.lexists(target):
        read_proposal(project, proposal_id)
        return False
    temporary = shard / f"{_TEMPORARY}{secrets.token_hex(8)}"
    descriptor = os.open(temporary, _CREATE_FLAGS, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        os.link(temporary, target, follow_symlinks=False)
    except FileExistsError:
        problem = f"the blob of the proposal {proposal_id[:12]} appeared during the write"
        raise ProposalError(problem, "propose the code again") from None
    except (PermissionError, NotImplementedError) as error:
        problem = f"the file system of the project has no hard links ({type(error).__name__})"
        raise ProposalError(problem, "keep the project on a file system with hard links") from None
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _ledger(project: ProjectSession) -> bytes:
    try:
        return project.operations.path.read_bytes()
    except FileNotFoundError:
        return b""


def _ledger_ids(project: ProjectSession) -> tuple[frozenset[str], frozenset[str]]:
    """Collect the proposal ids the operation log names.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        tuple[frozenset[str], frozenset[str]]: The proposed ids and the promoted ones.

    Raises:
        ProposalError: A line of a proposal or a promotion holds parameters that are no JSON
            object. A line that is no operation at all is refused by the log.
    """
    proposed: set[str] = set()
    promoted: set[str] = set()
    for entry in project.operations.entries():
        if entry.kind not in {ProposedCode.kind, _PROMOTE_KIND}:
            continue
        try:
            value = _PARAMETERS.validate_json(entry.parameters_json).get("proposal_id")
        except ValidationError:
            problem = f"operation {entry.operation_id} holds parameters that are no JSON object"
            raise ProposalError(problem, "restore the log from version control") from None
        if isinstance(value, str):
            (proposed if entry.kind == ProposedCode.kind else promoted).add(value)
    return frozenset(proposed), frozenset(promoted)


def open_proposals(project: ProjectSession) -> tuple[str, ...]:
    """List the proposals that are neither promoted nor discarded, by id.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        tuple[str, ...]: The ids, sorted.

    Raises:
        ProposalError: The proposal store or a proposal line of the log cannot be read.
    """
    try:
        blobs = _blob_names(project)
    except OSError as error:
        raise ProposalError(*_store_problem(error)) from None
    return tuple(sorted(blobs - _ledger_ids(project)[1]))


def _blob_names(project: ProjectSession) -> set[str]:
    folder = project.project.root / STATE_FOLDER / PROPOSALS
    if not is_real_folder(project.project, PurePosixPath(STATE_FOLDER, PROPOSALS)):
        return set()
    try:
        shards = [entry for entry in os.scandir(folder) if entry.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return set()
    return {
        entry.name
        for shard in shards
        for entry in os.scandir(shard.path)
        if entry.is_file(follow_symlinks=False)
        and re.fullmatch(ID_PATTERN, entry.name) is not None
        and entry.name[:2] == shard.name
    }


def check_open(project: ProjectSession, proposal_id: str) -> None:
    """Refuse an id that names no open proposal of the ledger.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (str): The id; its form is checked first.

    Raises:
        ProposalError: Not 64 lowercase hex digits, or no open proposal of that id.
    """
    if len(proposal_id) != 64 or proposal_id.strip("0123456789abcdef"):  # noqa: PLR2004 -- hex
        problem = f"{shorten(proposal_id, 64)!r} is no proposal id"
        raise ProposalError(problem, "pass the 64 hex digits a propose returned")
    proposed, _promoted = _ledger_ids(project)
    if proposal_id not in proposed or proposal_id not in open_proposals(project):
        problem = f"there is no open proposal {proposal_id[:12]}"
        next_step = (
            "take the id from the agent's proposal; the open ones are listed in the MCP "
            "resource spectrafit://project/proposals"
        )
        raise ProposalError(problem, next_step)


def _check_caps(project: ProjectSession, proposal_id: str) -> None:
    ledger = _ledger(project)
    if ledger.count(_PROPOSE_LINE) >= MAX_PROPOSE_OPERATIONS:
        problem = f"the project accepted {MAX_PROPOSE_OPERATIONS} proposals in its lifetime"
        raise ProposalError(problem, "start a new project for more agent code")
    still_open = open_proposals(project)
    if proposal_id not in still_open and len(still_open) >= MAX_OPEN_PROPOSALS:
        problem = f"the project holds {MAX_OPEN_PROPOSALS} open proposals"
        raise ProposalError(problem, "discard a proposal you do not need, then propose again")


def check_proposal_step(project: ProjectSession, step: ProposeCode | DiscardProposal) -> None:
    """Check a proposal step against the project before a token is issued or anything written.

    Args:
        project (ProjectSession): The bound project.
        step (ProposeCode | DiscardProposal): The step.
    """
    match step:
        case ProposeCode():
            _check_caps(project, hashlib.sha256(step.data()).hexdigest())
        case DiscardProposal():
            check_open(project, step.proposal_id)
        case _:
            assert_never(step)


def commit_proposal_step(
    project: ProjectSession,
    step: ProposeCode | DiscardProposal,
    *,
    origin: Origin,
    accepts: int | None = None,
    working_copy: WorkingCopy | None = None,
) -> Operation:
    """Write a proposal's blob and its Operation, or remove a discarded one.

    Propose: the caps, the blob (fsynced), then the Operation; a failed append removes a blob
    this call created and leaves one that existed before. Discard: the id scope, the
    Operation, then the blob is deleted.

    Args:
        project (ProjectSession): The bound project.
        step (ProposeCode | DiscardProposal): The step.
        origin (Origin): Who asked for the commit.
        accepts (int | None): The proposed agent action this commit accepts.
        working_copy (WorkingCopy | None): The working copy the commit found.

    Returns:
        Operation: The appended entry.

    Raises:
        ProposalError: A cap, the id or the proposal store refuses; nothing is left behind.
    """
    check = log_check(step, accepts=accepts)  # raises under the append lock
    log = project.operations.recording(working_copy)
    match step:
        case ProposeCode():
            data = step.data()
            record = step.stored_form()
            proposal_id = hashlib.sha256(data).hexdigest()
            _check_caps(project, proposal_id)
            created: list[bool] = []

            def write() -> None:
                created.append(_write_blob(project, proposal_id, data))

            try:
                guarded = write_before_append(check, write)
                return log.append(
                    origin=origin,
                    step=record,
                    proposal_id=accepts,
                    check=guarded,
                )
            except BaseException:
                if any(created):
                    blob_path(project, proposal_id).unlink(missing_ok=True)
                raise
        case DiscardProposal():
            check_open(project, step.proposal_id)
            entry = log.append(origin=origin, step=step, proposal_id=accepts, check=check)
            try:
                blob_path(project, step.proposal_id).unlink(missing_ok=True)
            except OSError as error:
                raise ProposalError(*_store_problem(error)) from None
            return entry
        case _:
            assert_never(step)
