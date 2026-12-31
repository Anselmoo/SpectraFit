"""Server-side confirm tokens for write-like actions.

A dry run issues a token bound to the plan hash. A commit redeems it: the token must exist,
be unexpired, belong to the same plan, and is consumed on first use. Client annotations and
approval prompts are advisory; this gate is what actually refuses.

The gate also keeps the dry run's `preview_digest`: the content hash of the
files a `files` step plans to write. It is recorded at issue and handed back by redeem, so
the commit compares its recomputed plan with the one the dry run showed; a client never
sends it.

A token goes to the client, so an agent could redeem the token of its own proposal with no
person involved. The gate therefore says whether that is allowed (`ApprovalGate.agent_commits`,
off by default) and keeps, with each token, whether a user was asked before it was issued.
"""

import hashlib
import secrets
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Self, override

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.project.identities import Digest


class Reason(StrEnum):
    """Why the gate refused a commit."""

    MISSING = "missing"
    UNKNOWN_OR_USED = "unknown_or_used"
    EXPIRED = "expired"
    PLAN_MISMATCH = "plan_mismatch"
    PREVIEW_MISSING = "preview_missing"


_MESSAGES: dict[Reason, tuple[str, str]] = {
    Reason.MISSING: ("A confirm token is required", "run the dry run first and pass its token"),
    Reason.UNKNOWN_OR_USED: (
        "The confirm token is unknown or already used",
        "run the dry run again",
    ),
    Reason.EXPIRED: ("The confirm token expired", "run the dry run again"),
    Reason.PLAN_MISMATCH: ("The confirm token is for a different plan", "run the dry run again"),
    Reason.PREVIEW_MISSING: (
        "A commit that writes files needs the digest of the preview it approves",
        "run the dry run, review its planned writes and commit that plan",
    ),
}
"""Problem and next step of each refusal."""


class ApprovalDeniedError(SpectraFitError):
    """A commit was refused by the confirm-token gate.

    Attributes:
        reason (Reason): Machine-readable cause of the refusal.
    """

    def __init__(self, reason: Reason) -> None:
        """Set the reason and its English problem and next step.

        Args:
            reason (Reason): Why the commit was refused.
        """
        self.reason: Reason = reason
        super().__init__(*_MESSAGES[reason])

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[Reason]]:
        """Pickle by the reason, the only constructor argument.

        Returns:
            tuple[type[Self], tuple[Reason]]: The class and its arguments.
        """
        return type(self), (self.reason,)


class ConfirmToken(BaseModel):
    """A freshly issued token.

    Attributes:
        value (str): The secret to pass back on commit.
        expires_in_seconds (float): Lifetime from issue, in seconds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str
    expires_in_seconds: float


class _Pending(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_hash: str
    expires_at: float
    preview_digest: Digest | None = None
    scope: str = ""
    user_asked: bool = False


class Approved(BaseModel):
    """What a redeemed token stood for.

    Attributes:
        preview_digest (Digest | None): The preview digest recorded when it was issued.
        user_asked (bool): Whether a user was asked and said yes before it was issued.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    preview_digest: Digest | None
    user_asked: bool


def _digest(value: str) -> str:
    # surrogatepass: a client string may hold a lone surrogate (JSON "\ud800" parses to one).
    # It cannot match an issued token, which is ASCII, so it must reach the refusal, not raise.
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


class ApprovalGate:
    """Issues and redeems single-use confirm tokens bound to a plan hash."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        max_pending: int = 256,
        agent_commits: bool = False,
    ) -> None:
        """Create a gate.

        Args:
            ttl_seconds (float): Token lifetime in seconds; must be positive.
            clock (Callable[[], float]): Monotonic time source; replaced in tests.
            max_pending (int): Most unredeemed tokens kept; the oldest is dropped beyond it.
            agent_commits (bool): Whether an agent may commit its own proposal at a client that
                cannot ask the user. Off, such a proposal waits for a person at a terminal.

        Raises:
            ValueError: `ttl_seconds` or `max_pending` is not positive.
        """
        if ttl_seconds <= 0:
            msg = "ttl_seconds must be positive"
            raise ValueError(msg)
        if max_pending < 1:
            msg = "max_pending must be at least 1"
            raise ValueError(msg)
        self._ttl = ttl_seconds
        self._clock = clock
        self._max_pending = max_pending
        self._agent_commits = agent_commits
        self._pending: dict[str, _Pending] = {}

    @property
    def agent_commits(self) -> bool:
        """Whether an agent may commit its own proposal although no user can be asked.

        Returns:
            bool: The choice of whoever started the server.
        """
        return self._agent_commits

    @property
    def pending_count(self) -> int:
        """Number of issued tokens that are neither redeemed nor pruned.

        Returns:
            int: The count.
        """
        return len(self._pending)

    def issue(
        self,
        plan_hash: str,
        preview_digest: Digest | None = None,
        *,
        scope: str = "",
        user_asked: bool = False,
    ) -> ConfirmToken:
        """Issue a token for one plan and keep the digest of its preview.

        Args:
            plan_hash (str): Hash of the plan the token authorises.
            preview_digest (Digest | None): Content hash of the planned writes the dry run
                showed; None for a step that writes no files.
            scope (str): What else binds the token, the bound project root at MCP; a redeem
                with another scope is refused as another plan.
            user_asked (bool): Whether a user was asked for this plan and said yes.

        Returns:
            ConfirmToken: The token and its lifetime.
        """
        now = self._clock()
        self._pending = {k: v for k, v in self._pending.items() if v.expires_at >= now}
        while len(self._pending) >= self._max_pending:
            del self._pending[next(iter(self._pending))]
        value = secrets.token_urlsafe(32)
        self._pending[_digest(value)] = _Pending(
            plan_hash=plan_hash,
            expires_at=now + self._ttl,
            preview_digest=preview_digest,
            scope=scope,
            user_asked=user_asked,
        )
        return ConfirmToken(value=value, expires_in_seconds=self._ttl)

    def redeem(self, value: str | None, plan_hash: str, *, scope: str = "") -> Digest | None:
        """Consume a token as `approved` does and give back its preview digest only.

        Args:
            value (str | None): The token the caller presented.
            plan_hash (str): Hash of the plan about to be committed.
            scope (str): The scope the token must have been issued for.

        Returns:
            Digest | None: The `preview_digest` recorded when the token was issued.
        """
        return self.approved(value, plan_hash, scope=scope).preview_digest

    def approved(self, value: str | None, plan_hash: str, *, scope: str = "") -> Approved:
        """Consume a token for a plan and give back what it stood for, or refuse.

        A token is spent by any redeem attempt that finds it, also a refused one, so a token
        for plan A can never be retried against plan B.

        Args:
            value (str | None): The token the caller presented.
            plan_hash (str): Hash of the plan about to be committed.
            scope (str): The scope the token must have been issued for.

        Returns:
            Approved: The preview digest and the question recorded when the token was issued.

        Raises:
            ApprovalDeniedError: The token is missing, unknown, used, expired or for another plan.
        """
        if value is None:
            raise ApprovalDeniedError(Reason.MISSING)
        pending = self._pending.pop(_digest(value), None)
        if pending is None:
            raise ApprovalDeniedError(Reason.UNKNOWN_OR_USED)
        if self._clock() > pending.expires_at:
            raise ApprovalDeniedError(Reason.EXPIRED)
        same_plan = secrets.compare_digest(pending.plan_hash, plan_hash)
        if not same_plan or pending.scope != scope:
            raise ApprovalDeniedError(Reason.PLAN_MISMATCH)
        return Approved(preview_digest=pending.preview_digest, user_asked=pending.user_asked)


class DryRun(BaseModel):
    """Plan the commit and write nothing.

    At MCP with a gate the dry run issues the confirm token; with `defer_token` it does not, so
    the door can first ask the user (elicitation) and then call `grant_token`.

    Attributes:
        defer_token (bool): Issue no token now, even with a gate; False by default.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    defer_token: bool = False


class TokenApproval(BaseModel):
    """The confirm token a client passes back at MCP; origin `agent`.

    Attributes:
        value (str): The token as the client sent it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str


class HumanApproval(BaseModel):
    """The user's own act at the CLI, in the notebook or through the library; origin `human`.

    Attributes:
        preview_digest (Digest | None): The digest of the dry run the user saw; None when no
            preview was shown (accepted for a `files` step only in the notebook and library).
        user_asked (bool | None): True after a yes at a terminal, False when the answer was
            given ahead (``--yes``), None when the caller does not say; the log records it.
        accepts (int | None): The open proposal of an agent this act accepts;
            None for the user's own step, which leaves every proposal as it is.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    preview_digest: Digest | None
    user_asked: bool | None = None
    accepts: int | None = None


def approval_from_token(confirm_token: str | None) -> DryRun | TokenApproval:
    """Read the MCP commit tool's argument: no token is a dry run.

    Args:
        confirm_token (str | None): The token the client sent, if any.

    Returns:
        DryRun | TokenApproval: The approval `commit_step` takes.
    """
    if confirm_token is None:
        return DryRun()
    return TokenApproval(value=confirm_token)
