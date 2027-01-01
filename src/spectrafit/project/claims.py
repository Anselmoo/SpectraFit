"""Claim status per scope member, with an optional pre-registered ScopeRule.

A claim covers a scope of dataset revisions, and each member gets its own verdict. The status
is therefore a vector with one entry per member; a member without a verdict yet is ``open``.
When the members' verdicts differ and no rule is set, the claim reports the derived status
``mixed`` and no scalar: choosing an aggregation after the verdicts are known is a garden of
forking paths. A scalar status exists only with a `ScopeRule` registered before the first verdict,
so `register_scope_rule` refuses a claim that already holds an outcome.

The rule kinds ``all``, ``any`` and ``min_fraction`` count the members whose verdict is the
rule's ``over``. The scalar is ``over`` when the count meets the rule and ``inconclusive``
otherwise; it stays ``open`` while any member has no verdict. The verdict words are those of the
claim ledger.

This is the status part of the claim ledger; the ledger adds the falsification
rule, the model-selection verdict and storage on top of `Claim`.
"""

from fractions import Fraction
from typing import Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.project.hashing import ContentHash

_NEW_CLAIM: Final = "create a new claim with this rule and record its outcomes there"

__all__ = [
    "Claim",
    "ClaimError",
    "ClaimStatus",
    "ClaimStatusValue",
    "MemberOutcome",
    "MemberStatus",
    "MemberStatusValue",
    "ScopeRule",
    "Verdict",
    "claim_status",
    "record_outcome",
    "register_scope_rule",
]

type Verdict = Literal["supported", "refuted", "inconclusive", "unresolved"]
"""The verdict on one scope member."""

type MemberStatusValue = Literal["open", "supported", "refuted", "inconclusive", "unresolved"]
"""A member's status: its verdict, or ``open`` while it has none."""

type ClaimStatusValue = Literal[
    "open", "supported", "refuted", "inconclusive", "unresolved", "mixed"
]
"""The claim-level status: a rule's scalar, or the derived ``mixed``."""


class ClaimError(SpectraFitError, ValueError):
    """A claim refuses a change: a late scope rule, a foreign or repeated member."""


class ScopeRule(BaseModel):
    """How the member verdicts of a claim give one scalar status, fixed before any verdict.

    Attributes:
        kind (Literal['all', 'any', 'min_fraction']): Every member, at least one member, or at
            least ``fraction`` of the members must have the verdict ``over``.
        over (Verdict): The verdict the rule counts, and the scalar when the rule holds.
        fraction (float | None): For ``min_fraction`` only, in (0, 1]; None for the others.

    Examples:
        >>> ScopeRule(kind="min_fraction", over="refuted", fraction=0.5).fraction
        0.5
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["all", "any", "min_fraction"]
    over: Verdict
    fraction: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _fraction_matches_kind(self) -> Self:
        """Require a fraction for ``min_fraction`` and none for the other kinds.

        Returns:
            Self: The rule.

        Raises:
            ValueError: If the fraction is missing for ``min_fraction`` or set for another kind.
        """
        if (self.kind == "min_fraction") != (self.fraction is not None):
            msg = "a fraction is required for min_fraction and allowed for no other kind"
            raise ValueError(msg)
        return self


class MemberOutcome(BaseModel):
    """The verdict on one scope member.

    Attributes:
        member (ContentHash): The dataset revision the verdict is about.
        verdict (Verdict): The verdict.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    member: ContentHash
    verdict: Verdict


class Claim(BaseModel):
    """A claim over a scope of dataset revisions, with its verdicts in the order they came.

    Attributes:
        name (str): The claim's name.
        scope (tuple[ContentHash, ...]): The dataset revisions it covers; at least 1, no repeats.
        scope_rule (ScopeRule | None): The pre-registered rule for a scalar status, or None.
        outcomes (tuple[MemberOutcome, ...]): The verdicts so far, at most 1 per member.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    scope: tuple[ContentHash, ...] = Field(min_length=1)
    scope_rule: ScopeRule | None = None
    outcomes: tuple[MemberOutcome, ...] = ()

    @model_validator(mode="after")
    def _members_and_outcomes(self) -> Self:
        """Require a scope without repeats and at most 1 outcome per scope member.

        Returns:
            Self: The claim.

        Raises:
            ValueError: If a member repeats, or an outcome is for a non-member or repeats.
        """
        if len(set(self.scope)) != len(self.scope):
            msg = "a scope member occurs twice"
            raise ValueError(msg)
        judged = [outcome.member for outcome in self.outcomes]
        if len(set(judged)) != len(judged):
            msg = "a scope member has 2 outcomes"
            raise ValueError(msg)
        if not set(judged) <= set(self.scope):
            msg = "an outcome is for a dataset outside the scope"
            raise ValueError(msg)
        return self


class MemberStatus(BaseModel):
    """The status of one scope member.

    Attributes:
        member (ContentHash): The dataset revision.
        status (MemberStatusValue): Its verdict, or ``open``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    member: ContentHash
    status: MemberStatusValue


class ClaimStatus(BaseModel):
    """The status of a claim: the member vector and, if any, the claim-level status.

    Attributes:
        members (tuple[MemberStatus, ...]): One entry per scope member, in scope order.
        overall (ClaimStatusValue | None): With a ScopeRule, the scalar it gives; without
            one, ``mixed`` when the members' verdicts differ and None otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    members: tuple[MemberStatus, ...]
    overall: ClaimStatusValue | None


def register_scope_rule(claim: Claim, rule: ScopeRule) -> Claim:
    """Give a claim its ScopeRule, before any verdict exists.

    Args:
        claim (Claim): The claim.
        rule (ScopeRule): The rule.

    Returns:
        Claim: A new claim with the rule.

    Raises:
        ClaimError: If the claim already holds an outcome or a rule.
    """
    name = shorten(claim.name)
    if claim.outcomes:
        problem = (
            f"claim {name} already holds {len(claim.outcomes)} outcome(s); a ScopeRule is "
            "registered before the first outcome"
        )
        raise ClaimError(problem, _NEW_CLAIM)
    if claim.scope_rule is not None:
        problem = f"claim {name} already has a ScopeRule"
        raise ClaimError(problem, _NEW_CLAIM)
    return Claim(name=claim.name, scope=claim.scope, scope_rule=rule, outcomes=claim.outcomes)


def record_outcome(claim: Claim, member: ContentHash, verdict: Verdict) -> Claim:
    """Add the verdict on one scope member.

    Args:
        claim (Claim): The claim.
        member (ContentHash): The dataset revision; must be in the scope.
        verdict (Verdict): The verdict.

    Returns:
        Claim: A new claim with the outcome appended.

    Raises:
        ClaimError: If the member is outside the scope or already has an outcome.
    """
    name = shorten(claim.name)
    if member not in claim.scope:
        problem = f"claim {name} does not cover {shorten(member)}"
        raise ClaimError(problem, "record the outcome on a claim whose scope holds the dataset")
    if any(outcome.member == member for outcome in claim.outcomes):
        problem = f"claim {name} already holds an outcome for {member}"
        raise ClaimError(problem, "keep the first outcome; a new verdict needs a new claim")
    outcome = MemberOutcome(member=member, verdict=verdict)
    return Claim(
        name=claim.name,
        scope=claim.scope,
        scope_rule=claim.scope_rule,
        outcomes=(*claim.outcomes, outcome),
    )


def claim_status(claim: Claim) -> ClaimStatus:
    """Give the status vector of a claim and its claim-level status.

    Args:
        claim (Claim): The claim.

    Returns:
        ClaimStatus: One entry per scope member, plus the rule's scalar or ``mixed``.
    """
    verdicts = {outcome.member: outcome.verdict for outcome in claim.outcomes}
    members = tuple(
        MemberStatus(member=member, status=verdicts.get(member, "open")) for member in claim.scope
    )
    overall: ClaimStatusValue | None
    if claim.scope_rule is not None:
        overall = _scalar(claim.scope_rule, tuple(m.status for m in members))
    elif len({outcome.verdict for outcome in claim.outcomes}) > 1:
        overall = "mixed"
    else:
        overall = None
    return ClaimStatus(members=members, overall=overall)


def _scalar(rule: ScopeRule, statuses: tuple[MemberStatusValue, ...]) -> ClaimStatusValue:
    """Give the scalar a rule gives over complete member statuses.

    Args:
        rule (ScopeRule): The rule.
        statuses (tuple[MemberStatusValue, ...]): The member statuses, at least 1.

    Returns:
        ClaimStatusValue: ``open`` while a member has no verdict, else ``over`` when the rule
        holds and ``inconclusive`` when it does not.
    """
    if "open" in statuses:
        return "open"
    hits = sum(1 for status in statuses if status == rule.over)
    match rule.kind:
        case "all":
            holds = hits == len(statuses)
        case "any":
            holds = hits >= 1
        case "min_fraction":
            # exact rationals: 0.1 is 1/10, not the float above it (``or 1`` only narrows the type)
            holds = Fraction(hits, len(statuses)) >= Fraction(str(rule.fraction or 1))
        case _:
            assert_never(rule.kind)
    return rule.over if holds else "inconclusive"
