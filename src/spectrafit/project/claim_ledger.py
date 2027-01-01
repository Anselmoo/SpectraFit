r"""The claim ledger: claims with a falsification rule, and the verdicts between them.

An experiment puts claims such as "the edge needs two components" against each other. Each one is
registered with `NewClaim`, together with the rule that will refute it; a claim without a rule is
refused, and a name is registered once, so the rule of a claim never changes. The
ledger does not judge whether a claim came before its runs: the order of the log shows it.
`SelectClaim` then compares two claims by one stored run each. Both runs must be fits of the
same spectrum, and that spectrum must lie in the scope of both claims.

The criterion is the one both rules name. It is computed from the recomputed chi-square stored
with each run, by the formulas below. With :math:`n` unmasked points and :math:`k` free parameters:

- ``aic`` with a sigma: :math:`\chi^2 + 2k`;
- ``aic`` without one, in the small-sample form ``aicc``:
  :math:`n \ln(\mathrm{RSS}/n) + 2K + 2K(K+1)/(n-K-1)` with :math:`K = k + 1`;
- ``bic``: the same fit term plus :math:`k \ln n`.

The lower value wins. The losing claim is ``refuted``, and the winning one ``supported``, if the
difference exceeds the margin of the losing claim's rule; otherwise both are ``unresolved``. The
losing claim stays in the ledger either way: its verdict is listed as a negative result.

Two fits of one minimum do not end at the same bits, so a difference is read only as far as the
fits resolve it. A fit counts as converged when a further step would lower :math:`\chi^2` by at
most :math:`\tau = 10^{-3}`, or, without a sigma, :math:`\mathrm{RSS}/s^2` with
:math:`s^2 = \mathrm{RSS}/\nu` and :math:`\nu` degrees of freedom. Its criterion is therefore
fixed to :math:`\tau`, or to :math:`n \tau / \nu`, plus the rounding of :math:`\chi^2` itself.
A difference within that has no winner and is refused, and one that exceeds the margin by no
more than that does not refute.

There is no file of its own. Both steps are operations, so each commit is one line of the operation
log, and `claim_ledger` reads the claims back from those lines. The line of a selection holds the
whole verdict. It is computed, never taken from the caller, and the listing computes it again
from the stored runs each time. The arithmetic is decimal with correctly rounded logarithms.
"""

import math
from collections.abc import Iterable
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Annotated, ClassVar, Final, Literal, Self, assert_never, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.project.claims import (
    Claim,
    ClaimError,
    ClaimStatus,
    ScopeRule,
    Verdict,
    claim_status,
    record_outcome,
)
from spectrafit.project.collection_steps import CollectionError, require_distinct, require_known
from spectrafit.project.document_index import bound_session
from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import RunId
from spectrafit.project.operation_log import LogCheck, Operation
from spectrafit.project.session import ProjectSession
from spectrafit.project.staleness import StaleAtBirth, lineages
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal, masked_of
from spectrafit.project.uncertainty import T0Diagnostics, VerdictReason
from spectrafit.signal.zero import EPS, is_zero_residual, residual_scale
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step

type ClaimName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
"""The name of a claim: a letter or digit, then up to 63 letters, digits, ``_`` or ``-``."""

type ClaimCriterion = Literal["aic", "bic"]
"""The criterion a falsification rule names before the runs are compared."""

type CriterionForm = Literal["aic", "aicc", "bic"]
"""The form that was computed: ``aicc`` is ``aic`` for data without a sigma."""

type VerdictCheck = Literal["holds", "stale", "broken"]
"""What the stored runs say of a verdict now: the same bits; the same, but an input of a run was
superseded since; or not the same."""

_CRITERION_TEXT: Final[dict[ClaimCriterion, str]] = {
    "aic": "aic (aicc without a sigma)",
    "bic": "bic",
}
_MOST_MEMBERS: Final = 1000
_LIST: Final = "list the claims with sf project list-claims"
_SIGNALS: Final = frozenset({RawSignal.DOC_TYPE, PreparedSignal.DOC_TYPE})
_UNCONVERGED: Final[frozenset[VerdictReason]] = frozenset(
    {"non_stationary_endpoint", "stationarity_not_checked"}
)
CONVERGED_WITHIN: Final = 1e-3
"""How far chi-square may lie above its minimum in a converged fit: the tolerance of the
stationarity check. It is fixed here, so a later change of that check does not change a stored
verdict."""

ROUNDING: Final = 16 * EPS
"""The relative rounding of chi-square, on the scale of the residual times the data."""

_EXACT: Final = Context(prec=50, rounding=ROUND_HALF_EVEN)


class FalsificationRule(BaseModel):
    """What refutes a claim, fixed when the claim is registered.

    The claim is refuted if its criterion exceeds the one of the claim it is compared with by more
    than the margin, beyond what converged fits resolve (about 0.001, see the module).

    Attributes:
        criterion (ClaimCriterion): ``aic`` or ``bic``.
        margin (float): The difference that is still tolerated; 0 or more.

    Examples:
        >>> FalsificationRule(criterion="aic", margin=10.0).margin
        10.0
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion: ClaimCriterion
    margin: float = Field(ge=0, allow_inf_nan=False)


class JudgedClaim(BaseModel):
    """One side of a verdict.

    Attributes:
        claim (ClaimName): The claim.
        outcome (Verdict): What the verdict says of it for this spectrum.
        value (float): Its criterion.
        chi2 (float): The recomputed chi-square of its run, or the RSS without a sigma.
        n_free (int): The free parameters of its run.
        run_id (RunId): The run, as the run ledger names it.
        run (ContentHash): The content id of the run's stored result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: ClaimName
    outcome: Verdict
    value: float = Field(allow_inf_nan=False)
    chi2: float = Field(ge=0, allow_inf_nan=False)
    n_free: int = Field(ge=0)
    run_id: RunId
    run: ContentHash


class ClaimVerdict(BaseModel):
    """The model selection between two claims.

    Attributes:
        winner (JudgedClaim): The claim with the lower criterion.
        loser (JudgedClaim): The other one.
        criterion (ClaimCriterion): The criterion both rules name.
        form (CriterionForm): The form that was computed.
        difference (float): The criterion of the loser minus the one of the winner.
        member (ContentHash): The spectrum both runs fit.
        n_points (int): Its unmasked points.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    winner: JudgedClaim
    loser: JudgedClaim
    criterion: ClaimCriterion
    form: CriterionForm
    difference: float = Field(gt=0, allow_inf_nan=False)
    member: ContentHash
    n_points: int = Field(ge=1)


class RecordedVerdict(BaseModel):
    """A verdict of the ledger and what the stored runs say of it now.

    Attributes:
        operation_id (int): Its line in the operation log.
        check (VerdictCheck): Whether computing it again gives the same.
        reason (str | None): Why it does not hold; None for one that does.
        verdict (ClaimVerdict): The verdict as it was stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: int
    check: VerdictCheck
    reason: str | None = None
    verdict: ClaimVerdict


class RegisteredClaim(BaseModel):
    """A claim of the ledger.

    Attributes:
        name (ClaimName): Its name.
        statement (str): What it says.
        falsification (FalsificationRule): What refutes it.
        scope_rule (ScopeRule | None): The rule for one status over the whole scope, if any.
        status (ClaimStatus): Its status for each spectrum of its scope.
        negative_results (tuple[ClaimVerdict, ...]): The verdicts it lost.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ClaimName
    statement: str
    falsification: FalsificationRule
    scope_rule: ScopeRule | None = None
    status: ClaimStatus
    negative_results: tuple[ClaimVerdict, ...] = ()


class ClaimLedger(BaseModel):
    """The claims of a project and the verdicts between them.

    Attributes:
        claims (tuple[RegisteredClaim, ...]): The claims, in the order they were registered.
        verdicts (tuple[RecordedVerdict, ...]): The verdicts, in the order they were stored.
        unread_lines (tuple[int, ...]): The ``operation_id`` of each log line that should change
            the ledger and cannot, because it is damaged. Empty for a log nobody edited.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claims: tuple[RegisteredClaim, ...]
    verdicts: tuple[RecordedVerdict, ...] = ()
    unread_lines: tuple[int, ...] = ()

    def named(self, name: str) -> RegisteredClaim:
        """Give the claim of a name.

        Args:
            name (str): The name.

        Returns:
            RegisteredClaim: The claim as it is now.

        Raises:
            ClaimError: There is none.
        """
        for claim in self.claims:
            if claim.name == name:
                return claim
        problem = f"the project has no claim {name!r}"
        raise ClaimError(problem, _LIST)

    def lines(self) -> tuple[str, ...]:
        """Write the ledger for a reader: no hash and no run id, which ``--json`` gives.

        Returns:
            tuple[str, ...]: For each claim its status and its statement, then, indented, its
                falsification rule and each negative result.
        """
        if not self.claims:
            return ("no claims",)
        written: list[str] = []
        for claim in self.claims:
            rule = claim.falsification
            criterion = _CRITERION_TEXT[rule.criterion]
            written += [
                f"{claim.name}: {_status_text(claim.status)} - {shorten(claim.statement, 200)}",
                f"  refuted if its {criterion} is more than {rule.margin:g} above the rival's",
                *(f"  negative result: {_loss_text(lost)}" for lost in claim.negative_results),
            ]
        return tuple(written)

    def warnings(self) -> tuple[str, ...]:
        """Write what a reader must know before trusting the ledger.

        Returns:
            tuple[str, ...]: One line per verdict that does not hold any more and per damaged line
                of the log.
        """
        return (
            *(
                f"the verdict of operation {v.operation_id} is {v.check}; --json says why"
                for v in self.verdicts
                if v.check != "holds"
            ),
            *(f"line {number} of the operation log cannot be used" for number in self.unread_lines),
        )


def _status_text(status: ClaimStatus) -> str:
    """Write a claim's status, counting the spectra where it has several.

    Args:
        status (ClaimStatus): The status.

    Returns:
        str: E.g. ``refuted`` or ``mixed (refuted 1, supported 2)``.
    """
    found = [member.status for member in status.members]
    if len(found) == 1:
        return found[0]
    counts = ", ".join(f"{word} {found.count(word)}" for word in dict.fromkeys(found))
    return counts if status.overall is None else f"{status.overall} ({counts})"


def _loss_text(verdict: ClaimVerdict) -> str:
    winner, loser = verdict.winner, verdict.loser
    return (
        f"{loser.outcome}, lost to {winner.claim} by {verdict.difference:.6g} "
        f"({verdict.form} {loser.value:.6g} with {loser.n_free} free parameters "
        f"against {winner.value:.6g} with {winner.n_free})"
    )


@register_step
class NewClaim(Step):
    """Register a claim with the rule that will refute it, before its runs are compared.

    Attributes:
        name (ClaimName): The claim's name, used once in a project.
        statement (str): What the claim says, in words.
        falsification (FalsificationRule | None): What refutes it. Every claim needs one: a step
            without it is refused with `ClaimError`, with the same words at every door.
        scope (tuple[ContentHash, ...]): The spectra it is about, exactly as they are fitted.
        scope_rule (ScopeRule | None): The rule that gives one status over several spectra.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "new_claim"
    summary: ClassVar[str] = (
        "Register a claim about spectra of the bound project, such as how many components they "
        "need, with the falsification rule that will refute it. The rule is mandatory and cannot "
        "be changed afterwards."
    )
    output_model: ClassVar[type[BaseModel]] = RegisteredClaim
    effect: ClassVar[Effect] = "operation"

    name: ClaimName
    statement: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    falsification: FalsificationRule | None = Field(
        default=None, description="Mandatory: the criterion and the margin that refute the claim."
    )
    scope: tuple[ContentHash, ...] = Field(min_length=1, max_length=_MOST_MEMBERS)
    scope_rule: ScopeRule | None = None

    @field_validator("scope")
    @classmethod
    def _distinct(cls, scope: tuple[str, ...]) -> tuple[str, ...]:
        return require_distinct(scope)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> RegisteredClaim:
        """Check the claim and give it as the commit will record it.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the claim is the same from every door.

        Returns:
            RegisteredClaim: The claim, open for every spectrum of its scope.
        """
        project = bound_session(fetch, "a claim is registered")
        _check_new(project, self, project.operations.entries())
        return _registered(_held_from(self), ())


@register_step
class SelectClaim(Step):
    """Compare two claims by one stored run each, and store the verdict.

    Attributes:
        claims (tuple[ClaimName, ClaimName]): The two claims.
        runs (tuple[ContentHash, ...]): The stored fit result that stands for each claim, in the
            same order. Both are fits of one spectrum.
        verdict (ClaimVerdict | None): Left out, it is computed; the recorded step always holds it.
            One that differs from what the runs give is refused.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "select_claim"
    summary: ClassVar[str] = (
        "Select between two claims of the bound project by one stored fit result each, of the "
        "same spectrum, with the criterion their falsification rules name. The verdict is stored, "
        "and the losing claim stays in the ledger as a negative result. It is final: an undo does "
        "not take it back."
    )
    output_model: ClassVar[type[BaseModel]] = ClaimVerdict
    effect: ClassVar[Effect] = "operation"

    claims: tuple[ClaimName, ClaimName]
    runs: tuple[ContentHash, ...] = Field(min_length=2, max_length=2)
    verdict: ClaimVerdict | None = Field(
        default=None, description="Leave it out: it is computed from the stored runs."
    )

    @model_validator(mode="after")
    def _two_of_each(self) -> Self:
        """Require two different claims and two different runs.

        Returns:
            Self: The step.

        Raises:
            ValueError: A claim is compared with itself, or one run stands for both.
        """
        if len(set(self.claims)) != len(self.claims) or len(set(self.runs)) != len(self.runs):
            message = "a selection compares two different claims by two different runs"
            raise ValueError(message)
        return self

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ClaimVerdict:
        """Compute the verdict from the stored runs; write nothing.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the verdict is the same from every door.

        Returns:
            ClaimVerdict: The verdict.
        """
        project = bound_session(fetch, "claims are compared")
        return _checked_verdict(project, self, project.operations.entries())


@register_step
class ListClaims(Step):
    """List the claims of the bound project and their verdicts; a view, it writes nothing."""

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "list_claims"
    summary: ClassVar[str] = (
        "List the claims of the bound project with their falsification rules, their status and the "
        "negative results of the claims that lost. Each verdict is computed again from its stored "
        "runs."
    )
    output_model: ClassVar[type[BaseModel]] = ClaimLedger
    effect: ClassVar[Effect] = "view"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ClaimLedger:
        """Read the ledger from the operation log of the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the ledger is the same from every door.

        Returns:
            ClaimLedger: The claims and the verdicts.
        """
        return claim_ledger(bound_session(fetch, "claims are listed"))


class _Held(BaseModel):
    """A claim while the log is read.

    Attributes:
        claim (Claim): Its name, scope, scope rule and outcomes.
        statement (str): What it says.
        falsification (FalsificationRule): What refutes it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: Claim
    statement: str
    falsification: FalsificationRule


class _Run(BaseModel):
    """What a criterion needs from one stored run.

    Attributes:
        run (ContentHash): The content id of the stored result.
        run_id (RunId): The run in the run ledger.
        member (ContentHash): The spectrum it fits.
        chi2 (float): The recomputed chi-square, or the RSS without a sigma.
        n_points (int): The unmasked points.
        n_free (int): The free parameters.
        weighted (bool): Whether the spectrum has a sigma.
        resolution (float): How far the fit fixes its criterion.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: ContentHash
    run_id: RunId
    member: ContentHash
    chi2: float
    n_points: int
    n_free: int
    weighted: bool
    resolution: float


def criterion_value(
    criterion: ClaimCriterion, *, chi2: float, n_points: int, n_free: int, weighted: bool
) -> tuple[CriterionForm, float]:
    """Compute the criterion of a fit, rounded once from 50 digits.

    Args:
        criterion (ClaimCriterion): The criterion.
        chi2 (float): The recomputed chi-square, or the RSS without a sigma; then it is positive.
        n_points (int): The unmasked points.
        n_free (int): The free parameters, without fixed and tied ones.
        weighted (bool): Whether the data have a sigma.

    Returns:
        tuple[CriterionForm, float]: The form that was used and its value.

    Raises:
        ClaimError: ``aic`` without a sigma on fewer than ``n_free + 3`` points.

    Examples:
        >>> criterion_value("aic", chi2=10.0, n_points=50, n_free=3, weighted=True)
        ('aic', 16.0)
        >>> criterion_value("aic", chi2=8.0, n_points=8, n_free=2, weighted=False)
        ('aicc', 12.0)
    """
    with localcontext(_EXACT):
        n, k = Decimal(n_points), Decimal(n_free)
        fit = Decimal(chi2) if weighted else n * (Decimal(chi2) / n).ln()
        match criterion:
            case "bic":
                return "bic", float(fit + k * n.ln())
            case "aic" if weighted:
                return "aic", float(fit + 2 * k)
            case "aic":
                counted = k + 1
                spare = n - counted - 1
                if spare < 1:
                    problem = f"{n_points} points are too few for the AICc of {n_free} parameters"
                    raise ClaimError(problem, "register claims whose rule names bic")
                correction = 2 * counted * (counted + 1) / spare
                return "aicc", float(fit + 2 * counted + correction)
            case _:
                assert_never(criterion)


def decided(
    difference: float, *, margin: float, resolution: float
) -> Literal["tie", "unresolved", "refuted"]:
    """Say what a difference of two criteria decides, read only as far as the fits resolve it.

    Args:
        difference (float): The criterion of the loser minus the one of the winner, 0 or more.
        margin (float): The margin of the losing claim's rule.
        resolution (float): How far the two fits fix their criteria.

    Returns:
        Literal['tie', 'unresolved', 'refuted']: ``tie`` for a difference that may be zero,
            ``refuted`` for one that is above the margin whatever the fits left open.

    Examples:
        >>> decided(1e-11, margin=0.0, resolution=1e-3)
        'tie'
        >>> decided(2.0, margin=2.0, resolution=1e-3), decided(2.1, margin=2.0, resolution=1e-3)
        ('unresolved', 'refuted')
    """
    if difference <= resolution:
        return "tie"
    return "refuted" if difference - margin > resolution else "unresolved"


def _resolution(chi2: float, signal: RawSignal | PreparedSignal, n_points: int, dof: int) -> float:
    """Say how far a converged fit fixes its criterion, as the module describes it.

    Args:
        chi2 (float): The recomputed chi-square, or the RSS without a sigma; then it is positive.
        signal (RawSignal | PreparedSignal): The spectrum.
        n_points (int): Its unmasked points.
        dof (int): The degrees of freedom; positive without a sigma, where no fit converges
            otherwise.

    Returns:
        float: The limit, in units of the criterion.
    """
    sigma = signal.sigma
    data = signal.values if sigma is None else signal.values / sigma
    scale = residual_scale(data.tolist(), masked_of(signal))
    rounding = ROUNDING * math.sqrt(chi2) * math.sqrt(scale)
    if sigma is None:
        return n_points * (CONVERGED_WITHIN / dof + rounding / chi2)
    return CONVERGED_WITHIN + rounding


def _held_from(step: NewClaim) -> _Held:
    """Make the claim a registration leaves behind.

    Args:
        step (NewClaim): The registration.

    Returns:
        _Held: The claim, without an outcome.

    Raises:
        ClaimError: The step has no falsification rule.
    """
    if step.falsification is None:
        problem = f"the claim {step.name!r} has no falsification rule"
        raise ClaimError(
            problem, "say what refutes it: a criterion, aic or bic, and the margin it may lose by"
        )
    return _Held(
        claim=Claim(name=step.name, scope=step.scope, scope_rule=step.scope_rule),
        statement=step.statement,
        falsification=step.falsification,
    )


def _with_claim(held: dict[str, _Held], step: NewClaim) -> dict[str, _Held]:
    """Add a registration to the claims; names that differ only in case are one name.

    Args:
        held (dict[str, _Held]): The claims before it.
        step (NewClaim): The registration.

    Returns:
        dict[str, _Held]: The claims after it.

    Raises:
        ClaimError: The name is in use, or the step has no falsification rule.
    """
    used = next((name for name in held if name.lower() == step.name.lower()), None)
    if used is not None:
        problem = f"the project already has a claim {used!r}, and its rule cannot change"
        raise ClaimError(problem, "register the new claim under another name")
    return {**held, step.name: _held_from(step)}


def _with_verdict(held: dict[str, _Held], verdict: ClaimVerdict) -> dict[str, _Held]:
    after = dict(held)
    for side in (verdict.winner, verdict.loser):
        before = _named(held, side.claim)
        claim = record_outcome(before.claim, verdict.member, side.outcome)
        after[side.claim] = before.model_copy(update={"claim": claim})
    return after


def _named(held: dict[str, _Held], name: str) -> _Held:
    if name not in held:
        problem = f"the project has no claim {name!r}"
        raise ClaimError(problem, _LIST)
    return held[name]


def _stored_verdict(step: SelectClaim) -> ClaimVerdict:
    """Read the verdict a recorded selection holds.

    Args:
        step (SelectClaim): The recorded step.

    Returns:
        ClaimVerdict: Its verdict.

    Raises:
        ClaimError: It holds none, or one about other claims or runs.
    """
    verdict = step.verdict
    if verdict is not None:
        sides = {(side.claim, side.run) for side in (verdict.winner, verdict.loser)}
        if sides == set(zip(step.claims, step.runs, strict=True)):
            return verdict
    problem = "a recorded selection holds no verdict on its own claims"
    raise ClaimError(problem, "restore the log from version control")


class _Read(BaseModel):
    """The ledger as the log gives it.

    Attributes:
        held (dict[str, _Held]): The claims by name.
        selections (tuple[tuple[int, SelectClaim, dict[str, _Held]], ...]): Each stored selection
            with its ``operation_id`` and the claims before it.
        unread (tuple[int, ...]): The lines that could not be used.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    held: dict[str, _Held]
    selections: tuple[tuple[int, SelectClaim, dict[str, _Held]], ...]
    unread: tuple[int, ...]


def _read(entries: Iterable[Operation]) -> _Read:
    """Apply the lines of a log in order.

    Args:
        entries (Iterable[Operation]): The log.

    Returns:
        _Read: The claims afterwards, the selections and the lines that could not be used.
    """
    held: dict[str, _Held] = {}
    selections: list[tuple[int, SelectClaim, dict[str, _Held]]] = []
    unread: list[int] = []
    for line in entries:
        try:
            if line.kind == NewClaim.kind:
                held = _with_claim(held, NewClaim.model_validate_json(line.parameters_json))
            elif line.kind == SelectClaim.kind:
                step = SelectClaim.model_validate_json(line.parameters_json)
                after = _with_verdict(held, _stored_verdict(step))
                selections.append((line.operation_id, step, held))
                held = after
        except (ClaimError, ValidationError):
            unread.append(line.operation_id)
    return _Read(held=held, selections=tuple(selections), unread=tuple(unread))


def _stored_run(project: ProjectSession, content_id: str) -> _Run:
    """Read what a criterion needs from a stored fit result and the spectrum it fits.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The content id of the result.

    Returns:
        _Run: The numbers and the ids.

    Raises:
        ClaimError: The result is not stored as a run or is no fit of one spectrum, its
            chi-square is unknown, its fit is not known to have converged, or its
            RSS is zero to rounding.
    """
    ledger = project.runs.entries()
    run_id = next((e.run_id for e in ledger if e.stored and e.content_id == content_id), None)
    if run_id is None or not project.store.contains(content_id):
        problem = f"{content_id} is no stored run of the project"
        raise ClaimError(problem, f"store it first: sf project commit --target {content_id}")
    result = project.fetch(content_id)
    if not isinstance(result, ModelledResult) or len(result.parents) != 1:
        problem = f"{content_id} is not the fit of one spectrum"
        raise ClaimError(problem, "name the result of a fit")
    signal = project.fetch(result.parents[0])
    t0 = next((u for u in result.uncertainty if u.method == "t0_covariance"), None)
    diagnostics = None if t0 is None else t0.diagnostics
    if (
        t0 is None
        or not isinstance(diagnostics, T0Diagnostics)
        or diagnostics.chi2 is None
        or not isinstance(signal, RawSignal | PreparedSignal)
    ):
        problem = f"no recomputed chi-square is stored with {content_id}"
        raise ClaimError(problem, "fit the spectrum again and store that run")
    if _UNCONVERGED.intersection(t0.verdict.reasons):
        problem = f"the fit {content_id} is not known to have converged"
        raise ClaimError(problem, "fit again from better start values and store that run")
    masked = masked_of(signal)
    weighted = signal.sigma is not None
    if not weighted and is_zero_residual(diagnostics.chi2, signal.values.tolist(), masked):
        problem = f"the RSS of {content_id} is zero to rounding, so it has no criterion"
        raise ClaimError(problem, "give the spectrum a sigma")
    n_points = len(signal.values) - len(masked)
    return _Run(
        run=content_id,
        run_id=run_id,
        member=result.parents[0],
        chi2=diagnostics.chi2,
        n_points=n_points,
        n_free=n_points - diagnostics.dof,
        weighted=weighted,
        resolution=_resolution(diagnostics.chi2, signal, n_points, diagnostics.dof),
    )


def _judged(project: ProjectSession, step: SelectClaim, held: dict[str, _Held]) -> ClaimVerdict:
    """Compute the verdict of a selection from the claims and the stored runs.

    Args:
        project (ProjectSession): The bound project.
        step (SelectClaim): The selection; its own ``verdict`` is not read.
        held (dict[str, _Held]): The claims before it.

    Returns:
        ClaimVerdict: The verdict; it does not depend on the order of the claims.

    Raises:
        ClaimError: The runs or the rules of the claims cannot be compared, or neither wins.
    """
    claims = tuple(_named(held, name) for name in step.claims)
    criteria = {held_claim.falsification.criterion for held_claim in claims}
    if len(criteria) != 1:
        problem = f"the rules of {step.claims[0]!r} and {step.claims[1]!r} name two criteria"
        raise ClaimError(problem, "compare claims that were registered with one criterion")
    criterion = criteria.pop()
    runs = tuple(_stored_run(project, run) for run in step.runs)
    if runs[0].member != runs[1].member:
        problem = "the two runs fit two spectra, so their criteria do not compare"
        raise ClaimError(problem, "give a run of each claim on the same spectrum")
    sides: list[tuple[float, CriterionForm, _Held, _Run]] = []
    for claim, run in zip(claims, runs, strict=True):
        form, value = criterion_value(
            criterion,
            chi2=run.chi2,
            n_points=run.n_points,
            n_free=run.n_free,
            weighted=run.weighted,
        )
        sides.append((value, form, claim, run))
    best, worst = sorted(sides, key=lambda side: side[0])
    difference = worst[0] - best[0]
    resolution = max(run.resolution for run in runs)
    decision = decided(difference, margin=worst[2].falsification.margin, resolution=resolution)
    if decision == "tie":
        problem = (
            f"the {best[1]} of both runs is {best[0]:.6g} to within the {resolution:.2g} that "
            "their fits resolve, so neither claim wins"
        )
        raise ClaimError(problem, "compare claims whose models differ")
    refuted = decision == "refuted"
    return ClaimVerdict(
        winner=_side(best, "supported" if refuted else "unresolved"),
        loser=_side(worst, "refuted" if refuted else "unresolved"),
        criterion=criterion,
        form=best[1],
        difference=difference,
        member=best[3].member,
        n_points=best[3].n_points,
    )


def _side(judged: tuple[float, CriterionForm, _Held, _Run], outcome: Verdict) -> JudgedClaim:
    value, _, held, run = judged
    return JudgedClaim(
        claim=held.claim.name,
        outcome=outcome,
        value=value,
        chi2=run.chi2,
        n_free=run.n_free,
        run_id=run.run_id,
        run=run.run,
    )


def _superseded(
    project: ProjectSession, runs: tuple[str, ...], entries: tuple[Operation, ...]
) -> str | None:
    """Say which run no longer rests on current inputs.

    Args:
        project (ProjectSession): The bound project.
        runs (tuple[str, ...]): The content ids of the runs.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        str | None: The run and why, or None if both are current.
    """
    found = lineages(project, runs, entries)
    for run in runs:
        state = found.state(run)
        if state.state == "stale" or state.superseded_by is not None:
            return f"the run {run} or an input of it was superseded"
    return None


def _checked_verdict(
    project: ProjectSession, step: SelectClaim, entries: tuple[Operation, ...]
) -> ClaimVerdict:
    """Compute the verdict a selection may store now.

    Args:
        project (ProjectSession): The bound project.
        step (SelectClaim): The selection.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        ClaimVerdict: The verdict.

    Raises:
        ClaimError: The spectrum is outside the scope of a claim or judged already, or the step
            brings another verdict than its runs give.
        StaleAtBirth: A run rests on an input that was superseded.
    """
    held = _read(entries).held
    verdict = _judged(project, step, held)
    _with_verdict(held, verdict)
    replaced = _superseded(project, step.runs, entries)
    if replaced is not None:
        raise StaleAtBirth(replaced, "replay it and compare the new run")
    if step.verdict not in {None, verdict}:
        problem = "the verdict of the step is not the one its stored runs give"
        raise ClaimError(problem, "leave the verdict out: it is computed")
    return verdict


def _check_new(project: ProjectSession, step: NewClaim, entries: tuple[Operation, ...]) -> None:
    """Refuse a claim without a rule, with a name in use, or about something unknown.

    Args:
        project (ProjectSession): The bound project.
        step (NewClaim): The registration.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Raises:
        ClaimError: The claim cannot be registered.
    """
    _with_claim(_read(entries).held, step)
    try:
        require_known(project, step.scope)
    except CollectionError as error:
        raise ClaimError(error.problem, error.next_step) from error
    for member in step.scope:
        if project.store.stored_type(member) not in {None, *_SIGNALS}:
            problem = f"{member} is no spectrum"
            raise ClaimError(problem, "name the signals the claim is about, as they are fitted")


def named_selection(step: SelectClaim, project: ProjectSession) -> SelectClaim:
    """Give the selection with its verdict, so its plan hash and its line hold it.

    It refuses nothing: a selection that may not be stored is refused when it is checked, so a door
    first checks the approval it was given. A selection that is stored already gets the same
    verdict again, so its approval is recognised as used.

    Args:
        step (SelectClaim): The selection as given.
        project (ProjectSession): The bound project.

    Returns:
        SelectClaim: The step with its verdict; a step that brings one already is kept.
    """
    if step.verdict is not None:
        return step
    try:
        verdict = _judged(project, step, _read(project.operations.entries()).held)
    except SpectraFitError:
        return step
    return step.model_copy(update={"verdict": verdict})


def claim_check(project: ProjectSession, step: Step, rule: LogCheck | None) -> LogCheck | None:
    """Add to the rule of a commit that the ledger must accept the claim or the verdict.

    The check runs before the step and again under the append lock, so of two processes that
    register one name, or judge one claim, the later one is refused.

    Args:
        project (ProjectSession): The bound project.
        step (Step): The step to commit.
        rule (LogCheck | None): The rule the commit has already.

    Returns:
        LogCheck | None: Both rules for a claim or a selection; the given one otherwise.
    """
    if not isinstance(step, NewClaim | SelectClaim):
        return rule

    def check(entries: tuple[Operation, ...]) -> None:
        if rule is not None:
            rule(entries)
        if isinstance(step, NewClaim):
            _check_new(project, step, entries)
        elif _checked_verdict(project, step, entries) != step.verdict:
            problem = "the project changed while the claims were compared"
            raise ClaimError(problem, "compare them again")

    return check


def _recorded(
    project: ProjectSession,
    selection: tuple[int, SelectClaim, dict[str, _Held]],
    entries: tuple[Operation, ...],
) -> RecordedVerdict:
    """Say whether a stored verdict still follows from its stored runs.

    Args:
        project (ProjectSession): The bound project.
        selection (tuple[int, SelectClaim, dict[str, _Held]]): The line, the step and the claims
            before it.
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        RecordedVerdict: The stored verdict and whether it holds.
    """
    operation_id, step, before = selection
    stored = _stored_verdict(step)
    check: VerdictCheck = "broken"
    reason: str | None = "the stored runs give another verdict"
    try:
        if _judged(project, step, before) == stored:
            reason = _superseded(project, step.runs, entries)
            check = "holds" if reason is None else "stale"
    except (SpectraFitError, OSError) as error:
        reason = str(error)
    return RecordedVerdict(operation_id=operation_id, check=check, reason=reason, verdict=stored)


def recomputed_verdict(project: ProjectSession, operation_id: int) -> ClaimVerdict:
    """Compute a stored verdict again from its stored runs, without reading the stored numbers.

    Args:
        project (ProjectSession): The bound project.
        operation_id (int): The line of the selection in the operation log.

    Returns:
        ClaimVerdict: What the runs and the rules of the claims give.

    Raises:
        ClaimError: The line is no selection of claims.
    """
    for found, step, before in _read(project.operations.entries()).selections:
        if found == operation_id:
            return _judged(project, step, before)
    problem = f"operation {operation_id} is no selection of claims"
    raise ClaimError(problem, _LIST)


def _registered(held: _Held, verdicts: Iterable[ClaimVerdict]) -> RegisteredClaim:
    return RegisteredClaim(
        name=held.claim.name,
        statement=held.statement,
        falsification=held.falsification,
        scope_rule=held.claim.scope_rule,
        status=claim_status(held.claim),
        negative_results=tuple(v for v in verdicts if v.loser.claim == held.claim.name),
    )


def claim_ledger(project: ProjectSession) -> ClaimLedger:
    """Read the claim ledger of a project and compute each verdict again from its stored runs.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        ClaimLedger: The claims, the verdicts and the lines that could not be used.
    """
    entries = project.operations.entries()
    read = _read(entries)
    verdicts = tuple(_recorded(project, selection, entries) for selection in read.selections)
    return ClaimLedger(
        claims=tuple(
            _registered(held, (recorded.verdict for recorded in verdicts))
            for held in read.held.values()
        ),
        verdicts=verdicts,
        unread_lines=read.unread,
    )
