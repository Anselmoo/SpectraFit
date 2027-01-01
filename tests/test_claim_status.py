"""Claim status per scope member, with a pre-registered ScopeRule."""

import hashlib

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.project.claims import (
    Claim,
    ClaimError,
    ScopeRule,
    Verdict,
    claim_status,
    record_outcome,
    register_scope_rule,
)

VERDICTS: tuple[Verdict, ...] = ("supported", "refuted", "inconclusive", "unresolved")


def _rev(label: str) -> str:
    """Give a dataset revision id for a label.

    Returns:
        str: ``sha256:`` and the hex digest of the label.
    """
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


T150 = _rev("T150K")
T080 = _rev("T080K")
T020 = _rev("T020K")


def _claim(*scope: str) -> Claim:
    """Give a claim without outcomes over the given revisions.

    Returns:
        Claim: The claim, named ``seq2``.
    """
    return Claim(name="seq2", scope=scope)


def test_two_datasets_with_different_outcomes_report_mixed_without_a_rule() -> None:
    claim = record_outcome(record_outcome(_claim(T150, T080), T150, "refuted"), T080, "unresolved")

    status = claim_status(claim)

    assert status.overall == "mixed"


def test_an_open_member_does_not_make_a_claim_mixed() -> None:
    claim = record_outcome(_claim(T150, T080), T150, "refuted")

    assert claim_status(claim).overall is None


def test_no_scalar_without_a_rule_when_the_members_agree() -> None:
    claim = record_outcome(record_outcome(_claim(T150, T080), T150, "refuted"), T080, "refuted")

    assert claim_status(claim).overall is None


def test_status_is_a_vector_with_one_entry_per_scope_member_in_scope_order() -> None:
    claim = record_outcome(_claim(T150, T080, T020), T080, "supported")

    status = claim_status(claim)

    assert [(m.member, m.status) for m in status.members] == [
        (T150, "open"),
        (T080, "supported"),
        (T020, "open"),
    ]


@given(
    size=st.integers(min_value=1, max_value=8),
    verdicts=st.lists(st.sampled_from(VERDICTS) | st.none(), min_size=8, max_size=8),
)
def test_vector_length_equals_the_scope_size(size: int, verdicts: list[Verdict | None]) -> None:
    scope = tuple(_rev(f"ds{i}") for i in range(size))
    claim = _claim(*scope)
    for member, verdict in zip(scope, verdicts, strict=False):
        if verdict is not None:
            claim = record_outcome(claim, member, verdict)

    status = claim_status(claim)

    assert len(status.members) == size
    assert tuple(m.member for m in status.members) == scope
    given_verdicts = {v for v in verdicts[:size] if v is not None}
    assert status.overall == ("mixed" if len(given_verdicts) > 1 else None)


def test_a_rule_registered_before_the_outcomes_gives_its_scalar() -> None:
    rule = ScopeRule(kind="any", over="refuted")
    claim = register_scope_rule(_claim(T150, T080), rule)
    claim = record_outcome(record_outcome(claim, T150, "refuted"), T080, "unresolved")

    status = claim_status(claim)

    assert status.overall == "refuted"
    assert [m.status for m in status.members] == ["refuted", "unresolved"]


def test_a_rule_registered_after_an_outcome_is_refused() -> None:
    claim = record_outcome(_claim(T150, T080), T150, "refuted")

    with pytest.raises(ClaimError, match="before the first outcome"):
        register_scope_rule(claim, ScopeRule(kind="all", over="refuted"))


def test_a_second_rule_is_refused() -> None:
    claim = register_scope_rule(_claim(T150), ScopeRule(kind="all", over="refuted"))

    with pytest.raises(ClaimError, match="already has a ScopeRule"):
        register_scope_rule(claim, ScopeRule(kind="any", over="refuted"))


@pytest.mark.parametrize(
    ("rule", "verdicts", "expected"),
    [
        (ScopeRule(kind="all", over="refuted"), ("refuted", "refuted", "refuted"), "refuted"),
        (
            ScopeRule(kind="all", over="refuted"),
            ("refuted", "refuted", "supported"),
            "inconclusive",
        ),
        (ScopeRule(kind="any", over="supported"), ("refuted", "refuted", "supported"), "supported"),
        (
            ScopeRule(kind="any", over="supported"),
            ("refuted", "refuted", "refuted"),
            "inconclusive",
        ),
        (
            ScopeRule(kind="min_fraction", over="refuted", fraction=2 / 3),
            ("refuted", "refuted", "supported"),
            "refuted",
        ),
        (
            ScopeRule(kind="min_fraction", over="refuted", fraction=0.7),
            ("refuted", "refuted", "supported"),
            "inconclusive",
        ),
    ],
)
def test_each_rule_kind_gives_over_when_it_holds_and_inconclusive_otherwise(
    rule: ScopeRule, verdicts: tuple[Verdict, ...], expected: str
) -> None:
    scope = (T150, T080, T020)
    claim = register_scope_rule(_claim(*scope), rule)
    for member, verdict in zip(scope, verdicts, strict=True):
        claim = record_outcome(claim, member, verdict)

    assert claim_status(claim).overall == expected


@pytest.mark.parametrize("size", [5, 10])
def test_min_fraction_holds_at_its_decimal_value(size: int) -> None:
    scope = tuple(_rev(f"ds{i}") for i in range(size))
    rule = ScopeRule(kind="min_fraction", over="refuted", fraction=1 / size)
    claim = register_scope_rule(_claim(*scope), rule)
    for index, member in enumerate(scope):
        claim = record_outcome(claim, member, "refuted" if index == 0 else "supported")

    assert claim_status(claim).overall == "refuted"


def test_a_rule_stays_open_while_a_member_has_no_verdict() -> None:
    claim = register_scope_rule(_claim(T150, T080), ScopeRule(kind="any", over="refuted"))
    claim = record_outcome(claim, T150, "refuted")

    assert claim_status(claim).overall == "open"


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "min_fraction", "over": "refuted"},
        {"kind": "all", "over": "refuted", "fraction": 0.5},
        {"kind": "min_fraction", "over": "refuted", "fraction": 0.0},
        {"kind": "min_fraction", "over": "refuted", "fraction": 1.5},
        {"kind": "majority", "over": "refuted"},
    ],
)
def test_a_malformed_rule_is_refused(fields: dict[str, str | float]) -> None:
    with pytest.raises(ValidationError):
        ScopeRule.model_validate(fields)


def test_an_outcome_outside_the_scope_or_repeated_is_refused() -> None:
    claim = record_outcome(_claim(T150, T080), T150, "refuted")

    with pytest.raises(ClaimError, match="does not cover"):
        record_outcome(claim, T020, "refuted")
    with pytest.raises(ClaimError, match="already holds an outcome"):
        record_outcome(claim, T150, "supported")


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "c", "scope": ()},
        {"name": "c", "scope": (T150, T150)},
        {
            "name": "c",
            "scope": (T150,),
            "outcomes": (
                {"member": T150, "verdict": "refuted"},
                {"member": T150, "verdict": "supported"},
            ),
        },
        {"name": "c", "scope": (T150,), "outcomes": ({"member": T080, "verdict": "refuted"},)},
    ],
)
def test_a_malformed_claim_is_refused(
    fields: dict[str, str | tuple[str, ...] | tuple[dict[str, str], ...]],
) -> None:
    with pytest.raises(ValidationError):
        Claim.model_validate(fields)


@pytest.mark.parametrize(
    ("outcomes", "problem"),
    [
        pytest.param(
            (("a", "refuted"),),
            "claim 'seq2' already holds 1 outcome(s); a ScopeRule is registered before the first "
            "outcome",
            id="outcomes",
        ),
        pytest.param((), "claim 'seq2' already has a ScopeRule", id="rule"),
    ],
)
def test_a_late_rule_is_refused_by_the_name_of_its_claim(
    outcomes: tuple[tuple[str, Verdict], ...], problem: str
) -> None:
    claim = _claim(_rev("a"))
    rule = ScopeRule(kind="all", over="refuted")
    if outcomes:
        for label, verdict in outcomes:
            claim = record_outcome(claim, _rev(label), verdict)
    else:
        claim = register_scope_rule(claim, rule)
    with pytest.raises(ClaimError) as raised:
        register_scope_rule(claim, rule)
    assert raised.value.problem == problem
    assert raised.value.next_step == (
        "create a new claim with this rule and record its outcomes there"
    )
