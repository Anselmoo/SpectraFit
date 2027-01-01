"""Server-side confirm tokens: bound to a plan, expiring, single use."""

import pytest
from pydantic import ValidationError

from spectrafit.project.approval import ApprovalDeniedError, ApprovalGate, Reason


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _gate(clock: _Clock, ttl: float = 60.0) -> ApprovalGate:
    return ApprovalGate(ttl_seconds=ttl, clock=clock)


def test_valid_token_redeems_once() -> None:
    gate = _gate(_Clock())
    token = gate.issue("plan-a")
    gate.redeem(token.value, "plan-a")
    with pytest.raises(ApprovalDeniedError) as again:
        gate.redeem(token.value, "plan-a")
    assert again.value.reason == "unknown_or_used"


def test_missing_token_is_refused() -> None:
    with pytest.raises(ApprovalDeniedError) as refused:
        _gate(_Clock()).redeem(None, "plan-a")
    assert refused.value.reason == "missing"


def test_unknown_token_is_refused() -> None:
    with pytest.raises(ApprovalDeniedError) as refused:
        _gate(_Clock()).redeem("guess", "plan-a")
    assert refused.value.reason == "unknown_or_used"


@pytest.mark.parametrize("value", ["\ud800", "x\udcffy", "token\udfff"])
def test_token_with_a_lone_surrogate_is_unknown_and_the_real_token_survives(value: str) -> None:
    # a lone surrogate (JSON "\ud800" reaches Python as one) must give the documented
    # refusal, not a UnicodeEncodeError out of the hash.
    gate = _gate(_Clock())
    token = gate.issue("plan-a")
    with pytest.raises(ApprovalDeniedError) as refused:
        gate.redeem(value, "plan-a")
    assert refused.value.reason == "unknown_or_used"
    assert gate.pending_count == 1
    gate.redeem(token.value, "plan-a")
    assert gate.pending_count == 0


def test_token_for_plan_a_does_not_commit_plan_b_and_is_burnt() -> None:
    gate = _gate(_Clock())
    token = gate.issue("plan-a")
    with pytest.raises(ApprovalDeniedError) as refused:
        gate.redeem(token.value, "plan-b")
    assert refused.value.reason == "plan_mismatch"
    with pytest.raises(ApprovalDeniedError) as burnt:
        gate.redeem(token.value, "plan-a")
    assert burnt.value.reason == "unknown_or_used"


def test_a_token_is_refused_under_another_scope_and_is_burnt() -> None:
    gate = ApprovalGate()
    token = gate.issue("plan-a", scope="/projects/a")
    with pytest.raises(ApprovalDeniedError) as refused:
        gate.redeem(token.value, "plan-a", scope="/projects/b")
    assert refused.value.reason is Reason.PLAN_MISMATCH
    assert gate.pending_count == 0
    same = gate.issue("plan-a", scope="/projects/a")
    assert gate.redeem(same.value, "plan-a", scope="/projects/a") is None


def test_expired_token_is_refused() -> None:
    clock = _Clock()
    gate = _gate(clock, ttl=60.0)
    token = gate.issue("plan-a")
    clock.now += 61.0
    with pytest.raises(ApprovalDeniedError) as refused:
        gate.redeem(token.value, "plan-a")
    assert refused.value.reason == "expired"


def test_token_at_the_last_valid_instant_still_works() -> None:
    clock = _Clock()
    gate = _gate(clock, ttl=60.0)
    token = gate.issue("plan-a")
    clock.now += 60.0
    gate.redeem(token.value, "plan-a")


def test_issue_reports_ttl_and_unique_unguessable_values() -> None:
    gate = _gate(_Clock(), ttl=42.0)
    first, second = gate.issue("p"), gate.issue("p")
    assert first.value != second.value
    assert len(first.value) >= 32
    assert first.expires_in_seconds == 42.0


def test_expired_tokens_are_pruned_and_pending_tokens_are_capped() -> None:
    clock = _Clock()
    gate = ApprovalGate(ttl_seconds=10.0, clock=clock, max_pending=2)
    old = gate.issue("p")
    clock.now += 11.0
    gate.issue("p")
    gate.issue("p")
    gate.issue("p")  # over the cap: the oldest pending token is dropped
    assert gate.pending_count == 2
    with pytest.raises(ApprovalDeniedError):
        gate.redeem(old.value, "p")


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        ApprovalGate(ttl_seconds=0.0)
    with pytest.raises(ValueError, match="max_pending"):
        ApprovalGate(max_pending=0)


# --- mutation-only cases: pin the defaults, the limits and the messages.


def test_default_lifetime_is_five_minutes() -> None:
    assert ApprovalGate().issue("p").expires_in_seconds == 300.0


def test_default_cap_keeps_256_pending_tokens() -> None:
    gate = ApprovalGate()
    for _ in range(300):
        gate.issue("p")
    assert gate.pending_count == 256


def test_smallest_valid_settings_are_accepted() -> None:
    assert ApprovalGate(ttl_seconds=0.5).issue("p").expires_in_seconds == 0.5
    assert ApprovalGate(ttl_seconds=1.0).issue("p").expires_in_seconds == 1.0
    single = ApprovalGate(max_pending=1)
    single.issue("p")
    single.issue("p")
    assert single.pending_count == 1


def test_invalid_settings_have_exact_messages() -> None:
    with pytest.raises(ValueError, match=r"^ttl_seconds must be positive$"):
        ApprovalGate(ttl_seconds=0.0)
    with pytest.raises(ValueError, match=r"^max_pending must be at least 1$"):
        ApprovalGate(max_pending=0)


def test_token_valid_until_the_instant_of_the_next_issue_is_not_pruned() -> None:
    clock = _Clock()
    gate = _gate(clock, ttl=60.0)
    gate.issue("p")
    clock.now += 60.0  # the first token expires exactly now: still valid, so kept
    gate.issue("p")
    assert gate.pending_count == 2


def test_token_has_32_random_bytes_regardless_of_the_stdlib_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("secrets.DEFAULT_ENTROPY", 16)
    assert len(ApprovalGate().issue("p").value) == 43  # 32 bytes, URL-safe base64, no padding


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        (
            Reason.MISSING,
            "A confirm token is required. Next step: run the dry run first and pass its token.",
        ),
        (
            Reason.UNKNOWN_OR_USED,
            "The confirm token is unknown or already used. Next step: run the dry run again.",
        ),
        (Reason.EXPIRED, "The confirm token expired. Next step: run the dry run again."),
        (
            Reason.PLAN_MISMATCH,
            "The confirm token is for a different plan. Next step: run the dry run again.",
        ),
        (
            Reason.PREVIEW_MISSING,
            (
                "A commit that writes files needs the digest of the preview it approves. Next "
                "step: run the dry run, review its planned writes and commit that plan."
            ),
        ),
    ],
)
def test_refusal_messages_are_a_problem_and_a_next_step(reason: Reason, text: str) -> None:
    error = ApprovalDeniedError(reason)
    assert str(error) == text
    assert error.reason is reason


_DIGEST = "sha256:" + "a" * 64


def test_every_reason_has_its_value() -> None:
    assert [reason.value for reason in Reason] == [
        "missing",
        "unknown_or_used",
        "expired",
        "plan_mismatch",
        "preview_missing",
    ]


def test_redeem_gives_back_the_preview_digest_the_dry_run_recorded() -> None:
    gate = _gate(_Clock())
    token = gate.issue("plan-a", _DIGEST)
    assert gate.redeem(token.value, "plan-a") == _DIGEST


def test_a_token_without_a_preview_redeems_to_none() -> None:
    gate = _gate(_Clock())
    assert gate.redeem(gate.issue("plan-a").value, "plan-a") is None
    assert gate.redeem(gate.issue("plan-b", None).value, "plan-b") is None


def test_each_token_keeps_its_own_preview_digest() -> None:
    gate = _gate(_Clock())
    other = "sha256:" + "b" * 64
    first, second = gate.issue("plan-a", _DIGEST), gate.issue("plan-a", other)
    assert gate.redeem(second.value, "plan-a") == other
    assert gate.redeem(first.value, "plan-a") == _DIGEST


@pytest.mark.parametrize("refusal", ["plan", "expired"])
def test_a_refused_redeem_spends_the_token_and_gives_no_digest(refusal: str) -> None:
    clock = _Clock()
    gate = _gate(clock)
    token = gate.issue("plan-a", _DIGEST)
    if refusal == "expired":
        clock.now += 61.0
    with pytest.raises(ApprovalDeniedError):
        gate.redeem(token.value, "plan-b" if refusal == "plan" else "plan-a")
    with pytest.raises(ApprovalDeniedError) as again:
        gate.redeem(token.value, "plan-a")
    assert again.value.reason == "unknown_or_used"
    assert gate.pending_count == 0


def test_a_preview_digest_must_be_a_digest() -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        _gate(_Clock()).issue("plan-a", "not-a-digest")
