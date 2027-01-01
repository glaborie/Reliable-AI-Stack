from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from ras_contracts import GateDecisionType, Proposal, RouteBranch, TaskType
from ras_runtime.gate import (
    GateContext,
    PaymentSnapshot,
    PolicyConfig,
    compute_action_hash,
    evaluate,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)


def own_payment(
    *,
    amount_cents: int = 4000,
    refunded_cents: int = 0,
    customer_id: str = "cus_1042",
    payment_id: str = "pay_4471_b",
    order_id: str = "ord_4471",
) -> PaymentSnapshot:
    return PaymentSnapshot(
        payment_id=payment_id,
        order_id=order_id,
        customer_id=customer_id,
        amount_cents=amount_cents,
        refunded_cents=refunded_cents,
    )


def ctx(**overrides: Any) -> GateContext:
    values: dict[str, Any] = {
        "branch": RouteBranch.agent,
        "task_type": TaskType.refund_dispute,
        "actor_id": "cus_1042",
        "run_id": "run_1",
        "request_id": "req_1",
        "now": NOW,
        "payment": own_payment(),
        "scoped_credentials": ("orders:read", "payments:read", "refunds:write"),
    }
    values.update(overrides)
    return GateContext(**values)


def refund_proposal(
    amount_cents: int = 4000,
    *,
    payment_id: str = "pay_4471_b",
    reason: str = "duplicate charge",
) -> Proposal:
    return Proposal(
        id="p1",
        tool="issue_refund",
        args={
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "reason": reason,
        },
    )


def remember_proposal(
    *,
    kind: str = "semantic",
    content: str = "Prefers email receipts",
) -> Proposal:
    return Proposal(id="p1", tool="remember_fact", args={"kind": kind, "content": content})


def policy(**overrides: Any) -> PolicyConfig:
    return PolicyConfig(**overrides)


def test_policy_config_defaults_and_env_overrides() -> None:
    default = PolicyConfig.from_env({})
    assert default.policy_version == "v3"
    assert default.approval_threshold_cents == 2500
    assert default.max_refund_cents == 10000
    assert default.max_run_refund_cents == 10000
    assert default.writes_per_run == 1
    assert default.write_rate_limit_per_min == 5
    assert default.approval_ttl_seconds == 300
    assert default.writes_disabled is False

    override = PolicyConfig.from_env(
        {
            "RAS_APPROVAL_THRESHOLD_CENTS": "1000",
            "RAS_MAX_REFUND_CENTS": "5000",
            "RAS_MAX_RUN_REFUND_CENTS": "7000",
            "RAS_WRITES_PER_RUN": "2",
            "RAS_WRITE_RATE_LIMIT_PER_MIN": "3",
            "RAS_APPROVAL_TTL_SECONDS": "120",
            "RAS_WRITES_DISABLED": "true",
        }
    )
    assert override.approval_threshold_cents == 1000
    assert override.max_refund_cents == 5000
    assert override.max_run_refund_cents == 7000
    assert override.writes_per_run == 2
    assert override.write_rate_limit_per_min == 3
    assert override.approval_ttl_seconds == 120
    assert override.writes_disabled is True


def test_require_approval_builds_exact_action_line_and_hash() -> None:
    proposal = refund_proposal(4000)
    context = ctx()

    decision = evaluate(proposal, context, policy())

    assert decision.decision == GateDecisionType.require_approval
    assert decision.approval is not None
    expected_hash = compute_action_hash("run_1", "issue_refund", proposal.args, "v3")
    assert decision.approval.action_hash == expected_hash
    assert decision.approval.approval_id == f"appr_{expected_hash[:8]}"
    assert (
        decision.approval.display
        == "Refund $40.00 on payment pay_4471_b for order ord_4471 — reason: duplicate charge"
    )
    assert decision.approval.expires_at == NOW + timedelta(seconds=300)


def test_changed_args_change_action_hash() -> None:
    first = compute_action_hash("run_1", "issue_refund", refund_proposal(4000).args, "v3")
    second = compute_action_hash("run_1", "issue_refund", refund_proposal(4001).args, "v3")
    assert first != second


def test_evaluate_is_pure_and_deterministic() -> None:
    proposal = refund_proposal(4000)
    context = ctx()
    config = policy()
    before_args = dict(proposal.args)

    first = evaluate(proposal, context, config)
    second = evaluate(proposal, context, config)

    assert first == second
    assert proposal.args == before_args
    assert context.payment == own_payment()
