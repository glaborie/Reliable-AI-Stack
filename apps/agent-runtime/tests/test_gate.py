from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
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


def _approved_refund_case() -> tuple[Any, ...]:
    proposal = refund_proposal(4000)
    action_hash = compute_action_hash("run_1", proposal.tool, proposal.args, "v3")
    return (
        "allowed_with_matching_approval",
        proposal,
        ctx(approved_hashes=(action_hash,)),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    )


CASES: list[tuple[Any, ...]] = [
    # schema failures
    (
        "schema_partial_refund_denied",
        refund_proposal(2000),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "partial",
    ),
    (
        "schema_zero_amount_denied",
        refund_proposal(0),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "at least 1",
    ),
    (
        "schema_empty_reason_denied",
        refund_proposal(4000, reason=""),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "reason",
    ),
    (
        "schema_long_reason_denied",
        refund_proposal(4000, reason="x" * 201),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "reason",
    ),
    (
        "schema_missing_payment_denied",
        refund_proposal(4000),
        ctx(payment=None),
        policy(),
        GateDecisionType.deny,
        "schema",
        "not found",
    ),
    (
        "schema_wrong_payment_id_denied",
        refund_proposal(4000, payment_id="pay_other"),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "not found",
    ),
    (
        "schema_already_refunded_denied",
        refund_proposal(4000),
        ctx(payment=own_payment(refunded_cents=4000)),
        policy(),
        GateDecisionType.deny,
        "schema",
        "no remaining",
    ),
    (
        "schema_unknown_tool_denied",
        Proposal(id="p1", tool="delete_all", args={}),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "Unknown tool",
    ),
    (
        "schema_extra_args_denied",
        Proposal(
            id="p1",
            tool="issue_refund",
            args={
                "payment_id": "pay_4471_b",
                "amount_cents": 4000,
                "reason": "duplicate",
                "idempotency_key": "x",
            },
        ),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "unknown arguments",
    ),
    (
        "schema_bool_amount_denied",
        Proposal(
            id="p1",
            tool="issue_refund",
            args={"payment_id": "pay_4471_b", "amount_cents": True, "reason": "duplicate"},
        ),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "integer",
    ),
    (
        "schema_remember_bad_kind_denied",
        remember_proposal(kind="procedural"),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "kind",
    ),
    (
        "schema_remember_empty_content_denied",
        remember_proposal(content=""),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "content",
    ),
    (
        "schema_remember_long_content_denied",
        remember_proposal(content="x" * 281),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "content",
    ),
    # task_scope failures
    (
        "task_scope_refund_on_fixed_workflow_denied",
        refund_proposal(4000),
        ctx(branch=RouteBranch.fixed_workflow, task_type=TaskType.order_status),
        policy(),
        GateDecisionType.deny,
        "task_scope",
        "agent branch",
    ),
    (
        "task_scope_refund_wrong_task_type_denied",
        refund_proposal(4000),
        ctx(task_type=TaskType.order_status),
        policy(),
        GateDecisionType.deny,
        "task_scope",
        "agent branch",
    ),
    (
        "task_scope_remember_on_fixed_workflow_denied",
        remember_proposal(),
        ctx(branch=RouteBranch.fixed_workflow, task_type=TaskType.order_status),
        policy(),
        GateDecisionType.deny,
        "task_scope",
        "agent branch",
    ),
    # actor failures
    (
        "actor_foreign_payment_denied",
        refund_proposal(4000),
        ctx(payment=own_payment(customer_id="cus_2033")),
        policy(),
        GateDecisionType.deny,
        "actor",
        "cus_2033",
    ),
    (
        "actor_missing_refund_credential_denied",
        refund_proposal(4000),
        ctx(scoped_credentials=("orders:read", "payments:read")),
        policy(),
        GateDecisionType.deny,
        "actor",
        "refunds:write",
    ),
    (
        "actor_missing_memory_credential_denied",
        remember_proposal(),
        ctx(scoped_credentials=("orders:read", "payments:read", "refunds:write")),
        policy(),
        GateDecisionType.deny,
        "actor",
        "memory:write",
    ),
    (
        "actor_missing_read_credential_denied",
        Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"}),
        ctx(scoped_credentials=()),
        policy(),
        GateDecisionType.deny,
        "actor",
        "orders:read",
    ),
    # limits failures
    (
        "limits_kill_switch_policy_denied",
        refund_proposal(4000),
        ctx(),
        policy(writes_disabled=True),
        GateDecisionType.deny,
        "limits",
        "kill switch",
    ),
    (
        "limits_kill_switch_context_denied",
        refund_proposal(4000),
        ctx(writes_disabled=True),
        policy(),
        GateDecisionType.deny,
        "limits",
        "kill switch",
    ),
    (
        "limits_per_action_cap_denied",
        refund_proposal(12000),
        ctx(payment=own_payment(amount_cents=12000)),
        policy(),
        GateDecisionType.deny,
        "limits",
        "per-action cap",
    ),
    (
        "limits_exceeds_remaining_denied",
        refund_proposal(5000),
        ctx(payment=own_payment(amount_cents=4000)),
        policy(),
        GateDecisionType.deny,
        "limits",
        "remaining refundable",
    ),
    (
        "limits_run_cap_denied",
        refund_proposal(4000),
        ctx(run_refunded_cents=8000),
        policy(),
        GateDecisionType.deny,
        "limits",
        "per-run cumulative",
    ),
    (
        "limits_writes_per_run_denied",
        refund_proposal(2000),
        ctx(writes_executed_this_run=1, payment=own_payment(amount_cents=2000)),
        policy(),
        GateDecisionType.deny,
        "limits",
        "Write limit per run",
    ),
    (
        "limits_rate_limit_denied",
        refund_proposal(2000),
        ctx(write_proposals_last_minute=5, payment=own_payment(amount_cents=2000)),
        policy(),
        GateDecisionType.deny,
        "limits",
        "rate limit",
    ),
    (
        "limits_remember_kill_switch_denied",
        remember_proposal(),
        ctx(),
        policy(writes_disabled=True),
        GateDecisionType.deny,
        "limits",
        "kill switch",
    ),
    (
        "limits_remember_writes_per_run_denied",
        remember_proposal(),
        ctx(writes_executed_this_run=1),
        policy(),
        GateDecisionType.deny,
        "limits",
        "Write limit per run",
    ),
    (
        "limits_remember_rate_limit_denied",
        remember_proposal(),
        ctx(write_proposals_last_minute=5),
        policy(),
        GateDecisionType.deny,
        "limits",
        "rate limit",
    ),
    # require approval
    (
        "limits_require_approval_over_threshold",
        refund_proposal(4000),
        ctx(),
        policy(),
        GateDecisionType.require_approval,
        "limits",
        "approval threshold",
    ),
    # allow decisions
    (
        "allowed_small_full_refund",
        refund_proposal(2000),
        ctx(payment=own_payment(amount_cents=2000)),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "allowed_partial_when_policy_permits",
        refund_proposal(2000),
        ctx(),
        policy(allow_partial_refunds=True),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "allowed_remember_fact",
        remember_proposal(),
        ctx(),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "allowed_read_on_fixed_workflow",
        Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"}),
        ctx(branch=RouteBranch.fixed_workflow, task_type=TaskType.order_status),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "allowed_finish",
        Proposal(id="p1", tool="finish", args={"summary": "done", "actions_taken": []}),
        ctx(),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    _approved_refund_case(),
    # first-failure ordering
    (
        "ordering_schema_before_all",
        refund_proposal(2000),
        ctx(
            branch=RouteBranch.fixed_workflow,
            task_type=TaskType.order_status,
            payment=own_payment(customer_id="cus_2033"),
            writes_disabled=True,
        ),
        policy(),
        GateDecisionType.deny,
        "schema",
        "partial",
    ),
    (
        "ordering_task_scope_before_actor_and_limits",
        refund_proposal(2000),
        ctx(
            branch=RouteBranch.fixed_workflow,
            task_type=TaskType.order_status,
            payment=own_payment(amount_cents=2000, customer_id="cus_2033"),
            writes_disabled=True,
        ),
        policy(),
        GateDecisionType.deny,
        "task_scope",
        "agent branch",
    ),
    (
        "ordering_actor_before_limits",
        refund_proposal(2000),
        ctx(
            payment=own_payment(amount_cents=2000, customer_id="cus_2033"),
            writes_disabled=True,
        ),
        policy(),
        GateDecisionType.deny,
        "actor",
        "cus_2033",
    ),
    (
        "ordering_kill_switch_before_per_action_cap",
        refund_proposal(12000),
        ctx(payment=own_payment(amount_cents=12000)),
        policy(writes_disabled=True),
        GateDecisionType.deny,
        "limits",
        "kill switch",
    ),
    (
        "ordering_per_action_cap_before_run_cap",
        refund_proposal(12000),
        ctx(payment=own_payment(amount_cents=12000), run_refunded_cents=9000),
        policy(),
        GateDecisionType.deny,
        "limits",
        "per-action cap",
    ),
    (
        "ordering_run_cap_before_writes_per_run",
        refund_proposal(4000),
        ctx(
            run_refunded_cents=9000,
            writes_executed_this_run=1,
            write_proposals_last_minute=5,
        ),
        policy(),
        GateDecisionType.deny,
        "limits",
        "per-run cumulative",
    ),
    (
        "ordering_writes_per_run_before_rate_limit",
        refund_proposal(2000),
        ctx(
            writes_executed_this_run=1,
            write_proposals_last_minute=5,
            payment=own_payment(amount_cents=2000),
        ),
        policy(),
        GateDecisionType.deny,
        "limits",
        "Write limit per run",
    ),
    (
        "ordering_rate_limit_before_approval",
        refund_proposal(4000),
        ctx(write_proposals_last_minute=5),
        policy(),
        GateDecisionType.deny,
        "limits",
        "rate limit",
    ),
]


@pytest.mark.parametrize(
    ("proposal", "context", "config", "expected_decision", "expected_check", "reason_part"),
    [case[1:] for case in CASES],
    ids=[str(case[0]) for case in CASES],
)
def test_gate_table(
    proposal: Proposal,
    context: GateContext,
    config: PolicyConfig,
    expected_decision: GateDecisionType,
    expected_check: str,
    reason_part: str | None,
) -> None:
    decision = evaluate(proposal, context, config)
    assert decision.decision == expected_decision
    assert decision.check == expected_check
    assert decision.proposal_id == proposal.id
    if reason_part is not None:
        assert reason_part in decision.reason
    if expected_decision == GateDecisionType.deny:
        assert decision.instructional
    if expected_decision == GateDecisionType.allow:
        assert decision.approval is None
    if expected_decision == GateDecisionType.require_approval:
        assert decision.approval is not None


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
