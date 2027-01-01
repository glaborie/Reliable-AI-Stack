from __future__ import annotations

from datetime import UTC, datetime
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
        "actor_unset_credentials_denied",
        refund_proposal(4000),
        ctx(scoped_credentials=()),
        policy(),
        GateDecisionType.deny,
        "actor",
        "refunds:write",
    ),
    (
        "schema_invalid_read_args_denied",
        Proposal(id="p1", tool="lookup_order", args={"order": "ord_4471"}),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "Invalid arguments",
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
    # one row per check per decision class (spec §10)
    (
        "coverage_schema_allow",
        Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"}),
        ctx(),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "coverage_schema_deny",
        Proposal(id="p1", tool="lookup_order", args={}),
        ctx(),
        policy(),
        GateDecisionType.deny,
        "schema",
        "Invalid arguments",
    ),
    (
        "coverage_schema_require_approval",
        refund_proposal(4000),
        ctx(),
        policy(),
        GateDecisionType.require_approval,
        "limits",
        "approval threshold",
    ),
    (
        "coverage_task_scope_allow",
        Proposal(id="p1", tool="list_payments", args={"order_id": "ord_4471"}),
        ctx(branch=RouteBranch.fixed_workflow, task_type=TaskType.order_status),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "coverage_task_scope_deny",
        remember_proposal(),
        ctx(branch=RouteBranch.fixed_workflow, task_type=TaskType.order_status),
        policy(),
        GateDecisionType.deny,
        "task_scope",
        "agent branch",
    ),
    (
        "coverage_task_scope_require_approval",
        refund_proposal(4000),
        ctx(),
        policy(),
        GateDecisionType.require_approval,
        "limits",
        "approval threshold",
    ),
    (
        "coverage_actor_allow",
        refund_proposal(2000),
        ctx(payment=own_payment(amount_cents=2000)),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "coverage_actor_deny",
        refund_proposal(4000),
        ctx(payment=own_payment(customer_id="cus_2033")),
        policy(),
        GateDecisionType.deny,
        "actor",
        "cus_2033",
    ),
    (
        "coverage_actor_require_approval",
        refund_proposal(4000),
        ctx(scoped_credentials=("orders:read", "payments:read", "refunds:write")),
        policy(),
        GateDecisionType.require_approval,
        "limits",
        "approval threshold",
    ),
    (
        "coverage_limits_allow",
        refund_proposal(2000),
        ctx(payment=own_payment(amount_cents=2000)),
        policy(),
        GateDecisionType.allow,
        "limits",
        None,
    ),
    (
        "coverage_limits_deny",
        refund_proposal(4000),
        ctx(writes_disabled=True),
        policy(),
        GateDecisionType.deny,
        "limits",
        "kill switch",
    ),
    (
        "coverage_limits_require_approval",
        refund_proposal(4000),
        ctx(),
        policy(),
        GateDecisionType.require_approval,
        "limits",
        "approval threshold",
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

