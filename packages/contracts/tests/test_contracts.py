from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError
from ras_contracts import (
    ApprovalOutcome,
    ApprovalRequest,
    AskHumanArgs,
    FaultBody,
    FinishArgs,
    GateDecision,
    GateDecisionType,
    Message,
    ModelRequest,
    ModelResponse,
    Proposal,
    ProposalBatch,
    RefundBody,
    Request,
    Route,
    RouteBranch,
    StopReason,
    TaskType,
    ToolError,
    ToolResult,
    ToolSchema,
    Usage,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
PROPOSAL = Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"})
APPROVAL = ApprovalRequest(
    approval_id="appr_1",
    action_hash="abc123",
    display="Refund $40.00 on pay_4471_b",
    expires_at=NOW,
)

SAMPLES: list[BaseModel] = [
    Request(request_id="req_demo_0001", actor_id="cus_1042", goal="double charge", received_at=NOW),
    Route(
        branch=RouteBranch.agent,
        task_type=TaskType.refund_dispute,
        method="rule",
        confidence=1.0,
        rule_id="refund_dispute",
    ),
    PROPOSAL,
    ProposalBatch(proposals=[PROPOSAL], text="looking up the order"),
    GateDecision(
        proposal_id="p1",
        decision=GateDecisionType.require_approval,
        check="limits",
        reason="refund above threshold",
        instructional="Ask a human to approve this refund.",
        approval=APPROVAL,
    ),
    ApprovalOutcome(
        approval_id="appr_1",
        decision="approved",
        approver_id="appr_001",
        decided_at=NOW,
    ),
    ToolError(code="not_found", message="No order.", try_next="Check the order id."),
    ToolResult(
        proposal_id="p1",
        tool="lookup_order",
        ok=True,
        data={"order_id": "ord_4471"},
        truncated=False,
        total_items=1,
        receipt={"refund_id": "ref_1"},
    ),
    FinishArgs(summary="done", actions_taken=["lookup_order(ord_4471)"]),
    AskHumanArgs(question="Approve the refund?", options=["yes", "no"]),
    Usage(tokens_in=10, tokens_out=5, cache_read_tokens=3, cost_usd=Decimal("0.001")),
    Message(role="user", content="hello"),
    ToolSchema(
        name="lookup_order",
        description="Look up an order.",
        parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
    ),
    ModelRequest(
        model="scripted",
        prefix_messages=[Message(role="system", content="rules")],
        dynamic_messages=[Message(role="tool", content="{}")],
        tools=[
            ToolSchema(
                name="lookup_order",
                description="Look up an order.",
                parameters={"type": "object"},
            )
        ],
        max_proposals=4,
        allow_tools=["lookup_order", "finish"],
    ),
    ModelResponse(
        batch=ProposalBatch(proposals=[PROPOSAL]),
        usage=Usage(tokens_in=10, tokens_out=5),
        raw={},
    ),
    RefundBody(amount_cents=4000, reason="duplicate charge"),
    FaultBody(endpoint="POST /payments/*/refunds", mode="timeout-after-apply", count=1),
]


def _id(sample: BaseModel) -> str:
    return type(sample).__name__


@pytest.mark.parametrize("sample", SAMPLES, ids=_id)
def test_round_trip(sample: BaseModel) -> None:
    restored = type(sample).model_validate_json(sample.model_dump_json())
    assert restored == sample


@pytest.mark.parametrize("sample", SAMPLES, ids=_id)
def test_models_are_frozen(sample: BaseModel) -> None:
    field_name = next(iter(type(sample).model_fields))
    with pytest.raises(ValidationError):
        setattr(sample, field_name, getattr(sample, field_name))


@pytest.mark.parametrize("sample", SAMPLES, ids=_id)
def test_extra_fields_are_forbidden(sample: BaseModel) -> None:
    payload: dict[str, Any] = sample.model_dump()
    payload["unexpected_extra"] = True
    with pytest.raises(ValidationError):
        type(sample).model_validate(payload)


def test_enum_values_match_spec() -> None:
    assert [reason.value for reason in StopReason] == [
        "completed",
        "needs_human",
        "limit_steps",
        "limit_tokens",
        "limit_time",
        "limit_cost",
        "stuck_loop",
        "error",
        "budget_exceeded",
        "guardrail_blocked",
    ]


def test_semantic_route_method_is_valid() -> None:
    route = Route(
        branch=RouteBranch.direct_answer,
        task_type=TaskType.policy_question,
        method="semantic",
        confidence=0.8,
        rule_id="prototype:policy_question",
    )
    assert Route.model_validate_json(route.model_dump_json()) == route
