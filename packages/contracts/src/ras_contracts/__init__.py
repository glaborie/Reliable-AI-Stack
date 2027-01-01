from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StopReason(StrEnum):
    completed = "completed"
    needs_human = "needs_human"
    limit_steps = "limit_steps"
    limit_tokens = "limit_tokens"
    limit_time = "limit_time"
    limit_cost = "limit_cost"
    stuck_loop = "stuck_loop"
    error = "error"
    budget_exceeded = "budget_exceeded"
    guardrail_blocked = "guardrail_blocked"


class RouteBranch(StrEnum):
    direct_answer = "direct_answer"
    fixed_workflow = "fixed_workflow"
    agent = "agent"
    human = "human"


class TaskType(StrEnum):
    refund_dispute = "refund_dispute"
    order_status = "order_status"
    receipt_resend = "receipt_resend"
    cancel_before_ship = "cancel_before_ship"
    policy_question = "policy_question"
    legal_or_abuse = "legal_or_abuse"
    unspecified = "unspecified"


class Request(ContractModel):
    request_id: str
    actor_id: str
    goal: str
    received_at: datetime


class Route(ContractModel):
    branch: RouteBranch
    task_type: TaskType
    method: Literal["rule", "semantic", "model", "fallback"]
    confidence: float
    rule_id: str | None


class Proposal(ContractModel):
    id: str
    tool: str
    args: dict[str, Any]


class ProposalBatch(ContractModel):
    proposals: list[Proposal]
    text: str | None = None


class GateDecisionType(StrEnum):
    allow = "allow"
    deny = "deny"
    require_approval = "require_approval"


class ApprovalRequest(ContractModel):
    approval_id: str
    action_hash: str
    display: str
    expires_at: datetime


GateCheck = Literal["schema", "task_scope", "actor", "limits"]


class GateDecision(ContractModel):
    proposal_id: str
    decision: GateDecisionType
    check: GateCheck
    reason: str
    instructional: str | None = None
    approval: ApprovalRequest | None = None


class RefundBody(ContractModel):
    amount_cents: int
    reason: str | None = None


class FaultBody(ContractModel):
    endpoint: str
    mode: str
    count: int = 1


class ApprovalOutcome(ContractModel):
    approval_id: str
    decision: Literal["approved", "denied", "expired"]
    approver_id: str | None
    decided_at: datetime


class ToolError(ContractModel):
    code: str
    message: str
    try_next: str | None = None


class ToolResult(ContractModel):
    proposal_id: str
    tool: str
    ok: bool
    data: dict[str, Any] | None = None
    error: ToolError | None = None
    truncated: bool = False
    total_items: int | None = None
    receipt: dict[str, Any] | None = None


class FinishArgs(ContractModel):
    summary: str
    actions_taken: list[str]


class AskHumanArgs(ContractModel):
    question: str
    options: list[str] | None = None


class Usage(ContractModel):
    tokens_in: int
    tokens_out: int
    cache_read_tokens: int = 0
    cost_usd: Decimal = Decimal("0")


class Message(ContractModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ToolSchema(ContractModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ModelRequest(ContractModel):
    model: str
    prefix_messages: list[Message]
    dynamic_messages: list[Message]
    tools: list[ToolSchema]
    max_proposals: int
    allow_tools: list[str]


class ModelResponse(ContractModel):
    batch: ProposalBatch
    usage: Usage
    raw: dict[str, Any]


class ModelClient(Protocol):
    async def complete(self, req: ModelRequest) -> ModelResponse: ...
