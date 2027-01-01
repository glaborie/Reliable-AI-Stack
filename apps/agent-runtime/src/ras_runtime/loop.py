from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

import httpx
from pydantic import ValidationError
from ras_contracts import (
    ApprovalRequest,
    AskHumanArgs,
    ContractModel,
    FinishArgs,
    GateDecision,
    GateDecisionType,
    Message,
    ModelClient,
    ModelRequest,
    Proposal,
    RouteBranch,
    StopReason,
    TaskType,
    ToolError,
    ToolResult,
    ToolSchema,
)
from ras_state import (
    Approvals,
    ApprovalSource,
    InMemoryStateStore,
    LedgerExecutor,
    StateStore,
)

from .commerce import CommerceClient, CommerceError, OrderNotFound
from .config import Settings
from .events import EventSink
from .gate import WRITE_TOOLS, GateContext, PaymentSnapshot, PolicyConfig, evaluate
from .store import StepRecord, Store

MAX_PROPOSALS_PER_BATCH = 4
MAX_LIST_ITEMS = 20
FINAL_STEP_TOOLS = ("finish", "ask_human")
RETRYABLE_ERROR_CODES = frozenset({"timeout", "in_progress", "tool_error"})

ORDER_FIELDS = ("order_id", "customer_id", "status", "items_summary", "total_cents", "created_at")
PAYMENT_FIELDS = ("payment_id", "amount_cents", "status", "refunded_cents")

INSTRUCTIONS = (
    "You are a customer-service agent. Propose at most four tool calls per turn. "
    "Read-only tools may be proposed together in one batch. A write tool must be "
    "proposed alone in a batch. Call finish with a summary and actions_taken when "
    "you are done."
)


class LookupOrderArgs(ContractModel):
    order_id: str


class ListPaymentsArgs(ContractModel):
    order_id: str


class GetRefundPolicyArgs(ContractModel):
    pass


class IssueRefundArgs(ContractModel):
    payment_id: str
    amount_cents: int
    reason: str


class RememberFactArgs(ContractModel):
    kind: Literal["semantic", "episodic"]
    content: str


_ARGS_MODELS: dict[str, type[ContractModel]] = {
    "lookup_order": LookupOrderArgs,
    "list_payments": ListPaymentsArgs,
    "get_refund_policy": GetRefundPolicyArgs,
    "issue_refund": IssueRefundArgs,
    "remember_fact": RememberFactArgs,
    "finish": FinishArgs,
    "ask_human": AskHumanArgs,
}

_TOOL_DESCRIPTIONS = {
    "lookup_order": "Look up an order's identity and status by order_id. Does not list payments.",
    "list_payments": (
        "List the payments for an order by order_id, with amounts and refunded cents. "
        "Does not look up order status."
    ),
    "get_refund_policy": "Return the current refund policy text. Takes no arguments.",
    "issue_refund": (
        "Propose a refund on a payment. The idempotency key is derived by host code; "
        "do not supply one."
    ),
    "remember_fact": "Record a semantic or episodic fact about the customer (max 280 chars).",
    "finish": "End the run with a summary and the actions taken.",
    "ask_human": "Ask a human a question when the run cannot proceed without an answer.",
}


@dataclass(frozen=True)
class RunResult:
    run_id: str
    request_id: str
    stop_reason: StopReason | None
    steps: list[StepRecord]
    detail: str | None = None
    awaiting_approval: ApprovalRequest | None = None


@dataclass(frozen=True)
class _ActResult:
    result: ToolResult
    stop_reason: StopReason | None = None
    gate: GateDecision | None = None
    awaiting_approval: ApprovalRequest | None = None


@dataclass
class _RunState:
    run_id: str
    request_id: str
    actor_id: str
    branch: RouteBranch
    task_type: TaskType
    ask_human_calls: int = 0
    known_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    known_payments: dict[str, PaymentSnapshot] = field(default_factory=dict)
    write_proposals: int = 0
    writes_executed: int = 0
    run_refunded_cents: int = 0
    step_no: int = 0


def _hash_messages(messages: list[Message]) -> str:
    rendered = json.dumps([message.model_dump() for message in messages], sort_keys=True)
    return hashlib.sha256(rendered.encode()).hexdigest()


def _tool_schemas(names: tuple[str, ...]) -> list[ToolSchema]:
    return [
        ToolSchema(
            name=name,
            description=_TOOL_DESCRIPTIONS[name],
            parameters=_ARGS_MODELS[name].model_json_schema(),
        )
        for name in names
    ]


def limit_stop_reason(
    *,
    steps: int,
    tokens: int,
    elapsed_seconds: float,
    cost_usd: Decimal,
    settings: Settings,
) -> StopReason | None:
    if steps >= settings.max_steps:
        return StopReason.limit_steps
    if tokens >= settings.max_tokens:
        return StopReason.limit_tokens
    if elapsed_seconds >= settings.max_wall_seconds:
        return StopReason.limit_time
    if cost_usd >= settings.max_cost_usd:
        return StopReason.limit_cost
    return None


def estimate_context_tokens(request: ModelRequest) -> int:
    payload = {
        "messages": [
            message.model_dump() for message in request.prefix_messages + request.dynamic_messages
        ],
        "tools": [tool.model_dump() for tool in request.tools],
    }
    return len(json.dumps(payload, sort_keys=True)) // 4


def _error(proposal: Proposal, code: str, message: str, try_next: str) -> ToolResult:
    return ToolResult(
        proposal_id=proposal.id,
        tool=proposal.tool,
        ok=False,
        error=ToolError(code=code, message=message, try_next=try_next),
    )


class AgentLoop:
    def __init__(
        self,
        model_client: ModelClient,
        commerce: CommerceClient,
        store: Store,
        settings: Settings,
        human_answer: str | None = None,
        sink: EventSink | None = None,
        state: StateStore | None = None,
        approval_source: ApprovalSource | None = None,
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._store = store
        self._settings = settings
        self._human_answer = human_answer
        self._sink = sink
        self._policy = PolicyConfig.from_settings(settings)
        self._state = state if state is not None else InMemoryStateStore()
        self._approvals = Approvals(self._state)
        self._ledger = LedgerExecutor(
            self._state,
            commerce,
            pending_ttl_seconds=settings.ledger_pending_ttl_seconds,
        )
        self._approval_source = approval_source

    async def run(
        self,
        request_id: str,
        actor_id: str,
        goal: str,
        *,
        branch: RouteBranch = RouteBranch.agent,
        task_type: TaskType = TaskType.unspecified,
    ) -> RunResult:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        started = time.monotonic()
        prefix_messages = [
            Message(role="system", content=INSTRUCTIONS),
            Message(role="user", content=goal),
        ]
        prefix_hash = _hash_messages(prefix_messages)
        dynamic_messages: list[Message] = []
        seen: set[tuple[str, str]] = set()
        steps: list[StepRecord] = []
        state = _RunState(
            run_id=run_id,
            request_id=request_id,
            actor_id=actor_id,
            branch=branch,
            task_type=task_type,
        )
        tokens_in = 0
        tokens_out = 0
        cost_usd = Decimal("0")

        try:
            while True:
                limit_reason = limit_stop_reason(
                    steps=len(steps),
                    tokens=tokens_in + tokens_out,
                    elapsed_seconds=time.monotonic() - started,
                    cost_usd=cost_usd,
                    settings=self._settings,
                )
                if limit_reason is not None:
                    return RunResult(run_id, request_id, limit_reason, steps)

                final_step = len(steps) == self._settings.max_steps - 1
                tool_names = FINAL_STEP_TOOLS if final_step else tuple(_ARGS_MODELS)
                request = ModelRequest(
                    model=self._settings.model_agent or "scripted",
                    prefix_messages=prefix_messages,
                    dynamic_messages=list(dynamic_messages),
                    tools=_tool_schemas(tool_names),
                    max_proposals=MAX_PROPOSALS_PER_BATCH,
                    allow_tools=list(tool_names),
                )
                context_tokens = estimate_context_tokens(request)
                if context_tokens >= self._settings.max_context_tokens:
                    return RunResult(
                        run_id,
                        request_id,
                        StopReason.limit_tokens,
                        steps,
                        f"context tokens {context_tokens} reached "
                        f"{self._settings.max_context_tokens}",
                    )

                response = await self._model_client.complete(request)
                tokens_in += response.usage.tokens_in
                tokens_out += response.usage.tokens_out
                cost_usd += response.usage.cost_usd
                dynamic_messages.append(
                    Message(role="assistant", content=response.batch.model_dump_json())
                )

                proposals = list(response.batch.proposals)
                results: list[ToolResult] = []
                gate_decisions: list[GateDecision] = []
                stop_reason: StopReason | None = None
                stop_detail: str | None = None
                awaiting_approval: ApprovalRequest | None = None
                batch_error = self._validate_batch(proposals)
                if batch_error is not None:
                    results = batch_error
                else:
                    runnable: list[Proposal] = []
                    for proposal in proposals:
                        key = (
                            proposal.tool,
                            json.dumps(proposal.args, sort_keys=True, default=str),
                        )
                        if key in seen:
                            stop_reason = StopReason.stuck_loop
                            stop_detail = (
                                f"Repeated proposal for tool `{proposal.tool}` "
                                "with identical arguments."
                            )
                            break
                        seen.add(key)
                        runnable.append(proposal)
                    if runnable:
                        state.step_no = len(steps) + 1
                        outcomes = await asyncio.gather(
                            *(self._act(proposal, set(tool_names), state) for proposal in runnable)
                        )
                        for proposal_item, outcome in zip(runnable, outcomes, strict=True):
                            results.append(outcome.result)
                            if (
                                outcome.result.ok is False
                                and outcome.result.error is not None
                                and outcome.result.error.code in RETRYABLE_ERROR_CODES
                            ):
                                key = (
                                    proposal_item.tool,
                                    json.dumps(proposal_item.args, sort_keys=True, default=str),
                                )
                                seen.discard(key)
                            if outcome.gate is not None:
                                gate_decisions.append(outcome.gate)
                                self._emit_gate(outcome.gate, len(steps) + 1)
                            if outcome.awaiting_approval is not None:
                                awaiting_approval = outcome.awaiting_approval
                            if outcome.stop_reason is not None and stop_reason is None:
                                stop_reason = outcome.stop_reason

                for result in results:
                    dynamic_messages.append(Message(role="tool", content=result.model_dump_json()))

                step = StepRecord(
                    run_id=run_id,
                    step_no=len(steps) + 1,
                    ctx_hash=_hash_messages(prefix_messages + dynamic_messages),
                    prefix_hash=prefix_hash,
                    proposals=proposals,
                    results=results,
                    tokens_in=response.usage.tokens_in,
                    tokens_out=response.usage.tokens_out,
                    cost_usd=response.usage.cost_usd,
                    created_at=datetime.now(UTC),
                    gate_decisions=gate_decisions,
                )
                self._store.save_step(step)
                steps.append(step)

                if awaiting_approval is not None:
                    return RunResult(
                        run_id,
                        request_id,
                        None,
                        steps,
                        "awaiting approval",
                        awaiting_approval,
                    )
                if stop_reason is not None:
                    return RunResult(run_id, request_id, stop_reason, steps, stop_detail)
                if not proposals:
                    dynamic_messages.append(
                        Message(
                            role="user",
                            content=(
                                "No tool proposal returned. Prose alone cannot act; "
                                "reply with a tool proposal or call finish."
                            ),
                        )
                    )
        except Exception as exc:
            return RunResult(run_id, request_id, StopReason.error, steps, str(exc))

    def _emit_gate(self, decision: GateDecision, step_no: int) -> None:
        if self._sink is None:
            return
        event: dict[str, Any] = {
            "event": "gate_decided",
            "step": step_no,
            "proposal_id": decision.proposal_id,
            "decision": decision.decision.value,
            "check": decision.check,
            "reason": decision.reason,
        }
        if decision.approval is not None:
            event["action_hash"] = decision.approval.action_hash
        self._sink.emit(event)

    @staticmethod
    def _validate_batch(proposals: list[Proposal]) -> list[ToolResult] | None:
        if len(proposals) > MAX_PROPOSALS_PER_BATCH:
            return [
                _error(
                    proposal,
                    "too_many_proposals",
                    f"A batch may contain at most {MAX_PROPOSALS_PER_BATCH} proposals; "
                    f"got {len(proposals)}.",
                    f"Propose at most {MAX_PROPOSALS_PER_BATCH} tools in one batch.",
                )
                for proposal in proposals
            ]
        if len(proposals) > 1 and any(p.tool in WRITE_TOOLS for p in proposals):
            return [
                _error(
                    proposal,
                    "write_batch_rejected",
                    "A write proposal must be alone in a batch; nothing was executed.",
                    "Propose the write tool by itself, or propose read tools without the write.",
                )
                for proposal in proposals
            ]
        return None

    def _gate_decision(
        self,
        proposal: Proposal,
        state: _RunState,
        *,
        count_proposal: bool = True,
        write_proposals_count: int | None = None,
    ) -> GateDecision:
        now = datetime.now(UTC)
        payment: PaymentSnapshot | None = None
        if proposal.tool == "issue_refund" and isinstance(proposal.args, dict):
            payment_id = proposal.args.get("payment_id")
            if isinstance(payment_id, str):
                payment = state.known_payments.get(payment_id)
        ctx = GateContext(
            branch=state.branch,
            task_type=state.task_type,
            actor_id=state.actor_id,
            run_id=state.run_id,
            request_id=state.request_id,
            run_refunded_cents=state.run_refunded_cents,
            writes_executed_this_run=state.writes_executed,
            write_proposals_last_minute=(
                state.write_proposals if write_proposals_count is None else write_proposals_count
            ),
            approved_hashes=self._approvals.approved_hashes(state.run_id, now),
            writes_disabled=self._settings.writes_disabled,
            payment=payment,
            now=now,
        )
        decision = evaluate(proposal, ctx, self._policy)
        if count_proposal and proposal.tool in WRITE_TOOLS:
            state.write_proposals += 1
        return decision

    async def _act(
        self,
        proposal: Proposal,
        allowed_tools: set[str],
        state: _RunState,
    ) -> _ActResult:
        args_model = _ARGS_MODELS.get(proposal.tool)
        if args_model is None:
            return _ActResult(
                _error(
                    proposal,
                    "unknown_tool",
                    f"Unknown tool `{proposal.tool}`.",
                    f"Use one of: {', '.join(_ARGS_MODELS)}.",
                )
            )
        if proposal.tool not in allowed_tools:
            return _ActResult(
                _error(
                    proposal,
                    "tool_not_allowed",
                    f"Tool `{proposal.tool}` is not available on this step.",
                    f"Use one of: {', '.join(sorted(allowed_tools))}.",
                )
            )

        decision = self._gate_decision(proposal, state)
        if decision.decision == GateDecisionType.deny:
            return _ActResult(
                _error(
                    proposal,
                    "policy_denied",
                    decision.reason,
                    decision.instructional or "Adjust the proposal or finish.",
                ),
                gate=decision,
            )
        if decision.decision == GateDecisionType.require_approval:
            resolved = await self._resolve_approval(proposal, decision, state)
            if resolved is not None:
                return resolved
            return _ActResult(
                _error(
                    proposal,
                    "approval_required",
                    decision.reason,
                    decision.instructional or "Wait for approval.",
                ),
                gate=decision,
                awaiting_approval=decision.approval,
            )
        if proposal.tool in WRITE_TOOLS:
            return await self._execute_write(proposal, state, decision)

        try:
            args = args_model.model_validate(proposal.args)
        except ValidationError as exc:
            return _ActResult(
                _error(
                    proposal,
                    "invalid_args",
                    f"Invalid arguments for `{proposal.tool}`: {exc.errors()[0]['msg']}.",
                    "Re-propose with arguments matching the tool schema.",
                ),
                gate=decision,
            )

        if isinstance(args, FinishArgs):
            result = ToolResult(
                proposal_id=proposal.id,
                tool="finish",
                ok=True,
                data=args.model_dump(),
            )
            return _ActResult(result, StopReason.completed, gate=decision)
        if isinstance(args, AskHumanArgs):
            state.ask_human_calls += 1
            if state.ask_human_calls > 1:
                return _ActResult(
                    _error(
                        proposal,
                        "human_limit",
                        "Only one ask_human call is allowed per run.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                    gate=decision,
                )
            if self._human_answer is None:
                return _ActResult(
                    _error(
                        proposal,
                        "no_human",
                        "No human is available to answer right now.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                    gate=decision,
                )
            result = ToolResult(
                proposal_id=proposal.id,
                tool="ask_human",
                ok=True,
                data={"answer": self._human_answer},
            )
            return _ActResult(result, gate=decision)
        if isinstance(args, LookupOrderArgs):
            return _ActResult(await self._lookup_order(proposal, args, state), gate=decision)
        if isinstance(args, ListPaymentsArgs):
            return _ActResult(await self._list_payments(proposal, args, state), gate=decision)
        assert isinstance(args, GetRefundPolicyArgs)
        return _ActResult(await self._get_refund_policy(proposal), gate=decision)

    async def _resolve_approval(
        self,
        proposal: Proposal,
        decision: GateDecision,
        state: _RunState,
    ) -> _ActResult | None:
        approval = decision.approval
        if approval is None:
            return None
        self._approvals.request(approval, run_id=state.run_id, now=datetime.now(UTC))
        if self._approval_source is None:
            return None
        answer = await self._approval_source.decide(approval, actor_id=state.actor_id)
        if answer is None:
            return None
        decision_label, approver_id = answer
        outcome = self._approvals.decide(
            approval.approval_id,
            approver_id=approver_id,
            decision=decision_label,
            actor_id=state.actor_id,
            now=datetime.now(UTC),
        )
        if outcome.decision == "approved":
            prior_writes = max(state.write_proposals - 1, 0)
            redecision = self._gate_decision(
                proposal,
                state,
                count_proposal=False,
                write_proposals_count=prior_writes,
            )
            if redecision.decision == GateDecisionType.allow:
                return await self._execute_write(proposal, state, redecision)
            return _ActResult(
                _error(
                    proposal,
                    "approval_expired",
                    "Approval is no longer valid for this refund.",
                    "Finish explaining that a new approval is required.",
                ),
                gate=redecision,
            )
        if outcome.decision == "denied":
            return _ActResult(
                _error(
                    proposal,
                    "approval_denied",
                    "The refund was denied by the approver.",
                    "Finish explaining to the customer that the refund was not approved.",
                ),
                gate=decision,
            )
        return _ActResult(
            _error(
                proposal,
                "approval_expired",
                "The refund approval expired before execution.",
                "Finish explaining that the approval expired and no refund was issued.",
            ),
            gate=decision,
        )

    async def _execute_write(
        self,
        proposal: Proposal,
        state: _RunState,
        decision: GateDecision,
    ) -> _ActResult:
        if proposal.tool != "issue_refund":
            return _ActResult(
                _error(
                    proposal,
                    "not_implemented",
                    f"`{proposal.tool}` is allowed but execution is not enabled yet.",
                    "Finish with a summary and actions_taken.",
                ),
                gate=decision,
            )
        args = proposal.args
        payment_id = str(args["payment_id"])
        amount_cents = int(args["amount_cents"])
        reason = str(args["reason"])
        ledger_result = await self._ledger.refund(
            request_id=state.request_id,
            run_id=state.run_id,
            step_no=state.step_no,
            payment_id=payment_id,
            amount_cents=amount_cents,
            reason=reason,
        )
        if ledger_result.ok and ledger_result.receipt is not None:
            state.writes_executed += 1
            state.run_refunded_cents += amount_cents
            receipt = ledger_result.receipt
            result = ToolResult(
                proposal_id=proposal.id,
                tool="issue_refund",
                ok=True,
                data=receipt,
                receipt=receipt,
            )
            return _ActResult(result, gate=decision)
        error = ledger_result.error or ToolError(
            code="refund_failed",
            message="Refund could not be completed.",
            try_next="Finish explaining that the refund failed.",
        )
        return _ActResult(
            ToolResult(
                proposal_id=proposal.id,
                tool="issue_refund",
                ok=False,
                error=error,
            ),
            gate=decision,
        )

    async def _lookup_order(
        self, proposal: Proposal, args: LookupOrderArgs, state: _RunState
    ) -> ToolResult:
        try:
            raw = await self._commerce.lookup_order(args.order_id)
        except OrderNotFound as exc:
            return _error(
                proposal,
                "not_found",
                str(exc),
                "Check the order id against the customer's email or ask the customer.",
            )
        except (CommerceError, httpx.HTTPError) as exc:
            return _error(
                proposal,
                "tool_error",
                f"lookup_order failed: {exc}",
                "Retry the same read once.",
            )
        data = {field: raw[field] for field in ORDER_FIELDS if field in raw}
        state.known_orders[args.order_id] = data
        return ToolResult(proposal_id=proposal.id, tool="lookup_order", ok=True, data=data)

    async def _list_payments(
        self, proposal: Proposal, args: ListPaymentsArgs, state: _RunState
    ) -> ToolResult:
        try:
            raw_payments = await self._commerce.list_payments(args.order_id)
        except OrderNotFound as exc:
            return _error(
                proposal,
                "not_found",
                str(exc),
                "Check the order id against the customer's email or ask the customer.",
            )
        except (CommerceError, httpx.HTTPError) as exc:
            return _error(
                proposal,
                "tool_error",
                f"list_payments failed: {exc}",
                "Retry the same read once.",
            )
        customer_id = str(state.known_orders.get(args.order_id, {}).get("customer_id", ""))
        for payment in raw_payments:
            payment_id = str(payment.get("payment_id", ""))
            if not payment_id:
                continue
            state.known_payments[payment_id] = PaymentSnapshot(
                payment_id=payment_id,
                order_id=args.order_id,
                customer_id=customer_id,
                amount_cents=int(payment.get("amount_cents", 0)),
                refunded_cents=int(payment.get("refunded_cents", 0)),
            )
        total = len(raw_payments)
        truncated = total > MAX_LIST_ITEMS
        payments = [
            {field: payment[field] for field in PAYMENT_FIELDS if field in payment}
            for payment in raw_payments[:MAX_LIST_ITEMS]
        ]
        data = {
            "order_id": args.order_id,
            "payments": payments,
            "truncated": truncated,
            "total": total,
        }
        return ToolResult(
            proposal_id=proposal.id,
            tool="list_payments",
            ok=True,
            data=data,
            truncated=truncated,
            total_items=total,
        )

    async def _get_refund_policy(self, proposal: Proposal) -> ToolResult:
        try:
            raw = await self._commerce.get_refund_policy()
        except (CommerceError, httpx.HTTPError) as exc:
            return _error(
                proposal,
                "tool_error",
                f"get_refund_policy failed: {exc}",
                "Retry the same read once.",
            )
        data = {
            "policy_version": raw.get("policy_version", raw.get("version", "v3")),
            "text": raw.get("text", ""),
        }
        return ToolResult(proposal_id=proposal.id, tool="get_refund_policy", ok=True, data=data)
