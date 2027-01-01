from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import httpx
from pydantic import ValidationError
from ras_contracts import (
    AskHumanArgs,
    ContractModel,
    FinishArgs,
    Message,
    ModelClient,
    ModelRequest,
    Proposal,
    StopReason,
    ToolError,
    ToolResult,
    ToolSchema,
)

from .commerce import CommerceClient, CommerceError, OrderNotFound
from .config import Settings
from .store import StepRecord, Store

MAX_PROPOSALS_PER_BATCH = 4
MAX_LIST_ITEMS = 20
WRITE_TOOLS = frozenset({"issue_refund", "remember_fact"})
FINAL_STEP_TOOLS = ("finish", "ask_human")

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


_ARGS_MODELS: dict[str, type[ContractModel]] = {
    "lookup_order": LookupOrderArgs,
    "list_payments": ListPaymentsArgs,
    "get_refund_policy": GetRefundPolicyArgs,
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
    "finish": "End the run with a summary and the actions taken.",
    "ask_human": "Ask a human a question when the run cannot proceed without an answer.",
}


@dataclass(frozen=True)
class RunResult:
    run_id: str
    request_id: str
    stop_reason: StopReason
    steps: list[StepRecord]
    detail: str | None = None


@dataclass
class _RunState:
    ask_human_calls: int = 0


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
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._store = store
        self._settings = settings
        self._human_answer = human_answer

    async def run(self, request_id: str, actor_id: str, goal: str) -> RunResult:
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
        state = _RunState()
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
                stop_reason: StopReason | None = None
                stop_detail: str | None = None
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
                        outcomes = await asyncio.gather(
                            *(self._act(proposal, set(tool_names), state) for proposal in runnable)
                        )
                        for result, proposal_stop in outcomes:
                            results.append(result)
                            if proposal_stop is not None and stop_reason is None:
                                stop_reason = proposal_stop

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
                )
                self._store.save_step(step)
                steps.append(step)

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

    async def _act(
        self,
        proposal: Proposal,
        allowed_tools: set[str],
        state: _RunState,
    ) -> tuple[ToolResult, StopReason | None]:
        args_model = _ARGS_MODELS.get(proposal.tool)
        if args_model is None:
            return (
                _error(
                    proposal,
                    "unknown_tool",
                    f"Unknown tool `{proposal.tool}`.",
                    f"Use one of: {', '.join(_ARGS_MODELS)}.",
                ),
                None,
            )
        if proposal.tool not in allowed_tools:
            return (
                _error(
                    proposal,
                    "tool_not_allowed",
                    f"Tool `{proposal.tool}` is not available on this step.",
                    f"Use one of: {', '.join(sorted(allowed_tools))}.",
                ),
                None,
            )
        try:
            args = args_model.model_validate(proposal.args)
        except ValidationError as exc:
            return (
                _error(
                    proposal,
                    "invalid_args",
                    f"Invalid arguments for `{proposal.tool}`: {exc.errors()[0]['msg']}.",
                    "Re-propose with arguments matching the tool schema.",
                ),
                None,
            )

        if isinstance(args, FinishArgs):
            result = ToolResult(
                proposal_id=proposal.id,
                tool="finish",
                ok=True,
                data=args.model_dump(),
            )
            return result, StopReason.completed
        if isinstance(args, AskHumanArgs):
            state.ask_human_calls += 1
            if state.ask_human_calls > 1:
                return (
                    _error(
                        proposal,
                        "human_limit",
                        "Only one ask_human call is allowed per run.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                )
            if self._human_answer is None:
                return (
                    _error(
                        proposal,
                        "no_human",
                        "No human is available to answer right now.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                )
            result = ToolResult(
                proposal_id=proposal.id,
                tool="ask_human",
                ok=True,
                data={"answer": self._human_answer},
            )
            return result, None
        if isinstance(args, LookupOrderArgs):
            return await self._lookup_order(proposal, args), None
        if isinstance(args, ListPaymentsArgs):
            return await self._list_payments(proposal, args), None
        assert isinstance(args, GetRefundPolicyArgs)
        return await self._get_refund_policy(proposal), None

    async def _lookup_order(self, proposal: Proposal, args: LookupOrderArgs) -> ToolResult:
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
        return ToolResult(proposal_id=proposal.id, tool="lookup_order", ok=True, data=data)

    async def _list_payments(self, proposal: Proposal, args: ListPaymentsArgs) -> ToolResult:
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
