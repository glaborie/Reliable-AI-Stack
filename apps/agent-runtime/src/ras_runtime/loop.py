from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import ValidationError
from ras_contracts import (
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

INSTRUCTIONS = (
    "You are a customer-service agent. Propose at most four tool calls per turn. "
    "Read-only tools are executable in this slice. Call finish with a summary and "
    "actions_taken when you are done."
)


class LookupOrderArgs(ContractModel):
    order_id: str


_ARGS_MODELS: dict[str, type[ContractModel]] = {
    "lookup_order": LookupOrderArgs,
    "finish": FinishArgs,
}

_TOOL_DESCRIPTIONS = {
    "lookup_order": "Look up an order's identity and status by order_id. Does not list payments.",
    "finish": "End the run with a summary and the actions taken.",
}


@dataclass(frozen=True)
class RunResult:
    run_id: str
    request_id: str
    stop_reason: StopReason
    steps: list[StepRecord]
    detail: str | None = None


def _hash_messages(messages: list[Message]) -> str:
    rendered = json.dumps([message.model_dump() for message in messages], sort_keys=True)
    return hashlib.sha256(rendered.encode()).hexdigest()


def _tool_schemas() -> list[ToolSchema]:
    return [
        ToolSchema(
            name=name,
            description=_TOOL_DESCRIPTIONS[name],
            parameters=args_model.model_json_schema(),
        )
        for name, args_model in _ARGS_MODELS.items()
    ]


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
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._store = store
        self._settings = settings

    async def run(self, request_id: str, actor_id: str, goal: str) -> RunResult:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        prefix_messages = [
            Message(role="system", content=INSTRUCTIONS),
            Message(role="user", content=goal),
        ]
        prefix_hash = _hash_messages(prefix_messages)
        dynamic_messages: list[Message] = []
        seen: set[tuple[str, str]] = set()
        steps: list[StepRecord] = []
        tokens_in = 0
        tokens_out = 0

        try:
            while True:
                if len(steps) >= self._settings.max_steps:
                    return RunResult(run_id, request_id, StopReason.limit_steps, steps)
                if tokens_in + tokens_out >= self._settings.max_tokens:
                    return RunResult(run_id, request_id, StopReason.limit_tokens, steps)

                request = ModelRequest(
                    model=self._settings.model_agent or "scripted",
                    prefix_messages=prefix_messages,
                    dynamic_messages=list(dynamic_messages),
                    tools=_tool_schemas(),
                    max_proposals=MAX_PROPOSALS_PER_BATCH,
                    allow_tools=list(_ARGS_MODELS),
                )
                response = await self._model_client.complete(request)
                tokens_in += response.usage.tokens_in
                tokens_out += response.usage.tokens_out
                dynamic_messages.append(
                    Message(role="assistant", content=response.batch.model_dump_json())
                )

                results: list[ToolResult] = []
                stop_reason: StopReason | None = None
                for proposal in response.batch.proposals:
                    key = (proposal.tool, json.dumps(proposal.args, sort_keys=True, default=str))
                    if key in seen:
                        stop_reason = StopReason.stuck_loop
                        break
                    seen.add(key)
                    result, proposal_stop = await self._act(proposal)
                    results.append(result)
                    if proposal_stop is not None:
                        stop_reason = proposal_stop
                        break

                for result in results:
                    dynamic_messages.append(Message(role="tool", content=result.model_dump_json()))

                step = StepRecord(
                    run_id=run_id,
                    step_no=len(steps) + 1,
                    ctx_hash=_hash_messages(prefix_messages + dynamic_messages),
                    prefix_hash=prefix_hash,
                    proposals=list(response.batch.proposals),
                    results=results,
                    tokens_in=response.usage.tokens_in,
                    tokens_out=response.usage.tokens_out,
                    cost_usd=response.usage.cost_usd,
                    created_at=datetime.now(UTC),
                )
                self._store.save_step(step)
                steps.append(step)

                if stop_reason is not None:
                    return RunResult(run_id, request_id, stop_reason, steps)
                if not response.batch.proposals:
                    dynamic_messages.append(
                        Message(
                            role="user",
                            content="No tool proposal returned. Propose a tool call or finish.",
                        )
                    )
        except Exception as exc:
            return RunResult(run_id, request_id, StopReason.error, steps, str(exc))

    async def _act(self, proposal: Proposal) -> tuple[ToolResult, StopReason | None]:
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

        assert isinstance(args, LookupOrderArgs)
        try:
            data: dict[str, Any] = await self._commerce.lookup_order(args.order_id)
        except OrderNotFound as exc:
            return (
                _error(
                    proposal,
                    "not_found",
                    str(exc),
                    "Check the order id against the customer's email or ask the customer.",
                ),
                None,
            )
        except (CommerceError, httpx.HTTPError) as exc:
            return (
                _error(
                    proposal,
                    "tool_error",
                    f"lookup_order failed: {exc}",
                    "Retry the same read once.",
                ),
                None,
            )
        return ToolResult(proposal_id=proposal.id, tool="lookup_order", ok=True, data=data), None
