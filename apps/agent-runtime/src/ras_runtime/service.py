from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from ras_contracts import (
    ApprovalRequest,
    Message,
    ModelClient,
    ModelRequest,
    Route,
    RouteBranch,
    StopReason,
    TaskType,
)
from ras_state import ApprovalSource, StateStore

from .commerce import CommerceClient, CommerceError, OrderNotFound
from .config import Settings
from .events import EventSink
from .loop import AgentLoop, MCPToolClient, RunResult
from .router import Router
from .store import Store

_ORD_ID = re.compile(r"\bord_\d+\b", re.IGNORECASE)
_ORDER_NUMBER = re.compile(r"\border\s*#?\s*(\d+)\b", re.IGNORECASE)


def extract_order_id(goal: str) -> str | None:
    direct = _ORD_ID.search(goal)
    if direct:
        return direct.group(0).lower()
    numbered = _ORDER_NUMBER.search(goal)
    if numbered:
        return f"ord_{numbered.group(1)}"
    return None


@dataclass(frozen=True)
class Outcome:
    request_id: str
    route: Route
    stop_reason: StopReason | None
    answer: str | None = None
    run: RunResult | None = None
    detail: str | None = None
    awaiting_approval: ApprovalRequest | None = None

    @property
    def agent_ran(self) -> bool:
        return self.run is not None


class RequestService:
    def __init__(
        self,
        model_client: ModelClient,
        commerce: CommerceClient,
        store: Store,
        settings: Settings,
        sink: EventSink | None = None,
        human_answer: str | None = None,
        state: StateStore | None = None,
        approval_source: ApprovalSource | None = None,
        mcp_client: MCPToolClient | None = None,
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._settings = settings
        self._state = state if state is not None else store
        self._router = Router(model_client, settings, sink)
        self._loop = AgentLoop(
            model_client,
            commerce,
            store,
            settings,
            human_answer=human_answer,
            sink=sink,
            state=state,
            approval_source=approval_source,
            mcp_client=mcp_client,
        )

    async def handle(self, request_id: str, actor_id: str, goal: str) -> Outcome:
        route = await self._router.route(goal)
        if route.branch == RouteBranch.human:
            now = datetime.now(UTC)
            self._state.add_memory(
                kind="episodic",
                subject_id=actor_id,
                content=(
                    f"Request {request_id} on {now.date().isoformat()}: "
                    f"needs_human. Human handoff for {route.task_type.value}."
                ),
                provenance=f"runtime:human:{request_id}",
                created_at=now,
            )
            return Outcome(
                request_id,
                route,
                StopReason.needs_human,
                answer="Handed off to a human agent.",
            )
        if route.branch == RouteBranch.direct_answer:
            answer = await self._direct_answer(goal)
            return Outcome(request_id, route, StopReason.completed, answer=answer)
        if route.branch == RouteBranch.fixed_workflow:
            answer = await self._fixed_workflow(route.task_type, goal)
            return Outcome(request_id, route, StopReason.completed, answer=answer)
        run = await self._loop.run(
            request_id,
            actor_id,
            goal,
            branch=route.branch,
            task_type=route.task_type,
            route=route,
            route_latency_ms=self._router.last_latency_ms,
        )
        return Outcome(
            request_id,
            route,
            run.stop_reason,
            run=run,
            detail=run.detail,
            awaiting_approval=run.awaiting_approval,
        )

    async def _direct_answer(self, goal: str) -> str:
        policy = await self._commerce.get_refund_policy()
        version = str(policy.get("version", "v3"))
        text = str(policy.get("text", ""))
        request = ModelRequest(
            model=self._settings.model_router or "scripted",
            prefix_messages=[
                Message(
                    role="system",
                    content=(
                        f"Answer the customer using only this refund policy ({version}). "
                        f"Cite policy:{version}. Do not use tools."
                    ),
                )
            ],
            dynamic_messages=[
                Message(role="user", content=f"Policy text: {text}\n\nCustomer goal: {goal}")
            ],
            tools=[],
            max_proposals=0,
            allow_tools=[],
        )
        response = await self._model_client.complete(request)
        answer = (response.batch.text or "").strip() or text
        citation = f"policy:{version}"
        if citation not in answer:
            answer = f"{answer} [{citation}]"
        return answer

    async def _fixed_workflow(self, task_type: TaskType, goal: str) -> str:
        order_id = extract_order_id(goal)
        if task_type == TaskType.order_status:
            if order_id is None:
                return "Please provide an order id so I can check its status."
            try:
                order = await self._commerce.lookup_order(order_id)
                shipping = await self._commerce.get_shipping_status(order_id)
            except OrderNotFound as exc:
                return str(exc)
            except (CommerceError, httpx.HTTPError):
                return "I couldn't reach the order system right now. Please try again shortly."
            return (
                f"Order {order['order_id']} is {order['status']} ({order['items_summary']}, "
                f"total ${order['total_cents'] / 100:.2f}). Shipping with {shipping['carrier']}: "
                f"{shipping['status']} (last update {shipping['last_update']})."
            )
        order_note = ""
        if order_id is not None:
            try:
                order = await self._commerce.lookup_order(order_id)
                order_note = f" Order {order['order_id']} is currently {order['status']}."
            except (CommerceError, httpx.HTTPError):
                order_note = ""
        if task_type == TaskType.receipt_resend:
            return f"I've recorded your request to resend the receipt.{order_note}"
        if task_type == TaskType.cancel_before_ship:
            return f"I've recorded your request to cancel the order before shipment.{order_note}"
        return "Your request has been recorded."
