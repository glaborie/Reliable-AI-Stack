from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from ras_contracts import (
    ApprovalRequest,
    Message,
    ModelClient,
    ModelRequest,
    Proposal,
    Route,
    RouteBranch,
    StopReason,
    TaskType,
)
from ras_state import ApprovalSource, LedgerExecutor, RunRecord, StateStore
from ras_tools import TOOL_SPECS, ToolExecutor, WriteContext

from .commerce import CommerceClient, CommerceError, OrderNotFound
from .config import Settings
from .events import EventSink
from .gate import scoped_credentials_for
from .loop import AgentLoop, MCPToolClient, RunResult
from .router import Router
from .store import Store
from .tracing import RunTracer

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
    trace_run_id: str | None = None

    @property
    def agent_ran(self) -> bool:
        return self.run is not None

    @property
    def run_id(self) -> str | None:
        if self.run is not None:
            return self.run.run_id
        return self.trace_run_id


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
        router_model_client: ModelClient | None = None,
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._settings = settings
        self._sink = sink
        self._state = state if state is not None else store
        self._router = Router(
            router_model_client if router_model_client is not None else model_client,
            settings,
        )
        self._ledger = LedgerExecutor(
            self._state,
            commerce,
            pending_ttl_seconds=settings.ledger_pending_ttl_seconds,
        )
        self._executor = ToolExecutor(commerce, self._state, self._ledger, mcp_client)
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
        routed = await self._router.route(goal)
        route = routed.route
        latency_ms = routed.latency_ms
        if self._sink is not None:
            self._sink.emit(
                {
                    "event": "route_decided",
                    "branch": route.branch.value,
                    "task_type": route.task_type.value,
                    "method": route.method,
                    "rule_id": route.rule_id,
                    "confidence": route.confidence,
                    "latency_ms": latency_ms,
                }
            )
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
            stop = StopReason.needs_human
            answer = "Handed off to a human agent."
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop
            )
            return Outcome(
                request_id,
                route,
                stop,
                answer=answer,
                trace_run_id=trace_run_id,
            )
        if route.branch == RouteBranch.direct_answer:
            answer, detail = await self._direct_answer(request_id, actor_id, goal)
            stop = StopReason.error if detail is not None else StopReason.completed
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop, detail
            )
            return Outcome(
                request_id,
                route,
                stop,
                answer=answer,
                detail=detail,
                trace_run_id=trace_run_id,
            )
        if route.branch == RouteBranch.fixed_workflow:
            answer = await self._fixed_workflow(route.task_type, goal)
            stop = StopReason.completed
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop
            )
            return Outcome(
                request_id,
                route,
                stop,
                answer=answer,
                trace_run_id=trace_run_id,
            )
        run = await self._loop.run(
            request_id,
            actor_id,
            goal,
            branch=route.branch,
            task_type=route.task_type,
            route=route,
            route_latency_ms=latency_ms,
        )
        return Outcome(
            request_id,
            route,
            run.stop_reason,
            run=run,
            detail=run.detail,
            awaiting_approval=run.awaiting_approval,
        )

    async def recover_pending(self) -> list[Outcome]:
        records: list[RunRecord] = []
        for status in ("running", "awaiting_approval"):
            records.extend(self._state.list_runs(status))
        outcomes: list[Outcome] = []
        seen: set[str] = set()
        for record in records:
            if record.run_id in seen:
                continue
            seen.add(record.run_id)
            outcomes.append(await self.handle(record.request_id, record.actor_id, record.goal))
        return outcomes

    def _trace_non_agent(
        self,
        request_id: str,
        actor_id: str,
        goal: str,
        route: Route,
        latency_ms: float,
        stop_reason: StopReason,
        detail: str | None = None,
    ) -> str:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)
        record = RunRecord(
            run_id=run_id,
            request_id=request_id,
            actor_id=actor_id,
            goal=goal,
            route_json={**route.model_dump(mode="json"), "latency_ms": latency_ms},
            status="completed" if stop_reason == StopReason.completed else "stopped",
            stop_reason=stop_reason.value,
            started_at=now,
            ended_at=now,
        )
        tracer = RunTracer(self._settings.trace_dir)
        tracer.open(run_id)
        try:
            tracer.emit_run_started(
                record,
                mode=self._settings.mode,
                scoped_credentials=scoped_credentials_for(route.branch, route.task_type),
            )
            tracer.emit(
                "stop",
                reason=stop_reason.value,
                detail=detail,
                steps=0,
                tokens_in=0,
                tokens_out=0,
                cache_read_tokens=0,
                cost_usd=0.0,
            )
        finally:
            tracer.close()
        return run_id

    async def _direct_answer(
        self, request_id: str, actor_id: str, goal: str
    ) -> tuple[str, str | None]:
        proposal = Proposal(id="direct_answer_policy", tool="get_refund_policy", args={})
        spec = TOOL_SPECS["get_refund_policy"]
        args = spec.args_model.model_validate({})
        execution = await self._executor.execute(
            proposal,
            args,
            WriteContext(
                request_id=request_id,
                run_id="direct_answer",
                actor_id=actor_id,
                step_no=0,
            ),
        )
        result = execution.result
        if not result.ok or not isinstance(result.data, dict):
            message = result.error.message if result.error is not None else "unknown error"
            return (
                "I couldn't read the refund policy right now. Please try again shortly.",
                f"get_refund_policy failed: {message}",
            )
        policy = result.data
        version = str(policy.get("policy_version") or "v3")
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
        answer = (response.batch.text or "").strip()
        citation = f"policy:{version}"
        if citation not in answer:
            return answer, f"direct_answer answer omitted required citation {citation}"
        return answer, None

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
