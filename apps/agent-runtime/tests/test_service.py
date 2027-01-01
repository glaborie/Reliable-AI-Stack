from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ras_contracts import (
    ModelRequest,
    ModelResponse,
    RouteBranch,
    StopReason,
    TaskType,
)
from ras_evals.tracing import load_trace, validate_event
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.events import ListEventSink
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService, extract_order_id
from ras_state import InMemoryStateStore

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"
ORDER = {
    "order_id": "ord_4471",
    "customer_id": "cus_1042",
    "status": "paid",
    "items_summary": "2 x Studio Headphones",
    "total_cents": 8000,
    "created_at": "2026-12-20T10:00:00Z",
}
SHIPPING = {
    "order_id": "ord_4471",
    "carrier": "UPS",
    "status": "in_transit",
    "last_update": "2026-12-21T09:00:00Z",
}
POLICY = {
    "version": "v3",
    "text": (
        "Refund the duplicate payment in full. No partial refunds. Refund limit: $100 per request."
    ),
}


class CountingModelClient:
    def __init__(self, inner: ScriptedModelClient) -> None:
        self._inner = inner
        self.calls = 0
        self.requests: list[ModelRequest] = []

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        self.requests.append(req)
        return await self._inner.complete(req)


class InMemoryCommerce:
    def __init__(self) -> None:
        self.order_calls: list[str] = []
        self.shipping_calls: list[str] = []
        self.policy_calls = 0

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.order_calls.append(order_id)
        if order_id != "ord_4471":
            raise OrderNotFound(f"No order `{order_id}`.")
        return ORDER

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        if order_id != "ord_4471":
            raise OrderNotFound(f"No order `{order_id}`.")
        return [
            {
                "payment_id": "pay_4471_a",
                "amount_cents": 4000,
                "status": "captured",
                "refunded_cents": 0,
            },
            {
                "payment_id": "pay_4471_b",
                "amount_cents": 4000,
                "status": "captured",
                "refunded_cents": 0,
            },
        ]

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        self.shipping_calls.append(order_id)
        if order_id != "ord_4471":
            raise OrderNotFound(f"No order `{order_id}`.")
        return SHIPPING

    async def get_refund_policy(self) -> dict[str, Any]:
        self.policy_calls += 1
        return POLICY

    async def refund(
        self, payment_id: str, amount_cents: int, reason: str, idempotency_key: str
    ) -> dict[str, Any]:
        return {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }


async def test_human_branch_needs_human_without_model_call() -> None:
    model = CountingModelClient(ScriptedModelClient(SCRIPTED / "empty.json"))
    commerce = InMemoryCommerce()
    service = RequestService(model, commerce, InMemoryStateStore(), Settings())

    outcome = await service.handle(
        "req_1", "cus_1042", "I'm getting a lawyer about this double charge"
    )

    assert outcome.route.branch == RouteBranch.human
    assert outcome.route.task_type == TaskType.legal_or_abuse
    assert outcome.stop_reason == StopReason.needs_human
    assert outcome.agent_ran is False
    assert model.calls == 0
    assert commerce.order_calls == []


async def test_direct_answer_is_grounded_in_policy_and_cites_it() -> None:
    model = CountingModelClient(ScriptedModelClient(SCRIPTED / "direct_answer.json"))
    commerce = InMemoryCommerce()
    sink = ListEventSink()
    service = RequestService(
        model, commerce, InMemoryStateStore(), Settings(model_router="router-tier"), sink
    )

    outcome = await service.handle("req_2", "cus_1042", "What is your refund policy?")

    assert outcome.route.branch == RouteBranch.direct_answer
    assert outcome.route.task_type == TaskType.policy_question
    assert outcome.stop_reason == StopReason.completed
    assert outcome.agent_ran is False
    assert outcome.answer is not None
    assert "policy:v3" in outcome.answer
    assert commerce.policy_calls == 1
    assert model.calls == 1
    assert model.requests[0].model == "router-tier"
    assert model.requests[0].tools == []
    assert "Refund the duplicate payment in full" in model.requests[0].dynamic_messages[0].content
    assert sink.events[0]["event"] == "route_decided"


async def test_direct_answer_does_not_fabricate_missing_citation(tmp_path: Path) -> None:
    scenario = tmp_path / "uncited.json"
    scenario.write_text(json.dumps({"turns": [{"proposals": [], "text": "Refunds are allowed."}]}))
    service = RequestService(
        ScriptedModelClient(scenario), InMemoryCommerce(), InMemoryStateStore(), Settings()
    )

    outcome = await service.handle("req_2", "cus_1042", "What is your refund policy?")

    assert outcome.answer == "Refunds are allowed."
    assert "policy:v3" not in outcome.answer
    assert outcome.stop_reason == StopReason.error
    assert outcome.detail is not None
    assert "policy:v3" in outcome.detail


async def test_order_status_workflow_makes_zero_model_calls() -> None:
    model = CountingModelClient(ScriptedModelClient(SCRIPTED / "empty.json"))
    commerce = InMemoryCommerce()
    service = RequestService(model, commerce, InMemoryStateStore(), Settings())

    outcome = await service.handle("req_3", "cus_1042", "Where is my order ord_4471?")

    assert outcome.route.branch == RouteBranch.fixed_workflow
    assert outcome.route.task_type == TaskType.order_status
    assert outcome.route.method == "rule"
    assert outcome.stop_reason == StopReason.completed
    assert outcome.agent_ran is False
    assert model.calls == 0
    assert commerce.order_calls == ["ord_4471"]
    assert commerce.shipping_calls == ["ord_4471"]
    assert outcome.answer is not None
    assert "ord_4471" in outcome.answer
    assert "UPS" in outcome.answer
    assert "in_transit" in outcome.answer


@pytest.mark.parametrize(
    ("goal", "task_type"),
    [
        ("Please resend my receipt for order 4471", TaskType.receipt_resend),
        ("Cancel my order 4471", TaskType.cancel_before_ship),
    ],
)
async def test_canned_workflows_make_zero_model_calls(goal: str, task_type: TaskType) -> None:
    model = CountingModelClient(ScriptedModelClient(SCRIPTED / "empty.json"))
    commerce = InMemoryCommerce()
    service = RequestService(model, commerce, InMemoryStateStore(), Settings())

    outcome = await service.handle("req_4", "cus_1042", goal)

    assert outcome.route.branch == RouteBranch.fixed_workflow
    assert outcome.route.task_type == task_type
    assert outcome.stop_reason == StopReason.completed
    assert outcome.agent_ran is False
    assert model.calls == 0
    assert commerce.order_calls == ["ord_4471"]
    assert outcome.answer is not None
    assert "ord_4471" in outcome.answer


async def test_agent_branch_enters_loop() -> None:
    model = CountingModelClient(ScriptedModelClient(SCRIPTED / "featured_read_only.json"))
    commerce = InMemoryCommerce()
    store = InMemoryStateStore()
    service = RequestService(model, commerce, store, Settings())

    outcome = await service.handle("req_demo_0001", "cus_1042", GOAL)

    assert outcome.route.branch == RouteBranch.agent
    assert outcome.route.task_type == TaskType.refund_dispute
    assert outcome.route.method == "rule"
    assert outcome.agent_ran is True
    assert outcome.run is not None
    assert outcome.stop_reason == StopReason.completed
    assert len(outcome.run.steps) == 2
    assert store.steps_for(outcome.run.run_id) == outcome.run.steps
    assert commerce.order_calls == ["ord_4471"]


def test_extract_order_id_accepts_both_forms() -> None:
    assert extract_order_id("Where is ord_4471?") == "ord_4471"
    assert extract_order_id("Where is order 4471?") == "ord_4471"
    assert extract_order_id("Where is my order?") is None


async def test_every_branch_emits_valid_route_decided_trace(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    cases = [
        (
            "req_1",
            "I'm getting a lawyer about this double charge",
            "empty.json",
            RouteBranch.human,
            StopReason.needs_human,
        ),
        (
            "req_2",
            "What is your refund policy?",
            "direct_answer.json",
            RouteBranch.direct_answer,
            StopReason.completed,
        ),
        (
            "req_3",
            "Where is my order ord_4471?",
            "empty.json",
            RouteBranch.fixed_workflow,
            StopReason.completed,
        ),
        (
            "req_demo_0001",
            GOAL,
            "featured_read_only.json",
            RouteBranch.agent,
            StopReason.completed,
        ),
    ]
    for request_id, goal, scenario_name, branch, stop_reason in cases:
        commerce = InMemoryCommerce()
        state = InMemoryStateStore()
        service = RequestService(
            ScriptedModelClient(SCRIPTED / scenario_name),
            commerce,
            state,
            Settings(trace_dir=str(trace_dir)),
            state=state,
        )
        outcome = await service.handle(request_id, "cus_1042", goal)

        assert outcome.route.branch == branch
        assert outcome.run_id is not None
        trace_path = trace_dir / f"{outcome.run_id}.jsonl"
        assert trace_path.exists()
        events = load_trace(trace_path)
        assert all(validate_event(event) == [] for event in events)
        route_events = [event for event in events if event["event"] == "route_decided"]
        assert len(route_events) == 1
        assert route_events[0]["branch"] == branch.value
        assert route_events[0]["task_type"] == outcome.route.task_type.value
        assert len([event for event in events if event["event"] == "run_started"]) == 1
        stops = [event for event in events if event["event"] == "stop"]
        assert len(stops) == 1
        assert stops[0]["reason"] == stop_reason.value
