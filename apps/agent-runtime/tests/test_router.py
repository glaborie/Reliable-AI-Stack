from __future__ import annotations

import json

import pytest
from ras_contracts import (
    ModelRequest,
    ModelResponse,
    ProposalBatch,
    RouteBranch,
    TaskType,
    Usage,
)
from ras_runtime.config import Settings
from ras_runtime.events import ListEventSink
from ras_runtime.router import Router, match_rule

GOAL = "I was charged twice for order 4471, please refund one of them"


class FakeModelClient:
    def __init__(self, text: str | None = None, fail_if_called: bool = False) -> None:
        self._text = text
        self._fail_if_called = fail_if_called
        self.calls: list[ModelRequest] = []

    async def complete(self, req: ModelRequest) -> ModelResponse:
        if self._fail_if_called:
            raise AssertionError("model must not be called for a rule hit")
        self.calls.append(req)
        return ModelResponse(
            batch=ProposalBatch(proposals=[], text=self._text),
            usage=Usage(tokens_in=0, tokens_out=0),
            raw={},
        )


@pytest.mark.parametrize(
    ("goal", "rule_id", "branch", "task_type"),
    [
        (
            "I'm getting a lawyer about this double charge",
            "legal_or_abuse",
            RouteBranch.human,
            TaskType.legal_or_abuse,
        ),
        (
            "Please resend my receipt",
            "receipt_resend",
            RouteBranch.fixed_workflow,
            TaskType.receipt_resend,
        ),
        (
            "Cancel my order",
            "cancel_before_ship",
            RouteBranch.fixed_workflow,
            TaskType.cancel_before_ship,
        ),
        (
            "Where is my order ord_4471?",
            "order_status",
            RouteBranch.fixed_workflow,
            TaskType.order_status,
        ),
        (
            "What is your refund policy?",
            "policy_question",
            RouteBranch.direct_answer,
            TaskType.policy_question,
        ),
        (GOAL, "refund_dispute", RouteBranch.agent, TaskType.refund_dispute),
    ],
)
async def test_each_rule_routes_without_model_call(
    goal: str,
    rule_id: str,
    branch: RouteBranch,
    task_type: TaskType,
) -> None:
    model = FakeModelClient(fail_if_called=True)
    sink = ListEventSink()
    routed = await Router(model, Settings(), sink).route(goal)
    route = routed.route

    assert routed.latency_ms >= 0
    assert route.rule_id == rule_id
    assert route.branch == branch
    assert route.task_type == task_type
    assert route.method == "rule"
    assert route.confidence == 1.0
    assert model.calls == []
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event == {
        "event": "route_decided",
        "branch": branch.value,
        "task_type": task_type.value,
        "method": "rule",
        "rule_id": rule_id,
        "confidence": 1.0,
        "latency_ms": event["latency_ms"],
    }
    assert isinstance(event["latency_ms"], float | int)
    assert event["latency_ms"] >= 0


def test_rule_ordering_prefers_legal_then_cancel() -> None:
    legal = match_rule("I want a lawyer and to resend my receipt")
    assert legal is not None
    assert legal.rule_id == "legal_or_abuse"

    cancel = match_rule("Cancel my order and what is the status of order 4471?")
    assert cancel is not None
    assert cancel.rule_id == "cancel_before_ship"


def test_policy_question_rule_ignores_goals_with_order_ids() -> None:
    rule = match_rule("What is the refund policy for ord_4471?")
    assert rule is not None
    assert rule.rule_id == "refund_dispute"


async def test_classify_accepts_valid_high_confidence_json() -> None:
    payload = {"branch": "fixed_workflow", "task_type": "order_status", "confidence": 0.9}
    model = FakeModelClient(json.dumps(payload))
    sink = ListEventSink()
    routed = await Router(model, Settings(model_router="router-tier"), sink).route(
        "Hi there, help me"
    )
    route = routed.route

    assert routed.latency_ms >= 0
    assert route.branch == RouteBranch.fixed_workflow
    assert route.task_type == TaskType.order_status
    assert route.method == "model"
    assert route.confidence == 0.9
    assert route.rule_id is None
    assert len(model.calls) == 1
    assert model.calls[0].model == "router-tier"
    assert model.calls[0].tools == []
    assert model.calls[0].allow_tools == []
    assert model.calls[0].dynamic_messages[0].content == "Hi there, help me"
    assert sink.events[0]["event"] == "route_decided"
    assert sink.events[0]["method"] == "model"


async def test_classify_low_confidence_falls_back_to_agent() -> None:
    payload = {"branch": "human", "task_type": "legal_or_abuse", "confidence": 0.59}
    routed = await Router(FakeModelClient(json.dumps(payload)), Settings()).route(
        "unclear request"
    )
    route = routed.route

    assert route.branch == RouteBranch.agent
    assert route.task_type == TaskType.unspecified
    assert route.method == "fallback"
    assert route.confidence == 0.59
    assert route.rule_id is None


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"branch": "teleport", "task_type": "order_status", "confidence": 0.9}),
        json.dumps({"branch": "agent", "task_type": "nonsense", "confidence": 0.9}),
        json.dumps({"branch": "agent", "task_type": "unspecified", "confidence": 2.0}),
    ],
)
async def test_classify_invalid_output_falls_back_to_agent(text: str) -> None:
    routed = await Router(FakeModelClient(text), Settings()).route("unclear request")
    route = routed.route

    assert route.branch == RouteBranch.agent
    assert route.task_type == TaskType.unspecified
    assert route.method == "fallback"
    assert route.confidence == 0.0
    assert route.rule_id is None


async def test_legal_wording_always_routes_human() -> None:
    model = FakeModelClient(
        json.dumps({"branch": "direct_answer", "task_type": "policy_question", "confidence": 1.0})
    )
    routed = await Router(model, Settings()).route("I will call the police")
    route = routed.route
    assert route.branch == RouteBranch.human
    assert route.method == "rule"
    assert model.calls == []
