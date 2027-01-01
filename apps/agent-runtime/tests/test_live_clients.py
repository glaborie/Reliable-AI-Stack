from __future__ import annotations

import asyncio
import copy
import json
import logging
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import ras_runtime.eval_runner as eval_runner_module
from ras_contracts import (
    Message,
    ModelRequest,
    StopReason,
    TaskType,
    ToolSchema,
)
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.eval_runner import main as eval_main
from ras_runtime.live_clients import (
    LiveModelClient,
    ModelClientError,
    ReplayModelClient,
    build_model_client,
    compute_cost_usd,
    load_pricing,
    request_hash,
)
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_state import InMemoryStateStore

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"
REQUEST_ID = "req_demo_0001"

ORDERS = {
    "ord_4471": {
        "order_id": "ord_4471",
        "customer_id": "cus_1042",
        "status": "paid",
        "items_summary": "2 x Studio Headphones",
        "total_cents": 8000,
        "created_at": "2026-12-20T10:00:00Z",
    }
}
PAYMENTS = {
    "ord_4471": [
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
}


class FakeCommerce:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.refunds: dict[str, dict[str, Any]] = {}
        self.refunded_cents: dict[str, int] = {}

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.calls.append(f"lookup_order:{order_id}")
        if order_id not in ORDERS:
            raise OrderNotFound(f"No order `{order_id}`.")
        return copy.deepcopy(ORDERS[order_id])

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        self.calls.append(f"list_payments:{order_id}")
        if order_id not in PAYMENTS:
            raise OrderNotFound(f"No order `{order_id}`.")
        return copy.deepcopy(PAYMENTS[order_id])

    async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }

    async def get_refund_policy(self) -> dict[str, Any]:
        return {"version": "v3", "text": "Refund the duplicate payment in full."}

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self.calls.append(f"refund:{payment_id}")
        if idempotency_key in self.refunds:
            return self.refunds[idempotency_key]
        receipt = {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }
        self.refunds[idempotency_key] = receipt
        self.refunded_cents[payment_id] = self.refunded_cents.get(payment_id, 0) + amount_cents
        return receipt


def _lookup_schema() -> ToolSchema:
    return ToolSchema(
        name="lookup_order",
        description="Look up an order.",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    )


def _response_payload(
    content: str | None = "thinking",
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    tokens_in: int = 1000,
    tokens_out: int = 200,
    cached: int = 400,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message}],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


async def test_live_client_request_shape_usage_cost_and_recording(
    tmp_path: Path,
) -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json=_response_payload(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": '{"order_id": "ord_4471"}',
                        },
                    }
                ]
            ),
        )

    recording = tmp_path / "recording.jsonl"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient(
            "http://live.test/v1",
            "secret-key",
            client=http_client,
            pricing={
                "model-x": {
                    "input_per_million_usd": 10,
                    "output_per_million_usd": 30,
                    "cache_read_per_million_usd": 1,
                }
            },
            record_path=recording,
        )
        req = ModelRequest(
            model="model-x",
            prefix_messages=[
                Message(role="system", content="sys"),
                Message(role="user", content="goal"),
            ],
            dynamic_messages=[Message(role="tool", content="tool-payload")],
            tools=[_lookup_schema()],
            max_proposals=4,
            allow_tools=["lookup_order"],
        )
        response = await live.complete(req)

    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == "http://live.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    payload = json.loads(request.content)
    assert payload["model"] == "model-x"
    assert payload["temperature"] == 0
    assert payload["tools"][0]["type"] == "function"
    assert payload["tools"][0]["function"]["name"] == "lookup_order"
    assert payload["messages"][0] == {"role": "system", "content": "sys"}
    assert payload["messages"][1] == {"role": "user", "content": "goal"}
    assert "tool-payload" in payload["messages"][2]["content"]
    assert live.last_request_payload == payload
    assert len(response.batch.proposals) == 1
    assert response.batch.proposals[0].tool == "lookup_order"
    assert response.batch.proposals[0].args == {"order_id": "ord_4471"}
    assert response.batch.text == "thinking"
    assert response.usage.tokens_in == 1000
    assert response.usage.tokens_out == 200
    assert response.usage.cache_read_tokens == 400
    assert response.usage.cost_usd == Decimal("0.0124")
    lines = recording.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["key"] == request_hash(req)
    assert record["response"]["batch"]["proposals"][0]["tool"] == "lookup_order"


async def test_live_unknown_model_costs_zero_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: list[httpx.Request] = []
    captured.append(httpx.Request("POST", "http://live.test/v1/chat/completions"))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_response_payload(content="hello"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient("http://live.test/v1", None, client=http_client, pricing={})
        with caplog.at_level(logging.WARNING):
            response = await live.complete(
                ModelRequest(
                    model="unknown-model",
                    prefix_messages=[],
                    dynamic_messages=[Message(role="user", content="hi")],
                    tools=[],
                    max_proposals=4,
                    allow_tools=[],
                )
            )
    assert response.usage.cost_usd == Decimal("0")
    assert any("unknown model" in record.message for record in caplog.records)
    assert captured


async def test_live_honors_max_proposals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "lookup_order", "arguments": '{"order_id":"ord_4471"}'},
        }
        for i in range(5)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_response_payload(tool_calls=calls))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient("http://live.test/v1", None, client=http_client, pricing={})
        with caplog.at_level(logging.WARNING):
            response = await live.complete(
                ModelRequest(
                    model="m",
                    prefix_messages=[],
                    dynamic_messages=[Message(role="user", content="hi")],
                    tools=[_lookup_schema()],
                    max_proposals=2,
                    allow_tools=["lookup_order"],
                )
            )
    assert len(response.batch.proposals) == 2
    assert any("truncating to 2" in record.message for record in caplog.records)


async def test_live_preserves_tool_calls_and_tool_call_id_round_trip(
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        if len(captured) == 1:
            return httpx.Response(
                200,
                json=_response_payload(
                    tool_calls=[
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "lookup_order",
                                "arguments": '{"order_id": "ord_4471"}',
                            },
                        }
                    ]
                ),
            )
        return httpx.Response(
            200,
            json=_response_payload(
                tool_calls=[
                    {
                        "id": "call_finish",
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "arguments": '{"summary":"done","actions_taken":[]}',
                        },
                    }
                ]
            ),
        )

    state = InMemoryStateStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient("http://live.test/v1", None, client=http_client, pricing={})
        loop = AgentLoop(
            live,
            FakeCommerce(),
            state,
            Settings(trace_dir=str(tmp_path / "traces")),
            state=state,
        )
        result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert result.stop_reason == StopReason.completed
    assert len(captured) == 2
    second_messages = captured[1]["messages"]
    assistant_turn = next(
        message
        for message in second_messages
        if message["role"] == "assistant" and message.get("tool_calls")
    )
    assert assistant_turn["tool_calls"] == [
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "lookup_order",
                "arguments": '{"order_id":"ord_4471"}',
            },
        }
    ]
    tool_turn = next(message for message in second_messages if message["role"] == "tool")
    assert tool_turn["tool_call_id"] == "call_abc"
    assert "ord_4471" in tool_turn["content"]


async def test_live_invalid_tool_args_become_instructional_errors(
    tmp_path: Path,
) -> None:
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(
                200,
                json=_response_payload(
                    tool_calls=[
                        {
                            "id": "bad",
                            "type": "function",
                            "function": {
                                "name": "lookup_order",
                                "arguments": '{"order_id": 123}',
                            },
                        }
                    ]
                ),
            )
        return httpx.Response(
            200,
            json=_response_payload(
                tool_calls=[
                    {
                        "id": "finish",
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "arguments": '{"summary":"done","actions_taken":[]}',
                        },
                    }
                ]
            ),
        )

    commerce = FakeCommerce()
    state = InMemoryStateStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient("http://live.test/v1", None, client=http_client, pricing={})
        loop = AgentLoop(
            live,
            commerce,
            state,
            Settings(trace_dir=str(tmp_path / "traces")),
            state=state,
        )
        result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    assert result.stop_reason == StopReason.completed
    invalid_result = result.steps[0].results[0]
    assert invalid_result.ok is False
    assert invalid_result.error is not None
    assert invalid_result.error.code == "invalid_args"
    assert invalid_result.error.try_next
    assert commerce.calls == []


def _featured_live_handler() -> tuple[Any, dict[str, int]]:
    counter = {"n": 0}
    steps = [
        ("lookup_order", {"order_id": "ord_4471"}),
        ("list_payments", {"order_id": "ord_4471"}),
        (
            "issue_refund",
            {
                "payment_id": "pay_4471_b",
                "amount_cents": 4000,
                "reason": "duplicate charge",
            },
        ),
        (
            "finish",
            {
                "summary": "Refunded pay_4471_b.",
                "actions_taken": ["lookup_order(ord_4471)", "list_payments(ord_4471)"],
            },
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        index = counter["n"]
        counter["n"] += 1
        tool_name, args = steps[min(index, len(steps) - 1)]
        return httpx.Response(
            200,
            json=_response_payload(
                tool_calls=[
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(args),
                        },
                    }
                ],
                tokens_in=100,
                tokens_out=20,
                cached=10,
            ),
        )

    return handler, counter


async def test_recording_and_replay_reproduce_featured_scenario(
    tmp_path: Path,
) -> None:
    recording = tmp_path / "recording.jsonl"
    pricing = {"live-model": {"input_per_million_usd": 1, "output_per_million_usd": 2}}
    handler, counter = _featured_live_handler()
    live_commerce = FakeCommerce()
    live_state = InMemoryStateStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        live = LiveModelClient(
            "http://live.test/v1",
            "key",
            client=http_client,
            pricing=pricing,
            record_path=recording,
        )
        live_service = RequestService(
            live,
            live_commerce,
            live_state,
            Settings(
                model_agent="live-model",
                trace_dir=str(tmp_path / "live-traces"),
            ),
            state=live_state,
            approval_source=FixedApprovalSource("approved", "appr_001"),
        )
        live_outcome = await live_service.handle(REQUEST_ID, "cus_1042", GOAL)
    assert live_outcome.stop_reason == StopReason.completed
    assert live_commerce.refunded_cents == {"pay_4471_b": 4000}
    assert counter["n"] == 4
    assert len(recording.read_text().splitlines()) == 4

    replay_commerce = FakeCommerce()
    replay_state = InMemoryStateStore()
    replay = ReplayModelClient(recording)
    replay_service = RequestService(
        replay,
        replay_commerce,
        replay_state,
        Settings(
            model_agent="live-model",
            trace_dir=str(tmp_path / "replay-traces"),
        ),
        state=replay_state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    replay_outcome = await replay_service.handle(REQUEST_ID, "cus_1042", GOAL)

    assert replay_outcome.stop_reason == StopReason.completed
    assert replay.misses == 0
    assert replay_commerce.refunded_cents == {"pay_4471_b": 4000}
    assert live_outcome.run is not None
    assert replay_outcome.run is not None
    live_proposals = [
        [(proposal.tool, proposal.args) for proposal in step.proposals]
        for step in live_outcome.run.steps
    ]
    replay_proposals = [
        [(proposal.tool, proposal.args) for proposal in step.proposals]
        for step in replay_outcome.run.steps
    ]
    assert replay_proposals == live_proposals
    assert len(replay_state.ledger_entries()) == 1
    assert replay_state.ledger_entries()[0].status == "succeeded"

    second_replay = ReplayModelClient(recording)
    second_service = RequestService(
        second_replay,
        FakeCommerce(),
        InMemoryStateStore(),
        Settings(model_agent="live-model", trace_dir=str(tmp_path / "replay2")),
        state=InMemoryStateStore(),
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    second_outcome = await second_service.handle(REQUEST_ID, "cus_1042", GOAL)
    assert second_outcome.stop_reason == StopReason.completed
    assert second_replay.misses == 0


def test_build_model_client_modes_and_missing_live_config(tmp_path: Path) -> None:
    scripted = build_model_client(Settings(), SCRIPTED / "featured_read_only.json")
    assert isinstance(scripted, ScriptedModelClient)
    with pytest.raises(ModelClientError, match="RAS_BASE_URL"):
        build_model_client(Settings(mode="live"))
    live = build_model_client(
        Settings(
            mode="live",
            base_url="http://live.test/v1",
            api_key="k",
            model_router="r",
            model_agent="a",
        )
    )
    assert isinstance(live, LiveModelClient)
    replay = build_model_client(Settings(mode="replay", trace_dir=str(tmp_path)))
    assert isinstance(replay, ReplayModelClient)
    assert load_pricing(ROOT / "config" / "pricing.json")
    assert compute_cost_usd("unknown", 1000, 1000, 0, {}) == Decimal("0")
    pricing = {
        "m": {
            "input_per_million_usd": 2,
            "output_per_million_usd": 4,
            "cache_read_per_million_usd": 1,
        }
    }
    assert compute_cost_usd("m", 1_000_000, 1_000_000, 500_000, pricing) == Decimal("5.5")
    assert compute_cost_usd("m", 1_000_000, 0, 0, {"m": {"input": 2, "output": 4}}) == Decimal(
        "0"
    )


def test_ras_eval_live_flag_uses_live_client_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    recording = tmp_path / "live-recording.jsonl"
    handler, _ = _featured_live_handler()

    async def record() -> StopReason | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            live = LiveModelClient(
                "http://live.test/v1",
                "key",
                client=http_client,
                pricing={},
                record_path=recording,
            )
            state = InMemoryStateStore()
            service = RequestService(
                live,
                FakeCommerce(),
                state,
                Settings(trace_dir=str(tmp_path / "live-record-traces")),
                state=state,
                approval_source=FixedApprovalSource("approved", "appr_001"),
            )
            outcome = await service.handle("req_eval_double_001", "cus_1042", GOAL)
            return outcome.stop_reason

    assert asyncio.run(record()) == StopReason.completed
    monkeypatch.setattr(
        eval_runner_module,
        "build_live_model_client",
        lambda settings: ReplayModelClient(recording),
    )
    json_out = tmp_path / "live-report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ras-eval",
            "--live",
            "-k",
            "1",
            "--case",
            "double_charge_featured",
            "--json",
            str(json_out),
            "--trace-root",
            str(tmp_path / "eval-traces"),
        ],
    )
    eval_main()
    captured = capsys.readouterr()
    assert "pass^1=1.000" in captured.out
    report = json.loads(json_out.read_text())
    assert report["summary"]["cases"] == 1
    assert report["summary"]["pass_k"] == 1.0
