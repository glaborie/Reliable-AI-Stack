from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import ras_runtime.cli as cli_module
from ras_contracts import (
    ModelRequest,
    ModelResponse,
    Proposal,
    ProposalBatch,
    StopReason,
    Usage,
)
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_state import InMemoryStateStore
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = ROOT / "seed" / "scripted" / "featured_read_only.json"
GOAL = "I was charged twice for order 4471, please refund one of them"
ORDER = {
    "order_id": "ord_4471",
    "customer_id": "cus_1042",
    "status": "paid",
    "items_summary": "2 x Studio Headphones",
    "total_cents": 8000,
    "created_at": "2026-12-20T10:00:00Z",
}


class InMemoryCommerce:
    def __init__(self, orders: dict[str, dict[str, Any]]) -> None:
        self._orders = orders
        self.calls: list[str] = []

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.calls.append(order_id)
        if order_id not in self._orders:
            raise OrderNotFound(f"No order `{order_id}`.")
        return self._orders[order_id]

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        if order_id not in self._orders:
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
        return {
            "order_id": order_id,
            "carrier": "UPS",
            "status": "in_transit",
            "last_update": "2026-12-21T09:00:00Z",
        }

    async def get_refund_policy(self) -> dict[str, Any]:
        return {"version": "v3", "text": "Refund the duplicate payment in full."}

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


class RecordingScripted(ScriptedModelClient):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.requests: list[ModelRequest] = []

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.requests.append(req)
        return await super().complete(req)


class SingleTurnClient:
    def __init__(self, proposals: list[Proposal]) -> None:
        self._batch = ProposalBatch(proposals=proposals)

    async def complete(self, req: ModelRequest) -> ModelResponse:
        return ModelResponse(
            batch=self._batch,
            usage=Usage(tokens_in=1, tokens_out=1),
            raw={},
        )


def test_settings_defaults_match_spec() -> None:
    settings = Settings.from_env({})
    assert settings.mode == "scripted"
    assert settings.max_steps == 12
    assert settings.max_tokens == 20000
    assert settings.approval_threshold_cents == 2500
    assert settings.commerce_url == "http://commerce-mock:8001"


def test_settings_reads_env() -> None:
    settings = Settings.from_env(
        {
            "RAS_MODE": "live",
            "RAS_MODEL_AGENT": "model-x",
            "RAS_MAX_STEPS": "5",
            "RAS_WRITES_DISABLED": "true",
            "RAS_MAX_COST_USD": "0.25",
        }
    )
    assert settings.mode == "live"
    assert settings.model_agent == "model-x"
    assert settings.max_steps == 5
    assert settings.writes_disabled is True
    assert str(settings.max_cost_usd) == "0.25"


async def test_scripted_client_reads_scenario_fixture() -> None:
    client = ScriptedModelClient(SCENARIO)
    request = ModelRequest(
        model="scripted",
        prefix_messages=[],
        dynamic_messages=[],
        tools=[],
        max_proposals=4,
        allow_tools=["lookup_order", "finish"],
    )
    first = await client.complete(request)
    assert first.batch.proposals[0].tool == "lookup_order"
    assert first.usage.tokens_in == 40
    second = await client.complete(request)
    assert second.batch.proposals[0].tool == "finish"
    with pytest.raises(RuntimeError, match="exhausted"):
        await client.complete(request)


async def test_featured_read_only_run_completes_in_memory() -> None:
    model = RecordingScripted(SCENARIO)
    commerce = InMemoryCommerce({"ord_4471": ORDER})
    store = InMemoryStateStore()
    loop = AgentLoop(model, commerce, store, Settings())

    result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    assert len(result.steps) == 2
    assert store.steps_for(result.run_id) == result.steps
    assert commerce.calls == ["ord_4471"]
    lookup_result = result.steps[0].results[0]
    assert lookup_result.ok is True
    assert lookup_result.data == ORDER
    finish_result = result.steps[1].results[0]
    assert finish_result.tool == "finish"
    assert finish_result.ok is True
    assert len(model.requests) == 2
    assert any('"ord_4471"' in message.content for message in model.requests[1].dynamic_messages)


async def test_invalid_proposal_returns_instructional_error_then_finishes(
    tmp_path: Path,
) -> None:
    scenario = tmp_path / "unknown_tool.json"
    scenario.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {
                                "id": "p1",
                                "tool": "send_email",
                                "args": {"to": "cus_1042"},
                            }
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {"summary": "cannot write", "actions_taken": []},
                            }
                        ]
                    },
                ]
            }
        )
    )
    commerce = InMemoryCommerce({"ord_4471": ORDER})
    loop = AgentLoop(ScriptedModelClient(scenario), commerce, InMemoryStateStore(), Settings())

    result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    first_result = result.steps[0].results[0]
    assert first_result.ok is False
    assert first_result.error is not None
    assert first_result.error.code == "unknown_tool"
    assert first_result.error.try_next is not None


async def test_limit_steps_stops_the_run() -> None:
    loop = AgentLoop(
        ScriptedModelClient(SCENARIO),
        InMemoryCommerce({"ord_4471": ORDER}),
        InMemoryStateStore(),
        Settings(max_steps=1),
    )

    result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.limit_steps
    assert len(result.steps) == 1


def test_cli_run_reaches_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeCommerce:
        async def lookup_order(self, order_id: str) -> dict[str, Any]:
            return ORDER

        async def get_shipping_status(self, order_id: str) -> dict[str, Any]:
            return {
                "order_id": order_id,
                "carrier": "UPS",
                "status": "in_transit",
                "last_update": "",
            }

        async def get_refund_policy(self) -> dict[str, Any]:
            return {"version": "v3", "text": "refund policy"}

        async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
            return [
                {
                    "payment_id": "pay_4471_b",
                    "amount_cents": 4000,
                    "status": "captured",
                    "refunded_cents": 0,
                }
            ]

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

    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: FakeCommerce())
    monkeypatch.setenv("RAS_DB_PATH", str(tmp_path / "reliable.db"))
    monkeypatch.setenv("RAS_TRACE_DIR", str(tmp_path / "traces"))
    result = CliRunner().invoke(
        cli_module.app,
        [
            "run",
            "--request-id",
            "req_demo_0001",
            "--actor",
            "cus_1042",
            "--goal",
            GOAL,
            "--approver",
            "appr_001",
            "--approval-answer",
            "yes",
        ],
    )
    assert result.exit_code == 0
    assert "stop_reason=completed" in result.stdout


async def test_unknown_order_becomes_not_found_tool_result(tmp_path: Path) -> None:
    scenario = tmp_path / "unknown.json"
    scenario.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_9999"}}
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {"summary": "not found", "actions_taken": []},
                            }
                        ]
                    },
                ]
            }
        )
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        InMemoryCommerce({"ord_4471": ORDER}),
        InMemoryStateStore(),
        Settings(),
    )

    result = await loop.run("req_demo_0001", "cus_1042", GOAL)

    assert result.stop_reason == StopReason.completed
    error_result = result.steps[0].results[0]
    assert error_result.ok is False
    assert error_result.error is not None
    assert error_result.error.code == "not_found"
