from __future__ import annotations

import asyncio
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import ras_runtime.cli as cli_module
from ras_contracts import ModelRequest, ModelResponse, TaskType
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_state import SQLiteStateStore
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[3]
SCRIPTED = ROOT / "seed" / "scripted"
GOAL = "I was charged twice for order 4471, please refund one of them"
REQUEST_ID = "req_demo_0001"


class FakeCommerce:
    def __init__(self) -> None:
        self.refunds: dict[str, dict[str, Any]] = {}
        self.lookup_calls: list[str] = []

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.lookup_calls.append(order_id)
        if order_id != "ord_4471":
            raise OrderNotFound(f"No order `{order_id}`.")
        return {
            "order_id": "ord_4471",
            "customer_id": "cus_1042",
            "status": "paid",
            "items_summary": "2 x Studio Headphones",
            "total_cents": 8000,
            "created_at": "2026-12-20T10:00:00Z",
        }

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        return [
            {
                "payment_id": "pay_4471_b",
                "amount_cents": 4000,
                "status": "captured",
                "refunded_cents": 0,
            }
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
        return receipt


class Crash(BaseException):
    pass


class CrashOnSecondModelCall(ScriptedModelClient):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        if self.calls == 2:
            raise Crash()
        return await super().complete(req)


def test_cli_route_prints_route_fields() -> None:
    result = CliRunner().invoke(cli_module.app, ["route", "--goal", "What is your refund policy?"])

    assert result.exit_code == 0
    assert "branch=direct_answer" in result.stdout
    assert "task_type=policy_question" in result.stdout
    assert "method=rule" in result.stdout
    assert "rule_id=policy_question" in result.stdout
    assert "confidence=1.0" in result.stdout


def test_cli_route_uses_configured_model_for_classify() -> None:
    result = CliRunner().invoke(
        cli_module.app,
        [
            "route",
            "--goal",
            "I forgot my password and cannot log in",
            "--scenario",
            str(SCRIPTED / "classify_human.json"),
        ],
    )

    assert result.exit_code == 0
    assert "branch=human" in result.stdout
    assert "method=model" in result.stdout
    assert "rule_id=None" in result.stdout


def test_cli_fails_loudly_when_sqlite_state_cannot_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def failing_store(_path: Any) -> SQLiteStateStore:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(cli_module, "SQLiteStateStore", failing_store)
    result = CliRunner().invoke(
        cli_module.app,
        [
            "run",
            "--request-id",
            "req_1",
            "--actor",
            "cus_1042",
            "--goal",
            GOAL,
            "--scenario",
            str(SCRIPTED / "featured_read_only.json"),
        ],
    )

    assert result.exit_code != 0
    assert "cannot open state store" in result.output
    assert "branch=" not in result.stdout


def test_cli_router_classify_does_not_consume_loop_script_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commerce = FakeCommerce()
    db = tmp_path / "reliable.db"
    monkeypatch.setenv("RAS_DB_PATH", str(db))
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    result = CliRunner().invoke(
        cli_module.app,
        [
            "run",
            "--request-id",
            REQUEST_ID,
            "--actor",
            "cus_1042",
            "--goal",
            "Hello, can you help me with my account?",
            "--scenario",
            str(SCRIPTED / "featured_read_only.json"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "stop_reason=completed" in result.stdout
    assert "steps=2" in result.stdout
    assert commerce.lookup_calls == ["ord_4471"]


def test_cli_human_answer_is_returned_as_tool_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scenario = tmp_path / "ask_human.json"
    scenario.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {
                                "id": "p1",
                                "tool": "ask_human",
                                "args": {"question": "Which payment should I refund?"},
                            }
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {"summary": "done", "actions_taken": []},
                            }
                        ]
                    },
                ]
            }
        )
    )
    db = tmp_path / "reliable.db"
    monkeypatch.setenv("RAS_DB_PATH", str(db))
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: FakeCommerce())
    result = CliRunner().invoke(
        cli_module.app,
        [
            "run",
            "--request-id",
            REQUEST_ID,
            "--actor",
            "cus_1042",
            "--goal",
            GOAL,
            "--scenario",
            str(scenario),
            "--human-answer",
            "Use the $40 credit",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "stop_reason=completed" in result.stdout
    state = SQLiteStateStore(db)
    record = state.get_run_by_request(REQUEST_ID)
    assert record is not None
    steps = state.steps_for(record.run_id)
    assert steps[0].results[0].tool == "ask_human"
    assert steps[0].results[0].ok is True
    assert steps[0].results[0].data == {"answer": "Use the $40 credit"}


def test_cli_resume_all_recovers_running_and_awaiting_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commerce = FakeCommerce()
    db = tmp_path / "reliable.db"
    monkeypatch.setenv("RAS_DB_PATH", str(db))
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: commerce)
    store = SQLiteStateStore(db)
    crashing = CrashOnSecondModelCall(SCRIPTED / "featured_refund.json")
    loop = AgentLoop(
        crashing,
        commerce,
        store,
        Settings(),
        state=store,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    with pytest.raises(Crash):
        asyncio.run(
            loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
        )
    paused_store = SQLiteStateStore(db)
    paused = AgentLoop(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        paused_store,
        Settings(),
        state=paused_store,
        approval_source=None,
    )
    paused_result = asyncio.run(
        paused.run("req_awaiting_0002", "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    )
    assert paused_result.awaiting_approval is not None

    result = CliRunner().invoke(
        cli_module.app,
        [
            "resume",
            "--all",
            "--scenario",
            str(SCRIPTED / "featured_refund.json"),
            "--approval-answer",
            "yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.count("stop_reason=completed") == 2
    state = SQLiteStateStore(db)
    running_record = state.get_run_by_request(REQUEST_ID)
    awaiting_record = state.get_run_by_request("req_awaiting_0002")
    assert running_record is not None and running_record.status == "completed"
    assert awaiting_record is not None and awaiting_record.status == "completed"
    assert len(commerce.refunds) == 2


def test_cli_wires_shipping_mcp_outside_injection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scenario = tmp_path / "shipping.json"
    scenario.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {
                                "id": "p1",
                                "tool": "get_shipping_status",
                                "args": {"order_id": "ord_4471"},
                            }
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {"summary": "shipping checked", "actions_taken": []},
                            }
                        ]
                    },
                ]
            }
        )
    )
    db = tmp_path / "reliable.db"
    monkeypatch.setenv("RAS_DB_PATH", str(db))
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: FakeCommerce())
    result = CliRunner().invoke(
        cli_module.app,
        [
            "run",
            "--request-id",
            REQUEST_ID,
            "--actor",
            "cus_1042",
            "--goal",
            GOAL,
            "--scenario",
            str(scenario),
        ],
    )

    assert result.exit_code == 0, result.output
    state = SQLiteStateStore(db)
    record = state.get_run_by_request(REQUEST_ID)
    assert record is not None
    shipping = state.steps_for(record.run_id)[0].results[0]
    assert shipping.tool == "get_shipping_status"
    assert shipping.ok is True
    assert shipping.data is not None
    assert shipping.data["carrier"] == "UPS"


def test_cli_mcp_injection_is_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    instances: list[Any] = []

    class FakeMCP:
        def __init__(self, command: Any = None, *, env: Any = None, timeout: float = 5.0):
            self.env = env
            self.started = False
            self.shutdown_called = False
            instances.append(self)

        async def start(self) -> None:
            self.started = True

        async def shutdown(self) -> None:
            self.shutdown_called = True

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return {}

    monkeypatch.setenv("RAS_DB_PATH", str(tmp_path / "reliable.db"))
    monkeypatch.setattr(cli_module, "HTTPCommerceClient", lambda base_url: FakeCommerce())
    monkeypatch.setattr(cli_module, "StdioMCPClient", FakeMCP)
    runner = CliRunner()
    base = [
        "run",
        "--actor",
        "cus_1042",
        "--goal",
        "Where is my order ord_4471?",
    ]
    first = runner.invoke(cli_module.app, [*base, "--request-id", "req_human_1"])
    assert first.exit_code == 0, first.output
    second = runner.invoke(
        cli_module.app,
        [*base, "--request-id", "req_human_2", "--mcp-injection"],
    )
    assert second.exit_code == 0, second.output
    assert len(instances) == 2
    assert all(instance.started and instance.shutdown_called for instance in instances)
    assert instances[0].env is None
    assert instances[1].env == {"RAS_MCP_INJECTION": "1"}


def _load_demo() -> ModuleType:
    path = ROOT / "scripts" / "demo.py"
    spec = importlib.util.spec_from_file_location("ras_demo_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_maps_tool_progress_and_reads_no_environment() -> None:
    demo = _load_demo()
    assert demo.progress_label("list_payments") == "Checking your payments…"
    assert demo.progress_label("get_refund_policy") == "Reading the refund policy…"
    assert (
        demo.approval_progress(
            "Refund $40.00 on payment pay_4471_b for order ord_4471 — reason: duplicate charge"
        )
        == "Waiting for approval: Refund $40.00 on payment pay_4471_b…"
    )
    source = (ROOT / "scripts" / "demo.py").read_text()
    assert "os.environ" not in source
    assert "COMPOSE_COMMERCE_PORT" not in source
