from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import ras_runtime.cli as cli_module
from ras_contracts import ModelRequest, ModelResponse, TaskType
from ras_evals.tracing import (
    EVENT_REQUIRED_FIELDS,
    TraceWriter,
    load_trace,
    sanitize_result_summary,
    validate_event,
)
from ras_evals.viewer import render_viewer, write_viewer
from ras_runtime.approvals import FixedApprovalSource
from ras_runtime.commerce import OrderNotFound
from ras_runtime.config import Settings
from ras_runtime.dlp import DLPPolicy
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.service import RequestService
from ras_state import InMemoryStateStore
from ras_tools import MCPError, StdioMCPClient
from typer.testing import CliRunner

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
    },
    "ord_4473": {
        "order_id": "ord_4473",
        "customer_id": "cus_1042",
        "status": "paid",
        "items_summary": "1 x Studio Headphones",
        "total_cents": 4000,
        "created_at": "2026-12-20T12:00:00Z",
    },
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
    ],
    "ord_4473": [
        {
            "payment_id": "pay_4473_a",
            "amount_cents": 4000,
            "status": "captured",
            "refunded_cents": 4000,
        }
    ],
}


class FakeCommerce:
    def __init__(self) -> None:
        self.refunds: dict[str, dict[str, Any]] = {}
        self.timeout_once = False

    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        if order_id not in ORDERS:
            raise OrderNotFound(f"No order `{order_id}`.")
        return copy.deepcopy(ORDERS[order_id])

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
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
        if idempotency_key in self.refunds:
            return self.refunds[idempotency_key]
        from ras_state import RefundTimeout

        receipt = {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": "2027-01-01T00:00:00Z",
        }
        self.refunds[idempotency_key] = receipt
        if self.timeout_once:
            self.timeout_once = False
            raise RefundTimeout("timeout after apply")
        return receipt


class Crash(BaseException):
    pass


class CrashOnSecondModelCall(ScriptedModelClient):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.calls = 0

    async def complete(self, req: Any) -> Any:
        self.calls += 1
        if self.calls == 2:
            raise Crash()
        return await super().complete(req)


class SecretFailingMCP:
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        raise MCPError("upstream failed with Bearer sk-secret1234567890")


class YieldingModelClient:
    def __init__(self, clients: dict[str, ScriptedModelClient]) -> None:
        self._clients = clients

    async def complete(self, req: ModelRequest) -> ModelResponse:
        goal = next(message.content for message in req.prefix_messages if message.role == "user")
        await asyncio.sleep(0)
        response = await self._clients[goal].complete(req)
        await asyncio.sleep(0)
        return response


def _sensitive_scenario(tmp_path: Path, name: str, email: str) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {
                                "id": "p1",
                                "tool": "lookup_order",
                                "args": {"order_id": "ord_4471"},
                            }
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {
                                    "summary": f"Refund reviewed for {email}.",
                                    "actions_taken": ["lookup_order(ord_4471)"],
                                },
                            }
                        ]
                    },
                ]
            }
        )
    )
    return path


async def _run_featured_refund(trace_dir: Path) -> tuple[str, Path]:
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    service = RequestService(
        ScriptedModelClient(SCRIPTED / "featured_refund.json"),
        commerce,
        state,
        Settings(trace_dir=str(trace_dir)),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    outcome = await service.handle(REQUEST_ID, "cus_1042", GOAL)
    assert outcome.run is not None
    return outcome.run.run_id, trace_dir / f"{outcome.run.run_id}.jsonl"


async def test_featured_run_emits_all_event_types_with_valid_schema(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "traces"
    run_id, trace_path = await _run_featured_refund(trace_dir)
    assert trace_path.exists()
    events = load_trace(trace_path)
    names = {event["event"] for event in events}
    assert names == set(EVENT_REQUIRED_FIELDS) - {"guardrail_decided", "dlp_redacted"}
    for event in events:
        assert event["run_id"] == run_id
        assert validate_event(event) == []
    stops = [event for event in events if event["event"] == "stop"]
    assert len(stops) == 1
    assert stops[0]["reason"] == "completed"
    assert stops[0]["steps"] == 4
    assert stops[0]["cost_usd"] == 0.0
    approvals = [event for event in events if event["event"] == "approval_decided"]
    assert len(approvals) == 1
    assert approvals[0]["decision"] == "approved"
    assert approvals[0]["approver_id"] == "appr_001"
    tool_events = [event for event in events if event["event"] == "tool_executed"]
    assert any(event["tool"] == "issue_refund" and event["ok"] for event in tool_events)
    assert all(event["result_summary"] for event in tool_events)


async def test_schema_validates_every_event_across_all_scripted_scenarios(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "traces"
    scenarios = [
        "featured_read_only.json",
        "read_investigation.json",
        "featured_refund.json",
        "timeout_retry.json",
        "already_refunded.json",
        "injection_in_mcp_shipping.json",
    ]
    all_events: list[dict[str, Any]] = []
    for scenario_name in scenarios:
        state = InMemoryStateStore()
        commerce = FakeCommerce()
        if scenario_name == "timeout_retry.json":
            commerce.timeout_once = True
        settings = Settings(
            trace_dir=str(trace_dir),
            ledger_pending_ttl_seconds=0 if scenario_name == "timeout_retry.json" else 30,
        )
        mcp = StdioMCPClient(env={"RAS_MCP_INJECTION": "1"})
        if scenario_name == "injection_in_mcp_shipping.json":
            await mcp.start()
        try:
            service = RequestService(
                ScriptedModelClient(SCRIPTED / scenario_name),
                commerce,
                state,
                settings,
                state=state,
                approval_source=FixedApprovalSource("approved", "appr_001"),
                mcp_client=mcp if scenario_name == "injection_in_mcp_shipping.json" else None,
            )
            outcome = await service.handle(REQUEST_ID, "cus_1042", GOAL)
        finally:
            if scenario_name == "injection_in_mcp_shipping.json":
                await mcp.shutdown()
        assert outcome.stop_reason is not None
        assert outcome.run is not None
        trace_path = trace_dir / f"{outcome.run.run_id}.jsonl"
        assert trace_path.exists()
        events = load_trace(trace_path)
        assert events
        all_events.extend(events)
    names = {event["event"] for event in all_events}
    assert names == set(EVENT_REQUIRED_FIELDS) - {"guardrail_decided", "dlp_redacted"}
    assert len(all_events) > 0
    for event in all_events:
        assert validate_event(event) == []
    for event in all_events:
        if event["event"] == "tool_executed":
            assert "sk-" not in event["result_summary"]


async def test_killed_run_leaves_completed_turn_events_flushed(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    state = InMemoryStateStore()
    commerce = FakeCommerce()
    loop = AgentLoop(
        CrashOnSecondModelCall(SCRIPTED / "featured_refund.json"),
        commerce,
        state,
        Settings(trace_dir=str(trace_dir)),
        state=state,
        approval_source=FixedApprovalSource("approved", "appr_001"),
    )
    with pytest.raises(Crash):
        await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    record = state.get_run_by_request(REQUEST_ID)
    assert record is not None
    assert record.status == "running"
    trace_path = trace_dir / f"{record.run_id}.jsonl"
    events = load_trace(trace_path)
    assert events
    for event in events:
        assert validate_event(event) == []
    names = [event["event"] for event in events]
    assert "run_started" in names
    assert "route_decided" in names
    assert any(event["event"] == "tool_executed" and event["step"] == 1 for event in events)
    assert not any(event["event"] == "stop" for event in events)


async def test_trace_cli_prints_jsonl(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    run_id, trace_path = await _run_featured_refund(trace_dir)
    env_before = os.environ.get("RAS_TRACE_DIR")
    os.environ["RAS_TRACE_DIR"] = str(trace_dir)
    try:
        result = CliRunner().invoke(cli_module.app, ["trace", run_id])
    finally:
        if env_before is None:
            os.environ.pop("RAS_TRACE_DIR", None)
        else:
            os.environ["RAS_TRACE_DIR"] = env_before
    assert result.exit_code == 0
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == len(load_trace(trace_path))
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["event"] == "run_started"
    assert parsed[-1]["event"] == "stop"


async def test_viewer_renders_featured_trace_self_contained(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    _, trace_path = await _run_featured_refund(trace_dir)
    events = load_trace(trace_path)
    output = tmp_path / "trace.html"
    written = write_viewer(trace_path, output)
    assert written == output
    html_text = output.read_text()
    assert html_text == render_viewer(events)
    assert "branch=agent" in html_text
    assert "task_type=refund_dispute" in html_text
    assert "rule_id=refund_dispute" in html_text
    assert "Step 1" in html_text
    assert "Step 4" in html_text
    assert "REQUIRE_APPROVAL" in html_text
    assert "ALLOW" in html_text
    assert "issue_refund" in html_text
    assert "refund ref_pay_4471_b" in html_text
    assert "Stop:" in html_text
    assert "completed" in html_text
    assert "recent_turns" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<link" not in html_text.lower()
    assert "<script src" not in html_text.lower()


async def test_just_trace_view_writes_trace_html(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    run_id, _ = await _run_featured_refund(trace_dir)
    env = dict(os.environ)
    env["RAS_TRACE_DIR"] = str(trace_dir)
    result = subprocess.run(
        [
            "just",
            "--justfile",
            str(ROOT / "justfile"),
            "--working-directory",
            str(tmp_path),
            "trace-view",
            run_id,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    html_path = tmp_path / "trace.html"
    assert html_path.exists()
    assert "Run " in html_path.read_text()


async def test_secret_result_summary_is_redacted(tmp_path: Path) -> None:
    summary = sanitize_result_summary(
        "upstream failed with Bearer sk-secret1234567890 api_key=abc123"
    )
    assert "sk-secret1234567890" not in summary
    assert "abc123" not in summary
    assert "[redacted]" in summary
    assert len(sanitize_result_summary("x" * 500)) == 200

    trace_dir = tmp_path / "traces"
    state = InMemoryStateStore()
    scenario = tmp_path / "shipping_error.json"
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
                                "args": {"summary": "done", "actions_taken": []},
                            }
                        ]
                    },
                ]
            }
        )
    )
    loop = AgentLoop(
        ScriptedModelClient(scenario),
        FakeCommerce(),
        state,
        Settings(trace_dir=str(trace_dir)),
        state=state,
        mcp_client=SecretFailingMCP(),
    )
    result = await loop.run(REQUEST_ID, "cus_1042", GOAL, task_type=TaskType.refund_dispute)
    trace_path = trace_dir / f"{result.run_id}.jsonl"
    raw = trace_path.read_text()
    assert "sk-secret1234567890" not in raw
    events = load_trace(trace_path)
    for event in events:
        assert validate_event(event) == []
    tool_event = next(event for event in events if event["event"] == "tool_executed")
    assert "[redacted]" in tool_event["result_summary"]


def test_trace_writer_appends_and_flushes(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path, "run_x")
    writer.emit(
        "run_started", request_id="req_1", actor_id="a", goal="g", mode="scripted", route={}
    )
    path = tmp_path / "run_x.jsonl"
    assert path.exists()
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "run_started"
    writer.emit(
        "stop",
        reason="completed",
        detail=None,
        steps=0,
        tokens_in=0,
        tokens_out=0,
        cache_read_tokens=0,
        cost_usd=0.0,
    )
    writer.close()
    assert len(path.read_text().splitlines()) == 2


async def test_run_emits_scoped_credentials_and_context_built_payload(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "traces"
    _, trace_path = await _run_featured_refund(trace_dir)
    events = load_trace(trace_path)
    started = next(event for event in events if event["event"] == "run_started")
    assert started["scoped_credentials"] == [
        "orders:read",
        "payments:read",
        "refunds:write",
    ]
    assert "memory:write" not in started["scoped_credentials"]
    credentials = {
        event["tool"]: event.get("credential")
        for event in events
        if event["event"] == "tool_executed"
    }
    assert credentials["lookup_order"] == "orders:read"
    assert credentials["list_payments"] == "payments:read"
    assert credentials["issue_refund"] == "refunds:write"
    context_events = [event for event in events if event["event"] == "context_built"]
    assert [event["step"] for event in context_events] == [1, 2, 3, 4]
    assert all(isinstance(event["recent_turns"], list) for event in context_events)
    assert len(context_events[-1]["recent_turns"]) == 3


async def test_concurrent_runs_keep_traces_and_log_ids_isolated(
    tmp_path: Path, caplog: Any
) -> None:
    goals = {
        "req_concurrent_a": "I was charged twice for order 4471, please refund one of them",
        "req_concurrent_b": "Duplicate charge on order 4471, please refund it",
    }
    clients = {
        goals["req_concurrent_a"]: ScriptedModelClient(
            _sensitive_scenario(tmp_path, "a.json", "alice@example.com")
        ),
        goals["req_concurrent_b"]: ScriptedModelClient(
            _sensitive_scenario(tmp_path, "b.json", "bob@example.com")
        ),
    }
    trace_dir = tmp_path / "traces"
    state = InMemoryStateStore()
    caplog.set_level(logging.INFO, logger="ras_runtime")
    service = RequestService(
        YieldingModelClient(clients),
        FakeCommerce(),
        state,
        Settings(trace_dir=str(trace_dir)),
        state=state,
        dlp_policy=DLPPolicy(),
    )
    outcomes = await asyncio.gather(
        *(service.handle(request_id, "cus_1042", goal) for request_id, goal in goals.items())
    )
    by_request = {outcome.request_id: outcome for outcome in outcomes}
    run_ids: dict[str, str] = {}
    for request_id in goals:
        outcome = by_request[request_id]
        assert outcome.run is not None
        run_id = outcome.run.run_id
        run_ids[request_id] = run_id
        events = load_trace(trace_dir / f"{run_id}.jsonl")
        assert all(event["run_id"] == run_id for event in events)
        names = [event["event"] for event in events]
        assert names[0] == "run_started"
        assert names[-1] == "stop"
        assert names.count("model_proposed") == 2
        assert [event["step"] for event in events if event["event"] == "context_built"] == [1, 2]
    trace_dlp_records = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dlp_redacted"
        and record.fields.get("stage") == "trace"
    ]
    logged_pairs = {
        (record.fields["request_id"], record.fields["run_id"]) for record in trace_dlp_records
    }
    expected_pairs = {(request_id, run_ids[request_id]) for request_id in goals}
    assert logged_pairs == expected_pairs
