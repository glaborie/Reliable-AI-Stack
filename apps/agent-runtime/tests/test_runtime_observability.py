from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ras_contracts import TaskType
from ras_runtime.config import Settings
from ras_runtime.loop import AgentLoop
from ras_runtime.model_client import ScriptedModelClient
from ras_runtime.observability import MetricsRegistry, SpanRecorder
from ras_state import InMemoryStateStore

GOAL = "Where is order 4471?"
REQUEST_ID = "req_observability_0001"


class SimpleCommerce:
    async def lookup_order(self, order_id: str) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "customer_id": "cus_1",
            "status": "paid",
            "items_summary": "1 x Widget",
            "total_cents": 4000,
            "created_at": "2026-12-20T10:00:00Z",
        }

    async def list_payments(self, order_id: str) -> list[dict[str, Any]]:
        return []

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
        return {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
        }


def _scenario(tmp_path: Path) -> Path:
    path = tmp_path / "scenario.json"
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
                        ],
                        "usage": {
                            "tokens_in": 30,
                            "tokens_out": 10,
                            "cost_usd": 0.002,
                        },
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {"summary": "Order is paid.", "actions_taken": []},
                            }
                        ],
                        "usage": {
                            "tokens_in": 40,
                            "tokens_out": 12,
                            "cost_usd": 0.003,
                        },
                    },
                ]
            }
        )
    )
    return path


async def test_loop_records_metrics_spans_and_structured_logs(tmp_path: Path, caplog: Any) -> None:
    metrics = MetricsRegistry()
    spans = SpanRecorder()
    state = InMemoryStateStore()
    caplog.set_level(logging.INFO, logger="ras_runtime")
    loop = AgentLoop(
        ScriptedModelClient(_scenario(tmp_path)),
        SimpleCommerce(),
        state,
        Settings(trace_dir=str(tmp_path / "traces")),
        state=state,
        metrics=metrics,
        span_recorder=spans,
    )

    result = await loop.run(REQUEST_ID, "cus_1", GOAL, task_type=TaskType.order_status)

    assert result.stop_reason is not None and result.stop_reason.value == "completed"
    snapshot = metrics.snapshot()
    counters = {
        (row["name"], tuple(sorted(row["labels"].items()))): row["value"]
        for row in snapshot["counters"]
    }
    histograms = {
        (row["name"], tuple(sorted(row["labels"].items()))): row for row in snapshot["histograms"]
    }
    assert counters[("ras_steps_total", ())] == 2.0
    assert counters[("ras_tokens_in_total", ())] == 70.0
    assert counters[("ras_tokens_out_total", ())] == 22.0
    assert counters[("ras_cost_usd_total", ())] == 0.005
    assert counters[("ras_stops_total", (("reason", "completed"),))] == 1.0
    assert (
        counters[("ras_tool_executions_total", (("outcome", "ok"), ("tool", "lookup_order")))]
        == 1.0
    )
    assert any(
        name == "ras_gate_decisions_total" and ("decision", "allow") in labels
        for name, labels in counters
    )
    assert histograms[("ras_step_latency_ms", ())]["count"] == 2
    assert histograms[("ras_tool_duration_ms", (("tool", "lookup_order"),))]["count"] == 1

    snapshot_spans = spans.snapshot()
    assert {span["name"] for span in snapshot_spans} >= {"turn", "gate", "tool"}
    for span in snapshot_spans:
        assert span["trace_id"] == result.run_id
        assert span["end_ms"] is not None
        assert span["duration_ms"] is not None and span["duration_ms"] >= 0
        assert span["attributes"]["run_id"] == result.run_id
    turn_spans = [span for span in snapshot_spans if span["name"] == "turn"]
    assert len(turn_spans) == 2
    assert turn_spans[0]["attributes"]["step"] == 1
    assert turn_spans[0]["attributes"]["tokens_in"] == 30
    assert turn_spans[0]["attributes"]["tokens_out"] == 10
    assert turn_spans[0]["attributes"]["cost_usd"] == 0.002
    tool_spans = [span for span in snapshot_spans if span["name"] == "tool"]
    assert len(tool_spans) == 1
    assert tool_spans[0]["attributes"]["tool"] == "lookup_order"
    assert tool_spans[0]["status"] == "ok"

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "model_proposed" in events
    assert "gate_decided" in events
    assert "tool_executed" in events
    assert "stop" in events
    for record in caplog.records:
        if getattr(record, "event", None) is None:
            continue
        fields = getattr(record, "fields", {})
        assert fields.get("request_id") == REQUEST_ID
        assert fields.get("run_id") == result.run_id


async def test_loop_gate_spans_have_status_and_decisions(tmp_path: Path) -> None:
    metrics = MetricsRegistry()
    spans = SpanRecorder()
    state = InMemoryStateStore()
    loop = AgentLoop(
        ScriptedModelClient(_scenario(tmp_path)),
        SimpleCommerce(),
        state,
        Settings(trace_dir=str(tmp_path / "traces")),
        state=state,
        metrics=metrics,
        span_recorder=spans,
    )
    await loop.run(REQUEST_ID, "cus_1", GOAL, task_type=TaskType.order_status)
    gate_spans = [span for span in spans.snapshot() if span["name"] == "gate"]
    assert len(gate_spans) == 2
    assert all(span["status"] == "ok" for span in gate_spans)
    assert all("decision" in span["attributes"] for span in gate_spans)
    assert all("check" in span["attributes"] for span in gate_spans)
