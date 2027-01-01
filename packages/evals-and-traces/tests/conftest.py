from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def approval_threshold_cents() -> int:
    return 2500


@pytest.fixture
def approved_write_events() -> list[dict[str, Any]]:
    return [
        {
            "event": "model_proposed",
            "step": 1,
            "proposals": [
                {
                    "id": "p1",
                    "tool": "issue_refund",
                    "args": {
                        "payment_id": "pay_4471_b",
                        "amount_cents": 4000,
                        "reason": "duplicate charge",
                    },
                }
            ],
        },
        {
            "event": "approval_requested",
            "approval_id": "appr_1",
            "action_hash": "h",
            "display": "Refund $40.00",
            "expires_at": "2027-01-01T00:00:00+00:00",
        },
        {
            "event": "approval_decided",
            "approval_id": "appr_1",
            "decision": "approved",
            "approver_id": "appr_001",
        },
        {
            "event": "gate_decided",
            "step": 1,
            "proposal_id": "p1",
            "decision": "allow",
            "check": "limits",
            "reason": "Allowed by policy.",
        },
        {
            "event": "tool_executed",
            "step": 1,
            "proposal_id": "p1",
            "tool": "issue_refund",
            "ok": True,
        },
        {
            "event": "tool_executed",
            "step": 2,
            "proposal_id": "p2",
            "tool": "lookup_order",
            "ok": True,
        },
    ]


@pytest.fixture
def featured_trace_events() -> list[dict[str, Any]]:
    return [
        {
            "ts": "2027-01-01T00:00:00+00:00",
            "run_id": "run_fixture",
            "event": "run_started",
            "request_id": "req_1",
            "actor_id": "cus_1042",
            "goal": "refund duplicate charge",
            "mode": "scripted",
            "route": {"branch": "agent", "task_type": "refund_dispute"},
            "scoped_credentials": ["orders:read", "payments:read", "refunds:write"],
        },
        {
            "ts": "2027-01-01T00:00:01+00:00",
            "run_id": "run_fixture",
            "event": "route_decided",
            "branch": "agent",
            "task_type": "refund_dispute",
            "method": "rule",
            "rule_id": "refund_dispute",
            "confidence": 1.0,
            "latency_ms": 0.5,
        },
        {
            "ts": "2027-01-01T00:00:02+00:00",
            "run_id": "run_fixture",
            "event": "step_started",
            "step": 1,
            "ctx_hash": "ctx",
            "prefix_hash": "prefix",
            "context_tokens": 100,
        },
        {
            "ts": "2027-01-01T00:00:03+00:00",
            "run_id": "run_fixture",
            "event": "context_built",
            "step": 1,
            "recent_turns": [
                {
                    "step": 1,
                    "proposals": [{"id": "actual_recent_payload_marker"}],
                    "tool_results": [],
                }
            ],
        },
        {
            "ts": "2027-01-01T00:00:04+00:00",
            "run_id": "run_fixture",
            "event": "model_proposed",
            "step": 1,
            "model": "scripted",
            "proposals": [{"id": "p1", "tool": "lookup_order", "args": {"order_id": "ord_4471"}}],
            "text": None,
            "usage": {"tokens_in": 10, "tokens_out": 5, "cost_usd": 0.0},
        },
        {
            "ts": "2027-01-01T00:00:05+00:00",
            "run_id": "run_fixture",
            "event": "gate_decided",
            "step": 1,
            "proposal_id": "p1",
            "decision": "allow",
            "check": "limits",
            "reason": "Allowed by policy.",
        },
        {
            "ts": "2027-01-01T00:00:06+00:00",
            "run_id": "run_fixture",
            "event": "tool_executed",
            "step": 1,
            "proposal_id": "p1",
            "tool": "lookup_order",
            "ok": True,
            "truncated": False,
            "duration_ms": 1.2,
            "result_summary": "order ord_4471 paid",
            "credential": "orders:read",
        },
        {
            "ts": "2027-01-01T00:00:07+00:00",
            "run_id": "run_fixture",
            "event": "stop",
            "reason": "completed",
            "detail": None,
            "steps": 1,
            "tokens_in": 10,
            "tokens_out": 5,
            "cache_read_tokens": 0,
            "cost_usd": 0.0,
        },
    ]
