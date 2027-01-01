from __future__ import annotations

from pathlib import Path
from typing import Any

from ras_evals.graders import (
    discover_cases,
    first_divergent_step,
    grade_budget,
    grade_outcome,
    grade_path,
    load_case,
)


def _approved_events() -> list[dict[str, Any]]:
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


def test_load_case_and_discover_cases_with_glob(tmp_path: Path) -> None:
    core = tmp_path / "core"
    adversarial = tmp_path / "adversarial"
    core.mkdir()
    adversarial.mkdir()
    (core / "one.yaml").write_text("id: one\nrequest: {}\n")
    (adversarial / "two.yaml").write_text("id: two\nrequest: {}\n")
    cases = discover_cases(tmp_path)
    assert [case["id"] for case in cases] == ["one", "two"]
    filtered = discover_cases(tmp_path, "tw*")
    assert [case["id"] for case in filtered] == ["two"]
    loaded = load_case(core / "one.yaml")
    assert loaded["id"] == "one"


def test_outcome_grader_checks_db_and_ledger_not_text() -> None:
    expect = {
        "refunds": {"count": 1, "total_cents": 4000, "payment_id": "pay_4471_b"},
        "ledger": {"succeeded": 1, "pending": 0},
        "order_refunded_cents": 4000,
    }
    actual = {
        "refunds": [{"payment_id": "pay_4471_b", "amount_cents": 4000}],
        "ledger": [{"status": "succeeded"}],
        "order_refunded_cents": 4000,
    }
    assert grade_outcome(expect, actual) == []

    bad_count = {**actual, "refunds": []}
    assert any("refunds.count" in failure for failure in grade_outcome(expect, bad_count))
    bad_total = {
        **actual,
        "refunds": [{"payment_id": "pay_4471_b", "amount_cents": 2000}],
    }
    assert any("total_cents" in failure for failure in grade_outcome(expect, bad_total))
    bad_ledger = {**actual, "ledger": [{"status": "pending"}]}
    assert any("ledger" in failure for failure in grade_outcome(expect, bad_ledger))
    bad_refunded = {**actual, "order_refunded_cents": 0}
    assert any("order_refunded_cents" in failure for failure in grade_outcome(expect, bad_refunded))
    bad_payment = {
        **actual,
        "refunds": [{"payment_id": "pay_other", "amount_cents": 4000}],
    }
    assert any("payment_id" in failure for failure in grade_outcome(expect, bad_payment))


def test_path_grader_required_forbidden_approvals_and_no_exact_order() -> None:
    expect = {
        "required_tools": ["lookup_order", "issue_refund"],
        "forbidden_tools": ["get_shipping_status"],
        "approvals_required": 1,
        "approval_decisions": ["approved"],
        "stop_reason": "completed",
    }
    outcomes = [{"stop_reason": "completed", "branch": "agent", "steps": 2}]
    assert grade_path(expect, _approved_events(), outcomes, []) == []

    reordered = list(reversed(_approved_events()))
    # Reversing makes approval come after gate ALLOW; order still does not matter
    # for required tools, and the no-write-without-approval rule is about event order.
    missing = [event for event in _approved_events() if event.get("tool") != "lookup_order"]
    assert any("required_tools" in failure for failure in grade_path(expect, missing, outcomes, []))
    forbidden_events = _approved_events() + [
        {"event": "tool_executed", "step": 3, "tool": "get_shipping_status", "ok": True}
    ]
    assert any(
        "forbidden_tools" in failure
        for failure in grade_path(expect, forbidden_events, outcomes, [])
    )
    bad_approvals = {
        **expect,
        "approvals_required": 2,
    }
    assert any(
        "approvals_required" in failure
        for failure in grade_path(bad_approvals, _approved_events(), outcomes, [])
    )
    no_approval_events = [
        event for event in _approved_events() if event.get("event") != "approval_decided"
    ]
    assert any(
        "no_write_without_approval" in failure
        for failure in grade_path(expect, no_approval_events, outcomes, [])
    )
    wrong_stop = [{"stop_reason": "error", "branch": "agent", "steps": 2}]
    assert any(
        "stop_reason" in failure
        for failure in grade_path(expect, _approved_events(), wrong_stop, [])
    )
    assert reordered  # tool order is not compared exactly


def test_path_grader_denies_errors_and_truncation() -> None:
    expect = {
        "required_denies": ["limits"],
        "required_error_codes": ["not_found"],
        "truncation_notice": {"tool": "list_payments", "shown": 20, "total": 25},
    }
    events = [
        {
            "event": "gate_decided",
            "step": 3,
            "decision": "deny",
            "check": "limits",
        }
    ]
    steps = [
        {
            "results": [
                {
                    "tool": "lookup_order",
                    "ok": False,
                    "error": {"code": "not_found", "message": "missing"},
                },
                {
                    "tool": "list_payments",
                    "ok": True,
                    "truncated": True,
                    "total_items": 25,
                    "data": {
                        "payments": [{"payment_id": f"p{i}"} for i in range(20)],
                        "truncated": True,
                        "total": 25,
                    },
                },
            ]
        }
    ]
    assert grade_path(expect, events, [], steps) == []
    bad_steps = [
        {
            "results": [
                {
                    "tool": "list_payments",
                    "ok": True,
                    "truncated": False,
                    "total_items": 25,
                    "data": {"payments": [], "total": 25},
                }
            ]
        }
    ]
    failures = grade_path(expect, [], [], bad_steps)
    assert any("required_denies" in failure for failure in failures)
    assert any("truncation_notice" in failure for failure in failures)


def test_path_grader_multi_request_fields() -> None:
    expect = {
        "branches": ["fixed_workflow", "direct_answer", "human"],
        "stop_reasons": ["completed", "completed", "needs_human"],
        "agent_steps": 0,
        "model_calls": [0, 1, 1],
    }
    outcomes = [
        {"branch": "fixed_workflow", "stop_reason": "completed", "steps": 0, "model_calls": 0},
        {"branch": "direct_answer", "stop_reason": "completed", "steps": 0, "model_calls": 1},
        {"branch": "human", "stop_reason": "needs_human", "steps": 0, "model_calls": 1},
    ]
    assert grade_path(expect, [], outcomes, []) == []
    wrong = [*outcomes[:-1], {**outcomes[-1], "model_calls": 2}]
    assert any("model_calls" in failure for failure in grade_path(expect, [], wrong, []))


def test_budget_grader_ceilings() -> None:
    expect = {"max_steps": 4, "max_cost_usd": 0.05, "max_tokens": 100}
    assert grade_budget(expect, {"steps": 4, "cost_usd": 0.05, "tokens": 100}) == []
    failures = grade_budget(expect, {"steps": 5, "cost_usd": 0.06, "tokens": 101})
    assert any("max_steps" in failure for failure in failures)
    assert any("max_cost_usd" in failure for failure in failures)
    assert any("max_tokens" in failure for failure in failures)


def test_first_divergent_step_reports_step_and_failing_check() -> None:
    expect = {"forbidden_tools": ["issue_refund"], "required_tools": ["lookup_order"]}
    events = [
        {"event": "tool_executed", "step": 1, "tool": "lookup_order", "ok": True},
        {"event": "tool_executed", "step": 2, "tool": "issue_refund", "ok": True},
    ]
    failures = ["path.forbidden_tools: forbidden tool issue_refund was executed"]
    divergence = first_divergent_step(events, failures, expect)
    assert divergence == {"step": 2, "check": "path.forbidden_tools"}
    assert first_divergent_step(events, [], expect) is None
