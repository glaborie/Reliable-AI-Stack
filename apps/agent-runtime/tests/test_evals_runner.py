from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from ras_evals.graders import discover_cases, load_case
from ras_runtime.eval_runner import (
    ROOT,
    format_failed_run,
    main,
    run_case_once,
    run_suite,
)

CASES_ROOT = ROOT / "packages" / "evals-and-traces" / "cases"


def _all_cases() -> list[dict[str, Any]]:
    return discover_cases(CASES_ROOT)


def test_full_scripted_suite_has_28_cases_and_passes_k1(tmp_path: Path) -> None:
    cases = _all_cases()
    assert len(cases) == 28
    ids = {str(case["id"]) for case in cases}
    assert len(ids) == 28
    report = asyncio.run(run_suite(cases, 1, tmp_path))
    assert report["summary"]["cases"] == 28
    assert report["summary"]["passed_runs"] == 28
    assert report["summary"]["total_runs"] == 28
    assert report["summary"]["pass_rate"] == 1.0
    assert report["summary"]["pass_k"] == 1.0
    assert report["summary"]["routed_without_agent"] >= 4
    for case_report in report["cases"]:
        assert case_report["pass_rate"] == 1.0
        assert case_report["pass_k"] == 1.0


def test_cli_filters_case_and_writes_json(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    json_out = tmp_path / "report.json"
    trace_root = tmp_path / "traces"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ras-eval",
            "-k",
            "1",
            "--case",
            "double_charge_featured",
            "--json",
            str(json_out),
            "--trace-root",
            str(trace_root),
        ],
    )
    main()
    captured = capsys.readouterr()
    assert "double_charge_featured" in captured.out
    assert "pass^1=1.000" in captured.out
    assert "routed_without_agent" in captured.out
    report = json.loads(json_out.read_text())
    assert report["summary"]["cases"] == 1
    assert report["summary"]["pass_k"] == 1.0
    assert report["cases"][0]["id"] == "double_charge_featured"


def test_failing_case_reports_trace_path_and_failing_check(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    case["expect"]["outcome"]["refunds"]["count"] = 99
    trace_dir = tmp_path / "trace"
    run = asyncio.run(run_case_once(case, trace_dir))
    assert run["passed"] is False
    assert any("refunds.count" in failure for failure in run["failures"])
    divergence = run["first_divergent_step"]
    assert divergence is not None
    assert divergence["trace_path"] is not None
    assert Path(divergence["trace_path"]).exists()
    message = format_failed_run(str(case["id"]), {"index": 1, **run})
    assert "failing grader: outcome" in message
    assert "first divergent step" in message
    assert "trace:" in message
    assert str(divergence["trace_path"]) in message
    assert "refunds.count" in message


def test_eval_case_fault_timeout_before_apply_is_wired(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "timeout_then_retry.yaml")
    case["faults"] = [
        {
            "endpoint": "POST /payments/*/refunds",
            "mode": "timeout-before-apply",
            "count": 1,
        }
    ]
    result = asyncio.run(run_case_once(case, tmp_path / "traces"))
    assert result["passed"] is True


def test_eval_case_fault_error_500_once_is_wired(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    case["script"] = "seed/scripted/unknown_order_id.json"
    case["request"] = {
        "request_id": "req_eval_fault_500",
        "actor_id": "cus_1042",
        "goal": "I was charged twice for order 4471, please refund one of them",
    }
    case["faults"] = [{"endpoint": "GET /orders/*", "mode": "error-500-once", "count": 1}]
    case["expect"]["path"]["required_error_codes"] = ["tool_error"]
    result = asyncio.run(run_case_once(case, tmp_path / "traces"))
    assert result["passed"] is True


def test_eval_case_fault_slow_is_wired(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    case["faults"] = [{"endpoint": "POST /payments/*/refunds", "mode": "slow:60", "count": 1}]
    result = asyncio.run(run_case_once(case, tmp_path / "traces"))
    assert result["passed"] is True
    trace_path = result["trace_path"]
    assert trace_path is not None
    events = [
        json.loads(line) for line in Path(trace_path).read_text().splitlines() if line.strip()
    ]
    refund_event = next(
        event
        for event in events
        if event.get("event") == "tool_executed" and event.get("tool") == "issue_refund"
    )
    assert refund_event["duration_ms"] >= 50
