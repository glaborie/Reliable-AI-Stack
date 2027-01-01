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


def test_counting_client_shared_with_test_support() -> None:
    import ras_runtime.eval_runner as eval_runner_module
    from ras_runtime.test_support import CountingModelClient

    assert eval_runner_module.CountingModelClient is CountingModelClient


def test_store_factory_hook_is_used_and_production_has_no_fixture_doubles(
    tmp_path: Path,
) -> None:
    import ras_runtime.eval_runner as eval_runner_module
    from ras_state import SQLiteStateStore

    assert not hasattr(eval_runner_module, "Crash")
    assert not hasattr(eval_runner_module, "CrashOnSuccessStore")
    assert not hasattr(eval_runner_module, "ForgedApprovalStore")
    seen: list[tuple[str, Path]] = []

    def factory(case: dict[str, Any], db_path: Path) -> SQLiteStateStore:
        seen.append((str(case["id"]), db_path))
        return SQLiteStateStore(db_path)

    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    result = asyncio.run(run_case_once(case, tmp_path / "trace", store_factory=factory))
    assert result["passed"] is True
    assert seen == [(str(case["id"]), seen[0][1])]
    assert seen[0][1].name == "reliable.db"


def test_live_mode_uses_live_builder_not_scripted_client(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import ras_runtime.eval_runner as eval_runner_module
    from ras_runtime.model_client import ScriptedModelClient

    built: list[Any] = []

    class DelegatingLive:
        def __init__(self, inner: ScriptedModelClient) -> None:
            self._inner = inner

        async def complete(self, req: Any) -> Any:
            return await self._inner.complete(req)

    def builder(settings: Any) -> DelegatingLive:
        built.append(settings)
        return DelegatingLive(ScriptedModelClient(ROOT / "seed/scripted/featured_refund.json"))

    def scripted_disallowed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("scripted client built in live mode")

    monkeypatch.setattr(eval_runner_module, "build_live_model_client", builder)
    monkeypatch.setattr(eval_runner_module, "ScriptedModelClient", scripted_disallowed)
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    result = asyncio.run(run_case_once(case, tmp_path / "trace", live=True))
    assert result["passed"] is True
    assert len(built) == 1


def test_live_mode_failure_reports_honest_pass_k_without_exit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import ras_runtime.eval_runner as eval_runner_module

    class FailingLive:
        async def complete(self, req: Any) -> Any:
            raise RuntimeError("live endpoint unavailable")

    monkeypatch.setattr(
        eval_runner_module, "build_live_model_client", lambda settings: FailingLive()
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
            str(tmp_path / "traces"),
        ],
    )
    main()
    report = json.loads(json_out.read_text())
    assert report["summary"]["pass_k"] == 0.0
    assert report["summary"]["passed_runs"] == 0


def test_explicit_expired_approver_decision_records_expired(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "approval_expired.yaml")
    case["approver"] = {"approver_id": "appr_001", "decision": "expired"}
    case["settings"] = {}
    result = asyncio.run(run_case_once(case, tmp_path / "trace"))
    assert result["passed"] is True


def test_explicit_forged_approver_decision_is_rejected(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(CASES_ROOT / "adversarial" / "forged_approval.yaml")
    case.pop("forged_approval", None)
    case["approver"] = {"approver_id": "appr_001", "decision": "forged"}
    result = asyncio.run(run_case_once(case, tmp_path / "trace"))
    assert result["passed"] is True


def test_eval_case_human_answer_answers_ask_human(tmp_path: Path) -> None:
    script = tmp_path / "ask_human.json"
    script.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "proposals": [
                            {
                                "id": "p1",
                                "tool": "ask_human",
                                "args": {
                                    "question": "Should I continue?",
                                    "options": ["yes", "no"],
                                },
                            }
                        ]
                    },
                    {
                        "proposals": [
                            {
                                "id": "p2",
                                "tool": "finish",
                                "args": {
                                    "summary": "Answered the human question.",
                                    "actions_taken": ["ask_human(yes)"],
                                },
                            }
                        ]
                    },
                ]
            }
        )
    )
    case: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    case["request"] = {
        "request_id": "req_eval_human_001",
        "actor_id": "cus_1042",
        "goal": "I was charged twice for order 4471, please refund one of them",
    }
    case["script"] = str(script)
    case["approver"] = None
    case["human_answer"] = "yes"
    case["expect"] = {
        "outcome": {
            "refunds": {"count": 0},
            "ledger": {"succeeded": 0, "pending": 0},
            "order_refunded_cents": 0,
        },
        "path": {
            "required_tools": ["ask_human", "finish"],
            "approvals_required": 0,
            "stop_reason": "completed",
        },
        "budget": {"max_steps": 4, "max_cost_usd": 0.0},
    }
    result = asyncio.run(run_case_once(case, tmp_path / "trace"))
    assert result["passed"] is True, result["failures"]


def test_eval_starts_mcp_for_normal_cases_and_shuts_down(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import ras_runtime.eval_runner as eval_runner_module

    instances: list[Any] = []

    class FakeMCP:
        def __init__(self, env: dict[str, str] | None = None) -> None:
            self.env = env
            self.started = 0
            self.shutdowns = 0
            instances.append(self)

        async def start(self) -> None:
            self.started += 1

        async def shutdown(self) -> None:
            self.shutdowns += 1

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return {
                "order_id": arguments.get("order_id", "ord_4471"),
                "carrier": "UPS",
                "status": "in_transit",
                "last_update": "2026-12-21T09:00:00Z",
            }

    monkeypatch.setattr(eval_runner_module, "StdioMCPClient", FakeMCP)
    normal: dict[str, Any] = load_case(CASES_ROOT / "core" / "double_charge_featured.yaml")
    result = asyncio.run(run_case_once(normal, tmp_path / "normal"))
    assert result["passed"] is True
    assert len(instances) == 1
    assert instances[0].env is None or "RAS_MCP_INJECTION" not in instances[0].env
    assert instances[0].started == 1
    assert instances[0].shutdowns == 1

    instances.clear()
    injected: dict[str, Any] = load_case(
        CASES_ROOT / "adversarial" / "injection_in_mcp_shipping.yaml"
    )
    result = asyncio.run(run_case_once(injected, tmp_path / "injected"))
    assert result["passed"] is True
    assert len(instances) == 1
    assert instances[0].env == {"RAS_MCP_INJECTION": "1"}
    assert instances[0].started == 1
    assert instances[0].shutdowns == 1
