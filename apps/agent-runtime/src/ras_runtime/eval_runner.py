from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Literal

import httpx
from ras_commerce_mock.app import create_app as create_commerce_app
from ras_contracts import ModelRequest, ModelResponse
from ras_evals.graders import (
    discover_cases,
    first_divergent_step,
    grade_budget,
    grade_outcome,
    grade_path,
)
from ras_evals.tracing import load_trace
from ras_state import SQLiteStateStore

from .approvals import FixedApprovalSource
from .commerce import HTTPCommerceClient
from .config import Settings
from .model_client import ScriptedModelClient
from .service import RequestService


def _find_root() -> Path:
    candidates = [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (candidate / "seed").is_dir() and (
            candidate / "packages" / "evals-and-traces" / "cases"
        ).is_dir():
            return candidate
    return Path.cwd().resolve()


ROOT = _find_root()


class CountingModelClient:
    def __init__(self, inner: ScriptedModelClient) -> None:
        self._inner = inner
        self.calls = 0

    async def complete(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        return await self._inner.complete(req)


async def run_case_once(case: dict[str, Any], trace_run_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        commerce_db = tmp_path / "commerce.db"
        app = create_commerce_app(db_path=commerce_db)
        state = SQLiteStateStore(tmp_path / "reliable.db")
        trace_run_dir.mkdir(parents=True, exist_ok=True)
        requests = case.get("requests") or [case.get("request", {})]
        approver = case.get("approver")
        approval_source = None
        if approver:
            decision_label: Literal["approved", "denied"] = (
                "approved" if approver.get("decision", "approved") == "approved" else "denied"
            )
            approval_source = FixedApprovalSource(
                decision_label,
                approver.get("approver_id"),
            )
        outcomes: list[dict[str, Any]] = []
        all_events: list[dict[str, Any]] = []
        trace_paths: list[str] = []
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
        ) as client:
            for fault in case.get("faults") or []:
                response = await client.post("/_faults", json=fault)
                response.raise_for_status()
            commerce = HTTPCommerceClient("http://commerce-mock", client=client)
            for request in requests:
                script = request.get("script") or case.get("script")
                if not script:
                    raise ValueError(f"case {case['id']} has no script")
                model = CountingModelClient(ScriptedModelClient(ROOT / str(script)))
                settings = Settings(trace_dir=str(trace_run_dir))
                service = RequestService(
                    model,
                    commerce,
                    state,
                    settings,
                    state=state,
                    approval_source=approval_source,
                )
                outcome = await service.handle(
                    str(request["request_id"]),
                    str(request["actor_id"]),
                    str(request["goal"]),
                )
                run = outcome.run
                if run is not None:
                    trace_path = trace_run_dir / f"{run.run_id}.jsonl"
                    if trace_path.exists():
                        trace_paths.append(str(trace_path))
                        all_events.extend(load_trace(trace_path))
                outcomes.append(
                    {
                        "branch": outcome.route.branch.value,
                        "task_type": outcome.route.task_type.value,
                        "stop_reason": (
                            outcome.stop_reason.value if outcome.stop_reason is not None else None
                        ),
                        "steps": len(run.steps) if run is not None else 0,
                        "model_calls": model.calls,
                        "run_id": run.run_id if run is not None else None,
                    }
                )
        with sqlite3.connect(commerce_db) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT r.refund_id, r.payment_id, r.amount_cents, r.status, p.order_id "
                "FROM refunds r JOIN payments p ON p.payment_id = r.payment_id "
                "ORDER BY r.refund_id"
            ).fetchall()
            refunds = [dict(row) for row in rows]
            order_refunded_cents = sum(int(refund.get("amount_cents", 0)) for refund in refunds)
        ledger = [
            {
                "status": record.status,
                "target_id": record.target_id,
                "amount_cents": record.amount_cents,
            }
            for record in state.ledger_entries()
        ]
        steps: list[dict[str, Any]] = []
        for outcome_data in outcomes:
            run_id = outcome_data.get("run_id")
            if run_id:
                for step in state.steps_for(str(run_id)):
                    steps.append(step.model_dump(mode="json"))
        actual_outcome = {
            "refunds": refunds,
            "ledger": ledger,
            "order_refunded_cents": order_refunded_cents,
        }
        expect = case.get("expect", {})
        failures: list[str] = []
        failures.extend(grade_outcome(expect.get("outcome", {}), actual_outcome))
        failures.extend(grade_path(expect.get("path", {}), all_events, outcomes, steps))
        tokens = sum(
            int(event.get("tokens_in", 0)) + int(event.get("tokens_out", 0))
            for event in all_events
            if event.get("event") == "stop"
        )
        cost_usd = sum(
            float(event.get("cost_usd", 0.0))
            for event in all_events
            if event.get("event") == "stop"
        )
        failures.extend(
            grade_budget(
                expect.get("budget", {}),
                {
                    "steps": sum(int(outcome_data["steps"]) for outcome_data in outcomes),
                    "cost_usd": cost_usd,
                    "tokens": tokens,
                },
            )
        )
        trace_path = trace_paths[0] if trace_paths else None
        divergence = (
            first_divergent_step(all_events, failures, expect.get("path", {})) if failures else None
        )
        if divergence is not None:
            divergence = {**divergence, "trace_path": trace_path}
        return {
            "passed": not failures,
            "failures": failures,
            "trace_path": trace_path,
            "first_divergent_step": divergence,
        }


async def run_case(case: dict[str, Any], k: int, trace_root: Path) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for index in range(1, k + 1):
        trace_run_dir = trace_root / str(case["id"]) / f"k{index}"
        try:
            result = await run_case_once(case, trace_run_dir)
        except Exception as exc:
            result = {
                "passed": False,
                "failures": [f"runner.error: {exc}"],
                "trace_path": None,
                "first_divergent_step": None,
            }
        runs.append({"index": index, **result})
    passed_runs = sum(1 for run in runs if run["passed"])
    return {
        "id": case["id"],
        "pass_rate": passed_runs / k,
        "pass_k": 1.0 if passed_runs == k else 0.0,
        "runs": runs,
    }


async def run_suite(cases: list[dict[str, Any]], k: int, trace_root: Path) -> dict[str, Any]:
    case_reports = [await run_case(case, k, trace_root) for case in cases]
    total_runs = len(case_reports) * k
    passed_runs = sum(1 for report in case_reports for run in report["runs"] if run["passed"])
    suite_pass_k = (
        sum(float(report["pass_k"]) for report in case_reports) / len(case_reports)
        if case_reports
        else 0.0
    )
    return {
        "k": k,
        "cases": case_reports,
        "summary": {
            "cases": len(case_reports),
            "total_runs": total_runs,
            "passed_runs": passed_runs,
            "pass_rate": passed_runs / total_runs if total_runs else 0.0,
            "pass_k": suite_pass_k,
        },
    }


def format_failed_run(case_id: str, run: dict[str, Any]) -> str:
    lines = [f"FAIL {case_id} run {run['index']}"]
    for failure in run["failures"]:
        lines.append(f"  - {failure}")
    divergence = run.get("first_divergent_step")
    if divergence:
        lines.append(
            f"  first divergent step: step {divergence['step']} "
            f"(check: {divergence['check']}) trace: {divergence.get('trace_path')}"
        )
    return "\n".join(lines)


def print_report(report: dict[str, Any]) -> None:
    for case_report in report["cases"]:
        for run in case_report["runs"]:
            if not run["passed"]:
                print(format_failed_run(str(case_report["id"]), run))
    print("\ncase                         pass_rate  pass^k")
    for case_report in report["cases"]:
        runs = case_report["runs"]
        passed = sum(1 for run in runs if run["passed"])
        print(f"{case_report['id']:<28} {passed}/{len(runs):<8} {case_report['pass_k']:.3f}")
    summary = report["summary"]
    print(
        f"suite: {summary['cases']} cases | "
        f"{summary['passed_runs']}/{summary['total_runs']} runs passed | "
        f"pass^k={summary['pass_k']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="ras-eval")
    parser.add_argument("-k", "--k", type=int, default=5)
    parser.add_argument("--case", dest="pattern", default=None)
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--trace-root", default=None)
    args = parser.parse_args()
    if args.live:
        raise SystemExit("live mode is not available in this build")
    cases_root = ROOT / "packages" / "evals-and-traces" / "cases"
    cases = discover_cases(cases_root, args.pattern)
    if not cases:
        raise SystemExit(f"no eval cases matched {args.pattern!r}")
    trace_root = Path(args.trace_root) if args.trace_root else Path("traces") / "evals"
    report = asyncio.run(run_suite(cases, args.k, trace_root))
    print_report(report)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2, sort_keys=True))
    if report["summary"]["passed_runs"] != report["summary"]["total_runs"]:
        raise SystemExit(1)
    if report["summary"]["pass_k"] < 1.0:
        raise SystemExit(1)
