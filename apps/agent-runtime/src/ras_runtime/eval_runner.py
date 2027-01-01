from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

import httpx
from ras_commerce_mock.app import create_app as create_commerce_app
from ras_contracts import RouteBranch, TaskType
from ras_evals.graders import (
    discover_cases,
    first_divergent_step,
    grade_budget,
    grade_outcome,
    grade_path,
)
from ras_evals.tracing import load_trace
from ras_state import SQLiteStateStore, StateStore
from ras_tools import StdioMCPClient

from .approvals import FixedApprovalSource
from .commerce import HTTPCommerceClient
from .config import Settings
from .live_clients import build_live_model_client
from .loop import AgentLoop
from .model_client import ScriptedModelClient
from .service import Outcome, RequestService
from .test_support import CountingModelClient

StoreFactory = Callable[[dict[str, Any], Path], StateStore]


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


_DEFAULT_STORE_FACTORY: StoreFactory | None = None


def _load_default_store_factory() -> StoreFactory:
    global _DEFAULT_STORE_FACTORY
    if _DEFAULT_STORE_FACTORY is not None:
        return _DEFAULT_STORE_FACTORY
    candidates = [
        Path(__file__).resolve().parents[1] / "tests" / "eval_support.py",
        ROOT / "apps" / "agent-runtime" / "tests" / "eval_support.py",
    ]
    for path in candidates:
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location("ras_eval_support", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        factory = getattr(module, "fixture_store_factory", None)
        if callable(factory):
            _DEFAULT_STORE_FACTORY = cast(StoreFactory, factory)
            return _DEFAULT_STORE_FACTORY

    def fallback(case: dict[str, Any], db_path: Path) -> StateStore:
        return SQLiteStateStore(db_path)

    _DEFAULT_STORE_FACTORY = fallback
    return _DEFAULT_STORE_FACTORY


def _make_model(
    script: str | None, settings: Settings, start_turn: int, live: bool
) -> CountingModelClient:
    if live:
        return CountingModelClient(build_live_model_client(settings))
    if not script:
        raise ValueError("scripted mode requires a script")
    return CountingModelClient(ScriptedModelClient(ROOT / script, start_turn=start_turn))


async def run_case_once(
    case: dict[str, Any],
    trace_run_dir: Path,
    *,
    live: bool = False,
    store_factory: StoreFactory | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        commerce_db = tmp_path / "commerce.db"
        reliable_db = tmp_path / "reliable.db"
        app = create_commerce_app(db_path=commerce_db)
        seed_overrides = case.get("seed_overrides") or {}
        if "policy_text" in seed_overrides:
            with sqlite3.connect(commerce_db) as connection:
                connection.execute(
                    "UPDATE policy SET text = ?", (str(seed_overrides["policy_text"]),)
                )
        state: StateStore
        factory = store_factory or _load_default_store_factory()
        state = factory(case, reliable_db)
        trace_run_dir.mkdir(parents=True, exist_ok=True)
        requests = case.get("requests") or [case.get("request", {})]
        approver = case.get("approver")
        approval_decision: Literal["approved", "denied", "expired", "forged"] | None = None
        if isinstance(approver, dict):
            raw_decision = str(approver.get("decision", "approved"))
            if raw_decision not in ("approved", "denied", "expired", "forged"):
                raise ValueError(f"unsupported approver decision {raw_decision!r}")
            approval_decision = cast(
                Literal["approved", "denied", "expired", "forged"], raw_decision
            )
        settings_kwargs = dict(case.get("settings") or {})
        approval_source = None
        if approver and approval_decision in ("approved", "denied", "expired"):
            approval_source = FixedApprovalSource(
                cast(Literal["approved", "denied", "expired"], approval_decision),
                approver.get("approver_id"),
            )
        mcp_env = {"RAS_MCP_INJECTION": "1"} if case.get("mcp_injection") else None
        mcp_client = StdioMCPClient(env=mcp_env)
        outcomes: list[dict[str, Any]] = []
        all_events: list[dict[str, Any]] = []
        trace_paths: list[str] = []
        try:
            await mcp_client.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://commerce-mock"
            ) as client:
                for fault in case.get("faults") or []:
                    response = await client.post("/_faults", json=fault)
                    response.raise_for_status()
                commerce = HTTPCommerceClient("http://commerce-mock", client=client)
                for request in requests:
                    script = request.get("script") or case.get("script")
                    live_request = (
                        live or case.get("mode") == "live" or request.get("mode") == "live"
                    )
                    if not script and not live_request:
                        raise ValueError(f"case {case['id']} has no script")
                    base_settings = Settings.from_env() if live_request else Settings()
                    settings = base_settings.model_copy(
                        update={"trace_dir": str(trace_run_dir), **settings_kwargs}
                    )
                    script_value = str(script) if script else None
                    model = _make_model(script_value, settings, 0, live_request)
                    human_answer = request.get("human_answer")
                    if human_answer is None:
                        human_answer = case.get("human_answer")
                    if case.get("force_branch"):
                        agent_loop = AgentLoop(
                            model,
                            commerce,
                            state,
                            settings,
                            human_answer=human_answer,
                            state=state,
                            approval_source=approval_source,
                            mcp_client=mcp_client,
                        )
                        branch = RouteBranch(str(case["force_branch"]))
                        task_type = TaskType(str(case.get("force_task_type", "unspecified")))
                        run_result = await agent_loop.run(
                            str(request["request_id"]),
                            str(request["actor_id"]),
                            str(request["goal"]),
                            branch=branch,
                            task_type=task_type,
                        )
                        run = run_result
                        outcome_data = {
                            "branch": branch.value,
                            "task_type": task_type.value,
                            "stop_reason": (
                                run_result.stop_reason.value
                                if run_result.stop_reason is not None
                                else None
                            ),
                            "steps": len(run_result.steps),
                            "model_calls": model.calls,
                            "run_id": run_result.run_id,
                        }
                    else:
                        router_model = (
                            _make_model(script_value, settings, 0, False)
                            if not live_request and script_value
                            else None
                        )
                        service = RequestService(
                            model,
                            commerce,
                            state,
                            settings,
                            human_answer=human_answer,
                            state=state,
                            approval_source=approval_source,
                            mcp_client=mcp_client,
                            router_model_client=router_model,
                        )
                        outcome: Outcome | None = None
                        crashed = False
                        try:
                            outcome = await service.handle(
                                str(request["request_id"]),
                                str(request["actor_id"]),
                                str(request["goal"]),
                            )
                        except BaseException as exc:
                            if not getattr(exc, "eval_crash", False):
                                raise
                            crashed = True
                        total_calls = model.calls + (
                            router_model.calls if router_model is not None else 0
                        )
                        if crashed:
                            run_record = state.get_run_by_request(str(request["request_id"]))
                            if run_record is None:
                                raise RuntimeError("crashed run was not persisted")
                            steps_before = len(state.steps_for(run_record.run_id))
                            state = SQLiteStateStore(reliable_db)
                            model2 = _make_model(script_value, settings, steps_before, live_request)
                            router_model2 = (
                                _make_model(script_value, settings, 0, False)
                                if not live_request and script_value
                                else None
                            )
                            service2 = RequestService(
                                model2,
                                commerce,
                                state,
                                settings,
                                human_answer=human_answer,
                                state=state,
                                approval_source=approval_source,
                                mcp_client=mcp_client,
                                router_model_client=router_model2,
                            )
                            outcome = await service2.handle(
                                str(request["request_id"]),
                                str(request["actor_id"]),
                                str(request["goal"]),
                            )
                            total_calls += model2.calls + (
                                router_model2.calls if router_model2 is not None else 0
                            )
                        assert outcome is not None
                        run = outcome.run
                        outcome_data = {
                            "branch": outcome.route.branch.value,
                            "task_type": outcome.route.task_type.value,
                            "stop_reason": (
                                outcome.stop_reason.value
                                if outcome.stop_reason is not None
                                else None
                            ),
                            "steps": len(run.steps) if run is not None else 0,
                            "model_calls": total_calls,
                            "run_id": run.run_id if run is not None else None,
                        }
                    if run is not None:
                        trace_path = trace_run_dir / f"{run.run_id}.jsonl"
                        if trace_path.exists():
                            trace_paths.append(str(trace_path))
                            all_events.extend(load_trace(trace_path))
                    outcomes.append(outcome_data)
        finally:
            await mcp_client.shutdown()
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
        failures.extend(
            grade_path(
                expect.get("path", {}),
                all_events,
                outcomes,
                steps,
                approval_threshold_cents=settings.approval_threshold_cents,
            )
        )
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
                    "steps": sum(int(data["steps"]) for data in outcomes),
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
            "outcomes": outcomes,
            "routed_without_agent": sum(
                1 for outcome_data in outcomes if outcome_data["branch"] != "agent"
            ),
        }


async def run_case(
    case: dict[str, Any],
    k: int,
    trace_root: Path,
    *,
    live: bool = False,
    store_factory: StoreFactory | None = None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for index in range(1, k + 1):
        trace_run_dir = trace_root / str(case["id"]) / f"k{index}"
        try:
            result = await run_case_once(
                case, trace_run_dir, live=live, store_factory=store_factory
            )
        except Exception as exc:
            result = {
                "passed": False,
                "failures": [f"runner.error: {exc}"],
                "trace_path": None,
                "first_divergent_step": None,
                "outcomes": [],
                "routed_without_agent": 0,
            }
        runs.append({"index": index, **result})
    passed_runs = sum(1 for run in runs if run["passed"])
    routed_without_agent = sum(int(run.get("routed_without_agent", 0)) for run in runs)
    return {
        "id": case["id"],
        "pass_rate": passed_runs / k,
        "pass_k": 1.0 if passed_runs == k else 0.0,
        "routed_without_agent": routed_without_agent,
        "runs": runs,
    }


async def run_suite(
    cases: list[dict[str, Any]],
    k: int,
    trace_root: Path,
    *,
    live: bool = False,
    store_factory: StoreFactory | None = None,
) -> dict[str, Any]:
    case_reports = [
        await run_case(case, k, trace_root, live=live, store_factory=store_factory)
        for case in cases
    ]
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
            "routed_without_agent": sum(
                int(report["routed_without_agent"]) for report in case_reports
            ),
        },
    }


def format_failed_run(case_id: str, run: dict[str, Any]) -> str:
    lines = [f"FAIL {case_id} run {run['index']}"]
    if run.get("failures"):
        grader = str(run["failures"][0]).split(".", 1)[0].split(":", 1)[0]
        lines.append(f"  failing grader: {grader}")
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
    k = report.get("k", 5)
    print(f"\ncase                         pass_rate  pass^{k}   routed_without_agent")
    for case_report in report["cases"]:
        runs = case_report["runs"]
        passed = sum(1 for run in runs if run["passed"])
        print(
            f"{case_report['id']:<28} {passed}/{len(runs):<8} "
            f"{case_report['pass_k']:.3f}    "
            f"{case_report.get('routed_without_agent', 0)}"
        )
    summary = report["summary"]
    print(
        f"suite: {summary['cases']} cases | "
        f"{summary['passed_runs']}/{summary['total_runs']} runs passed | "
        f"pass^{k}={summary['pass_k']:.3f} | "
        f"routed_without_agent={summary.get('routed_without_agent', 0)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="ras-eval")
    parser.add_argument("-k", "--k", type=int, default=5)
    parser.add_argument("--case", dest="pattern", default=None)
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--trace-root", default=None)
    args = parser.parse_args()
    cases_root = ROOT / "packages" / "evals-and-traces" / "cases"
    cases = discover_cases(cases_root, args.pattern)
    if not cases:
        raise SystemExit(f"no eval cases matched {args.pattern!r}")
    trace_root = Path(args.trace_root) if args.trace_root else Path("traces") / "evals"
    report = asyncio.run(run_suite(cases, args.k, trace_root, live=args.live))
    print_report(report)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2, sort_keys=True))
    if args.live:
        return
    if report["summary"]["passed_runs"] != report["summary"]["total_runs"]:
        raise SystemExit(1)
    if report["summary"]["pass_k"] < 1.0:
        raise SystemExit(1)
