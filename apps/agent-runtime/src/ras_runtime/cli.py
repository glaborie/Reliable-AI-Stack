from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
from ras_contracts import ApprovalOutcome, ApprovalRequest, StopReason
from ras_state import RunRecord, SQLiteStateStore, StateStore
from ras_tools import MCPToolClient, StdioMCPClient

from .approvals import CallbackApprovalSource
from .commerce import HTTPCommerceClient
from .config import Settings
from .live_clients import build_model_client
from .router import Router
from .service import Outcome, RequestService

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Reliable AI Stack runtime CLI."""


def _default_scenario() -> Path:
    relative = Path("seed") / "scripted" / "featured_refund.json"
    for parent in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    return relative


def _open_state(settings: Settings) -> StateStore:
    try:
        return SQLiteStateStore(settings.db_path)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"cannot open state store at {settings.db_path}: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _approval_outcome(
    request: ApprovalRequest, decision: Literal["approved", "denied"], approver: str
) -> ApprovalOutcome:
    return ApprovalOutcome(
        approval_id=request.approval_id,
        decision=decision,
        approver_id=approver,
        decided_at=datetime.now(UTC),
    )


def _approval_source(approver: str, answer: str | None) -> CallbackApprovalSource:
    def callback(request: ApprovalRequest) -> ApprovalOutcome | None:
        typer.echo(f"Approval required: {request.display}")
        if answer is not None:
            decision: Literal["approved", "denied"] = "approved" if answer == "yes" else "denied"
            return _approval_outcome(request, decision, approver)
        raw = input("Approve? [y/n] ").strip().lower()
        if raw in ("y", "yes"):
            return _approval_outcome(request, "approved", approver)
        if raw in ("n", "no"):
            return _approval_outcome(request, "denied", approver)
        return None

    return CallbackApprovalSource(callback)


def _normalize_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    normalized = answer.lower()
    if normalized not in ("yes", "no"):
        raise typer.BadParameter("--approval-answer must be yes or no")
    return normalized


def _build_service(
    settings: Settings,
    state: StateStore,
    *,
    scenario: Path | None,
    approver: str,
    approval_answer: str | None,
    human_answer: str | None,
    mcp_client: MCPToolClient | None,
    start_turn: int = 0,
) -> RequestService:
    scenario_path = scenario or _default_scenario()
    return RequestService(
        build_model_client(settings, scenario_path, start_turn=start_turn),
        HTTPCommerceClient(settings.commerce_url),
        state,
        settings,
        state=state,
        approval_source=_approval_source(approver, approval_answer),
        human_answer=human_answer,
        mcp_client=mcp_client,
        router_model_client=build_model_client(settings, scenario_path, start_turn=0),
    )


def _mcp_client(mcp_injection: bool) -> StdioMCPClient:
    env = {"RAS_MCP_INJECTION": "1"} if mcp_injection else None
    return StdioMCPClient(env=env)


async def _handle_request(
    settings: Settings,
    state: StateStore,
    *,
    request_id: str,
    actor_id: str,
    goal: str,
    scenario: Path | None,
    approver: str,
    approval_answer: str | None,
    human_answer: str | None,
    mcp_injection: bool,
    start_turn: int,
) -> Outcome:
    mcp = _mcp_client(mcp_injection)
    await mcp.start()
    try:
        service = _build_service(
            settings,
            state,
            scenario=scenario,
            approver=approver,
            approval_answer=approval_answer,
            human_answer=human_answer,
            mcp_client=mcp,
            start_turn=start_turn,
        )
        return await service.handle(request_id, actor_id, goal)
    finally:
        await mcp.shutdown()


def _pending_runs(state: StateStore) -> list[RunRecord]:
    records: list[RunRecord] = []
    for status in ("running", "awaiting_approval"):
        records.extend(state.list_runs(status))
    return records


async def _resume_all(
    settings: Settings,
    state: StateStore,
    *,
    scenario: Path | None,
    approver: str,
    approval_answer: str | None,
    human_answer: str | None,
    mcp_injection: bool,
) -> int:
    records = _pending_runs(state)
    if not records:
        typer.echo("no pending runs to recover")
        return 0
    exit_code = 0
    mcp = _mcp_client(mcp_injection)
    await mcp.start()
    try:
        for record in records:
            start_turn = len(state.steps_for(record.run_id))
            service = _build_service(
                settings,
                state,
                scenario=scenario,
                approver=approver,
                approval_answer=approval_answer,
                human_answer=human_answer,
                mcp_client=mcp,
                start_turn=start_turn,
            )
            outcome = await service.handle(record.request_id, record.actor_id, record.goal)
            typer.echo(f"run_id={record.run_id}")
            try:
                _render_outcome(outcome)
            except typer.Exit as exc:
                exit_code = exit_code or (exc.exit_code or 1)
    finally:
        await mcp.shutdown()
    return exit_code


@app.command()
def run(
    request_id: Annotated[str, typer.Option("--request-id")],
    actor: Annotated[str, typer.Option("--actor")],
    goal: Annotated[str, typer.Option("--goal")],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
    approver: Annotated[str, typer.Option("--approver")] = "appr_001",
    approval_answer: Annotated[str | None, typer.Option("--approval-answer")] = None,
    human_answer: Annotated[str | None, typer.Option("--human-answer")] = None,
    mcp_injection: Annotated[bool, typer.Option("--mcp-injection", is_flag=True)] = False,
) -> None:
    approval_answer = _normalize_answer(approval_answer)
    settings = Settings.from_env()
    state = _open_state(settings)
    existing = state.get_run_by_request(request_id)
    start_turn = len(state.steps_for(existing.run_id)) if existing is not None else 0
    outcome = asyncio.run(
        _handle_request(
            settings,
            state,
            request_id=request_id,
            actor_id=actor,
            goal=goal,
            scenario=scenario,
            approver=approver,
            approval_answer=approval_answer,
            human_answer=human_answer,
            mcp_injection=mcp_injection,
            start_turn=start_turn,
        )
    )
    _render_outcome(outcome)


@app.command()
def resume(
    run_id: Annotated[str | None, typer.Argument()] = None,
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
    approver: Annotated[str, typer.Option("--approver")] = "appr_001",
    approval_answer: Annotated[str | None, typer.Option("--approval-answer")] = None,
    human_answer: Annotated[str | None, typer.Option("--human-answer")] = None,
    mcp_injection: Annotated[bool, typer.Option("--mcp-injection", is_flag=True)] = False,
    all_runs: Annotated[bool, typer.Option("--all", is_flag=True)] = False,
) -> None:
    approval_answer = _normalize_answer(approval_answer)
    settings = Settings.from_env()
    state = _open_state(settings)
    if all_runs:
        exit_code = asyncio.run(
            _resume_all(
                settings,
                state,
                scenario=scenario,
                approver=approver,
                approval_answer=approval_answer,
                human_answer=human_answer,
                mcp_injection=mcp_injection,
            )
        )
        if exit_code:
            raise typer.Exit(code=exit_code)
        return
    if run_id is None:
        raise typer.BadParameter("run_id is required unless --all is set")
    record = state.get_run(run_id)
    if record is None:
        typer.echo(f"run {run_id} not found", err=True)
        raise typer.Exit(code=1)
    start_turn = len(state.steps_for(run_id))
    outcome = asyncio.run(
        _handle_request(
            settings,
            state,
            request_id=record.request_id,
            actor_id=record.actor_id,
            goal=record.goal,
            scenario=scenario,
            approver=approver,
            approval_answer=approval_answer,
            human_answer=human_answer,
            mcp_injection=mcp_injection,
            start_turn=start_turn,
        )
    )
    _render_outcome(outcome)


@app.command()
def route(
    goal: Annotated[str, typer.Option("--goal")],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
) -> None:
    settings = Settings.from_env()
    model = build_model_client(settings, scenario or _default_scenario())
    routed = asyncio.run(Router(model, settings).route(goal))
    route_result = routed.route
    typer.echo(
        f"branch={route_result.branch.value} task_type={route_result.task_type.value} "
        f"method={route_result.method} rule_id={route_result.rule_id} "
        f"confidence={route_result.confidence}"
    )


@app.command()
def trace(
    run_id: Annotated[str, typer.Argument()],
    trace_dir: Annotated[str | None, typer.Option("--trace-dir")] = None,
) -> None:
    settings = Settings.from_env()
    directory = Path(trace_dir) if trace_dir is not None else Path(settings.trace_dir)
    path = directory / f"{run_id}.jsonl"
    if not path.exists():
        typer.echo(f"trace {run_id} not found at {path}", err=True)
        raise typer.Exit(code=1)
    typer.echo(path.read_text().rstrip("\n"))


def _render_outcome(outcome: Outcome) -> None:
    steps = len(outcome.run.steps) if outcome.run is not None else 0
    stop_label = (
        outcome.stop_reason.value if outcome.stop_reason is not None else "awaiting_approval"
    )
    typer.echo(
        f"branch={outcome.route.branch.value} task_type={outcome.route.task_type.value} "
        f"stop_reason={stop_label} agent_ran="
        f"{'yes' if outcome.agent_ran else 'no'} steps={steps}"
    )
    if outcome.answer:
        typer.echo(outcome.answer)
    if outcome.awaiting_approval is not None:
        typer.echo(f"awaiting_approval={outcome.awaiting_approval.display}")
        return
    if outcome.stop_reason != StopReason.completed:
        if outcome.detail:
            typer.echo(f"detail={outcome.detail}", err=True)
        raise typer.Exit(code=1)
