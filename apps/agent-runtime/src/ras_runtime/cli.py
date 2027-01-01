from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
from ras_contracts import ApprovalOutcome, ApprovalRequest, StopReason
from ras_state import (
    InMemoryStateStore,
    SQLiteStateStore,
    StateStore,
)

from .approvals import CallbackApprovalSource
from .commerce import HTTPCommerceClient
from .config import Settings
from .live_clients import build_model_client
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
    except (OSError, sqlite3.Error):
        return InMemoryStateStore()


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


@app.command()
def run(
    request_id: Annotated[str, typer.Option("--request-id")],
    actor: Annotated[str, typer.Option("--actor")],
    goal: Annotated[str, typer.Option("--goal")],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
    approver: Annotated[str, typer.Option("--approver")] = "appr_001",
    approval_answer: Annotated[str | None, typer.Option("--approval-answer")] = None,
) -> None:
    approval_answer = _normalize_answer(approval_answer)
    settings = Settings.from_env()
    state = _open_state(settings)
    existing = state.get_run_by_request(request_id)
    start_turn = len(state.steps_for(existing.run_id)) if existing is not None else 0
    service = RequestService(
        build_model_client(
            settings,
            scenario or _default_scenario(),
            start_turn=start_turn,
        ),
        HTTPCommerceClient(settings.commerce_url),
        state,
        settings,
        state=state,
        approval_source=_approval_source(approver, approval_answer),
    )
    outcome = asyncio.run(service.handle(request_id, actor, goal))
    _render_outcome(outcome)


@app.command()
def resume(
    run_id: Annotated[str, typer.Argument()],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
    approver: Annotated[str, typer.Option("--approver")] = "appr_001",
    approval_answer: Annotated[str | None, typer.Option("--approval-answer")] = None,
) -> None:
    approval_answer = _normalize_answer(approval_answer)
    settings = Settings.from_env()
    state = _open_state(settings)
    record = state.get_run(run_id)
    if record is None:
        typer.echo(f"run {run_id} not found", err=True)
        raise typer.Exit(code=1)
    start_turn = len(state.steps_for(run_id))
    service = RequestService(
        build_model_client(
            settings,
            scenario or _default_scenario(),
            start_turn=start_turn,
        ),
        HTTPCommerceClient(settings.commerce_url),
        state,
        settings,
        state=state,
        approval_source=_approval_source(approver, approval_answer),
    )
    outcome = asyncio.run(service.handle(record.request_id, record.actor_id, record.goal))
    _render_outcome(outcome)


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
