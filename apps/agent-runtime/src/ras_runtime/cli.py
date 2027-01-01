from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal

import typer
from ras_contracts import ApprovalRequest, StopReason
from ras_state import ApprovalAnswer, InMemoryStateStore

from .approvals import CallbackApprovalSource
from .commerce import HTTPCommerceClient
from .config import Settings
from .model_client import ScriptedModelClient
from .service import RequestService
from .store import InMemoryStore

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


def _approval_source(approver: str, answer: str | None) -> CallbackApprovalSource:
    def callback(request: ApprovalRequest) -> ApprovalAnswer | None:
        typer.echo(f"Approval required: {request.display}")
        if answer is not None:
            decision: Literal["approved", "denied"] = "approved" if answer == "yes" else "denied"
            return decision, approver
        raw = input("Approve? [y/n] ").strip().lower()
        if raw in ("y", "yes"):
            return "approved", approver
        if raw in ("n", "no"):
            return "denied", approver
        return None

    return CallbackApprovalSource(callback)


@app.command()
def run(
    request_id: Annotated[str, typer.Option("--request-id")],
    actor: Annotated[str, typer.Option("--actor")],
    goal: Annotated[str, typer.Option("--goal")],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
    approver: Annotated[str, typer.Option("--approver")] = "appr_001",
    approval_answer: Annotated[str | None, typer.Option("--approval-answer")] = None,
) -> None:
    if approval_answer is not None:
        approval_answer = approval_answer.lower()
        if approval_answer not in ("yes", "no"):
            raise typer.BadParameter("--approval-answer must be yes or no")
    settings = Settings.from_env()
    service = RequestService(
        ScriptedModelClient(scenario or _default_scenario()),
        HTTPCommerceClient(settings.commerce_url),
        InMemoryStore(),
        settings,
        state=InMemoryStateStore(),
        approval_source=_approval_source(approver, approval_answer),
    )
    outcome = asyncio.run(service.handle(request_id, actor, goal))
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
