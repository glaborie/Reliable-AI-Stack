from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from ras_contracts import StopReason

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
    relative = Path("seed") / "scripted" / "featured_read_only.json"
    for parent in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    return relative


@app.command()
def run(
    request_id: Annotated[str, typer.Option("--request-id")],
    actor: Annotated[str, typer.Option("--actor")],
    goal: Annotated[str, typer.Option("--goal")],
    scenario: Annotated[Path | None, typer.Option("--scenario")] = None,
) -> None:
    settings = Settings.from_env()
    service = RequestService(
        ScriptedModelClient(scenario or _default_scenario()),
        HTTPCommerceClient(settings.commerce_url),
        InMemoryStore(),
        settings,
    )
    outcome = asyncio.run(service.handle(request_id, actor, goal))
    steps = len(outcome.run.steps) if outcome.run is not None else 0
    typer.echo(
        f"branch={outcome.route.branch.value} task_type={outcome.route.task_type.value} "
        f"stop_reason={outcome.stop_reason.value} agent_ran="
        f"{'yes' if outcome.agent_ran else 'no'} steps={steps}"
    )
    if outcome.answer:
        typer.echo(outcome.answer)
    if outcome.stop_reason != StopReason.completed:
        if outcome.detail:
            typer.echo(f"detail={outcome.detail}", err=True)
        raise typer.Exit(code=1)
