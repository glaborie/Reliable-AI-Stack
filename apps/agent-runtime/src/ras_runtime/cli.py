from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from ras_contracts import StopReason

from .commerce import HTTPCommerceClient
from .config import Settings
from .loop import AgentLoop
from .model_client import ScriptedModelClient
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
    loop = AgentLoop(
        ScriptedModelClient(scenario or _default_scenario()),
        HTTPCommerceClient(settings.commerce_url),
        InMemoryStore(),
        settings,
    )
    result = asyncio.run(loop.run(request_id, actor, goal))
    typer.echo(
        f"run_id={result.run_id} stop_reason={result.stop_reason.value} steps={len(result.steps)}"
    )
    if result.stop_reason != StopReason.completed:
        if result.detail:
            typer.echo(f"detail={result.detail}", err=True)
        raise typer.Exit(code=1)
