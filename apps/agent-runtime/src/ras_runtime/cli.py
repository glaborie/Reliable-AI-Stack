from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NoReturn

import httpx
import typer
from ras_contracts import ApprovalOutcome, ApprovalRequest, StopReason
from ras_state import RunRecord, SQLiteStateStore, StateStore
from ras_tools import MCPToolClient, StdioMCPClient

from .approvals import CallbackApprovalSource
from .auth import (
    APPROVER_ROLES,
    AuthError,
    issue_token,
    require_distinct_approver,
    verify_token,
)
from .commerce import HTTPCommerceClient
from .config import Settings
from .live_clients import build_model_client
from .observability import (
    configure_json_logging,
    health_payload,
    render_trace_metrics,
    summarize_events,
)
from .router import Router
from .service import Outcome, RequestService, build_budget_manager

app = typer.Typer(add_completion=False)
auth_app = typer.Typer(add_completion=False)
app.add_typer(auth_app, name="auth")


@app.callback()
def main() -> None:
    """Reliable AI Stack runtime CLI."""
    settings = Settings.from_env()
    if settings.log_json:
        configure_json_logging(level=settings.log_level)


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


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _commerce_client(settings: Settings) -> HTTPCommerceClient:
    if settings.commerce_api_key:
        return HTTPCommerceClient(settings.commerce_url, api_key=settings.commerce_api_key)
    return HTTPCommerceClient(settings.commerce_url)


def _verify_identity(
    settings: Settings,
    actor_id: str,
    auth_token: str | None,
    approver: str,
    approver_token: str | None,
) -> str:
    approver_id = approver
    resolved_token = auth_token if auth_token is not None else settings.auth_token
    if settings.auth_required:
        if not settings.auth_secret:
            _fail("authentication required but RAS_AUTH_SECRET is not set")
        if not resolved_token:
            _fail("authentication required: pass --auth-token or set RAS_AUTH_TOKEN")
        try:
            principal = verify_token(
                resolved_token,
                secret=settings.auth_secret,
                required_role="customer",
            )
        except AuthError as exc:
            _fail(f"authentication failed: {exc.code}")
        if principal.subject_id != actor_id:
            _fail(
                f"authenticated subject {principal.subject_id!r} does not match actor {actor_id!r}"
            )
    if approver_token:
        if not settings.auth_secret:
            _fail("--approver-token requires RAS_AUTH_SECRET")
        try:
            approver_principal = verify_token(approver_token, secret=settings.auth_secret)
        except AuthError as exc:
            _fail(f"approver authentication failed: {exc.code}")
        if approver_principal.role not in APPROVER_ROLES:
            _fail("approver token role must be approver or admin")
        approver_id = approver_principal.subject_id
        try:
            require_distinct_approver(
                actor_id,
                approver_id,
                approver_role=approver_principal.role,
            )
        except AuthError as exc:
            _fail(f"approval rejected: {exc.code}")
    elif settings.auth_required:
        try:
            require_distinct_approver(actor_id, approver_id)
        except AuthError as exc:
            _fail(f"approval rejected: {exc.code}")
    return approver_id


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
        _commerce_client(settings),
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


async def _resume_request(
    settings: Settings,
    state: StateStore,
    *,
    run_id: str,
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
        return await service.resume_run(run_id)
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
    auth_token: str | None = None,
    approver_token: str | None = None,
) -> int:
    records = _pending_runs(state)
    if not records:
        typer.echo("no pending runs to recover")
        return 0
    approver_ids = [
        _verify_identity(settings, record.actor_id, auth_token, approver, approver_token)
        for record in records
    ]
    exit_code = 0
    mcp = _mcp_client(mcp_injection)
    await mcp.start()
    try:
        for record, resolved_approver in zip(records, approver_ids, strict=True):
            start_turn = len(state.steps_for(record.run_id))
            service = _build_service(
                settings,
                state,
                scenario=scenario,
                approver=resolved_approver,
                approval_answer=approval_answer,
                human_answer=human_answer,
                mcp_client=mcp,
                start_turn=start_turn,
            )
            outcome = await service.resume_run(record.run_id)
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
    auth_token: Annotated[str | None, typer.Option("--auth-token")] = None,
    approver_token: Annotated[str | None, typer.Option("--approver-token")] = None,
) -> None:
    approval_answer = _normalize_answer(approval_answer)
    settings = Settings.from_env()
    resolved_approver = _verify_identity(settings, actor, auth_token, approver, approver_token)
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
            approver=resolved_approver,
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
    auth_token: Annotated[str | None, typer.Option("--auth-token")] = None,
    approver_token: Annotated[str | None, typer.Option("--approver-token")] = None,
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
                auth_token=auth_token,
                approver_token=approver_token,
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
    resolved_approver = _verify_identity(
        settings, record.actor_id, auth_token, approver, approver_token
    )
    start_turn = len(state.steps_for(run_id))
    outcome = asyncio.run(
        _resume_request(
            settings,
            state,
            run_id=run_id,
            scenario=scenario,
            approver=resolved_approver,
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


def _read_trace_events(paths: list[Path]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
    return events


@app.command()
def metrics(
    trace_path: Annotated[Path | None, typer.Option("--trace")] = None,
    trace_dir: Annotated[Path | None, typer.Option("--trace-dir")] = None,
    output_format: Annotated[str, typer.Option("--format")] = "prometheus",
) -> None:
    settings = Settings.from_env()
    fmt = output_format.lower()
    if fmt not in ("prometheus", "json"):
        raise typer.BadParameter("--format must be prometheus or json")
    if trace_path is not None:
        if not trace_path.exists():
            _fail(f"trace file not found: {trace_path}")
        paths = [trace_path]
    else:
        directory = trace_dir if trace_dir is not None else Path(settings.trace_dir)
        if not directory.exists():
            _fail(f"trace directory not found: {directory}")
        paths = sorted(directory.glob("*.jsonl"))
    events = _read_trace_events(paths)
    if fmt == "json":
        summary = summarize_events(events)
        typer.echo(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        typer.echo(render_trace_metrics(events).rstrip("\n"))


@app.command()
def budget(
    actor: Annotated[str, typer.Option("--actor")] = "default",
    tenant: Annotated[str | None, typer.Option("--tenant")] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = Settings.from_env()
    tenant_id = tenant if tenant is not None else settings.tenant_id
    manager = build_budget_manager(settings)
    if manager is None:
        payload: dict[str, Any] = {
            "configured": False,
            "actor_id": actor,
            "tenant_id": tenant_id,
            "remaining": {},
            "usage": [],
        }
    else:
        remaining = manager.remaining(actor, tenant_id)
        usage = manager.usage(actor, tenant_id)
        payload = {
            "configured": True,
            "actor_id": actor,
            "tenant_id": tenant_id,
            "remaining": remaining,
            "usage": [
                {
                    "scope_type": item.scope_type,
                    "scope_id": item.scope_id,
                    "period": item.period,
                    "period_start": item.period_start,
                    "cost_usd": str(item.cost_usd),
                    "tokens": item.tokens,
                    "requests": item.requests,
                }
                for item in usage
            ],
        }
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
    elif not payload["configured"]:
        typer.echo("no budgets configured")
    else:
        typer.echo(f"actor={actor} tenant={tenant_id}")
        for key in sorted(payload["remaining"]):
            typer.echo(f"{key}={payload['remaining'][key]}")


@app.command()
def health(
    json_output: Annotated[bool, typer.Option("--json")] = False,
    check_commerce: Annotated[bool, typer.Option("--check-commerce")] = False,
) -> None:
    settings = Settings.from_env()
    details: dict[str, Any] = {}
    run_store_ok = True
    try:
        SQLiteStateStore(settings.db_path)
    except (OSError, sqlite3.Error) as exc:
        run_store_ok = False
        details["run_store_error"] = str(exc)
    commerce_ok: bool | None = None
    if check_commerce:
        headers: dict[str, str] = {}
        if settings.commerce_api_key:
            headers["Authorization"] = f"Bearer {settings.commerce_api_key}"
        try:
            response = httpx.get(
                f"{settings.commerce_url.rstrip('/')}/health",
                headers=headers,
                timeout=2.0,
            )
            commerce_ok = response.status_code == 200
        except httpx.HTTPError:
            commerce_ok = False
        if not commerce_ok:
            details["commerce_error"] = "health check failed"
    payload = health_payload(run_store_ok, commerce_ok, details)
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
    else:
        commerce_label = "skipped" if commerce_ok is None else ("ok" if commerce_ok else "error")
        typer.echo(
            f"status={payload['status']} "
            f"run_store={'ok' if run_store_ok else 'error'} "
            f"commerce={commerce_label}"
        )
    if payload["status"] != "ok":
        raise typer.Exit(code=1)


@auth_app.command("issue-token")
def auth_issue_token(
    subject: Annotated[str, typer.Option("--subject")],
    role: Annotated[str, typer.Option("--role")] = "customer",
    scopes: Annotated[str, typer.Option("--scopes")] = "",
    ttl: Annotated[int | None, typer.Option("--ttl")] = None,
) -> None:
    settings = Settings.from_env()
    if not settings.auth_secret:
        _fail("RAS_AUTH_SECRET must be set to issue tokens")
    scope_list = [scope.strip() for scope in scopes.split(",") if scope.strip()]
    ttl_seconds = ttl if ttl is not None else settings.auth_token_ttl_seconds
    try:
        token = issue_token(
            subject,
            role,
            scope_list,
            secret=settings.auth_secret,
            ttl_seconds=ttl_seconds,
        )
    except ValueError as exc:
        _fail(f"cannot issue token: {exc}")
    typer.echo(token)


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
