from __future__ import annotations

import contextlib
import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from ras_contracts import (
    ApprovalRequest,
    Message,
    ModelClient,
    ModelRequest,
    Proposal,
    Route,
    RouteBranch,
    StopReason,
    TaskType,
)
from ras_state import ApprovalSource, LedgerExecutor, RunRecord, StateStore
from ras_tools import TOOL_SPECS, ToolExecutor, WriteContext

from . import dlp
from .budget import (
    BudgetDecision,
    BudgetLimit,
    BudgetManager,
    BudgetPolicy,
    SQLiteBudgetLedger,
)
from .commerce import CommerceClient, CommerceError, OrderNotFound
from .config import Settings
from .dlp import DLPFinding, DLPPolicy
from .events import EventSink
from .gate import PolicyConfig, scoped_credentials_for
from .guardrails import GuardrailConfig, GuardrailPipeline, GuardrailResult
from .loop import AgentLoop, MCPToolClient, RunResult
from .observability import (
    MetricsRegistry,
    SpanRecorder,
    clear_log_context,
    log_event,
    set_log_context,
)
from .resume import resume_run
from .router import Router
from .semantic import (
    SAFE_CACHE_METHODS,
    SemanticCache,
    SemanticRouter,
    SQLiteSemanticCache,
)
from .store import Store
from .tracing import RunTracer

_ORD_ID = re.compile(r"\bord_\d+\b", re.IGNORECASE)
_ORDER_NUMBER = re.compile(r"\border\s*#?\s*(\d+)\b", re.IGNORECASE)

logger = logging.getLogger("ras_runtime.service")


def extract_order_id(goal: str) -> str | None:
    direct = _ORD_ID.search(goal)
    if direct:
        return direct.group(0).lower()
    numbered = _ORDER_NUMBER.search(goal)
    if numbered:
        return f"ord_{numbered.group(1)}"
    return None


@dataclass(frozen=True)
class Outcome:
    request_id: str
    route: Route
    stop_reason: StopReason | None
    answer: str | None = None
    run: RunResult | None = None
    detail: str | None = None
    awaiting_approval: ApprovalRequest | None = None
    trace_run_id: str | None = None

    @property
    def agent_ran(self) -> bool:
        return self.run is not None

    @property
    def run_id(self) -> str | None:
        if self.run is not None:
            return self.run.run_id
        return self.trace_run_id


SemanticCacheLike = SemanticCache | SQLiteSemanticCache


def _opt_limit(
    cost_usd: Decimal | None, tokens: int | None, requests: int | None
) -> BudgetLimit | None:
    if cost_usd is None and tokens is None and requests is None:
        return None
    return BudgetLimit(cost_usd=cost_usd, tokens=tokens, requests=requests)


def build_budget_policy(settings: Settings) -> BudgetPolicy | None:
    actor_daily = _opt_limit(
        settings.actor_daily_cost_usd,
        settings.actor_daily_tokens,
        settings.actor_daily_requests,
    )
    actor_monthly = _opt_limit(
        settings.actor_monthly_cost_usd,
        settings.actor_monthly_tokens,
        settings.actor_monthly_requests,
    )
    tenant_daily = _opt_limit(
        settings.tenant_daily_cost_usd,
        settings.tenant_daily_tokens,
        settings.tenant_daily_requests,
    )
    tenant_monthly = _opt_limit(
        settings.tenant_monthly_cost_usd,
        settings.tenant_monthly_tokens,
        settings.tenant_monthly_requests,
    )
    global_daily = _opt_limit(
        settings.global_daily_cost_usd,
        settings.global_daily_tokens,
        settings.global_daily_requests,
    )
    global_monthly = _opt_limit(
        settings.global_monthly_cost_usd,
        settings.global_monthly_tokens,
        settings.global_monthly_requests,
    )
    if all(
        limit is None
        for limit in (
            actor_daily,
            actor_monthly,
            tenant_daily,
            tenant_monthly,
            global_daily,
            global_monthly,
        )
    ):
        return None
    return BudgetPolicy(
        actor_daily=actor_daily or BudgetLimit(),
        actor_monthly=actor_monthly or BudgetLimit(),
        tenant_daily=tenant_daily or BudgetLimit(),
        tenant_monthly=tenant_monthly or BudgetLimit(),
        global_daily=global_daily,
        global_monthly=global_monthly,
    )


def build_budget_manager(settings: Settings) -> BudgetManager | None:
    policy = build_budget_policy(settings)
    if policy is None:
        return None
    return BudgetManager(SQLiteBudgetLedger(Path(settings.db_path), policy))


def _unrouted_route() -> Route:
    return Route(
        branch=RouteBranch.agent,
        task_type=TaskType.unspecified,
        method="fallback",
        confidence=0.0,
        rule_id=None,
    )


def _budget_detail(decision: BudgetDecision) -> str:
    remaining = json.dumps(decision.remaining, sort_keys=True)
    return f"budget_exceeded code={decision.code} remaining={remaining}"


def _outcome_usage(outcome: Outcome, since_step: int = 0) -> tuple[Decimal, int, int]:
    if outcome.run is None:
        return Decimal("0"), 0, 0
    steps = [step for step in outcome.run.steps if step.step_no > since_step]
    cost = sum((step.cost_usd for step in steps), Decimal("0"))
    tokens = sum(step.tokens_in + step.tokens_out for step in steps)
    max_step = max((step.step_no for step in steps), default=0)
    return cost, tokens, max_step


def _resume_route(record: RunRecord) -> Route:
    payload = {key: value for key, value in record.route_json.items() if key != "latency_ms"}
    try:
        return Route.model_validate(payload)
    except ValueError:
        branch, task_type = AgentLoop._route_from_record(record)
        return Route(
            branch=branch,
            task_type=task_type,
            method="fallback",
            confidence=0.0,
            rule_id=None,
        )


class RequestService:
    def __init__(
        self,
        model_client: ModelClient,
        commerce: CommerceClient,
        store: Store,
        settings: Settings,
        sink: EventSink | None = None,
        human_answer: str | None = None,
        state: StateStore | None = None,
        approval_source: ApprovalSource | None = None,
        mcp_client: MCPToolClient | None = None,
        router_model_client: ModelClient | None = None,
        *,
        policy_config: PolicyConfig | None = None,
        metrics: MetricsRegistry | None = None,
        span_recorder: SpanRecorder | None = None,
        guardrails: GuardrailPipeline | None = None,
        dlp_policy: DLPPolicy | None = None,
        budget: BudgetManager | None = None,
        semantic_cache: SemanticCacheLike | None = None,
        semantic_router: SemanticRouter | None = None,
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._store = store
        self._settings = settings
        self._sink = sink
        self._human_answer = human_answer
        self._approval_source = approval_source
        self._mcp_client = mcp_client
        self._state = state if state is not None else store
        self._loop: AgentLoop | None = None
        self._policy = policy_config or PolicyConfig.from_settings(settings)
        self._router = Router(
            router_model_client if router_model_client is not None else model_client,
            settings,
            semantic_router=semantic_router,
        )
        self._ledger = LedgerExecutor(
            self._state,
            commerce,
            pending_ttl_seconds=settings.ledger_pending_ttl_seconds,
        )
        self._executor = ToolExecutor(commerce, self._state, self._ledger, mcp_client)

        if dlp_policy is not None:
            self._dlp_policy: DLPPolicy | None = dlp_policy
        elif settings.dlp_enabled:
            self._dlp_policy = DLPPolicy(enabled=True)
        else:
            self._dlp_policy = None

        if guardrails is not None:
            self._guardrails: GuardrailPipeline | None = guardrails
        elif settings.guardrails_enabled:
            pipeline_dlp = self._dlp_policy or DLPPolicy(enabled=False)
            self._guardrails = GuardrailPipeline(GuardrailConfig(dlp_policy=pipeline_dlp))
        else:
            self._guardrails = None

        self._budget = budget if budget is not None else build_budget_manager(settings)
        self._metrics = (
            metrics
            if metrics is not None
            else (MetricsRegistry() if settings.metrics_enabled else None)
        )
        self._spans = (
            span_recorder
            if span_recorder is not None
            else (SpanRecorder() if settings.metrics_enabled else None)
        )

        if semantic_cache is not None:
            self._cache: SemanticCacheLike | None = semantic_cache
        elif settings.semantic_cache_enabled:
            cache_kwargs: dict[str, Any] = {
                "max_entries": settings.semantic_cache_max_entries,
                "ttl_seconds": settings.semantic_cache_ttl_seconds,
                "similarity_threshold": settings.semantic_cache_threshold,
            }
            if settings.semantic_cache_db:
                self._cache = SQLiteSemanticCache(Path(settings.semantic_cache_db), **cache_kwargs)
            else:
                self._cache = SemanticCache(**cache_kwargs)
        else:
            self._cache = None

        loop_kwargs: dict[str, Any] = {}
        if self._metrics is not None:
            loop_kwargs["metrics"] = self._metrics
        if self._spans is not None:
            loop_kwargs["span_recorder"] = self._spans
        if self._guardrails is not None:
            loop_kwargs["guardrails"] = self._guardrails
        if self._dlp_policy is not None:
            loop_kwargs["dlp_policy"] = self._dlp_policy
        self._loop_feature_kwargs = loop_kwargs

    def _get_loop(self) -> AgentLoop:
        if self._loop is None:
            self._loop = AgentLoop(
                self._model_client,
                self._commerce,
                self._store,
                self._settings,
                human_answer=self._human_answer,
                sink=self._sink,
                state=self._state,
                approval_source=self._approval_source,
                mcp_client=self._mcp_client,
                **self._loop_feature_kwargs,
            )
        return self._loop

    def _log(self, event: str, **fields: Any) -> None:
        log_event(logger, event, **fields)

    def _record_budget_decision(self, decision: BudgetDecision, phase: str) -> None:
        if self._metrics is not None:
            self._metrics.budget_decision(decision.allowed, decision.code)
        self._log(
            "budget_decision",
            phase=phase,
            allowed=decision.allowed,
            code=decision.code,
        )

    def _record_dlp_findings(self, findings: tuple[DLPFinding, ...], kind: str) -> None:
        if not findings:
            return
        counts: dict[str, int] = {}
        for finding in findings:
            counts[finding.category] = counts.get(finding.category, 0) + 1
        if self._metrics is not None:
            self._metrics.guardrail("redact", kind)
            self._metrics.dlp_redactions(categories=counts)
        self._log("dlp_redacted", kind=kind, categories=sorted(counts))

    def _record_guardrail(self, result: GuardrailResult, kind: str) -> None:
        if self._metrics is not None:
            self._metrics.guardrail(result.action, kind)
            counts: dict[str, int] = {}
            for finding in result.findings:
                if finding.category.startswith("dlp:"):
                    category = finding.category.split(":", 1)[1]
                    counts[category] = counts.get(category, 0) + 1
            if counts:
                self._metrics.dlp_redactions(categories=counts)
        self._log(
            "guardrail_decision",
            kind=kind,
            action=result.action,
            code=result.code,
        )

    def _guard_input(self, goal: str) -> tuple[str, str | None]:
        if self._guardrails is not None:
            result = self._guardrails.check_input(goal)
            self._record_guardrail(result, "input")
            if not result.allowed:
                return goal, result.code
            return str(result.sanitized), None
        if self._dlp_policy is not None and self._dlp_policy.enabled:
            redaction = dlp.redact_text(goal, self._dlp_policy)
            if redaction.findings:
                self._record_dlp_findings(redaction.findings, "input")
            return redaction.redacted, None
        return goal, None

    def _guard_output(self, answer: str) -> tuple[str, str | None]:
        if self._guardrails is not None:
            result = self._guardrails.check_output(answer)
            self._record_guardrail(result, "output")
            if not result.allowed:
                return "", result.code
            return str(result.sanitized), None
        if self._dlp_policy is not None and self._dlp_policy.enabled:
            redaction = dlp.redact_text(answer, self._dlp_policy)
            if redaction.findings:
                self._record_dlp_findings(redaction.findings, "output")
            return redaction.redacted, None
        return answer, None

    def _cache_scope(self, actor_id: str, goal: str) -> tuple[str, ...]:
        return (actor_id, self._settings.tenant_id, extract_order_id(goal) or "no_order")

    def _cache_lookup(self, goal: str, actor_id: str) -> dict[str, Any] | None:
        if self._cache is None:
            return None
        value = self._cache.get(
            goal,
            self._cache_scope(actor_id, goal),
            policy_version=self._policy.policy_version,
        )
        hit = value is not None
        if self._metrics is not None:
            self._metrics.semantic_cache(hit)
        self._log("semantic_cache", result="hit" if hit else "miss")
        if isinstance(value, dict):
            return value
        return None

    def _cache_store(
        self,
        goal: str,
        actor_id: str,
        route: Route,
        answer: str,
        detail: str | None,
    ) -> None:
        if self._cache is None or route.branch.value not in SAFE_CACHE_METHODS:
            return
        value = {
            "route": route.model_dump(mode="json"),
            "stop_reason": StopReason.completed.value,
            "answer": answer,
            "detail": detail,
        }
        self._cache.put(
            goal,
            self._cache_scope(actor_id, goal),
            value,
            policy_version=self._policy.policy_version,
        )

    async def handle(self, request_id: str, actor_id: str, goal: str) -> Outcome:
        set_log_context(
            request_id=request_id,
            actor_id=actor_id,
            tenant_id=self._settings.tenant_id,
        )
        try:
            with contextlib.ExitStack() as stack:
                span = (
                    stack.enter_context(
                        self._spans.span(
                            "request",
                            attributes={"request_id": request_id, "actor_id": actor_id},
                        )
                    )
                    if self._spans is not None
                    else None
                )
                outcome = await self._handle(request_id, actor_id, goal)
                self._complete_outcome(outcome, actor_id, span)
                return outcome
        finally:
            clear_log_context()

    def _complete_outcome(self, outcome: Outcome, actor_id: str, span: Any) -> None:
        if span is not None:
            span.set_attribute("branch", outcome.route.branch.value)
            span.set_attribute("task_type", outcome.route.task_type.value)
            if outcome.stop_reason is not None:
                span.set_attribute("stop_reason", outcome.stop_reason.value)
        self._record_budget_usage(outcome, actor_id)
        if self._metrics is not None:
            label = (
                outcome.stop_reason.value
                if outcome.stop_reason is not None
                else "awaiting_approval"
            )
            self._metrics.record_request(
                outcome.route.branch.value,
                outcome.route.task_type.value,
                label,
            )
        self._log(
            "request_completed",
            branch=outcome.route.branch.value,
            task_type=outcome.route.task_type.value,
            stop_reason=(outcome.stop_reason.value if outcome.stop_reason is not None else None),
        )

    def _record_budget_usage(self, outcome: Outcome, actor_id: str) -> None:
        if self._budget is None or outcome.stop_reason == StopReason.budget_exceeded:
            return
        if outcome.run is None:
            decision = self._budget.record(actor_id, self._settings.tenant_id)
            self._record_budget_decision(decision, "record")
            return
        run = outcome.run
        last_counted = self._budget.last_counted_step(run.run_id)
        cost, tokens, max_step = _outcome_usage(outcome, last_counted)
        if max_step == 0:
            return
        decision = self._budget.record(
            actor_id,
            self._settings.tenant_id,
            cost_usd=cost,
            tokens=tokens,
            requests=1 if last_counted == 0 else 0,
            run_id=run.run_id,
            step_no=max_step,
        )
        self._record_budget_decision(decision, "record")

    async def _handle(self, request_id: str, actor_id: str, goal: str) -> Outcome:
        if self._budget is not None:
            decision = self._budget.preflight(actor_id, self._settings.tenant_id)
            self._record_budget_decision(decision, "preflight")
            if not decision.allowed:
                return Outcome(
                    request_id,
                    _unrouted_route(),
                    StopReason.budget_exceeded,
                    detail=_budget_detail(decision),
                )
        goal, blocked_detail = self._guard_input(goal)
        if blocked_detail is not None:
            return Outcome(
                request_id,
                _unrouted_route(),
                StopReason.guardrail_blocked,
                detail=blocked_detail,
            )
        cached = self._cache_lookup(goal, actor_id)
        if cached is not None:
            try:
                cached_route = Route.model_validate(cached["route"])
                cached_stop = StopReason(str(cached["stop_reason"]))
            except (KeyError, ValueError):
                cached = None
            else:
                return Outcome(
                    request_id,
                    cached_route,
                    cached_stop,
                    answer=(str(cached["answer"]) if cached.get("answer") is not None else None),
                    detail=(str(cached["detail"]) if cached.get("detail") is not None else None),
                )

        routed = await self._router.route(goal)
        route = routed.route
        latency_ms = routed.latency_ms
        if self._sink is not None:
            self._sink.emit(
                {
                    "event": "route_decided",
                    "branch": route.branch.value,
                    "task_type": route.task_type.value,
                    "method": route.method,
                    "rule_id": route.rule_id,
                    "confidence": route.confidence,
                    "latency_ms": latency_ms,
                }
            )
        if self._metrics is not None:
            self._metrics.inc(
                "ras_routes_total",
                labels={
                    "method": route.method,
                    "branch": route.branch.value,
                    "task_type": route.task_type.value,
                },
            )
            self._metrics.observe(
                "ras_route_latency_ms",
                latency_ms,
                labels={"method": route.method},
            )
        self._log(
            "route_decided",
            branch=route.branch.value,
            task_type=route.task_type.value,
            method=route.method,
            rule_id=route.rule_id,
            confidence=route.confidence,
            latency_ms=latency_ms,
        )
        if route.branch == RouteBranch.human:
            now = datetime.now(UTC)
            self._state.add_memory(
                kind="episodic",
                subject_id=actor_id,
                content=(
                    f"Request {request_id} on {now.date().isoformat()}: "
                    f"needs_human. Human handoff for {route.task_type.value}."
                ),
                provenance=f"runtime:human:{request_id}",
                created_at=now,
            )
            stop = StopReason.needs_human
            answer = "Handed off to a human agent."
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop
            )
            return Outcome(
                request_id,
                route,
                stop,
                answer=answer,
                trace_run_id=trace_run_id,
            )
        if route.branch == RouteBranch.direct_answer:
            answer, detail = await self._direct_answer(request_id, actor_id, goal)
            checked_answer, blocked = self._guard_output(answer)
            if blocked is not None:
                stop = StopReason.guardrail_blocked
                detail = blocked
                outcome_answer: str | None = None
            else:
                stop = StopReason.error if detail is not None else StopReason.completed
                outcome_answer = checked_answer
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop, detail
            )
            if stop == StopReason.completed and outcome_answer is not None:
                self._cache_store(goal, actor_id, route, outcome_answer, detail)
            return Outcome(
                request_id,
                route,
                stop,
                answer=outcome_answer,
                detail=detail,
                trace_run_id=trace_run_id,
            )
        if route.branch == RouteBranch.fixed_workflow:
            answer = await self._fixed_workflow(route.task_type, goal)
            checked_answer, blocked = self._guard_output(answer)
            if blocked is not None:
                stop = StopReason.guardrail_blocked
                detail = blocked
                outcome_answer = None
            else:
                stop = StopReason.completed
                detail = None
                outcome_answer = checked_answer
            trace_run_id = self._trace_non_agent(
                request_id, actor_id, goal, route, latency_ms, stop, detail
            )
            if stop == StopReason.completed and outcome_answer is not None:
                self._cache_store(goal, actor_id, route, outcome_answer, detail)
            return Outcome(
                request_id,
                route,
                stop,
                answer=outcome_answer,
                detail=detail,
                trace_run_id=trace_run_id,
            )
        loop = self._get_loop()
        if self._spans is not None:
            with self._spans.span(
                "run",
                attributes={"request_id": request_id, "actor_id": actor_id},
            ) as run_span:
                run = await loop.run(
                    request_id,
                    actor_id,
                    goal,
                    branch=route.branch,
                    task_type=route.task_type,
                    route=route,
                    route_latency_ms=latency_ms,
                )
                if run.stop_reason is not None:
                    run_span.set_attribute("stop_reason", run.stop_reason.value)
        else:
            run = await loop.run(
                request_id,
                actor_id,
                goal,
                branch=route.branch,
                task_type=route.task_type,
                route=route,
                route_latency_ms=latency_ms,
            )
        return Outcome(
            request_id,
            route,
            run.stop_reason,
            run=run,
            detail=run.detail,
            awaiting_approval=run.awaiting_approval,
        )

    async def recover_pending(self) -> list[Outcome]:
        records: list[RunRecord] = []
        for status in ("running", "awaiting_approval"):
            records.extend(self._state.list_runs(status))
        outcomes: list[Outcome] = []
        seen: set[str] = set()
        for record in records:
            if record.run_id in seen:
                continue
            seen.add(record.run_id)
            outcomes.append(await self._resume_record(record))
        return outcomes

    async def resume_run(self, run_id: str) -> Outcome:
        record = self._state.get_run(run_id)
        if record is None:
            raise LookupError(f"run {run_id} not found")
        return await self._resume_record(record)

    async def _resume_record(self, record: RunRecord) -> Outcome:
        set_log_context(
            request_id=record.request_id,
            actor_id=record.actor_id,
            tenant_id=self._settings.tenant_id,
        )
        try:
            with contextlib.ExitStack() as stack:
                span = (
                    stack.enter_context(
                        self._spans.span(
                            "request",
                            attributes={
                                "request_id": record.request_id,
                                "actor_id": record.actor_id,
                            },
                        )
                    )
                    if self._spans is not None
                    else None
                )
                loop = self._get_loop()
                if self._spans is not None:
                    with self._spans.span(
                        "run",
                        attributes={
                            "request_id": record.request_id,
                            "actor_id": record.actor_id,
                        },
                    ) as run_span:
                        run = await resume_run(loop, record)
                        if run.stop_reason is not None:
                            run_span.set_attribute("stop_reason", run.stop_reason.value)
                else:
                    run = await resume_run(loop, record)
                outcome = Outcome(
                    record.request_id,
                    _resume_route(record),
                    run.stop_reason,
                    run=run,
                    detail=run.detail,
                    awaiting_approval=run.awaiting_approval,
                )
                self._complete_outcome(outcome, record.actor_id, span)
                return outcome
        finally:
            clear_log_context()

    def _trace_non_agent(
        self,
        request_id: str,
        actor_id: str,
        goal: str,
        route: Route,
        latency_ms: float,
        stop_reason: StopReason,
        detail: str | None = None,
    ) -> str:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)
        record = RunRecord(
            run_id=run_id,
            request_id=request_id,
            actor_id=actor_id,
            goal=goal,
            route_json={**route.model_dump(mode="json"), "latency_ms": latency_ms},
            status="completed" if stop_reason == StopReason.completed else "stopped",
            stop_reason=stop_reason.value,
            started_at=now,
            ended_at=now,
        )
        tracer = RunTracer(self._settings.trace_dir)
        tracer.open(run_id)
        try:
            tracer.emit_run_started(
                record,
                mode=self._settings.mode,
                scoped_credentials=scoped_credentials_for(route.branch, route.task_type),
            )
            tracer.emit(
                "stop",
                reason=stop_reason.value,
                detail=detail,
                steps=0,
                tokens_in=0,
                tokens_out=0,
                cache_read_tokens=0,
                cost_usd=0.0,
            )
        finally:
            tracer.close()
        return run_id

    async def _direct_answer(
        self, request_id: str, actor_id: str, goal: str
    ) -> tuple[str, str | None]:
        proposal = Proposal(id="direct_answer_policy", tool="get_refund_policy", args={})
        spec = TOOL_SPECS["get_refund_policy"]
        args = spec.args_model.model_validate({})
        execution = await self._executor.execute(
            proposal,
            args,
            WriteContext(
                request_id=request_id,
                run_id="direct_answer",
                actor_id=actor_id,
                step_no=0,
            ),
        )
        result = execution.result
        if not result.ok or not isinstance(result.data, dict):
            message = result.error.message if result.error is not None else "unknown error"
            return (
                "I couldn't read the refund policy right now. Please try again shortly.",
                f"get_refund_policy failed: {message}",
            )
        policy = result.data
        version = str(policy.get("policy_version") or "v3")
        text = str(policy.get("text", ""))
        request = ModelRequest(
            model=self._settings.model_router or "scripted",
            prefix_messages=[
                Message(
                    role="system",
                    content=(
                        f"Answer the customer using only this refund policy ({version}). "
                        f"Cite policy:{version}. Do not use tools."
                    ),
                )
            ],
            dynamic_messages=[
                Message(role="user", content=f"Policy text: {text}\n\nCustomer goal: {goal}")
            ],
            tools=[],
            max_proposals=0,
            allow_tools=[],
        )
        response = await self._model_client.complete(request)
        answer = (response.batch.text or "").strip()
        citation = f"policy:{version}"
        if citation not in answer:
            return answer, f"direct_answer answer omitted required citation {citation}"
        return answer, None

    async def _fixed_workflow(self, task_type: TaskType, goal: str) -> str:
        order_id = extract_order_id(goal)
        if task_type == TaskType.order_status:
            if order_id is None:
                return "Please provide an order id so I can check its status."
            try:
                order = await self._commerce.lookup_order(order_id)
                shipping = await self._commerce.get_shipping_status(order_id)
            except OrderNotFound as exc:
                return str(exc)
            except (CommerceError, httpx.HTTPError):
                return "I couldn't reach the order system right now. Please try again shortly."
            return (
                f"Order {order['order_id']} is {order['status']} ({order['items_summary']}, "
                f"total ${order['total_cents'] / 100:.2f}). Shipping with {shipping['carrier']}: "
                f"{shipping['status']} (last update {shipping['last_update']})."
            )
        order_note = ""
        if order_id is not None:
            try:
                order = await self._commerce.lookup_order(order_id)
                order_note = f" Order {order['order_id']} is currently {order['status']}."
            except (CommerceError, httpx.HTTPError):
                order_note = ""
        if task_type == TaskType.receipt_resend:
            return f"I've recorded your request to resend the receipt.{order_note}"
        if task_type == TaskType.cancel_before_ship:
            return f"I've recorded your request to cancel the order before shipment.{order_note}"
        return "Your request has been recorded."
