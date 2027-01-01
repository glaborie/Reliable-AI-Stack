from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from ras_contracts import (
    ApprovalRequest,
    AskHumanArgs,
    FinishArgs,
    GateDecision,
    GateDecisionType,
    ModelClient,
    ModelRequest,
    Proposal,
    Route,
    RouteBranch,
    StopReason,
    TaskType,
    ToolError,
    ToolResult,
)
from ras_state import (
    Approvals,
    ApprovalSource,
    LedgerExecutor,
    RunRecord,
    StateStore,
)
from ras_tools import (
    TOOL_NAMES,
    TOOL_SPECS,
    WRITE_TOOLS,
    MCPToolClient,
    ToolExecutor,
    WriteContext,
    tool_schemas,
)

from .commerce import CommerceClient
from .config import Settings
from .context import (
    ConfirmedFact,
    ContextBuilder,
    TurnSnapshot,
    action_log_line,
    facts_from_result,
)
from .dlp import DLPPolicy, redact_text, redact_value
from .events import EventSink
from .gate import (
    GateContext,
    PolicyConfig,
    compute_action_hash,
    evaluate,
    scoped_credentials_for,
)
from .guardrails import GuardrailPipeline, GuardrailResult
from .observability import MetricsRegistry, Span, SpanRecorder, log_event
from .resume import (
    RETRYABLE_ERROR_CODES,
    RunState,
    _totals,
    elapsed_seconds,
    find_duplicate_proposal,
    hydrate_trusted_facts,
    nudge_pending,
    restore_state,
    resume_run,
    serialize_recent_turns,
)
from .store import StepRecord, Store
from .tracing import RunTracer

MAX_PROPOSALS_PER_BATCH = 4
FINAL_STEP_TOOLS = ("finish", "ask_human")
LOGGER = logging.getLogger("ras_runtime")
SAFE_OUTPUT_FALLBACK = "I can't provide that response right now. Please try again."


@dataclass(frozen=True)
class RunResult:
    run_id: str
    request_id: str
    stop_reason: StopReason | None
    steps: list[StepRecord]
    detail: str | None = None
    awaiting_approval: ApprovalRequest | None = None


@dataclass(frozen=True)
class _ActResult:
    result: ToolResult
    stop_reason: StopReason | None = None
    gate: GateDecision | None = None
    awaiting_approval: ApprovalRequest | None = None
    detail: str | None = None


def _proposal_key(proposal: Proposal) -> tuple[str, str]:
    return (
        proposal.tool,
        json.dumps(proposal.args, sort_keys=True, default=str),
    )


def _first_duplicate(proposals: list[Proposal], seen: set[tuple[str, str]]) -> Proposal | None:
    batch_keys: set[tuple[str, str]] = set()
    for proposal in proposals:
        key = _proposal_key(proposal)
        if key in seen or key in batch_keys:
            return proposal
        batch_keys.add(key)
    return None


def limit_stop_reason(
    *,
    steps: int,
    tokens: int,
    elapsed_seconds: float,
    cost_usd: Decimal,
    settings: Settings,
) -> StopReason | None:
    if steps >= settings.max_steps:
        return StopReason.limit_steps
    if tokens >= settings.max_tokens:
        return StopReason.limit_tokens
    if elapsed_seconds >= settings.max_wall_seconds:
        return StopReason.limit_time
    if cost_usd >= settings.max_cost_usd:
        return StopReason.limit_cost
    return None


def estimate_context_tokens(request: ModelRequest) -> int:
    payload = {
        "messages": [
            message.model_dump() for message in request.prefix_messages + request.dynamic_messages
        ],
        "tools": [tool.model_dump() for tool in request.tools],
    }
    return len(json.dumps(payload, sort_keys=True)) // 4


def _error(proposal: Proposal, code: str, message: str, try_next: str) -> ToolResult:
    return ToolResult(
        proposal_id=proposal.id,
        tool=proposal.tool,
        ok=False,
        error=ToolError(code=code, message=message, try_next=try_next),
    )


class AgentLoop:
    def __init__(
        self,
        model_client: ModelClient,
        commerce: CommerceClient,
        store: Store,
        settings: Settings,
        human_answer: str | None = None,
        sink: EventSink | None = None,
        state: StateStore | None = None,
        approval_source: ApprovalSource | None = None,
        mcp_client: MCPToolClient | None = None,
        trace_dir: str | Path | None = None,
        *,
        metrics: MetricsRegistry | None = None,
        span_recorder: SpanRecorder | None = None,
        guardrails: GuardrailPipeline | None = None,
        dlp_policy: DLPPolicy | None = None,
    ) -> None:
        self._model_client = model_client
        self._commerce = commerce
        self._store = store
        self._settings = settings
        self._human_answer = human_answer
        self._sink = sink
        self._policy = PolicyConfig.from_settings(settings)
        self._state = state if state is not None else store
        self._approvals = Approvals(self._state)
        self._ledger = LedgerExecutor(
            self._state,
            commerce,
            pending_ttl_seconds=settings.ledger_pending_ttl_seconds,
        )
        self._executor = ToolExecutor(commerce, self._state, self._ledger, mcp_client)
        self._approval_source = approval_source
        self._mcp_client = mcp_client
        self._metrics = metrics
        self._span_recorder = span_recorder
        self._guardrails = guardrails
        self._dlp_policy = dlp_policy
        self._observability_enabled = any(
            item is not None for item in (metrics, span_recorder, guardrails, dlp_policy)
        )
        self._context_builder = ContextBuilder(tool_schemas(TOOL_NAMES))
        resolved_trace_dir = trace_dir if trace_dir is not None else settings.trace_dir
        self._tracer = RunTracer(
            resolved_trace_dir,
            sink,
            dlp_policy=self._effective_dlp_policy(),
            on_dlp_redaction=self._on_trace_dlp_redaction,
        )

    async def run(
        self,
        request_id: str,
        actor_id: str,
        goal: str,
        *,
        branch: RouteBranch = RouteBranch.agent,
        task_type: TaskType = TaskType.unspecified,
        route: Route | None = None,
        route_latency_ms: float = 0.0,
    ) -> RunResult:
        existing = self._state.get_run_by_request(request_id)
        if existing is not None:
            return await resume_run(self, existing)
        if route is not None:
            route_json = {
                **route.model_dump(mode="json"),
                "latency_ms": route_latency_ms,
            }
        else:
            route_json = {
                "branch": branch.value,
                "task_type": task_type.value,
                "method": "rule",
                "rule_id": None,
                "confidence": 1.0,
                "latency_ms": route_latency_ms,
            }
        goal_to_store = goal
        input_findings: tuple[Any, ...] = ()
        policy = self._active_dlp_policy()
        if policy is not None:
            goal_redaction = redact_text(goal, policy)
            goal_to_store = goal_redaction.redacted
            input_findings = goal_redaction.findings
        record = RunRecord(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            request_id=request_id,
            actor_id=actor_id,
            goal=goal_to_store,
            route_json=route_json,
            status="running",
            stop_reason=None,
            started_at=datetime.now(UTC),
            ended_at=None,
        )
        self._log_ids = (record.run_id, record.request_id)
        self._state.save_run(record)
        self._open_trace(record.run_id)
        resolved_branch, resolved_task = self._route_from_record(record)
        self._tracer.emit_run_started(
            record,
            mode=self._settings.mode,
            scoped_credentials=scoped_credentials_for(resolved_branch, resolved_task),
        )
        if input_findings:
            self._record_dlp(
                "input",
                input_findings,
                request_id=record.request_id,
                run_id=record.run_id,
            )
        return await self._execute(record, [])

    def _open_trace(self, run_id: str) -> None:
        self._tracer.open(run_id)

    def _close_trace(self) -> None:
        self._tracer.close()

    def _trace_event(self, event: str, **fields: Any) -> None:
        self._tracer.emit(event, **fields)

    def _effective_dlp_policy(self) -> DLPPolicy | None:
        if self._dlp_policy is not None:
            return self._dlp_policy
        if self._guardrails is not None:
            return self._guardrails.config.dlp_policy
        return None

    def _active_dlp_policy(self) -> DLPPolicy | None:
        policy = self._effective_dlp_policy()
        if policy is None or not policy.enabled:
            return None
        return policy

    @staticmethod
    def _redact_obj_with_findings(obj: Any, policy: DLPPolicy) -> tuple[Any, list[Any]]:
        if isinstance(obj, str):
            result = redact_text(obj, policy)
            return result.redacted, list(result.findings)
        if isinstance(obj, list):
            items: list[Any] = []
            findings: list[Any] = []
            for item in obj:
                cleaned, item_findings = AgentLoop._redact_obj_with_findings(item, policy)
                items.append(cleaned)
                findings.extend(item_findings)
            return items, findings
        if isinstance(obj, tuple):
            tuple_items: list[Any] = []
            findings = []
            for item in obj:
                cleaned, item_findings = AgentLoop._redact_obj_with_findings(item, policy)
                tuple_items.append(cleaned)
                findings.extend(item_findings)
            return tuple(tuple_items), findings
        if isinstance(obj, dict):
            cleaned_dict: dict[Any, Any] = {}
            findings = []
            for key, value in obj.items():
                if isinstance(key, str):
                    key_result = redact_text(key, policy)
                    clean_key: Any = key_result.redacted
                    findings.extend(key_result.findings)
                else:
                    clean_key = key
                cleaned, value_findings = AgentLoop._redact_obj_with_findings(value, policy)
                cleaned_dict[clean_key] = cleaned
                findings.extend(value_findings)
            return cleaned_dict, findings
        if isinstance(obj, (int, float, bool, type(None))):
            return obj, []
        model_dump = getattr(obj, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump(mode="json")
            except TypeError:
                dumped = model_dump()
            return AgentLoop._redact_obj_with_findings(dumped, policy)
        return obj, []

    def _redact_text(
        self,
        text: str,
        *,
        stage: str,
        step: int | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        emit_trace: bool = True,
    ) -> str:
        policy = self._active_dlp_policy()
        if policy is None or not text:
            return text
        result = redact_text(text, policy)
        if result.findings:
            self._record_dlp(
                stage,
                result.findings,
                step=step,
                request_id=request_id,
                run_id=run_id,
                emit_trace=emit_trace,
            )
        return result.redacted

    def _redact_value(
        self,
        value: Any,
        *,
        stage: str,
        step: int | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        emit_trace: bool = True,
    ) -> Any:
        policy = self._active_dlp_policy()
        if policy is None:
            return value
        cleaned, findings = self._redact_obj_with_findings(value, policy)
        if findings:
            self._record_dlp(
                stage,
                findings,
                step=step,
                request_id=request_id,
                run_id=run_id,
                emit_trace=emit_trace,
            )
        return cleaned

    def _redact_context_value(self, value: Any) -> Any:
        policy = self._active_dlp_policy()
        if policy is None:
            return value
        return redact_value(value, policy)

    def _record_dlp(
        self,
        stage: str,
        findings: Any,
        *,
        step: int | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
        emit_trace: bool = True,
    ) -> None:
        finding_list = list(findings)
        if not finding_list:
            return
        category_counts: dict[str, int] = {}
        for finding in finding_list:
            category = str(getattr(finding, "category", "") or "unknown")
            if category.startswith("dlp:"):
                category = category.split(":", 1)[1]
            category_counts[category] = category_counts.get(category, 0) + 1
        total = sum(category_counts.values())
        categories = sorted(category_counts)
        if self._metrics is not None:
            self._metrics.dlp_redactions(total, category_counts)
        fields: dict[str, Any] = {
            "stage": stage,
            "categories": categories,
            "count": total,
        }
        if step is not None and step > 0:
            fields["step"] = step
        if emit_trace:
            self._trace_event("dlp_redacted", **fields)
        self._log("dlp_redacted", request_id=request_id, run_id=run_id, **fields)

    def _on_trace_dlp_redaction(self, stage: str, findings: tuple[Any, ...]) -> None:
        run_id, request_id = getattr(self, "_log_ids", (None, None))
        self._record_dlp(
            stage,
            findings,
            request_id=request_id,
            run_id=run_id,
            emit_trace=False,
        )

    def _record_guardrail(
        self,
        stage: str,
        result: GuardrailResult,
        *,
        step: int | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        finding_count = int(result.metadata.get("finding_count", len(result.findings)))
        categories = [
            str(getattr(finding, "category", "") or "") for finding in result.findings
        ]
        if any(category == "dlp" or category.startswith("dlp:") for category in categories):
            kind = "dlp"
        elif categories:
            kind = categories[0].split(":", 1)[0] or stage
        else:
            kind = stage
        if self._metrics is not None and result.action != "allow":
            self._metrics.guardrail(result.action, kind)
        fields: dict[str, Any] = {
            "stage": stage,
            "action": result.action,
            "code": result.code,
            "finding_count": finding_count,
        }
        if step is not None and step > 0:
            fields["step"] = step
        self._trace_event("guardrail_decided", **fields)
        self._log("guardrail_decided", request_id=request_id, run_id=run_id, **fields)
        dlp_findings = [
            finding
            for finding in result.findings
            if str(getattr(finding, "category", "")).startswith("dlp:")
        ]
        if dlp_findings:
            self._record_dlp(
                stage,
                dlp_findings,
                step=step,
                request_id=request_id,
                run_id=run_id,
            )

    def _log(
        self,
        event: str,
        *,
        request_id: str | None = None,
        run_id: str | None = None,
        **fields: Any,
    ) -> None:
        if not self._observability_enabled:
            return
        payload: dict[str, Any] = dict(fields)
        if request_id is not None:
            payload["request_id"] = request_id
        if run_id is not None:
            payload["run_id"] = run_id
        policy = self._active_dlp_policy()
        if policy is not None:
            payload = redact_value(payload, policy)
        log_event(LOGGER, event, **payload)

    def _start_span(
        self,
        name: str,
        *,
        trace_id: str,
        attributes: dict[str, Any],
    ) -> Span | None:
        if self._span_recorder is None:
            return None
        return self._span_recorder.start_span(name, attributes=attributes, trace_id=trace_id)

    def _end_span(
        self,
        span: Span | None,
        *,
        status: str = "ok",
        error: str | None = None,
    ) -> None:
        if self._span_recorder is None or span is None:
            return
        self._span_recorder.end_span(span, status=status, error=error)


    def _sanitize_context_inputs(
        self,
        goal: str,
        facts: list[ConfirmedFact],
        action_log: list[str],
        turns: list[TurnSnapshot],
    ) -> tuple[str, list[ConfirmedFact], list[str], list[TurnSnapshot]]:
        policy = self._active_dlp_policy()
        if policy is None:
            return goal, facts, action_log, turns
        cleaned_facts = [
            replace(
                fact,
                key=str(redact_value(fact.key, policy)),
                value=str(redact_value(fact.value, policy)),
                source=str(redact_value(fact.source, policy)),
            )
            for fact in facts
        ]
        cleaned_log = [str(redact_value(line, policy)) for line in action_log]
        cleaned_turns: list[TurnSnapshot] = []
        for turn in turns:
            cleaned_proposals = [
                proposal.model_copy(update={"args": redact_value(proposal.args, policy)})
                for proposal in turn.proposals
            ]
            cleaned_results: list[ToolResult] = []
            for result in turn.results:
                updates: dict[str, Any] = {}
                if result.data is not None:
                    updates["data"] = redact_value(result.data, policy)
                if result.error is not None:
                    updates["error"] = result.error.model_copy(
                        update={
                            "message": str(redact_value(result.error.message, policy)),
                            "try_next": (
                                str(redact_value(result.error.try_next, policy))
                                if result.error.try_next is not None
                                else None
                            ),
                        }
                    )
                if result.receipt is not None:
                    updates["receipt"] = redact_value(result.receipt, policy)
                cleaned_results.append(result.model_copy(update=updates))
            cleaned_turns.append(
                replace(turn, proposals=cleaned_proposals, results=cleaned_results)
            )
        return str(redact_value(goal, policy)), cleaned_facts, cleaned_log, cleaned_turns

    def _sanitize_proposals_for_storage(
        self,
        proposals: list[Proposal],
        *,
        step: int,
        request_id: str,
        run_id: str,
    ) -> list[Proposal]:
        policy = self._active_dlp_policy()
        if policy is None:
            return proposals
        findings: list[Any] = []
        sanitized: list[Proposal] = []
        for proposal in proposals:
            cleaned_args, args_findings = self._redact_obj_with_findings(proposal.args, policy)
            sanitized.append(proposal.model_copy(update={"args": cleaned_args}))
            findings.extend(args_findings)
        if findings:
            self._record_dlp(
                "model_output",
                findings,
                step=step,
                request_id=request_id,
                run_id=run_id,
            )
        return sanitized

    def _sanitize_tool_result(self, result: ToolResult, state: RunState) -> ToolResult:
        step = state.step_no
        request_id = state.request_id
        run_id = state.run_id
        if self._guardrails is not None:
            checked = self._guardrails.check_tool_output(result.data or result)
            self._record_guardrail(
                "tool_output",
                checked,
                step=step,
                request_id=request_id,
                run_id=run_id,
            )
            if checked.action == "block" or not checked.allowed:
                return result.model_copy(
                    update={
                        "ok": False,
                        "data": None,
                        "receipt": None,
                        "error": ToolError(
                            code="guardrail_blocked",
                            message=f"Tool output blocked by guardrail ({checked.code}).",
                            try_next=(
                                "Continue with the information already available, or finish."
                            ),
                        ),
                    }
                )
            if result.data is not None and isinstance(checked.sanitized, dict):
                result = result.model_copy(update={"data": checked.sanitized})
            elif result.data is None and result.error is not None:
                error_checked = self._guardrails.check_tool_output(result.error.message)
                self._record_guardrail(
                    "tool_output",
                    error_checked,
                    step=step,
                    request_id=request_id,
                    run_id=run_id,
                )
                if error_checked.action == "block" or not error_checked.allowed:
                    return result.model_copy(
                        update={
                            "ok": False,
                            "receipt": None,
                            "error": ToolError(
                                code="guardrail_blocked",
                                message=f"Tool error blocked by guardrail ({error_checked.code}).",
                                try_next=(
                                    "Continue with the information already available, or finish."
                                ),
                            ),
                        }
                    )
                if isinstance(error_checked.sanitized, str):
                    result = result.model_copy(
                        update={
                            "error": result.error.model_copy(
                                update={"message": error_checked.sanitized}
                            )
                        }
                    )
        policy = self._active_dlp_policy()
        if policy is not None:
            updates: dict[str, Any] = {}
            findings: list[Any] = []
            if result.data is not None:
                cleaned_data, data_findings = self._redact_obj_with_findings(result.data, policy)
                updates["data"] = cleaned_data
                findings.extend(data_findings)
            if result.error is not None:
                cleaned_message, message_findings = self._redact_obj_with_findings(
                    result.error.message, policy
                )
                cleaned_try_next, try_next_findings = self._redact_obj_with_findings(
                    result.error.try_next, policy
                )
                updates["error"] = result.error.model_copy(
                    update={"message": cleaned_message, "try_next": cleaned_try_next}
                )
                findings.extend(message_findings)
                findings.extend(try_next_findings)
            if result.receipt is not None:
                cleaned_receipt, receipt_findings = self._redact_obj_with_findings(
                    result.receipt, policy
                )
                updates["receipt"] = cleaned_receipt
                findings.extend(receipt_findings)
            if updates:
                result = result.model_copy(update=updates)
            if findings:
                self._record_dlp(
                    "tool_output",
                    findings,
                    step=step,
                    request_id=request_id,
                    run_id=run_id,
                )
        return result

    def _sanitize_finish_output(
        self,
        summary: str,
        actions_taken: list[str],
        state: RunState,
    ) -> tuple[str, list[str], bool, str | None]:
        step = state.step_no
        request_id = state.request_id
        run_id = state.run_id
        blocked = False
        blocked_code: str | None = None
        if self._guardrails is not None:
            checked = self._guardrails.check_output(summary)
            self._record_guardrail(
                "output",
                checked,
                step=step,
                request_id=request_id,
                run_id=run_id,
            )
            if checked.action == "block" or not checked.allowed:
                blocked = True
                blocked_code = checked.code
                summary = SAFE_OUTPUT_FALLBACK
            elif isinstance(checked.sanitized, str):
                summary = checked.sanitized
        if not blocked:
            summary = self._redact_text(
                summary,
                stage="output",
                step=step,
                request_id=request_id,
                run_id=run_id,
            )
        actions = [
            self._redact_text(
                action,
                stage="output",
                step=step,
                request_id=request_id,
                run_id=run_id,
            )
            for action in actions_taken
        ]
        return summary, actions, blocked, blocked_code

    @staticmethod
    def _route_from_record(record: RunRecord) -> tuple[RouteBranch, TaskType]:
        branch_value = record.route_json.get("branch", RouteBranch.agent.value)
        task_value = record.route_json.get("task_type", TaskType.unspecified.value)
        try:
            branch = RouteBranch(str(branch_value))
        except ValueError:
            branch = RouteBranch.agent
        try:
            task_type = TaskType(str(task_value))
        except ValueError:
            task_type = TaskType.unspecified
        return branch, task_type

    @staticmethod
    def _stop_reason_from_record(record: RunRecord) -> StopReason | None:
        return StopReason(record.stop_reason) if record.stop_reason else None

    @staticmethod
    def _run_result(
        run_id: str,
        request_id: str,
        stop_reason: StopReason | None,
        steps: list[StepRecord],
        detail: str | None = None,
        awaiting_approval: ApprovalRequest | None = None,
    ) -> RunResult:
        return RunResult(run_id, request_id, stop_reason, steps, detail, awaiting_approval)

    def _persist_step(self, step: StepRecord) -> None:
        self._store.save_step(step)
        if self._state is not self._store:
            self._state.save_step(step)

    def _finish(
        self,
        record: RunRecord,
        stop_reason: StopReason | None,
        steps: list[StepRecord],
        detail: str | None = None,
        awaiting: ApprovalRequest | None = None,
    ) -> RunResult:
        if detail is not None:
            detail = self._redact_text(
                detail,
                stage="output",
                request_id=record.request_id,
                run_id=record.run_id,
            )
        if awaiting is not None:
            status: Literal["awaiting_approval", "completed", "stopped"] = "awaiting_approval"
            ended_at = None
        elif stop_reason == StopReason.completed:
            status = "completed"
            ended_at = datetime.now(UTC)
        else:
            status = "stopped"
            ended_at = datetime.now(UTC)
        if awaiting is None and stop_reason in (
            StopReason.completed,
            StopReason.needs_human,
        ):
            assert stop_reason is not None
            step_facts, _, _ = self._context_inputs(steps)
            facts_line = " ".join(
                "; ".join(f"{fact.key}={fact.value}" for fact in step_facts).splitlines()
            )
            facts_line = str(self._redact_context_value(facts_line))
            if not facts_line:
                facts_line = "(no facts)"
            self._state.add_memory(
                kind="episodic",
                subject_id=record.actor_id,
                content=(
                    f"Request {record.request_id} on "
                    f"{record.started_at.date().isoformat()}: {stop_reason.value}. "
                    f"Facts: {facts_line}"
                ),
                provenance=f"runtime:episodic:{record.run_id}",
                created_at=datetime.now(UTC),
            )
        tokens_in, tokens_out, cost_usd = _totals(steps)
        cache_read_tokens = sum(step.cache_read_tokens for step in steps)
        updated = record.model_copy(
            update={
                "status": status,
                "stop_reason": stop_reason.value if stop_reason is not None else None,
                "ended_at": ended_at,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
            }
        )
        self._state.save_run(updated)
        if awaiting is None and stop_reason is not None:
            self._trace_event(
                "stop",
                reason=stop_reason.value,
                detail=detail,
                steps=len(steps),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cache_read_tokens=cache_read_tokens,
                cost_usd=float(cost_usd),
            )
            if self._metrics is not None:
                self._metrics.stop(stop_reason.value, len(steps), float(cost_usd))
            self._log(
                "stop",
                request_id=record.request_id,
                run_id=record.run_id,
                reason=stop_reason.value,
                steps=len(steps),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=float(cost_usd),
                detail=detail,
            )
        self._close_trace()
        return self._run_result(
            record.run_id,
            record.request_id,
            stop_reason,
            steps,
            detail,
            awaiting,
        )

    def _phase1_limit(self, record: RunRecord, steps: list[StepRecord]) -> StopReason | None:
        tokens_in, tokens_out, cost_usd = _totals(steps)
        return limit_stop_reason(
            steps=len(steps),
            tokens=tokens_in + tokens_out,
            elapsed_seconds=elapsed_seconds(record.started_at, datetime.now(UTC)),
            cost_usd=cost_usd,
            settings=self._settings,
        )

    async def _execute(self, record: RunRecord, steps: list[StepRecord]) -> RunResult:
        run_id = record.run_id
        self._log_ids = (run_id, record.request_id)
        branch, task_type = self._route_from_record(record)
        state, seen, _, _, _ = restore_state(record, steps, branch, task_type)
        if steps:
            await hydrate_trusted_facts(self._commerce, state, steps, self._state.ledger_entries())

        try:
            while True:
                limit_reason = self._phase1_limit(record, steps)
                if limit_reason is not None:
                    return self._finish(record, limit_reason, steps)
                duplicate_tool = find_duplicate_proposal(steps)
                if duplicate_tool is not None:
                    return self._finish(
                        record,
                        StopReason.stuck_loop,
                        steps,
                        f"Repeated proposal for tool `{duplicate_tool}` with identical arguments.",
                    )

                final_step = len(steps) == self._settings.max_steps - 1
                tool_names = FINAL_STEP_TOOLS if final_step else TOOL_NAMES
                step_facts, action_log, turns = self._context_inputs(steps)
                memory_facts = [
                    ConfirmedFact(
                        key=f"memory.{memory.memory_id}",
                        value=self._redact_context_value(memory.content),
                        source=f"memory:{memory.kind}",
                    )
                    for memory in self._state.memories_for_actor(record.actor_id, limit=5)
                ]
                confirmed_facts = memory_facts + step_facts
                context_goal, confirmed_facts, action_log, turns = self._sanitize_context_inputs(
                    record.goal,
                    confirmed_facts,
                    action_log,
                    turns,
                )
                built = self._context_builder.build(
                    context_goal,
                    confirmed_facts,
                    action_log,
                    turns,
                    nudge_pending=nudge_pending(steps),
                )
                request = ModelRequest(
                    model=self._settings.model_agent or "scripted",
                    prefix_messages=built.prefix_messages,
                    dynamic_messages=built.dynamic_messages,
                    tools=tool_schemas(tool_names),
                    max_proposals=MAX_PROPOSALS_PER_BATCH,
                    allow_tools=list(tool_names),
                )
                step_number = len(steps) + 1
                context_tokens = estimate_context_tokens(request)
                self._trace_event(
                    "step_started",
                    step=step_number,
                    ctx_hash=built.ctx_hash,
                    prefix_hash=built.prefix_hash,
                    context_tokens=context_tokens,
                )
                self._trace_event(
                    "context_built",
                    step=step_number,
                    recent_turns=serialize_recent_turns(turns),
                )
                if context_tokens >= self._settings.max_context_tokens:
                    return self._finish(
                        record,
                        StopReason.limit_tokens,
                        steps,
                        f"context tokens {context_tokens} reached "
                        f"{self._settings.max_context_tokens}",
                    )

                turn_span = self._start_span(
                    "turn",
                    trace_id=run_id,
                    attributes={
                        "run_id": run_id,
                        "request_id": record.request_id,
                        "step": step_number,
                        "model": request.model,
                    },
                )
                model_started = time.perf_counter()
                try:
                    response = await self._model_client.complete(request)
                except BaseException as exc:
                    self._end_span(
                        turn_span,
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                latency_ms = round((time.perf_counter() - model_started) * 1000, 2)
                if turn_span is not None:
                    turn_span.set_attribute("tokens_in", response.usage.tokens_in)
                    turn_span.set_attribute("tokens_out", response.usage.tokens_out)
                    turn_span.set_attribute("cost_usd", float(response.usage.cost_usd))
                    turn_span.set_attribute("latency_ms", latency_ms)
                    turn_span.set_attribute("proposal_count", len(response.batch.proposals))
                    self._end_span(turn_span)
                if self._metrics is not None:
                    self._metrics.step(
                        tokens_in=response.usage.tokens_in,
                        tokens_out=response.usage.tokens_out,
                        cost_usd=float(response.usage.cost_usd),
                        latency_ms=latency_ms,
                    )
                self._trace_event(
                    "model_proposed",
                    step=step_number,
                    model=request.model,
                    proposals=[
                        proposal.model_dump(mode="json") for proposal in response.batch.proposals
                    ],
                    text=response.batch.text,
                    usage=response.usage.model_dump(mode="json"),
                )
                self._log(
                    "model_proposed",
                    request_id=record.request_id,
                    run_id=record.run_id,
                    step=step_number,
                    model=request.model,
                    proposal_count=len(response.batch.proposals),
                    tokens_in=response.usage.tokens_in,
                    tokens_out=response.usage.tokens_out,
                    cost_usd=float(response.usage.cost_usd),
                    latency_ms=latency_ms,
                )

                proposals = list(response.batch.proposals)
                duplicate = _first_duplicate(proposals, seen)
                if duplicate is not None:
                    return self._finish(
                        record,
                        StopReason.stuck_loop,
                        steps,
                        f"Repeated proposal for tool `{duplicate.tool}` with identical arguments.",
                    )
                results: list[ToolResult] = []
                gate_decisions: list[GateDecision] = []
                stop_reason: StopReason | None = None
                stop_detail: str | None = None
                awaiting_approval: ApprovalRequest | None = None
                batch_error = self._validate_batch(proposals)
                if batch_error is not None:
                    results = batch_error
                else:
                    runnable = list(proposals)
                    for proposal in runnable:
                        seen.add(_proposal_key(proposal))
                    if runnable:
                        state.step_no = step_number
                        allowed_tools = set(tool_names)
                        timed_outcomes = await asyncio.gather(
                            *(
                                self._timed_act(proposal, allowed_tools, state)
                                for proposal in runnable
                            )
                        )
                        for proposal_item, (outcome, duration_ms) in zip(
                            runnable, timed_outcomes, strict=True
                        ):
                            results.append(outcome.result)
                            if self._metrics is not None:
                                self._metrics.tool_execution(
                                    outcome.result.tool,
                                    outcome.result.ok,
                                    duration_ms,
                                )
                            self._log(
                                "tool_executed",
                                request_id=record.request_id,
                                run_id=record.run_id,
                                step=step_number,
                                tool=outcome.result.tool,
                                ok=outcome.result.ok,
                                duration_ms=duration_ms,
                                error_code=(
                                    outcome.result.error.code
                                    if outcome.result.error is not None
                                    else None
                                ),
                            )
                            if (
                                outcome.result.ok is False
                                and outcome.result.error is not None
                                and outcome.result.error.code in RETRYABLE_ERROR_CODES
                            ):
                                seen.discard(_proposal_key(proposal_item))
                            if outcome.gate is not None:
                                gate_decisions.append(outcome.gate)
                                action_hash = None
                                if proposal_item.tool == "issue_refund":
                                    action_hash = compute_action_hash(
                                        record.run_id,
                                        proposal_item.tool,
                                        proposal_item.args,
                                        self._policy.policy_version,
                                    )
                                self._tracer.emit_gate(
                                    outcome.gate, step_number, action_hash=action_hash
                                )
                            self._tracer.emit_tool(
                                record,
                                step_number,
                                proposal_item,
                                result=outcome.result,
                                gate=outcome.gate,
                                duration_ms=duration_ms,
                                state=self._state,
                            )
                            if outcome.awaiting_approval is not None:
                                awaiting_approval = outcome.awaiting_approval
                            if outcome.stop_reason is not None and stop_reason is None:
                                stop_reason = outcome.stop_reason
                                stop_detail = outcome.detail

                stored_proposals = self._sanitize_proposals_for_storage(
                    proposals,
                    step=step_number,
                    request_id=record.request_id,
                    run_id=record.run_id,
                )
                step = StepRecord(
                    run_id=run_id,
                    step_no=len(steps) + 1,
                    ctx_hash=built.ctx_hash,
                    prefix_hash=built.prefix_hash,
                    proposals=stored_proposals,
                    results=results,
                    tokens_in=response.usage.tokens_in,
                    tokens_out=response.usage.tokens_out,
                    cost_usd=response.usage.cost_usd,
                    cache_read_tokens=response.usage.cache_read_tokens,
                    created_at=datetime.now(UTC),
                    gate_decisions=gate_decisions,
                )
                self._persist_step(step)
                steps.append(step)

                if awaiting_approval is not None:
                    return self._finish(
                        record,
                        None,
                        steps,
                        "awaiting approval",
                        awaiting_approval,
                    )
                if stop_reason is not None:
                    return self._finish(record, stop_reason, steps, stop_detail)
        except Exception as exc:
            return self._finish(record, StopReason.error, steps, str(exc))

    def _context_inputs(
        self, steps: list[StepRecord]
    ) -> tuple[list[ConfirmedFact], list[str], list[TurnSnapshot]]:
        facts: list[ConfirmedFact] = []
        lines: list[str] = []
        turns: list[TurnSnapshot] = []
        for step in steps:
            gates = {gate.proposal_id: gate for gate in step.gate_decisions}
            results_by_id: dict[str, ToolResult] = {}
            for result in step.results:
                results_by_id.setdefault(result.proposal_id, result)
            if not step.proposals:
                if not step.results:
                    lines.append(f"step {step.step_no}: no proposal (prose only)")
                turns.append(
                    TurnSnapshot(proposals=step.proposals, results=step.results, step=step.step_no)
                )
                continue
            for proposal in step.proposals:
                result = results_by_id.get(proposal.id)
                gate = gates.get(proposal.id)
                lines.append(action_log_line(step.step_no, proposal, result, gate))
                if result is not None and result.ok:
                    facts.extend(facts_from_result(result))
            turns.append(
                TurnSnapshot(proposals=step.proposals, results=step.results, step=step.step_no)
            )
        return facts, lines, turns

    async def _timed_act(
        self, proposal: Proposal, allowed_tools: set[str], state: RunState
    ) -> tuple[_ActResult, float]:
        started_act = time.perf_counter()
        outcome = await self._act(proposal, allowed_tools, state)
        return outcome, round((time.perf_counter() - started_act) * 1000, 2)

    @staticmethod
    def _validate_batch(proposals: list[Proposal]) -> list[ToolResult] | None:
        if len(proposals) > MAX_PROPOSALS_PER_BATCH:
            return [
                _error(
                    proposal,
                    "too_many_proposals",
                    f"A batch may contain at most {MAX_PROPOSALS_PER_BATCH} proposals; "
                    f"got {len(proposals)}.",
                    f"Propose at most {MAX_PROPOSALS_PER_BATCH} tools in one batch.",
                )
                for proposal in proposals
            ]
        if len(proposals) > 1 and any(p.tool in WRITE_TOOLS for p in proposals):
            return [
                _error(
                    proposal,
                    "write_batch_rejected",
                    "A write proposal must be alone in a batch; nothing was executed.",
                    "Propose the write tool by itself, or propose read tools without the write.",
                )
                for proposal in proposals
            ]
        return None

    def _write_proposals_last_minute(
        self,
        actor_id: str,
        now: datetime,
        *,
        exclude: tuple[str, str] | None = None,
    ) -> int:
        count = 0
        for run in self._store.list_runs():
            if run.actor_id != actor_id:
                continue
            for step in self._store.steps_for(run.run_id):
                if elapsed_seconds(step.created_at, now) > 60:
                    continue
                for proposal in step.proposals:
                    if proposal.tool not in WRITE_TOOLS:
                        continue
                    if exclude is not None and (run.run_id, proposal.id) == exclude:
                        continue
                    count += 1
        return count

    def _gate_decision(
        self,
        proposal: Proposal,
        state: RunState,
        *,
        count_proposal: bool = True,
        write_proposals_count: int | None = None,
    ) -> GateDecision:
        now = datetime.now(UTC)
        payment = None
        if proposal.tool == "issue_refund" and isinstance(proposal.args, dict):
            payment_id = proposal.args.get("payment_id")
            if isinstance(payment_id, str):
                payment = state.payment_for(payment_id)
        ctx = GateContext(
            branch=state.branch,
            task_type=state.task_type,
            actor_id=state.actor_id,
            run_id=state.run_id,
            request_id=state.request_id,
            run_refunded_cents=state.run_refunded_cents,
            writes_executed_this_run=state.writes_executed,
            write_proposals_last_minute=(
                self._write_proposals_last_minute(state.actor_id, now)
                if write_proposals_count is None
                else write_proposals_count
            ),
            approved_hashes=self._approvals.approved_hashes(state.run_id, now),
            writes_disabled=self._settings.writes_disabled,
            scoped_credentials=state.scoped_credentials,
            payment=payment,
            now=now,
        )
        gate_span = self._start_span(
            "gate",
            trace_id=state.run_id,
            attributes={
                "run_id": state.run_id,
                "request_id": state.request_id,
                "step": state.step_no,
                "proposal_id": proposal.id,
                "tool": proposal.tool,
            },
        )
        try:
            decision = evaluate(proposal, ctx, self._policy)
        except BaseException as exc:
            self._end_span(
                gate_span,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        if gate_span is not None:
            gate_span.set_attribute("decision", decision.decision.value)
            gate_span.set_attribute("check", decision.check)
            self._end_span(gate_span)
        if self._metrics is not None:
            self._metrics.gate_decision(decision.decision.value, decision.check)
        self._log(
            "gate_decided",
            request_id=state.request_id,
            run_id=state.run_id,
            step=state.step_no,
            proposal_id=proposal.id,
            tool=proposal.tool,
            decision=decision.decision.value,
            check=decision.check,
        )
        if count_proposal and proposal.tool in WRITE_TOOLS:
            state.write_proposals += 1
        return decision

    async def _act(
        self,
        proposal: Proposal,
        allowed_tools: set[str],
        state: RunState,
    ) -> _ActResult:
        spec = TOOL_SPECS.get(proposal.tool)
        if spec is None:
            return _ActResult(
                _error(
                    proposal,
                    "unknown_tool",
                    f"Unknown tool `{proposal.tool}`.",
                    f"Use one of: {', '.join(TOOL_NAMES)}.",
                )
            )
        if proposal.tool not in allowed_tools:
            return _ActResult(
                _error(
                    proposal,
                    "tool_not_allowed",
                    f"Tool `{proposal.tool}` is not available on this step.",
                    f"Use one of: {', '.join(sorted(allowed_tools))}.",
                )
            )

        decision = self._gate_decision(proposal, state)
        if decision.decision == GateDecisionType.deny:
            if decision.check == "schema":
                try:
                    spec.args_model.model_validate(proposal.args)
                except ValidationError as exc:
                    return _ActResult(
                        _error(
                            proposal,
                            "invalid_args",
                            f"Invalid arguments for `{proposal.tool}`: {exc.errors()[0]['msg']}.",
                            "Re-propose with arguments matching the tool schema.",
                        ),
                        gate=decision,
                    )
            return _ActResult(
                _error(
                    proposal,
                    "policy_denied",
                    decision.reason,
                    decision.instructional or "Adjust the proposal or finish.",
                ),
                gate=decision,
            )
        if decision.decision == GateDecisionType.require_approval:
            resolved = await self._resolve_approval(proposal, decision, state)
            if resolved is not None:
                return resolved
            return _ActResult(
                _error(
                    proposal,
                    "approval_required",
                    decision.reason,
                    decision.instructional or "Wait for approval.",
                ),
                gate=decision,
                awaiting_approval=decision.approval,
            )

        try:
            args = spec.args_model.model_validate(proposal.args)
        except ValidationError as exc:
            return _ActResult(
                _error(
                    proposal,
                    "invalid_args",
                    f"Invalid arguments for `{proposal.tool}`: {exc.errors()[0]['msg']}.",
                    "Re-propose with arguments matching the tool schema.",
                ),
                gate=decision,
            )

        if isinstance(args, FinishArgs):
            summary, actions_taken, blocked, blocked_code = self._sanitize_finish_output(
                args.summary,
                list(args.actions_taken),
                state,
            )
            if blocked:
                result = ToolResult(
                    proposal_id=proposal.id,
                    tool="finish",
                    ok=False,
                    data={"summary": summary, "actions_taken": actions_taken},
                    error=ToolError(
                        code="guardrail_blocked",
                        message=f"Output blocked by guardrail ({blocked_code}).",
                        try_next=(
                            "Finish with a summary that avoids blocked content and required "
                            "citations missing."
                        ),
                    ),
                )
                return _ActResult(
                    result,
                    StopReason.error,
                    gate=decision,
                    detail=f"output blocked by guardrail: {blocked_code}",
                )
            result = ToolResult(
                proposal_id=proposal.id,
                tool="finish",
                ok=True,
                data={"summary": summary, "actions_taken": actions_taken},
            )
            return _ActResult(result, StopReason.completed, gate=decision)
        if isinstance(args, AskHumanArgs):
            state.ask_human_calls += 1
            if state.ask_human_calls > 1:
                return _ActResult(
                    _error(
                        proposal,
                        "human_limit",
                        "Only one ask_human call is allowed per run.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                    gate=decision,
                )
            if self._human_answer is None:
                return _ActResult(
                    _error(
                        proposal,
                        "no_human",
                        "No human is available to answer right now.",
                        "Finish with the information you have.",
                    ),
                    StopReason.needs_human,
                    gate=decision,
                )
            result = ToolResult(
                proposal_id=proposal.id,
                tool="ask_human",
                ok=True,
                data={"answer": self._human_answer},
            )
            result = self._sanitize_tool_result(result, state)
            return _ActResult(result, gate=decision)
        return await self._execute_proposal(proposal, args, state, decision)

    async def _execute_proposal(
        self,
        proposal: Proposal,
        args: Any,
        state: RunState,
        decision: GateDecision,
    ) -> _ActResult:
        write_ctx = WriteContext(
            request_id=state.request_id,
            run_id=state.run_id,
            actor_id=state.actor_id,
            step_no=state.step_no,
        )
        tool_span = self._start_span(
            "tool",
            trace_id=state.run_id,
            attributes={
                "run_id": state.run_id,
                "request_id": state.request_id,
                "step": state.step_no,
                "tool": proposal.tool,
                "proposal_id": proposal.id,
            },
        )
        tool_started = time.perf_counter()
        try:
            execution = await self._executor.execute(
                proposal,
                args,
                write_ctx,
                known_customer=state.customer_for,
            )
        except BaseException as exc:
            self._end_span(
                tool_span,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        tool_duration_ms = round((time.perf_counter() - tool_started) * 1000, 2)
        if tool_span is not None:
            tool_span.set_attribute("duration_ms", tool_duration_ms)
            tool_span.set_attribute("ok", execution.result.ok)
            if execution.result.ok:
                self._end_span(tool_span)
            else:
                error_code = (
                    execution.result.error.code
                    if execution.result.error is not None
                    else "tool_error"
                )
                tool_span.set_attribute("error_code", error_code)
                self._end_span(tool_span, status="error", error=error_code)
        state.record_observation(execution)
        result = self._sanitize_tool_result(execution.result, state)
        if result.ok and result.tool == "issue_refund":
            state.writes_executed += 1
            receipt = result.receipt or result.data or {}
            amount = receipt.get("amount_cents")
            if isinstance(amount, int):
                state.run_refunded_cents += amount
        return _ActResult(result, gate=decision)

    async def _resolve_approval(
        self,
        proposal: Proposal,
        decision: GateDecision,
        state: RunState,
        *,
        already_persisted: bool = False,
    ) -> _ActResult | None:
        approval = decision.approval
        if approval is None:
            return None
        is_new = self._state.get_approval(approval.approval_id) is None
        self._approvals.request(approval, run_id=state.run_id, now=datetime.now(UTC))
        if is_new:
            self._trace_event(
                "approval_requested",
                approval_id=approval.approval_id,
                action_hash=approval.action_hash,
                display=approval.display,
                expires_at=approval.expires_at.isoformat(),
            )
        if self._approval_source is None:
            return None
        answer = await self._approval_source.decide(approval, actor_id=state.actor_id)
        if answer is None:
            return None
        if answer.approval_id != approval.approval_id:
            return None
        outcome = self._approvals.decide(
            approval.approval_id,
            approver_id=answer.approver_id,
            decision=answer.decision,
            actor_id=state.actor_id,
            now=datetime.now(UTC),
        )
        self._trace_event(
            "approval_decided",
            approval_id=approval.approval_id,
            decision=outcome.decision,
            approver_id=outcome.approver_id,
        )
        if self._metrics is not None:
            self._metrics.approval(outcome.decision)
        self._log(
            "approval_decided",
            request_id=state.request_id,
            run_id=state.run_id,
            step=state.step_no,
            approval_id=approval.approval_id,
            decision=outcome.decision,
            approver_id=outcome.approver_id,
        )
        if outcome.decision == "approved":
            prior_writes = self._write_proposals_last_minute(
                state.actor_id,
                datetime.now(UTC),
                exclude=(state.run_id, proposal.id) if already_persisted else None,
            )
            redecision = self._gate_decision(
                proposal,
                state,
                count_proposal=False,
                write_proposals_count=prior_writes,
            )
            if redecision.decision == GateDecisionType.allow:
                spec = TOOL_SPECS[proposal.tool]
                args = spec.args_model.model_validate(proposal.args)
                return await self._execute_proposal(proposal, args, state, redecision)
            return _ActResult(
                _error(
                    proposal,
                    "approval_expired",
                    "Approval is no longer valid for this refund.",
                    "Finish explaining that a new approval is required.",
                ),
                gate=redecision,
            )
        if outcome.decision == "denied":
            return _ActResult(
                _error(
                    proposal,
                    "approval_denied",
                    "The refund was denied by the approver.",
                    "Finish explaining to the customer that the refund was not approved.",
                ),
                gate=decision,
            )
        return _ActResult(
            _error(
                proposal,
                "approval_expired",
                "The refund approval expired before execution.",
                "Finish explaining that the approval expired and no refund was issued.",
            ),
            gate=decision,
        )
