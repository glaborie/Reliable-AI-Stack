from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ras_contracts import GateDecision, Proposal, RouteBranch, TaskType
from ras_evals.tracing import TraceWriter, sanitize_result_summary
from ras_state import RunRecord, StateStore, derive_idempotency_key
from ras_tools import result_summary, tool_credential

from .dlp import DLPPolicy, redact_value_with_findings

if TYPE_CHECKING:
    from .events import EventSink


class RunTracer:
    def __init__(
        self,
        trace_dir: str | Path,
        sink: EventSink | None = None,
        *,
        dlp_policy: DLPPolicy | None = None,
        on_dlp_redaction: Callable[[str, tuple[Any, ...]], None] | None = None,
    ) -> None:
        self._trace_dir = trace_dir
        self._sink = sink
        self._dlp_policy = dlp_policy
        self._on_dlp_redaction = on_dlp_redaction
        self._trace: ContextVar[TraceWriter | None] = ContextVar(
            "ras_run_tracer_trace", default=None
        )

    def open(self, run_id: str) -> None:
        self.close()
        self._trace.set(TraceWriter(self._trace_dir, run_id))

    def close(self) -> None:
        writer = self._trace.get()
        if writer is not None:
            writer.close()
            self._trace.set(None)

    def emit(self, event: str, **fields: Any) -> None:
        writer = self._trace.get()
        if writer is None:
            return
        policy = self._dlp_policy
        if policy is None or not policy.enabled:
            writer.emit(event, **fields)
            return
        redacted, findings = redact_value_with_findings(fields, policy)
        if event == "tool_executed" and isinstance(redacted.get("result_summary"), str):
            redacted["result_summary"] = redacted["result_summary"][:200]
        writer.emit(event, **redacted)
        if not findings or event == "dlp_redacted":
            return
        categories = sorted({str(finding.category) for finding in findings})
        dlp_fields: dict[str, Any] = {
            "stage": "trace",
            "categories": categories,
            "count": len(findings),
            "source_event": event,
        }
        step = redacted.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            dlp_fields["step"] = step
        writer.emit("dlp_redacted", **dlp_fields)
        if self._on_dlp_redaction is not None:
            self._on_dlp_redaction("trace", tuple(findings))

    def emit_run_started(
        self,
        record: RunRecord,
        *,
        mode: str,
        scoped_credentials: tuple[str, ...],
    ) -> None:
        route = record.route_json
        self.emit(
            "run_started",
            request_id=record.request_id,
            actor_id=record.actor_id,
            goal=record.goal,
            mode=mode,
            route=route,
            scoped_credentials=list(scoped_credentials),
        )
        self.emit(
            "route_decided",
            branch=str(route.get("branch", RouteBranch.agent.value)),
            task_type=str(route.get("task_type", TaskType.unspecified.value)),
            method=str(route.get("method", "rule")),
            rule_id=route.get("rule_id"),
            confidence=float(route.get("confidence", 1.0)),
            latency_ms=float(route.get("latency_ms", 0.0)),
        )

    def emit_gate(
        self,
        decision: GateDecision,
        step_no: int,
        *,
        action_hash: str | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "step": step_no,
            "proposal_id": decision.proposal_id,
            "decision": decision.decision.value,
            "check": decision.check,
            "reason": decision.reason,
        }
        resolved_hash = (
            decision.approval.action_hash if decision.approval is not None else action_hash
        )
        if resolved_hash is not None:
            fields["action_hash"] = resolved_hash
        if self._sink is not None:
            self._sink.emit({"event": "gate_decided", **fields})
        self.emit("gate_decided", **fields)

    def emit_tool(
        self,
        record: RunRecord,
        step_no: int,
        proposal: Proposal,
        *,
        result: Any,
        gate: GateDecision | None,
        duration_ms: float,
        state: StateStore,
    ) -> None:
        fields: dict[str, Any] = {
            "step": step_no,
            "proposal_id": result.proposal_id,
            "tool": result.tool,
            "ok": result.ok,
            "truncated": result.truncated,
            "duration_ms": duration_ms,
            "result_summary": sanitize_result_summary(result_summary(result, gate)),
        }
        credential = tool_credential(result.tool)
        allowed = gate is None or gate.decision.value == "allow"
        if credential is not None and allowed:
            fields["credential"] = credential
        if result.tool == "issue_refund" and isinstance(proposal.args, dict):
            payment_id = proposal.args.get("payment_id")
            amount_cents = proposal.args.get("amount_cents")
            if (
                isinstance(payment_id, str)
                and isinstance(amount_cents, int)
                and not isinstance(amount_cents, bool)
            ):
                key = derive_idempotency_key(record.request_id, payment_id, amount_cents)
                entry = state.get_ledger(key)
                if entry is not None:
                    fields["ledger_status"] = entry.status
        self.emit("tool_executed", **fields)
