from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from ras_contracts import ApprovalRequest, Proposal, RouteBranch, StopReason, TaskType
from ras_state import RunRecord, StepRecord
from ras_tools import WRITE_TOOLS, ToolExecution

from .gate import PaymentSnapshot, scoped_credentials_for

if TYPE_CHECKING:
    from .loop import AgentLoop, RunResult

RETRYABLE_ERROR_CODES = frozenset({"timeout", "in_progress", "tool_error"})


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def elapsed_seconds(started_at: datetime | None, now: datetime) -> float:
    if started_at is None:
        return 0.0
    return max(0.0, (_as_utc(now) - _as_utc(started_at)).total_seconds())


def find_duplicate_proposal(steps: Sequence[StepRecord]) -> str | None:
    seen: set[tuple[str, str]] = set()
    for step in steps:
        retryable_ids = {
            result.proposal_id
            for result in step.results
            if result.ok is False
            and result.error is not None
            and result.error.code in RETRYABLE_ERROR_CODES
        }
        for proposal in step.proposals:
            if proposal.id in retryable_ids:
                continue
            key = (proposal.tool, _canonical_args(proposal.args))
            if key in seen:
                return proposal.tool
            seen.add(key)
    return None


def _snapshot_from_payment(
    order_id: str,
    customer_id: str,
    payment: dict[str, Any],
) -> PaymentSnapshot | None:
    payment_id = str(payment.get("payment_id", ""))
    if not payment_id:
        return None
    return PaymentSnapshot(
        payment_id=payment_id,
        order_id=order_id,
        customer_id=customer_id,
        amount_cents=int(payment.get("amount_cents", 0)),
        refunded_cents=int(payment.get("refunded_cents", 0)),
    )


def _totals(steps: list[StepRecord]) -> tuple[int, int, Decimal]:
    tokens_in = sum(step.tokens_in for step in steps)
    tokens_out = sum(step.tokens_out for step in steps)
    cost_usd = sum((step.cost_usd for step in steps), Decimal("0"))
    return tokens_in, tokens_out, cost_usd


@dataclass
class RunState:
    run_id: str
    request_id: str
    actor_id: str
    branch: RouteBranch
    task_type: TaskType
    ask_human_calls: int = 0
    known_customers: dict[str, str] = field(default_factory=dict)
    known_payments: dict[str, PaymentSnapshot] = field(default_factory=dict)
    write_proposals: int = 0
    writes_executed: int = 0
    run_refunded_cents: int = 0
    step_no: int = 0
    scoped_credentials: tuple[str, ...] = ()
    started_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.scoped_credentials:
            self.scoped_credentials = scoped_credentials_for(self.branch, self.task_type)

    def customer_for(self, order_id: str) -> str:
        return self.known_customers.get(order_id, "")

    def record_observation(self, execution: ToolExecution) -> None:
        if execution.observed_order is not None:
            order = execution.observed_order
            if order.customer_id:
                self.known_customers[order.order_id] = order.customer_id
        payments = execution.observed_payments
        if payments is not None:
            self.record_payments(payments.order_id, payments.customer_id, payments.payments)

    def record_payments(
        self,
        order_id: str,
        customer_id: str,
        payments: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    ) -> None:
        for payment in payments:
            snapshot = _snapshot_from_payment(order_id, customer_id, payment)
            if snapshot is not None:
                self.known_payments[snapshot.payment_id] = snapshot

    def payment_for(self, payment_id: str) -> PaymentSnapshot | None:
        return self.known_payments.get(payment_id)


def restore_state(
    record: RunRecord,
    steps: list[StepRecord],
    branch: RouteBranch,
    task_type: TaskType,
) -> tuple[RunState, set[tuple[str, str]], int, int, Decimal]:
    state = RunState(
        run_id=record.run_id,
        request_id=record.request_id,
        actor_id=record.actor_id,
        branch=branch,
        task_type=task_type,
        started_at=record.started_at,
    )
    seen: set[tuple[str, str]] = set()
    for step in steps:
        for proposal in step.proposals:
            key = (proposal.tool, _canonical_args(proposal.args))
            seen.add(key)
            if proposal.tool in WRITE_TOOLS:
                state.write_proposals += 1
            if proposal.tool == "ask_human":
                state.ask_human_calls += 1
        for result_item in step.results:
            if (
                result_item.ok is False
                and result_item.error is not None
                and result_item.error.code in RETRYABLE_ERROR_CODES
            ):
                for proposal in step.proposals:
                    if proposal.id == result_item.proposal_id:
                        seen.discard((proposal.tool, _canonical_args(proposal.args)))
            if not result_item.ok or result_item.data is None:
                continue
            if result_item.tool == "issue_refund":
                state.writes_executed += 1
                receipt = result_item.receipt or result_item.data or {}
                amount = receipt.get("amount_cents")
                if isinstance(amount, int):
                    state.run_refunded_cents += amount
    tokens_in, tokens_out, cost_usd = _totals(steps)
    return state, seen, tokens_in, tokens_out, cost_usd


async def hydrate_trusted_facts(
    commerce: Any,
    state: RunState,
    steps: list[StepRecord],
    ledger_entries: Sequence[Any] = (),
) -> None:
    results_by_proposal = {
        (step.step_no, result.proposal_id): result for step in steps for result in step.results
    }
    reserved: dict[str, int] = {}
    for entry in ledger_entries:
        if entry.status in ("pending", "succeeded") and isinstance(entry.amount_cents, int):
            reserved[entry.target_id] = reserved.get(entry.target_id, 0) + entry.amount_cents
    for step in steps:
        for proposal in step.proposals:
            result = results_by_proposal.get((step.step_no, proposal.id))
            if result is None or not result.ok or not isinstance(proposal.args, dict):
                continue
            order_id = proposal.args.get("order_id")
            if not isinstance(order_id, str) or not order_id:
                continue
            if proposal.tool == "lookup_order":
                try:
                    order = await commerce.lookup_order(order_id)
                except Exception:
                    continue
                if isinstance(order, dict):
                    customer_id = str(order.get("customer_id", ""))
                    if customer_id:
                        state.known_customers[order_id] = customer_id
            elif proposal.tool == "list_payments":
                try:
                    payments = await commerce.list_payments(order_id)
                except Exception:
                    continue
                customer_id = state.customer_for(order_id)
                if not customer_id:
                    try:
                        order = await commerce.lookup_order(order_id)
                    except Exception:
                        order = None
                    if isinstance(order, dict):
                        customer_id = str(order.get("customer_id", ""))
                        if customer_id:
                            state.known_customers[order_id] = customer_id
                if isinstance(payments, list):
                    adjusted = []
                    for payment in payments:
                        if not isinstance(payment, dict):
                            continue
                        payment_id = str(payment.get("payment_id", ""))
                        amount = reserved.get(payment_id, 0)
                        if amount:
                            refunded = int(payment.get("refunded_cents", 0))
                            payment = {
                                **payment,
                                "refunded_cents": max(0, refunded - amount),
                            }
                        adjusted.append(payment)
                    state.record_payments(order_id, customer_id, adjusted)


def _canonical_args(args: dict[str, Any]) -> str:
    return json.dumps(args, sort_keys=True, default=str)


def nudge_pending(steps: list[StepRecord]) -> bool:
    prose_steps = [step for step in steps if not step.proposals and not step.results]
    if not prose_steps:
        return False
    return steps[-1].step_no == prose_steps[-1].step_no and len(prose_steps) == 1


def pending_approval(
    record: RunRecord,
    steps: list[StepRecord],
) -> ApprovalRequest | None:
    del record
    for step in reversed(steps):
        for gate in reversed(step.gate_decisions):
            if gate.approval is not None and gate.decision.value == "require_approval":
                return gate.approval
    return None


def pending_approval_proposal(steps: list[StepRecord]) -> Proposal | None:
    if not steps:
        return None
    last_step = steps[-1]
    approval_ids = {
        gate.proposal_id for gate in last_step.gate_decisions if gate.approval is not None
    }
    for proposal in reversed(last_step.proposals):
        if proposal.id in approval_ids:
            return proposal
    return None


_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)bearer\s+\S+"),
    re.compile(r"(?i)(api[_-]?key|password|secret)\s*[=:]\s*\S+"),
)


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value
        for pattern in _SECRET_PATTERNS:
            cleaned = pattern.sub("[redacted]", cleaned)
        return cleaned
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def serialize_recent_turns(
    turns: list[Any],
) -> list[dict[str, Any]]:
    from ras_evals import MAX_RECENT_TURNS

    recent = turns[-MAX_RECENT_TURNS:]
    payload: list[dict[str, Any]] = []
    for turn in recent:
        payload.append(
            _redact(
                {
                    "step": getattr(turn, "step", None),
                    "proposals": [proposal.model_dump(mode="json") for proposal in turn.proposals],
                    "results": [result.model_dump(mode="json") for result in turn.results],
                }
            )
        )
    return payload


async def resume_run(loop: AgentLoop, record: RunRecord) -> RunResult:
    steps = loop._state.steps_for(record.run_id)
    loop._set_log_ids(record.run_id, record.request_id)
    if record.status in ("completed", "stopped"):
        stop_reason = loop._stop_reason_from_record(record)
        return loop._run_result(record.run_id, record.request_id, stop_reason, steps)
    if record.status == "awaiting_approval":
        if elapsed_seconds(record.started_at, datetime.now(UTC)) >= loop._settings.max_wall_seconds:
            loop._open_trace(record.run_id)
            return loop._finish(record, StopReason.limit_time, steps)
        pending = pending_approval(record, steps)
        if loop._approval_source is None or pending is None:
            return loop._run_result(
                record.run_id,
                record.request_id,
                None,
                steps,
                "awaiting approval",
                pending,
            )
        proposal = pending_approval_proposal(steps)
        if proposal is None or not steps:
            loop._open_trace(record.run_id)
            return await loop._execute(record, steps)
        last_step = steps[-1]
        gate_decision = next(
            (
                gate
                for gate in last_step.gate_decisions
                if gate.proposal_id == proposal.id and gate.approval is not None
            ),
            None,
        )
        if gate_decision is None:
            loop._open_trace(record.run_id)
            return await loop._execute(record, steps)
        limit_reason = loop._phase1_limit(record, steps)
        if limit_reason is not None:
            loop._open_trace(record.run_id)
            return loop._finish(record, limit_reason, steps)
        branch, task_type = loop._route_from_record(record)
        state, _, _, _, _ = restore_state(record, steps[:-1], branch, task_type)
        await hydrate_trusted_facts(loop._commerce, state, steps[:-1], loop._state.ledger_entries())
        if proposal.tool in WRITE_TOOLS:
            state.write_proposals += 1
        resolved = await loop._resolve_approval(
            proposal, gate_decision, state, already_persisted=True
        )
        if resolved is None:
            return loop._run_result(
                record.run_id,
                record.request_id,
                None,
                steps,
                "awaiting approval",
                pending,
            )
        new_gate = resolved.gate if resolved.gate is not None else gate_decision
        updated_step = last_step.model_copy(
            update={
                "results": [resolved.result],
                "gate_decisions": [new_gate],
            }
        )
        loop._persist_step(updated_step)
        updated_steps = [*steps[:-1], updated_step]
        resumed_record = record.model_copy(update={"status": "running"})
        loop._state.save_run(resumed_record)
        loop._open_trace(record.run_id)
        return await loop._execute(resumed_record, updated_steps)
    loop._open_trace(record.run_id)
    return await loop._execute(record, steps)
