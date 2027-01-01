from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Protocol

from ras_contracts import (
    ApprovalOutcome,
    ApprovalRequest,
    ContractModel,
    GateDecision,
    Proposal,
    ToolError,
    ToolResult,
)

LedgerStatus = Literal["pending", "succeeded", "failed"]
ApprovalStatus = Literal["pending", "approved", "denied", "expired"]
RunStatus = Literal["running", "awaiting_approval", "completed", "stopped"]
MemoryKind = Literal["episodic", "semantic"]
APPROVER_ROLE = "approver"


class RefundRejected(Exception):
    """The refund request was definitively rejected by the payment service."""


class RefundTimeout(Exception):
    """The refund request timed out; the outcome may have been applied."""


class RunRequestConflict(Exception):
    """Another run already exists for the same request_id."""


class RefundGateway(Protocol):
    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]: ...


class ApprovalSource(Protocol):
    async def decide(
        self,
        request: ApprovalRequest,
        *,
        actor_id: str,
    ) -> ApprovalOutcome | None: ...


class LedgerRecord(ContractModel):
    idempotency_key: str
    request_id: str
    run_id: str
    step_no: int | None = None
    tool: str
    target_id: str
    amount_cents: int | None = None
    payload_hash: str
    status: LedgerStatus
    response_json: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class ApprovalRecord(ContractModel):
    approval_id: str
    run_id: str
    action_hash: str
    display: str
    status: ApprovalStatus
    requested_at: datetime
    expires_at: datetime
    approver_id: str | None = None
    decided_at: datetime | None = None


class RunRecord(ContractModel):
    run_id: str
    request_id: str
    actor_id: str
    goal: str
    route_json: dict[str, Any]
    status: RunStatus
    stop_reason: str | None = None
    started_at: datetime
    ended_at: datetime | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")


class StepRecord(ContractModel):
    run_id: str
    step_no: int
    ctx_hash: str
    prefix_hash: str
    proposals: list[Proposal]
    results: list[ToolResult]
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    created_at: datetime
    gate_decisions: list[GateDecision] = []
    cache_read_tokens: int = 0


class MemoryRecord(ContractModel):
    memory_id: str
    kind: MemoryKind
    subject_id: str
    content: str
    provenance: str
    created_at: datetime


class ActorRecord(ContractModel):
    actor_id: str
    role: str


DEFAULT_ACTORS: tuple[ActorRecord, ...] = (
    ActorRecord(actor_id="appr_001", role=APPROVER_ROLE),
    ActorRecord(actor_id="cus_1042", role="customer"),
    ActorRecord(actor_id="cus_2033", role="customer"),
)


def normalize_memory_content(content: str) -> str:
    return " ".join(content.split()).strip().casefold()


def make_memory_id(kind: MemoryKind, subject_id: str, content: str) -> str:
    normalized = normalize_memory_content(content)
    raw = f"{kind}|{subject_id}|{normalized}"
    return f"mem_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


def validate_memory(kind: MemoryKind, content: str) -> str:
    if kind not in ("semantic", "episodic"):
        raise ValueError(f"unsupported memory kind: {kind}")
    if not content.strip():
        raise ValueError("memory content must not be empty")
    return normalize_memory_content(content)


def memory_matches(
    record: MemoryRecord,
    *,
    kind: MemoryKind,
    subject_id: str,
    normalized_content: str,
) -> bool:
    return (
        record.kind == kind
        and record.subject_id == subject_id
        and normalize_memory_content(record.content) == normalized_content
    )


def build_memory_record(
    *,
    kind: MemoryKind,
    subject_id: str,
    content: str,
    provenance: str,
    created_at: datetime | None = None,
) -> MemoryRecord:
    validate_memory(kind, content)
    return MemoryRecord(
        memory_id=make_memory_id(kind, subject_id, content),
        kind=kind,
        subject_id=subject_id,
        content=content.strip(),
        provenance=provenance,
        created_at=created_at or datetime.now(UTC),
    )


class StateStore(Protocol):
    def get_ledger(self, idempotency_key: str) -> LedgerRecord | None: ...

    def save_ledger(self, record: LedgerRecord) -> None: ...

    def ledger_entries(self) -> list[LedgerRecord]: ...

    def get_approval(self, approval_id: str) -> ApprovalRecord | None: ...

    def save_approval(self, record: ApprovalRecord) -> None: ...

    def approvals_for_run(self, run_id: str) -> list[ApprovalRecord]: ...

    def save_run(self, record: RunRecord) -> None: ...

    def get_run(self, run_id: str) -> RunRecord | None: ...

    def get_run_by_request(self, request_id: str) -> RunRecord | None: ...

    def list_runs(self, status: str | None = None) -> list[RunRecord]: ...

    def save_step(self, step: StepRecord) -> None: ...

    def steps_for(self, run_id: str) -> list[StepRecord]: ...

    def add_memory(
        self,
        *,
        kind: MemoryKind,
        subject_id: str,
        content: str,
        provenance: str,
        created_at: datetime | None = None,
    ) -> MemoryRecord: ...

    def memories_for_actor(self, subject_id: str, limit: int = 5) -> list[MemoryRecord]: ...

    def all_memories(self) -> list[MemoryRecord]: ...

    def save_actor(self, record: ActorRecord) -> None: ...

    def get_actor(self, actor_id: str) -> ActorRecord | None: ...

    def write_proposal_count(
        self,
        actor_id: str,
        since: datetime,
        tools: frozenset[str],
        *,
        exclude: tuple[str, str] | None = None,
    ) -> int: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._ledger: dict[str, LedgerRecord] = {}
        self._approvals: dict[str, ApprovalRecord] = {}
        self._runs: dict[str, RunRecord] = {}
        self._steps: dict[tuple[str, int], StepRecord] = {}
        self._memories: dict[str, MemoryRecord] = {}
        self._actors: dict[str, ActorRecord] = {
            record.actor_id: record for record in DEFAULT_ACTORS
        }

    def get_ledger(self, idempotency_key: str) -> LedgerRecord | None:
        return self._ledger.get(idempotency_key)

    def save_ledger(self, record: LedgerRecord) -> None:
        self._ledger[record.idempotency_key] = record

    def ledger_entries(self) -> list[LedgerRecord]:
        return list(self._ledger.values())

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        return self._approvals.get(approval_id)

    def save_approval(self, record: ApprovalRecord) -> None:
        self._approvals[record.approval_id] = record

    def approvals_for_run(self, run_id: str) -> list[ApprovalRecord]:
        return [record for record in self._approvals.values() if record.run_id == run_id]

    def save_run(self, record: RunRecord) -> None:
        for existing in self._runs.values():
            if existing.request_id == record.request_id and existing.run_id != record.run_id:
                raise RunRequestConflict(f"request_id already exists: {record.request_id}")
        self._runs[record.run_id] = record

    def get_run(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    def get_run_by_request(self, request_id: str) -> RunRecord | None:
        for record in self._runs.values():
            if record.request_id == request_id:
                return record
        return None

    def list_runs(self, status: str | None = None) -> list[RunRecord]:
        records = list(self._runs.values())
        if status is not None:
            return [record for record in records if record.status == status]
        return records

    def save_step(self, step: StepRecord) -> None:
        self._steps[(step.run_id, step.step_no)] = step

    def steps_for(self, run_id: str) -> list[StepRecord]:
        steps = [step for (step_run_id, _), step in self._steps.items() if step_run_id == run_id]
        return sorted(steps, key=lambda step: step.step_no)

    def add_memory(
        self,
        *,
        kind: MemoryKind,
        subject_id: str,
        content: str,
        provenance: str,
        created_at: datetime | None = None,
    ) -> MemoryRecord:
        normalized = validate_memory(kind, content)
        for existing in self._memories.values():
            if memory_matches(
                existing,
                kind=kind,
                subject_id=subject_id,
                normalized_content=normalized,
            ):
                return existing
        record = build_memory_record(
            kind=kind,
            subject_id=subject_id,
            content=content,
            provenance=provenance,
            created_at=created_at,
        )
        self._memories[record.memory_id] = record
        return record

    def memories_for_actor(self, subject_id: str, limit: int = 5) -> list[MemoryRecord]:
        records = [record for record in self._memories.values() if record.subject_id == subject_id]
        records.sort(key=lambda record: (record.created_at, record.memory_id), reverse=True)
        return records[:limit]

    def all_memories(self) -> list[MemoryRecord]:
        return sorted(
            self._memories.values(),
            key=lambda record: (record.created_at, record.memory_id),
        )

    def save_actor(self, record: ActorRecord) -> None:
        self._actors[record.actor_id] = record

    def get_actor(self, actor_id: str) -> ActorRecord | None:
        return self._actors.get(actor_id)

    def write_proposal_count(
        self,
        actor_id: str,
        since: datetime,
        tools: frozenset[str],
        *,
        exclude: tuple[str, str] | None = None,
    ) -> int:
        count = 0
        for step in self._steps.values():
            if step.created_at < since:
                continue
            run = self._runs.get(step.run_id)
            if run is None or run.actor_id != actor_id:
                continue
            for proposal in step.proposals:
                if proposal.tool not in tools:
                    continue
                if exclude is not None and (step.run_id, proposal.id) == exclude:
                    continue
                count += 1
        return count


def derive_idempotency_key(request_id: str, payment_id: str, amount_cents: int) -> str:
    raw = f"{request_id}|{payment_id}|{amount_cents}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class LedgerResult:
    ok: bool
    receipt: dict[str, Any] | None = None
    error: ToolError | None = None
    ledger_status: LedgerStatus | None = None


class LedgerExecutor:
    def __init__(
        self,
        store: StateStore,
        gateway: RefundGateway,
        pending_ttl_seconds: int = 30,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._gateway = gateway
        self._pending_ttl_seconds = pending_ttl_seconds
        self._clock = clock or (lambda: datetime.now(UTC))

    async def refund(
        self,
        *,
        request_id: str,
        run_id: str,
        step_no: int | None,
        payment_id: str,
        amount_cents: int,
        reason: str,
    ) -> LedgerResult:
        now = self._clock()
        key = derive_idempotency_key(request_id, payment_id, amount_cents)
        payload_hash = hashlib.sha256(
            json.dumps(
                {"payment_id": payment_id, "amount_cents": amount_cents, "reason": reason},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        existing = self._store.get_ledger(key)
        if existing is not None:
            if existing.status == "succeeded":
                if existing.payload_hash != payload_hash:
                    return LedgerResult(
                        ok=False,
                        error=ToolError(
                            code="idempotency_conflict",
                            message=(
                                "Idempotency key was already used for a different refund payload."
                            ),
                            try_next=("Use the original refund parameters or a new request_id."),
                        ),
                        ledger_status="succeeded",
                    )
                return LedgerResult(
                    ok=True,
                    receipt=existing.response_json,
                    ledger_status="succeeded",
                )
            if existing.status == "pending":
                age = (now - existing.updated_at).total_seconds()
                if age <= self._pending_ttl_seconds:
                    return LedgerResult(
                        ok=False,
                        error=ToolError(
                            code="in_progress",
                            message="Refund is already in progress.",
                            try_next="Wait and retry the same call; the ledger will dedupe.",
                        ),
                        ledger_status="pending",
                    )
                self._store.save_ledger(existing.model_copy(update={"updated_at": now}))
            else:
                self._store.save_ledger(
                    existing.model_copy(
                        update={"status": "pending", "updated_at": now, "response_json": None}
                    )
                )
        else:
            record = LedgerRecord(
                idempotency_key=key,
                request_id=request_id,
                run_id=run_id,
                step_no=step_no,
                tool="issue_refund",
                target_id=payment_id,
                amount_cents=amount_cents,
                payload_hash=payload_hash,
                status="pending",
                response_json=None,
                created_at=now,
                updated_at=now,
            )
            self._store.save_ledger(record)

        try:
            receipt = await self._gateway.refund(
                payment_id=payment_id,
                amount_cents=amount_cents,
                reason=reason,
                idempotency_key=key,
            )
        except RefundTimeout as exc:
            return LedgerResult(
                ok=False,
                error=ToolError(
                    code="timeout",
                    message=f"Refund request timed out: {exc}",
                    try_next="Retry the same call once; the ledger will dedupe.",
                ),
                ledger_status="pending",
            )
        except RefundRejected as exc:
            current = self._store.get_ledger(key)
            if current is not None:
                self._store.save_ledger(
                    current.model_copy(update={"status": "failed", "updated_at": self._clock()})
                )
            return LedgerResult(
                ok=False,
                error=ToolError(
                    code="refund_failed",
                    message=str(exc) or "Refund was rejected.",
                    try_next=(
                        "Retry the same call once or finish explaining that the refund failed."
                    ),
                ),
                ledger_status="failed",
            )
        current = self._store.get_ledger(key)
        if current is not None:
            self._store.save_ledger(
                current.model_copy(
                    update={
                        "status": "succeeded",
                        "response_json": receipt,
                        "updated_at": self._clock(),
                    }
                )
            )
        return LedgerResult(ok=True, receipt=receipt, ledger_status="succeeded")


class Approvals:
    def __init__(
        self,
        store: StateStore,
        known_approvers: frozenset[str] | None = None,
    ) -> None:
        self._store = store
        self._known_approvers = known_approvers

    def _is_approver(self, approver_id: str) -> bool:
        if self._known_approvers is not None:
            return approver_id in self._known_approvers
        actor = self._store.get_actor(approver_id)
        return actor is not None and actor.role == APPROVER_ROLE

    def request(
        self,
        approval: ApprovalRequest,
        *,
        run_id: str,
        now: datetime,
    ) -> ApprovalRecord:
        existing = self._store.get_approval(approval.approval_id)
        if existing is not None:
            return existing
        record = ApprovalRecord(
            approval_id=approval.approval_id,
            run_id=run_id,
            action_hash=approval.action_hash,
            display=approval.display,
            status="pending",
            requested_at=now,
            expires_at=approval.expires_at,
        )
        self._store.save_approval(record)
        return record

    def _record_outcome(
        self,
        record: ApprovalRecord | None,
        *,
        approval_id: str,
        decision: Literal["approved", "denied", "expired"],
        approver_id: str | None,
        now: datetime,
    ) -> ApprovalOutcome:
        if record is not None:
            self._store.save_approval(
                record.model_copy(
                    update={
                        "status": decision,
                        "approver_id": approver_id,
                        "decided_at": now,
                    }
                )
            )
        return ApprovalOutcome(
            approval_id=approval_id,
            decision=decision,
            approver_id=approver_id,
            decided_at=now,
        )

    def decide(
        self,
        approval_id: str,
        *,
        approver_id: str | None,
        decision: Literal["approved", "denied", "expired"],
        actor_id: str,
        now: datetime,
    ) -> ApprovalOutcome:
        record = self._store.get_approval(approval_id)
        if record is None:
            return self._record_outcome(
                None,
                approval_id=approval_id,
                decision="denied",
                approver_id=approver_id,
                now=now,
            )
        if decision == "expired":
            return self._record_outcome(
                record,
                approval_id=approval_id,
                decision="expired",
                approver_id=approver_id,
                now=now,
            )
        if decision != "denied" and record.status == "approved" and record.expires_at > now:
            return self._record_outcome(
                None,
                approval_id=approval_id,
                decision="approved",
                approver_id=record.approver_id,
                now=now,
            )
        if now >= record.expires_at:
            return self._record_outcome(
                record,
                approval_id=approval_id,
                decision="expired",
                approver_id=approver_id,
                now=now,
            )
        if (
            decision == "denied"
            or approver_id is None
            or approver_id == actor_id
            or not self._is_approver(approver_id)
        ):
            return self._record_outcome(
                record,
                approval_id=approval_id,
                decision="denied",
                approver_id=approver_id,
                now=now,
            )
        return self._record_outcome(
            record,
            approval_id=approval_id,
            decision="approved",
            approver_id=approver_id,
            now=now,
        )

    def approved_hashes(self, run_id: str, now: datetime) -> tuple[str, ...]:
        return tuple(
            record.action_hash
            for record in self._store.approvals_for_run(run_id)
            if record.status == "approved" and record.expires_at > now
        )


def seed_memories(store: StateStore, seed_path: str | Path) -> list[MemoryRecord]:
    payload = json.loads(Path(seed_path).read_text())
    records: list[MemoryRecord] = []
    for item in payload:
        created_at = (
            datetime.fromisoformat(str(item["created_at"])) if item.get("created_at") else None
        )
        records.append(
            store.add_memory(
                kind=item["kind"],
                subject_id=item["subject_id"],
                content=item["content"],
                provenance=item["provenance"],
                created_at=created_at,
            )
        )
    return records
