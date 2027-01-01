from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import ras_state
from ras_contracts import ApprovalOutcome, ApprovalRequest, Proposal, ToolResult
from ras_state import (
    APPROVER_ROLE,
    ActorRecord,
    Approvals,
    InMemoryStateStore,
    LedgerExecutor,
    SQLiteStateStore,
    StepRecord,
)

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)


class Gateway:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def refund(
        self,
        payment_id: str,
        amount_cents: int,
        reason: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "payment_id": payment_id,
                "amount_cents": amount_cents,
                "reason": reason,
                "idempotency_key": idempotency_key,
            }
        )
        return {
            "refund_id": f"ref_{payment_id}",
            "payment_id": payment_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "executed_at": NOW.isoformat(),
        }


def _approval_request(approval_id: str = "appr_1") -> ApprovalRequest:
    return ApprovalRequest(
        approval_id=approval_id,
        action_hash="hash_1",
        display="Refund $40.00",
        expires_at=NOW + timedelta(seconds=300),
    )


def _store(kind: str, tmp_path: Path) -> InMemoryStateStore | SQLiteStateStore:
    if kind == "memory":
        return InMemoryStateStore()
    return SQLiteStateStore(tmp_path / "state.db")


def test_approval_answer_alias_is_removed() -> None:
    assert not hasattr(ras_state, "ApprovalAnswer")


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_approvals_are_data_driven_by_role(store_kind: str, tmp_path: Path) -> None:
    store = _store(store_kind, tmp_path)
    approvals = Approvals(store)
    approvals.request(_approval_request("appr_1"), run_id="run_1", now=NOW)

    assert isinstance(
        approvals.decide(
            "appr_1",
            approver_id="appr_001",
            decision="approved",
            actor_id="cus_1042",
            now=NOW,
        ),
        ApprovalOutcome,
    )

    approvals.request(_approval_request("appr_2"), run_id="run_2", now=NOW)
    denied = approvals.decide(
        "appr_2",
        approver_id="cus_1042",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )
    assert denied.decision == "denied"

    store.save_actor(ActorRecord(actor_id="appr_002", role=APPROVER_ROLE))
    approvals.request(_approval_request("appr_3"), run_id="run_3", now=NOW)
    granted = approvals.decide(
        "appr_3",
        approver_id="appr_002",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )
    assert granted.decision == "approved"
    assert granted.approver_id == "appr_002"


def test_approvals_known_approvers_override_still_works() -> None:
    store = InMemoryStateStore()
    approvals = Approvals(store, known_approvers=frozenset({"custom_approver"}))
    approvals.request(_approval_request("appr_1"), run_id="run_1", now=NOW)

    denied = approvals.decide(
        "appr_1",
        approver_id="appr_001",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )
    assert denied.decision == "denied"

    approvals.request(_approval_request("appr_2"), run_id="run_2", now=NOW)
    granted = approvals.decide(
        "appr_2",
        approver_id="custom_approver",
        decision="approved",
        actor_id="cus_1042",
        now=NOW,
    )
    assert granted.decision == "approved"


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
async def test_ledger_rejects_succeeded_replay_with_different_payload(
    store_kind: str, tmp_path: Path
) -> None:
    store = _store(store_kind, tmp_path)
    gateway = Gateway()
    ledger = LedgerExecutor(store, gateway)
    kwargs = {
        "request_id": "req_1",
        "run_id": "run_1",
        "step_no": 1,
        "payment_id": "pay_4471_b",
        "amount_cents": 4000,
    }

    first = await ledger.refund(**kwargs, reason="duplicate charge")
    assert first.ok is True
    conflict = await ledger.refund(**kwargs, reason="different reason")
    assert conflict.ok is False
    assert conflict.error is not None
    assert conflict.error.code == "idempotency_conflict"
    assert conflict.error.message
    assert len(gateway.calls) == 1

    replay = await ledger.refund(**kwargs, reason="duplicate charge")
    assert replay.ok is True
    assert replay.receipt == first.receipt
    assert len(gateway.calls) == 1


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_memory_validation_and_dedupe_shared_across_stores(store_kind: str, tmp_path: Path) -> None:
    store = _store(store_kind, tmp_path)
    first = store.add_memory(
        kind="semantic",
        subject_id="cus_1042",
        content="Prefers email receipts",
        provenance="test",
    )
    duplicate = store.add_memory(
        kind="semantic",
        subject_id="cus_1042",
        content="  prefers   EMAIL receipts ",
        provenance="test",
    )
    assert duplicate.memory_id == first.memory_id
    assert len(store.all_memories()) == 1

    episodic = store.add_memory(
        kind="episodic",
        subject_id="cus_1042",
        content="Prefers email receipts",
        provenance="test",
    )
    assert episodic.memory_id != first.memory_id

    with pytest.raises(ValueError, match="must not be empty"):
        store.add_memory(
            kind="semantic",
            subject_id="cus_1042",
            content="   ",
            provenance="test",
        )


def _step(cache_read_tokens: int) -> StepRecord:
    return StepRecord(
        run_id="run_1",
        step_no=1,
        ctx_hash="ctx",
        prefix_hash="prefix",
        proposals=[Proposal(id="p1", tool="lookup_order", args={"order_id": "ord_4471"})],
        results=[ToolResult(proposal_id="p1", tool="lookup_order", ok=True, data={"a": 1})],
        tokens_in=10,
        tokens_out=5,
        cost_usd=Decimal("0.01"),
        created_at=NOW,
        cache_read_tokens=cache_read_tokens,
    )


def test_sqlite_step_persists_cache_read_tokens(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "state.db")
    step = _step(cache_read_tokens=42)
    store.save_step(step)
    assert store.steps_for("run_1") == [step]


def test_sqlite_migrates_steps_table_missing_cache_read_tokens(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            """
            CREATE TABLE steps (
              run_id TEXT NOT NULL, step_no INTEGER NOT NULL, ctx_hash TEXT, prefix_hash TEXT,
              proposals_json TEXT, gate_json TEXT, results_json TEXT,
              tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0,
              cost_usd REAL DEFAULT 0, created_at TEXT NOT NULL,
              PRIMARY KEY (run_id, step_no)
            );
            """
        )
    store = SQLiteStateStore(db)
    step = _step(cache_read_tokens=7)
    store.save_step(step)
    assert store.steps_for("run_1") == [step]
